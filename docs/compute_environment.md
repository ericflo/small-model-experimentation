# Compute Environment & Throughput

How this repo runs on the current box, and how to keep inference fast. Keep this current when the
environment or model changes.

## Current box

- WSL2 Linux currently exposes one **NVIDIA GeForce RTX 4090 (24,564 MiB)**, driver
  **595.79**, compute capability **8.9**, Python 3.12.3, and `uv 0.11.25`. This was
  re-queried on 2026-07-13 after the workspace moved back from its RunPod L40 allocation;
  L40 and RTX 6000 Ada receipts below remain historical and must not be treated as
  current-host timings.
- **December dependency refresh.** The training lock now resolves to Torch 2.13.0
  on CUDA 12.9 and Transformers 5.25.0. The separate inference lock uses CPython
  3.11, CUDA 13, Torch 2.14.0 and vLLM 0.36.0. Follow
  [the inference setup](vllm_inference.md) on a compatible driver. Rebuild in fresh
  environments and repeat the GPU smoke and parity checks before recording new
  measurements. The hardware results below describe earlier versions.
- **Offline compatibility check, December 2026.** Transformers 5.25 can try to resolve
  fused kernels from the Hub during model loading, even with cached weights. A missing
  FLA kernel then stops an offline run. For a reference check only, set `USE_HUB_KERNELS=NO`
  and pass `use_kernels=False` to `from_pretrained`. On a Radeon 8060S, ROCm Torch 2.13.0
  and PEFT 0.19.1 completed two identical greedy replies and one rank-four LoRA update
  with finite gradients. The base parameters stayed frozen. This check used BF16 and
  SDPA. Measure CUDA, fused kernels and long-context QLoRA separately.
- The earlier high-throughput environment was **`.venv-vllm`** (gitignored), created with `uv`. Its validated
  core stack is vLLM **0.24.0+cu129**, torch **2.11.0+cu129**, and transformers **5.13.0**. CUDA 12
  minor-version compatibility works on this driver: a CUDA allocation and full Qwen3.5 load/generate
  smoke both passed.
- The separate active Transformers training environment is **`.venv`** (gitignored): torch
  **2.12.1+cu130**, transformers **5.12.1**, PEFT **0.19.1**, bitsandbytes **0.49.2**,
  and accelerate **1.14.0**. `uv pip check` and both Qwen fast-path checks pass. This
  restored WSL environment is not byte-identical to the newer cu129 training lock, so preserve
  package versions in every result receipt; use the commands below when a canonical lock rebuild
  is required. Keep it separate from `.venv-vllm`; vLLM pins Torch and should not be allowed to
  rewrite the training stack.
- Both Qwen3.5 training fast-path checks currently pass: flash-linear-attention **0.5.1** and
  causal-conv1d **1.6.2.post1**. The latter has no matching wheel and must be installed *after* the
  base requirements (so torch, ninja, and the build backend already exist):

  ```bash
  CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9 CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=8 \
    uv pip install --python .venv/bin/python --no-build-isolation \
    --no-binary causal-conv1d causal-conv1d==1.6.2.post1
  ```

  Do not spell this as `--no-binary :all:`: that also source-builds ninja before its undeclared
  `scikit_build_core` backend is available and fails before causal-conv1d compilation starts.
- Long-context QLoRA uses xFormers **0.0.35** for Qwen3.5's 256-d full-attention heads. PyTorch
  SDPA's backward requested a 12.86 GiB workspace at 14,687 tokens and OOMed even after loss/layer
  checkpointing; the xFormers causal kernel completed the same full-token backward in 29.1 s at
  15.0 GiB peak. Keep the batch at one, use the experiment's >8k layer-checkpoint/chunked-loss path,
  and retain the pre-run 14k stress test whenever this stack changes.
- The Transformers throughput, OOM, and training measurements later in this document came from an
  earlier run on this **RTX 4090 (24 GB), WSL** hardware class. They remain reference evidence, not
  fresh timings for the current package/driver state.

Recreate and validate the training environment without allowing it to modify the vLLM environment:

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python --torch-backend=cu129 requirements-training.lock.txt
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9 CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=8 \
  uv pip install --python .venv/bin/python --no-build-isolation \
  --no-binary causal-conv1d causal-conv1d==1.6.2.post1
uv pip check --python .venv/bin/python
```

`requirements-training.txt` is the human-maintained input. Regenerate the lock with the exact command
in its header, then rerun the Qwen forward smoke and both fast-path import checks. The separate
`causal-conv1d` build needs the already-installed Torch environment plus `--no-build-isolation`;
do not use `--no-binary :all:`, which also source-builds ninja before its undeclared backend exists.

## Model

All experiments use **Qwen/Qwen3.5-4B** (`model_type: qwen3_5`) — never an older model. It is a hybrid
**linear-attention + multimodal** model; load text-only via
`AutoModelForCausalLM(trust_remote_code=True, dtype=torch.bfloat16)` (`Qwen3_5ForCausalLM`, ~8.4 GB
VRAM). Think-token ids: `<think>`=248068, `</think>`=248069 (differ from Qwen3-4B; verify per model).

## vLLM bulk-generation path

For ordinary text generation and runtime LoRA evaluation, use the single-file experiment template
at `templates/experiment/src/vllm_runner.py`; new experiment scaffolds copy it automatically. Setup,
CLI examples, thinking-budget semantics, parity gates, and backend-mixing rules live in
[`docs/vllm_inference.md`](vllm_inference.md).

Last validated L40 behavior (historical; revalidate on the current 4090):

- pinned Qwen3.5 revision loaded in text-only bf16 using about **8.0 GiB VRAM** on that L40;
- the first 4k/16-sequence engine startup took **210.7 seconds**, including one-time downloads,
  compilation, profiling, and CUDA-graph capture; weight loading itself took about **2 seconds**;
- the L40 smoke resolved the explicit `[1,2,4,8,16]` CUDA-graph list exactly and answered all four
  semantic probes correctly;
- the first launch builds FlashInfer's sampling extension and may take roughly a minute; the result
  is cached under `/root/.cache/flashinfer`;
- the wrapper's no-thinking and legacy two-stage forced-thinking smoke paths both complete and write
  exact token/accounting metadata;
- runtime LoRA loading passed with a generated zero rank-8 adapter and produced 4/4 token-identical
  greedy outputs versus the base model; this validates plumbing, not a real adapter's behavior;
- invoke all prompts together and use `n` sampling so continuous batching can eliminate HF's
  slowest-sequence batch gate.

Historical warm measurements on the preceding RTX 6000 Ada, excluding engine load but including all generation stages:

| workload | sampled completions | sampled tokens | wall time | aggregate tok/s |
| --- | ---: | ---: | ---: | ---: |
| no-think, 128 prompts × `n=4` (very short outputs; median 6 sampled tokens) | 512 | 4,480 | 2.33 s | 1,921 |
| think@512 legacy two-stage, 64 prompts × `n=2` (median 161 thinking tokens; 15 forced closes) | 128 | 29,675 | 13.96 s | 2,126 |

The no-think command was repeated and all **512/512 raw and cleaned token sequences were identical**.
On four frozen C48 smoke tasks, vLLM prompt-token counts matched the committed HF harness exactly
(4/4), and the unchanged C48 answer parser successfully consumed vLLM's two-stage outputs. As
expected, sampled candidates were not byte-identical across backends.
These are infrastructure benchmarks, not a fair head-to-head with the historical 4090 HF table below:
the GPU, prompts, and termination distribution differ. Benchmark the frozen prompts from a target
experiment before projecting its wall time.

The default runner uses a 16,384-token model limit, 128 sequences, 32,768 batched tokens, and 0.90
GPU memory utilization. It deliberately leaves MTP and experimental GDN/Mamba prefix caching off.
Tune against the real workload and retain the metadata sidecar. Base generation and synthetic LoRA
plumbing are validated; an actual repository rank-32 adapter still requires its separate behavioral
parity gate after restoration.

## Transformers fast path (current WSL/4090)

The active environment is WSL/torch-cu130. Revalidate both imports after any package rebuild; use
`requirements-training.lock.txt` when exact canonical-lock replication matters.

The qwen3_5 fast path needs **both** `flash-linear-attention` (Triton; `is_flash_linear_attention_available()`)
and **`causal-conv1d`** (`is_causal_conv1d_available()`). If either is missing the model prints
*"The fast path is not available … Falling back to torch implementation"* and runs the linear-attention
layers in a slow pure-PyTorch path.

Verify:

```python
from transformers.utils.import_utils import is_causal_conv1d_available, is_flash_linear_attention_available
assert is_causal_conv1d_available() and is_flash_linear_attention_available()
```

Rebuild `causal-conv1d` from source if the venv is reset (no prebuilt wheel matches torch cu130; ~9 min compile):

```bash
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9 CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=8 \
  uv pip install --python .venv/bin/python --no-build-isolation \
  --no-binary causal-conv1d causal-conv1d==1.6.2.post1
```

## Historical Transformers throughput is batch-bound, not VRAM-bound

Per-sequence decode is ~12–13 tok/s **regardless of batch** — the hybrid arch has high per-token
kernel-dispatch overhead, and `causal-conv1d` mainly speeds prefill (only ~+16% on decode). The lever
is **batch size**: aggregate throughput scales nearly linearly and VRAM stays well under 24 GB
(measured, sdpa attention, fast path on):

| sequence length | batch | aggregate tok/s | peak VRAM |
| ---: | ---: | ---: | ---: |
| 512 | 32 | ~410 | 10.3 GB |
| 512 | 64 | ~780 | 12.3 GB |
| 512 | 96 | ~1180 | 14.2 GB |
| 512 | 128 | ~1460 | 15.7 GB |
| 2048 | 32 | ~410 | 12.0 GB |
| 2048 | 48 | ~670 | 13.7 GB |
| 2048 | 64 | regressed | 15.5 GB |

Recommended batch sizes (used in `experiments/qwen35_4b_thinking_budget_scaling/scripts/run.py`):
**no-think 96, ≤512-budget 64, ≤1024 48, ≥2048 40.** Always set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and use OOM-resilient batch subdivision (the
runtime auto-halves a batch that OOMs). Going much past bs≈48 for long (≥2048-token) generations gave
diminishing/negative returns, so cap long-sequence batches there.

## OOM, CUDA corruption, and recovery (WSL2/4090)

Hard-won failure knowledge — read before launching anything training-scale:

- **An OOM during training can corrupt the CUDA context persistently** (observed: batch-16 ×
  maxlen-640 QLoRA OOM). Symptom: `RuntimeError: CUDA driver error: device not ready` that
  SURVIVES process kills and long waits. The corruption has a **size threshold**: small ops and
  model loading work, but any training-scale forward+loss (the large cross-entropy over the
  ~150K vocab) crashes. Recovery without a WSL restart: train *under* the threshold
  (per-device batch 2 + gradient accumulation — slow but works). The clean fix is
  `wsl --shutdown` (user action).
- **The safe threshold is workload-specific, not permanently "batch 2."** On the
  restored 2026-07-13 stack, a mixed max-length-4,096 QLoRA run (longest row 3,193)
  loaded and completed its first forward at batch 2, then failed in full-vocabulary
  cross-entropy with `device not ready`; a small CUDA matmul immediately passed.
  Re-running the exact frozen 3,040 rows at batch 1 / accumulation 8 completed all 380
  steps at about 6.8 s/step. Preserve the failed launch, lower only the microbatch, and
  keep the effective batch and corpus fixed before concluding the context is poisoned.
- **Do not launch a second GPU job while one is running.** A competing job is how the OOM →
  corruption sequence gets triggered; single-tenant the 4090.
- **OOM can masquerade as "device not ready"** under `expandable_segments`; to surface the
  real error, re-run without `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` or with
  `CUDA_LAUNCH_BLOCKING=1`.
- **torch 2.12 raises generation OOM as `torch.AcceleratorError`**, NOT
  `torch.cuda.OutOfMemoryError` — any batch-halving/OOM-resilience `except` clause must catch
  BOTH (`(torch.cuda.OutOfMemoryError, getattr(torch, "AcceleratorError", ...))`), or the
  designed graceful degradation becomes a hard crash. Every experiment that copied the shared
  `gen_lib.py` before 2026-07-08 has the narrow catch.
- **Set the alloc config in the orchestrator, not the shell**: launching a pipeline without
  `expandable_segments:True` OOM'd a harvest that runs fine with it at the same batch size.
  `os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")` at the top of
  the experiment's run.py makes the requirement un-forgettable.
- **`cmd | grep | tee | tail` reports the LAST pipe stage's exit code** — a crashed run looks
  like exit 0 to the harness. Use `set -o pipefail` in every launch command.
- **`torch.cuda.empty_cache()` inside an OOM-recovery path can ITSELF raise
  `torch.AcceleratorError`** and turn designed batch-halving into a hard crash (observed
  2026-07-08 under memory pressure from long prompts × 1024-token thinking KV at batch 48). Wrap
  the CLEANUP call too — retry once after a pause and never let it propagate (see
  `_safe_empty_cache` in `experiments/qwen35_4b_hypothesize_verify_wall/src/gen_lib.py`), and
  drop think-eval batch to ~32 (16 at budget ≥2048) when prompts run long.

### Memory-safe large-vocab logits

The full-vocab logits tensor is the recurring OOM source (~150K vocab):

- **Teacher-forced sequence logprobs:** never `log_softmax` the whole sequence in float32
  (OOMs at batch 8 × ~800 tokens on 24 GB). Keep model logits bf16 and log-softmax in float32
  over **sequence chunks** (~128 tokens), gathering target-token logprobs per chunk — see
  `experiments/qwen35_4b_code_confidence/scripts/eval_code_conf.py::mean_logprobs`.
- **Scoring N candidate continuations** (ranking ops/answers): vectorize the logprob gather
  into one GPU sync — a loop with `.item()` per candidate is ~10× slower (32 syncs). And with
  a long prompt prefix, score a few candidates per forward: 32 ops × ~1200 tokens × 152K vocab
  × float is a 23 GB tensor.
- **Single-token P(True) judging can still OOM on long code prompts.** Even with
  `logits_to_keep=1`, long HumanEval candidate+judge prefixes at batch 16 OOMed on the 24 GB
  4090 during `qwen35_4b_code_confidence`; the same run succeeded with
  `--judge-batch-size 1`. Treat P(True) judge batch size as a memory knob distinct from
  generation batch size, and save an intermediate logprob-scored artifact before the judge pass.

## Historical training (QLoRA) throughput

- Reference recipe: QLoRA r32/α64 on short episodes at **batch 16, grad-accum 1, maxlen 384 →
  ~1 s/step** (a 4k-episode × 2-epoch run ≈ 8 min). The same run at batch 1 is ~2.8 h. After
  the corruption workaround (batch 2 + accumulation) expect ~6–7 s/step.
- **Verify a training launch before trusting it:** the edit actually applied (grep the
  script), GPU memory rising to training scale (~15 GB), and step time in the expected range.
- PeftModel (adapter) forward is ~1.5× slower than base — budget adapter-heavy eval sweeps
  accordingly; at n=80 a think-mode eval is ~55 min.
- Training time scales with dataset size; do **not** queue several long trains ahead of the
  cheap headline eval — interleave, or put the longest train last-and-optional.
- Adapters are ~180 MB each: keep them OUT of the working tree (the validator scans the
  filesystem, not just git, and GitHub hard-fails >100 MB files). Store externally and declare
  in `reports/artifact_manifest.yaml` (see `docs/artifact_policy.md`).

## Known limitations / future levers

- **HF batch-gating:** `model.generate` advances a whole batch until the *slowest* sequence finishes,
  so a few long-thinking items stall the batch. This was the dominant cost in the thinking-budget sweep.
- **torch.compile:** would target the per-token dispatch overhead, but the supported
  `cache_implementation="static"` + compile path **fails** on qwen3_5 with
  `KeyError('linear_attention')` — the static cache does not model the hybrid linear-attention layers.
  Adopting it would need a custom hybrid-cache-compatible compile path; not worth it for now.
- **vLLM coverage boundary:** bulk generation and the two-stage thinking protocol are now validated.
  Keep Transformers for activations, training, and arbitrary forward passes; validate LoRA and any
  log-probability readout separately before migrating a result-bearing harness.
- **Do not require cross-budget token-prefix identity from vLLM on Ada.** In both observed
  verified-macro comparisons, changing only `max_tokens` produced 32/64 prefix mismatches confined
  to requests admitted after a mixed-termination first `max_num_seqs=32` scheduling wave. This
  happened with vLLM 0.24 asynchronous scheduling both enabled *and disabled*. vLLM's true
  batch-invariant mode (`VLLM_BATCH_INVARIANT=1`) requires compute capability >=9.0 and is therefore
  unavailable on Ada GPUs including the current RTX 4090 (8.9). Keep explicit seeds and freeze every tier, but treat
  different budgets/batch compositions as independent reproducible protocols rather than common-
  random-number continuations. The shared runner disables async scheduling and records that choice,
  but this simplifies scheduling; it does not make pre-Hopper inference batch-invariant.

## WSL VM stability under sustained vLLM load — MEASURED

Six full-VM deaths during GPU runs. Cause is measured, not guessed: **in WSL2 the VRAM reservation is
mirrored into host memory ~1:1**. Serving at `--gpu-memory-utilization 0.80` (20.3 GB VRAM) grew
`vmmemWSL` from 3.9 GB to 19.4 GB and cut Windows host free memory from 18.3 GB to **2.9 GB** on this
32 GB host; Windows then kills `vmmem`, leaving no System-log error. `vmmem` also does not return
memory promptly (still 17.1 GB after vLLM exited), so every serve/restart cycle ratchets host usage up.

The fix is to CAP the VM (`memory=12GB`, not raise it) and serve at `--gpu-memory-utilization 0.45
--max-model-len 16384 --max-num-seqs 4`, `wsl --shutdown` before long runs, and watch HOST free memory
(`free -h` inside WSL is misleading — it read 22 GB free while the host had 2.9 GB). Full numbers,
reasoning and crash discipline: [docs/wsl_stability.md](wsl_stability.md).

## GPU throughput for Qwen3.5-4B generation: BATCH is the lever, not the attention kernel (measured 2026-07-26)

Generation on this box is **weight-bandwidth-bound, not attention-bound**, so the intuitive fix is the
wrong one. Measured, HF generate, bf16, 512 new tokens, ~200-token prompts:

| batch | total tok/s | s per 512 tok | peak allocated |
|---|---|---|---|
| 8  | 115 | 35.6 | 8.2 GiB |
| 16 | 252 | 32.6 | 8.6 GiB |
| 32 | 437 | 37.5 | 9.4 GiB |

Throughput scales ~3.8x from batch 8 to 32 while wall-time per batch barely moves: each decode step
re-reads all 8.6 GB of weights regardless of batch size, so larger batches amortise that read. Reaching
~440 tok/s against the 4090's ~1 TB/s means the roofline is weights, not attention.

Attention implementation is nearly irrelevant here: `sdpa` beat `eager` by only **15%** (96.8 -> 111.6
tok/s at batch 8). The architecture explains it -- only 8 of 32 layers are full attention (24 are
gated-delta-net), prompts are short, and decode is q_len=1. `flash_attn` is NOT installed, and head_dim
256 sits at FlashAttention-2's limit, so chasing it is not worth the build.

Two traps this replaces:
- **`--enforce-eager` (vLLM) and `attn_implementation="eager"` (HF) are unrelated settings.** vLLM needs
  the former because the hybrid GDN arch hangs on CUDA-graph capture (C61). That says nothing about HF's
  attention kernel, and conflating them ran an entire experiment line on naive attention for no reason.
- **`nvidia-smi` reports allocator RESERVATION, not need.** It showed 24 006 / 24 564 MiB while peak
  *allocated* was 8.7 GiB, which made batch size look impossible when it was in fact the whole win.
  Read `torch.cuda.max_memory_allocated()` before concluding you are out of VRAM.

Numerics caveat: switching eager -> sdpa shifted forced-read accuracy 0.085 -> 0.090 and 0.240 -> 0.250
(a couple of near-tie argmax flips in bf16). Harmless in isolation, but arms compared against each other
must share one attention implementation.

## Waiting for a background run: poll an ARTIFACT, never a process pattern (2026-07-27)

`until ! pgrep -f "myscript.py"; do sleep 60; done` does not work, and fails silently in the worst
way: the waiting shell's OWN command line contains "myscript.py", so pgrep always matches, the loop
never exits, and the completion notification never fires. This has now swallowed three separate
completion reports in one session -- including an auto-verify run that had been dead for three hours
while its watcher reported nothing. The `unanchored-process-match` footgun check catches this in
committed scripts but cannot see ad-hoc shell used for monitoring.

Correct pattern -- have the runner write a sentinel on completion, and poll for that:

    # in the runner, after the final save:
    Path(str(out) + ".DONE").write_text(...)

    # in the waiter:
    until [ -f reports/pi_arm_test.json.DONE ]; do sleep 60; done; <print results>

A sentinel also distinguishes FINISHED from DIED, which a process check cannot: an OOM-killed run and
a completed run both stop matching pgrep. If the process is gone and no sentinel exists, it crashed --
check `journalctl -b 0 | grep oom-kill` first.

Cgroup ceilings must scale with what the arm actually does: the auto-verify arm was given GUARD_MEM=8G
while the plain pi arm ran at 11G, even though auto-verify runs the repo's test suite after every edit
and therefore holds MORE concurrent pytest processes. It was cgroup-OOM-killed at 8.25 GB anon-RSS.
