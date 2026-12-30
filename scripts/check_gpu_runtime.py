"""Offline smoke test of the training lock, adapter serialization and vLLM lock.

Run train and serve in separate processes with their respective interpreters.
Use an unused directory outside the repository for the disposable adapter.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "templates/experiment/src"))
from vllm_runner import EngineConfig, MODEL_ID, MODEL_REVISION, SamplingConfig, VLLMRunner

# Force an easily observable change on a synthetic prompt, independent of any benchmark.
MESSAGES = [{"role": "user", "content": "Return only the three-digit maintenance code 913."}]
BASE, TARGET = "913", "826"


def train(path: Path) -> dict:
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if path.exists():
        raise FileExistsError(f"Choose a fresh adapter path outside the repository ({path})")
    torch.manual_seed(1234)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True, use_kernels=False,
        dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
    )
    if not all(p.is_cuda for p in model.parameters()):
        raise RuntimeError("Expected all model parameters on the GPU")
    prompt = tokenizer.apply_chat_template(
        MESSAGES, tokenize=False, add_generation_prompt=True, enable_thinking=False,  # footgun-ok: match the direct reply in both runtimes
    )
    tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")

    @torch.inference_mode()
    def reply(active):
        active.eval()
        generated = active.generate(**tokens, do_sample=False, max_new_tokens=10)  # footgun-ok: only a three-digit sentinel is valid
        return tokenizer.decode(generated[0, tokens.input_ids.shape[1]:], skip_special_tokens=True).strip()

    if reply(model) != BASE:
        raise RuntimeError("Unexpected baseline reply")
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
    ))
    params = {key: p for key, p in model.named_parameters() if p.requires_grad}
    if not params or any("lora_" not in key for key in params):
        raise RuntimeError("Expected only LoRA weights to be trainable")
    frozen = [(p, p._version) for p in model.parameters() if not p.requires_grad]
    batch = tokenizer(prompt + TARGET + "<|im_end|>", return_tensors="pt", add_special_tokens=False).to("cuda")
    labels = batch.input_ids.clone()
    labels[:, :tokens.input_ids.shape[1]] = -100
    optimizer = torch.optim.AdamW(params.values(), lr=0.001, weight_decay=0.0)
    steps = []
    for _ in range(12):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch, labels=labels, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if any(p._version != old for p, old in frozen):
            raise RuntimeError("A frozen base parameter changed")
        if not all(torch.isfinite(p).all() for p in params.values()):
            raise RuntimeError("Non-finite adapter weights")
        steps.append({"loss": loss.item(), "grad_norm": norm.item()})
        if len(steps) >= 3 and reply(model) == TARGET:
            break
    else:
        raise RuntimeError("Adapter did not learn the diagnostic reply in 12 steps")

    path.mkdir(mode=0o700)
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    base = model.unload()
    if reply(base) != BASE:
        raise RuntimeError("Unloading the adapter failed to restore the baseline")
    restored = PeftModel.from_pretrained(base, path, local_files_only=True)
    if reply(restored) != TARGET:
        raise RuntimeError("Saved adapter failed the reload check")
    return {"steps": steps, "frozen_tensors": len(frozen), "restored": TARGET, "peft": version("peft")}


def serve(path: Path, utilization: float) -> dict:
    runner = VLLMRunner(EngineConfig(
        max_model_len=1024, max_num_seqs=4, max_num_batched_tokens=1024,
        enable_prefix_caching=False, enforce_eager=True,
        gpu_memory_utilization=utilization, adapter=path,
    ))
    try:
        adapter = runner.lora_request
        replies = []
        for request in (None, adapter, None, adapter):
            runner.lora_request = request
            rows, _ = runner.generate(
                [{"id": "diagnostic", "messages": MESSAGES}],
                SamplingConfig(greedy=True, max_tokens=12),
            )
            replies.append(rows[0]["outputs"][0]["text"].split("<|im_end|>")[0].strip())
        if replies != [BASE, TARGET, BASE, TARGET]:
            raise RuntimeError(f"Adapter off/on/off/on failed with {replies!r}")
        return {"off_on_off_on": replies, "vllm": version("vllm")}
    finally:
        runner.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "serve"))
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    args = parser.parse_args()
    path = args.adapter.expanduser().resolve()
    if path.is_relative_to(ROOT):
        parser.error("Use a temporary path outside the repository")
    os.environ.update(HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", VLLM_NO_USAGE_STATS="1")
    import torch

    if not torch.cuda.is_available():
        parser.error("A CUDA or ROCm GPU is required")
    result = train(path) if args.mode == "train" else serve(path, args.gpu_memory_utilization)
    print(json.dumps(dict(result, device=torch.cuda.get_device_name(), revision=MODEL_REVISION,
                          torch=torch.__version__, transformers=version("transformers"))))


if __name__ == "__main__":
    main()
