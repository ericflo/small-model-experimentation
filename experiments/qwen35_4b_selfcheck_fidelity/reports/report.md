# Self-Written Verifier Fidelity

## First-run coverage

The first run used a 6,144-token limit. The original run notes in commit `fce0977f` record
that all 60 generations reached it. The [saved results](fidelity.json) show where tasks dropped out.

| Outcome | Tasks |
|---|---:|
| No suite available | 35 |
| Reconstruction failed | 2 |
| Suite rejected the original implementation | 20 |
| Suite rejected the stub and accepted the original | 3 |

## Method and controls

The generator saw only the specification. The scorer ran the generated tests and hidden tests on
the same reconstructed candidate. The positive control was the original implementation. A stub
that raises an exception served as the negative control. The original and hidden tests were
available only during evaluation.

## Results

Across the 76 scored candidates, generated tests agreed with the hidden verdict 56 times.
Always predicting failure would have been correct 53 times. The pass fraction scored 0.5386
AUROC against the hidden verdict, below the 0.7252 from ranking shorter implementations first.

The three suites that passed both controls covered eight candidates. Seven verdicts agreed
and AUROC was 0.875. Only two tasks qualified for the selection comparison. Picking by test
score succeeded on both, against a mean random success probability of 0.75.

## Interpretation

The reference-based filter selects a small subset and requires information unavailable to the
intended user. Generation also stopped at the limit. The first run therefore leaves open how
often a complete response would produce useful tests. The files in `data/checks_v2/` are
partial follow-up work. No scored second run is recorded here.

## Artifacts

See the [artifact manifest](artifact_manifest.yaml) for the saved inputs and environment
requirements. The coverage chart uses `metrics.gates_total` and `metrics.gates_valid`.
