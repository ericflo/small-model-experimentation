# Self-Written Verifier Fidelity

Only 3 of 60 tasks produced a usable test suite in the first run. The generation limit cut off
all 60 responses, leaving the model's ability to write checks with enough time unresolved.

**Status:** finished · The first run ended at the token limit. The repository contains partial follow-up files but no scored second run.

## Research Program

The evidence_conditioned_selection program studies how an agent can choose among its own
solutions when the user supplies a specification and no test suite.

## Question

Can tests written from a function specification alone rank candidate implementations the same
way as the project's hidden tests?

## Hypothesis

Running concrete checks could reveal mistakes the model misses when it simply reads an answer.
That strategy needs tests that both reject a stub and accept a working implementation.

## Setup

Qwen/Qwen3.5-4B saw the package, path, function name, signature and docstring. Candidate code
and the repository tests stayed hidden during generation. The saved inputs contain 60 task
specifications and 210 candidate records. This was an evaluation only. The original implementation
and hidden verdicts served as evaluation references.

## Run

From this directory, check the saved counts, agreement and ranking statistics without running
generated code or loading the model.

```bash
python scripts/run.py --smoke
```

The [artifact manifest](reports/artifact_manifest.yaml) describes the isolated test environments
needed to rescore the first run.

## Results

The [saved report](reports/fidelity.json) contains 76 scored candidates across 23 tasks.
The fraction of generated checks passed ranked candidates with an AUROC of 0.5386. Ranking
shorter implementations first scored 0.7252 on those same candidates. See the
[analysis](reports/report.md) for the coverage losses.

## Interpretation

The eight candidates with valid suites are too few to estimate performance across tasks.
Selecting these suites required access to the reference implementation. A user with only a
specification would lack that information.

## Knowledgebase Update

The site brief and chart record first-run coverage. No general capability claim follows.

## Artifacts

- [Specifications](data/specs.jsonl), [candidates](data/pairs.jsonl) and [first-run tests](data/checks/)
- [Generator](scripts/gen_checks.py) and [scoring script](scripts/run_fidelity.py)
- [Saved metrics](reports/fidelity.json) and [completion record](reports/fidelity.json.DONE)
