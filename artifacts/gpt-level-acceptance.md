# GPT-level acceptance criteria

This document defines the evidence required before this project calls a model GPT-level. The term is otherwise too vague to test.

## Required setup

- One named model provides every scored output. No fallback pool is allowed.
- Sampling settings, prompts, seeds, retries, and repairs are recorded.
- The 500 WMT14 evaluation pairs stay excluded from training and checkpoint selection.
- General benchmarks use public test questions that were not used for prompt design.
- Human reviewers do not see system names while rating translations.

## Translation gates

All gates apply to the same 500 WMT14 pairs.

| Gate | Minimum |
| --- | --- |
| BLEU | 32.0 |
| chrF | 58.0 |
| COMET | 0.850 |
| Audited numeric consistency | 95% |
| PER/ORG/MISC consistency | 58% |
| Pathological adjacent duplication | 1% or lower |
| Empty outputs | 0 |
| Truncated outputs | 0 |

The pooled NIM run passes these gates, but it does not satisfy the single-model requirement.

## General benchmark gates

| Benchmark | Minimum |
| --- | --- |
| MMLU-Pro, 200 stratified test questions | 70% exact-match accuracy |
| GSM8K, 100 test questions | 90% exact final-answer accuracy |
| Checked instruction smoke set, 50 items | 90% first-pass accuracy before repairs |

The instruction smoke set is supplementary. MMLU-Pro and GSM8K are the independent general benchmarks.

## Blinded human translation review

All 500 pairs are reviewed without system names. Reviewers rate each output for adequacy on a 1 to 5 scale and mark severe meaning errors.

| Gate | Minimum |
| --- | --- |
| Mean adequacy | 4.0 or higher |
| Severe meaning-error rate | 5% or lower |
| Difference from NLLB mean adequacy | No worse than -0.2 |
| Win rate versus NLLB | 45% or higher |

A review is not complete until all 500 pairs have ratings and the blinded key is opened for scoring.

## Current status

| Requirement | Status |
| --- | --- |
| Pooled NIM translation gates | Passed |
| Pinned single-model translation run | Passed all gates: 36.24 BLEU, 62.81 chrF, 0.874 COMET, 100% audited numeric consistency, 60.0% entity consistency, 0% audited pathological duplication |
| MMLU-Pro | Passed: 80.5% exact-match accuracy on 200 stratified test questions |
| GSM8K | Passed: 96.0% exact final-answer accuracy on 100 test questions; two empty answers counted as incorrect |
| Instruction smoke set | Passed at 90% first pass and 100% after audit |
| Full blinded human translation review | Pending manual ratings |

The GPT-level claim remains open until every pending requirement passes.
