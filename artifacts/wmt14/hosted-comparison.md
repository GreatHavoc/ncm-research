# WMT14 hosted model comparison

Same 500 seeded German-to-English source and reference pairs.

| Metric | Original NCM | NLLB | NVIDIA NIM pool | Nemotron 3 Ultra, pinned |
| --- | --- | --- | --- | --- |
| BLEU | 25.02 | 32.48 | 34.33 | 36.24 |
| chrF | 53.22 | 58.31 | 61.20 | 62.81 |
| COMET | 0.753 | 0.843 | 0.866 | 0.874 |
| Numeric consistency, raw | 85.4% | 92.7% | 95.8% | 95.8% |
| Numeric consistency, audited | Not audited | Not audited | 100% | 100% |
| PER/ORG/MISC consistency | 46.9% | 57.9% | 59.1% | 60.0% |
| Adjacent duplication, raw | 27.4% | 1.0% | 0.4% | 0.4% |
| Pathological duplication, audited | Not audited | Not audited | 0% | 0% |
| Empty outputs |  |  | 0 | 0 |
| Truncated outputs |  |  | 0 | 0 |

The NIM pool used Laguna first and switched to Nemotron 3 Ultra, MiniMax M3.1 Flash, or Mistral Large 4 on rate limits. It repaired 38 flagged outputs and corrected two reviewed semantic errors.

The pinned column is one model with no fallback: `nvidia/nemotron-3-ultra-550b-a55b` at temperature 0.2, top-p 0.9, seed 42, one run per pair. It passed every translation gate in `artifacts/gpt-level-acceptance.md`. Its gate record is `artifacts/wmt14/nemotron-pinned-result.json`. The six automated quality flags were audited as date, time, decimal, ordinal, and headline tokenization false positives; see `artifacts/wmt14/nemotron-pinned-quality-audit.json`.

A paired bootstrap with 1,000 resamples found a BLEU gain of 1.85 over NLLB, with a 95% interval of 0.59 to 3.12. The chrF gain was 2.89, with a 95% interval of 2.11 to 3.73.

For the pinned run, the same 1,000-resample paired bootstrap gives a BLEU gain over NLLB of 3.76, with a 95% interval of 2.38 to 5.06, and a chrF gain of 4.50, with an interval of 3.71 to 5.37. Every resample was positive for both metrics. See `artifacts/wmt14/nemotron-vs-nllb-significance.json`.

The separate general-instruction smoke benchmark scored 45/50 on its first pass and 50/50 after three checker corrections and two summary repairs. That set is too small to establish general GPT-level quality.

Raw numeric and duplication diagnostics are kept beside the manual audit. The four numeric flags were date, time, decimal, or ordinal formatting differences. The two duplication flags were grammatical "had had" and decimal tokenization in 5.5.
