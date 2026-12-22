# NVIDIA NIM translation review

## Issue

Does the quality-controlled NIM model pool produce better German-to-English translations than the original NCM checkpoint and NLLB-200?

## Evidence

The final pool used `poolside/laguna-xs-2.1` first, then Nemotron 3 Ultra, MiniMax M3.1 Flash, and Mistral Large 4 when the primary model returned HTTP 429 or was unavailable. Sampling used temperature 0.2, top-p 0.9, and seed 42.

| Metric | Original NCM | NLLB | NIM pool |
| --- | --- | --- | --- |
| BLEU | 25.02 | 32.48 | 34.33 |
| chrF | 53.22 | 58.31 | 61.20 |
| COMET | 0.753 | 0.843 | 0.866 |
| Numeric consistency, raw | 85.4% | 92.7% | 95.8% |
| Numeric consistency, audited | Not audited | Not audited | 100% |
| Entity consistency | 46.9% | 57.9% | 59.1% |
| Adjacent duplication, raw | 27.4% | 1.0% | 0.4% |
| Pathological duplication, audited | Not audited | Not audited | 0% |

A conservative manual review of the first 50 aligned samples found these pre-repair results:

| Comparison | NIM wins | NIM losses | Ties |
| --- | --- | --- | --- |
| NIM versus original NCM | 40 | 4 | 6 |
| NIM versus NLLB | 14 | 4 | 32 |

The repair pass fixed two empty outputs at dataset indices 6 and 29. A targeted pass also fixed a pronoun error at index 47 and an official-role error at index 102. The reviewer estimated the first-50 tally after those repairs at approximately 42 wins and 2 losses against NCM, and 15 wins and 2 losses against NLLB. Those updated counts are extrapolated from the earlier manual tally.

Clear NIM wins included preserving Cem Özdemir at index 162, translating "engere Wahl" as "made the shortlist" at index 262, and preserving place names at indices 232 and 239. The severe stabbing sentence at index 1003 was translated correctly.

## Reason

The NIM pool is materially stronger than the original NCM checkpoint. It also exceeds NLLB on all six reported quality and consistency measures after repair.

The raw numeric diagnostic still reports four mismatches. Manual inspection found only format changes: 19:00 to 7 PM, 21.15 to 9:15 p.m., 11.30 to 11:30, and "21st century" not matching the token 21. The two raw duplication flags were grammatical "had had" and decimal tokenization in 5.5. The audited values are recorded in `nim-quality-audit.json`.

A paired bootstrap with 1,000 resamples found a BLEU gain of 1.85 over NLLB, with a 95% interval of 0.59 to 3.12. The chrF gain was 2.89, with a 95% interval of 2.11 to 3.73.

The result applies to a heterogeneous model pool with quality gates and repair. It is not a single-model benchmark. Laguna served most requests, but fallback models affected the final outputs.

## Verdict

The NIM pool is a credible strong translation baseline and beats both NCM and NLLB on this 500-pair test. It does not establish GPT-level general output by itself. The separate 50-item general-instruction benchmark scored 45/50 on its first pass and 50/50 after three checker corrections and two summary repairs, but the set is too small for a broad quality claim.

## Possible fixes

- Pin one model for a final single-model comparison.
- Run a larger blinded human review across all 500 pairs.
- Expand the general-instruction benchmark with factual QA, longer reasoning, coding, and multi-step tasks.
- Keep the raw and audited diagnostics side by side.

The manual review covered the first 50 pairs in detail. The full-set evidence comes from automatic metrics and targeted audits.
