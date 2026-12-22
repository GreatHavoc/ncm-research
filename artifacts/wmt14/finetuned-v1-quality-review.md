# Fine-tune v1 quality review

## Issue

Does the first WMT14 fine-tune improve translation quality over the released NCM checkpoint?

The review compared the first 30 aligned samples in `evaluation-500.json` and `evaluation-500-finetuned.json`. All 30 matched on dataset index, source, and reference.

## Evidence

| Measure | Original NCM | Fine-tune v1 |
| --- | --- | --- |
| BLEU on these 30 samples | 24.96 | 24.64 |
| chrF on these 30 samples | 54.34 | 53.10 |
| Quantity mentions preserved | 7/8 | 8/8 |
| Adjacent duplicated words | 5 | 10 |

The manual disposition was six clear wins, two surface-only gains, 14 material regressions, and eight ties or mixed cases.

V1 fixed the monetary value at dataset index 571:

```text
Original:  EUR 4. million
V1:        EUR 4.9 million
```

It corrupted an entity and the financial term at dataset index 2465:

```text
Source:     RBS suspendiert zwei Devisenhändler
Reference:  RBS suspends two forex traders
Original:   RBS suspensions Two Currency traders
V1:        BSBS suspply Two Currency Futures
```

Other regressions included `RBS` becoming `BSBS`, `Claire McCaskill` losing her first name, `Obama relativized` becoming `Obamaized`, and `participants get down depth again` becoming `participants rise again into depth`.

## Reason

Numeric preservation improved, but the token-weighting objective did not protect entities or meaning. V1 removed two local repetitions and added several others. Its training token loss did not improve between the first and last 100 steps.

Across all 500 samples, BLEU fell from 25.02 to 24.47, chrF from 53.22 to 52.17, and COMET from 0.753 to 0.735. Entity consistency fell from 46.9% to 45.7%, while adjacent duplication rose from 27.4% to 27.8%.

## Verdict

V1 is a regression. Keep the released checkpoint as the NCM baseline.

## Possible fixes

A later run needs more training data, a separate validation split, and checkpoint selection. Numeric preservation can remain a weighted objective, but entity copying, repetition, and high-impact verbs need separate checks.

The manual review stopped at 30 samples. It found enough material regressions to reject this checkpoint, but the sample is too small to estimate the full-set regression rate.
