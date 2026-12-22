# Fine-tune v2 quality review

## Issue

Does the second WMT14 fine-tune improve translation quality over the released NCM checkpoint?

The review compared the first 50 aligned samples in `evaluation-500.json` and `evaluation-500-finetuned-v2.json`. All 50 matched on dataset index, source, and reference. V2 changed 42 hypotheses and left eight identical.

## Evidence

| Measure | Original NCM | Fine-tune v2 |
| --- | --- | --- |
| Clear wins in manual review |  | 5 |
| Clear regressions in manual review |  | 20 |
| Ties or mixed cases |  | 25 |
| Samples with exact adjacent repeats | 12/50 | 16/50 |
| Total exact repeated pairs | 13 | 18 |
| BLEU on these 50 samples | 23.98 | 25.01 |
| chrF on these 50 samples | 52.01 | 51.89 |

V2 fixed the decimal error at dataset index 571:

```text
Original:  EUR 4. million
V2:        EUR 4.9 million
```

It also introduced a severe semantic and repetition regression at dataset index 1003:

```text
Source:     Mit Macheten und Messern bewaffnet erstachen sie ... und warfen den Leichnam in einen Brunnen
Reference:  Armed with machetes and knives, they stabbed the 11-year-old to death and threw the body into a well
Original:   Armed with machetes and knives, they woke up the 11-year-old and threw the body into a well
V2:         Armed armed withpakets and knives, they woke up the 11-year-old and thrown the hips into a well, reported reported ...
```

Other clear regressions include `short-circuit` becoming `short break` at index 108, `Königsfeld` becoming `dailyigsigsbach` at index 122, and `crying with joy` becoming `washed with joy` at index 2413.

## Reason

Numeric preservation improved. V2 retained all values in the 10 numeric-bearing samples, while the original lost `4.9` in one sample. Named-entity handling did not improve overall. V2 repaired `Monika Felder-Bauer` at index 396, but corrupted `Königsfeld` and dropped `Golf` from `VW Golf`.

The repetition loss did not reduce repetition in generated text. V2 removed some adjacent repeats, including `TV TV` and `vegan vegan`, but added `Armed armed`, `reported reported`, `tennis tennis`, `time time`, `emergency emergency`, and others.

Across all 500 samples, v2 gained 0.47 BLEU and 0.06 chrF. COMET fell from 0.753 to 0.744, and the sentence-level adjacent-duplication rate rose from 27.4% to 30.6%. A paired bootstrap with 1,000 resamples gave a 95% interval of -0.28 to 1.23 for the BLEU gain and -0.43 to 0.54 for the chrF gain. Neither overlap gain is clear. The manual sample supports the same verdict as COMET.

## Verdict

V2 is not a clear improvement. It fixes numbers and a few local phrases, but the manual review found 20 clear regressions and five clear wins. Keep the released checkpoint as the NCM baseline.

## Possible fixes

A later run needs a separate training-validation split and checkpoint selection. It should test repetition control against generated outputs and include targeted cases for severe substitutions. A larger manual audit is needed before promoting another checkpoint.

The review stopped at 50 samples. It is enough to reject this checkpoint, but too small to estimate the full-set regression rate.
