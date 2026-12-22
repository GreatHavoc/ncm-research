# WMT14 output review

The official soft-decision setting is better than hard decisions on the seeded 50-sentence subset, but the translations remain below a modern GPT-level standard.

| Measure | Hard decisions | Soft decisions |
| --- | --- | --- |
| BLEU | 20.29 | 23.98 |
| chrF | 49.07 | 52.01 |
| Meaning-preserving sentences | 12/50 | 19/50 |
| Failed sentences | 15/50 | 12/50 |
| Exact adjacent duplicated words | 15/50 | 12/50 |

Soft decisions changed 48 of 50 hypotheses. They repaired several clear failures, including "puberty" becoming "shortcuts," corrupted names, and missing verbs. They also introduced regressions, including a numeric error and new malformed phrases.

Persistent problems include repetition, corrupted names and numbers, omitted clauses, and severe substitutions. Examples include:

- "stabbed" becoming "blew up"
- EUR 4.9 million becoming "EUR 4. million"
- "vegan vegan" and "TV TV"
- Anthony Whealy Tripodi becoming "Anthonyalyaly Tripodi"
- Coulson/NotW becoming "Frankson/PKW"

The 500-pair run scored 25.02 BLEU and 53.22 chrF, close to the paper's full-test 25.2 BLEU. That score confirms the implementation path, but it does not establish GPT-level translation quality. BLEU and chrF do not detect all meaning changes or hallucinations.
