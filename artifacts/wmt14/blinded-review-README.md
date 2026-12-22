# Blinded translation review

The review compares the pinned Nemotron outputs with NLLB across the same 500 WMT14 pairs. A and B are randomized. System names are stored in `blinded-review-key.json`, which is not loaded by the review page.

## Complete the review

1. Open `blinded-review.html` in Chrome.
2. Rate adequacy for A and B from 1 to 5.
3. Mark severe meaning errors when numbers, entities, negation, or key facts change.
4. Choose A, B, Tie, or Both bad.
5. Continue until the page shows 500/500 rated.
6. Select Export labels JSON and save `blinded-review-labels.json` in this folder.

Do not open the key file until all ratings are complete.

## Score the review

```powershell
python score_blinded_review.py --labels artifacts/wmt14/blinded-review-labels.json --out artifacts/wmt14/blinded-review-score.json
```

The scorer reports mean adequacy, severe-error rates, preference counts, NIM win rate, and a bootstrap interval for the adequacy difference. It applies the gates in `artifacts/gpt-level-acceptance.md`.
