# GPT-level output assessment

Verdict: the local target was not met. The released NCM checkpoints produce useful samples in narrow tasks, but they do not provide reliable GPT-level general output. A pinned hosted model, `nvidia/nemotron-3-ultra-550b-a55b`, now passes every automated gate in `artifacts/gpt-level-acceptance.md`. The blinded human translation review is the only open requirement, so the GPT-level claim is not yet made.

| Test | Model | Evidence | Result |
| --- | --- | --- | --- |
| TinyStories generation | 88.61M generator, 36.43M tokenizer | 61 candidates; best complete GPT-2 perplexity 10.08; editorial rating 3.8/5 | Coherent simple story, narrow domain |
| TinyStories prompting | Same model with three encoded prefix levels | Attic and key themes preserved after replay fix; name and details drifted | Partial prompt control |
| LM1B generation | 97.07M generator, 111.40M tokenizer | 17 candidates; median GPT-2 perplexity 217.39; two complete endings | Incoherent topic drift |
| XSum summarization | 88.02M generator, 60.63M tokenizer | Four articles; mean ROUGE-L 0.366 | Concise but often ungrounded or incomplete |
| WMT14 translation | 119.96M generator, 144.00M tokenizer | 500 pairs; 25.02 BLEU; 53.22 chrF; COMET 0.753 | Near the paper's BLEU, but NLLB is stronger on all quality metrics |
| WMT14 GPU fine-tune v1 | Same generator, 500 steps on 2,000 training pairs | 24.47 BLEU; 52.17 chrF; COMET 0.735; 27.8% adjacent duplication | Regression |
| WMT14 GPU fine-tune v2 | Same generator, 150 steps with stronger consistency and repetition losses | 25.49 BLEU; 53.28 chrF; COMET 0.744; 30.6% adjacent duplication | Small overlap gains, semantic and repetition regression |
| WMT14 controlled run v3 | Same generator, 5,000 steps on 5,000 disjoint training pairs | Validation baseline 62.16 chrF; best fine-tune 61.98; original selected | No validation improvement |
| Hosted NVIDIA NIM pool | Laguna with Nemotron, MiniMax, and Mistral fallbacks | 500 pairs; 34.33 BLEU; 61.20 chrF; COMET 0.866; 59.1% entity consistency | Stronger than NCM and NLLB on this translation test |
| General-instruction smoke | Same NIM pool | 50 checked items; 45/50 first pass; 50/50 final after checker corrections and two repairs | Promising but too small for a GPT-level claim |
| Pinned Nemotron translation | `nvidia/nemotron-3-ultra-550b-a55b`, no fallback | 500 pairs; 36.24 BLEU; 62.81 chrF; COMET 0.874; 60.0% entity consistency; no empty or truncated output | Passes every translation gate |
| MMLU-Pro | Same pinned model | 200 stratified test questions; 80.5% exact-match accuracy; six empty answers counted as wrong | Above the 70% gate |
| GSM8K | Same pinned model | 100 test questions; 96.0% exact final-answer accuracy; two empty answers counted as wrong | Above the 90% gate |
| CPU regression | Official code plus prefix extension | Default TinyStories token IDs identical to baseline; 41 project tests pass | Runner verified |

The strongest output is the TinyStories story in `tinystories/best.txt`. WMT14 is the strongest measured NCM task result and nearly matches the paper's full-test BLEU, but manual review found repetition, corrupted names and numbers, omissions, and severe substitutions such as "stabbed" becoming "blew up." NLLB-200 scored 32.48 BLEU, 58.31 chrF, and 0.843 COMET on the same 500 pairs, versus NCM's 25.02, 53.22, and 0.753. NLLB also had better numeric and entity consistency and much less repetition.

The first two GPU fine-tunes used training pairs from a separate shard and left the 500 evaluation pairs untouched. The first run regressed on BLEU, chrF, and COMET. The second run gained 0.47 BLEU and 0.06 chrF, but COMET fell from 0.753 to 0.744 and adjacent duplication rose from 27.4% to 30.6%. A 1,000-resample paired bootstrap did not establish a clear BLEU or chrF gain. Numeric and entity consistency improved slightly, which did not offset the semantic and repetition regressions. The released checkpoint remains the best NCM baseline.

The controlled v3 run used 5,000 disjoint training pairs, 500 validation pairs, and validation chrF for checkpoint selection. The 500 test pairs remained unused. No fine-tuned checkpoint beat the original validation score, so the selector kept step 0. The selected generator and tokenizer were verified byte-identical to the original, and a GPU reload matched its output. The duplicate weights were then removed.

The hosted NVIDIA NIM pool used Laguna first and switched to Nemotron, MiniMax, or Mistral on rate limits. After quality gates and targeted repairs, it scored 34.33 BLEU, 61.20 chrF, and 0.866 COMET on the same 500 pairs. It also reached 59.1% entity consistency, 95.8% raw numeric consistency, and 0.4% raw adjacent duplication. Manual audit found the remaining numeric and duplication flags were formatting or tokenization artifacts. A separate 50-item general-instruction smoke test scored 45/50 on its first pass and 50/50 after three checker corrections and two summary repairs.

The pinned run repeated the translation test with one model, no fallback, and no repairs. It scored 36.24 BLEU, 62.81 chrF, and 0.874 COMET. A paired bootstrap with 1,000 resamples put its BLEU gain over NLLB at 3.76, with a 95% interval of 2.38 to 5.06, and its chrF gain at 4.50, with an interval of 3.71 to 5.37. All six automated quality flags were audited as formatting or tokenization artifacts, so audited numeric consistency is 100% and audited pathological duplication is 0%. The gate record is in `artifacts/wmt14/nemotron-pinned-result.json`.

MMLU-Pro used 200 stratified test questions and scored 80.5%. GSM8K used 100 test questions and scored 96.0%. Six MMLU-Pro answers and two GSM8K answers were empty and were counted as wrong, so neither score is inflated by parsing rules. One GSM8K miss is a gold-answer error in the dataset itself, where the reference chain adds 400 in place of Sarah's 300.

Blocker: the blinded human review is not done. All automated gates pass, but the claim also requires human adequacy ratings on the same 500 pairs, and no reviewer has rated them yet. The review page is `artifacts/wmt14/blinded-review.html`, and the scorer is `score_blinded_review.py`. Even when it passes, the result applies to the pinned hosted model, not to the 120M local NCM translator, which remains below GPT level. The NVIDIA API key is configured outside the project. The temporary OpenRouter key was removed. GPT-2 perplexity remains a fluency proxy only; a GPT-2 baseline degenerated while receiving self-perplexity 1.86.
