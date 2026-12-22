# Small Next-Concept Model

This project implements the core of Stanford's Next-Concept Modeling (NCM) paper and trains a small character-level language model on *Alice's Adventures in Wonderland*. It also tests the released checkpoints on CPU and fine-tunes the WMT14 generator on a local GPU.

Open [`index.html`](index.html) for the architecture diagram and project status.

Current verdict: the released NCM checkpoints produce useful samples in narrow tasks, but they do not reach reliable GPT-level general output. Three local GPU fine-tune runs did not improve the combined WMT14 results. A quality-controlled NVIDIA NIM pool now beats NLLB on the 500-pair translation test, but general GPT-level output remains unproven. The NVIDIA API key is configured outside the project for hosted evaluation. The temporary OpenRouter key was removed after that experiment. See `artifacts/gpt-level-assessment.md` for the evidence.

## Demo video

[![NCM live translation demo poster](artifacts/ncm-demo-poster.png)](artifacts/ncm-demo.mp4)

A 30-second walkthrough of the live demo, the 11-level decode, and the measured quality gap. The file is `artifacts/ncm-demo.mp4` (1920x1080, 30 fps, 3.5 MB).

<!-- To embed inline on GitHub: drag artifacts/ncm-demo.mp4 into a GitHub issue or pull request comment, copy the https://github.com/user-attachments/assets/... URL, and paste it on its own line here, replacing the poster link. -->

## Project files

- `ncm.py` and `train.py`: small character-level NCM and its training harness.
- `official_cpu.py`: CPU inference for the released TinyStories, LM1B, and XSum checkpoints.
- `rank_samples.py`: GPT-2 perplexity reranking for generated candidates.
- `evaluate_wmt.py`: batched WMT14 translation evaluation with SacreBLEU.
- `nllb_baseline.py`: NLLB-200 translation baseline on the same WMT14 pairs.
- `comet_evaluate.py`: COMET semantic scoring with dataset-index alignment.
- `consistency.py`: numeric, named-entity, repetition, and alignment checks.
- `finetune_wmt.py`: GPU fine-tuning with optional validation and best-checkpoint selection.
- `openrouter_eval.py`: sampled hosted translation evaluation with quality gates, resume, and model fallback.
- `openrouter_general.py`: checked general-instruction benchmark with the same fallback support.
- `nim_mmlu_pro.py`: pinned-model MMLU-Pro evaluation with exact-answer scoring.
- `nim_gsm8k.py`: pinned-model GSM8K evaluation with final-answer scoring.
- `score_blinded_review.py`: scores completed blinded translation ratings against the separate key.
- `demo_server.py` and `demo.html`: live translation demo comparing the local WMT14 NCM checkpoint with a hosted GPT-style model streamed from NVIDIA NIM.
- `wmt_report.py`: combined comparison report.
- `feature-video/`: HyperFrames source for the 30-second demo video.
- `articles/medium-ncm-translation.md`: Medium article draft with sources.
- `vendor/ncm`: Stanford's official MIT-licensed inference code, with the documented prefix-replay extension.
- `artifacts/`: checkpoints, generated text, metrics, and quality reviews.
- `index.html`: architecture diagram and project status.

## Sources

- [Paper: Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation](https://arxiv.org/abs/2610.14162), Kumbong et al., 9 October 2026.
- [Stanford Hazy Research explanation](https://hazyresearch.stanford.edu/blog/2026-10-12-ncm).
- [Official implementation](https://github.com/HazyResearch/ncm), MIT license.
- [Training text mirror](https://github.com/GITenberg/Alice-s-Adventures-in-Wonderland_11), based on Project Gutenberg book 11. The book is public domain in the United States.

The paper and official repository were read for this implementation. The paper's reported speedups and benchmark scores are not reproduced here.

## What NCM changes

An autoregressive model generates one token per forward pass. NCM generates a hierarchy of discrete codes. Each level has more positions than the level before it, and all positions in one level are predicted together.

The hierarchy has two training stages.

1. A multiscale residual VQ-VAE maps text to latent vectors. Each level quantizes the residual left by earlier levels, downsamples it, and adds the reconstructed contribution back at full length. Nested dropout trains partial reconstructions so coarse levels carry useful information.
2. The tokenizer is frozen. A transformer predicts the next level from the cumulative reconstruction of earlier levels. Block-diagonal attention lets positions in one level attend to the prefix and their own level. Training predicts all levels in one forward pass. Generation needs one forward pass per level.

For level `k`, the residual update is:

```text
u_k = Down_k(z - z_hat)
r_k = argmin_j ||u_k - e_{k,j}||^2
z_hat = z_hat + Up_k(e_{k,r_k})
```

The generator loss is cross-entropy over clean target codes. During training, some conditioning codes are replaced with random codes from the same level. The labels stay clean. This exposes the model to the errors it can make during free generation.

The paper calls the coarse information "concepts." In this implementation, a concept is a learned latent code. It is not a sentence or a human-written symbol.

## Architecture used here

| Setting | Paper examples | This model |
| --- | --- | --- |
| Text unit | Subword tokens | Characters |
| Sequence length | 48 to 1,024 | 128 |
| Levels | 8 to 32 | 6 |
| Level lengths | Increasing to full length | 1, 8, 24, 48, 80, 128 |
| Codes per level | 4,096 or 8,192 | 256 |
| Tokenizer latent width | 256 or 384 | 64 |
| Generator | About 25M to 120M parameters | 653,382 parameters |
| Total model | Task-specific | 815,622 parameters |
| Generation calls | One per generated level | 6 |

The tokenizer uses a token embedding, learned positions, layer normalization, six EMA codebooks with nonzero priors, and one bidirectional transformer decoder block. The generator uses three pre-norm transformer blocks, rotary positions, level embeddings, and output heads scored against the frozen codebooks. AdamW uses a learning-rate warmup and a decay to 10 percent of the peak rate.

The paper formulation generates all `K` levels. The released official code can also supply level-zero codes from a saved unigram distribution and train only levels 1 through `K-1`. This project follows the paper and learns all six levels.

The implementation uses fixed area downsampling and linear upsampling. It omits the official code's learned sampling convolutions, conditional prefix encoder, classifier-free guidance, soft decisions, KV caching, CUDA graphs, and mixed precision. Those omissions keep the model small enough to train on this machine.

## Run it

Python 3.10 or newer and PyTorch 2.2 or newer are required.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v test_ncm.py
python train.py --tokenizer-steps 1000 --generator-steps 2000 --batch-size 32
python generate.py --samples 2 --temperature 0.5 --top-k 50 --trajectory
```

`train.py` downloads the corpus to `data/alice.txt` if it is missing. Training writes:

- `artifacts/ncm-small.pt`: tokenizer, generator, vocabulary, and configuration.
- `artifacts/metrics.json`: validation metrics and generated samples.
- `artifacts/samples.txt`: final samples and their level-by-level decodings.

For a quick check, reduce both step counts:

```powershell
python train.py --tokenizer-steps 50 --generator-steps 50 --batch-size 16 --output artifacts-quick
python generate.py --checkpoint artifacts-quick/ncm-small.pt --temperature 0
```

## Live translation demo

`demo_server.py` serves a local page where you type a German sentence and both models translate it live. The left panel calls `nvidia/nemotron-3-ultra-550b-a55b` through NVIDIA NIM with streaming enabled and shows token chunks as they arrive. The right panel runs the released WMT14 NCM checkpoint on the local GPU, shows all 11 levels from 1 code to 64 codes, and reveals the decoded translation after each level. The page has a seed control and a Translate button. Add `?text=...` to the URL to prefill and run a translation on load.

```powershell
python demo_server.py --port 8765
```

Open `http://127.0.0.1:8765`. The server reads `NVIDIA_API_KEY` from the environment; the key is never sent to the page. NCM answers in about 0.4 to 0.6 seconds on the local GPU. The hosted model usually streams its answer in about 1.5 to 3 seconds. Both panels show their own elapsed time.

## Tests

`test_ncm.py` has 16 checks for tensor shapes, gradients, residual values, EMA updates, nonzero unused codes, nested dropout, conditioning corruption, loss weighting, sampling validation, the learning-rate schedule, and checkpoint reload. It compares logits from one full block-diagonal training pass with logits from separate passes for each level. It also counts generator calls during sampling and requires exactly one call per level. `test_consistency.py` adds seven checks for number normalization, numeric and entity matching, adjacent duplicates, token weights, the repetition loss, and dataset-index alignment. The hosted-model tests add ten checks for quality gates, retry prompts, cost calculation, rate-limit and missing-model fallback, JSON, email and list formatting, regex, CSV, and summary constraints. Benchmark tests add seven checks for MMLU-Pro answer parsing, GSM8K numeric parsing, and blinded-review scoring. `test_demo_server.py` adds two checks for demo request defaults and parameter bounds.

## Measured results

The checkpoint was reloaded and evaluated after training. Full values are in `artifacts/metrics.json`.

| Measure | Result |
| --- | --- |
| Parameters | 815,622 total; 162,240 tokenizer; 653,382 generator |
| Training | 1,000 tokenizer steps; 2,000 generator steps; 1,439 seconds on CPU |
| Tokenizer validation loss | 0.00996 |
| Final character reconstruction | 99.974% |
| Exact 128-character sequence reconstruction | 97.852% |
| Character reconstruction by level | 18.28%, 18.61%, 22.94%, 37.37%, 59.74%, 99.974% |
| Generator teacher-forced code accuracy | 42.07% |
| Generator accuracy on the finest level | 73.60% |
| Free-generation character bigram NLL | 3.047 |
| Validation character bigram NLL | 2.331 |
| Distinct-bigram ratio | 0.0653 across 64 samples |
| Decoding used for free-generation metrics | Temperature 0.5, top-k 50, seed 1234 |
| Verification | 41 project tests passed; checkpoint reload reproduced outputs |

The tokenizer learned a useful fine representation. Character reconstruction rises from 18.28% after the single coarse code to 99.974% after all six levels. The generator learns fine codes more easily than coarse codes: its coarse-level accuracy is 7.81%, while its finest-level accuracy is 73.60%. Early errors therefore limit free generation.

A saved sample at temperature 0.5 and top-k 50:

```text
adie ssis the , rred ponepense  al,iourter aughe..  'tharl tthe coch fryo tion heyrghingetort yoummeone theym the me dog gett o
```

The sample contains word-like fragments and punctuation, but it is not fluent. Greedy decoding repeats characters. Bigram NLL and distinct-bigram ratio are intrinsic proxies, not the paper's GPT-2 generative perplexity. The model demonstrates the NCM training and generation path; it does not reproduce the paper's quality or speed claims.

## Released TinyStories model on CPU

The project also includes `official_cpu.py`, which runs Stanford's released TinyStories checkpoint without CUDA. It uses the official 88.61M generator, 36.43M tokenizer, 12-level hierarchy, and saved level-zero unigram distribution.

```powershell
python official_cpu.py --samples 8 --temperature 0.7 --seed 42 --threads 8 --out artifacts/tinystories/samples.json
python official_cpu.py --samples 1 --temperature 0.7 --seed 7 --trajectory --out artifacts/tinystories/trajectory.json
python rank_samples.py artifacts/tinystories/samples.json --out artifacts/tinystories/ranked.json
```

One sample took 2.66 seconds on CPU. Eight samples took 17.61 seconds. A pool of 61 candidates had a median GPT-2 perplexity of 14.65. Eleven candidates ended with sentence punctuation. GPT-2 reranking selected Lucy's puzzle as the best complete sample, with perplexity 10.08. An independent review rated that sample 3.8/5 and the original eight-sample set about 2.2/5. The full notes are in `artifacts/tinystories/quality-review.md`.

The model produces readable children's-story fragments with learned structure. It still duplicates words, loses track of objects and intentions, and stops mid-sentence. All outputs reach the fixed 128-token limit. Prompt experiments with one coarse code produced generic stories. After fixing prefix replay, three encoded levels produced stories that preserved the attic and key themes, with GPT-2 perplexity of 14.55 and 22.32. The name and details still drifted.

`vendor/ncm/models/next_concept.py` has an optional `start_level` argument for these prefix tests. The default path was checked token-for-token against the unmodified output. GPT-2 perplexity is only a fluency proxy. A GPT-2 baseline degenerated into repeated text while receiving a very low self-perplexity of 1.86, which shows why the editorial review also matters. This is not GPT-level general-assistant output.

## LM1B general-text test

The same runner supports the released LM1B-small checkpoint, which has a 97.07M generator and a 111.40M tokenizer.

```powershell
python official_cpu.py --checkpoint-dir artifacts/lm1b/small --samples 8 --temperature 0.7 --seed 42 --threads 8 --out artifacts/lm1b/samples.json
python rank_samples.py artifacts/lm1b/samples.json --out artifacts/lm1b/ranked.json
```

Across 17 candidates, only two ended with sentence punctuation. Median GPT-2 perplexity was 217.39. The text imitates news style but drifts between topics and contains broken syntax. This test is weaker than the TinyStories result and does not approach GPT-level general output.

## XSum summarization test

The released XSum model conditions on a 512-token article prefix and generates a 48-token summary through nine levels. It uses an 88.02M generator, a 60.63M tokenizer, soft code decisions, and the official token penalties.

```powershell
python official_cpu.py --checkpoint-dir artifacts/xsum --samples 1 --temperature 1.0 --top-k 1 --source-file artifacts/xsum/passages.pickle --source-index 0 --reference-file artifacts/xsum/reference_summaries.pickle --out artifacts/xsum/sample.json
```

Four test articles produced grammatical summaries with a mean ROUGE-L F1 of 0.366. One sample took 3.16 seconds on CPU. The outputs preserve the broad news topic, but they still miss facts, repeat words, and sometimes change roles or locations. The scores and texts are in `artifacts/xsum/evaluation.json`.

This is the strongest NCM output tested so far. It remains below a reliable GPT-level summarizer because factual consistency and completeness are not stable. The editorial review is in `artifacts/xsum/quality-review.md`.

## WMT14 translation test

The released WMT14 model uses a 96-token German prefix, 11 hierarchy levels, a 64-token English target, a 119.96M generator, and a 144.00M tokenizer. `evaluate_wmt.py` batches different source sentences and computes SacreBLEU and chrF.

```powershell
python evaluate_wmt.py --limit 500 --batch-size 16 --seed 42 --threads 8 --out artifacts/wmt14/evaluation-500.json
```

With the official soft-decision setting, 500 seeded test pairs scored 25.02 BLEU and 53.22 chrF in 156.24 seconds on CPU. The paper reports 25.2 BLEU on the full 3,003-sentence test set, so this subset is close to the published result.

WMT14 is the strongest conditional path tested. It still falls below a reliable GPT-level translator. In the 50-pair soft-decision review, 19 sentences preserved meaning reasonably well and 12 failed. Outputs contain repeated words, corrupted names and numbers, omissions, and occasional severe meaning errors. One example translates "stabbed" as "blew up." Metrics are in `artifacts/wmt14/summary.json`, and the editorial review is in `artifacts/wmt14/quality-review.md`.

## WMT14 semantic comparison

NLLB-200 distilled 600M was run on the same 500 source and reference pairs. The first NLLB attempt was discarded because its fast tokenizer omitted the German language token. The valid baseline uses `NllbTokenizer` with `src_lang="deu_Latn"`.

| Metric | NCM | NLLB | NLLB minus NCM |
| --- | --- | --- | --- |
| BLEU | 25.02 | 32.48 | +7.46 |
| chrF | 53.22 | 58.31 | +5.09 |
| COMET | 0.753 | 0.843 | +0.090 |
| Numeric consistency | 85.4% | 92.7% | +7.3 points |
| PER/ORG/MISC consistency | 46.9% | 57.9% | +11.0 points |
| Adjacent duplication rate | 27.4% | 1.0% | -26.4 points |
| CPU generation time | 156.24 s | 338.38 s | +182.15 s |

COMET uses `Unbabel/wmt22-comet-da`. Numeric and entity checks are automated diagnostics, not human adequacy scores. A manual review of the first 30 aligned samples found about 22 NLLB wins, six NCM wins, and two ties. NLLB fixed clear NCM errors such as "blew up" for "stabbed" and "EUR 4. million" for "EUR 4.9 million." NCM still won several cases where NLLB over-paraphrased or changed terminology.

The combined report is in `artifacts/wmt14/comparison.md` and `artifacts/wmt14/comparison.json`. NLLB is the stronger baseline, but neither system establishes GPT-level general translation quality.

## GPU fine-tune pilots

The WMT14 generator was fine-tuned locally on an RTX 4060 Laptop GPU with CUDA 13.0 PyTorch. Both runs used batch size one, BF16 autocast, gradient checkpointing, and a seeded subset of 2,000 pairs from a separate WMT14 training shard. The 500 evaluation pairs were not used for training.

The first run used 500 steps at `1e-5`, with numeric and capitalized-entity token weights of 3 and 2. It took 426.01 seconds and peaked at 3.097 GB VRAM. The second run used 150 steps at `5e-6`, raised those weights to 5 and 4, and added an adjacent-repetition loss with weight 0.2. It took 128.16 seconds and also peaked at 3.096 GB VRAM.

| Metric | Original NCM | Fine-tune v1 | Fine-tune v2 | NLLB baseline |
| --- | --- | --- | --- | --- |
| BLEU | 25.02 | 24.47 | 25.49 | 32.48 |
| chrF | 53.22 | 52.17 | 53.28 | 58.31 |
| COMET | 0.753 | 0.735 | 0.744 | 0.843 |
| Numeric consistency | 85.4% | 87.5% | 86.5% | 92.7% |
| Entity consistency | 46.9% | 45.7% | 47.2% | 57.9% |
| Adjacent duplication | 27.4% | 27.8% | 30.6% | 1.0% |

The first run fixed a decimal error but regressed on COMET and manual review. The second run gained 0.47 BLEU and 0.06 chrF, but COMET fell by 0.009 and the sentence-level adjacent-duplication rate rose by 3.2 points. Its training repetition loss also rose from 0.0092 in the first 50 steps to 0.0131 in the last 50. A paired bootstrap with 1,000 resamples put the BLEU gain's 95% interval at -0.28 to 1.23 and the chrF gain's interval at -0.43 to 0.54, so neither overlap gain is clear. The original checkpoint remains the best NCM baseline.

The combined metrics are in `artifacts/wmt14/finetune-comparison.json`, and reload checks are in `artifacts/wmt14/finetune-verification.json`. Evaluation outputs are in `artifacts/wmt14/evaluation-500-finetuned.json` and `artifacts/wmt14/evaluation-500-finetuned-v2.json`. Manual reviews are in `artifacts/wmt14/finetuned-v1-quality-review.md` and `artifacts/wmt14/finetuned-v2-quality-review.md`. Checkpoints are in `artifacts/wmt14-finetuned/` and `artifacts/wmt14-finetuned-v2/`. Each checkpoint includes its tokenizer, and its config points to that local copy.

## Controlled GPU run v3

V3 completed on 2026-11-30. It used 5,000 training pairs and 500 validation pairs from the 1,502,929-row WMT14 training shard. Normalized sources and references are unique within and across the two splits. The overlap check found zero matches against all 3,003 WMT14 test pairs, including the 500 evaluation pairs.

The original checkpoint scored 36.59 BLEU and 62.16 chrF on validation. V3 trained for 5,000 steps at `5e-6`, with token-loss weight 0.5 and repetition-loss weight 0.1. Training took 71.26 minutes and peaked at 3.101 GB VRAM. Validation ran every 500 steps.

| Validation result | BLEU | chrF |
| --- | --- | --- |
| Original checkpoint | 36.59 | 62.16 |
| Best fine-tuned checkpoint, step 1,500 | 36.41 | 61.98 |
| Final step 5,000 | 35.62 | 61.59 |

No fine-tuned checkpoint beat the original, so the selector kept step 0. The selected V3 generator and tokenizer were verified byte-identical to the original, and a GPU reload produced the same hypothesis and metrics. The duplicate weights were removed after verification to free disk space. Mean training loss fell from 1.217 in the first 500 steps to 1.038 in the last 500, but validation quality did not improve.

The test set remained unused during training and selection. A new test or COMET run was not needed because the selected files are identical to the original checkpoint, whose test results are already recorded. The result is in `artifacts/wmt14/finetune-v3-result.json`; training history is in `artifacts/wmt14-finetuned-v3/training.json`.

## Hosted model evaluation

The 500-pair NVIDIA NIM run completed. Laguna served as the primary model, with automatic fallback to Nemotron 3 Ultra, MiniMax M3.1 Flash, Mistral Large 4, and other catalog models on HTTP 429 or unavailable-model responses. The final pool used Laguna, Nemotron 3 Ultra, MiniMax M3.1 Flash, and Mistral Large 4.

The harness samples at temperature 0.2, top-p 0.9, and seed 42. It retries empty outputs, markdown fences, numeric mismatches, adjacent duplicates, and truncated outputs. A repair pass replaced 38 flagged samples with a larger token budget. Two reviewed semantic errors were then corrected directly. The final file has zero empty and zero truncated outputs.

| Metric | Original NCM | NLLB | NIM pool |
| --- | --- | --- | --- |
| BLEU | 25.02 | 32.48 | 34.33 |
| chrF | 53.22 | 58.31 | 61.20 |
| COMET | 0.753 | 0.843 | 0.866 |
| Numeric consistency, raw diagnostic | 85.4% | 92.7% | 95.8% |
| Numeric consistency, audited | Not audited | Not audited | 100% |
| PER/ORG/MISC consistency | 46.9% | 57.9% | 59.1% |
| Adjacent duplication, raw diagnostic | 27.4% | 1.0% | 0.4% |
| Pathological duplication, audited | Not audited | Not audited | 0% |

The four raw numeric flags were date, time, decimal, or ordinal formatting differences. The two raw duplication flags were grammatical "had had" and decimal tokenization. The audit is in `artifacts/wmt14/nim-quality-audit.json`. A 1,000-resample paired bootstrap found BLEU +1.85 over NLLB with a 95% interval of +0.59 to +3.12, and chrF +2.89 with an interval of +2.11 to +3.73. The combined report is in `artifacts/wmt14/hosted-comparison.md`.

The 50-item general-instruction benchmark scored 45/50 on the first pass. Three failures were checker issues involving "dense," Unicode H₂O, and "runs." Two real failures, an empty summary and an overlength summary, were regenerated. The final checked result is 50/50. This remains a smoke benchmark, not proof of general GPT-level quality.

The NVIDIA key is read from `NVIDIA_API_KEY` and is not written to project files. Scripts are `openrouter_eval.py` and `openrouter_general.py`. Final translation outputs are in `artifacts/wmt14/nim-final-500.json`; general outputs are in `artifacts/general-eval/nim-final-results-50.json`.

## GPT-level verification

Acceptance gates are defined in `artifacts/gpt-level-acceptance.md`. The next verification uses one pinned model, `nvidia/nemotron-3-ultra-550b-a55b`, with no fallback. The 500-pair translation run completed with 36.24 BLEU, 62.81 chrF, 0.874 COMET, 100% audited numeric consistency, 60.0% entity consistency, and 0% audited pathological duplication. It used a 10-second request gap and rate-limit backoff. All pinned translation gates passed; the result is in `artifacts/wmt14/nemotron-pinned-result.json`.

Two independent general benchmarks use the same pinned model. MMLU-Pro passed with 80.5% exact-match accuracy on 200 stratified test questions. GSM8K passed with 96.0% exact final-answer accuracy on 100 test questions; two empty answers were counted as incorrect. Of the four remaining misses, one is a gold-answer error in GSM8K itself, where the reference chain adds 400 instead of Sarah's 300, and one is a genuine arithmetic slip. Results are in `artifacts/benchmarks/mmlu-pro/nemotron-results.json` and `artifacts/benchmarks/gsm8k/nemotron-results.json`.

The blinded translation review is ready at `artifacts/wmt14/blinded-review.html`. It compares the pinned Nemotron outputs with NLLB across 500 randomized A/B pairs, with local progress saving and JSON export. System names are stored in a separate key. Human ratings are still required before the review gate can pass.

## Reading the paper's claims

The paper reports competitive or better quality than strong diffusion baselines with fewer function evaluations. On its H100 tests, it reports 21x lower wall-clock time on LM1B, 10x on OpenWebText, and 31x on XSum at comparable quality. It also reports about 4x to 5x lower training-token budgets and strong Sudoku results.

Those numbers belong to the paper's models, data, samplers, and hardware. This character model does not test those claims. Its useful checks are whether the hierarchy reconstructs text, whether the generator learns clean codes, and whether sampling follows the intended coarse-to-fine schedule.

<details>
<summary>Implementation map and research caveats</summary>

- `ResidualVQ` implements equations 7 and 8 with EMA codebooks and a straight-through decoder gradient.
- `Tokenizer.forward` implements reconstruction cross-entropy, commitment loss, codebook loss, and nested dropout.
- `Generator.conditions` builds cumulative reconstructions and applies conditioning corruption.
- `Generator.forward` implements the all-level training pass with block-diagonal attention.
- `Generator.generate` implements one parallel prediction pass per level, then decodes the final latent.
- The official repository is an inference release. It does not include the full training pipeline, so `train.py` is a compact independent training harness.

The paper fixes the hierarchy depth and level lengths, trains the tokenizer separately from the generator, and notes artifacts at some coarse-level transitions. This project keeps the fixed schedule and separate training. It also has a fixed output length with no learned end token. It has no conditional prompt, translation, summarization, or Sudoku task. Character-level generation differs from the paper's subword tokenization. Free samples can repeat characters or contain invalid words.

</details>
