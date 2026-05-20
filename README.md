# Module 7 Week B — Integration Task: Summarization & Integrated Evaluation Report

This is the starter repo for the Module 7 Week B Integration Task. **The integrated evaluation report you produce here is the M7 deliverable.**

The full integration guide is at <a href="https://levelup-applied-ai.github.io/aispire-14005-pages/modules/module-7/496c1c2b" target="_blank">the integration guide page</a> — read it first.

## Quick start

```bash
pip install -r requirements.txt
make summarize    # runs full pipeline; first run downloads ~250 MB
```

The first call to `pipeline("summarization", ...)` downloads the model. Plan ~3 minutes for the first run; subsequent runs use cached weights. The full evaluation on 120 articles completes in ~6–8 minutes on CPU after the model is cached.

## What this evaluation runs

This integration applies a **pre-trained encoder–decoder summarization model**, [`sshleifer/distilbart-cnn-6-6`](https://huggingface.co/sshleifer/distilbart-cnn-6-6) (a distilled BART variant fine-tuned on the CNN/DailyMail corpus), to 120 tech / entertainment news articles and scores its abstractive summaries against the editor-authored reference summaries that ship with the dataset. The model id is resolved by `get_summarizer_model_name()` in [`summarize.py`](summarize.py): it returns the value of the `SUMM_MODEL_FOR_CI` environment variable when set (used by the autograder smoke test) and defaults to `sshleifer/distilbart-cnn-6-6` otherwise. The model weights (~250 MB) are downloaded from the Hugging Face Hub on first run and cached locally — **no model file is checked into this repo**.

The evaluation corpus is the M6-curated 120-article subset of the tech / entertainment / digital-culture news pool in `data/tech_news_articles.csv` (1,033 articles total, sourced from [`glnmario/news-qa-summarization`](https://huggingface.co/datasets/glnmario/news-qa-summarization)). Reference summaries for the 120 evaluated articles live in `data/tech_news_summaries_reference.csv`; these are the CNN editor-authored bullet-point summaries from the source dataset and are the ground truth against which ROUGE-1, ROUGE-2, and ROUGE-L F1 are computed (with stemming enabled, via [`rouge-score`](https://pypi.org/project/rouge-score/)). Beam search with `num_beams=4` and `do_sample=False` is used for deterministic generation so a re-run reproduces the same predictions.

## Re-running the evaluation

After `pip install -r requirements.txt`, run:

```bash
make summarize    # full 120-article evaluation → summary_predictions.csv + summary_metrics.json
make smoke        # 3-row CI smoke fixture; verifies the pipeline runs end-to-end
make clean        # remove generated outputs
```

`make summarize` produces `summary_predictions.csv` (one row per article with reference, prediction, and per-summary ROUGE-1/2/L F1) and `summary_metrics.json` (aggregate ROUGE means plus `n` and `model`). Aggregate ROUGE numbers reported in [`integrated-evaluation-report.md`](integrated-evaluation-report.md) are read from this JSON file.

## What you will produce

Committed:
- `summarize.py` — your implementation
- Updated `README.md` — 1–2 paragraphs documenting model id, corpus version, re-run command (this section is the template; replace it)
- `summary_predictions.csv` — 120 rows with reference, predicted, and per-summary ROUGE
- `summary_metrics.json` — aggregate ROUGE-1/2/L F1
- `integrated-evaluation-report.md` — six-section integrated report (the M7 deliverable). Includes an optional Section 7 (Challenge Extensions) for learners completing challenge tiers — see the integration's learner guide.

**No model file** — pre-trained model loads from Hugging Face Hub at runtime.

## Data

- `data/tech_news_articles.csv` — 1,033 tech / entertainment / digital-culture news articles, curated from <a href="https://huggingface.co/datasets/glnmario/news-qa-summarization" target="_blank">glnmario/news-qa-summarization</a>. The full pool is here for inspection and stretch use; the integration evaluates on the 120-article subset that has reference summaries.
- `data/tech_news_summaries_reference.csv` — 120 reference summaries (one per evaluated article), shipped with the curated dataset (CNN editor-authored summaries from the source dataset).
- `data/tiny_articles_smoke.csv` + `data/tiny_refs_smoke.csv` — 3-row CI smoke fixtures (articles and references in separate files, matching the real-data schema).

## Make targets

```bash
make summarize    # full pipeline against the 120-article evaluation set
make smoke        # CI-only target — 3-row fixture
make clean        # remove generated outputs
```

## Submission

Open a Pull Request from your working branch into `main`. The autograder runs `make smoke` against the 3-row fixture and validates artifact schemas. PR description requirements are in the integration guide.

---

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.
