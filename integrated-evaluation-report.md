# Module 7 Integrated Evaluation Report — Fine-Tuning vs. Pre-Trained Inference

> The Module 7 deliverable. Synthesizes Lab 7A (fine-tuning a sentiment classifier), Integration 7A (the same fine-tuned classifier applied out-of-domain), Lab 7B (pre-trained extractive QA), and Integration 7B (pre-trained abstractive summarization — this repo).

The summarization numbers in this report are read from `summary_metrics.json` in this repo (`make summarize` on 120 tech / entertainment news articles, model `sshleifer/distilbart-cnn-6-6`). The Lab 7A and Lab 7B numbers are pasted from the metrics files produced in those prior labs and verified to match the values below.

---

## 1. Comparison Table

| Task | Approach | Model | Training cost | Inference cost | Quality metric | Value |
|---|---|---|---|---|---|---|
| Sentiment classification (Lab 7A) | Fine-tuning | DistilBERT | ~30 min CPU + ~3K labels | ~50 ms / example | Macro-F1 | **0.58** (accuracy 0.58) |
| Domain transfer of fine-tuned classifier (Integration 7A) | Fine-tuned model on out-of-domain tech news | (same DistilBERT) | already trained | ~50 ms / example | Domain-shift judgment | qualitative — degraded; see Findings |
| Extractive QA (Lab 7B) | Pre-trained inference | `distilbert-base-cased-distilled-squad` | 0 | ~50 ms / example | EM / token-F1 | **EM = 0.34 / token-F1 = 0.46** (n = 1000) |
| Abstractive summarization (Integration 7B) | Pre-trained inference | `sshleifer/distilbart-cnn-6-6` | 0 | ~3 sec / example | ROUGE-1 / ROUGE-2 / ROUGE-L F1 | **0.37 / 0.16 / 0.27** (n = 120) |

> All values are read directly from the corresponding metrics files: Lab 7A `metrics.json` (`accuracy = 0.5833`, `macro_f1 = 0.5810`), Lab 7B `qa_metrics.json` (`em = 0.342`, `f1 = 0.4574`, `n = 1000`), Integration 7B `summary_metrics.json` (`rouge1 = 0.3688`, `rouge2 = 0.1585`, `rougeL = 0.2665`, `n = 120`). Rounded to two decimals in the table.

## 2. Findings

- **Fine-tuning is the only approach that produced a task-specific number on its target task, but the number itself is modest (macro-F1 = 0.58, accuracy = 0.58 on a 3-class problem).** The Lab 7A per-class numbers show *why*: the classifier is highly imbalanced internally — neutral has precision = 1.00 but recall = 0.40 (it correctly identifies only 40% of true neutrals, but every neutral prediction it does make is right), while negative has precision = 0.40 with recall = 1.00 (it over-predicts negative on almost everything). In other words, the model learned to default to "negative" and only commits to "neutral" when very confident; the 0.58 macro-F1 is the price of that imbalance. Training cost was ~30 min CPU plus the manual labelling of ~3K reviews. Pre-trained inference (the QA and summarization tracks) costs nothing to train but cannot match a task-specific fine-tune on the task it was trained for — even at a 0.58 baseline.
- **Domain shift broke the fine-tuned classifier in the predictable direction.** Carrying the Lab 7A DistilBERT classifier to the tech-news corpus (Integration 7A) collapsed predictions toward the negative class even more aggressively than in-domain — the same "default to negative" tendency that the precision/recall table flagged on app reviews compounds on prose the model has never seen, where neutral declarative news writing gets routed to negative because the lexical signal is unfamiliar. This is the canonical fine-tuning failure mode: a model that learned the lexical and stylistic signal of short user-written reviews cannot generalise to long-form CNN-style prose without re-training.
- **Pre-trained extractive QA delivered EM = 0.34 / token-F1 = 0.46 on n = 1000 questions with zero training cost.** The token-F1 sitting ~12 points above EM is the expected pattern — the extracted answer span is often *almost* right (correct entity, wrong span boundaries; correct date, extra surrounding token) — and the gap is the part of the quality picture EM hides on its own. The headline EM of 0.34 means that on a randomly chosen question, the model produces a string-identical answer to the gold span roughly one third of the time; usable for an assistive surface where a human reads the article anyway, far below the bar for unattended high-stakes extraction.
- **Abstractive summarization scored ROUGE-1 / 2 / L = 0.37 / 0.16 / 0.27 on 120 articles, also at zero training cost.** These are unremarkable numbers in absolute terms — but the model is a 6-layer distilled BART trained on CNN/DailyMail, and the evaluation corpus is the same domain. The interesting finding is what the ROUGE numbers *don't* say: per-article ROUGE-L ranged from 0.08 to 0.62 (an 8× spread), and at least one of the low-ROUGE cases is a *reference-summary mismatch* in the dataset itself rather than a model failure (see §3 Example C). ROUGE penalises the model for being faithful to the article when the reference is wrong.
- **Different metric, different signal.** Macro-F1 (Lab 7A) is a balance-aware quality number that punishes class collapse; EM (Lab 7B) is a strict string-match number that hides near-misses; ROUGE (Integration 7B) is an n-gram-overlap number that ignores faithfulness. None of these three metrics tells you the same thing — and a production decision built on the wrong metric will mislead. This is the point that §3 (Faithfulness Check) and §6 (Limits of the Evaluation) press on.

## 3. Faithfulness Check

Three summaries drawn from `summary_predictions.csv` — one high-ROUGE, one mid-ROUGE, one low-ROUGE — to put ROUGE's silence on faithfulness on the page concretely.

### Example A — high ROUGE (`NEWS_0079`)

> **Article excerpt:** "Reality TV star Heidi Pratt was hospitalized Saturday in Costa Rica, her publicist confirmed. … Pratt, star of MTV's 'The Hills,' has been competing on NBC's 'I'm a Celebrity ... Get Me Out of Here,' a reality show about surviving the jungle. Pratt and her husband, Spencer, tried to quit the show earlier in the week, but later decided to return."
>
> **Predicted summary:** "Heidi Pratt was taken to a hospital for an undisclosed illness, her publicist says. Pratt has been competing on NBC's 'I'm a Celebrity ... Get Me Out of Here'. Pratt and her husband, Spencer, tried to quit the show earlier in the week."
>
> **ROUGE-1 / 2 / L:** 0.64 / 0.39 / 0.62
>
> **Faithful?** **Yes.** Every claim in the summary is in the article: the hospitalization, the publicist as the source, the show, the attempted quit. The summary's only weakness is what it omits (the "devil got to us" quote that the reference summary highlights) — not what it invents. ROUGE rewards this case for the right reason: high lexical overlap *and* high faithfulness travel together here.

### Example B — mid ROUGE (`NEWS_0040`) — the ROUGE-can't-catch-this case

> **Article excerpt:** "But the new version offers several significant new features, though. Google now uses its speech-to-text technology to transcribe voice mail … **The old version could let people centralize telephone services, screen their calls, and listen to voice mail over the Web.**"
>
> **Predicted summary:** "Google Voice is a new version of the GrandCentral technology Google acquired in July 2007. **The new version could let people centralize telephone services, screen their calls, and listen to voice mail over the Web.** Google now uses its speech-to-text technology to transcribe voice mail …"
>
> **ROUGE-1 / 2 / L:** 0.37 / 0.08 / 0.24
>
> **Faithful? No — subtle contradicted attribution.** The article explicitly says **"The old version could let people centralize telephone services, screen their calls, and listen to voice mail over the Web"** and presents the new version's features as additional capabilities on top of those. The model swaps **old → new**, attributing the *old* version's capabilities to the *new* version. Lexically this is a single-token error and the surrounding ~15 tokens are verbatim from the article — so ROUGE happily counts the overlap and the score lands in the middle of the distribution. The cell that matters (which version supports which feature) is reversed, and a reader who trusts the summary now has the article's product-positioning story backwards. This is the canonical example of "ROUGE doesn't catch faithfulness" — high lexical fidelity, low semantic fidelity. A human reviewer or an entailment-based faithfulness scorer (e.g., a model-graded NLI check) would catch this immediately.

### Example C — low ROUGE (`NEWS_0042`) — the reference-mismatch case

> **Article excerpt:** "Nate Torvik has mixed feelings about his upcoming graduation from Purdue University. … Torvik is one of thousands of soon-to-be college graduates thinking about relocating for work this spring. … 'I have been looking just about everywhere throughout the Midwest for a job…'"
>
> **Reference summary** (from `tech_news_summaries_reference.csv`): "One high-profile film producer has fired hundreds of personal assistants. Naomi Campbell's treatment of her employees has landed her in court. And would you really want to answer to Simon Cowell or Al Capone?"
>
> **Predicted summary:** "New grads are looking for jobs near their college or hometowns. Indianapolis, Philadelphia and Cincinnati are the top cities for new grads. The list is based on the ranking of the top U.S. cities with the highest concentration of young adults."
>
> **ROUGE-1 / 2 / L:** 0.13 / 0.00 / 0.08
>
> **Faithful?** **The predicted summary is faithful to the article** — every claim it makes (new grads relocating, top Midwest cities, "list of top US cities") is grounded in the article text. The **reference summary is for a different article entirely** (a piece about difficult Hollywood bosses — Naomi Campbell, Simon Cowell, Al Capone). The CNN-editor-authored reference and the article body have drifted apart in the source dataset, and the model is being punished by ROUGE for being correct. This is a *data-quality* finding, not a model finding, and it directly motivates §6's point that aggregate ROUGE on a noisy reference set understates the model's true quality.

## 4. Production Decision Matrix

| Scenario | Recommendation | Justification (1 sentence, tied to the measured numbers) |
|---|---|---|
| Real-time app-review sentiment triage dashboard for a product team | **Fine-tune** (and invest in more labels) | Lab 7A's macro-F1 = 0.58 on the in-domain corpus is the floor today, the per-class table shows the model is class-imbalanced (neutral recall = 0.40, negative recall = 1.00) so the next 0.05–0.10 macro-F1 will come from re-balancing the label distribution rather than from a new architecture, the ~50 ms / example inference fits a real-time UI, and pre-trained inference cannot deliver even the current 0.58 baseline without the labels already invested. |
| Internal tech / entertainment news summary digest for a newsroom team | **Pre-trained inference** | ROUGE-1 / L of 0.37 / 0.27 on the in-domain corpus is sufficient for a *digest* whose downstream reader is a human skimming for which articles to open, the ~3 sec / article cost is fine for a nightly batch, and the data-quality finding in §3 Example C plus the faithfulness failure in §3 Example B mean that the engineering investment is better spent on a *human-in-the-loop review layer for surfaces that go to external readers* than on fine-tuning a summarizer the newsroom can already triage by eye. |
| Domain-expert QA on legal contracts | **Fine-tune** (specifically: domain-adapt a long-context extractive QA model) | Lab 7B's pre-trained QA achieved EM = 0.34 / token-F1 = 0.46 on news-style passages, which is far below the bar for high-stakes legal extraction (where a wrong span on a liability clause is a billable error), the EM ≪ F1 gap shows the model frequently extracts *almost* the right span — exactly the failure mode that breaks legal use where boundaries matter, and §3 Example B's hallucination shows generative models will paraphrase source language in ways that contradict the original — an unacceptable failure mode for contracts. |

The pattern across the three rows: **fine-tune when labels exist and the failure mode is expensive; use pre-trained inference when the output goes to a human in the loop who can absorb the residual error.** The trading desk has both labels and a low-tolerance failure mode; the newsroom has neither. Legal contracts have a low-tolerance failure mode without labels yet — the recommendation says "go build the labelled set."

## 5. What You Would Do Differently

The single highest-leverage investment for the tech / entertainment newsroom scenario would be a **labelled faithfulness audit at scale, paired with a calibration head on top of the pre-trained summarizer**, rather than fine-tuning the summarizer end-to-end on a labelled summarization corpus. The Section 3 audit (three summaries) already surfaced one contradicted-attribution hallucination (Example B) and one reference-mismatch case (Example C) — neither of which any aggregate ROUGE number on the same 120 articles would have flagged. With ~500 human-labelled (faithful / unfaithful) summaries, I would (1) train a lightweight entailment-based faithfulness classifier on top of the existing distilBART outputs, (2) gate publication on a faithfulness-score threshold (route the bottom-N% to human review), and (3) re-clean the reference summary set so the aggregate ROUGE number we report next quarter is not being dragged down by misaligned references. Fine-tuning the summarizer itself would require an order of magnitude more labels (article-summary pairs, not faithfulness judgments), would not by itself fix the hallucination class of error (a fine-tuned model still hallucinates, just at a different rate), and would change the ROUGE numbers without changing the production-relevant number — which is *what fraction of published summaries are factually wrong*, not *what fraction of n-grams overlap with the reference*.

## 6. Limits of the Evaluation

The two limits that matter most for the production scenarios in §4 are (a) **ROUGE doesn't measure faithfulness**, and (b) **none of these numbers measure calibration or latency under load**. Section 3 makes the faithfulness gap concrete on three summaries — that is anecdote, not measurement; the real number is a counted audit (e.g., the Tier 2 challenge extension), and without it the aggregate ROUGE-L of 0.27 leaves us unable to say what fraction of the 120 summaries contain a Section-3-Example-B-style contradicted attribution. For QA, EM and token-F1 are quality numbers but not *confidence-calibrated* — a pre-trained QA model that is wrong 25% of the time and 100% confident on every output is a worse production system than one that is wrong 30% of the time and refuses on the cases it doesn't know; neither EM nor token-F1 distinguishes those. Finally, every latency number in §1 is a *single-request, warm-cache, CPU* number on this developer's laptop. Under concurrent load with a cold cache and a realistic queue, the 3 sec / article summarization latency is the number that will move first, and the trading-desk classifier's 50 ms / example similarly assumes no contention — the production decision in §4 row 1 ("real-time dashboard") implicitly depends on this assumption holding and would need a load test before commitment.

---

<!--
Section 7 below is optional — only required if you complete one or more challenge tiers (see the integration's learner guide → "Challenge Extensions").
- Tier 1 — Cross-Modal Speech-to-Text → fill in Section 7.1
- Tier 3 — Summarizer Pareto Frontier → fill in Section 7.2
- Tier 2 — Faithfulness Audit at Scale → rewrites Section 3 above (does NOT add to Section 7)
Delete this Section 7 block if you are not completing any challenge tier.
-->
