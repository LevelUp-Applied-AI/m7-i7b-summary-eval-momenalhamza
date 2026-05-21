# Summarize-then-QA — Trade-Off Analysis Memo

Pipelines: QA = `distilbert-base-cased-distilled-squad` (max input 384 tokens); summarizer = `sshleifer/distilbart-cnn-6-6` (beam search, num_beams=4, do_sample=False, max_length=120). Test set: 20 hand-authored extractive QA tuples over 10 CNN tech / entertainment articles. All 20 articles exceed 384 QA tokens (range: 488–667 words ≈ 620–880 tokens), so Strategy A took the chunking path on every example.

## 1. Test Set Design

- **Total questions:** 20.
- **Articles chosen:** 10 articles spanning entertainment (film/Oscars, actress, rapper, album), tech (augmented reality, Pakistan blocking YouTube/Facebook), and comics/national-security crossover. Word counts 488–667; all decisively over the QA model's 384-token window, so chunking matters for every example.
- **Question-type distribution:**
  - Factual / year (3): Q01 (1977), Q17 (1941), Q09 (400 million dollar).
  - Entity attribution (12): Q02–Q08, Q10, Q12–Q14, Q16, Q18–Q20.
  - Title / proper noun (5): Q06, Q11, Q15, Q19, Q20.
  - Top-of-document (lead-paragraph signal): Q01, Q02, Q06, Q07, Q12, Q14, Q16, Q18 (8 questions).
  - Deep-in-document (paragraph 3+ or interview body): Q04, Q05, Q08, Q11, Q17, Q19, Q20 (7 questions).
- **Why this mix:** the comparison hinges on summary faithfulness, so the test set deliberately stresses both ends — short lead-paragraph facts a summary should preserve, and deep paragraph-N details a beam-search summary almost certainly compresses away. The proper-noun questions (album titles, browser names, operation code names) probe a known summarization failure mode: minor named entities get dropped or substituted.

## 2. Strategy A Results — QA on the Full Article (with Chunking)

- **Aggregate EM = 0.8500, F1 = 0.8700 (n=20).**
- On the deep-in-document subset (Q04, Q05, Q08, Q11, Q17, Q19, Q20) Strategy A gets **7/7 EM** — chunking with 64-token overlap successfully surfaces buried spans.
- **Where Strategy A wins:**
  - **Q05** ("Which Los Angeles Superior Court judge rejected the request…"): A=`Peter Espinoza` (EM 1.0). The judge is named in the very last paragraph of NEWS_0001; only chunk 2 contains the span.
  - **Q08** ("In which city did Mat Kearney write the title track…"): A=`Istanbul` (EM 1.0). Buried inside a long interview Q&A in NEWS_0005.
  - **Q20** ("…military name for the raid against Osama bin Laden"): A=`Operation Neptune Spear` (EM 1.0). The phrase appears only once, mid-article, alongside a competing proper noun (`Code Word: Geronimo`).
- **Where Strategy A loses:**
  - **Q03** (The Pianist): A predicted `Zurich Film Festival` (EM 0, F1 0) — chunk-level scoring picked a higher-confidence proper noun from the wrong sentence.
  - **Q07** (Grey's Anatomy): A predicted `Grey ' s Anatomy` (EM 0, F1 0.40) — a tokenization artifact spaces out the apostrophe, costing exact match.
  - **Q09** (400 million dollar): A predicted `between 25 % and 75 %` (EM 0, F1 0) — distractor-percentage chunk in the box-office paragraph beats the target chunk on score.

## 3. Strategy B Results — QA on the Summary

- **Aggregate EM = 0.4000, F1 = 0.4417 (n=20).**
- On the top-of-document subset, Strategy B hits **6/8 EM** (Q01, Q02, Q06, Q12, Q16, Q18 — all 1.0; Q07=0; Q14=partial F1 0.67). On the deep-in-document subset, Strategy B gets **0/7 EM** — the summarizer drops these spans entirely.
- **Where Strategy B wins (matches A):** lead-paragraph facts the summarizer keeps verbatim. Examples:
  - **Q01/Q02** (Polanski 1977 / Switzerland): the lead sentence is preserved word-for-word in the summary.
  - **Q06** (City of Black & White): the album title is in sentence 1 of the summary.
  - **Q15** (Better on the Other Side): even though it's a mid-article quoted song title, the summarizer happened to lift it; B matched A.
- **Where Strategy B loses (B fails, A succeeds):** seven deep-in-document questions and several middle-doc proper-noun questions:
  - **Q17** (Captain America first appeared in 1941): summary keeps "2007" (the death year) and omits "1941" entirely; B answers `2007`.
  - **Q19** (Layar browser): summary says "A Dutch company has developed a browser" but drops the name `Layar`; B answers `Augmented reality`.
  - **Q20** (Operation Neptune Spear): summary discusses the `Code Word: Geronimo` graphic novel and omits the actual operation name; B answers `Code Word: Geronimo`.

## 4. Faithfulness Analysis (Strategy B)

The clearest case is **Q19** (NEWS_0400, augmented reality).

> **Article (excerpt):** "Last July in the Netherlands, a company called SPRXmobile released a mobile browser, **Layar**, that lets people see pieces of this new info-reality through their phone screens. A Layar user sets his or her phone to video mode, aims it around and sees all kinds of information pop up on the screen…"
>
> **Summary (distilbart, max_length=120):** "Augmented reality can combine live video with data and information from the Internet. The idea of combining digital information with real, 3-D environments is not especially new. **A Dutch company has developed a browser** that lets people see pieces of this new info-reality through their phone screens. A range of other AR apps are…"
>
> **Question:** "What is the name of the augmented-reality mobile browser released by SPRXmobile?"
> **Strategy B prediction:** `Augmented reality`
> **Gold:** `Layar`
>
> **What was lost in summarization:** the summarizer paraphrased "SPRXmobile released Layar" into "A Dutch company has developed a browser." Both the company name (`SPRXmobile`) and the product name (`Layar`) are dropped — paraphrase compression eliminated both proper nouns, leaving the QA model nothing to extract. It defaults to the most salient noun phrase available (`Augmented reality`) from the summary's first sentence.

A second example: **Q17** (Captain America debut year 1941) — the article opens with the 2007 death story and explains the 1941 debut only in paragraph 5 ("Captain America first appeared in 1941, just as the United States entered World War II"). The summary keeps "2007" three times and never mentions 1941. Strategy B answers `2007`; it cannot recover an answer the summarizer never wrote down. This is the irrecoverable failure mode of summarize-then-QA: deep-paragraph facts that don't make the summary are gone from B's universe entirely, regardless of how good the QA model is.

## 5. Recommendation

| Use Strategy A (full-article QA with chunking) when… | Use Strategy B (summarize-then-QA) when… |
|---|---|
| Article length > 384 QA tokens **AND** answer location is unknown or known to be deep-in-document. | Article length > 1,500 tokens **AND** the question targets lead-paragraph / "headline" facts (the 5W's of the first 2 sentences). |
| The question targets a specific named entity, year, place, or attribution that may appear only once in the document. | The question is high-level / gist-oriented ("what is this article about?") and proper-noun precision is not required. |
| Latency budget allows N×QA calls (where N = ceil(tokens / 320) chunks). On our 600-word articles that's 2–3 QA calls. | Compute is the binding constraint: you can amortize one summarization step across many downstream queries on the same document (caching). |

**Justification.** Measured F1 gap is **0.87 vs 0.44**, a 43-point absolute drop for Strategy B. The drop is concentrated entirely in the deep-in-document subset (A: 7/7 EM, B: 0/7 EM); on the top-of-document subset the gap shrinks to 7/8 vs 6/8 EM. Strategy B is competitive **only** when the answer is in the first 1–2 sentences — anywhere deeper and the summarizer silently deletes the evidence (Q17, Q19, Q20 are the cleanest demonstrations). Strategy A pays a 2–3× QA call overhead per article but wins every category that matters when correctness is the objective. The pattern previews the central RAG design choice in M8: pre-summarizing retrieval chunks trades faithfulness for latency, and our numbers say the trade is bad unless the downstream question is known to be lead-paragraph-shaped.
