"""
Module 7 Week B — Thursday Stretch (Honors): Summarize-then-QA.

Composes the Integration 7B summarizer with the Lab 7B QA pipeline. The QA
helpers live in `qa_utils.py` (copied from Lab 7B lab.py). This script implements
two strategies and an evaluation harness that compares them on a 20-example
hand-authored test set.
"""

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import summarize  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import qa_utils  # noqa: E402
except ImportError as e:
    raise ImportError(
        "qa_utils.py not found. Copy build_qa_pipeline, predict_one, exact_match, "
        "token_f1, normalize_answer, and get_qa_model_name from your Lab 7B lab.py "
        "into stretch/thursday/qa_utils.py."
    ) from e


def _count_tokens(qa, text: str) -> int:
    """Use the QA pipeline's tokenizer if available, else fall back to word count."""
    tok = getattr(qa, "tokenizer", None)
    if tok is None:
        return len(text.split())
    try:
        return len(tok.encode(text, add_special_tokens=False))
    except Exception:
        return len(text.split())


def qa_full_article(qa, question: str, article: str, max_chunk: int = 384) -> str:
    """
    Run QA over the full article, chunking with overlap when it exceeds max_chunk tokens.

    Returns the answer span from the highest-scoring chunk.
    """
    tok = getattr(qa, "tokenizer", None)
    n_tokens = _count_tokens(qa, article)

    if n_tokens <= max_chunk or tok is None:
        # Fits in one window (or no tokenizer available — let the pipeline truncate).
        return qa_utils.predict_one(qa, question, article)

    overlap = 64
    stride = max_chunk - overlap
    tokens = tok.encode(article, add_special_tokens=False)

    best_answer = ""
    best_score = -1.0
    start = 0
    while start < len(tokens):
        window = tokens[start:start + max_chunk]
        chunk_text = tok.decode(window, skip_special_tokens=True)
        if not chunk_text.strip():
            break
        res = qa(question=question, context=chunk_text)
        if res["score"] > best_score:
            best_score = res["score"]
            best_answer = res["answer"]
        if start + max_chunk >= len(tokens):
            break
        start += stride

    return best_answer


def qa_via_summary(qa, summ, question: str, article: str, max_summary_length: int = 120) -> str:
    """
    Summarize the article first, then run QA on the summary.

    Returns the answer string. Uses Integration 7B's summarize_one (do_sample=False, num_beams=4).
    """
    summary = summarize.summarize_one(summ, article, max_length=max_summary_length, min_length=30)
    return qa_utils.predict_one(qa, question, summary)


def evaluate_strategies(qa, summ, test_set: pd.DataFrame, articles_df: pd.DataFrame) -> dict:
    """
    Run both strategies on every row of the test set; compute per-strategy EM/F1.

    Returns:
        {
          "strategy_a": {"em": float, "f1": float, "n": int},
          "strategy_b": {"em": float, "f1": float, "n": int},
          "predictions": [
            {qid, question, strategy_a_pred, strategy_b_pred, gold_answer,
             strategy_a_em, strategy_a_f1, strategy_b_em, strategy_b_f1},
            ...
          ],
        }
    """
    article_lookup = dict(zip(articles_df["article_id"].astype(str), articles_df["text"].astype(str)))
    predictions = []
    a_em_sum = a_f1_sum = 0.0
    b_em_sum = b_f1_sum = 0.0

    for row in test_set.itertuples(index=False):
        qid = str(row.qid)
        question = str(row.question)
        gold = str(row.gold_answer)
        article_id = str(row.article_id)
        if article_id not in article_lookup:
            raise KeyError(f"qid={qid}: article_id {article_id} not in articles_df")
        article = article_lookup[article_id]

        pred_a = qa_full_article(qa, question, article)
        pred_b = qa_via_summary(qa, summ, question, article)

        a_em = qa_utils.exact_match(pred_a, gold)
        a_f1 = qa_utils.token_f1(pred_a, gold)
        b_em = qa_utils.exact_match(pred_b, gold)
        b_f1 = qa_utils.token_f1(pred_b, gold)

        predictions.append({
            "qid": qid,
            "question": question,
            "strategy_a_pred": pred_a,
            "strategy_b_pred": pred_b,
            "gold_answer": gold,
            "strategy_a_em": a_em,
            "strategy_a_f1": a_f1,
            "strategy_b_em": b_em,
            "strategy_b_f1": b_f1,
        })

        a_em_sum += a_em
        a_f1_sum += a_f1
        b_em_sum += b_em
        b_f1_sum += b_f1

        print(f"  [{qid}] A_em={a_em} A_f1={a_f1:.2f} | B_em={b_em} B_f1={b_f1:.2f}")

    n = len(predictions)
    return {
        "strategy_a": {
            "em": a_em_sum / n if n else 0.0,
            "f1": a_f1_sum / n if n else 0.0,
            "n": n,
        },
        "strategy_b": {
            "em": b_em_sum / n if n else 0.0,
            "f1": b_f1_sum / n if n else 0.0,
            "n": n,
        },
        "predictions": predictions,
    }


def main() -> None:
    """Load test set + articles, build pipelines, run both strategies, write artifacts."""
    test_set = pd.read_csv("stretch/thursday/qa_test_set.csv")
    articles_df = pd.read_csv("data/tech_news_articles.csv")

    qa = qa_utils.build_qa_pipeline(qa_utils.get_qa_model_name())
    summ = summarize.build_summarizer(summarize.get_summarizer_model_name())

    result = evaluate_strategies(qa, summ, test_set, articles_df)

    pred_df = pd.DataFrame(result["predictions"])
    pred_df.to_csv("stretch/thursday/compose_predictions.csv", index=False)

    metrics = {
        "strategy_a": result["strategy_a"],
        "strategy_b": result["strategy_b"],
        "qa_model": qa_utils.get_qa_model_name(),
        "summarizer_model": summarize.get_summarizer_model_name(),
    }
    with open("stretch/thursday/compose_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Strategy A (full-article QA) — EM={result['strategy_a']['em']:.4f}, F1={result['strategy_a']['f1']:.4f}")
    print(f"Strategy B (summarize-then-QA) — EM={result['strategy_b']['em']:.4f}, F1={result['strategy_b']['f1']:.4f}")


if __name__ == "__main__":
    main()
