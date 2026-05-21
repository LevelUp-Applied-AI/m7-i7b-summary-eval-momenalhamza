"""
QA pipeline utilities copied from Lab 7B (lab.py).

pipeline_compose.py imports from this module. The autograder checks that the
six required functions are defined here.
"""

import collections
import os
import re
import string


def get_qa_model_name() -> str:
    """Return the QA model name (env override for CI smoke, else default)."""
    return os.environ.get("QA_MODEL_FOR_CI", "distilbert-base-cased-distilled-squad")


def normalize_answer(s: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation/articles, collapse whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match(pred: str, gold: str) -> int:
    """Return 1 if normalized prediction equals normalized gold."""
    return int(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    """Token-F1 between prediction and gold after normalization."""
    pred_toks = normalize_answer(pred).split()
    gold_toks = normalize_answer(gold).split()

    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0

    common = collections.Counter(pred_toks) & collections.Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def build_qa_pipeline(model_name: str):
    """Construct a Hugging Face question-answering pipeline."""
    from transformers import pipeline
    return pipeline("question-answering", model=model_name)


def predict_one(qa, question: str, context: str) -> str:
    """Run the QA pipeline on one (question, context) pair; return answer string."""
    res = qa(question=question, context=context)
    return res["answer"]
