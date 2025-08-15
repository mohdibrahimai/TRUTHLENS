"""
classifier.py
-------------

This module defines utilities for classifying the relationship between a
claim and candidate sentences.  It leverages a cross-encoder model
pretrained on the Natural Language Inference (NLI) task to assign
labels indicating whether each candidate sentence supports, contradicts,
or is neutral with respect to the claim.  When the required
transformers components cannot be loaded (e.g. due to missing
dependencies or lack of network access), the module falls back to a
lightweight heuristic-based classifier.

The classifier returns one of three string labels for each input pair:

* ``"support"`` – The sentence entails the claim.
* ``"contradict"`` – The sentence contradicts the claim.
* ``"neutral"`` – The sentence neither supports nor contradicts the claim.

Example:

>>> from classifier import classify
>>> labels = classify("The sky is blue", ["The sky is blue on a clear day.", "Grass is green."])
>>> print(labels)  # ["support", "neutral"]

"""

from __future__ import annotations

import logging
from typing import Iterable, List

import numpy as np

logger = logging.getLogger(__name__)

_nli_model = None  # type: ignore
_nli_tokenizer = None  # type: ignore
_use_transformers = False


def _load_nli_model(model_name: str = "cross-encoder/nli-roberta-base"):
    """Lazy-load the NLI cross-encoder model and tokenizer.

    If loading fails, the fallback heuristic classifier will be used.
    """
    global _nli_model, _nli_tokenizer, _use_transformers
    if _nli_model is not None or _use_transformers:
        return
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification  # type: ignore

        _nli_tokenizer = AutoTokenizer.from_pretrained(model_name)
        _nli_model = AutoModelForSequenceClassification.from_pretrained(model_name)
        _nli_model.eval()
        _use_transformers = True
    except Exception as exc:
        logger.warning(
            "Failed to load NLI model '%s'. Falling back to heuristic classifier: %s",
            model_name,
            exc,
        )
        _nli_model = None
        _nli_tokenizer = None
        _use_transformers = False


def _classify_with_nli(claim: str, sentences: List[str], batch_size: int = 16) -> List[str]:
    """Classify sentence relations using the pretrained NLI cross-encoder."""
    assert _nli_model is not None and _nli_tokenizer is not None
    import torch  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _nli_model.to(device)
    labels_out: List[str] = []

    # Map the model's label indices to human-readable labels.
    # The order for 'cross-encoder/nli-roberta-base' is [contradiction, entailment, neutral].
    id2label = {0: "contradict", 1: "support", 2: "neutral"}

    # Process in batches to avoid OOM
    for start in range(0, len(sentences), batch_size):
        batch_sentences = sentences[start:start + batch_size]
        encoded = _nli_tokenizer(
            [claim] * len(batch_sentences),
            batch_sentences,
            return_tensors="pt",
            truncation=True,
            padding=True,
        ).to(device)
        with torch.no_grad():
            outputs = _nli_model(**encoded)
            logits = outputs.logits.cpu().numpy()
        preds = logits.argmax(axis=1)
        labels_out.extend([id2label.get(int(p), "neutral") for p in preds])
    return labels_out


def _heuristic_classify(claim: str, sentences: List[str]) -> List[str]:
    """Simple heuristic classifier used when transformers are unavailable.

    The heuristic checks for lexical overlap between the claim and
    candidate sentences and the presence of negation words.  It aims to
    approximate entailment/contradiction detection without external
    dependencies.  The rules are very simple and should not be relied on
    for production use, but they provide a reasonable fallback.
    """
    import re

    claim_tokens = set(re.findall(r"\b\w+\b", claim.lower()))
    negations = {"not", "no", "never", "none", "cannot", "n't"}
    labels: List[str] = []
    for sent in sentences:
        sent_tokens = set(re.findall(r"\b\w+\b", sent.lower()))
        overlap = claim_tokens & sent_tokens
        has_neg = any(tok in sent_tokens for tok in negations)
        if overlap and not has_neg:
            labels.append("support")
        elif overlap and has_neg:
            labels.append("contradict")
        else:
            labels.append("neutral")
    return labels


def classify(claim: str, sentences: Iterable[str], batch_size: int = 16) -> List[str]:
    """Classify each sentence in ``sentences`` relative to ``claim``.

    Parameters
    ----------
    claim:
        The claim or hypothesis to compare against.

    sentences:
        An iterable of candidate sentences.

    batch_size:
        Batch size used when running inference with the transformer model.

    Returns
    -------
    List[str]
        A list of labels (``"support"``, ``"contradict"``, or ``"neutral"``)
        corresponding to each input sentence.  The ordering of the
        labels matches the ordering of the input sentences.
    """
    sentences_list = list(sentences)
    if not sentences_list:
        return []

    if _nli_model is None and not _use_transformers:
        _load_nli_model()

    if _use_transformers and _nli_model is not None and _nli_tokenizer is not None:
        try:
            return _classify_with_nli(claim, sentences_list, batch_size=batch_size)
        except Exception as exc:
            logger.warning(
                "NLI classification failed. Falling back to heuristic classifier: %s",
                exc,
            )
            # Mark transformers as unusable for subsequent calls
            global _use_transformers
            _use_transformers = False
            _nli_model = None
            _nli_tokenizer = None

    # Heuristic fallback
    return _heuristic_classify(claim, sentences_list)