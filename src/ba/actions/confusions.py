"""Confusion pairs: the words a model wrote in place of the reference's.

A pair is a substitution in the alignment a run's WER is counted from: a reference word, and
the word the transcript has in its place. They are counted over what the run has transcripts
of, under one normalizer, so a run has as many of them as it has substitutions.
"""

from __future__ import annotations

from typing import Any

from ba.actions.normalization import normalized_hypotheses, normalized_references
from ba.metrics.wer import substitutions
from ba.normalize.normalizer import Normalizer
from ba.store.store import Store
from ba.store.transcriptions import Run


def confusion_pairs(store: Store, run: Run, normalizer: Normalizer) -> list[dict[str, Any]]:
    """How often each reference word was written as another, over a run. The most frequent pair comes first.

    Nothing is saved: a run's pairs are worked out from its texts each time. The texts are as
    the normalizer leaves them, which are kept in the store once worked out.
    """
    references = normalized_references(store, run.benchmark_id, normalizer)
    hypotheses = normalized_hypotheses(store, run, normalizer)
    counts: dict[tuple[str, str], int] = {}
    for test_case_id, written in hypotheses.items():
        for pair in substitutions(references[test_case_id], written, normalizer):
            counts[pair] = counts.get(pair, 0) + 1

    rows = []
    for (reference_word, written_word), count in counts.items():
        rows.append({"reference": reference_word, "hypothesis": written_word, "count": count})
    # Pairs level on count come in the order of their words, so the order is always the same.
    rows.sort(key=lambda row: (-row["count"], row["reference"], row["hypothesis"]))
    return rows
