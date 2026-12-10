"""Confusion pairs: the words a model wrote in place of the reference's, counted over a run."""

from __future__ import annotations

import pytest

from ba.actions.confusions import confusion_pairs
from ba.actions.scoring import score
from ba.normalize.registry import normalizers
from ba.store.store import Store
from ba.store.transcriptions import Run

RUN = Run("fake/sys", "toy-bench")
DATA = [  # test case id, reference, what the model wrote
    ("toy/c0", "the cat sat down", "a cat sat down"),
    ("toy/c1", "the dog ran off", "a dog run off"),
    ("toy/c3", "ice cream today", "icecream today"),
    ("toy/c4", "good night all", ""),
]


@pytest.fixture
def store(paths) -> Store:
    store = Store(paths)
    store.references.write(RUN.benchmark_id, {test_case_id: reference for test_case_id, reference, _ in DATA})
    store.hypotheses.write(RUN, {test_case_id: written for test_case_id, _, written in DATA})
    return store


def test_confusion_pairs_count_each_word_written_for_another_over_a_run(store, paths):
    pairs = confusion_pairs(store, RUN, normalizers(paths).get("leaderboard"))
    # "a" for "the" in two test cases, "run" for "ran" in one. The most frequent pair comes first.
    assert pairs == [
        {"reference": "the", "hypothesis": "a", "count": 2},
        {"reference": "ran", "hypothesis": "run", "count": 1},
    ]


def test_confusion_pairs_are_the_substitutions_the_runs_wer_counts(store, paths):
    for normalizer_id in ("leaderboard", "verbatim", "own"):
        normalizer = normalizers(paths).get(normalizer_id)
        rows = score(store, RUN, normalizer)
        pairs = confusion_pairs(store, RUN, normalizer)
        assert sum(pair["count"] for pair in pairs) == sum(row["n_sub"] for row in rows), normalizer_id


def test_a_test_case_the_model_has_no_transcript_of_gives_no_pair(store, paths):
    # The leaderboard gives a model no test case whose reference its normalizer empties, so there is no
    # transcript of one. A reference with no transcript beside it is left out, as it is of every score.
    store.references.write(RUN.benchmark_id, {**store.references.read(RUN.benchmark_id), "toy/c2": "uh"})
    pairs = confusion_pairs(store, RUN, normalizers(paths).get("verbatim"))
    assert all(pair["reference"] != "uh" for pair in pairs)


def test_pairs_with_the_same_count_come_in_the_order_of_their_words(store, paths):
    store.hypotheses.write(RUN, {"toy/c0": "a bat sat down", "toy/c1": "the dog ran off", "toy/c3": "ice cream today", "toy/c4": "good night all"})
    pairs = confusion_pairs(store, RUN, normalizers(paths).get("leaderboard"))
    assert [(pair["reference"], pair["hypothesis"]) for pair in pairs] == [("cat", "bat"), ("the", "a")]
