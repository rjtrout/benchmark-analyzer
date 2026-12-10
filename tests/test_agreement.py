"""Agreement test cases: where every chosen model wrote the same thing, and the reference says something else."""

from __future__ import annotations

import pytest

from ba.actions import agreement
from ba.actions.score_summary import score_table
from ba.normalize.registry import normalizers
from ba.store.store import Store
from ba.store.transcriptions import Run

BENCHMARK = "toy-bench"
MODELS = ["lab/one", "lab/two", "lab/three"]
REFERENCES = {
    "t0": "Alpha beta",  # every model writes "alpha beta": the same under the leaderboard's rules, not as written
    "t1": "the cat sat",  # every model writes "the cat sad"
    "t2": "big dog",  # one model writes something else
    "t3": "hello there",  # every model writes nothing
    "t4": "red green",  # two models agree, and the third has no transcript of it
}
WRITTEN = {
    "lab/one": {"t0": "alpha beta", "t1": "the cat sad", "t2": "big dog", "t3": "", "t4": "red grin"},
    "lab/two": {"t0": "alpha beta", "t1": "the cat sad", "t2": "big dig", "t3": "", "t4": "red grin"},
    "lab/three": {"t0": "alpha beta", "t1": "the cat sad", "t2": "big dog", "t3": ""},
}


@pytest.fixture
def store(paths) -> Store:
    store = Store(paths)
    store.references.write(BENCHMARK, REFERENCES)
    for system_id, texts in WRITTEN.items():
        store.hypotheses.write(Run(system_id, BENCHMARK), texts)
    return store


def agreed(store, paths, normalizer_id="leaderboard", system_ids=MODELS):
    return agreement.agreed(store, BENCHMARK, system_ids, normalizers(paths).get(normalizer_id))


def test_a_test_case_is_agreed_when_every_model_wrote_the_same_and_the_reference_differs(store, paths):
    # t1: all three wrote "the cat sad". t3: all three wrote nothing, and the reference has words.
    assert agreed(store, paths) == {"t1", "t3"}


def test_the_normalizer_being_scored_decides_what_is_the_same(store, paths):
    # As written, "Alpha beta" is not "alpha beta": t0 is agreed too.
    assert agreed(store, paths, "verbatim") == {"t0", "t1", "t3"}


def test_the_models_that_must_agree_are_the_ones_chosen(store, paths):
    # Without the third model, t4 has a transcript from every model chosen, and they agree.
    assert agreed(store, paths, system_ids=["lab/one", "lab/two"]) == {"t1", "t3", "t4"}
    # Without the second, the two left both wrote "big dog" for t2: that is the reference, so it is not agreed.
    assert agreed(store, paths, system_ids=["lab/one", "lab/three"]) == {"t1", "t3"}


def test_one_model_cannot_agree_with_anything(store, paths):
    with pytest.raises(ValueError, match="at least two models"):
        agreed(store, paths, system_ids=["lab/one"])


def test_the_rows_kept_are_all_only_the_agreed_or_the_rest():
    rows = [{"test_case_id": test_case_id} for test_case_id in ("t0", "t1", "t2")]
    assert agreement.kept(rows, {"t1"}, None) == rows
    assert agreement.kept(rows, {"t1"}, "only") == [{"test_case_id": "t1"}]
    assert agreement.kept(rows, {"t1"}, "without") == [{"test_case_id": "t0"}, {"test_case_id": "t2"}]
    with pytest.raises(ValueError, match="only"):
        agreement.kept(rows, {"t1"}, "some")


def test_the_score_table_is_over_the_test_cases_kept(store, paths):
    runs = [Run(system_id, BENCHMARK) for system_id in ["lab/one", "lab/two"]]
    leaderboard = normalizers(paths).get("leaderboard")

    only = score_table(store, runs, [leaderboard], ["overall"], agreement="only")
    # t1, t3 and t4: one word of three wrong in t1, both words missing in t3, one of two wrong in t4. 4 errors in 7 words.
    assert [(row["system"], row["scored"], row["ref_units"]) for row in only] == [("lab/one", 3, 7), ("lab/two", 3, 7)]
    assert only[0]["overall"] == pytest.approx(100 * 4 / 7)

    without = score_table(store, runs, [leaderboard], ["overall"], agreement="without")
    # t0 and t2: the first model is right in both, the second has one word of two wrong in t2.
    assert [(row["scored"], row["overall"]) for row in without] == [(2, pytest.approx(0.0)), (2, pytest.approx(100 * 1 / 4))]

    every = score_table(store, runs, [leaderboard], ["overall"])
    assert [row["scored"] for row in every] == [5, 5]


def test_a_run_with_no_test_case_left_has_no_row(store, paths):
    runs = [Run(system_id, BENCHMARK) for system_id in ["lab/one", "lab/three"]]
    verbatim = normalizers(paths).get("verbatim")
    only = score_table(store, runs, [verbatim], ["overall"], agreement="only")
    assert [row["scored"] for row in only] == [3, 3]  # t0, t1 and t3; t4 has no transcript from the third model
    # Once the third model agrees with the first nowhere, "only" leaves each run nothing, and nothing is shown.
    store.hypotheses.write(Run("lab/three", BENCHMARK), {"t0": "x", "t1": "y", "t2": "z", "t3": "w"})
    assert score_table(store, runs, [verbatim], ["overall"], agreement="only", rescore=True) == []
