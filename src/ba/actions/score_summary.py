"""A summary of scores: for a run under a normalizer, the figures and the counts a table shows beside them."""

from __future__ import annotations

from typing import Any

from ba.actions import agreement as agreement_
from ba.actions.normalization import start_again
from ba.actions.scoring import NotComputedError, score
from ba.aggregations.aggregations import summarize
from ba.normalize.normalizer import Normalizer
from ba.store.store import Store
from ba.store.transcriptions import Run


def counts(store: Store, run: Run, rows: list[dict[str, Any]]) -> dict[str, int]:
    """The counts every table shows beside a score.

    ``test_cases`` is what the benchmark has, in test cases or in sessions. ``scored`` is how
    many of them the model has a transcript of, and ``empty`` how many of those it wrote
    nothing for, which count as all deletions.
    """
    empty = 0
    for row in rows:
        if row["empty"]:
            empty += 1
    return {"test_cases": store.references.count(run.benchmark_id), "scored": len(rows), "empty": empty}


def score_table(
    store: Store,
    runs: list[Run],
    normalizers: list[Normalizer],
    aggregation_ids: list[str],
    rescore: bool = False,
    metric_ids: tuple[str, ...] | list[str] = ("wer",),
    agreement: str | None = None,
    system_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """One row per run, normalizer and metric, with every count beside the number.

    Semantic error gets no row where it is not computed yet. ``rescore`` scores again from
    the texts as written, even where a score is saved. ``agreement`` is "only" for the test
    cases where the runs' models on a benchmark all wrote the same and the reference differs,
    and "without" for the rest: see ``agreement.py``. ``system_ids`` are the models that must
    agree, if not the runs' own. A run with no test case left has no row.
    """
    if rescore:
        start_again(store, runs, normalizers)
    models_on = {}  # each benchmark's models, among these runs
    for run in runs:
        models_on.setdefault(run.benchmark_id, []).append(run.system_id)
    if system_ids is not None:
        for benchmark_id in models_on:
            models_on[benchmark_id] = list(system_ids)
    agreed_ids = {}  # (benchmark, normalizer) -> its agreed test cases, worked out once
    table = []
    for run in runs:
        which = {"run_id": run.run_id, "system": run.system_id, "benchmark": run.benchmark_id}
        for metric_id in metric_ids:
            for normalizer in normalizers:
                try:
                    rows = score(store, run, normalizer, metric_id, rescore=rescore)
                except NotComputedError:
                    continue
                if agreement is not None:
                    key = (run.benchmark_id, normalizer.id)
                    if key not in agreed_ids:
                        agreed_ids[key] = agreement_.agreed(store, run.benchmark_id, models_on[run.benchmark_id], normalizer)
                    rows = agreement_.kept(rows, agreed_ids[key], agreement)
                    if not rows:
                        continue
                reference_units = sum(row["n_ref"] for row in rows)
                figures = summarize(rows, aggregation_ids)
                table.append(
                    {
                        **which,
                        "normalizer": normalizer.id,
                        "metric": metric_id,
                        **counts(store, run, rows),
                        "ref_units": reference_units,
                        **figures,
                    }
                )
    return table
