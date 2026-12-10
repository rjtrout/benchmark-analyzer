"""Agreement test cases: where every chosen model wrote the same thing, and the reference says something else.

When the models agree with one another and not with the reference, the reference is the
likely fault. A score can be over those test cases only, to see how much of the error they
hold, or over the rest, to see the error with them left out.

The texts are compared as the normalizer being scored leaves them, and among the models
chosen, so the test cases agreed can change with either. A test case is agreed only if
every chosen model has a transcript of it. Models that all wrote nothing, where the
reference has words, agree too. Nothing here is stored: it is worked out from the texts
each time a score is read.
"""

from __future__ import annotations

from typing import Any

from ba.actions.normalization import normalized_hypotheses, normalized_references
from ba.normalize.normalizer import Normalizer
from ba.store.store import Store
from ba.store.transcriptions import Run


def agreed(store: Store, benchmark_id: str, system_ids: list[str], normalizer: Normalizer) -> set[str]:
    """The test cases of a benchmark where every chosen model wrote the same, and the reference differs.

    They are by the id a transcript is kept under: a test case's, or a session's on a set
    scored per session. Two models at least are needed: one model alone agrees with itself
    wherever it is wrong.
    """
    if len(system_ids) < 2:
        raise ValueError("Agreement needs at least two models: one model alone agrees with itself wherever it is wrong.")
    references = normalized_references(store, benchmark_id, normalizer)
    transcripts = []
    for system_id in system_ids:
        transcripts.append(normalized_hypotheses(store, Run(system_id, benchmark_id), normalizer))

    found = set()
    for test_case_id, reference in references.items():
        written = set()
        every_model_has_one = True
        for of_a_model in transcripts:
            if test_case_id not in of_a_model:
                every_model_has_one = False
                break
            written.add(of_a_model[test_case_id])
        if every_model_has_one and len(written) == 1 and reference not in written:
            found.add(test_case_id)
    return found


def kept(rows: list[dict[str, Any]], agreed_ids: set[str], agreement: str | None) -> list[dict[str, Any]]:
    """The score rows to keep: every one when ``agreement`` is None, only the agreed with "only", the rest with "without"."""
    if agreement is None:
        return rows
    if agreement == "only":
        return [row for row in rows if row["test_case_id"] in agreed_ids]
    if agreement == "without":
        return [row for row in rows if row["test_case_id"] not in agreed_ids]
    raise ValueError(f"Agreement is 'only' or 'without', not '{agreement}'.")
