"""Confusion pairs: the words each model wrote in place of the reference's, on one benchmark.

A confusion pair is a reference word and the word a model wrote in its place: a substitution
in the alignment its WER is counted from. Pick the benchmark, the normalizer the words are
under, how many pairs to show, and the models. The pairs are counted for each run, which is
one model's transcripts of one benchmark, and the models' counts stand side by side, the
most frequent pair first. They are worked out from the transcripts when the page asks.
"""

from __future__ import annotations

import streamlit as st

from ba.ui import controls, page, queries


def main() -> None:
    project = page.frame()
    st.title("Confusion pairs")
    st.caption(
        "A confusion pair is a reference word and the word a model wrote in its place: a substitution in the alignment its WER is counted "
        "from. They are counted for each run, which is one model's transcripts of one benchmark, and shown side by side."
    )

    offered = controls.benchmarks_with_runs(project)
    if not offered:
        st.info("No model's transcripts are here yet. `ba fetch` reads them.")
        return

    first, second, third = st.columns([2, 2, 1])
    benchmark_id = first.selectbox("Benchmark", offered, key="confusions_benchmark")
    normalizer_id = controls.pick_normalizer(second, project, "confusions")
    shown = third.number_input(
        "Pairs",
        min_value=5,
        max_value=200,
        value=20,
        step=5,
        key="confusions_pairs",
        help="How many pairs are shown, the most frequent first.",
    )
    system_ids = controls.pick_models(project, "confusions")
    if not system_ids:
        st.info("Pick at least one model.")
        return
    runs = [run for run in controls.runs(project, [benchmark_id]) if run.system_id in system_ids]
    if not runs:
        st.info(f"None of these models has transcripts of {benchmark_id}.")
        return

    # A run's pairs are worked out from its transcripts the first time they are asked for.
    bar = st.progress(0.0)

    def show_progress(done: int, total: int) -> None:
        bar.progress(done / total, text=f"Confusion pairs: {done} of {total} models done.")

    try:
        rows = queries.confusion_rows(project, runs, normalizer_id, progress=show_progress)
    finally:
        bar.empty()
    if not rows:
        st.info("No word was written for another here: every error is a word left out or a word added.")
        return

    labels = controls.model_labels(project)
    table = []
    for row in rows[: int(shown)]:
        entry = {"reference": row["reference"], "hypothesis": row["hypothesis"]}
        for run in runs:
            entry[labels[run.system_id]] = row["counts"].get(run.run_id, 0)
        table.append(entry)
    st.caption(
        f"{len(table)} of {len(rows):,} pairs, the most frequent over these models first. "
        f"The words are as the {normalizer_id} normalizer leaves them."
    )
    page.table(table)


with page.guard():
    main()
