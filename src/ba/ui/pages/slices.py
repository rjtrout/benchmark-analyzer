"""Slices: the error rate broken down by something known about each test case.

Two premade slices side by side, each of a benchmark of its own, with a line per model. A
number is cut into bins, drawn where their test cases are, so the higher values are further right.
Under each chart are the numbers behind it, and examples: the test cases of any one bin, ten
at a time, each with its reference, what a model wrote for it, and its audio to play. One
test case can be found by its id or audio file name: the chart marks where it sits, and a
panel under it has its reference, its audio, and what each model wrote.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import streamlit as st

from ba.actions import slices
from ba.metadata.derived import FLAGS, FROM_AUDIO
from ba.ui import charts, controls, page, queries
from ba.utils.list_utils import unique

# A metric's id -> what the controls call it.
METRIC_NAMES = {metric_id: label for label, metric_id in controls.METRICS.items()}
# Each side, and the slice it opens on: two that need no audio.
SIDES = {"left": "duration", "right": "ref_words"}
# What the order of the examples is called -> whether the highest score comes first.
ORDERS = {"Highest first": True, "Lowest first": False}


@dataclass
class Shared:
    """What the two sides share: the choices made at the top of the page."""

    metric_id: str
    agg: str
    normalizer_id: str
    bins: int
    system_ids: list[str]
    agreement: str | None = None  # "only", "without", or None for every test case


def examples(
    project: page.Project,
    key: str,
    by: str,
    benchmark_id: str,
    rows: queries.Rows,
    shared: Shared,
    models: tuple[str, ...],
) -> None:
    """One model's test cases of one bin or value of the slice, ten at a time.

    Each has its own score, its reference and the model's hypothesis. ``rows`` are the
    slice's rows: they say which bins there are, and how many test cases each holds.
    """
    labels = controls.model_labels(project)

    def label(system_id: str) -> str:
        return labels[system_id]

    # Which model, and which bin or value of the slice.
    first, second = st.columns(2)
    system_ids = unique(row["system"] for row in rows)
    system_id = first.selectbox("Model", system_ids, format_func=label, key=f"slices_{key}_examples_model")
    of_the_model = [row for row in rows if row["system"] == system_id]
    value = second.selectbox(
        slices.SLICES[by],
        [row["value"] for row in of_the_model],
        key=f"slices_{key}_examples_value",
        help="The bin or value of the slice the examples are taken from.",
    )
    in_all = 0
    for row in of_the_model:
        if row["value"] == value:
            in_all = row["test_cases"]

    # In which order, and which ten.
    third, fourth = st.columns(2)
    order = third.radio("Order", list(ORDERS), horizontal=True, key=f"slices_{key}_examples_order")
    pages = max(1, math.ceil(in_all / slices.EXAMPLES))
    # A page number belongs to what is shown: another benchmark, bin, model or order starts at its first page.
    page_number = fourth.number_input(
        "Page",
        min_value=1,
        max_value=pages,
        value=1,
        step=1,
        key=f"slices_{key}_examples_page_{benchmark_id}_{by}_{system_id}_{value}_{order}",
        help=f"{slices.EXAMPLES} test cases to a page.",
    )
    start = (int(page_number) - 1) * slices.EXAMPLES

    shown = queries.slice_examples(
        project.root,
        project.stamp,
        system_id,
        benchmark_id,
        shared.normalizer_id,
        shared.metric_id,
        by,
        shared.bins,
        value,
        ORDERS[order],
        start,
        shared.agreement,
        models,
    )

    metric = METRIC_NAMES[shared.metric_id]
    st.caption(
        f"{start + 1} to {start + len(shown)} of {in_all:,} test cases, by each one's own {metric}. "
        f"The reference and hypothesis are shown as the {shared.normalizer_id} normalizer leaves them, which is what the score compares, "
        "and beside them as the benchmark and the model wrote them."
    )
    # A row to each test case, so each can have its own player. A table cannot hold one.
    widths = [1, 3, 3, 3, 2]
    header = st.columns(widths)
    header[0].markdown(f"**{metric} (%)**")
    header[1].markdown("**reference as written**")
    header[2].markdown("**reference**")
    header[3].markdown("**hypothesis**")
    header[4].markdown("**audio**")
    for row in shown:
        cells = st.columns(widths)
        score_cell = cells[0]
        reference_as_written_cell = cells[1]
        reference_cell = cells[2]
        hypothesis_cell = cells[3]
        audio_cell = cells[4]
        score_cell.text(f"{row['score']:.2f}")
        reference_as_written_cell.text(row["reference_as_written"])
        reference_cell.text(row["reference"])
        hypothesis_cell.text(row["hypothesis"])
        if row["audio_path"] is None:
            audio_cell.caption("No audio: run ba fetch --audio")
            continue
        audio = project.paths.audio / row["audio_path"]
        if audio.is_file():
            audio_cell.audio(str(audio))
        else:
            audio_cell.caption("Audio not found on disk")
        audio_cell.caption(row["audio_path"])


def find(project: page.Project, key: str, benchmark_id: str) -> str | None:
    """A box to find one test case of the benchmark by part of its id or audio file name. Returns its id, or None."""
    sought = st.text_input(
        "Find a test case",
        key=f"slices_{key}_find",
        placeholder="Part of its id or audio file name",
        help="The chart marks where the test case sits, and a panel under the chart has its reference, its audio and what each model wrote.",
    )
    sought = sought.strip()
    if not sought:
        return None
    found, in_all = queries.found_test_cases(project.root, project.stamp, benchmark_id, sought)
    if not found:
        st.caption(f"No test case of {benchmark_id} has that in its id or audio file name.")
        return None
    if in_all == 1:
        return found[0]
    label = f"{in_all:,} test cases match"
    if in_all > len(found):
        label += f": the first {len(found)}"
    return st.selectbox(label, found, key=f"slices_{key}_found")


def places(
    project: page.Project,
    by: str,
    benchmark_id: str,
    rows: queries.Rows,
    shared: Shared,
    test_case_id: str,
    models: tuple[str, ...],
) -> dict[str, dict]:
    """Where a test case sits in each drawn model's slice. A model with no score for it is left out."""
    found = {}
    for system_id in unique(row["system"] for row in rows):
        place = queries.slice_place(
            project.root,
            project.stamp,
            system_id,
            benchmark_id,
            shared.normalizer_id,
            shared.metric_id,
            by,
            shared.bins,
            test_case_id,
            shared.agreement,
            models,
        )
        if place is not None:
            found[system_id] = place
    return found


def found_test_case(project: page.Project, by: str, rows: queries.Rows, shared: Shared, y_title: str, placed: dict[str, dict]) -> None:
    """One test case: where it sits in the slice, its reference and audio, and each model's score and transcript of it."""
    first = next(iter(placed.values()))
    title = slices.SLICES[by]
    metric = METRIC_NAMES[shared.metric_id]
    st.markdown(f"**{first['test_case_id']}**")
    if first["field"] is None:
        st.caption(f"It has no value for {title}, so it has no place on the chart. It is counted with the others that have none.")
    elif by in FLAGS:
        st.caption(f"{title}: {first['value']}. The dashed line on the chart is where it sits.")
    else:
        st.caption(f"{title}: {first['field']:g}, in the bin {first['value']}. The dashed line on the chart is where it sits.")

    as_written, normalized = st.columns(2)
    as_written.markdown("**reference as written**")
    as_written.text(first["reference_as_written"])
    normalized.markdown(f"**reference, {shared.normalizer_id}**")
    normalized.text(first["reference"])

    if first["audio_path"] is None:
        st.caption("No audio: run ba fetch --audio")
    else:
        audio = project.paths.audio / first["audio_path"]
        if audio.is_file():
            st.audio(str(audio))
        else:
            st.caption("Audio not found on disk")
        st.caption(first["audio_path"])

    # The score of the bin it is in, for each model: what the chart draws there.
    of_the_bin = {}
    for row in rows:
        of_the_bin[(row["system"], row["value"])] = row["score"]
    # Each model under its short name, so the texts have the room.
    labels = controls.model_labels(project)
    table = []
    for system_id, place in placed.items():
        table.append(
            {
                "model": labels[system_id],
                f"{metric} (%)": place["score"],
                f"its bin's {y_title}": of_the_bin[(system_id, place["value"])],
                "hypothesis as written": place["hypothesis_as_written"],
                f"hypothesis, {shared.normalizer_id}": place["hypothesis"],
            }
        )
    page.table(table, decimals=[f"{metric} (%)", f"its bin's {y_title}"])


def side(project: page.Project, key: str, opens_on: str, offered: list[str], shared: Shared) -> None:
    """One slice of one benchmark: its two choices, a box to find a test case, its chart, the numbers behind the chart, and examples."""
    premade = list(slices.SLICES)
    first, second = st.columns(2)
    by = first.selectbox(
        "Slice",
        premade,
        index=premade.index(opens_on),
        format_func=slices.SLICES.get,
        key=f"slices_{key}_by",
    )
    benchmark_id = second.selectbox("Benchmark", offered, key=f"slices_{key}_benchmark")
    title = slices.SLICES[by]
    test_case_id = find(project, key, benchmark_id)

    runs = [run for run in controls.runs(project, [benchmark_id]) if run.system_id in shared.system_ids]
    rows, missing = queries.slice_rows(
        project,
        runs,
        shared.normalizer_id,
        shared.metric_id,
        by,
        shared.bins,
        shared.agg,
        shared.agreement,
    )
    if missing:
        st.info(f"Semantic error is not computed yet for {len(missing)} of these models. Compute it on the Results page, or with `ba semantic`.")
    if not rows:
        return

    y_title = f"{METRIC_NAMES[shared.metric_id]}, {shared.agg} (%)"
    models = tuple(run.system_id for run in runs)  # the models that must agree, for the agreement choice"
    # The test case that was found, in each model's slice, and where the chart marks it: at its own value.
    placed = {}
    marked = None
    if test_case_id is not None:
        placed = places(project, by, benchmark_id, rows, shared, test_case_id, models)
    for place in placed.values():
        if place["field"] is not None:
            marked = place["field"] if by not in FLAGS else place["value"]
    # Test cases with no value for the field have no place on the chart. They are in the numbers below it.
    drawn = [row for row in rows if row["value"] != slices.NO_VALUE]
    try:
        chart = charts.slice_lines(drawn, y_title, title, controls.model_colours(project), number=by not in FLAGS, marked=marked)
    except charts.NoData:
        note = f"No test case of {benchmark_id} has a value for {title}."
        if by in FROM_AUDIO:
            note += f" It is measured on the audio: `ba fetch --audio --benchmark {benchmark_id}` fetches it."
        st.info(note)
        return
    st.altair_chart(chart, width="stretch")

    if test_case_id is not None and not placed:
        st.caption(f"No model drawn here has a score for {test_case_id}.")
    if placed:
        with st.expander("Text case example", expanded=True):
            found_test_case(project, by, rows, shared, y_title, placed)
    numbers = []
    for row in rows:
        numbers.append(
            {
                "model": row["system"],
                title: row["value"],
                y_title: row["score"],
                "test cases": row["test_cases"],
                "reference units": row["reference units"],
            }
        )
    with st.expander("The numbers"):
        page.table(numbers, decimals=[y_title])
    with st.expander("Examples"):
        examples(project, key, by, benchmark_id, rows, shared, models)


def main() -> None:
    project = page.frame()
    st.title("Slices")
    st.caption("The error rate broken down by a metadata field, with a line per model. Two slices side by side, each of a benchmark of its own. Read the test case counts with the scores.")

    offered, per_session = controls.per_test_case_benchmarks(project)
    if not offered:
        st.info("Nothing to break down yet. `ba fetch` reads each benchmark's test case list and each model's public transcripts.")
        return

    # What the two sides share.
    one, two, three, four = st.columns([2, 2, 2, 1])
    metric_id = controls.pick_metric(one, "slices")
    agg = controls.pick_aggregation(two, "slices")
    normalizer_id = controls.pick_normalizer(three, project, "slices")
    bins = four.number_input(
        "Bins",
        min_value=2,
        max_value=200,
        value=slices.BINS,
        step=1,
        key="slices_bins",
        help="For a number: how many bins, each holding the same number of test cases.",
    )
    system_ids = controls.pick_models(project, "slices")
    if per_session:
        st.caption(f"Left out: {', '.join(per_session)}. It is scored per session, so there is no test case to break down by.")
    if not system_ids:
        st.info("Pick at least one model.")
        return
    agreement = controls.usable_agreement(controls.pick_agreement(st, "slices"), system_ids)
    shared = Shared(metric_id=metric_id, agg=agg, normalizer_id=normalizer_id, bins=int(bins), system_ids=system_ids, agreement=agreement)

    # One legend for the two charts.
    colours = controls.model_colours(project)
    labels = controls.model_labels(project)
    page.legend({labels[model]: colours[model] for model in system_ids})

    left, right = st.columns(2)
    columns = {"left": left, "right": right}
    for key, opens_on in SIDES.items():
        with columns[key]:
            side(project, key, opens_on, offered, shared)


with page.guard():
    main()
