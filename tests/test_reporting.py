"""Tests for report(rescore=True) row reloading across every operator kind."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import quail_b
from quail_b import substrait
from quail_b.data import (
    DATA_SEED,
    GROUND_TRUTH_ROOT,
    PUBLISHED_CORPORA,
    SOURCE_REVISIONS,
    corpus_identity,
)
from quail_b.run import _write_json

FEATURE_TYPE = pa.list_(
    pa.struct([("feature", pa.int32()), ("strength", pa.float32())])
)


def _corpus_tables() -> dict[str, pa.Table]:
    return {
        "reviews": pa.table({"id": ["r0", "r1"], "body": ["good film", "bad film"]}),
        "aspects": pa.table({"id": ["a0"], "aspect": ["the acting"]}),
        "agent_traces": pa.table({
            "id": ["s0", "s1"],
            "trace": ["step one", "step two"],
            "trajectory_id": ["A", "A"],
            "turn_index": [10, 12],
            "token_count": [3000, 4000],
        }),
        "contracts": pa.table({
            "id": ["c0"],
            "title": ["Example"],
            "text": ["Governed by NY law."],
            "token_count": pa.array([10], pa.int32()),
        }),
        "sales_calls": pa.table({
            "id": ["sc0"],
            "domain": ["b2b"],
            "deal_id": ["d0"],
            "call_index": pa.array([1], pa.int32()),
            "prev_call_id": pa.array([None], pa.string()),
            "deal_stage": ["Closed Won"],
            "deal_amount": [1000.0],
            "transcript": ["Price is too high."],
        }),
    }


def _write_corpus(root) -> None:
    corpus_id = PUBLISHED_CORPORA[0.1]
    tables = _corpus_tables()
    directory = root / GROUND_TRUTH_ROOT / "corpora" / corpus_id
    directory.mkdir(parents=True, exist_ok=True)
    manifest = corpus_identity(tables, 0.1, DATA_SEED, SOURCE_REVISIONS)
    manifest["corpus_id"] = corpus_id
    _write_json(directory / "manifest.json", manifest)
    for name, table in tables.items():
        pq.write_table(table, directory / f"{name}.parquet")


def _untraced_cases() -> list[tuple[str, quail_b.RunOutput]]:
    return [
        (
            "IMDB-4",
            quail_b.RunOutput(
                {"filter-1": pa.table({"r": ["r0", "r1"], "answer": [True, False]})},
                {},
                pa.table({"r": ["r0"], "a": ["a0"]}),
                runtime_s=1.0,
            ),
        ),
        (
            "IMDB-2",
            quail_b.RunOutput(
                {}, {}, pa.table({"r": ["r0"], "a": ["a0"]}), runtime_s=1.0,
            ),
        ),
        (
            "IMDB-13",
            quail_b.RunOutput(
                {},
                {"join-1": pa.table({"r": ["r0"], "a": ["a0"], "answer": [True]})},
                pa.table({"r": ["r0"], "sentiment": ["negative"], "a": ["a0"]}),
                runtime_s=1.0,
            ),
        ),
        (
            "REL-AGENT-1",
            quail_b.RunOutput(
                {"filter-1": pa.table({"t": ["s0"], "answer": [True]})},
                {},
                pa.table({"t": ["s0"]}),
                runtime_s=1.0,
            ),
        ),
        (
            "REL-AGENT-4",
            quail_b.RunOutput(
                {},
                {},
                pa.table({"t": ["s0"], "recovered_score": [0.9]}),
                runtime_s=1.0,
                score_answers={
                    "score-1": pa.table({"t": ["s0"], "score": [0.9]}),
                },
            ),
        ),
        (
            "CUAD-1",
            quail_b.RunOutput(
                {},
                {},
                pa.table({"c": ["c0"], "contract": [{"governing_law": "NY"}]}),
                runtime_s=1.0,
            ),
        ),
        (
            "IMDB-18",
            quail_b.RunOutput(
                {},
                {},
                pa.table({
                    "r": ["r0"],
                    "features": pa.array(
                        [[{"feature": 1, "strength": 0.5}]], FEATURE_TYPE
                    ),
                }),
                runtime_s=1.0,
            ),
        ),
        (
            "SALES-6",
            quail_b.RunOutput(
                {},
                {},
                pa.table({"c": ["sc0"], "objection": ["price concern"]}),
                runtime_s=1.0,
            ),
        ),
        (
            "REL-AGENT-9",
            quail_b.RunOutput(
                {},
                {},
                pa.table({"t": ["s0"]}),
                runtime_s=1.0,
            ),
        ),
        (
            "CUAD-23",
            quail_b.RunOutput(
                {},
                {},
                pa.table({"c": ["c0"], "contract": [{"governing_law": "NY"}]}),
                runtime_s=1.0,
            ),
        ),
        (
            "SALES-9",
            quail_b.RunOutput(
                {},
                {},
                pa.table({
                    "c": ["sc0"],
                    "objection": pa.array([None], pa.string()),
                }),
                runtime_s=1.0,
            ),
        ),
    ]


def test_rescore_matrix_covers_every_operator_class():
    covered = {
        type(operator)
        for query_id, _ in _untraced_cases()
        for operator in quail_b.get_query(query_id).info.operators
    }
    expected = set(substrait.Operator.__value__.__args__)
    missing = expected - covered
    assert not missing, (
        f"rescore matrix misses operator classes: {sorted(c.__name__ for c in missing)}"
        "; add an untraced rescore case and ensure can_score_from_answers handles it"
    )


@pytest.mark.parametrize("query_id,output", _untraced_cases(),
                         ids=[case[0] for case in _untraced_cases()])
def test_report_rescore_reloads_saved_rows_when_answers_are_incomplete(
    tmp_path, query_id, output
):
    _write_corpus(tmp_path)
    destination = tmp_path / "run"

    record = quail_b.run(
        lambda spec, tables: output,
        queries=[query_id],
        output_dir=destination,
        root=tmp_path,
        accuracy=False,
    )
    metrics = record["queries"][0]["metrics"]

    quail_b.report(destination, rescore=True, root=tmp_path)

    rescored = json.loads((destination / "run.json").read_text())
    assert rescored["queries"][0]["status"] == "complete"
    assert rescored["queries"][0]["metrics"] == metrics


def test_report_rescore_skips_rows_file_for_complete_traced_run(tmp_path):
    _write_corpus(tmp_path)
    destination = tmp_path / "run"

    def execute(spec, tables):
        return quail_b.RunOutput(
            {"filter-1": pa.table({"r": ["r0", "r1"], "answer": [True, False]})},
            {},
            pa.table({"r": ["r0"]}),
            runtime_s=1.0,
        )

    record = quail_b.run(
        execute,
        queries=["IMDB-1"],
        output_dir=destination,
        root=tmp_path,
        accuracy=False,
    )
    (destination / "IMDB-1" / "rows.parquet").unlink()

    quail_b.report(destination, rescore=True, root=tmp_path)

    rescored = json.loads((destination / "run.json").read_text())
    assert rescored["queries"][0]["status"] == "complete"
    assert rescored["queries"][0]["metrics"] == record["queries"][0]["metrics"]
