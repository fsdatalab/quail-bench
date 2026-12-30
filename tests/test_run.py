"""Run and rescore published-format inputs without an inference engine."""

import json
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import quail_b
from quail_b.data import (
    DATA_SEED,
    GROUND_TRUTH_ROOT,
    PUBLISHED_CORPORA,
    SOURCE_REVISIONS,
    corpus_identity,
)
from quail_b.run import _write_json


def _inputs(root, sf):
    spec = quail_b.get_query("IMDB-4")
    tables = {
        "reviews": pa.table({"id": ["r0", "r1"], "body": ["good", "bad"]}),
        "aspects": pa.table({"id": ["a0"], "aspect": ["acting"]}),
    }
    corpus_id = PUBLISHED_CORPORA[sf]
    corpus = root / GROUND_TRUTH_ROOT / "corpora" / corpus_id
    corpus.mkdir(parents=True)
    manifest = corpus_identity(tables, sf, DATA_SEED, SOURCE_REVISIONS)
    manifest["corpus_id"] = corpus_id
    _write_json(corpus / "manifest.json", manifest)
    for name, table in tables.items():
        pq.write_table(table, corpus / f"{name}.parquet")
    collection_id = f"gt_{sf}"
    collection = root / GROUND_TRUTH_ROOT / "collections" / collection_id
    collection.mkdir(parents=True)
    label_sets = {}
    predicates = [
        ("filter", filter_spec.prompt, None)
        for filter_spec in spec.info.filters
    ] + [("join", spec.info.joins[0].prompt, "aspects")]
    for index, (kind, template, right) in enumerate(predicates):
        key = f"predicate_{index}"
        label_id = f"ls_{sf}_{index}"
        label_sets[key] = label_id
        directory = root / GROUND_TRUTH_ROOT / "label_sets" / key / label_id
        directory.mkdir(parents=True)
        _write_json(directory / "manifest.json", {
            "status": "complete", "rows": 2, "source_rows": {"test": 2},
            "predicate": {
                "key": key, "template": template, "kind": kind,
                "left_table": "reviews", "left_column": "body",
                "right_table": right, "right_column": "aspect" if right else None,
            },
        })
        pq.write_table(pa.table({
            "predicate_key": [key, key], "label_set_id": [label_id, label_id],
            "left_id": ["r0", "r1"], "right_id": ["a0" if right else None] * 2,
            "answer": [True, True],
        }), directory / "labels.parquet")
    _write_json(collection / "manifest.json", {
        "status": "complete", "collection_id": collection_id,
        "corpus_id": corpus_id, "scale_factor": sf,
        "label_sets": label_sets, "summary": {"model": "test"},
    })
    _write_json(corpus / "active_collection.json", {"collection_id": collection_id})
    return collection_id


def test_join_runs_at_all_scales_and_report_cli(tmp_path):
    calls = []

    def execute(spec, tables):
        calls.append(spec.id)
        assert set(tables) == {"reviews", "aspects"}
        return quail_b.RunOutput(
            {filter_spec.id: pa.table({
                "r": ["r0", "r1"], "answer": [True, True]})
             for filter_spec in spec.info.filters},
            {"join-1": pa.table({
                "r": ["r0", "r1"], "a": ["a0", "a0"], "answer": [True, True]})},
            pa.table({"r": ["r0", "r1"], "a": ["a0", "a0"]}),
            runtime_s=2.0)

    for sf in PUBLISHED_CORPORA:
        _inputs(tmp_path, sf)
        destination = tmp_path / f"run-{sf}"
        record = quail_b.run(
            execute, queries=["IMDB-4"], scale_factor=sf,
            output_dir=destination, root=tmp_path, gpu_count=2,
            gpu_hourly_rate_usd=3.6, accuracy=True)
        assert record["schema_version"] == 2
        metrics = record["queries"][0]["metrics"]
        assert metrics["input_rows"] == {"r": 2, "a": 1}
        assert metrics["input_tokens"] is None
        assert metrics["input_tokens_per_second"] is None
        assert metrics["output_tokens"] is None
        assert metrics["output_tokens_per_second"] is None
        assert metrics["proxy_output_tokens"] is None
        assert metrics["fresh_tokens"] is None
        assert metrics["minimum_tokens"] is None
        assert metrics["regret_tokens"] is None
        assert metrics["evaluated_document_pairs"] == 2
        assert metrics["document_pairs_per_second"] == 1.0
        assert metrics["cost_usd"] == 0.004
        assert metrics["cost_usd_per_million_input_tokens"] is None
        assert metrics["cost_usd_per_million_output_tokens"] is None
        assert metrics["kv_regret_percent"] is None
        assert metrics["accuracy"]["output_accuracy"]["exact_match"]
        plan_path = destination / "IMDB-4/plan.substrait"
        assert plan_path.read_bytes() == quail_b.get_query("IMDB-4").plan_bytes
        assert record["queries"][0]["files"]["plan"] == "plan.substrait"
        before = (destination / "report.md").read_text()
        quail_b.report(destination, rescore=False)
        assert (destination / "report.md").read_text() == before
        completed = subprocess.run(
            [sys.executable, "-m", "quail_b", "report", str(destination),
             "--root", str(tmp_path)], capture_output=True, text=True, timeout=30)
        assert completed.returncode == 0, completed.stderr
        assert str(destination / "report.md") in completed.stdout
    assert calls == ["IMDB-4"] * 3


@pytest.mark.parametrize("hourly_rate", [None, 0.0, 3.6])
def test_prompt_pieces_give_the_minimum_and_the_regret(
        tmp_path, monkeypatch, hourly_rate):
    import quail_b.minimum

    def encode(texts):
        return [[byte + 1 for byte in text.encode("utf-8")] for text in texts]

    loaded = []
    monkeypatch.setattr(quail_b.minimum, "load_tokenizer",
                        lambda name: loaded.append(name) or encode)
    _inputs(tmp_path, 0.1)
    spec = quail_b.get_query("IMDB-4")
    pieces = {
        "tokenizer": "test-tokenizer", "preamble": [1, 2],
        "filters": [
            {"id": filter_spec.id, "tail": [10 + index, 20]}
            for index, filter_spec in enumerate(spec.info.filters)
        ],
        "joins": [{"id": "join-1", "anchor": "r", "frame": [30, 31],
                   "label": [40], "tail": [50, 51, 52]}],
    }

    def execute(spec, tables):
        return quail_b.RunOutput(
            {filter_spec.id: pa.table({
                "r": ["r0", "r1"], "answer": [True, True]})
             for filter_spec in spec.info.filters},
            {"join-1": pa.table({
                "r": ["r0", "r1"], "a": ["a0", "a0"], "answer": [True, True]})},
            pa.table({"r": ["r0", "r1"], "a": ["a0", "a0"]}),
            runtime_s=2.0, measurements={"fresh_tokens": 1000},
            prompt_pieces=pieces)

    destination = tmp_path / "run"
    record = quail_b.run(execute, queries=["IMDB-4"], output_dir=destination,
                         root=tmp_path, gpu_count=2,
                         gpu_hourly_rate_usd=hourly_rate, accuracy=True)
    metrics = record["queries"][0]["metrics"]
    # the preamble once, then "good" and "bad" (4 and 3 tokens, sharing
    # nothing); per review the two filter tails and the frame, which
    # share nothing; per pair the label, "acting", and the tail
    stages = len(spec.info.filters)
    assert stages == 2
    minimum = (2 + 4 + 3) + 2 * (2 * 2 + 2) + 2 * (1 + 6 + 3)
    assert metrics["minimum_tokens"] == minimum
    assert metrics["input_tokens"] == 65
    assert metrics["input_tokens_per_second"] == 32.5
    assert metrics["output_tokens"] == 6
    assert metrics["output_tokens_per_second"] == 3.0
    assert metrics["proxy_output_tokens"] == 0
    assert metrics["regret_tokens"] == 1000 - minimum
    cost = None if hourly_rate is None else 2 / 3600 * 2 * hourly_rate
    cost_per_million = None if cost is None else cost / 65 * 1e6
    cost_per_million_output = None if cost is None else cost / 6 * 1e6
    regret_percent = 100 * (1000 - minimum) / 1000
    assert metrics["cost_usd_per_million_input_tokens"] == cost_per_million
    assert metrics["cost_usd_per_million_output_tokens"] == cost_per_million_output
    assert metrics["kv_regret_percent"] == regret_percent
    assert loaded == ["test-tokenizer"]
    saved = json.loads((destination / "IMDB-4/prompt_pieces.json").read_text())
    assert saved == pieces

    quail_b.report(destination, root=tmp_path)
    rescored = json.loads((destination / "run.json").read_text())
    assert rescored["queries"][0]["metrics"] == metrics
    table = pq.read_table(destination / "measurements.parquet")
    assert table.to_pylist()[0] == {
        "query": "IMDB-4", "runtime_s": 2.0, "fresh_tokens": 1000,
        "input_tokens": 65, "input_tokens_per_second": 32.5,
        "output_tokens": 6, "output_tokens_per_second": 3.0,
        "proxy_output_tokens": 0,
        "minimum_tokens": minimum, "regret_tokens": 1000 - minimum,
        "regret_approximate": False, "proxy_input_tokens": 0,
        "evaluated_document_pairs": 2, "input_rows": 3,
        "answers_evaluated": 2 * stages + 2, "answers_correct": 2 * stages + 2,
        "labels_evaluated": None, "labels_correct": None,
        "spans_evaluated": None,
        "span_token_f1": None,
        "predicted_rows": 2, "expected_rows": 2, "matching_rows": 2,
        "cost_usd": cost,
        "cost_usd_per_million_input_tokens": cost_per_million,
        "cost_usd_per_million_output_tokens": cost_per_million_output,
        "kv_regret_percent": regret_percent,
    }
    assert "| IMDB-4 | r: 2, a: 1 | 65 | 1000 |" in (
        destination / "report.md").read_text()

    report_text = (destination / "report.md").read_text()
    assert (
        "Input tokens/s | Output tokens/s | $/million input tokens | KV regret (%)"
        in report_text
    )
    assert "Output tokens | Proxy output tokens |" in report_text
    assert "| 95.9 |" in report_text

    def empty(spec, tables):
        output = execute(spec, tables)
        output.filter_answers = {
            key: table.slice(0, 0) for key, table in output.filter_answers.items()}
        output.join_answers = {
            key: table.slice(0, 0) for key, table in output.join_answers.items()}
        output.rows = output.rows.slice(0, 0)
        output.measurements = {"fresh_tokens": 0}
        return output

    empty_record = quail_b.run(
        empty, queries=["IMDB-4"], output_dir=tmp_path / "empty", root=tmp_path,
        gpu_hourly_rate_usd=3.6)
    empty_metrics = empty_record["queries"][0]["metrics"]
    assert empty_metrics["input_tokens"] == 0
    assert empty_metrics["output_tokens"] == 0
    assert empty_metrics["output_tokens_per_second"] == 0.0
    assert empty_metrics["proxy_output_tokens"] == 0
    assert empty_metrics["cost_usd_per_million_input_tokens"] is None
    assert empty_metrics["cost_usd_per_million_output_tokens"] is None
    assert empty_metrics["kv_regret_percent"] is None

    def broken(spec, tables):
        output = execute(spec, tables)
        output.prompt_pieces = {"tokenizer": "test-tokenizer", "joins": []}
        return output

    with pytest.raises(ValueError, match="missing filter operators"):
        quail_b.run(broken, queries=["IMDB-4"], output_dir=tmp_path / "broken",
                    root=tmp_path)

    def without_fresh(spec, tables):
        output = execute(spec, tables)
        output.measurements = {}
        return output

    with pytest.raises(ValueError, match="fresh_tokens"):
        quail_b.run(without_fresh, queries=["IMDB-4"],
                    output_dir=tmp_path / "no-fresh", root=tmp_path)

    def too_few(spec, tables):
        output = execute(spec, tables)
        output.measurements = {"fresh_tokens": 1}
        return output

    with pytest.raises(ValueError, match="below the minimum"):
        quail_b.run(too_few, queries=["IMDB-4"],
                    output_dir=tmp_path / "too-few", root=tmp_path)


def test_saved_answers_survive_scoring_failure_and_can_move(tmp_path):
    import shutil

    collection = _inputs(tmp_path, 0.1)

    def execute(spec, tables):
        return quail_b.RunOutput(
            None, None, pa.table({"r": ["r0"], "a": ["a0"]}), runtime_s=2.0)

    destination = tmp_path / "run"
    quail_b.run(execute, queries=["IMDB-4"], output_dir=destination,
                root=tmp_path, accuracy=True)
    record = json.loads((destination / "run.json").read_text())
    assert record["queries"][0]["metrics"]["document_pairs_per_second"] is None
    shutil.copytree(destination, tmp_path / "copied")
    quail_b.report(tmp_path / "copied", root=tmp_path)
    record["queries"][0]["files"]["rows"] = "../../outside.parquet"
    _write_json(destination / "run.json", record)
    with pytest.raises(ValueError, match="outside the query directory"):
        quail_b.report(destination, root=tmp_path)

    def missing_label(spec, tables):
        table = tmp_path / GROUND_TRUTH_ROOT / "label_sets/predicate_2/ls_0.1_2"
        labels = pq.read_table(table / "labels.parquet")
        pq.write_table(labels.slice(0, 1), table / "labels.parquet")
        return quail_b.RunOutput(
            None,
            {"join-1": pa.table({
                "r": ["r1"], "a": ["a0"], "answer": [True]})},
            pa.table({"r": ["r1"], "a": ["a0"]}), runtime_s=2.0)

    quail_b.run(
        missing_label, queries=["IMDB-4"], output_dir=tmp_path / "pinned",
        root=tmp_path, collection_id=collection, accuracy=True)
    with pytest.raises(ValueError, match="loaded 1 rows"):
        quail_b.report(tmp_path / "pinned", root=tmp_path)
    assert (tmp_path / "pinned/IMDB-4/rows.parquet").exists()


def test_a_run_without_reference_labels_saves_answers_and_no_accuracy(tmp_path):
    _inputs(tmp_path, 0.1)

    def execute(spec, tables):
        return quail_b.RunOutput(
            None,
            {"join-1": pa.table({"r": ["r1"], "a": ["a0"], "answer": [True]})},
            pa.table({"r": ["r1"], "a": ["a0"]}), runtime_s=2.0)

    record = quail_b.run(execute, queries=["IMDB-4"], output_dir=tmp_path / "run",
                         root=tmp_path)
    assert record["collection_id"] is None
    (item,) = record["queries"]
    accuracy = item["metrics"]["accuracy"]
    assert accuracy["answer_accuracy"] is None
    assert accuracy["output_accuracy"] is None
    assert accuracy["unlabeled_operators"] == ["filter-1", "filter-2", "join-1"]
    assert (tmp_path / "run/IMDB-4/rows.parquet").exists()
    quail_b.report(tmp_path / "run", root=tmp_path, rescore=True)
    assert "Reference collection: none loaded" in (
        tmp_path / "run/report.md").read_text()


def test_score_answers_are_saved_read_back_and_checked(tmp_path):
    from quail_b.run import _read_output, _save_output, _validate_output

    spec = quail_b.get_query("REL-AGENT-4")
    scores = pa.table({"t": ["tr0", "tr1"], "score": [0.9, 0.1]})
    rows = pa.table({"t": ["tr0"], "recovered_score": [0.9]})
    output = quail_b.RunOutput({}, {}, rows, runtime_s=1.0,
                               score_answers={"score-1": scores})
    paths = _save_output(tmp_path / "q", output, spec)
    assert paths["scores"] == [{"key": "score-1", "path": "scores-0.parquet"}]
    loaded = _read_output(tmp_path / "q", {"files": paths})
    assert loaded.score_answers["score-1"].equals(scores)
    tables = {"agent_traces": pa.table({"id": ["tr0", "tr1"]})}
    with pytest.raises(ValueError, match="unknown score operator"):
        _validate_output(spec, quail_b.RunOutput(
            {}, {}, rows, runtime_s=1.0,
            score_answers={"score-9": scores}), tables)
    with pytest.raises(ValueError, match="non-null floats"):
        _validate_output(spec, quail_b.RunOutput(
            {}, {}, rows, runtime_s=1.0, score_answers={"score-1": pa.table(
                {"t": ["tr0"], "score": [1]})}), tables)


def test_output_tokens_and_proxy_output_tokens_in_run_and_report(
        tmp_path, monkeypatch):
    import quail_b.minimum

    monkeypatch.setattr(
        quail_b.minimum, "load_tokenizer",
        lambda name: lambda texts: [
            [byte + 1 for byte in text.encode("utf-8")] for text in texts])
    _inputs(tmp_path, 0.1)
    spec = quail_b.get_query("IMDB-4")
    pieces = {
        "tokenizer": "test-tokenizer", "preamble": [1, 2],
        "filters": [
            {"id": filter_spec.id, "tail": [10 + index, 20]}
            for index, filter_spec in enumerate(spec.info.filters)
        ],
        "joins": [{"id": "join-1", "anchor": "r", "frame": [30, 31],
                   "label": [40], "tail": [50, 51, 52]}],
    }

    def execute_proxy(spec, tables):
        return quail_b.RunOutput(
            {
                "filter-1": pa.table({
                    "r": ["r0", "r1"], "answer": [True, True],
                    "proxy": [False, True],
                }),
                "filter-2": pa.table({
                    "r": ["r0", "r1"], "answer": [True, True],
                    "proxy": [True, True],
                }),
            },
            {"join-1": pa.table({
                "r": ["r0", "r1"], "a": ["a0", "a0"],
                "answer": [True, True], "proxy": [False, True],
            })},
            pa.table({"r": ["r0", "r1"], "a": ["a0", "a0"]}),
            runtime_s=2.0, measurements={"fresh_tokens": 100},
            prompt_pieces=pieces)

    dest = tmp_path / "proxy-run"
    record = quail_b.run(execute_proxy, queries=["IMDB-4"], output_dir=dest,
                         root=tmp_path, gpu_hourly_rate_usd=3.6)
    metrics = record["queries"][0]["metrics"]
    # 1 model filter-1 row + 0 model filter-2 rows + 1 model join-1 row
    assert metrics["output_tokens"] == 2
    assert metrics["proxy_output_tokens"] == 4
    assert metrics["output_tokens_per_second"] == 1.0
    cost = 2 / 3600 * 3.6
    assert metrics["cost_usd_per_million_output_tokens"] == cost / 2 * 1e6
    quail_b.report(dest, root=tmp_path)
    rescored = json.loads((dest / "run.json").read_text())
    assert rescored["queries"][0]["metrics"] == metrics
    parquet_row = pq.read_table(dest / "measurements.parquet").to_pylist()[0]
    assert parquet_row["output_tokens"] == 2
    assert parquet_row["proxy_output_tokens"] == 4
    assert parquet_row["output_tokens_per_second"] == 1.0
    assert parquet_row["cost_usd_per_million_output_tokens"] == cost / 2 * 1e6

    # engine-reported output_tokens without prompt_pieces, and zero runtime
    def execute_reported(spec, tables):
        return quail_b.RunOutput(
            None, None, pa.table({"r": ["r0", "r1"], "a": ["a0", "a0"]}),
            runtime_s=4.0,
            measurements={"output_tokens": 20, "proxy_output_tokens": 5})

    reported_record = quail_b.run(
        execute_reported, queries=["IMDB-4"], output_dir=tmp_path / "reported",
        root=tmp_path, gpu_hourly_rate_usd=3.6)
    reported = reported_record["queries"][0]["metrics"]
    assert reported["output_tokens"] == 20
    assert reported["proxy_output_tokens"] == 5
    assert reported["output_tokens_per_second"] == 5.0
    assert reported["cost_usd_per_million_output_tokens"] == (
        4 / 3600 * 3.6 / 20 * 1e6)

    def execute_zero_time(spec, tables):
        return quail_b.RunOutput(
            None, None, pa.table({"r": ["r0", "r1"], "a": ["a0", "a0"]}),
            runtime_s=0.0, measurements={"output_tokens": 20})

    zero_time = quail_b.run(
        execute_zero_time, queries=["IMDB-4"], output_dir=tmp_path / "zero",
        root=tmp_path)["queries"][0]["metrics"]
    assert zero_time["output_tokens"] == 20
    assert zero_time["output_tokens_per_second"] is None
    assert zero_time["cost_usd_per_million_output_tokens"] is None


def test_validate_output_accepts_large_string_maps_and_extracts():
    from quail_b.run import _validate_output

    sales_spec = quail_b.get_query("SALES-9")
    sales_tables = {
        "sales_calls": pa.table({
            "id": pa.array(["c0", "c1"], pa.large_string()),
            "deal_stage": pa.array(["Negotiation", "Closed Won"], pa.large_string()),
            "transcript": pa.array(["price high", "looks good"], pa.large_string()),
        }),
    }
    sales_out = quail_b.RunOutput(
        {}, {},
        pa.table({
            "c": pa.array(["c0", "c1"], pa.large_string()),
            "objection": pa.array(["price high", None], pa.large_string()),
        }),
        runtime_s=0.5,
        map_answers={
            "map-1": pa.table({
                "c": pa.array(["c0"], pa.large_string()),
                "answer": pa.array(["price high"], pa.large_string()),
            }),
        },
    )
    _validate_output(sales_spec, sales_out, sales_tables)

    cuad_spec = quail_b.get_query("CUAD-23")
    cuad_tables = {
        "contracts": pa.table({
            "id": pa.array(["k0"], pa.large_string()),
            "text": pa.array(["Governed by Delaware law."], pa.large_string()),
        }),
    }
    cuad_out = quail_b.RunOutput(
        {}, {},
        pa.table({
            "c": pa.array(["k0"], pa.large_string()),
            "contract": pa.array(
                [{"governing_law": "Delaware law"}],
                type=pa.struct([("governing_law", pa.large_string())]),
            ),
        }),
        runtime_s=0.5,
        extract_answers={
            "extract-1": pa.table({
                "c": pa.array(["k0"], pa.large_string()),
                "answer": pa.array(["Delaware law"], pa.large_string()),
            }),
        },
    )
    _validate_output(cuad_spec, cuad_out, cuad_tables)


