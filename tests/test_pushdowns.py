"""CPU tests for pushdown and unordered-limit draft queries."""

import pyarrow as pa
import pytest

import quail_b
from quail_b import minimum, prompts, scoring
from quail_b.labels import GroundTruthCollection, PredicateLabels
from quail_b.queries import get_query, queries
from quail_b.relational import expected_result, relational_accuracy
from quail_b.run import _query_hash, _validate_output
from quail_b.substrait import Contains, Fetch, Map, OrFilter
from tools.make_substrait_plans import (
    Contains as ContainsNode,
)
from tools.make_substrait_plans import (
    Extract,
    Filter,
    Join,
    Scan,
    Struct,
    build_plan,
)
from tools.make_substrait_plans import (
    Fetch as FetchNode,
)
from tools.make_substrait_plans import (
    Map as MapNode,
)
from tools.make_substrait_plans import (
    OrFilter as OrFilterNode,
)

PUSHDOWN_DRAFTS = (
    "IMDB-26", "IMDB-27", "REL-AGENT-8", "REL-AGENT-9",
    "SALES-9", "SALES-10", "SALES-11", "CUAD-23",
)

REVIEWS = pa.table({
    "id": ["r0", "r1", "r2", "r3"],
    "body": ["great film", "boring", "twist ending", "both great and twist"],
})
ASPECTS = pa.table({
    "id": ["a0", "a1"],
    "aspect": ["acting", "ending"],
})
SALES = pa.table({
    "id": ["c0", "c1", "c2"],
    "prev_call_id": pa.array([None, "c0", "c1"], pa.string()),
    "deal_stage": ["Negotiation", "Closed Won", "Negotiation"],
    "transcript": ["price too high", "looks great", "need discount"],
})
CONTRACTS = pa.table({
    "id": ["k0", "k1", "k2"],
    "text": [
        "Governed by the laws of Delaware.",
        "Governed by New York law.",
        "Delaware corporate law applies.",
    ],
})


def _filter_labels(key, template, ids, values):
    return PredicateLabels(
        key, f"ls_{key}",
        {"template": template, "kind": "filter"},
        {(row_id, None): value for row_id, value in zip(ids, values)},
        {"test": len(values)},
    )


def _join_labels(key, template, pairs):
    return PredicateLabels(
        key, f"ls_{key}",
        {"template": template, "kind": "join"},
        pairs,
        {"test": len(pairs)},
    )


def _imdb_truth():
    ids = REVIEWS["id"].to_pylist()
    join_pairs = {
        ("r0", "a0"): True, ("r0", "a1"): False,
        ("r1", "a0"): False, ("r1", "a1"): False,
        ("r2", "a0"): False, ("r2", "a1"): True,
        ("r3", "a0"): True, ("r3", "a1"): True,
    }
    return GroundTruthCollection("gt_test", "c_test", 0.1, None, {
        "f1": _filter_labels("f1", prompts.F1, ids, [True, False, False, True]),
        "f4": _filter_labels("f4", prompts.F4, ids, [False, False, True, True]),
        "j1": _join_labels("j1", prompts.DISCUSS_ASPECT, join_pairs),
    })


def test_pushdown_queries_are_drafts_and_decode_cleanly():
    published = queries()
    drafts = queries(include_draft=True)
    assert len(published) == 85
    assert all(query_id not in published for query_id in PUSHDOWN_DRAFTS)
    assert all(query_id in drafts for query_id in PUSHDOWN_DRAFTS)

    imdb26 = get_query("IMDB-26").info
    assert imdb26.relational
    assert imdb26.sort is None
    assert imdb26.fetch == Fetch("fetch-1", 0, 10)
    assert len(imdb26.filters) == 1

    imdb27 = get_query("IMDB-27").info
    assert imdb27.relational
    assert imdb27.sort is None
    assert imdb27.fetch == Fetch("fetch-1", 0, 10)
    assert len(imdb27.joins) == 1

    rel9 = get_query("REL-AGENT-9").info
    assert not rel9.relational
    assert len(rel9.or_filters) == 1
    assert isinstance(rel9.or_filters[0], OrFilter)
    assert rel9.or_filters[0].prompts == (prompts.AGENT_RECOVERED,)
    assert len(rel9.or_filters[0].column_tests) == 1
    test = rel9.or_filters[0].column_tests[0]
    assert (test.relation, test.column, test.comparison, test.value) == (
        "t", "turn_index", ">=", 10)
    assert [branch.id for branch in rel9.all_filters] == ["or-filter-1:1"]

    sales11 = get_query("SALES-11").info
    assert not sales11.relational
    assert sales11.joins[0].prompt == prompts.SALES_CHANGED_OFFER
    assert sales11.joins[0].on == (("id", "prev_call_id"),)
    assert len(sales11.maps) == 1
    assert len(sales11.starts_withs) == 1
    assert sales11.select == ("c1.id", "c2.id", "c2.objection")

    sales9 = get_query("SALES-9").info
    assert not sales9.relational
    (sales_map,) = sales9.maps
    assert isinstance(sales_map, Map)
    assert sales_map.condition is not None
    assert (sales_map.condition.column, sales_map.condition.comparison,
            sales_map.condition.value) == ("deal_stage", "=", "Negotiation")
    assert _query_hash(get_query("SALES-9")) != _query_hash(get_query("SALES-8"))

    cuad23 = get_query("CUAD-23").info
    assert not cuad23.relational
    assert cuad23.contains == (
        Contains("contains-1", "c", "governing_law", "delaware"),)

    rel8 = get_query("REL-AGENT-8").info
    assert rel8.relational
    assert rel8.select == ("t.trajectory_id",)
    assert rel8.having.tests == (("fixes", ">=", 2),)

    sales10 = get_query("SALES-10").info
    assert not sales10.relational
    assert sales10.select == ("c.id",)
    assert len(sales10.starts_withs) == 1


def test_unordered_fetch_on_filter_and_join_scores_any_valid_subset():
    truth = _imdb_truth()
    tables = {"reviews": REVIEWS, "aspects": ASPECTS}

    spec = quail_b.QuerySpec.from_plan(
        "T-F", "limit 1",
        build_plan(FetchNode(Filter(Scan("reviews", "r", "body"), prompts.F1), 1),
                   select=("r",)))
    # r3 is the second matching review, not the first, and is still exact
    result = relational_accuracy(spec, pa.table({"r": ["r3"]}), truth, tables)
    assert result["exact_match"]
    assert (result["predicted_rows"], result["expected_rows"],
            result["matching_rows"]) == (1, 1, 1)

    join_spec = quail_b.QuerySpec.from_plan(
        "T-J", "join limit 2",
        build_plan(
            FetchNode(
                Join(Scan("reviews", "r", "body"),
                     Scan("aspects", "a", "aspect"),
                     ("r", "a"), prompts.DISCUSS_ASPECT),
                2,
            ),
            select=("r", "a"),
        ))
    rows = pa.table({"r": ["r3", "r2"], "a": ["a1", "a1"]})
    output = quail_b.RunOutput({}, {}, rows, runtime_s=0.5)
    _validate_output(join_spec, output, tables)
    join_acc = scoring.evaluate(join_spec, output, truth, tables)
    assert join_acc["output_accuracy"]["exact_match"]
    assert expected_result(join_spec, truth, tables).num_rows == 2

    with pytest.raises(ValueError, match="fetch of 2"):
        _validate_output(
            join_spec,
            quail_b.RunOutput(
                {}, {}, pa.table({"r": ["r0", "r2", "r3"],
                                  "a": ["a0", "a1", "a1"]}),
                runtime_s=0.5,
            ),
            tables,
        )


def test_or_filter_short_circuit_scoring_and_token_minimum():
    spec = get_query("REL-AGENT-9")
    traces = pa.table({
        "id": ["s0", "s1", "s2", "s3"],
        "trace": ["short 0", "short 1", "long 2", "long 3"],
        "trajectory_id": ["A", "A", "A", "B"],
        "turn_index": [5, 5, 10, 15],
        "token_count": [100, 100, 5000, 8000],
    })
    truth = GroundTruthCollection("gt_test", "c_test", 0.1, None, {
        "rec": _filter_labels(
            "rec", prompts.AGENT_RECOVERED,
            traces["id"].to_pylist(), [True, False, False, True],
        ),
    })
    tables = {"agent_traces": traces}
    # Short-circuit: s2 and s3 pass turn_index >= 10, so only s0 and s1 run LLM
    output = quail_b.RunOutput(
        filter_answers={
            "or-filter-1:1": pa.table({
                "t": ["s0", "s1"],
                "answer": [True, False],
            }),
        },
        join_answers={},
        rows=pa.table({"t": ["s0", "s2", "s3"]}),
        runtime_s=0.5,
    )
    _validate_output(spec, output, tables)
    scores = scoring.evaluate(spec, output, truth, tables)
    assert scores["answer_accuracy"]["evaluated"] == 2
    assert scores["answer_accuracy"]["accuracy"] == 1.0
    assert scores["output_accuracy"]["exact_match"]

    pieces = minimum.validate_prompt_pieces(spec, {
        "tokenizer": "test",
        "preamble": [1],
        "filters": [{"id": "or-filter-1:1", "tail": [10, 11]}],
        "joins": [],
    })
    docs = minimum.DocumentTokens(
        tables, lambda texts: [[100 + i, 200 + i] for i, _ in enumerate(texts)])
    min_tokens = minimum.minimum_input_tokens(
        spec, pieces, output.filter_answers, {}, docs)
    # 1 preamble + 2 evaluated docs * 2 tokens + 2 tails * 2 tokens = 9
    assert min_tokens == 1 + 4 + 4


def test_sales11_validates_lifted_map_filter_above_join():
    spec = get_query("SALES-11")
    tables = {"sales_calls": SALES}
    # Lifted execution: join keeps only (c1, c2), so map runs only on c2
    output = quail_b.RunOutput(
        filter_answers={},
        join_answers={"join-1": pa.table({
            "c1": ["c0", "c1"],
            "c2": ["c1", "c2"],
            "answer": [False, True],
        })},
        rows=pa.table({
            "c1": ["c1"],
            "c2": ["c2"],
            "objection": ["price: wants a discount"],
        }),
        runtime_s=0.5,
        map_answers={"map-1": pa.table({
            "c2": ["c2"],
            "answer": ["price: wants a discount"],
        })},
    )
    _validate_output(spec, output, tables)
    assert scoring.can_score_from_answers(spec, output)


def test_conditional_map_validates_lazy_and_eager_runs():
    spec = get_query("SALES-9")
    tables = {"sales_calls": SALES}
    rows = pa.table({
        "c": ["c0", "c1", "c2"],
        "objection": pa.array(["price: high", None, "price: discount"],
                              pa.string()),
    })
    # Lazy run: calls map only on Negotiation rows (c0, c2)
    lazy = quail_b.RunOutput(
        {}, {}, rows, runtime_s=0.5,
        map_answers={"map-1": pa.table({
            "c": ["c0", "c2"],
            "answer": ["price: high", "price: discount"],
        })},
    )
    _validate_output(spec, lazy, tables)
    # Eager run: calls map on all 3 rows, masks c1 to NULL in output rows
    eager = quail_b.RunOutput(
        {}, {}, rows, runtime_s=0.5,
        map_answers={"map-1": pa.table({
            "c": ["c0", "c1", "c2"],
            "answer": ["price: high", "none", "price: discount"],
        })},
    )
    _validate_output(spec, eager, tables)
    # Non-null value where condition fails must be rejected
    bad = quail_b.RunOutput(
        {}, {},
        pa.table({
            "c": ["c0", "c1", "c2"],
            "objection": ["price: high", "none", "price: discount"],
        }),
        runtime_s=0.5,
        map_answers=eager.map_answers,
    )
    with pytest.raises(ValueError, match="differs"):
        _validate_output(spec, bad, tables)


def test_contains_filter_on_extract_scores_prefiltered_answers():
    spec = get_query("CUAD-23")
    tables = {"contracts": CONTRACTS}
    # CPU pre-filter skips k1 because "delaware" never appears in k1's text
    output = quail_b.RunOutput(
        {}, {},
        pa.table({
            "c": ["k0", "k2"],
            "contract": [
                {"governing_law": "State of Delaware"},
                {"governing_law": "Delaware corporate law"},
            ],
        }),
        runtime_s=0.5,
        extract_answers={"extract-1": pa.table({
            "c": ["k0", "k2"],
            "answer": ["State of Delaware", "Delaware corporate law"],
        })},
    )
    _validate_output(spec, output, tables)
    assert scoring.can_score_from_answers(spec, output)
    assert "contains-1" in scoring.unlabeled_operators(spec, None)
    assert _query_hash(spec) != _query_hash(get_query("CUAD-1"))


def test_sales10_and_rel_agent8_validate_early_stopping():
    sales10 = get_query("SALES-10")
    sales_out = quail_b.RunOutput(
        {}, {}, pa.table({"c": ["c0"]}), runtime_s=0.5,
        map_answers={"map-1": pa.table({
            "c": ["c0", "c1", "c2"],
            "answer": ["price", "timing", "competitor"],
        })},
    )
    _validate_output(sales10, sales_out, {"sales_calls": SALES})
    assert scoring.can_score_from_answers(sales10, sales_out)

    traces = pa.table({
        "id": ["s0", "s1", "s2", "s3", "s4"],
        "trace": ["t0", "t1", "t2", "t3", "t4"],
        "trajectory_id": ["A", "A", "A", "B", "B"],
        "turn_index": [5, 10, 15, 5, 10],
        "token_count": [100, 200, 300, 100, 200],
    })
    truth = GroundTruthCollection("gt_test", "c_test", 0.1, None, {
        "fix": _filter_labels(
            "fix", prompts.AGENT_IMPLEMENTED_FIX,
            traces["id"].to_pylist(), [True, True, True, True, False],
        ),
    })
    rel8 = get_query("REL-AGENT-8")
    # Early-stopped after 2 matches in trajectory A (s2 skipped)
    rel_out = quail_b.RunOutput(
        {"filter-1": pa.table({
            "t": ["s0", "s1", "s3", "s4"],
            "answer": [True, True, True, False],
        })},
        {}, pa.table({"trajectory_id": ["A"]}), runtime_s=0.5,
    )
    _validate_output(rel8, rel_out, {"agent_traces": traces})
    acc = scoring.evaluate(rel8, rel_out, truth, {"agent_traces": traces})
    assert acc["output_accuracy"]["exact_match"]
    assert acc["answer_accuracy"]["evaluated"] == 4


def test_invalid_pushdown_plans_are_rejected():
    reviews = Scan("reviews", "r", "body")
    with pytest.raises(ValueError, match="offset 0"):
        quail_b.QuerySpec.from_plan(
            "BAD-1", "bad",
            build_plan(FetchNode(Filter(reviews, prompts.F1), 5, offset=2),
                       select=("r",)))
    with pytest.raises(ValueError, match="at least two"):
        quail_b.QuerySpec.from_plan(
            "BAD-2", "bad",
            build_plan(OrFilterNode(reviews, (prompts.F1,)), select=("r",)))
    with pytest.raises(ValueError, match="substring"):
        quail_b.QuerySpec.from_plan(
            "BAD-3", "bad",
            build_plan(
                ContainsNode(Extract(reviews, "Q", "ans"), "ans", ""),
                select=("r", Struct("s", ("r.ans",))),
            ))
    with pytest.raises(ValueError, match="never used"):
        quail_b.QuerySpec.from_plan(
            "BAD-4", "bad",
            build_plan(
                MapNode(Scan("sales_calls", "c", "transcript", ("deal_stage",)),
                        prompts.SALES_MAP_OBJECTION, 32, "obj",
                        condition=("deal_stage", "=", "Negotiation")),
                select=("c",),
            ))
