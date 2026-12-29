# QUAIL-B Adapter Specification

This document defines the adapter signature, `QuerySpec`, Substrait plan
conventions, `RunOutput`, operator answer tables, engine measurements,
`prompt_pieces`, and run persistence.

## Adapter Function

```python
def run_query(
    query: quail_b.QuerySpec,
    tables: dict[str, pyarrow.Table],
) -> quail_b.RunOutput:
    ...
```

An adapter must complete one query or raise an exception. The harness halts on
the first exception and records the error in `run.json`. Minimal valid return:

```python
quail_b.RunOutput(
    filter_answers=None,
    join_answers=None,
    rows=rows,
    runtime_s=runtime_s,
)
```

## QuerySpec and Substrait Contract

| Attribute | Type | Description |
| --- | --- | --- |
| `id` | `str` | Stable query identifier (e.g., `IMDB-4`) |
| `description` | `str` | Concise query shape summary |
| `plan` | `substrait.plan_pb2.Plan` | Parsed [Substrait](https://substrait.io/) plan |
| `plan_bytes` | `bytes` | Serialized Substrait protobuf bytes |

Plans combine standard Substrait relational operators with extension functions
declared in [`quail_b/substrait_extensions.yaml`](../quail_b/substrait_extensions.yaml)
under URN `extension:org.fsdatalab.quail_b:functions_ai`. All `prompt`,
`question`, `labels`, `descriptions`, `pooling`, and `max_tokens` arguments are
compile-time constants (`max_tokens > 0`).

| Function | Compound signature in plan | Return type |
| --- | --- | --- |
| `ai_filter` | `ai_filter:str_str` | `boolean` |
| `ai_join` | `ai_join:str_str_str` | `boolean` |
| `ai_classify` (single) | `ai_classify:str_str_list_list` | `string` |
| `ai_classify` (joined) | `ai_classify:str_str_str_list_list` | `string` |
| `ai_score` | `ai_score:str_str` | `fp64` |
| `ai_extract` | `ai_extract:str_str` | `string` (nullable) |
| `ai_map` | `ai_map:str_str_i32` | `string` (nonnull) |
| `ai_sae_features` | `ai_sae_features:str_str_str` | `list<struct<feature: i32, strength: fp32>>` |

Each AI operator and each post-AI filter carries an operator ID in its Substrait
hint alias:

| Operator | Substrait form | Operator ID |
| --- | --- | --- |
| AI filter | `FilterRel` calling `ai_filter` | `filter-N` |
| OR filter | `FilterRel` calling `or:bool` over `ai_filter` | `or-filter-N` |
| AI join | `JoinRel` calling `ai_join` | `join-N` |
| Classification | `ProjectRel` calling `ai_classify` | `classify-N` |
| Score | `ProjectRel` calling `ai_score` | `score-N` |
| Extraction | `ProjectRel` calling `ai_extract` | `extract-N` |
| Map | `ProjectRel` calling `ai_map` (or `IfThen` over `ai_map`) | `map-N` |
| SAE features | `ProjectRel` calling `ai_sae_features` | `sae-features-N` |
| IN-list filter | `FilterRel` with `SingularOrList` | `in-list-N` |
| Starts-with filter | `FilterRel` calling `starts_with:str_str` | `starts-with-N` |
| Contains filter | `FilterRel` calling `contains:str_str` | `contains-N` |

### Plan Semantics

- `ai_classify`: Labels are distinct and prefix-free at the word level;
  `descriptions` has one entry per label (`""` denotes none). Output names end
  with `alias.column` (e.g., `r.sentiment`). In the 5-argument joined form,
  `ProjectRel` sits directly above the `JoinRel` of the anchor and partner
  relations, attaches its column to the anchor relation, and cannot be tested by
  an `in-list-N` filter.
- `in-list-N`: Retains rows whose label column matches a constant set; invokes
  no model calls.
- `starts-with-N`: Calls `starts_with` from
  `extension:io.substrait:functions_string` with
  `case_sensitivity: CASE_INSENSITIVE` (equivalent to `ILIKE '<prefix>%'`).
  Leading whitespace in reported map answers is significant; invokes no model
  calls.
- `contains-N`: Calls `contains` from `extension:io.substrait:functions_string`
  with `case_sensitivity: CASE_INSENSITIVE` (equivalent to `ILIKE '%<substr>%'`).
  For verbatim extractions, documents lacking the substring cannot match;
  invokes no model calls.
- `or-filter-N`: Combines two or more branches on one relation via `or:bool`
  (`extension:io.substrait:functions_boolean`), with at least one `ai_filter`
  branch and optional stored-column comparisons. Each `ai_filter` branch is
  keyed in `filter_answers` and `prompt_pieces["filters"]` as `or-filter-N:1`,
  `or-filter-N:2`, etc., recording only rows evaluated on that branch.
- `ai_extract`: Adds a nullable string column (`alias.column`). The root
  `ProjectRel` packs extracted columns into a single struct column (e.g.,
  `contract: struct<governing_law: string>`).
- `ai_map`: Adds a nonnull string column (`alias.column`) returned as a flat
  string column, not a struct field. Decodes greedily until end-of-turn or
  `max_tokens`. Conditional maps wrap `ai_map` in Substrait `IfThen`
  (`CASE WHEN <cond> THEN ai_map(...) ELSE NULL END`); `map_answers` contains
  only nonnull strings for evaluated rows while `rows` holds `NULL` for skipped
  rows.
- Unordered fetch: `FetchRel` with `offset = 0` and no `SortRel` permits any
  distinct subset of up to `count` matching rows.

## Input Tables

`tables` maps physical table names referenced by the plan to `pyarrow.Table`
objects (only tables scanned by the current query are included). Dictionary keys
use physical table names (e.g., `reviews`); `rows` and answer tables use
relation aliases (e.g., `r` for `reviews AS r`).

## RunOutput

| Field | Type | Used for |
| --- | --- | --- |
| `rows` | `pa.Table` | Required on every run |
| `runtime_s` | `float` | Required on every run |
| `filter_answers` | `dict[str, pa.Table] \| None` | Predicate accuracy, consistency checks, token metrics |
| `join_answers` | `dict[str, pa.Table] \| None` | Predicate accuracy, join throughput, token metrics |
| `classify_answers` | `dict[str, pa.Table] \| None` | Label accuracy, token metrics |
| `score_answers` | `dict[str, pa.Table] \| None` | Token metrics for `ai_score` queries |
| `extract_answers` | `dict[str, pa.Table] \| None` | Span accuracy, token metrics |
| `features_answers` | `dict[str, pa.Table] \| None` | Feature validation, token metrics |
| `map_answers` | `dict[str, pa.Table] \| None` | Map validation, token metrics |
| `measurements` | `dict` | Optional engine-reported counters |
| `prompt_pieces` | `dict \| None` | Token and KV regret metrics |

### Result Rows

For non-relational queries, `rows` contains one ID column per selected relation
alias (e.g., `r`, `a` for `IMDB-4`), plus any projected label columns (named by
the suffix after the alias, e.g., `sentiment`, `aspect_sentiment`), flat map
string columns, feature list columns, or extraction struct columns.

The harness rejects:

- missing or extra columns;
- null document IDs;
- IDs absent from the corresponding input table;
- duplicate ID tuples.

Column order and row order are ignored for non-relational queries. Null
extraction answers do not remove their row from `rows`.

For `REL-` queries, `rows` columns follow plan `output_name`: the alias for an
ID, the suffix after the alias for a column or label, and the bare name for an
aggregate measure (e.g., `trajectory_id`, `fixes`, `first_fix`, `longest` for
`REL-AGENT-6`). The harness rejects row counts exceeding `LIMIT` and invalid
IDs.

For join queries with stored-column `WHERE` predicates or equality join keys
(e.g., `SUPPORT-2`, `RUNS-3`), predicates may declare `pair_columns`,
`left_where`, and `right_where`. Reference label sets cover only pairs
satisfying those conditions; submitting answers outside those subsets fails
scoring.

### Runtime

`runtime_s` must be a finite, nonnegative float in seconds. It covers execution
from query entry through completion of all asynchronous model and GPU work. It
excludes engine startup, model loading, result materialization outside query
execution, scoring, and disk output.

## Operator Answer Tables

All answer dictionaries are optional. Pass `{}` when a query has zero operators
of a given kind, or `None` to omit that kind entirely. Every answer table must
have nonnull IDs present in its input table and at most one row per ID (or per
ID pair for joins and joined-row classifications).

### Filter and Join Answers

`filter_answers` maps `filter-N` (or `or-filter-N:k`) to a table with one alias
ID column and a nonnull boolean `answer` column. `join_answers` maps `join-N`
to a table with both input alias ID columns and a nonnull boolean `answer`
column. Record only tuples actually evaluated by the engine:

```python
filter_answers = {
    "filter-1": pa.table({"r": ["rv17", "rv42", "rv50"], "answer": [True, True, False]}),
    "filter-2": pa.table({"r": ["rv17", "rv42"], "answer": [True, False]}),
}
join_answers = {
    "join-1": pa.table({"r": ["rv17", "rv17"], "a": ["as0", "as6"], "answer": [True, False]}),
}
```

Filter and join tables may include an optional nonnull boolean `proxy` column.
Rows with `proxy=True` (answered without the target model, e.g., via embeddings
or a smaller model) are scored normally for accuracy, excluded from
`input_tokens`, `output_tokens`, `minimum_tokens`, and `regret_tokens`, and
counted separately in `proxy_input_tokens` and `proxy_output_tokens`. `proxy`
is honored only on filter and join answer tables.

When complete answer tables are returned for every operator in a query, the
harness verifies `rows` consistency against the answer tables (exact row count
and sampled row check), derives `evaluated_document_pairs` from join table row
counts, and computes token metrics from `prompt_pieces`.

### Classification and Score Answers

`classify_answers` maps `classify-N` to a table with the relation alias ID
column (or both anchor and partner alias columns for joined-row classification)
and a string `label` column restricted to the call's valid labels. Rows omitted
from `classify_answers` cannot pass an `in-list-N` filter or appear in `rows`.

```python
classify_answers = {
    "classify-1": pa.table({"r": ["rv17", "rv42"], "label": ["negative", "mixed"]}),
    "classify-2": pa.table({"r": ["rv17", "rv17"], "a": ["as0", "as6"], "label": ["negative", "mixed"]}),
}
```

`score_answers` maps `score-N` to a table with the relation alias ID column and
a float `score` column (`{"t": [...], "score": [...]}`), used for token
accounting.

### Extraction, Map, and SAE Feature Answers

- `extract_answers` maps `extract-N` to a table with the relation alias column
  and a nullable string `answer` column (`None` indicates no span). Values must
  match the corresponding struct fields in `rows`.
- `map_answers` maps `map-N` to a table with the relation alias column and a
  nonnull string `answer` column. Values must match the corresponding flat
  string columns in `rows`.
- `features_answers` maps `sae-features-N` to a table with the relation alias
  column and a nonnull `features` column of type
  `list<struct<feature: int32, strength: float32>>` (empty list if no nonzero
  features). Lists must match the corresponding column in `rows`.

## Measurements

QUAIL-B recognizes five keys in `measurements` (other JSON-serializable keys
are stored as engine metadata):

| Key | Type | Meaning |
| --- | --- | --- |
| `evaluated_document_pairs` | nonnegative `int` | Total pairs across all joins (overridden when complete `join_answers` exist) |
| `fresh_tokens` | nonnegative `int` | Input token positions processed by model forward passes (including decode inputs) |
| `input_tokens` | nonnegative `int` | Full length of all evaluated prompts, including KV hits |
| `output_tokens` | nonnegative `int` | Generated answer tokens across model-evaluated operators |
| `proxy_output_tokens` | nonnegative `int` | Generated answer tokens for `proxy=True` filter and join rows |

Reporting `input_tokens` without `prompt_pieces` enables input token throughput
and cost per million input tokens; minimum tokens and KV regret still require
`prompt_pieces`. When `input_tokens` is reported alongside `prompt_pieces` (for
engines that tokenize full prompts as a single string, e.g., vLLM), QUAIL-B
computes approximate KV regret (see [metrics.md](metrics.md#approximate-kv-regret)).
Reporting `output_tokens` or `proxy_output_tokens` overrides answer-derived
output counts without marking KV regret approximate.

## Prompt Pieces

`prompt_pieces` supplies token IDs surrounding documents so QUAIL-B can compute
input, output, minimum, and recomputed token counts:

| Entry | Type | Description |
| --- | --- | --- |
| `tokenizer` | `str` | Hugging Face tokenizer identifier |
| `preamble` | `list[int]` | Shared tokens preceding each first document |
| `filters` | `list[dict]` | `{"id": str, "tail": list[int]}` per filter (or OR branch) |
| `joins` | `list[dict]` | `{"id": str, "anchor": str, "frame": list[int], "label": list[int], "tail": list[int]}` |
| `classifies` | `list[dict]` | Filter form for single-document, join form for joined-row |
| `scores` | `list[dict]` | Filter form per score operator |
| `extracts` | `list[dict]` | Filter form per extract operator (tail through answer cue) |
| `maps` | `list[dict]` | Filter form per map operator (tail through `ANSWER:`) |
| `features` | `list[dict]` | Filter form per SAE operator (tail is question only, no answer cue) |

In join entries, `anchor` is the alias placed first, `frame` follows the anchor,
`label` precedes the partner, and `tail` follows the partner. Classification
entries must use the reference tail produced by `render_classify_prompt`
(labels by name) regardless of internal prompt encoding so minimum tokens stay
comparable across engines using the same tokenizer.

Requirements for `prompt_pieces` processing:

- complete answer tables for every filter, join, classify, score, extract, map,
  and SAE operator;
- each operator listed exactly once;
- `measurements["fresh_tokens"]` provided;
- tokenizer and token layout match execution (or `measurements["input_tokens"]`
  is also reported).

## Run Records and Rescoring

`run.json` records the QUAIL-B version, corpus ID, reference collection ID,
per-query plan hashes, per-query status, and metrics. On a scoring error, the
query status is `scoring_failed` and saved Parquet/JSON outputs are preserved.

`quail-b report <output_dir>` rescores saved outputs against the recorded corpus
and collection IDs. Installed query and corpus hashes must match those recorded
in `run.json`. Rescoring rewrites `run.json`, `report.md`, and
`measurements.parquet`.
