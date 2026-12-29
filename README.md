# QUAIL-B

QUAIL-B is an AI SQL benchmark containing 130 queries across 11 datasets. The
datasets are diverse, spanning movie reviews, adverse drug reaction reports,
fact verification claims, legal citations, commercial contracts, SEC filings,
sales call transcripts, and software, terminal, and customer support agent
traces. Each query is distributed as a [Substrait](https://substrait.io/) plan
with input tables and an evaluation harness. A subset of queries have published
reference labels.

Example query (`IMDB-4`):

```sql
SELECT r.id AS r, a.id AS a
FROM reviews AS r
JOIN aspects AS a
  ON AI.IF(('Does this review discuss this movie aspect? Review: ', r.body,
            ' Aspect: ', a.aspect))
WHERE AI.IF(('This review mentions a positive aspect of the movie: ', r.body))
  AND AI.IF(('This review discusses the ending of the movie: ', r.body));
```

Query plans are stored as [Substrait](https://substrait.io/) ProtoJSON under
[`quail_b/plans/`](quail_b/plans/).

## Installation

```sh
uv add "quail-b @ git+https://github.com/fsdatalab/quail-bench.git"
```

## Usage

Implement an adapter function accepting a `QuerySpec` and a dictionary of input
tables, then pass the adapter to `quail_b.run`:

```python
import pyarrow as pa
import quail_b


def run_query(query: quail_b.QuerySpec, tables: dict[str, pa.Table]):
    rows, runtime_s = engine.execute(query.plan, tables)
    return quail_b.RunOutput(
        filter_answers=None,
        join_answers=None,
        rows=rows,
        runtime_s=runtime_s,
    )


quail_b.run(
    run_query,
    queries=["IMDB-4"],
    scale_factor=0.1,
    output_dir="results/imdb_4",
    metadata={"engine": "my_engine", "model": "Qwen/Qwen3-4B-FP8"},
    gpu_count=1,
    gpu_hourly_rate_usd=3.9492,
)
```

`runtime_s` measures query execution through completion of asynchronous model
and GPU work. Exclude engine startup, model loading, result collection, scoring,
and I/O outside execution.

`quail_b.run` executes queries sequentially, saves outputs after each query,
updates `run.json`, and writes `report.md` and `measurements.parquet` on
completion. The run halts on the first adapter or scoring error.

| Parameter | Default | Description |
| --- | --- | --- |
| `run_query` | required | Engine adapter function |
| `queries` | `None` | Query IDs to execute (`None` runs the 85 labeled queries) |
| `scale_factor` | `0.1` | Scale factor: `0.1`, `0.5`, or `1.0` (`SEC-*` uses `1.0`) |
| `output_dir` | required | New output directory for run artifacts |
| `metadata` | `None` | JSON object recording engine, model, and settings |
| `gpu_count` | `1` | GPUs allocated per query |
| `gpu_hourly_rate_usd` | `None` | Hourly rate per GPU for cost calculation |
| `accuracy` | `False` | Load reference labels and score accuracy (labeled queries only) |
| `collection_id` | `None` | Reference label collection ID (default: published) |
| `cache_dir` | `None` | Local download cache (default: `~/.cache/quail-b`) |
| `data_dir` | `None` | Local Parquet input directory overriding downloads |
| `root` | `None` | Local mirror of the published bucket for offline runs |

See [docs/adapter.md](docs/adapter.md) for the `QuerySpec`, `RunOutput`,
operator answer, and `prompt_pieces` specifications.

## Workload

Queries combine seven AI operators (`ai_filter`, `ai_join`, `ai_classify`,
`ai_score`, `ai_extract`, `ai_map`, `ai_sae_features`) with relational scans,
predicates, sorting, grouping, and limits.

| Dataset | Queries | Tables | Task | Labeled |
| --- | --- | --- | --- | --- |
| IMDB | IMDB-1 to IMDB-27 | `reviews`, `aspects` | Review aspects, sentiment, extraction, maps, SAE | IMDB-1 to IMDB-15 |
| BioDEX | BIO-1 to BIO-7 | `reports`, `terms` | Adverse drug reactions | BIO-1 to BIO-6 |
| FEVER | FEV-1 to FEV-11 | `claims`, `evidence` | Fact verification | FEV-1 to FEV-11 |
| LePaRD | LEP-1 to LEP-6 | `citation_contexts`, `citation_passages` | Legal citations | LEP-1 to LEP-6 |
| SWE-Next | AGENT-1 to AGENT-6 | `agent_traces` | Software agent trajectories | AGENT-1 to AGENT-5 |
| SWE-Next | REL-AGENT-1 to REL-AGENT-9 | `agent_traces` | Relational operators over trajectories | REL-AGENT-1 to REL-AGENT-7 |
| tau-bench | SUPPORT-1 to SUPPORT-7 | `support_traces`, `support_messages` | Customer support agent traces | SUPPORT-1 to SUPPORT-6 |
| SWE-rebench | RUNS-1 to RUNS-4 | `issue_runs`, `issue_messages` | Repeated coding agent runs | RUNS-1 to RUNS-4 |
| Terminal Wrench | WRENCH-1 to WRENCH-9 | `wrench_runs`, `wrench_steps` | Verifier exploits in terminal runs | WRENCH-1 to WRENCH-5 |
| CRMArena-Pro | SALES-1 to SALES-11 | `sales_calls` | B2B and B2C sales call transcripts | SALES-1 to SALES-5 |
| CUAD | CUAD-1 to CUAD-23 | `contracts`, `clause_types` | Commercial contract clauses | CUAD-1 to CUAD-15 |
| SEC-EDGAR | SEC-1 to SEC-10 | `sec_filings` | Form 8-K corporate filings | none |

Extension signatures are declared in
[`quail_b/substrait_extensions.yaml`](quail_b/substrait_extensions.yaml).
Query order and metadata reside in
[`quail_b/plans/catalog.json`](quail_b/plans/catalog.json). See
[docs/queries.md](docs/queries.md) for per-query descriptions and operator
shapes.

## Scale Factors and Data

Scale factors `0.1`, `0.5`, and `1.0` sample 10%, 50%, and 100% of each
dataset's target size using fixed seeds over fixed upstream revisions (SEC
filings are published at `1.0` only). The first run fetches required Parquet
tables (and reference labels, when `accuracy=True`) from `s3://quail-bench`
into `~/.cache/quail-b` (override with `QUAIL_B_CACHE_DIR` or `cache_dir`).
Every loaded table is verified against its published corpus hash.

Accuracy is not a primary focus of QUAIL-B, and only a subset of queries (85 of
130) have published reference labels. Most published filter, join, and
classification labels are outputs of `Qwen/Qwen3-32B-FP8`; upstream human
annotations are used for the FEVER support join, the LePaRD citation join, and
CUAD filters, joins, governing-law classification, and spans. Accuracy scoring
is disabled by default; pass `accuracy=True` to score queries with published
labels.

See [docs/data.md](docs/data.md) for scale-factor row counts, memory usage,
S3 layout, published corpus and collection IDs, and direct label loading.

## Metrics and Output

Every run reports query latency (`runtime_s`). Setting `accuracy=True` enables
output row precision, recall, F1, exact match, and operator-level accuracy
(predicate, label, and span F1) on queries with published labels. Optional
adapter outputs enable document and join throughput, token counts (input,
output, proxy, fresh, and prefix-KV minimum), KV regret, and GPU cost. Metrics
lacking required inputs appear as `unavailable` in `report.md` and `null` in
`run.json` and `measurements.parquet`. See [docs/metrics.md](docs/metrics.md)
for exact definitions.

Run directory layout:

```text
<output_dir>/
  report.md             # summary metrics table
  run.json              # config, corpus/collection IDs, status, metrics
  measurements.parquet  # one row per query
  <QUERY_ID>/
    plan.substrait
    rows.parquet
    filters-0.parquet
    joins-0.parquet
    classifications-0.parquet
    scores-0.parquet
    prompt_pieces.json
```

Outputs are persisted before scoring. Rescore a completed directory with:

```sh
quail-b report <output_dir>
```

## Documentation

- [docs/queries.md](docs/queries.md): Query catalog and operator shapes
- [docs/adapter.md](docs/adapter.md): Adapter contract, Substrait rules, and answer schemas
- [docs/prompts.md](docs/prompts.md): Prompt templates and rendering rules
- [docs/metrics.md](docs/metrics.md): Metric requirements, formulas, and KV accounting
- [docs/data.md](docs/data.md): Table row counts, S3 layout, hashes, and label loading

## Development

```sh
git clone https://github.com/fsdatalab/quail-bench.git
cd quail-bench
uv sync
uv run pytest -q
```

## License

QUAIL-B is distributed under the [MIT License](LICENSE). Source data in input
tables retain their respective upstream licenses.
