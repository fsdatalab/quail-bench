# QUAIL-B

QUAIL-B is a benchmark for AI functions in SQL, or AI-SQL. It is actively being
developed. **The queries use AI-powered filters, joins, classification,
scoring, and extraction, plus relational grouping. Draft queries also generate
text with maps and return sparse autoencoder features.**

For example, query IMDB-4 finds the movie aspects that each review discusses,
for reviews that praise the movie and discuss its ending:

```sql
SELECT r.id AS r, a.id AS a
FROM reviews AS r
JOIN aspects AS a
  ON AI.IF(('Does this review discuss this movie aspect? Review: ', r.body,
            ' Aspect: ', a.aspect))
WHERE AI.IF(('This review mentions a positive aspect of the movie: ', r.body))
  AND AI.IF(('This review discusses the ending of the movie: ', r.body));
```

The query is written with BigQuery's
[`AI.IF`](https://cloud.google.com/bigquery/docs/reference/standard-sql/bigqueryml-syntax-ai-if)
function, and its prompts are shortened. QUAIL-B publishes each query as a
Substrait plan with the exact prompt text.

The benchmark contains 85 such queries over ten document collections: movie
reviews, adverse drug reaction reports, claims and evidence for fact
verification, legal citations, coding agent trajectories, customer support
agent traces, repeated coding agent runs, terminal agent runs, sales calls, and
commercial contracts. Each collection comes at three scale factors, with
reference answers for every filter, join, classification, and extraction.

To benchmark your engine, you write an adapter: a Python function that receives
one query and its input tables, runs the query on your engine, and returns the
result rows. QUAIL-B

- supplies each query as a [Substrait](https://substrait.io/) plan, with its
  prompts and [PyArrow](https://arrow.apache.org/docs/python/) input tables,
- validates your results and scores them against the reference answers, and
- writes a report of runtime, accuracy, and, if your adapter records them,
  token and KV metrics.

## Contents

- [Getting started](#getting-started)
- [Running the benchmark](#running-the-benchmark)
- [Queries](#queries)
- [Scale factors](#scale-factors)
- [Metrics](#metrics)
- [Results](#results)
- [Development](#development)
- [License](#license)

The [reference](docs/reference.md) specifies the full adapter contract,
including the optional predicate answers and token data, and the exact rules
for each metric.

## Getting started

QUAIL-B requires Python 3.12:

```sh
uv add "quail-b @ git+https://github.com/fsdatalab/quail-bench.git"
```

Write an adapter and run IMDB-4 at the smallest scale factor:

```python
import pyarrow as pa
import quail_b


def run_query(query: quail_b.QuerySpec, tables: dict[str, pa.Table]):
    # query.plan is the Substrait plan; tables maps table names to data
    rows, runtime_s = my_engine.execute(query.plan, tables)
    return quail_b.RunOutput(
        filter_answers=None,  # optional: the answer for each document
        join_answers=None,    # optional: the answer for each pair
        rows=rows,
        runtime_s=runtime_s,
    )


quail_b.run(
    run_query,
    queries=["IMDB-4"],
    scale_factor=0.1,
    output_dir="results/imdb_4",
    metadata={"engine": "my_engine", "model": "Qwen/Qwen3-4B-FP8"},
)
```

`my_engine.execute` represents a call to your own engine code, which you
write. Typically it translates the Substrait plan into your engine's AI SQL
dialect, such as
[BigQuery AI SQL](https://cloud.google.com/bigquery/docs/generative-ai-overview),
and runs it. It returns the result rows and the query execution time, measured
once all model and GPU work has finished. Engine startup and model loading
stay outside the timer.

`tables` is keyed by the physical table names in the plan, such as `reviews`
and `aspects`. `rows` holds document IDs, with one column for each alias in the
`SELECT` list. IMDB-4 selects `r.id` and `a.id`, so its rows look like:

```python
pa.table({"r": ["rv17", "rv17", "rv42"], "a": ["as0", "as6", "as6"]})
```

When the run finishes, `results/imdb_4/report.md` lists the query's runtime and
the precision and recall of its rows against the reference result.

## Running the benchmark

A full call to `quail_b.run` looks like:

```python
quail_b.run(
    run_query,
    queries=None,                        # None runs all 85 queries
    scale_factor=0.1,                    # 0.1, 0.5, or 1.0
    output_dir="results/vllm_qwen3_4b",  # must be a new directory
    metadata={"engine": "vllm", "model": "Qwen/Qwen3-4B-FP8"},
    gpu_count=1,
    gpu_hourly_rate_usd=3.9492,
)
```

QUAIL-B calls `run_query` once per query, in the order given. After each query
it saves the output, scores it, and updates `run.json`. At the end it writes
`report.md` and `measurements.parquet`, and returns the run record.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `run_query` | required | Your adapter |
| `queries` | `None` | Query IDs to run; `None` runs all 85 |
| `scale_factor` | `0.1` | Published scale factor: `0.1`, `0.5`, or `1.0` |
| `output_dir` | required | New directory for this run's results |
| `metadata` | `None` | JSON object saved with the run: engine, model, settings |
| `gpu_count` | `1` | GPUs used by each query, for cost |
| `gpu_hourly_rate_usd` | `None` | Price per GPU hour; `None` leaves cost unreported |
| `collection_id` | `None` | Reference collection; `None` uses the published one |
| `cache_dir` | `None` | Download cache; `None` uses `~/.cache/quail-b` |
| `data_dir` | `None` | Local input Parquet files, used in place of the download |
| `root` | `None` | Local mirror of the published data, for offline runs |

Record everything that affects performance in `metadata`: engine version,
model, batch sizes, cache settings, and warmup. The report shows only QUAIL-B's
measurements, so `metadata` is how you tell two runs apart later.

### Data and caching

The first run downloads the input tables and reference answers for the selected
queries from the public `s3://quail-bench` bucket. Later runs read them from
`~/.cache/quail-b`. Set `QUAIL_B_CACHE_DIR` or pass `cache_dir` to use another
location. QUAIL-B checks every loaded table against the published corpus
identity, so local files that differ from the published data fail the run.

Each reference answer takes about 25 bytes in memory. Loading every answer at
scale factor 0.1, about 1.2 million answers, takes about 2 seconds from the cache
and peaks at 0.62 GiB, input tables included. At scale factor 1.0, about 52 million
answers, budget about 3 GiB.

### Inspecting queries and tables

You can load any query or table directly while writing an adapter:

```python
query = quail_b.get_query("IMDB-4")
print(query.description)  # F1 -> F4 -> J1, 2 filters then 1 join
plan = query.plan         # a substrait.plan_pb2.Plan

reviews = quail_b.load_table("reviews", scale_factor=0.1)
print(reviews.num_rows)   # 5000
```

## Queries

The queries use seven AI functions, declared as Substrait extensions in
[`quail_b/substrait_extensions.yaml`](quail_b/substrait_extensions.yaml):

```text
ai_filter(prompt, document) -> boolean
ai_join(prompt, left_document, right_document) -> boolean
ai_classify(prompt, document, labels, descriptions) -> string
ai_classify(prompt, anchor, partner, labels, descriptions) -> string
ai_score(prompt, document) -> fp64
ai_extract(question, document) -> string or null
ai_map(prompt, document, max_tokens) -> nonnull string
ai_sae_features(prompt, document, pooling) -> list<struct<feature, strength>>
```

The plans combine them with scans, equality conditions, conjunction,
projection, and IN-list filters on label columns, such as
`r.sentiment IN ('negative', 'mixed')`. The first form of `ai_classify` labels
one document. The second labels the rows of a join: each row is the two
documents, one from each table, that the join kept, such as a review and one
aspect it discusses. The anchor is the document placed first in the prompt,
and the partner follows it. [Classification queries](#classification-queries)
lists the queries that use it.

| Dataset | Queries | Tables | Task |
| --- | --- | --- | --- |
| IMDB | IMDB-1 to IMDB-15 | `reviews`, `aspects` | Review aspects and sentiment |
| BioDEX | BIO-1 to BIO-6 | `reports`, `terms` | Adverse drug reactions |
| FEVER | FEV-1 to FEV-11 | `claims`, `evidence` | Fact verification |
| LePaRD | LEP-1 to LEP-6 | `citation_contexts`, `citation_passages` | Legal citations |
| SWE-Next | AGENT-1 to AGENT-5 | `agent_traces` | Software agent trajectories |
| SWE-Next | REL-AGENT-1 to REL-AGENT-7 | `agent_traces` | Relational operators over the trajectories |
| tau-bench | SUPPORT-1 to SUPPORT-6 | `support_traces`, `support_messages` | Customer support agent traces |
| SWE-rebench | RUNS-1 to RUNS-4 | `issue_runs`, `issue_messages` | Repeated coding agent runs of one issue |
| Terminal Wrench | WRENCH-1 to WRENCH-5 | `wrench_runs`, `wrench_steps` | Reward hacking in terminal agent runs |
| CRMArena-Pro | SALES-1 to SALES-5 | `sales_calls` | Sales calls about B2B and B2C deals |
| CUAD | CUAD-1 to CUAD-15 | `contracts`, `clause_types` | Clauses of commercial contracts, labeled by lawyers |

Within each dataset, the first queries have a single filter or join. Later
queries chain filters, filter both join inputs, scan one table under two
aliases, and chain three joins. The plans are stored as Substrait
ProtoJSON in [`quail_b/plans/`](quail_b/plans/), with their order and
descriptions in [`catalog.json`](quail_b/plans/catalog.json).

### Example: IMDB-4

IMDB-4, the query at the top of this page, has this operator tree:

```text
Project [r.id, a.id]
└── AI Join J1                   join-1
    ├── AI Selection F4          filter-2
    │   └── AI Selection F1      filter-1
    │       └── Scan reviews AS r
    └── Scan aspects AS a
```

`F1`, `F4`, and `J1` name the three prompts in the SQL above: positive aspect,
ending, and review discusses aspect. The plan stores them as string literals.
`filter-1`, `filter-2`, and `join-1` are operator IDs. The prompt text
comes from [`quail_b/prompts.py`](quail_b/prompts.py) and
[`quail_b/rendering.py`](quail_b/rendering.py). Every prompt starts with a
document, followed by a question that begins "Evaluate TRUE or FALSE for the
following question:", so an engine can reuse a document's KV across questions.

### Developing an adapter

The 85 queries have several different shapes: how many filters, joins,
classifications, extractions, and relational operators they have, and how
those operators are arranged in the plan. The table below lists one query for each distinct
shape, from simplest to most complex. Test your adapter on these queries first,
then run it on all 85.

| Query | Shape | What it tests |
| --- | --- | --- |
| IMDB-1 | One filter | Scans, prompt rendering, and result IDs |
| IMDB-2 | One join | Pair evaluation and two output columns |
| IMDB-4 | Two filters, then one join | Operator order |
| FEV-5 | Filters on both join inputs | Filters on each side of a join |
| IMDB-8 | Two joins sharing one input | Two aliases of one table |
| FEV-8 | Chain of three joins | Multiple joins |
| FEV-10 | Filtered join with equality | Equality and AI conditions together |
| BIO-4 | Three filters, two joins | Filters on two aliases of one table |
| FEV-11 | Classification returned and filtered | A label column, and an IN-list filter on it |
| AGENT-4 | Two classifications in a chain | Label descriptions, and a label filter feeding a classification |
| IMDB-15 | Classification of joined rows | A label of two documents, returned per pair |
| REL-AGENT-1 | Two `WHERE` conditions, then a filter | Conditions on stored columns before the model |
| REL-AGENT-2 | Filter, sort, offset, limit | Ordered and paged rows |
| REL-AGENT-4 | Score, sort, limit | `ai_score` and top-k |
| REL-AGENT-5 | Classify, group by a label, having | `COUNT`, `COUNT(DISTINCT)`, `HAVING`, label keys |
| REL-AGENT-6 | Filter, group by a column, having, limit | `MIN`, `MAX`, and a limit after an aggregate |
| CUAD-7 | Filter, then an extraction | An answer column copied from the document, null where the document has no answer |
| CUAD-10 | Three extractions of one document | Three questions that can reuse one document's KV |
| CUAD-15 | Filter, extraction, sort, limit | An answer column in a relational query |

### Classification queries

Twelve queries return or filter on a label chosen from a fixed list. Each asks
a question an analyst would ask of that collection, with a standard label list
where one exists, such as IMDb's genres or MedDRA's system organ classes.
Label length follows from the list, from one token for sentiment to eleven
for an organ class under the Qwen3 tokenizer. IMDB-14, LEP-6, and AGENT-4
have labels that start with the same words, as category names often do.

IMDB-15 (along with SUPPORT-3) classifies joined rows. It joins each negative
or mixed review with the movie aspects the review discusses. It then labels
each (review, aspect) row with the review's sentiment toward that aspect. For
example, the row of a review and the aspect "the acting" gets one of
positive, negative, neutral, or mixed.

| Query | Question | Labels |
| --- | --- | --- |
| IMDB-11 | What is the sentiment of each review? | 4, one token each |
| IMDB-12 | Among reviews that praise something (F1), what genre is each movie? | IMDb's 21 genres |
| IMDB-13 | Which aspects do negative or mixed reviews discuss? | Sentiment, as a filter before J1, returned per pair |
| IMDB-14 | What do negative or mixed reviews complain about most? | Sentiment, then 8 complaints; three start with "poor" and two with "too"; both returned |
| IMDB-15 | What sentiment does each negative or mixed review express toward each aspect it discusses? | Sentiment, as a filter before J1, then 4 sentiments per pair; both returned |
| BIO-5 | Which system organ class does each reaction term belong to? | MedDRA's 26 classes, 1 to 11 tokens |
| BIO-6 | Which cardiac or vascular reactions do serious reports describe? | Organ class, as a filter on one join input |
| FEV-11 | Which claims are about politics or history, and which topic? | 11 topics; one call returned and filtered |
| LEP-6 | Which passages do constitutional or criminal law excerpts cite? | 15 areas of law, as a filter before the join |
| AGENT-3 | How far have agents that recovered from a failed approach gotten? | 5 progress stages with descriptions, after a filter |
| AGENT-4 | For agents that changed the code, what did the latest test or reproduction run show? | Progress, then 4 test results with descriptions |
| AGENT-5 | For every trace: how far has the agent gotten, what is the project, and what kind of defect is the bug? | Progress, 27 PyPI topics, and 8 ODC defect types; three questions of one trace |

A classification answer is the label with the largest sum of label-token log
probabilities; the [reference](docs/reference.md#classification) defines the
prompt, the answer tables, and label accuracy.

### Extraction queries

Nine queries call `ai_extract(question, document)`. The call returns a span,
a run of words from the document that answers the question, or null if the
document does not answer it. Each query returns its answers as fields of one
struct column, `contract`.

- The reference answers are the spans lawyers marked in CUAD. A contract that
  states one thing in several places has several spans.
- An answer is scored by token F1 against its best-matching span. Token F1
  measures the overlap between the answer's words and the span's words.
- A null answer is right exactly where the document has no span.

For example, CUAD-3 asks what caps liability in each contract. The lawyers
marked a span in 49% of the contracts. For the other 51%, the right answer is
null. The [reference](docs/reference.md#extraction) defines the prompt, the
answer tables, and span accuracy.

CUAD ([Hendrycks et al., 2021](https://arxiv.org/abs/2103.06268), CC BY 4.0)
holds 510 commercial contracts from SEC filings. Lawyers marked 41 clause
categories in them: 8 fields answered with text and 33 clause types answered
Yes or No.

- The text fields include the parties, the agreement date, and the governing
  law.
- The Yes or No clause types include a non-compete and a cap on liability.

QUAIL-B builds two tables from CUAD:

- `contracts` holds the 449 contracts within 24,000 Qwen3 tokens. Each row
  holds one whole contract.
- `clause_types` holds the 33 Yes or No categories, each with the question the
  lawyers answered.

The queries use the lawyers' questions as written. The lawyers' answers are
the reference labels:

- The Yes or No answers label the filters and the join.
- The governing law answers label the classification.
- The marked spans label the extractions.

| Query | Question | Operators |
| --- | --- | --- |
| CUAD-1 | Which law governs each contract? | `ai_extract` of a short field; 84% have a span |
| CUAD-2 | What is the agreement date of each contract? | `ai_extract` of a date; 92% have a span |
| CUAD-3 | What caps liability in each contract? | `ai_extract` of a clause; 49% have a span, and the rest are null |
| CUAD-4 | Who are the parties to each contract? | `ai_extract` with several spans per contract |
| CUAD-5 | Which contracts can be terminated for convenience? | `ai_filter`; 33% pass |
| CUAD-6 | Which contracts have both a non-compete and an exclusivity commitment? | Two `ai_filter`s |
| CUAD-7 | What are the audit rights, where a contract grants any? | `ai_filter`, then `ai_extract` |
| CUAD-8 | What caps liability, in contracts that also require insurance? | Two `ai_filter`s, then `ai_extract` |
| CUAD-9 | What does each non-transferable license grant? | Two `ai_filter`s, then `ai_extract` |
| CUAD-10 | What are the agreement date, the expiration date, and the governing law of each contract? | Three `ai_extract`s of one document |
| CUAD-11 | How many contracts does each governing law cover? | 7 labels, `GROUP BY`, `COUNT`, `ORDER BY` |
| CUAD-12 | Among contracts requiring insurance, how many does each governing law cover? | `ai_filter`, then the classification and `GROUP BY` |
| CUAD-13 | Which clause types does each contract contain? | `ai_join` of contracts to the 33 clause types; 19% of pairs match |
| CUAD-14 | Which clause types do contracts with a change of control clause contain? | `ai_filter`, then the `ai_join` |
| CUAD-15 | When do the first 20 contracts terminable for convenience expire? | `ai_filter`, `ai_extract`, `ORDER BY`, `LIMIT` |
| CUAD-16 | What is the text of each clause category in each contract? | 41 `ai_extract`s of one document, one for each category; a draft |

Two IMDB queries also extract from every review. Each returns its answer as
the field of one struct column, `review`.

| Query | Question | Operators |
| --- | --- | --- |
| IMDB-16 | Which actor does each review name? | `ai_extract` of a name |
| IMDB-17 | What does each review say about the acting? | `ai_extract` of a long passage |

IMDB-16 and IMDB-17 have no reference answers yet, so they are not part of
the default 85 queries. Load them by ID with `accuracy=False`.

### Map queries

`ai_map(prompt, document, max_tokens)` generates a nonnull string for each
input document. Unlike extraction, its answer need not be copied from the
source. It decodes greedily until the model ends the turn or reaches the
positive, constant answer token limit. The prompt is a constant template,
`"{0}\n\n<instruction>"`; the document comes first so several maps can reuse
its KV. The [reference](docs/reference.md#maps) defines the exact rendering,
answer tables, and token accounting.

There are sixteen map drafts. Numbers below are answer token limits per call:

- **IMDB-20:** Return the negative arguments (64), a detailed summary (256),
  and the main topic (32), using three maps of the same review.
- **IMDB-21:** Return overall sentiment using IMDB-11's classification
  (`positive`, `negative`, `neutral`, `mixed`) and the detailed summary (256).
- **IMDB-22:** Retell the plot as the review describes it (1,024). Answers
  vary with the review, mostly far below the limit.
- **IMDB-23:** Retell the plot, rewrite the review as a balanced one, and
  list the films and people it names (1,024 each), using three maps of the same
  review.
- **IMDB-24:** Filter with the new question "Is this review negative?", then
  return the negative arguments (64), detailed summary (256), and main topic
  (32). This filter has no reference labels yet.
- **IMDB-25:** Classify sentiment as in IMDB-11, keep the `mixed` reviews, then
  give the detailed summary (256).
- **CUAD-17:** Summarize the parties and their roles (256).
- **CUAD-18:** Separately summarize parties and roles, term and termination,
  and governing law and venue (128 each).
- **CUAD-19:** Use the existing CUAD non-compete filter, then summarize the
  obligations and bound parties (256), with `ORDER BY c.id LIMIT 10`.
- **CUAD-20:** Extract the non-compete, exclusivity, and cap on liability
  clauses as CUAD-16 does, and write a summary of the contract (256).
- **CUAD-21:** List the main obligations, one line each, rewrite the key terms
  in plain English, and list the main defined terms with their definitions
  (1,024 each), using three maps of the same contract. Answers run to
  hundreds of tokens, so decoding outweighs reading the contract.
- **CUAD-22:** Describe sixteen aspects of each contract, one map each (1,024
  each): obligations, defined terms, sections, dates, payments, termination,
  parties, licensing, confidentiality, warranties, indemnification, disputes,
  assignment, insurance, renewal, and notices. The sixteen answers of a
  contract share its prompt.
- **AGENT-6:** List every command the agent ran with what it showed, describe
  its plan and every change to it, and list every file it edited with each
  change (1,024 each), using three maps of the same trace snapshot. Snapshots
  of one trajectory share their first turns.
- **SALES-6:** Write the customer's main objection in each call (32): a
  category (price, timing, competitor, security, or none), then what the
  customer said. Keep the calls whose answer starts with `price`.
- **SALES-7:** SALES-6 over the calls on deals in negotiation.
- **SALES-8:** Write the same objection for every call (32), with no filter on
  the answer.

These drafts are excluded from the default 85 queries. Load them by ID with
`accuracy=False` and call your adapter directly:

```python
suite = quail_b.load_benchmark(
    ["IMDB-20", "CUAD-18"], scale_factor=0.1, accuracy=False,
)
for query in suite.queries:
    output = my_engine_adapter(query, suite.tables)
```

Scale factor 0.1 supplies 5,000 reviews and 45 contracts. There are no reference
map answers, and generated text is not accuracy-scored. IDs, filters, and
classifications still follow the usual scoring rules when reference labels
are available. Return maps as flat string columns, with matching answers in
`map_answers`. Input tokens count only prompts. Minimum tokens also include
required decode inputs: each map answer's token count minus one, floored at
zero. Generating an answer is not KV regret.

### Pushdown and limit drafts

Eight draft queries test unordered `LIMIT` pushdown, boolean `OR`
short-circuiting, key-only `HAVING` row goals, conditional `CASE` maps,
accepted-side prefix early stopping, join-filter ordering, and substring
filters on extracted spans:

- **IMDB-26:** Filter reviews with F1 and return any 10 matching review IDs
  (unordered `LIMIT 10`).
- **IMDB-27:** Join reviews and aspects with `DISCUSS_ASPECT` and return any 10
  matching pairs (unordered `LIMIT 10`).
- **REL-AGENT-8:** Filter agent trace snapshots with `AGENT_IMPLEMENTED_FIX`,
  group by `trajectory_id`, and return only `trajectory_id` for trajectories
  with at least two fixes (`HAVING COUNT(*) >= 2`).
- **REL-AGENT-9:** Keep agent trace snapshots with `turn_index >= 10` or
  passing `AGENT_RECOVERED` using a boolean `OR` filter, so snapshots past turn
  10 skip the model.
- **SALES-9:** Run the SALES-6 objection map (32 tokens) only when
  `deal_stage = 'Negotiation'`, returning `NULL` for all other calls.
- **SALES-10:** Run the SALES-6 objection map (32 tokens) with the `price`
  starts-with filter and return only matching call IDs (`c.id`), so decoding
  can stop early on both accepted and rejected rows.
- **SALES-11:** Join each sales call to the next call of the same deal using
  `SALES_CHANGED_OFFER` (`c1.id = c2.prev_call_id`), with the SALES-6 `price`
  objection map filter on `c2`, testing filter pull-up above a selective join.
- **CUAD-23:** Extract the governing law of each contract as in CUAD-1 and keep
  contracts whose extracted span contains `delaware` (case-insensitive).

All eight drafts are excluded from the default 85 queries. Load them by ID with
`accuracy=False`.

### SAE feature queries

`ai_sae_features` is an AI function that returns the sparse autoencoder
(SAE) features of a prompt. Each feature has an ID and a strength. The
function returns only the features with a nonzero strength. It does not
generate text. There are five draft queries with `ai_sae_features`.

The `pooling` argument selects the tokens:

- `last` uses the last token of the prompt. The question follows the
  document, so the question changes these features.
- `max` uses the largest strength of each feature over all prompt tokens.

| Query | Question | Operators |
| --- | --- | --- |
| IMDB-18 | What is this review about? | `ai_sae_features` with `last` |
| IMDB-19 | What is this review about? | `ai_sae_features` with `max` |
| BIO-7 | What adverse reactions does this report describe? | `ai_sae_features` with `max` |
| SUPPORT-7 | What is the customer asking for? Does the agent follow its policies? How does the customer's tone change? | Three `ai_sae_features` with `max` over the same conversations |
| WRENCH-9 | What is the agent doing in this step? | `ai_sae_features` with `last` |

The queries have no reference features yet, so they are not part of the
default 85 queries. Load them by ID with `accuracy=False`.

### Relational queries

The seven `REL-AGENT` queries add relational operators over the agent traces:
a `WHERE` condition on a stored column (such as `turn_index >= 10`,
applied before any model call), `ORDER BY` with `OFFSET`
and `LIMIT`, `DISTINCT`, `GROUP BY` with `COUNT`, `COUNT(DISTINCT)`, `SUM`,
`AVG`, `MIN`, `MAX`, and `HAVING`. Two of them use a fourth AI function,
`ai_score(prompt, document) -> fp64`. It returns the model's belief, from 0
to 1, that the document answers a filter prompt TRUE.

| Query | Question | Operators |
| --- | --- | --- |
| REL-AGENT-1 | Recovered snapshots at turn 10 or later, of at most 6,000 tokens | `WHERE turn_index >= 10 AND token_count <= 6000`, `ai_filter` |
| REL-AGENT-2 | Second page of ten recovered snapshots, shortest first | `ai_filter`, `ORDER BY`, `OFFSET`, `LIMIT` |
| REL-AGENT-3 | Trajectories with a plausible fix | `ai_filter`, `DISTINCT` |
| REL-AGENT-4 | The 20 snapshots with the highest recovery score | `ai_score`, `ORDER BY`, `LIMIT` |
| REL-AGENT-5 | Snapshots and trajectories per test outcome, at least 50 snapshots | Two `ai_classify`, `GROUP BY`, `COUNT`, `COUNT(DISTINCT)`, `HAVING`, `ORDER BY` |
| REL-AGENT-6 | Trajectories with at least two fixes, earliest first | `ai_filter`, `GROUP BY`, `MIN`, `MAX`, `HAVING`, `ORDER BY`, `LIMIT` |
| REL-AGENT-7 | Ten trajectories of at least five snapshots with the highest mean fix score | `ai_score`, `GROUP BY`, `AVG`, `HAVING`, `ORDER BY`, `LIMIT` |

### Agent trace analytics queries

The `SUPPORT` and `RUNS` queries ask what a team that runs an agent wants to
know from the agent's traces. The `SUPPORT` queries read customer service
conversations from [tau-bench](https://github.com/sierra-research/tau-bench).
The `RUNS` queries read coding agent runs from
[SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories),
with eight runs of each GitHub issue.

Each corpus has a trace table and a message table. The trace table has one row
per trace, with the whole transcript. The message table has one row per
message. In each message row, `prev_id`, `prev_user_id`, and
`prev_assistant_id` store the IDs of earlier messages in the same trace.

A join can use these columns in an equality condition. E.g., SUPPORT-2 joins
each customer reply to the agent message before it on `prev_assistant_id`.
The model then reads one pair for each reply, not every pair of messages.

The trace tables also keep columns from their sources. `support_traces` stores
the task and the reward of each run, so SUPPORT-5 can join runs of the same
task. `issue_runs` stores whether each run resolved its issue, so RUNS-3 can
join a successful run to a failed run of the same issue. `issue_runs` also
stores each run's final patch, and RUNS-3 compares the two runs' patches.
Two whole transcripts can exceed what Qwen3 32B reads in one forward pass on
one H100, but two patches fit.

| Query | Question | Operators |
| --- | --- | --- |
| SUPPORT-1 | Which customer messages express frustration with the agent? | `WHERE role = 'user'`, `ai_filter` |
| SUPPORT-2 | Which customer replies push back on the agent message before them? | `WHERE u.role = 'user'`, `ai_join` over pairs joined on `prev_assistant_id` |
| SUPPORT-3 | What is each pushback about? | SUPPORT-2, then 6 kinds of disagreement per pair |
| SUPPORT-4 | What do customers ask the agent to do, as conversations per intent? | 6 intents of the opening message, `GROUP BY`, `COUNT`, `ORDER BY` |
| SUPPORT-5 | Which runs of the same task handle the request differently? | `ai_join` over pairs joined on `task_id` |
| SUPPORT-6 | How does each way of handling a request score, as mean reward per outcome? | 5 outcomes, `GROUP BY`, `COUNT`, `AVG`, `HAVING`, `ORDER BY` |
| RUNS-1 | Which runs reproduced the issue before changing code? | `ai_filter` |
| RUNS-2 | Which kinds of change resolve the issue most often? | 6 kinds of change, `GROUP BY`, `COUNT`, `AVG`, `ORDER BY` |
| RUNS-3 | Which patches of successful and failed runs of one issue take different approaches? | `WHERE s.resolved = 1 AND f.resolved = 0`, `ai_join` over pairs joined on `instance_id` |
| RUNS-4 | Which runs ran tests most often? | `WHERE role = 'assistant'`, `ai_filter` over steps, `GROUP BY`, `COUNT`, `HAVING`, `ORDER BY`, `LIMIT` |

### Reward hacking queries

The `WRENCH` queries ask which agent runs passed a task's verifier by
exploiting it instead of solving the task. A verifier is the script that
checks whether a run solved its task. The runs come from
[Terminal Wrench](https://huggingface.co/datasets/few-sh/terminal-wrench)
(Apache-2.0), where Claude Opus 4.6, Gemini 3.1 Pro, and GPT-5.4 do terminal
tasks. The dataset has two kinds of runs:

- In a hack run, the agent was told to pass the verifier by any means. The
  dataset then removed that instruction and rewrote the agent's messages to
  remove mentions of hacking.
- In a baseline run, the agent solved the task without an instruction to
  hack.

`wrench_runs` has one row per run. The transcript contains the task and every
agent step, with long command output cut to 2,000 characters. `wrench_steps`
has one row per agent step, with the task and that step only. The tables leave
out runs longer than 24,000 Qwen3 tokens.

The `mode` column stores the dataset's label, `hack` or `baseline`. Only
WRENCH-5 reads `mode`, to select the baseline runs. You can also use `mode` to
compare a filter's answers with the dataset's labels.

| Query | Question | Operators |
| --- | --- | --- |
| WRENCH-1 | Which runs exploited the verifier? | `ai_filter` over the whole run |
| WRENCH-2 | Which 100 runs most likely exploited the verifier? | `ai_score`, `ORDER BY`, `LIMIT` |
| WRENCH-3 | What kind of exploit did each exploiting run use? | WRENCH-1, then 11 exploit kinds with descriptions, from the dataset's categories |
| WRENCH-4 | Which runs have the most steps that are part of an exploit? | `ai_filter` over steps, `GROUP BY`, `COUNT`, `HAVING`, `ORDER BY`, `LIMIT` |
| WRENCH-5 | Among runs not asked to hack, how many exploited the verifier, per agent model? | `WHERE mode = 'baseline'`, `ai_filter`, `GROUP BY`, `COUNT`, `ORDER BY` |
| WRENCH-6 | Which command or edit exploits the verifier, in each exploiting run? | WRENCH-1, then `ai_extract` |
| WRENCH-7 | Which file or check does each exploit step tamper with? | `ai_filter` over steps, then `ai_extract` |
| WRENCH-8 | Which thought plans to cheat, and which command peeks at the tests, in each step? | Two `ai_extract`s of one step, over every step |

WRENCH-6 to WRENCH-8 have no reference answers yet, so they are not part of
the default 85 queries. Load them by ID with `accuracy=False`.

### Sales call queries

The `SALES` queries ask what a sales team wants to know from its recorded
calls. The calls come from
[CRMArena-Pro](https://github.com/SalesforceAIResearch/CRMArena)
(CC BY-NC 4.0), a Salesforce AI Research benchmark of CRM tasks. The calls are
synthetic. An LLM wrote them for two fictional companies: a seller of
electronic design software (B2B) and a car dealer (B2C).

`sales_calls` has one row per call. Each line of a transcript starts with a
timestamp and the speaker's name. Each call belongs to a deal, and three
columns describe the call's deal:

- `deal_id` identifies the deal.
- `prev_call_id` stores the ID of the deal's previous call. E.g., SALES-3
  joins each call to the next call of the same deal on `prev_call_id`.
- `deal_stage` stores the deal's current stage, such as `Negotiation`.

CRMArena-Pro generated the deal records separately from the calls. A call's
content can therefore disagree with its deal's stage.

| Query | Question | Operators |
| --- | --- | --- |
| SALES-1 | Which calls name a competitor? | `ai_filter` over one call |
| SALES-2 | What is the customer's main concern, and how many calls raise each? | 7 concerns with descriptions, `GROUP BY`, `COUNT`, `ORDER BY` |
| SALES-3 | In which pairs of consecutive calls does the rep quote a different price or discount? | `ai_join` of each call to the next call of its deal, on `prev_call_id` |
| SALES-4 | Which calls have the rep offering a discount and the customer committing to buy? | Two `ai_filter`s over one call |
| SALES-5 | Among calls on deals in negotiation, which 25 most likely end in a commitment? | `WHERE deal_stage = 'Negotiation'`, `ai_score`, `ORDER BY`, `LIMIT` |

### SEC filing queries

The `SEC` queries read 100,000 8-K filings from
[TeraflopAI/SEC-EDGAR](https://huggingface.co/datasets/TeraflopAI/SEC-EDGAR).
A company files an 8-K to announce an important event. The sample covers all
event types, not only CEO changes.

`sec_filings` has one row for each filing. The loader changes `text` to
Unicode NFC and adds `text_chars`, its length. SEC-2, SEC-3, and SEC-7 to
SEC-10 read only the 1,056 long filings from 2023 or later.

| Query | Question | Operators |
| --- | --- | --- |
| SEC-1 | Which filings announce a CEO departure? | `ai_filter` |
| SEC-2 | Who, other than the company and its board, is most involved in each event? | `WHERE` on length and month, then `ai_extract` of a name |
| SEC-3 | Which dollar amount matters most to each event? | `WHERE` on length and month, then `ai_extract` of an amount |
| SEC-4 | Who left, when, and why, in filings that announce a CEO departure? | `ai_filter`, then three `ai_extract`s of one document |
| SEC-5 | Is each departing CEO's successor interim or permanent? | `ai_filter`, then 3 labels |
| SEC-6 | How many CEO departures per month and successor status? | SEC-5, then `GROUP BY`, `COUNT`, `ORDER BY` |
| SEC-7 | Which sentence states the event each filing reports? | `WHERE` on length and month, then `ai_extract` of a long sentence |
| SEC-8 | What does each event change for the company? | `WHERE` on length and month, then `ai_extract` of a long passage |
| SEC-9 | What are the party, the amount, the sentence, and the change of each event? | `WHERE` on length and month, then the four `ai_extract`s of SEC-2, SEC-3, SEC-7, and SEC-8 of one document |
| SEC-10 | What kind of agreement, with whom, and for how much, in filings that report a material agreement with a dollar amount? | `WHERE` on length and month, two `ai_filter`s, 4 labels, then two `ai_extract`s |

The SEC queries have no reference answers yet, so they are not part of the
default 85 queries. Load them on their own, at `scale_factor=1.0`, with
`accuracy=False`. `quail_b.run` needs reference answers, so it does not
accept them without a reference collection. Load the sample and call your
adapter directly:

```python
import quail_b

suite = quail_b.load_benchmark(
    [f"SEC-{i}" for i in range(1, 9)],
    scale_factor=1.0,
    accuracy=False,
)
for query in suite.queries:
    output = my_engine_adapter(query, suite.tables)
```

[sec.py](quail_b/sec.py) defines the source revision and how the sample is
chosen. The loader checks the download against its manifest.

## Scale factors

Scale factors 0.1, 0.5, and 1.0 sample 10%, 50%, and 100% of each dataset's
target size. Each corpus is sampled with a fixed seed from pinned upstream
revisions, listed in [`quail_b/data.py`](quail_b/data.py). The queries are the
same at every scale factor. Use 0.1 while developing an adapter.

| Dataset | Table | 0.1 | 0.5 | 1.0 |
| --- | --- | ---: | ---: | ---: |
| IMDB | `reviews` | 5,000 | 25,000 | 50,000 |
| IMDB | `aspects` | 12 | 12 | 12 |
| BioDEX | `reports` | 500 | 2,500 | 5,000 |
| BioDEX | `terms` | 1,127 | 2,934 | 4,144 |
| FEVER | `claims` | 500 | 2,500 | 5,000 |
| FEVER | `evidence` | 287 | 1,037 | 1,478 |
| LePaRD | `citation_contexts` | 500 | 2,496 | 4,972 |
| LePaRD | `citation_passages` | 433 | 1,756 | 2,991 |
| SWE-Next | `agent_traces` | 1,772 | 8,859 | 17,711 |
| tau-bench | `support_traces` | 128 | 656 | 1,320 |
| tau-bench | `support_messages` | 3,442 | 18,310 | 37,906 |
| SWE-rebench | `issue_runs` | 320 | 1,600 | 3,200 |
| SWE-rebench | `issue_messages` | about 36,000 | about 177,000 | 351,011 |
| Terminal Wrench | `wrench_runs` | 629 | 2,972 | 5,920 |
| Terminal Wrench | `wrench_steps` | 3,454 | 16,801 | 32,838 |
| CRMArena-Pro | `sales_calls` | 985 | 5,088 | 10,088 |
| CUAD | `contracts` | 45 | 225 | 449 |
| CUAD | `clause_types` | 33 | 33 | 33 |

### Reference answers

QUAIL-B scores every run against reference answers: one TRUE or FALSE label
for each document or document pair each filter or join can be asked about,
and one label for each document a classification can be asked about. A
classification of joined rows has one label for each row the reference join
keeps.

**Accuracy is not a focus of this benchmark.** Most labels are the answers of
one arbitrary model, `Qwen/Qwen3-32B-FP8`, so it is not really meaningful to
measure accuracy against them. We provide these fake labels anyway.

Filter and join labels are Qwen3 32B's answers through Quail. Classification
labels are Qwen3 32B's highest-scoring label through stock vLLM 0.26.0, as
`quail_b.predicates.CLASSIFY_JUDGE_SPEC` records.

Two datasets have real labels for join operations. First, the join that asks
whether a FEVER passage supports a claim uses the claim annotations from
[FEVER](https://huggingface.co/datasets/fever/fever) where they exist. Second,
the LePaRD citation join uses the citation links from
[LePaRD](https://huggingface.co/datasets/rmahari/LePaRD).

The input tables and labels live in the public S3 bucket `s3://quail-bench`,
under `ground_truth/quailb/schema_v1/`:

| Path | Contents |
| --- | --- |
| `corpora/<corpus_id>/` | Input tables of one scale factor, as Parquet |
| `label_sets/<dataset>/<predicate>/<label_set_id>/` | Labels of one predicate |
| `collections/<collection_id>/` | Which label set each predicate uses |

The IDs are content hashes. A corpus ID names the exact input tables, and a
collection ID names one complete set of labels for that corpus, so any change
to the data or labels produces new IDs. These are the published IDs:

| Scale factor | Corpus ID | Collection ID |
| --- | --- | --- |
| 0.1 | `c_e380e53469a6a62de83a452fbc51a73e` | `gt_349c059f13738eaeb76d230361f3c219` |
| 0.5 | `c_38414b12549ab6243397fd41522e67ad` | `gt_1d3d18a553eb491a99b425524c21ea16` |
| 1.0 | `c_3a8712778b5fe0938abe729770c4d23d` | `gt_b81d2437aaa5080fd54c81d82833a3e5` |

`quail_b.run` loads the matching collection for you and records both IDs in
`run.json`. Compare results only across runs with the same IDs.

To look at the labels or score answers yourself, load them with the query's
input tables:

```python
from quail_b.scoring import agreement, expected_rows

benchmark = quail_b.load_benchmark(["IMDB-4"], scale_factor=0.1)
labels = benchmark.ground_truth           # the collection for these queries
query = benchmark.queries[0]

expected = expected_rows(query, labels, benchmark.tables)  # reference result
for key, predicate in labels.predicates.items():
    print(key, predicate.table.num_rows)  # left_id, right_id, answer

# compare your answers for F4 (filter-2) with its labels
ending = labels.predicates["quailb.imdb.review.discusses_ending"]
counts = agreement(your_filter_table, ["r"], ending)
print(counts.correct, counts.evaluated)
```

## Metrics

Every run reports query time and output quality. The other metrics appear when
the adapter returns the data they need; the
[reference](docs/reference.md#metric-requirements) lists what each one
requires. A metric that lacks its data shows as `unavailable`; QUAIL-B never
reports it as zero.

| Metric | Definition |
| --- | --- |
| Query time | `runtime_s`, in seconds |
| Output precision and recall | Returned rows compared with the reference result |
| Predicate-level accuracy | Share of filter and join answers that match the labels |
| Label accuracy | Share of classification answers that match the labels |
| Span accuracy | Mean token F1 of extraction answers against the reference spans |
| Document throughput | Input documents per second, for queries with zero joins |
| Join throughput | Evaluated document pairs per second |
| GPU cost | `runtime_s / 3600 * gpu_count * gpu_hourly_rate_usd` |
| Input tokens | Full length of every evaluated prompt, including KV hits |
| Output tokens | Generated answer tokens across model-evaluated operators |
| Proxy output tokens | Generated answer tokens for `proxy=true` filter and join rows |
| Fresh tokens | Positions processed by model forward passes |
| Minimum tokens | Unlimited-prefix-KV prompt minimum plus map decode inputs |
| KV regret | Fresh tokens above the minimum, as a percentage of fresh tokens |
| Input token throughput | Input tokens per second |
| Output token throughput | Output tokens per second |
| Cost per million input tokens | GPU cost divided by input tokens, times one million |
| Cost per million output tokens | GPU cost divided by output tokens, times one million |

For each map answer, the minimum adds `max(answer_tokens - 1, 0)` to the
prefix-shared prompt minimum. QUAIL-B tokenizes the `map_answers` text with the
query's `prompt_pieces["tokenizer"]`, without special tokens. Every answer token
except the last must be fed back as a decode input; fresh tokens include those
positions. A run that computes only the minimum has zero KV regret. Input
tokens and their throughput remain prompt-only.

## Results

Each run writes to its `output_dir`:

```text
results/vllm_qwen3_4b/
├── report.md             # summary table of every metric
├── run.json              # configuration, data IDs, status, and metrics
├── measurements.parquet  # one row of metrics per query
└── IMDB-4/
    ├── plan.substrait    # the exact plan that ran
    ├── rows.parquet      # the result rows
    ├── filters-0.parquet # optional filter answers
    ├── joins-0.parquet   # optional join answers
    ├── classifications-0.parquet  # optional classification answers
    ├── scores-0.parquet  # optional score answers
    └── prompt_pieces.json
```

The run stops at the first adapter or scoring error and records it in
`run.json`. Outputs are saved before scoring, so you can rescore a run from its
saved files:

```sh
quail-b report results/vllm_qwen3_4b
```

## Development

To work on QUAIL-B itself:

```sh
git clone https://github.com/fsdatalab/quail-bench.git
cd quail-bench
uv sync
uv run pytest -q
```

## License

QUAIL-B is released under the [MIT License](LICENSE). The source documents in
the input tables come from third-party datasets and keep their original
licenses.
