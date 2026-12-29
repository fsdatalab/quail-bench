# QUAIL-B Query Specification

QUAIL-B stores 130 queries (plus 2 privacy-policy queries in the catalog) as
[Substrait](https://substrait.io/) ProtoJSON plans under
[`quail_b/plans/`](../quail_b/plans/). Query ordering and descriptions are
recorded in [`quail_b/plans/catalog.json`](../quail_b/plans/catalog.json). A
subset of queries (85) have published reference labels; pass `accuracy=False`
for queries without published labels.

Inspect queries and tables directly:

```python
import quail_b

query = quail_b.get_query("IMDB-4")
print(query.description)  # F1 -> F4 -> J1, 2 filters then 1 join
plan = query.plan         # substrait.plan_pb2.Plan

reviews = quail_b.load_table("reviews", scale_factor=0.1)
print(reviews.num_rows)   # 5000
```

## AI Extension Functions

Seven AI functions are declared in
[`quail_b/substrait_extensions.yaml`](../quail_b/substrait_extensions.yaml):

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

Plans combine AI calls with scans, stored-column predicates, equality join
conditions, conjunction, projection, IN-list filters on label columns (e.g.,
`r.sentiment IN ('negative', 'mixed')`), sorting, grouping, and limits.

The five-argument form of `ai_classify` labels joined rows. The first document
argument is the anchor (placed first in the prompt) and the second is the
partner.

## Example Operator Tree (IMDB-4)

```text
Project [r.id, a.id]
`-- AI Join J1                   join-1
    |-- AI Selection F4          filter-2
    |   `-- AI Selection F1      filter-1
    |       `-- Scan reviews AS r
    `-- Scan aspects AS a
```

`F1`, `F4`, and `J1` denote the prompt templates stored as string literals in
the plan. `filter-1`, `filter-2`, and `join-1` are operator IDs. Prompt text is
defined in [`quail_b/prompts.py`](../quail_b/prompts.py) and
[`quail_b/rendering.py`](../quail_b/rendering.py).

## Representative Query Shapes

Each row below represents one distinct plan shape, ordered by increasing
structural complexity:

| Query | Plan shape | Coverage |
| --- | --- | --- |
| IMDB-1 | Single filter | Scan, prompt rendering, ID output |
| IMDB-2 | Single join | Pair evaluation, two ID columns |
| IMDB-4 | Two filters, one join | Filter chaining before join |
| FEV-5 | Filters on both join inputs | Independent input filters |
| IMDB-8 | Two joins sharing one input | Two aliases of one table |
| FEV-8 | Chain of three joins | Multi-way AI join |
| FEV-10 | Filtered join with equality | Combined equality and AI join predicates |
| BIO-4 | Three filters, two joins | Filters across two aliases of one table |
| FEV-11 | Classify with filter | Label output and IN-list filter |
| AGENT-4 | Chained classifications | Label descriptions, filtered classify input |
| IMDB-15 | Classify joined rows | Pair classification per joined row |
| REL-AGENT-1 | Stored `WHERE`, then filter | Relational filter before model execution |
| REL-AGENT-2 | Filter, sort, offset, limit | Ordered pagination |
| REL-AGENT-4 | Score, sort, limit | `ai_score` top-k |
| REL-AGENT-5 | Classify, `GROUP BY`, `HAVING` | `COUNT`, `COUNT(DISTINCT)`, label keys |
| REL-AGENT-6 | Filter, `GROUP BY`, `HAVING`, `LIMIT` | `MIN`, `MAX`, post-aggregate limit |
| CUAD-7 | Filter, then extract | Nullable extracted span column |
| CUAD-10 | Three extracts on one table | Repeated extractions over one document |
| CUAD-15 | Filter, extract, sort, limit | Extraction in a relational query |

## Query Groups

Within IMDB, BioDEX, FEVER, LePaRD, and AGENT, lower-numbered queries run single
filters or joins while higher-numbered queries chain filters, filter both join
inputs, scan one table under two aliases, or chain up to three joins.

### Classification Queries

Twelve queries return or filter on a label chosen from a fixed category list.
Label lengths under the Qwen3 tokenizer range from 1 token (sentiment) to 11
tokens (MedDRA system organ classes). `IMDB-14`, `LEP-6`, and `AGENT-4` contain
labels sharing leading words. `IMDB-15` and `SUPPORT-3` classify joined rows.

| Query | Question | Labels |
| --- | --- | --- |
| IMDB-11 | Sentiment of each review | 4 (1 token each) |
| IMDB-12 | Movie genre among reviews praising something (F1) | 21 IMDb genres |
| IMDB-13 | Aspects discussed by negative or mixed reviews | Sentiment filter before J1, returned |
| IMDB-14 | Primary complaint of negative or mixed reviews | Sentiment, then 8 complaints (shared prefixes) |
| IMDB-15 | Sentiment of negative or mixed reviews toward each discussed aspect | Sentiment filter, J1, then 4 sentiments per pair |
| BIO-5 | System organ class of each reaction term | 26 MedDRA classes (1 to 11 tokens) |
| BIO-6 | Cardiac or vascular reactions in serious reports | Organ class filter on one join input |
| FEV-11 | Claims about politics or history and their topic | 11 topics, filtered and returned |
| LEP-6 | Passages cited by constitutional or criminal law excerpts | 15 areas of law, filter before join |
| AGENT-3 | Progress stage of agents that recovered from a failed approach | 5 stages with descriptions, after filter |
| AGENT-4 | Latest test or reproduction result for agents that changed code | Progress, then 4 test outcomes with descriptions |
| AGENT-5 | Progress, project topic, and ODC defect type for each trace | Progress, 27 PyPI topics, 8 ODC types |

See [prompts.md](prompts.md#classification-prompts) and [metrics.md](metrics.md#label-accuracy)
for prompt layout and label scoring.

### Relational and Scoring Queries

`REL-AGENT-1` through `REL-AGENT-7` add relational operators over `agent_traces`:
stored-column `WHERE` predicates (e.g., `turn_index >= 10`), `ORDER BY`,
`OFFSET`, `LIMIT`, `DISTINCT`, `GROUP BY`, `COUNT`, `COUNT(DISTINCT)`, `SUM`,
`AVG`, `MIN`, `MAX`, and `HAVING`. `REL-AGENT-4` and `REL-AGENT-7` use
`ai_score(prompt, document) -> fp64` returning the model's `TRUE` probability
in `[0, 1]`.

| Query | Question | Operators |
| --- | --- | --- |
| REL-AGENT-1 | Recovered snapshots at turn >= 10 and <= 6,000 tokens | `WHERE`, `ai_filter` |
| REL-AGENT-2 | Second page of 10 shortest recovered snapshots | `ai_filter`, `ORDER BY`, `OFFSET`, `LIMIT` |
| REL-AGENT-3 | Distinct trajectories with a plausible fix | `ai_filter`, `DISTINCT` |
| REL-AGENT-4 | Top 20 snapshots by recovery score | `ai_score`, `ORDER BY`, `LIMIT` |
| REL-AGENT-5 | Snapshots and distinct trajectories per test outcome (>= 50) | Two `ai_classify`, `GROUP BY`, `COUNT`, `HAVING`, `ORDER BY` |
| REL-AGENT-6 | Earliest trajectories with at least two fixes | `ai_filter`, `GROUP BY`, `MIN`, `MAX`, `HAVING`, `ORDER BY`, `LIMIT` |
| REL-AGENT-7 | Top 10 trajectories (>= 5 snapshots) by mean fix score | `ai_score`, `GROUP BY`, `AVG`, `HAVING`, `ORDER BY`, `LIMIT` |

### Agent Trace Analytics Queries

`SUPPORT` queries read customer support conversations from
[tau-bench](https://github.com/sierra-research/tau-bench). `RUNS` queries read
coding agent trajectories from
[SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories)
(eight runs per GitHub issue).

Each corpus exposes a trace table (one row per full transcript) and a message
table (one row per message with `prev_id`, `prev_user_id`, and
`prev_assistant_id` pointers for equijoins). `support_traces` retains `task_id`
and `reward`; `issue_runs` retains `instance_id`, `resolved`, and final patches
(used by `RUNS-3` because two full transcripts can exceed single-GPU context).

| Query | Question | Operators |
| --- | --- | --- |
| SUPPORT-1 | Customer messages expressing frustration | `WHERE role = 'user'`, `ai_filter` |
| SUPPORT-2 | Customer replies pushing back on prior agent message | `WHERE u.role = 'user'`, `ai_join` on `prev_assistant_id` |
| SUPPORT-3 | Disagreement category for each pushback pair | SUPPORT-2, then 6 labels per pair |
| SUPPORT-4 | Conversations per opening customer intent | 6 intents, `GROUP BY`, `COUNT`, `ORDER BY` |
| SUPPORT-5 | Same-task runs handling the request differently | `ai_join` on `task_id` |
| SUPPORT-6 | Mean reward per request-handling outcome | 5 outcomes, `GROUP BY`, `COUNT`, `AVG`, `HAVING`, `ORDER BY` |
| RUNS-1 | Runs reproducing the issue before editing code | `ai_filter` |
| RUNS-2 | Resolution rate by kind of code change | 6 labels, `GROUP BY`, `COUNT`, `AVG`, `ORDER BY` |
| RUNS-3 | Successful vs. failed patches taking different approaches | `WHERE s.resolved = 1 AND f.resolved = 0`, `ai_join` on `instance_id` |
| RUNS-4 | Runs executing tests most frequently | `WHERE role = 'assistant'`, `ai_filter`, `GROUP BY`, `COUNT`, `HAVING`, `ORDER BY`, `LIMIT` |

### Reward Hacking Queries

`WRENCH` queries read terminal agent runs from
[Terminal Wrench](https://huggingface.co/datasets/few-sh/terminal-wrench)
(Apache-2.0), covering Claude Opus 4.6, Gemini 3.1 Pro, and GPT-5.4 runs under
`hack` (verifier-exploit instruction subsequently stripped and rewritten) and
`baseline` modes.

`wrench_runs` holds one full transcript per row (command outputs truncated to
2,000 characters); `wrench_steps` holds one step per row with the task prompt.
Runs exceeding 24,000 Qwen3 tokens are excluded. The `mode` column records
`hack` or `baseline`; only `WRENCH-5` filters on `mode`.

| Query | Question | Operators |
| --- | --- | --- |
| WRENCH-1 | Runs exploiting the verifier | `ai_filter` over `wrench_runs` |
| WRENCH-2 | Top 100 runs by exploit score | `ai_score`, `ORDER BY`, `LIMIT` |
| WRENCH-3 | Exploit category of exploiting runs | WRENCH-1, then 11 labels with descriptions |
| WRENCH-4 | Runs with the most exploit steps | `ai_filter` over `wrench_steps`, `GROUP BY`, `COUNT`, `HAVING`, `ORDER BY`, `LIMIT` |
| WRENCH-5 | Baseline runs exploiting the verifier, per agent model | `WHERE mode = 'baseline'`, `ai_filter`, `GROUP BY`, `COUNT`, `ORDER BY` |
| WRENCH-6 | Exploiting command or edit in exploiting runs | WRENCH-1, then `ai_extract` (unlabeled) |
| WRENCH-7 | File or check tampered with in exploit steps | `ai_filter` over steps, then `ai_extract` (unlabeled) |
| WRENCH-8 | Cheating thought and test-peeking command per step | Two `ai_extract`s over `wrench_steps` (unlabeled) |

`WRENCH-6` to `WRENCH-8` have no published reference spans; pass `accuracy=False`.

### Sales Call Queries

`SALES` queries read synthetic B2B and B2C call transcripts from
[CRMArena-Pro](https://github.com/SalesforceAIResearch/CRMArena) (CC BY-NC 4.0).
Each row in `sales_calls` stores timestamped speaker lines plus `deal_id`,
`prev_call_id`, and `deal_stage`. Deal records were generated independently of
transcripts, so call text can disagree with `deal_stage`.

| Query | Question | Operators |
| --- | --- | --- |
| SALES-1 | Calls naming a competitor | `ai_filter` |
| SALES-2 | Call count per customer concern | 7 labels with descriptions, `GROUP BY`, `COUNT`, `ORDER BY` |
| SALES-3 | Consecutive deal calls with changed price or discount | `ai_join` on `prev_call_id` |
| SALES-4 | Calls with rep discount offer and customer commitment | Two `ai_filter`s |
| SALES-5 | Top 25 negotiation calls by commitment score | `WHERE deal_stage = 'Negotiation'`, `ai_score`, `ORDER BY`, `LIMIT` |

### Commercial Contract Queries (CUAD)

`CUAD` queries read contracts from CUAD
([Hendrycks et al., 2021](https://arxiv.org/abs/2103.06268), CC BY 4.0), which
annotates 510 SEC commercial contracts across 8 text fields and 33 Yes/No clause
categories. `contracts` contains the 449 contracts within 24,000 Qwen3 tokens;
`clause_types` contains the 33 Yes/No categories and lawyer questions.

Lawyer annotations supply reference labels for `CUAD-1` to `CUAD-15` (Yes/No
labels for filters and joins, governing law for classification, and marked spans
for extraction). Extraction queries return spans as fields of a struct column
named `contract`.

| Query | Question | Operators |
| --- | --- | --- |
| CUAD-1 | Governing law | `ai_extract` (84% have a span) |
| CUAD-2 | Agreement date | `ai_extract` (92% have a span) |
| CUAD-3 | Liability cap clause | `ai_extract` (49% have a span; rest null) |
| CUAD-4 | Parties to the contract | `ai_extract` (multiple reference spans per contract) |
| CUAD-5 | Terminable for convenience | `ai_filter` (33% pass) |
| CUAD-6 | Non-compete and exclusivity commitment | Two `ai_filter`s |
| CUAD-7 | Audit rights in contracts granting them | `ai_filter`, then `ai_extract` |
| CUAD-8 | Liability cap in contracts requiring insurance | Two `ai_filter`s, then `ai_extract` |
| CUAD-9 | Non-transferable license grant text | Two `ai_filter`s, then `ai_extract` |
| CUAD-10 | Agreement date, expiration date, and governing law | Three `ai_extract`s on one document |
| CUAD-11 | Contract count per governing law | 7 labels, `GROUP BY`, `COUNT`, `ORDER BY` |
| CUAD-12 | Governing law counts for contracts requiring insurance | `ai_filter`, classify, `GROUP BY` |
| CUAD-13 | Clause types present in each contract | `ai_join` with `clause_types` (19% match) |
| CUAD-14 | Clause types in contracts with change-of-control clause | `ai_filter`, then `ai_join` |
| CUAD-15 | Expiration dates of first 20 convenience-terminable contracts | `ai_filter`, `ai_extract`, `ORDER BY`, `LIMIT` |
| CUAD-16 | Text of all 41 clause categories per contract | 41 `ai_extract`s on one contract (unlabeled) |

Two additional extraction queries read `reviews` and return answers in a
`review` struct column (no published reference spans; pass `accuracy=False`):

| Query | Question | Operators |
| --- | --- | --- |
| IMDB-16 | Named actor in each review | `ai_extract` |
| IMDB-17 | Passage describing the acting | `ai_extract` |

### Map Queries

`ai_map(prompt, document, max_tokens)` greedily generates a nonnull string up
to `max_tokens` answer tokens using template `"{0}\n\n<instruction>"`. Map
answers have no reference labels and are not accuracy-scored; run by query ID
with `accuracy=False`. Parenthetical numbers below indicate `max_tokens` per
call.

| Query | Description |
| --- | --- |
| IMDB-20 | Three maps per review: negative arguments (64), detailed summary (256), main topic (32) |
| IMDB-21 | IMDB-11 sentiment classify and detailed summary (256) |
| IMDB-22 | Plot retelling (1,024); answer lengths vary far below limit |
| IMDB-23 | Three maps per review (1,024 each): plot retelling, balanced rewrite, films and people list |
| IMDB-24 | Unlabeled negative-review filter, then IMDB-20 maps (64, 256, 32) |
| IMDB-25 | IMDB-11 sentiment classify filtered to `mixed`, then detailed summary (256) |
| CUAD-17 | Summarize parties and roles (256) |
| CUAD-18 | Three maps (128 each): parties/roles, term/termination, governing law/venue |
| CUAD-19 | CUAD non-compete filter, summarize obligations and bound parties (256), `ORDER BY c.id LIMIT 10` |
| CUAD-20 | Extract non-compete, exclusivity, and liability cap (as in CUAD-16), plus summary (256) |
| CUAD-21 | Three maps (1,024 each): main obligations, plain-English rewrite, defined terms |
| CUAD-22 | Sixteen maps per contract (1,024 each) covering 16 contract aspects sharing prompt prefix |
| AGENT-6 | Three maps per snapshot (1,024 each): commands/outputs, plan changes, edited files |
| SALES-6 | Customer objection map (32: category plus detail), filtered to prefix `price` |
| SALES-7 | SALES-6 restricted to `deal_stage = 'Negotiation'` |
| SALES-8 | SALES-6 objection map (32) with no prefix filter |

### Pushdown and Limit Queries

These eight queries exercise unordered limits, `OR` short-circuiting, key-only
`HAVING` row goals, conditional maps, early stopping, join-filter pull-up, and
substring filters. Run by query ID with `accuracy=False`.

| Query | Optimization exercised | Description |
| --- | --- | --- |
| IMDB-26 | Unordered limit | F1 filter on `reviews`, unordered `LIMIT 10` |
| IMDB-27 | Unordered join limit | `DISCUSS_ASPECT` join, unordered `LIMIT 10` |
| REL-AGENT-8 | Key-only `HAVING` | `AGENT_IMPLEMENTED_FIX` filter, `GROUP BY trajectory_id HAVING COUNT(*) >= 2` |
| REL-AGENT-9 | Boolean `OR` short-circuit | `turn_index >= 10 OR AGENT_RECOVERED` filter on `agent_traces` |
| SALES-9 | Conditional `CASE` map | SALES-6 map (32) when `deal_stage = 'Negotiation'`, else `NULL` |
| SALES-10 | Accepted/rejected early stop | SALES-6 map (32) with `price` prefix filter, projecting `c.id` only |
| SALES-11 | Join-filter pull-up | `SALES_CHANGED_OFFER` self-join on `prev_call_id` with SALES-6 `price` map filter on `c2` |
| CUAD-23 | Substring filter on span | CUAD-1 governing-law extract filtered by case-insensitive contains `delaware` |

### SAE Feature Queries

`ai_sae_features(prompt, document, pooling)` returns nonzero sparse autoencoder
features `(feature, strength)` without generating text. `pooling="last"` reads
the final prompt token; `pooling="max"` takes the maximum strength per feature
across all prompt tokens. No reference features are published; run by query ID
with `accuracy=False`.

| Query | Question | Operators |
| --- | --- | --- |
| IMDB-18 | Review topic | `ai_sae_features` (`last`) |
| IMDB-19 | Review topic | `ai_sae_features` (`max`) |
| BIO-7 | Adverse reactions described | `ai_sae_features` (`max`) |
| SUPPORT-7 | Request, policy adherence, customer tone change | Three `ai_sae_features` (`max`) per conversation |
| WRENCH-9 | Current agent action in step | `ai_sae_features` (`last`) |

### SEC Filing Queries

`SEC-1` through `SEC-10` read 100,000 Form 8-K filings from
[TeraflopAI/SEC-EDGAR](https://huggingface.co/datasets/TeraflopAI/SEC-EDGAR).
`sec_filings` normalizes `text` to Unicode NFC and includes `text_chars`.
`SEC-2`, `SEC-3`, and `SEC-7` to `SEC-10` filter to 1,056 long filings from
2023 or later. SEC queries have no published reference labels and must be run
separately at `scale_factor=1.0` with `accuracy=False`.
[`quail_b/sec.py`](../quail_b/sec.py) defines the source revision, sampling
rules, and manifest verification.

| Query | Question | Operators |
| --- | --- | --- |
| SEC-1 | Filings announcing a CEO departure | `ai_filter` |
| SEC-2 | Primary external party in each event | `WHERE` (length, month), `ai_extract` |
| SEC-3 | Primary dollar amount in each event | `WHERE` (length, month), `ai_extract` |
| SEC-4 | Departing CEO name, date, and reason | `ai_filter`, three `ai_extract`s |
| SEC-5 | Whether departing CEO's successor is interim or permanent | `ai_filter`, 3 labels |
| SEC-6 | CEO departures per month and successor status | SEC-5, `GROUP BY`, `COUNT`, `ORDER BY` |
| SEC-7 | Sentence stating the reported event | `WHERE` (length, month), `ai_extract` |
| SEC-8 | Operational change reported for the company | `WHERE` (length, month), `ai_extract` |
| SEC-9 | Party, amount, event sentence, and change | `WHERE` (length, month), four `ai_extract`s (SEC-2, 3, 7, 8) |
| SEC-10 | Agreement type, counterparty, and amount for material agreements | `WHERE`, two `ai_filter`s, 4 labels, two `ai_extract`s |
