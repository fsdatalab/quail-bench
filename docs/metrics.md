# QUAIL-B Metrics Specification

Every run reports query runtime. Additional metrics are computed when
`accuracy=True` or the required adapter outputs are supplied. Metrics lacking
required inputs appear as `unavailable` in `report.md` and `null` in `run.json`
and `measurements.parquet`; missing values are never reported as zero.

## Metric Requirements

| Metric | Required adapter inputs |
| --- | --- |
| Query time | `runtime_s` |
| Output precision, recall, F1, exact match | `rows` and `accuracy=True` |
| Document throughput | `runtime_s` (queries with zero joins) |
| Join throughput | Complete `join_answers` or `measurements["evaluated_document_pairs"]` |
| Predicate-level accuracy | `filter_answers` / `join_answers` and `accuracy=True` |
| Label accuracy | `classify_answers` and `accuracy=True` |
| Span accuracy | `extract_answers` and `accuracy=True` |
| Fresh tokens | `measurements["fresh_tokens"]` |
| Input tokens and throughput | `prompt_pieces` + complete answers, or `measurements["input_tokens"]` |
| Proxy input tokens | Complete answers, `prompt_pieces`, and `fresh_tokens` |
| Output tokens and throughput | `prompt_pieces` + complete answers, or `measurements["output_tokens"]` |
| Proxy output tokens | `prompt_pieces` + complete filter/join answers, or `measurements["proxy_output_tokens"]` |
| Minimum tokens and KV regret | Complete answers, `prompt_pieces`, and `fresh_tokens` |
| GPU cost | `gpu_count` and `gpu_hourly_rate_usd` |
| Cost per million input tokens | GPU cost and positive `input_tokens` |
| Cost per million output tokens | GPU cost and positive `output_tokens` |

## Output Quality

QUAIL-B compares the distinct ID (and label, if projected) tuples in `rows`
against the reference result:

- Precision: fraction of returned rows present in the reference result.
- Recall: fraction of reference rows present in returned rows.
- F1: harmonic mean of precision and recall.
- Exact match: whether the two row sets are identical.

For `REL-` queries, reference rows apply the query's relational operators to
the reference labels (mapping TRUE to score `1.0`). Queries ordered by
`ai_score` are scored by precision at k. Extraction answers are scored from
`extract_answers`, not from `rows`; map text is excluded from output scoring.

## Predicate-Level Accuracy

Predicate-level accuracy is the fraction of evaluated filter and join tuples
matching their reference labels. Only tuples evaluated by the engine are
counted. `run.json` also records TP, FP, TN, and FN counts per predicate.

## Label Accuracy

Label accuracy is the fraction of evaluated classification answers matching
their reference labels, reported separately from predicate-level accuracy.
`run.json` records `correct`, `evaluated`, `unlabeled`, and `accuracy` per
operator and in aggregate.

| Target | Reference label | Handling |
| --- | --- | --- |
| Single document | Present | Counted in `evaluated` |
| Single document | Missing | Scoring error |
| Joined row | Present | Counted in `evaluated` |
| Joined row | Missing | Counted in `unlabeled` |

`accuracy = correct / evaluated`; unlabeled joined rows (produced when an
engine's join emits pairs absent from the reference join) are excluded from the
denominator. Every row in the reference join result must have a reference label;
otherwise scoring raises an error. See [data.md](data.md#reference-labels) for
label provenance.

## Span Accuracy

Extraction answers are scored against reference spans using SQuAD normalization:

1. Lowercase strings; remove punctuation, English articles (`a`, `an`, `the`),
   and redundant whitespace.
2. Exact match is `1` if normalized answer tokens equal any reference span,
   else `0`.
3. Token F1 is the harmonic mean of word-level precision and recall against
   each reference span; the answer takes the maximum F1 across reference spans.

| Predicted answer | Reference spans | Exact match and token F1 |
| --- | --- | --- |
| `null` | Empty | `1` |
| `null` | Non-empty | `0` |
| Non-null | Empty | `0` |
| Non-null | Non-empty | Best-matching span score |

Span accuracy is mean token F1 across evaluated answers; `run.json` also
records mean exact match.

Example: reference span `"the laws of the State of New York"` (6 normalized
words) vs. answer `"New York"` (2 words) gives precision `1`, recall `1/3`,
token F1 `0.5`, and exact match `0`. A second contract with no reference span
and a `null` prediction scores `1` on both, yielding mean F1 `0.75` and exact
match `0.5`.

## Throughput

```text
document throughput      = input_documents / runtime_s          (zero-join queries)
join throughput          = evaluated_document_pairs / runtime_s
input token throughput   = input_tokens / runtime_s
output token throughput  = output_tokens / runtime_s
```

## Tokens and KV

| Metric | Definition |
| --- | --- |
| `input_tokens` | Full length of all evaluated prompts, including KV hits |
| `proxy_input_tokens` | Full prompt lengths for filter and join rows with `proxy=True` |
| `output_tokens` | Generated answer tokens across model-evaluated operators |
| `proxy_output_tokens` | Generated answer tokens for `proxy=True` filter and join rows |
| `fresh_tokens` | Input token positions processed by model forward passes |
| `minimum_tokens` | Input positions required under unlimited prefix KV plus map decode inputs |
| `recomputed_tokens` | `fresh_tokens - minimum_tokens` |
| `kv_regret` | `100 * recomputed_tokens / fresh_tokens` |

### Input Tokens

`input_tokens` sums full prompt lengths for all model-evaluated operator calls
regardless of KV reuse. It depends only on which prompts the plan evaluates.
Generated map answers are excluded from `input_tokens` and input token
throughput.

### Output Tokens

When derived from `prompt_pieces` and answer tables, text answers are tokenized
with `prompt_pieces["tokenizer"]` without special tokens. Each model-evaluated
row contributes:

| Operator | Output tokens per evaluated row |
| --- | --- |
| `ai_filter` | `1` (`TRUE`/`FALSE` token after `ANSWER:`) |
| `ai_join` | `1` (`TRUE`/`FALSE` token after `ANSWER:`) |
| `ai_score` | `1` (`TRUE`/`FALSE` belief step after `ANSWER:`) |
| `ai_classify` | Token count of chosen `label` |
| `ai_extract` | Token count of `answer`, or of `"none"` when `null` |
| `ai_map` | Token count of `answer` (`0` for empty string) |
| `ai_sae_features` | `0` |

Every evaluated row counts independently even when documents share text. Rows
with `proxy=True` in filter or join tables are excluded from `output_tokens`
and counted as `1` token per row in `proxy_output_tokens` (`0` when no `proxy`
column exists). Adapter-reported `measurements["output_tokens"]` and
`measurements["proxy_output_tokens"]` override derived counts directly.

### Fresh Tokens

`fresh_tokens` counts all input positions processed by model forward passes,
including generated decode tokens fed back as inputs.

### Minimum Tokens

`minimum_tokens` counts the minimum input positions required assuming unlimited
prefix KV memory, deduplicating identical token prefixes across all evaluated
prompts:

- Distinct document texts are counted once regardless of how many operators
  read them (identical text across rows or tables shares one prefix).
- Common prefix tokens across multiple tails for the same document count once.
- In joins and joined-row classifications, `(anchor, frame, label)` counts once
  per distinct anchor; each pair adds its partner and tail, sharing common
  partner prefixes under the same anchor.
- Classification prompt minima stop at `ANSWER:` and use the reference tail
  regardless of engine-internal label scoring.
- For `ai_map`, each answered row adds `max(answer_tokens - 1, 0)` required
  decode input positions (every generated token except the last must be fed
  back once; empty and 1-token answers add `0`). Decode inputs are not shared
  across rows and do not affect prompt-only `input_tokens`.

### Recomputed Tokens and KV Regret

`recomputed_tokens = fresh_tokens - minimum_tokens` measures redundant prefill
or extra prompt/label-scoring work eliminated by unlimited prefix KV (for
example: recomputing a document across two operators, longer non-reference
classification tails, or scoring label tokens after `ANSWER:`).

`kv_regret = 100 * recomputed_tokens / fresh_tokens`. For example, 100 fresh
tokens with a minimum of 80 yields 20 recomputed tokens and 20% KV regret.

### Approximate KV Regret

Engines tokenizing full prompts as single strings (e.g., vLLM) can differ
slightly from piece-summed token counts due to cross-boundary merges. When an
adapter reports `measurements["input_tokens"]` together with `prompt_pieces`,
QUAIL-B uses the reported `input_tokens`, scales the prompt-only minimum by
`reported_input_tokens / piece_input_tokens`, adds unscaled map decode inputs,
floors KV regret at zero, and sets `regret_approximate = true`.

## Cost

```text
gpu_cost_usd                       = (runtime_s / 3600) * gpu_count * gpu_hourly_rate_usd
cost_usd_per_million_input_tokens  = gpu_cost_usd / input_tokens * 1_000_000
cost_usd_per_million_output_tokens = gpu_cost_usd / output_tokens * 1_000_000
```
