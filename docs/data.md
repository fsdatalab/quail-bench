# QUAIL-B Data and Reference Labels

## Scale Factors

Scale factors `0.1`, `0.5`, and `1.0` sample 10%, 50%, and 100% of each
dataset's target size with fixed seeds from pinned upstream revisions listed in
[`quail_b/data.py`](../quail_b/data.py). Queries are identical across scale
factors. Use `0.1` for adapter development.

| Dataset | Table | SF 0.1 | SF 0.5 | SF 1.0 |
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
| SWE-rebench | `issue_messages` | ~36,000 | ~177,000 | 351,011 |
| Terminal Wrench | `wrench_runs` | 629 | 2,972 | 5,920 |
| Terminal Wrench | `wrench_steps` | 3,454 | 16,801 | 32,838 |
| CRMArena-Pro | `sales_calls` | 985 | 5,088 | 10,088 |
| CUAD | `contracts` | 45 | 225 | 449 |
| CUAD | `clause_types` | 33 | 33 | 33 |
| SEC-EDGAR | `sec_filings` | - | - | 100,000 |

## Caching and Memory Footprint

The first run downloads required input tables and reference labels from the
public S3 bucket `s3://quail-bench` into `~/.cache/quail-b`. Override the cache
location with `QUAIL_B_CACHE_DIR` or the `cache_dir` argument. Every loaded
table is verified against its published corpus hash; modified local files fail
the run.

Each reference answer uses approximately 25 bytes in memory:

- SF 0.1 (~1.2M answers): ~2 s load from cache, ~0.62 GiB peak RSS (with input tables).
- SF 1.0 (~52M answers): budget ~3 GiB RAM.

## Reference Labels

A subset of queries (85 of 130, selected when `queries=None`) have published
reference labels covering every filter, join, classification, and extraction
operator in that subset. Joined-row classifications store one label per row
retained by the reference join. Accuracy scoring is disabled by default
(`accuracy=False`); pass `accuracy=True` to load reference labels and score
accuracy.

Accuracy is not a primary focus of QUAIL-B. Most published labels are synthetic
outputs from a single model (`Qwen/Qwen3-32B-FP8`) and do not represent human
ground truth:

- Filter and join labels: `Qwen/Qwen3-32B-FP8` outputs produced via Quail.
- Classification labels: `Qwen/Qwen3-32B-FP8` highest log-probability labels
  produced via stock vLLM 0.26.0 (`quail_b.predicates.CLASSIFY_JUDGE_SPEC`).
- Upstream human annotations:
  - FEVER support join: claim annotations from [FEVER](https://huggingface.co/datasets/fever/fever) where present.
  - LePaRD citation join: citation links from [LePaRD](https://huggingface.co/datasets/rmahari/LePaRD).
  - CUAD: lawyer annotations for Yes/No filters and join, governing-law
    classification, and extracted spans.

## S3 Bucket Layout and Published Hashes

Published artifacts reside under `s3://quail-bench/ground_truth/quailb/schema_v1/`:

| Path | Contents |
| --- | --- |
| `corpora/<corpus_id>/` | Input Parquet tables for one scale factor |
| `label_sets/<dataset>/<predicate>/<label_set_id>/` | Parquet labels for one predicate |
| `collections/<collection_id>/` | Mapping from predicates to label set IDs |

Corpus and collection IDs are content hashes. With `accuracy=True`,
`quail_b.run` loads the matching collection automatically and writes both IDs
into `run.json`. Compare runs only when their corpus and collection IDs match.

| Scale factor | Corpus ID | Collection ID |
| --- | --- | --- |
| 0.1 | `c_e380e53469a6a62de83a452fbc51a73e` | `gt_349c059f13738eaeb76d230361f3c219` |
| 0.5 | `c_38414b12549ab6243397fd41522e67ad` | `gt_1d3d18a553eb491a99b425524c21ea16` |
| 1.0 | `c_3a8712778b5fe0938abe729770c4d23d` | `gt_b81d2437aaa5080fd54c81d82833a3e5` |

## Label File Schemas

| Operator kind | Columns | Notes |
| --- | --- | --- |
| Filter | `left_id`, `right_id` (null), `answer` (`bool`) | One row per document |
| Join | `left_id`, `right_id`, `answer` (`bool`) | Restricted to `pair_columns` / `left_where` / `right_where` if declared |
| Classify (single) | `left_id`, `right_id` (null), `label` (`str`) | Valid labels listed in manifest |
| Classify (joined) | `left_id` (anchor), `right_id` (partner), `label` (`str`) | Only rows retained by reference join |
| Extraction | `left_id`, `right_id` (null), `answers` (`list<str>`) | Empty list where no span exists |

## Direct Label Loading

Load tables and reference labels programmatically for inspection or custom
scoring:

```python
import quail_b
from quail_b.scoring import agreement, expected_rows

benchmark = quail_b.load_benchmark(["IMDB-4"], scale_factor=0.1, accuracy=True)
labels = benchmark.ground_truth
query = benchmark.queries[0]

expected = expected_rows(query, labels, benchmark.tables)
for key, predicate in labels.predicates.items():
    print(key, predicate.table.num_rows)

ending = labels.predicates["quailb.imdb.review.discusses_ending"]
counts = agreement(your_filter_table, ["r"], ending)
print(counts.correct, counts.evaluated)
```
