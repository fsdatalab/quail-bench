# QUAIL-B Prompt Rendering Specification

Reference labels correspond to exact prompt text produced from the templates in
[`quail_b/prompts.py`](../quail_b/prompts.py) via
[`quail_b/rendering.py`](../quail_b/rendering.py). Altering prompt wording
changes the underlying predicate and makes outputs incomparable with published
labels.

Every prompt places the primary document first so engines can compute and reuse
its KV across multiple questions on the same document.

## Filter, Join, and Score Prompts

```python
from quail_b.rendering import render_filter_prompt, render_join_prompt

filter_text = render_filter_prompt(template, document)
join_text = render_join_prompt(template, documents, anchor=0)
```

- Single-document prompts (`ai_filter`, `ai_score`) place the document first,
  followed by `"Evaluate TRUE or FALSE for the following question:"`, the
  question text, and `ANSWER:`.
- Join prompts (`ai_join`) accept `documents` in template placeholder order.
  `anchor` selects which document appears first in the prompt. The prompt ends
  with `ANSWER:`.
- Model outputs are read as `TRUE` or `FALSE` (or the `TRUE` probability in
  `[0, 1]` for `ai_score`).

## Classification Prompts

```python
from quail_b.rendering import render_classify_prompt

single_text = render_classify_prompt(template, document, labels, descriptions)
joined_text = render_classify_prompt(
    template, anchor, labels, descriptions, partner=partner
)
```

Single-document layout:

```text
DOCUMENT:
<document>

Answer with exactly one of the categories below for the following question: <question>

Categories:
- <label 1>: <description 1>
- <label 2>
ANSWER:
```

Joined-row layout (with `partner`):

```text
DOCUMENT:
<anchor>

(The document above is DOCUMENT {0}.)

DOCUMENT {1}:
<partner>

Answer with exactly one of the categories below for the following question: <question>

Categories:
- <label 1>: <description 1>
- <label 2>
ANSWER:
```

The question retains `{0}` and `{1}` verbatim (e.g., `IMDB-15`: `"Judge strictly
from the review in DOCUMENT {0} what sentiment it expresses about the movie
aspect in DOCUMENT {1}."`).

### Reference Label Rule

Each candidate label is appended as `" " + label`. The reference label is the
candidate maximizing the sum of full-vocabulary token log probabilities at
temperature 1 under `Qwen/Qwen3-32B-FP8`, with no end-of-sequence token scored
and ties broken in favor of the earlier label. This rule is recorded in
`quail_b.predicates.CLASSIFY_JUDGE_SPEC`.

Engines may implement alternative selection strategies (e.g., first-token
scoring when first tokens are distinct, or lettered choices) and are evaluated
against the reference labels defined above.

## Extraction Prompts

```python
from quail_b.rendering import render_extract_prompt

extract_text = render_extract_prompt(question, document)
```

Layout:

```text
DOCUMENT:
<document>

Question: <question>

Copy the words that answer the question from the document. Copy them
exactly. Use the fewest words that answer it. If the document does not
answer the question, write none.
Answer in this format:
Phrase: "<copied words>"
Phrase: "
```

The extracted answer is the text following `Phrase: "` up to the closing quote.
An output of `none` maps to `null`. Adapters may wrap the prompt in the model's
chat turn (CUAD baseline measurements used chat-turn wrapping); the document
remains first.

## Map Prompts (`raw-v1`)

`ai_map` templates have the constant form `"{0}\n\n<instruction>"`. The `raw-v1`
layout is:

```text
DOCUMENT:
<document>

<instruction>
ANSWER:
```

The shared preamble is `"DOCUMENT:\n"` and the tail is
`"\n\n<instruction>\nANSWER:"` with no trailing newline and no phrase-format
wrapper. Adapters may wrap the prompt in a model chat turn; any added wrapper
tokens must be reflected in `prompt_pieces`.

## SAE Feature Prompts

`ai_sae_features` places the document first followed by the question string,
with no `ANSWER:` cue and no text generation.
