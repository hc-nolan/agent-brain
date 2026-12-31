# Recall benchmark

Does agent-brain's recall beat searching the transcripts? `recall.py` starts a
throwaway daemon on an empty store, loads a dataset of sessions, distils them and
asks questions with known answers. Your own brain is not touched.

```bash
just bench                                  # every arm, Haiku and Sonnet
just bench --arms fts full --models haiku   # a subset
```

It needs `claude` on a logged-in account (it answers the questions), and the
`AGENT_BRAIN_LLM_*` and `AGENT_BRAIN_EMBED=openai` settings from the environment
or `~/.config/agent-brain/env` (they distil and embed). Expect a few hundred
`claude` calls for a full run.

## Arms

| Arm | What answers the question |
| --- | --- |
| `fts` | one full-text recall (`mode: transcript`) |
| `agent` | the model searching and reading transcripts itself |
| `raw-embed` | the nearest transcript events by embedding, no distillation |
| `distilled` | distilled knowledge without entity links (`mode: vector`) |
| `full` | the whole graph, as the hooks inject it (`mode: graph`) |
| `explicit` | graph and transcript together (`mode: both`), as `recall` does by default |

## Columns

- `lookup`, `changed`, `kept`: correct answers. `changed` facts were superseded
  in a later session; `kept` facts sit near a change and are still true, so a
  wrong retirement shows up there.
- `stale`: `changed` answers that gave the old value.
- `tokens/q`: everything the model read and wrote per question, so a single-recall
  arm includes its one answering call.
- `irrelevant`: recalled entries matching none of the question's `relevant`
  patterns, over all entries. For `agent` these are search and read results.
- `noise turns`: messages needing no memory that got some anyway.

Below the table, `answers open / retired_only / missing` says whether each answer
survived distillation at all, or only in entries reflection retired.

## Datasets

`fixtures.json` is made up. A dataset built from real history holds unredacted
transcripts: **keep it, and its results, out of this repository** and pass it with
`--dataset`. Results go to `~/.local/share/agent-brain-bench` unless `--out` says
otherwise.

```json
{
  "sessions": [{"id": "s1", "project": "p", "events": [["user", "text"]]}],
  "questions": [
    {"category": "changed", "project": "p", "question": "...",
     "expect": ["regex the answer must match"], "stale": ["the old value"],
     "relevant": ["regex marking a recalled entry as on topic"]},
    {"category": "noise", "project": "p", "question": "yes go ahead"}
  ]
}
```

Sessions are loaded and distilled in order. Grading is by regular expression, so
read the wrong answers in the results file before believing a small difference.
