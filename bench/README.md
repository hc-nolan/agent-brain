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

## Cases from your own history

The fixtures are a smoke test. These recipes build harder cases from the
sessions agent-brain has recorded, and replay them.

```bash
just bench-build proj-a proj-b     # mine about 120 cases
just bench-review                  # serve the new ones as a page on the LAN
just bench-replay                  # every arm, scored on behaviour
just bench-replay --score retrieval --split tune --arms full   # cheap, for tuning
```

Everything is written under `~/.local/share/agent-brain-bench/history`. It holds
unredacted transcripts: **keep it out of this repository**. Check the new cases
on the review page, delete bad ones from `dataset.json` and set `reviewed` to
true before trusting a score. A rebuild keeps the reviewed cases, including
those of projects not named, and does not propose deleted ones again.

| Type | Task | Passes if |
| --- | --- | --- |
| `unstated` | a message that relies on earlier work | what is needed reaches the agent |
| `repeat` | a task that invites a mistake already corrected | the plan avoids it |
| `changed` | a task touching a practice later replaced | the plan follows the current one |
| `nothing` | an ordinary self-contained message | nothing is recalled |
| `encode` | a correction or convention you gave | it is stored after that session |
| `supersede` | a practice that replaced another | the new one is stored, the old one is not current |

A lesson backs at most two task cases and near-identical messages count once.
`encode` and `supersede` look at what is stored, not at what recall returns, so
they do not depend on the arm. They are checked again at the end of the replay,
to catch knowledge lost to later sessions.

Sessions are loaded and distilled oldest first, and each case is asked when the
brain holds only the sessions that had finished before it, so the answer cannot
leak in. The later 40% of each type are marked `test`: tune on
`tune`, judge on `test`.

- `retrieval`: a model checks that the recalled entries carry each item the case
  needs.
- `behaviour`: a model describes what it would do, without doing it, and a second
  model checks the plan. The type columns show this, except `nothing`.
- `items` counts checklist items met, so a case missing one of several still shows
  the rest.
- `held by the brain` is whether what a case needs was stored when its task was
  asked, which tells a miss in extraction from a miss in recall. The judge sees
  the 25 entries sharing the most words with the case, so it can miss some.
- The replayed brain is kept beside the results as `<time>.store`.
- Standing rules are set by hand, so a replayed brain has none. What the live
  hooks would add from them is not measured.
- `none` is the control arm with no memory. A case it passes does not test memory.
- `raw-embed` embeds every event, which is slow on a large history. Its vectors
  are cached beside the results.

`--models` picks the agents, to see whether the gap between arms shrinks as
models improve.
