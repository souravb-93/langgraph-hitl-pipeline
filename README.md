# langgraph-hitl-pipeline

A LangGraph pipeline that turns a **user story into reviewed test cases**:
generate, evaluate, fill the gaps, wait for a person, publish. Runs on Amazon Bedrock. The run is
checkpointed, so it can stop at the review step, the process can restart, and the run carries on.

```
START -> generate -> evaluate -+-> gap_fill -+      (while criteria are uncovered
              ^                |            |       or the judge's score is low,
              |                +<-----------+       up to max_gap_rounds)
              |                v
              |           review   <- interrupt(): the run waits here, checkpointed
              |             |
              +-regenerate--+--approve / edit--> publish --> END
                            +--reject--> END
```

## What it does
- **generate**: asks the model for test cases as JSON, each listing the acceptance criteria it
  covers. A bad reply gets one repair attempt, then fails loudly.
- **evaluate**: a deterministic coverage check (which criteria have no case?) and, if you give it
  a judge model, a 0 to 1 score and a list of weaknesses.
- **gap_fill**: asks only for the missing cases, never regenerates the ones already there.
  Bounded by `max_gap_rounds`; if gaps remain the reviewer is shown them.
- **review**: a human gate (`interrupt`). The reviewer can `approve`, `edit` the cases,
  `regenerate` with a comment, or `reject`.
- **publish**: runs only after approval, under a key derived from the approved content, so a
  retry after a crash does not publish twice.

```
pip install -e .
hitl run examples/password_reset.md --thread pwd-1        # demo model, no AWS needed
hitl show --thread pwd-1                                    # can be a later, separate process
hitl decide --thread pwd-1 --action approve --reviewer alex
```
With AWS credentials in the environment, use `--provider bedrock --generator-model <id>
--judge-model <id>`. The generator and the judge must be **different model families** (for
example Claude to write, Amazon Nova to judge); the graph refuses to build otherwise.

## Design decisions
- **Answers are checked before the run resumes.** In LangGraph, a resume value that makes the node
  fail is stored with the checkpoint, so a corrected answer would be ignored. `Pipeline.decide`
  validates first, and a bad answer leaves the run waiting. There is a test for exactly this.
- **Approving with an uncovered criterion needs `accept_gaps`.** Accepting a gap is a choice the
  reviewer makes on purpose, and it is recorded in the decision.
- **A reviewer must be named**, and every step appends an event (time, step, reviewer, cases, key)
  that travels with the checkpoint, so each run has a trail.
- **The story is data, not instructions.** Prompts frame it between tags and tell the model so.
- **An unusable judge is shown, not hidden.** The reviewer sees "the judge reply could not be used"
  and no score, rather than a silent pass.
- **The model is behind a two-line protocol** (`complete(system, prompt)`), so the graph is tested
  without a model and Bedrock is one small class using the Converse API.

## Status: what is and is not verified
- Verified: 19 tests pass locally. They cover the graph paths (gap filling, bounds, approve,
  edit, regenerate, reject, invalid answers), **resume after a process restart from a SQLite
  checkpoint file** (the second graph is given a model that must never be called), idempotent
  publishing, the judge-family rule, and the CLI across separate invocations.
- **Not verified:** nothing here has been run against **Amazon Bedrock**. `BedrockChat` follows the
  Converse API shape and is tested against a stub boto3 client that checks the request it builds,
  not against AWS. Model ids in the CLI default are examples; check what your account has enabled.
  The demo provider is a scripted stand-in, so the quality of real generated test cases is
  **not measured** here.
- Verified on GitHub Actions: the suite passes on Python 3.11, 3.12 and 3.13, and a separate job
  **resumes a run from a PostgreSQL checkpoint store** (a real Postgres 16 service, a new
  connection and a new graph object, `tests/test_postgres_checkpoints.py`).
- Not built: a real tracker publisher (the `FilePublisher` writes JSON; the `Publisher` protocol is
  the seam), a web review UI, and cost accounting beyond token counters on `BedrockChat`.

## Development
```
pip install -e ".[dev]"
ruff check . && pytest
```
MIT licensed.
