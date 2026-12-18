"""Command line: run a story, look at what is waiting, record a decision.

    hitl run examples/password_reset.md --thread pwd-1
    hitl show --thread pwd-1
    hitl decide --thread pwd-1 --action approve --reviewer alex

Runs are checkpointed in SQLite (--db), so `show` and `decide` can be separate processes, started
hours apart. `--provider demo` uses a scripted model and needs no AWS account.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from hitl_pipeline.graph import PipelineError, build_graph
from hitl_pipeline.llm import BedrockChat, Chat, ScriptedChat
from hitl_pipeline.models import parse_story
from hitl_pipeline.publish import FilePublisher

_CRITERION_LINE = re.compile(r"^(AC\d+): ", re.MULTILINE)


def _demo_case(n: int, ac: str) -> dict[str, Any]:
    return {
        "id": f"TC-{n}",
        "title": f"Check {ac}",
        "kind": "positive" if n % 2 else "negative",
        "covers": [ac],
        "steps": [f"Set up the preconditions for {ac}", "Perform the action"],
        "expected": f"The outcome described in {ac} happens",
    }


def demo_generator() -> Chat:
    """Covers every criterion but the last on the first call, then fills in what was asked."""

    def reply(system: str, prompt: str) -> str:
        listed = _CRITERION_LINE.findall(prompt.split("Criteria:", 1)[-1])
        if "Write ONLY new cases for" in prompt:
            wanted = [ac for ac in listed if f"uncovered criterion {ac}" in prompt]
            cases = [_demo_case(100 + i, ac) for i, ac in enumerate(wanted)]
        else:
            cases = [_demo_case(i + 1, ac) for i, ac in enumerate(listed[:-1] or listed)]
        return json.dumps({"cases": cases})

    return ScriptedChat(reply, model_id="demo.generator")


def _chat(provider: str, model: str | None, region: str, default: str) -> Chat:
    if provider == "demo":
        return demo_generator()
    return BedrockChat(model or default, region=region)


def _pipeline(args: argparse.Namespace) -> Any:
    saver = SqliteSaver(sqlite3.connect(args.db, check_same_thread=False))
    generator = _chat(
        args.provider,
        args.generator_model,
        args.region,
        "anthropic.claude-3-5-sonnet-20241022-v2:0",
    )
    judge = None
    if args.provider == "bedrock" and args.judge_model:
        judge = BedrockChat(args.judge_model, region=args.region)
    return build_graph(generator, FilePublisher(args.out), saver, judge=judge)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hitl")
    p.add_argument("--db", default="runs.sqlite")
    p.add_argument("--out", default="published")
    p.add_argument("--provider", choices=["demo", "bedrock"], default="demo")
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--generator-model")
    p.add_argument("--judge-model", help="a different model family from the generator")
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("story")
    run.add_argument("--thread", required=True)
    show = sub.add_parser("show")
    show.add_argument("--thread", required=True)
    decide = sub.add_parser("decide")
    decide.add_argument("--thread", required=True)
    decide.add_argument(
        "--action", required=True, choices=["approve", "edit", "regenerate", "reject"]
    )
    decide.add_argument("--reviewer", required=True)
    decide.add_argument("--comment", default="")
    decide.add_argument("--accept-gaps", action="store_true")
    decide.add_argument("--cases-file", help="JSON list of cases, for --action edit")
    args = p.parse_args(argv)

    pipeline = _pipeline(args)
    try:
        if args.command == "run":
            story = parse_story(Path(args.story).read_text(encoding="utf-8"))
            pipeline.start(story, args.thread)
            print(json.dumps(pipeline.pending(args.thread), indent=1))
        elif args.command == "show":
            print(
                json.dumps(pipeline.pending(args.thread) or pipeline.state(args.thread), indent=1)
            )
        else:
            decision: dict[str, Any] = {
                "action": args.action,
                "reviewer": args.reviewer,
                "comment": args.comment,
                "accept_gaps": args.accept_gaps,
            }
            if args.cases_file:
                decision["cases"] = json.loads(Path(args.cases_file).read_text(encoding="utf-8"))
            final = pipeline.decide(args.thread, decision)
            print(json.dumps({k: final.get(k) for k in ("status", "published_to")}, indent=1))
    except PipelineError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
