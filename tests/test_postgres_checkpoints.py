"""Resume from a Postgres checkpoint store. Runs only when HITL_TEST_POSTGRES_DSN is set."""

import json
import os
from pathlib import Path

import pytest

from hitl_pipeline import build_graph, parse_story
from hitl_pipeline.llm import ScriptedChat
from hitl_pipeline.publish import FilePublisher

DSN = os.environ.get("HITL_TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="set HITL_TEST_POSTGRES_DSN to run")

STORY = parse_story("# S-1: Login\nText\n\n## Acceptance criteria\n- AC1: Given a When b Then c\n")
CASES = json.dumps(
    {
        "cases": [
            {
                "id": "TC-1",
                "title": "valid login",
                "covers": ["AC1"],
                "steps": ["sign in"],
                "expected": "dashboard",
            }
        ]
    }
)


def test_resume_after_restart_with_postgres(tmp_path: Path) -> None:
    from langgraph.checkpoint.postgres import PostgresSaver

    with PostgresSaver.from_conn_string(DSN) as saver:
        saver.setup()
        first = build_graph(ScriptedChat([CASES]), FilePublisher(tmp_path), saver)
        first.start(STORY, "pg-thread")
    with PostgresSaver.from_conn_string(DSN) as saver:  # a new connection, a new graph
        second = build_graph(ScriptedChat([]), FilePublisher(tmp_path), saver)
        assert second.pending("pg-thread") is not None
        final = second.decide("pg-thread", {"action": "approve", "reviewer": "ci"})
    assert final["status"] == "published"
