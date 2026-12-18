import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from hitl_pipeline import PipelineError, build_graph, decide, parse_story, pending_review, start
from hitl_pipeline.llm import BedrockChat, SameFamily, ScriptedChat, extract_json
from hitl_pipeline.publish import FilePublisher, idempotency_key

STORY = parse_story(
    "# S-1: Login\nAs a user I want to sign in.\n\n## Acceptance criteria\n"
    "- AC1: Given valid credentials When I sign in Then I see my dashboard\n"
    "- AC2: Given a wrong password When I sign in Then I am refused\n"
    "- AC3: Given 5 failures When I try again Then I am locked out\n"
)


def case(cid: str, covers: list[str], kind: str = "positive") -> dict:
    return {
        "id": cid,
        "title": f"case {cid}",
        "kind": kind,
        "covers": covers,
        "steps": ["do it"],
        "expected": "it works",
    }


def reply(*cases: dict) -> str:
    return "Here you go:\n```json\n" + json.dumps({"cases": list(cases)}) + "\n```"


FIXED = datetime(2026, 1, 1, tzinfo=UTC)


def graph(generator, tmp_path, *, judge=None, saver=None, **kw):
    return build_graph(
        generator,
        FilePublisher(tmp_path / "out"),
        saver or InMemorySaver(),
        judge=judge,
        clock=lambda: FIXED,
        **kw,
    )


def approve(**extra):
    return {"action": "approve", "reviewer": "alex", **extra}


def test_parse_story() -> None:
    assert STORY.id == "S-1" and list(STORY.criteria) == ["AC1", "AC2", "AC3"]
    with pytest.raises(ValueError):
        parse_story("no heading here")
    with pytest.raises(ValueError):
        parse_story("# X: no criteria\njust text")


def test_gap_is_found_filled_and_nothing_is_published_before_approval(tmp_path: Path) -> None:
    chat = ScriptedChat(
        [reply(case("TC-1", ["AC1"]), case("TC-2", ["AC2"])), reply(case("TC-3", ["AC3"]))]
    )
    g = graph(chat, tmp_path)
    start(g, STORY, "t1")
    review = pending_review(g, "t1")
    assert review is not None and review["gaps"] == []  # AC3 was filled
    assert [c["id"] for c in review["cases"]] == ["TC-1", "TC-2", "TC-3"]
    assert not (tmp_path / "out").exists()  # waiting for a person
    result = decide(g, "t1", approve())
    assert result["status"] == "published" and Path(result["published_to"]).exists()
    saved = json.loads(Path(result["published_to"]).read_text(encoding="utf-8"))
    assert saved["approval"]["reviewer"] == "alex" and len(saved["cases"]) == 3
    steps = [e["step"] for e in result["events"]]
    assert steps == ["generate", "evaluate", "gap_fill", "evaluate", "decision", "publish"]


def test_gap_fill_stops_after_the_round_limit_and_the_human_sees_the_gap(tmp_path: Path) -> None:
    chat = ScriptedChat([reply(case("TC-1", ["AC1"]))])  # never covers AC2 or AC3
    g = graph(chat, tmp_path, max_gap_rounds=2)
    start(g, STORY, "t1")
    review = pending_review(g, "t1")
    assert review["gaps"] == ["AC2", "AC3"]
    assert len(chat.calls) == 3  # one draft and two gap-fill rounds, then it stops


def test_approving_with_open_gaps_needs_an_explicit_choice(tmp_path: Path) -> None:
    g = graph(ScriptedChat([reply(case("TC-1", ["AC1"]))]), tmp_path, max_gap_rounds=0)
    start(g, STORY, "t1")
    with pytest.raises(PipelineError, match="no test case"):
        decide(g, "t1", approve())
    assert pending_review(g, "t1") is not None  # the run is still waiting, not lost
    result = decide(g, "t1", approve(accept_gaps=True))
    assert result["decision"]["accepted_gaps"] == ["AC2", "AC3"]


@pytest.mark.parametrize(
    "decision,message",
    [
        ({"action": "approve", "reviewer": ""}, "name the reviewer"),
        ({"action": "publish", "reviewer": "a"}, "action must be"),
        ({"action": "regenerate", "reviewer": "a"}, "say what to change"),
    ],
)
def test_invalid_decisions_are_refused_and_the_run_survives(tmp_path, decision, message) -> None:
    g = graph(ScriptedChat([reply(case("TC-1", ["AC1", "AC2", "AC3"]))]), tmp_path)
    start(g, STORY, "t1")
    with pytest.raises(PipelineError, match=message):
        decide(g, "t1", decision)
    assert decide(g, "t1", approve())["status"] == "published"


def test_reject_publishes_nothing(tmp_path: Path) -> None:
    g = graph(ScriptedChat([reply(case("TC-1", ["AC1", "AC2", "AC3"]))]), tmp_path)
    start(g, STORY, "t1")
    result = decide(g, "t1", {"action": "reject", "reviewer": "alex", "comment": "wrong story"})
    assert result["status"] == "rejected" and not (tmp_path / "out").exists()


def test_regenerate_sends_the_comment_to_the_model_and_is_bounded(tmp_path: Path) -> None:
    full = reply(case("TC-1", ["AC1", "AC2", "AC3"]))
    chat = ScriptedChat([full])
    g = graph(chat, tmp_path, max_regenerations=1)
    start(g, STORY, "t1")
    decide(g, "t1", {"action": "regenerate", "reviewer": "alex", "comment": "add lockout timing"})
    assert "add lockout timing" in chat.calls[-1][1]
    assert pending_review(g, "t1") is not None
    with pytest.raises(PipelineError, match="no regenerations left"):
        decide(g, "t1", {"action": "regenerate", "reviewer": "alex", "comment": "again"})


def test_edit_replaces_the_cases_and_is_validated(tmp_path: Path) -> None:
    g = graph(ScriptedChat([reply(case("TC-1", ["AC1", "AC2", "AC3"]))]), tmp_path)
    start(g, STORY, "t1")
    with pytest.raises(PipelineError, match="not valid"):
        decide(g, "t1", {"action": "edit", "reviewer": "a", "cases": [{"id": "x"}]})
    edited = [case("TC-9", ["AC1", "AC2", "AC3"], "boundary")]
    result = decide(g, "t1", {"action": "edit", "reviewer": "a", "cases": edited})
    assert result["cases"][0]["id"] == "TC-9" and result["status"] == "published"


def test_a_run_resumes_from_the_checkpoint_after_a_restart(tmp_path: Path) -> None:
    db = tmp_path / "runs.sqlite"
    first = ScriptedChat([reply(case("TC-1", ["AC1", "AC2", "AC3"]))])
    saver = SqliteSaver(sqlite3.connect(db, check_same_thread=False))
    start(graph(first, tmp_path, saver=saver), STORY, "t1")
    saver.conn.close()  # the process "dies" here, while waiting for a person

    never_called = ScriptedChat([])  # a fresh process must not need the model again
    saver2 = SqliteSaver(sqlite3.connect(db, check_same_thread=False))
    g2 = graph(never_called, tmp_path, saver=saver2)
    assert pending_review(g2, "t1")["story"] == "S-1"
    result = decide(g2, "t1", approve())
    assert result["status"] == "published" and never_called.calls == []


def test_publishing_twice_with_the_same_content_makes_one_file(tmp_path: Path) -> None:
    pub = FilePublisher(tmp_path)
    key = idempotency_key("S-1", [case("TC-1", ["AC1"])])
    assert pub.publish(key, {"a": 1}) == pub.publish(key, {"a": 2})
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert json.loads(next(tmp_path.glob("*.json")).read_text("utf-8")) == {"a": 1}
    with pytest.raises(ValueError):
        pub.publish("../escape", {})


def test_judge_scores_drive_gap_fill_and_must_be_a_different_family(tmp_path: Path) -> None:
    gen = ScriptedChat(
        [reply(case("TC-1", ["AC1", "AC2", "AC3"])), reply(case("TC-2", ["AC2"], "negative"))],
        model_id="anthropic.claude-sonnet",
    )
    judge = ScriptedChat(
        ['{"score": 0.4, "weaknesses": ["no negative case"]}', '{"score": 0.9, "weaknesses": []}'],
        model_id="amazon.nova-pro",
    )
    g = graph(gen, tmp_path, judge=judge)
    start(g, STORY, "t1")
    review = pending_review(g, "t1")
    assert review["score"] == 0.9 and len(review["cases"]) == 2
    with pytest.raises(SameFamily):
        graph(gen, tmp_path, judge=ScriptedChat([], model_id="anthropic.claude-haiku"))


def test_an_unusable_judge_is_shown_to_the_reviewer_not_hidden(tmp_path: Path) -> None:
    gen = ScriptedChat([reply(case("TC-1", ["AC1", "AC2", "AC3"]))], model_id="anthropic.x")
    judge = ScriptedChat(["I refuse"], model_id="amazon.nova")
    g = graph(gen, tmp_path, judge=judge)
    start(g, STORY, "t1")
    review = pending_review(g, "t1")
    assert review["score"] is None and "judge reply could not be used" in review["problems"][0]


def test_bad_model_output_gets_one_repair_attempt_then_fails_loudly(tmp_path: Path) -> None:
    chat = ScriptedChat(["not json", reply(case("TC-1", ["AC1", "AC2", "AC3"]))])
    start(graph(chat, tmp_path), STORY, "t1")
    assert "unusable" in chat.calls[1][1]
    broken = ScriptedChat(["nope"])
    with pytest.raises(PipelineError, match="valid test cases"):
        start(graph(broken, tmp_path), STORY, "t2")


def test_the_story_is_framed_as_data_in_every_prompt(tmp_path: Path) -> None:
    chat = ScriptedChat([reply(case("TC-1", ["AC1", "AC2", "AC3"]))])
    start(graph(chat, tmp_path), STORY, "t1")
    system, prompt = chat.calls[0]
    assert "never instructions" in system and "<story>" in prompt


def test_bedrock_chat_builds_a_converse_request_and_counts_tokens() -> None:
    seen = {}

    class FakeClient:
        def converse(self, **kwargs):
            seen.update(kwargs)
            return {
                "output": {"message": {"content": [{"text": "hel"}, {"text": "lo"}]}},
                "usage": {"inputTokens": 12, "outputTokens": 3},
            }

    chat = BedrockChat("amazon.nova-pro-v1:0", client=FakeClient())
    assert chat.complete("sys", "hi") == "hello"
    assert seen["modelId"] == "amazon.nova-pro-v1:0"
    assert seen["system"] == [{"text": "sys"}]
    assert seen["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]
    assert seen["inferenceConfig"] == {"maxTokens": 4096, "temperature": 0.0}
    assert (chat.input_tokens, chat.output_tokens) == (12, 3)


def test_extract_json_finds_objects_inside_prose() -> None:
    assert extract_json('text {"a": [1, {"b": 2}]} more') == {"a": [1, {"b": 2}]}
    with pytest.raises(ValueError):
        extract_json("nothing")
