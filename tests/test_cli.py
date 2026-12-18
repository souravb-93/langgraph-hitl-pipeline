import json
from pathlib import Path

from hitl_pipeline.cli import main

STORY = Path(__file__).parent.parent / "examples" / "password_reset.md"


def test_run_then_decide_in_separate_invocations(tmp_path: Path, capsys) -> None:
    common = ["--db", str(tmp_path / "r.sqlite"), "--out", str(tmp_path / "out")]
    assert main([*common, "run", str(STORY), "--thread", "t"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["gaps"] == [] and len(shown["cases"]) == 5  # the demo model filled the gap
    assert not (tmp_path / "out").exists()

    assert main([*common, "show", "--thread", "t"]) == 0  # a later, separate call
    capsys.readouterr()
    blank = [*common, "decide", "--thread", "t", "--action", "approve", "--reviewer", " "]
    assert main(blank) == 2  # an unnamed reviewer is refused
    code = main([*common, "decide", "--thread", "t", "--action", "approve", "--reviewer", "sam"])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "published"
    assert len(list((tmp_path / "out").glob("*.json"))) == 1
