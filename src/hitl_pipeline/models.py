"""Data shapes and the story parser."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Story(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    text: str  # the story sentence and any notes
    criteria: dict[str, str]  # "AC1" -> "Given ... When ... Then ..."

    @field_validator("criteria")
    @classmethod
    def _some(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("a story needs at least one acceptance criterion")
        return value


class TestCase(BaseModel):
    __test__ = False  # not a pytest class, despite the name
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str = Field(min_length=3, max_length=200)
    kind: Literal["positive", "negative", "boundary"] = "positive"
    covers: list[str] = Field(min_length=1)  # criterion ids such as "AC1"
    steps: list[str] = Field(min_length=1)
    expected: str = Field(min_length=1)


_CRITERION = re.compile(r"^\s*[-*]?\s*(AC\d+)\s*[:.)-]\s*(.+?)\s*$")


def parse_story(markdown: str) -> Story:
    """Reads a small Markdown story:

    # PWD-1: Reset a forgotten password
    As a registered user I want to reset my password so that I can sign in again.

    ## Acceptance criteria
    - AC1: Given ... When ... Then ...
    """
    lines = markdown.strip().splitlines()
    if not lines or not lines[0].startswith("#"):
        raise ValueError("a story starts with a '# ID: Title' heading")
    head = lines[0].lstrip("# ").strip()
    story_id, _, title = head.partition(":")
    criteria: dict[str, str] = {}
    body: list[str] = []
    for line in lines[1:]:
        match = _CRITERION.match(line)
        if match:
            criteria[match.group(1)] = match.group(2)
        elif not line.lstrip().startswith("#"):
            body.append(line)
    return Story(
        id=story_id.strip(),
        title=(title or story_id).strip(),
        text="\n".join(body).strip(),
        criteria=criteria,
    )


def uncovered(cases: list[TestCase], story: Story) -> list[str]:
    """Acceptance criteria that no test case claims to cover, in story order."""
    claimed = {c for case in cases for c in case.covers}
    return [ac for ac in story.criteria if ac not in claimed]
