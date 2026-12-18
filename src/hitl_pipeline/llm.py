"""The only place that talks to a model. Everything else takes a `Chat`."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


class Chat(Protocol):
    model_id: str

    def complete(self, system: str, prompt: str) -> str: ...


_FAMILIES = (
    ("anthropic", "anthropic"),
    ("claude", "anthropic"),
    ("amazon", "amazon"),
    ("nova", "amazon"),
    ("titan", "amazon"),
    ("meta", "meta"),
    ("llama", "meta"),
    ("mistral", "mistral"),
    ("cohere", "cohere"),
    ("deepseek", "deepseek"),
)


def family_of(model_id: str) -> str:
    low = model_id.lower()
    for marker, family in _FAMILIES:
        if marker in low:
            return family
    return low.split(".")[0]


class SameFamily(Exception):
    pass


def require_independent(generator: Chat, judge: Chat) -> None:
    """A model should not grade its own family's work."""
    if family_of(generator.model_id) == family_of(judge.model_id):
        raise SameFamily(
            f"generator {generator.model_id!r} and judge {judge.model_id!r} are both "
            f"{family_of(judge.model_id)!r}"
        )


@dataclass
class BedrockChat:
    """Amazon Bedrock through the Converse API, which has one request shape for every model.

    Credentials come from the usual AWS chain (environment, profile, role). Nothing is stored here.
    """

    model_id: str
    region: str = "us-east-1"
    max_tokens: int = 4096
    temperature: float = 0.0
    client: Any = None
    input_tokens: int = field(default=0, init=False)
    output_tokens: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.client is None:
            import boto3

            self.client = boto3.client("bedrock-runtime", region_name=self.region)

    def complete(self, system: str, prompt: str) -> str:
        response = self.client.converse(
            modelId=self.model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": self.max_tokens, "temperature": self.temperature},
        )
        usage = response.get("usage", {})
        self.input_tokens += int(usage.get("inputTokens", 0))
        self.output_tokens += int(usage.get("outputTokens", 0))
        parts = response["output"]["message"]["content"]
        return "".join(p["text"] for p in parts if "text" in p)


@dataclass
class ScriptedChat:
    """Replies from a function or a list, for tests and for the offline demo."""

    replies: Sequence[str] | Callable[[str, str], str]
    model_id: str = "scripted.demo"
    calls: list[tuple[str, str]] = field(default_factory=list)
    _next: int = 0

    def complete(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        if callable(self.replies):
            return self.replies(system, prompt)
        reply = self.replies[min(self._next, len(self.replies) - 1)]
        self._next += 1
        return reply


def extract_json(text: str) -> Any:
    """The first JSON object or array in a reply, whatever prose or code fences surround it."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                value, _ = decoder.raw_decode(text[i:])
            except ValueError:
                continue
            return value
    raise ValueError("no JSON in the model reply")
