"""Pluggable faithfulness-judge interface.

Only the interface and a deterministic mock exist. No model is called by this package;
a real judge (an LLM behind an API) must be supplied by the user and is not part of the
reported results.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from rag_eval_mini import _core


class FaithfulnessJudge(Protocol):
    def judge(self, question: str, contexts: Sequence[str], answer: str) -> bool | None:
        """True if every claim in `answer` is supported by `contexts`; None if unparseable."""


class MockJudge:
    """Supported iff every answer word of 4+ letters appears in the contexts. Tests only."""

    def judge(self, question: str, contexts: Sequence[str], answer: str) -> bool | None:
        if not answer.strip():
            return None
        ctx = set(" ".join(contexts).lower().split())
        words = [w.strip(".,;:!?").lower() for w in answer.split()]
        return all(w in ctx for w in words if len(w) >= 4)


@dataclass
class FaithfulnessReport:
    supported: int
    judged: int
    unparsed: int
    rate: float | None
    wilson_95: tuple[float, float]


def score_faithfulness(judge: FaithfulnessJudge, items: Sequence[tuple[str, Sequence[str], str]]) -> FaithfulnessReport:
    """Unparsed verdicts are counted and reported, never silently treated as supported."""
    supported = judged = unparsed = 0
    for question, contexts, answer in items:
        v = judge.judge(question, contexts, answer)
        if v is None:
            unparsed += 1
            continue
        judged += 1
        supported += int(v)
    rate = supported / judged if judged else None
    return FaithfulnessReport(supported, judged, unparsed, rate, _core.wilson(supported, judged))
