"""Per-call session state supporting any number of concurrent calls."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lily.detection.fusion import RiskFusion
from lily.detection.heuristics import TranscriptScorer


@dataclass
class CallSession:
    call_sid: str
    caller: str = "unknown"
    stream_session: Any = None  # GoogleStreamingSession
    transcript: list[str] = field(default_factory=list)
    scam_level: str = "Low"
    scam_reasoning: str = ""
    scorer: TranscriptScorer = field(default_factory=TranscriptScorer)
    fusion: RiskFusion = field(default_factory=RiskFusion)
    deepfake_score: float | None = None
    deepfake_buffer: bytearray = field(default_factory=bytearray)
    deepfake_submitted: bool = False
    screened: bool = False  # went through the Lily screen before bridging
    # Coalesced LLM analysis: one in flight per call; if new lines arrive
    # mid-analysis, mark dirty and rerun once with the latest transcript.
    analysis_in_flight: bool = False
    analysis_dirty: bool = False
    intervened: bool = False  # urgent alert already sent
    struck: bool = False      # scam strike already recorded for this call

    @property
    def heuristic_signals(self) -> list[str]:
        return self.scorer.result.signals

    @property
    def full_transcript(self) -> str:
        return " ".join(self.transcript)


class CallExistsError(ValueError):
    """A session for this call_sid is already active."""


class CallRegistry:
    def __init__(self) -> None:
        self._calls: dict[str, CallSession] = {}

    def create(self, call_sid: str, caller: str = "unknown") -> CallSession:
        if call_sid in self._calls:
            raise CallExistsError(call_sid)
        session = CallSession(call_sid=call_sid, caller=caller)
        self._calls[call_sid] = session
        return session

    def get(self, call_sid: str) -> CallSession | None:
        return self._calls.get(call_sid)

    def pop(self, call_sid: str) -> CallSession | None:
        return self._calls.pop(call_sid, None)

    def active(self) -> list[CallSession]:
        return list(self._calls.values())

    def __len__(self) -> int:
        return len(self._calls)


registry = CallRegistry()
