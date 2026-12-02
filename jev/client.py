"""Zero-dependency Jev / TypeSafe-compatible client for llama-server /v1/systemone."""

from __future__ import annotations

import base64
import json
import mimetypes
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


def choice(instructions: str, criteria: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """Build a multi-class choice question."""
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def noul(
    instructions: str, criteria: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """Build a calibrated yes/no (noul) question."""
    q: Dict[str, Any] = {"type": "noul", "instructions": instructions}
    if criteria is not None:
        q["criteria"] = criteria
    return q


def score(instructions: str, criteria: Sequence[str]) -> Dict[str, Any]:
    """Build an ordinal score question (2 to 10 levels, lowest first)."""
    return {"type": "score", "instructions": instructions, "criteria": list(criteria)}


FileInput = Union[str, Path, Tuple[bytes, str]]


def _encode_file(item: FileInput) -> str:
    if isinstance(item, tuple):
        raw, mime = item
    else:
        s = str(item)
        if s.startswith("data:"):
            return s
        p = Path(s)
        raw = p.read_bytes()
        mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


@dataclass
class DecisionResponse:
    """Structured response from /v1/systemone with convenience threshold helpers."""

    answers: Dict[str, Dict[str, Any]]
    usage: Dict[str, Any]
    latency_ms: float
    raw: Dict[str, Any]

    def pick(
        self, qid: str, min_prob: float = 0.0, fallback: Optional[str] = None
    ) -> Optional[str]:
        """Return top choice only if its calibrated probability >= min_prob."""
        ans = self.answers.get(qid, {})
        top = ans.get("choice")
        if top is None:
            return fallback
        probs = ans.get("probabilities", {})
        if float(probs.get(top, 0.0)) >= min_prob:
            return str(top)
        return fallback

    def prob(self, qid: str, option: Optional[str] = None) -> float:
        """Return noul probability or probability of a specific choice/score level."""
        ans = self.answers.get(qid, {})
        if ans.get("type") == "noul" or "noul" in ans:
            return float(ans.get("noul", 0.0))
        probs = ans.get("probabilities", {})
        if option is None:
            top = ans.get("choice")
            return float(probs.get(top, 0.0)) if top is not None else 0.0
        return float(probs.get(option, 0.0))

    def score_val(self, qid: str) -> float:
        """Return expected score index for a score question."""
        return float(self.answers.get(qid, {}).get("score", 0.0))


class JevClient:
    """Minimal HTTP client for llama-server's /v1/systemone endpoint."""

    def __init__(
        self, base_url: str = "http://127.0.0.1:8091", timeout: float = 30.0
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _get_json(self, path: str) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> Dict[str, Any]:
        return self._get_json("/health")

    def models(self) -> Dict[str, Any]:
        return self._get_json("/v1/models")

    def decide(
        self,
        state: Any,
        questions: Dict[str, Dict[str, Any]],
        files: Optional[Sequence[FileInput]] = None,
    ) -> DecisionResponse:
        payload: Dict[str, Any] = {"state": state, "questions": questions}
        if files:
            payload["files"] = [_encode_file(f) for f in files]

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/systemone",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} from /v1/systemone: {err_body}") from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return DecisionResponse(
            answers=data.get("answers", {}),
            usage=data.get("usage", {}),
            latency_ms=latency_ms,
            raw=data,
        )
