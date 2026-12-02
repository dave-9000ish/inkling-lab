"""CLI for local Jev / Clef-Flash decisions."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

from .client import JevClient, choice, noul, score
from .presets import SIGNAL_ROUTER_QUESTIONS, bluesky_questions


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Jev decision CLI (Clef-Flash /v1/systemone)")
    parser.add_argument("--url", default="http://127.0.0.1:8091", help="llama-server base URL")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sig = sub.add_parser("signal", help="Classify a Signal bot message")
    p_sig.add_argument("message", help="Incoming message text")

    p_bsky = sub.add_parser("bluesky", help="Triage a Bluesky post (optional image)")
    p_bsky.add_argument("text", help="Post text")
    p_bsky.add_argument("--image", default=None, help="Optional image path")

    p_ask = sub.add_parser("ask", help="Run ad-hoc decision questions")
    p_ask.add_argument("--state", required=True, help="Input text / JSON state")
    p_ask.add_argument("--image", action="append", default=[], help="Image file path")
    p_ask.add_argument("--noul", action="append", default=[], help="id:question")
    p_ask.add_argument("--choice", action="append", default=[], help="id:question:k1=d1,k2=d2")
    p_ask.add_argument("--score", action="append", default=[], help="id:question:l0,l1,l2")

    args = parser.parse_args()
    client = JevClient(base_url=args.url)

    if args.cmd == "signal":
        res = client.decide(args.message, SIGNAL_ROUTER_QUESTIONS)
    elif args.cmd == "bluesky":
        files = [args.image] if args.image else None
        res = client.decide(args.text, bluesky_questions(with_image=bool(args.image)), files=files)
    elif args.cmd == "ask":
        qs: Dict[str, Dict[str, Any]] = {}
        for item in args.noul:
            qid, instr = item.split(":", 1)
            qs[qid] = noul(instr)
        for item in args.choice:
            qid, instr, opts_raw = item.split(":", 2)
            crit = {}
            for pair in opts_raw.split(","):
                k, v = pair.split("=", 1) if "=" in pair else (pair, None)
                crit[k.strip()] = v.strip() if v is not None else None
            qs[qid] = choice(instr, crit)
        for item in args.score:
            qid, instr, lvls_raw = item.split(":", 2)
            qs[qid] = score(instr, [x.strip() for x in lvls_raw.split(",")])
        if not qs:
            print("Provide at least one --noul, --choice, or --score question", file=sys.stderr)
            return 2
        res = client.decide(args.state, qs, files=args.image or None)
    else:
        return 2

    out = {
        "latency_ms": round(res.latency_ms, 1),
        "usage": res.usage,
        "answers": res.answers,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
