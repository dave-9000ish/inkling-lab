"""Benchmark Clef-Flash (/v1/systemone) on Signal routing & Bluesky multimodal triage."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw

from .client import JevClient
from .presets import SIGNAL_ROUTER_QUESTIONS, bluesky_questions

SIGNAL_CASES: List[Tuple[str, str, str]] = [
    ("remind me to take antibiotics morning, afternoon and evening for the next 2 days", "reminder", "batch"),
    ("remind me about Mum's birthday on 4 May, 1 week before", "reminder", "birthday"),
    ("set up reminders to put the bins out every Tuesday evening", "reminder", "recurring"),
    ("remind me at 5pm to call the dentist", "reminder", "once"),
    ("list my reminders", "reminder", "list"),
    ("delete reminder 3", "reminder", "delete"),
    ("add oat milk and sourdough bread to the shopping list", "shopping", "none"),
    ("what's on my shopping list?", "shopping", "none"),
    ("post to bluesky: Testing local Clef-Flash on AMD ROCm!", "bluesky", "none"),
    ("check my bluesky notifications", "bluesky", "none"),
    ("check the front door nest camera", "camera", "none"),
    ("hey, thanks for helping with that earlier!", "other", "none"),
]

BLUESKY_TEXT_CASES: List[Tuple[str, str]] = [
    ("Just benchmarked Clef-Flash on an RX 6750 XT — single forward-pass calibrated decisions in ~60ms with zero output tokens!", "ai_ml"),
    ("Tip: in Python asyncio, always wrap blocking httpx or SDK calls in asyncio.to_thread so the event loop stays responsive.", "software_dev"),
    ("Parliament voted late last night on the new energy infrastructure bill after hours of debate.", "news_politics"),
    ("Made sourdough pizza from scratch tonight and watched the sunset from the garden.", "personal_life"),
    ("FREE 100X CRYPTO AIRDROP! Click now to claim your tokens before midnight! #crypto #giveaway", "promo_spam"),
    ("Anyone else seeing ROCm 25% faster than Vulkan on RDNA2 MoE models? Curious what --n-cpu-moe settings work best.", "ai_ml"),
]


def make_test_images() -> Tuple[Path, Path]:
    chart_path = Path("/tmp/jev_test_chart.png")
    img = Image.new("RGB", (800, 450), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 800, 90], fill=(22, 48, 88))
    draw.text((28, 22), "Local AI Benchmark - Nov 30, 2026", fill=(255, 255, 255))
    draw.text((28, 52), "RX 6750 XT • Clef-Flash • /v1/systemone", fill=(180, 215, 255))
    for i, (label, val, col) in enumerate([("Mon", 42, (66, 133, 244)), ("Tue", 68, (52, 168, 83)), ("Wed", 55, (251, 188, 5))]):
        x0 = 120 + i * 200
        y1 = 380
        draw.rectangle([x0, y1 - val * 3, x0 + 100, y1], fill=col)
        draw.text((x0 + 28, y1 - val * 3 - 22), f"{val}", fill=(30, 30, 30))
        draw.text((x0 + 32, y1 + 12), label, fill=(30, 30, 30))
    img.save(chart_path, format="PNG")

    scene_path = Path("/tmp/jev_test_scene.png")
    scene = Image.new("RGB", (640, 360), (135, 206, 235))
    sd = ImageDraw.Draw(scene)
    sd.ellipse([480, 40, 560, 120], fill=(255, 220, 60))
    sd.rectangle([0, 230, 640, 360], fill=(56, 142, 60))
    sd.polygon([(80, 230), (210, 110), (340, 230)], fill=(110, 110, 125))
    scene.save(scene_path, format="PNG")
    return chart_path, scene_path


def main() -> int:
    client = JevClient()
    models_info = client.models()
    print("MODELS:", models_info.get("data", [{}])[0].get("architecture"))

    print("\n================ SIGNAL ROUTER BENCHMARK (12 cases) ================")
    route_ok = 0
    intent_ok = 0
    latencies: List[float] = []
    for msg, exp_route, exp_intent in SIGNAL_CASES:
        res = client.decide(msg, SIGNAL_ROUTER_QUESTIONS)
        latencies.append(res.latency_ms)
        pred_route = res.pick("route")
        pred_intent = res.pick("reminder_intent")
        r_prob = res.prob("route")
        i_prob = res.prob("reminder_intent")
        complex_p = res.prob("needs_complex_parsing")
        r_hit = pred_route == exp_route
        i_hit = pred_intent == exp_intent
        route_ok += int(r_hit)
        intent_ok += int(i_hit)
        print(
            f"  [{'OK' if r_hit else 'MISS'}/{'OK' if i_hit else 'MISS'}] "
            f"{res.latency_ms:6.1f}ms | route={pred_route}({r_prob:.2f}, exp={exp_route}) "
            f"| intent={pred_intent}({i_prob:.2f}, exp={exp_intent}) "
            f"| complex={complex_p:.2f} | {msg[:52]}"
        )
    print(
        f"Summary: route={route_ok}/{len(SIGNAL_CASES)} ({100*route_ok/len(SIGNAL_CASES):.1f}%), "
        f"intent={intent_ok}/{len(SIGNAL_CASES)} ({100*intent_ok/len(SIGNAL_CASES):.1f}%), "
        f"median={statistics.median(latencies):.1f}ms, mean={statistics.mean(latencies):.1f}ms"
    )

    print("\n================ BLUESKY TEXT TRIAGE (6 cases) ================")
    topic_ok = 0
    bsky_lats: List[float] = []
    for text, exp_topic in BLUESKY_TEXT_CASES:
        res = client.decide(text, bluesky_questions(with_image=False))
        bsky_lats.append(res.latency_ms)
        topic = res.pick("topic")
        t_prob = res.prob("topic")
        worth = res.score_val("worth_reading")
        reply = res.prob("reply_worthy")
        spam = res.prob("is_spam_or_promo")
        hit = topic == exp_topic
        topic_ok += int(hit)
        print(
            f"  [{'OK' if hit else 'MISS'}] {res.latency_ms:6.1f}ms | topic={topic}({t_prob:.2f}, exp={exp_topic}) "
            f"| worth={worth:.2f}/3 | reply={reply:.2f} | spam={spam:.2f} | {text[:48]}"
        )
    print(
        f"Summary: topic={topic_ok}/{len(BLUESKY_TEXT_CASES)}, "
        f"median={statistics.median(bsky_lats):.1f}ms"
    )

    print("\n================ BLUESKY MULTIMODAL VISION (2 images) ================")
    chart_p, scene_p = make_test_images()
    try:
        for label, img_p, post in [
            ("chart+text", chart_p, "Testing local Clef-Flash on Linux!"),
            ("landscape", scene_p, "Nice sunny day out in the hills"),
        ]:
            res = client.decide(post, bluesky_questions(with_image=True), files=[img_p])
            print(
                f"  [{label}] {res.latency_ms:6.1f}ms | topic={res.pick('topic')}({res.prob('topic'):.2f}) "
                f"| img_type={res.pick('image_type')}({res.prob('image_type'):.2f}) "
                f"| has_text={res.prob('image_has_text'):.2f} | worth={res.score_val('worth_reading'):.2f}/3"
            )
    finally:
        chart_p.unlink(missing_ok=True)
        scene_p.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
