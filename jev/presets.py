"""Decision question presets for Signal bot routing and Bluesky feed triage."""

from __future__ import annotations

from typing import Any, Dict

from .client import choice, noul, score

SIGNAL_ROUTER_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "route": choice(
        "Which Signal bot subsystem should handle this incoming user message?",
        {
            "reminder": "Setting, listing, deleting, or checking reminders, alarms, birthdays, check-ins, or flowers plans",
            "shopping": "Adding, removing, or viewing items on a grocery or shopping list",
            "bluesky": "Posting, crossposting, replying, or checking notifications on Bluesky social media",
            "camera": "Checking Nest security cameras, doorbell events, or home camera snapshots",
            "other": "General chat, greeting, thanks, or anything not matching the tools above",
        },
    ),
    "reminder_intent": choice(
        "If this is a reminder-related message, which specific reminder intent does it represent?",
        {
            "once": "A single one-off reminder at a specific future time or date",
            "batch": "Multiple discrete reminders or a bounded multi-day schedule (e.g. for the next 3 days)",
            "recurring": "An open-ended repeating schedule (e.g. every Monday, daily, weekly)",
            "birthday": "Adding or tracking someone's birthday",
            "checkin": "Setting up a recurring check-in plan with someone",
            "flowers": "Setting up a recurring flowers reminder plan for someone",
            "list": "Listing or viewing active reminders or plans",
            "delete": "Deleting, cancelling, or removing an existing reminder",
            "none": "Not a reminder request",
        },
    ),
    "needs_complex_parsing": noul(
        "Does this message require an LLM to parse complex natural-language dates, recurrence, or multi-slot schedules (rather than a simple fixed command like 'list' or 'delete 2')?"
    ),
    "urgency": score(
        "How time-sensitive is this request?",
        ["low (no rush / casual)", "normal (standard)", "urgent (immediate / time-critical)"],
    ),
}

BLUESKY_TRIAGE_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "topic": choice(
        "What is the primary topic of this Bluesky post?",
        {
            "ai_ml": "Artificial intelligence, LLMs, machine learning, local models, or benchmarks",
            "software_dev": "Software engineering, programming, Linux, open source, or developer tools",
            "news_politics": "Breaking news, politics, policy, or current events",
            "personal_life": "Personal updates, photos, food, pets, hobbies, or casual conversation",
            "promo_spam": "Marketing, affiliate links, crypto/spam, or engagement bait",
        },
    ),
    "worth_reading": score(
        "How informative or interesting is this post for a technical/developer feed?",
        ["noise / low value", "mildly interesting", "solid / informative", "must-read / high signal"],
    ),
    "reply_worthy": noul(
        "Does this post ask a question, share a concrete result, or invite thoughtful technical discussion?"
    ),
    "is_spam_or_promo": noul(
        "Is this post spam, self-promotion, or low-effort engagement bait?"
    ),
}

BLUESKY_IMAGE_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "image_has_text": noul(
        "Does the attached image contain readable text, code, or chart labels that alt text should transcribe?"
    ),
    "image_type": choice(
        "What kind of image is attached?",
        {
            "chart_or_screenshot": "A chart, graph, terminal, UI screenshot, or document",
            "photo_or_scene": "A real-world photograph, landscape, person, object, or pet",
            "meme_or_art": "A meme, illustration, comic, or graphic artwork",
        },
    ),
}


def bluesky_questions(with_image: bool = False) -> Dict[str, Dict[str, Any]]:
    """Return Bluesky triage questions, adding image questions when an image is attached."""
    qs = dict(BLUESKY_TRIAGE_QUESTIONS)
    if with_image:
        qs.update(BLUESKY_IMAGE_QUESTIONS)
    return qs
