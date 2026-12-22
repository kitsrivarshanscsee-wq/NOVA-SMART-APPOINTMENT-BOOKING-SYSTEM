"""Synthetic dataset generators for NOVA's intent classifier and slot suitability model.

All generated datasets are purely synthetic and intended for educational demonstration.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

import config

SERVICES_SYNTHETIC: tuple[str, ...] = (
    "consultation",
    "checkup",
    "check-up",
    "follow-up",
    "followup",
    "appointment",
)

DATES_SYNTHETIC: tuple[str, ...] = (
    "today",
    "tomorrow",
    "next Monday",
    "next Tuesday",
    "Wednesday",
    "Thursday",
    "next Friday",
    "2026-12-21",
    "2026-12-24",
    "2026-12-28",
)

TIMES_SYNTHETIC: tuple[str, ...] = (
    "9am",
    "9:30 am",
    "10:00",
    "11am",
    "1:30 pm",
    "2pm",
    "3pm",
    "3:30 pm",
    "15:00",
    "16:00",
)

# >= 40 varied templates per intent
INTENT_TEMPLATES: dict[str, list[str]] = {
    "book": [
        "Book a {service} {date} at {time}",
        "I want to book a {service} on {date} at {time}",
        "Schedule a {service} for {date} around {time}",
        "Can I reserve a {service} {date} at {time}?",
        "Please book me a {service} {date} {time}",
        "Set up a {service} on {date} at {time}",
        "I need to make an appointment for a {service} {date}",
        "Book {service} {date} at {time}",
        "Reserve a slot for a {service} {date}",
        "I'd like to schedule a {service} at {time}",
        "Help me book a {service} {date}",
        "Can we arrange a {service} for {date} at {time}?",
        "Put me down for a {service} {date} at {time}",
        "Lock in a {service} slot at {time} {date}",
        "Book me in for {date} at {time}",
        "I would like an appointment {date} at {time}",
        "Sign me up for a {service} on {date}",
        "Create a booking for {service} at {time}",
        "Arrange a {service} {date} morning",
        "Need a {service} booked for {date}",
        "Can I get a {service} on {date} at {time}?",
        "Schedule me for {time} {date}",
        "Please reserve {time} on {date} for a {service}",
        "I want an appointment for a {service}",
        "Book an appointment {date}",
        "Confirm a {service} slot for {date} at {time}",
        "Hold a {service} slot {date} at {time}",
        "Take a booking for {service} on {date}",
        "Make a {service} reservation at {time}",
        "Want to schedule a visit {date} at {time}",
        "New {service} booking for {date} at {time}",
        "Requesting a {service} on {date} at {time}",
        "Fix a {service} for me {date} at {time}",
        "Add a {service} booking {date}",
        "Let me book a {service} at {time}",
        "Pick {time} on {date} for my {service}",
        "Book my next {service} for {date}",
        "I'd love to book a {service} {date} at {time}",
        "Schedule a quick {service} {date}",
        "Grab the {time} slot {date} for a {service}",
        "Plan a {service} for {date} at {time}",
        "Need to schedule a {service} soon",
    ],
    "cancel": [
        "Cancel my {service} on {date}",
        "I need to cancel my appointment for {date}",
        "Please cancel my booking at {time}",
        "Remove my {service} scheduled for {date}",
        "Can I cancel my {service}?",
        "Call off my appointment {date} at {time}",
        "I won't make it {date}, please cancel",
        "Delete my {service} booking on {date}",
        "Abort my {service} reservation",
        "Cancel the {time} appointment on {date}",
        "Drop my upcoming {service}",
        "Take me off the schedule for {date}",
        "I want to cancel an appointment",
        "Please remove my booking for {date} at {time}",
        "Cancel my slot at {time}",
        "Unbook my {service} on {date}",
        "Stop my scheduled {service}",
        "Cancel appointment",
        "I have to cancel my {service} {date}",
        "Withdraw my booking for {date}",
        "Can you cancel my {date} slot?",
        "No longer need my {service} on {date}",
        "Cancel the reservation I made for {time}",
        "Please void my {service} booking",
        "I must cancel {date} at {time}",
        "Release my {time} slot on {date}",
        "Free up my {service} slot on {date}",
        "Cancel my visit scheduled {date}",
        "Can you remove my {service} appointment?",
        "I'd like to cancel my booking",
        "Cancel my {service} immediately",
        "Opt out of my {date} appointment",
        "Scratch my {service} for {date}",
        "Cancel my booking at {time} {date}",
        "Help me cancel an existing appointment",
        "Turn off my reservation for {date}",
        "Revoke my {service} on {date}",
        "I cannot attend my {service} at {time}, cancel it",
        "Cancel whatever I booked for {date}",
        "Please cancel my upcoming visit",
        "Cancel my {service} reservation {date}",
        "Never mind my booking {date}, cancel it",
    ],
    "check_availability": [
        "What slots are available {date}?",
        "Check availability for a {service} on {date}",
        "Do you have any openings {date} at {time}?",
        "Show me free times on {date}",
        "When is the next open slot for a {service}?",
        "Is {time} open on {date}?",
        "Are there available appointments {date}?",
        "What times can I book a {service} {date}?",
        "List open slots for {date}",
        "Is anyone free at {time} {date}?",
        "Any openings for a {service} {date}?",
        "Check open hours on {date}",
        "Can you check if {time} {date} is free?",
        "Which slots are left {date}?",
        "Show available {service} times for {date}",
        "Do you have space {date}?",
        "Look up free slots for {date}",
        "Find available times for a {service}",
        "What is open on {date}?",
        "See availability for {date} at {time}",
        "Tell me when a {service} is available",
        "Are there any free slots at {time}?",
        "Check schedule openings for {date}",
        "Do you have an opening for a {service}?",
        "How busy is {date}?",
        "Show remaining slots for {date}",
        "When can I come in for a {service}?",
        "Check if {date} has morning slots",
        "Any afternoon availability {date}?",
        "Is {date} fully booked?",
        "Check whether {time} is available {date}",
        "Available slots for {service} {date}",
        "What openings do you have this week?",
        "Find a free {service} slot on {date}",
        "Could you list open appointments {date}?",
        "See if {date} at {time} is open",
        "Any slots left for a {service}?",
        "Search open times on {date}",
        "What hours are free on {date}?",
        "Do you have room on {date} for a {service}?",
        "Show me open {service} slots",
        "Check open times for {date}",
    ],
    "view_appointments": [
        "Show my appointments",
        "View my upcoming bookings",
        "What appointments do I have?",
        "List my scheduled visits",
        "Check my existing bookings",
        "When is my next {service}?",
        "Display my appointment history",
        "Show my past and upcoming appointments",
        "Do I have an appointment on {date}?",
        "Am I booked for {date}?",
        "Pull up my current reservations",
        "Review my booked slots",
        "What did I book for {date}?",
        "Show my schedule",
        "Tell me my upcoming {service} time",
        "List all my appointments",
        "Check what I have booked",
        "Show me my {service} bookings",
        "See my dashboard appointments",
        "Look up my reservation for {date}",
        "Which appointments are active for me?",
        "Remind me when my appointment is",
        "Check my booked {service} on {date}",
        "Get my appointment list",
        "Verify if I have a booking at {time}",
        "Show my confirmed bookings",
        "What time is my {service} {date}?",
        "Do I have any bookings this week?",
        "Inspect my current appointments",
        "Open my appointment summary",
        "Show appointments under my account",
        "Print my upcoming bookings",
        "Check my booking status",
        "When was my last {service}?",
        "Find my {service} reservation",
        "Have I booked anything for {date}?",
        "Display all my bookings",
        "Where can I see my appointments?",
        "Show my active bookings",
        "List my cancelled and booked visits",
        "Check my personal calendar here",
        "Let me see my appointments",
    ],
    "greeting": [
        "Hello",
        "Hi there",
        "Hey NOVA",
        "Good morning",
        "Good afternoon",
        "Good evening",
        "Hi, how are you?",
        "Hello assistant",
        "Hey there!",
        "Greetings",
        "Yo NOVA",
        "Morning!",
        "Afternoon!",
        "Hi, nice to meet you",
        "Hello, can you help me?",
        "Hey, are you there?",
        "Hiya",
        "Howdy",
        "Good day",
        "Hello, I just signed in",
        "Hey, what's up?",
        "Hi NOVA, good morning",
        "Greetings NOVA",
        "Welcome back",
        "Hi there, assistant",
        "Hello there!",
        "Hey, good afternoon",
        "Hi, testing the chat",
        "Hello, anyone home?",
        "Nice to see you NOVA",
        "Hey friend",
        "Good morning assistant",
        "Hi! Hope you are well",
        "Hola",
        "Heya",
        "Hello, starting a chat",
        "Hi, I need a hand",
        "Good evening NOVA",
        "Hey there, ready to start",
        "Hi, just saying hello",
        "Hello, pleased to meet you",
        "Hey, how is it going?",
    ],
    "other": [
        "What is the weather like today?",
        "Tell me a joke",
        "Who built this app?",
        "How much does a parking ticket cost?",
        "Reset my router",
        "What is the capital of France?",
        "Can you prescribe medication?",
        "Write a poem about clouds",
        "Give me stock market advice",
        "How do I cook pasta?",
        "What services do you offer?",
        "Where is your office address?",
        "What are your business hours?",
        "How long is a {service}?",
        "Can I speak to a human?",
        "Do you accept insurance?",
        "Translate hello to Spanish",
        "Solve 2 plus 2",
        "Why is the sky blue?",
        "Recommend a good book",
        "What is NOVA?",
        "How does password hashing work?",
        "Tell me about your privacy policy",
        "Who is the administrator?",
        "How do I change my password?",
        "Explain random forests",
        "What is TF-IDF?",
        "Play some music",
        "Order a pizza for me",
        "Book a flight to London",
        "Send an email to my boss",
        "What movies are playing tonight?",
        "Give me a medical diagnosis",
        "Help with my taxes",
        "Check my bank balance",
        "Who won the game yesterday?",
        "Define artificial intelligence",
        "Random gibberish qwerty asdf",
        "I forgot my umbrella",
        "Can you drive me there?",
        "Tell me a fun fact",
        "Thank you, goodbye!",
    ],
}


def generate_intent_dataset(
    samples_per_template: int = 3,
    seed: int = config.RANDOM_SEED,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Generate a synthetic labeled dataset for NLP intent classification and save to CSV."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []

    for intent, templates in INTENT_TEMPLATES.items():
        if len(templates) < 40:
            raise ValueError(f"Intent '{intent}' must have at least 40 templates.")
        for template in templates:
            has_placeholders = any(
                token in template for token in ("{service}", "{date}", "{time}")
            )
            repeats = samples_per_template if has_placeholders else 2
            for _ in range(repeats):
                text = template.format(
                    service=rng.choice(SERVICES_SYNTHETIC),
                    date=rng.choice(DATES_SYNTHETIC),
                    time=rng.choice(TIMES_SYNTHETIC),
                )
                rows.append({"text": text, "intent": intent})

    df = pd.DataFrame(rows).drop_duplicates(subset=["text", "intent"]).reset_index(drop=True)
    target_path = output_path or config.INTENT_DATASET_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_path, index=False)
    return df


def generate_slot_dataset(
    n_samples: int = 2400,
    seed: int = config.RANDOM_SEED,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Generate a synthetic slot-suitability dataset using a documented rule with noise.

    Documented synthetic rule for `suitable` (0 or 1):
    - Mid-morning (10:00-11:30) or early afternoon (14:00-15:30): +2.0; late day (>=16:00): -1.2.
    - Mid-week (Tue/Wed/Thu): +0.8; Friday afternoon (>=15:00): -1.0.
    - Adjacent to an existing booking (`is_adjacent == 1`): +1.5.
    - Moderate daily load (`existing_bookings_day <= 5`): +1.0; crowded (`>= 9`): -1.5.
    - Lead time 1-14 days: +0.8; same-day (`days_until == 0`): -0.6.
    - Longer services (`>= 45 min`) at or before 14:00: +0.6.
    - Add Gaussian noise N(0, 0.8); suitable = 1 if noisy_score >= 2.0 else 0.
    """
    rng = np.random.default_rng(seed)

    hours = np.arange(9.0, 17.0, 0.5)
    hour_of_day = rng.choice(hours, size=n_samples)
    day_of_week = rng.integers(0, 5, size=n_samples)
    service_duration = rng.choice([20, 30, 45], size=n_samples)
    existing_bookings_day = rng.integers(0, 13, size=n_samples)
    days_until = rng.integers(0, 31, size=n_samples)
    is_adjacent = rng.binomial(1, 0.35, size=n_samples)

    score = np.zeros(n_samples, dtype=float)
    score += np.where(
        ((hour_of_day >= 10.0) & (hour_of_day <= 11.5))
        | ((hour_of_day >= 14.0) & (hour_of_day <= 15.5)),
        2.0,
        0.0,
    )
    score += np.where(hour_of_day >= 16.0, -1.2, 0.0)
    score += np.where((day_of_week >= 1) & (day_of_week <= 3), 0.8, 0.0)
    score += np.where((day_of_week == 4) & (hour_of_day >= 15.0), -1.0, 0.0)
    score += np.where(is_adjacent == 1, 1.5, 0.0)
    score += np.where(existing_bookings_day <= 5, 1.0, 0.0)
    score += np.where(existing_bookings_day >= 9, -1.5, 0.0)
    score += np.where((days_until >= 1) & (days_until <= 14), 0.8, 0.0)
    score += np.where(days_until == 0, -0.6, 0.0)
    score += np.where((service_duration >= 45) & (hour_of_day <= 14.0), 0.6, 0.0)

    noisy_score = score + rng.normal(0.0, 0.8, size=n_samples)
    suitable = (noisy_score >= 2.0).astype(int)

    df = pd.DataFrame(
        {
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "service_duration": service_duration,
            "existing_bookings_day": existing_bookings_day,
            "days_until": days_until,
            "is_adjacent": is_adjacent,
            "suitable": suitable,
        }
    )

    target_path = output_path or config.SLOT_DATASET_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_path, index=False)
    return df
