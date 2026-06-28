"""
User persona definitions for PSLM experiments.

Each persona generates conversation turns with a consistent personality style.
Used to simulate long-term interaction for studying P vector evolution.
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple
import random


@dataclass
class Persona:
    """A simulated user with consistent personality traits."""
    name: str
    description: str
    # Ground-truth personality vector (what P should converge toward)
    true_p: Tuple[float, ...]  # k-dim, [0, 1]

    # Conversation style parameters
    verbosity_mean: float = 30   # Average words per message
    verbosity_std: float = 10
    question_freq: float = 0.3    # Probability of ending with a question
    emoji_freq: float = 0.1       # Probability of using emoji
    formality: float = 0.5        # 0=casual, 1=formal

    # Topic preferences (for generating diverse conversations)
    topics: Tuple[str, ...] = (
        "technology", "science", "philosophy", "daily life",
        "work", "hobbies", "books", "movies", "travel", "food"
    )

    def sample_topic(self) -> str:
        return random.choice(self.topics)


# Five canonical personas covering diverse personality profiles
PERSONAS: Dict[str, Persona] = {
    "impatient_tech_lead": Persona(
        name="impatient_tech_lead",
        description="An impatient technical lead who wants direct, actionable answers. "
                    "Values speed and precision over politeness.",
        true_p=(0.85, 0.80, 0.10, 0.15, 0.90),  # proactive, rigorous, analytical, serious, concise
        verbosity_mean=20,
        verbosity_std=8,
        question_freq=0.5,
        emoji_freq=0.02,
        formality=0.4,
    ),
    "patient_student": Persona(
        name="patient_student",
        description="A patient, curious student who enjoys learning through conversation. "
                    "Asks many follow-up questions and appreciates thorough explanations.",
        true_p=(0.25, 0.30, 0.80, 0.40, 0.15),  # reactive, casual, warm, balanced humor, verbose
        verbosity_mean=35,
        verbosity_std=12,
        question_freq=0.6,
        emoji_freq=0.15,
        formality=0.3,
    ),
    "humorous_creative": Persona(
        name="humorous_creative",
        description="A creative professional who communicates with wit and playfulness. "
                    "Values originality and humor in responses.",
        true_p=(0.55, 0.20, 0.65, 0.90, 0.40),  # balanced, casual, warm, humorous, balanced
        verbosity_mean=40,
        verbosity_std=15,
        question_freq=0.3,
        emoji_freq=0.30,
        formality=0.2,
    ),
    "analytical_researcher": Persona(
        name="analytical_researcher",
        description="A rigorous academic researcher who values precision, evidence, "
                    "and logical structure. Skeptical of hand-waving.",
        true_p=(0.60, 0.90, 0.15, 0.10, 0.30),  # balanced-proactive, rigorous, analytical, serious, verbose
        verbosity_mean=50,
        verbosity_std=18,
        question_freq=0.4,
        emoji_freq=0.01,
        formality=0.9,
    ),
    "warm_counselor": Persona(
        name="warm_counselor",
        description="An empathetic counselor-type who prioritizes emotional connection "
                    "and supportive communication.",
        true_p=(0.30, 0.25, 0.95, 0.35, 0.50),  # reactive, casual, very warm, balanced, balanced
        verbosity_mean=45,
        verbosity_std=14,
        question_freq=0.5,
        emoji_freq=0.20,
        formality=0.5,
    ),
}


def get_persona(name: str) -> Persona:
    """Get a persona by name."""
    if name not in PERSONAS:
        raise KeyError(f"Unknown persona: {name}. Available: {list(PERSONAS.keys())}")
    return PERSONAS[name]


def list_personas() -> List[str]:
    """List all available persona names."""
    return list(PERSONAS.keys())
