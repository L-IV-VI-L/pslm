"""
Feature extraction for PSLM.

Extracts k-dim feature vectors (u for user, a for AI) from conversation turns.
Three methods: LLM-based (primary), embedding-projected (ablation), lexicon-based (ablation).
"""

import json
import re
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

# Dimension names and their lexicon keywords
DIMENSION_KEYWORDS = {
    "proactive": {
        "high": ["let's", "i will", "should we", "i suggest", "how about", "let me",
                 "i can", "why don't we", "my recommendation", "go ahead"],
        "low": ["what do you think", "up to you", "maybe", "perhaps", "i'm not sure",
                "whatever you prefer", "it depends", "i'll wait", "your call"],
    },
    "rigorous": {
        "high": ["precisely", "specifically", "according to", "evidence suggests",
                 "data shows", "formally", "strictly", "by definition", "i.e.", "e.g."],
        "low": ["roughly", "basically", "kind of", "sort of", "ish", "approximately",
                "more or less", "in a sense", "loosely", "generally"],
    },
    "warm": {
        "high": ["i understand", "that must be", "i appreciate", "i'm here for you",
                 "i hear you", "that sounds", "thank you for sharing", "i care",
                 "you're not alone", "it's okay"],
        "low": ["logically", "objectively", "the data indicates", "analysis shows",
                "let's examine", "consider the evidence", "rationally", "systematically"],
    },
    "humorous": {
        "high": ["haha", "lol", "😂", "🤣", "funny", "joke", "pun", "witty",
                 "hilarious", "tongue-in-cheek"],
        "low": ["seriously", "importantly", "critically", "grave", "solemn",
                "with due respect", "i must emphasize", "this is not a joke"],
    },
    "concise": {
        "high": [],  # Short messages = concise
        "low": ["furthermore", "additionally", "moreover", "in addition", "to elaborate",
                "let me explain", "in other words", "to put it differently"],
    },
}


@dataclass
class ExtractionResult:
    """Result of feature extraction from a message."""
    vector: np.ndarray  # k-dim, [0, 1]
    method: str
    confidence: float = 1.0


def lexicon_extract(text: str, k: int = 5) -> np.ndarray:
    """
    Extract personality features from text using keyword counting.

    For each dimension, count high-pole vs low-pole keyword occurrences.
    Normalize to [0, 1] range.

    Args:
        text: The message text (lowercased for matching)
        k: Number of dimensions (must match DIMENSION_KEYWORDS)

    Returns:
        k-dim vector in [0, 1]
    """
    text_lower = text.lower()
    dim_names = ["proactive", "rigorous", "warm", "humorous", "concise"]
    vec = np.zeros(k, dtype=np.float64)

    for i, dim in enumerate(dim_names[:k]):
        keywords = DIMENSION_KEYWORDS[dim]
        high_count = sum(1 for kw in keywords["high"] if kw in text_lower)
        low_count = sum(1 for kw in keywords["low"] if kw in text_lower)
        total = high_count + low_count

        # Special case for "concise": short messages → high conciseness
        if dim == "concise":
            word_count = len(text_lower.split())
            if word_count < 15:
                vec[i] = 0.85
            elif word_count < 30:
                vec[i] = 0.65
            elif word_count < 50:
                vec[i] = 0.45
            elif word_count < 80:
                vec[i] = 0.25
            else:
                vec[i] = 0.10
        elif total > 0:
            vec[i] = high_count / total
        else:
            vec[i] = 0.5  # Neutral when no keywords found

    return vec


def embedding_extract(text: str, k: int = 5,
                      projection_matrix: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Extract features via embedding projection (simplified).

    Uses a bag-of-words + random projection approach as a stand-in for
    full SentenceTransformer embeddings (which require heavy dependencies).

    In production, replace with sentence-transformers or OpenAI embeddings.

    Args:
        text: The message text
        k: Output dimension
        projection_matrix: (vocab_size, k) random projection matrix

    Returns:
        k-dim vector in [0, 1]
    """
    # Simplified: character n-gram based features
    # This is a stand-in; real implementation uses SentenceTransformer
    text_lower = text.lower()

    # Character n-gram features (n=2,3)
    features = []
    for n in [2, 3]:
        for i in range(len(text_lower) - n + 1):
            features.append(hash(text_lower[i:i+n]) % 1000)

    if not features:
        return np.full(k, 0.5, dtype=np.float64)

    # Simulate projection: use feature hashes to generate k-dim vector
    vec = np.zeros(k, dtype=np.float64)
    for f in features:
        vec[f % k] += 1

    # Normalize to [0, 1]
    if vec.max() > 0:
        vec = vec / vec.max()
    else:
        vec = np.full(k, 0.5, dtype=np.float64)

    return vec


# LLM extraction prompt template
EXTRACTION_PROMPT = """Rate the following message on 5 personality dimensions.
For each dimension, give a score from 1 (completely matches the first pole) to 5 (completely matches the second pole).

Dimensions:
1. Proactive (1=passive/reactive, waits for direction) ↔ Reactive (5=proactive, takes initiative)
2. Rigorous (1=casual/loose, informal) ↔ Casual (5=rigorous/precise, formal)
3. Warm (1=cold/analytical, detached) ↔ Analytical (5=warm/empathetic, connected)
4. Humorous (1=serious/sober, grave) ↔ Serious (5=humorous/playful, witty)
5. Concise (1=verbose/elaborate, detailed) ↔ Verbose (5=concise/terse, brief)

Message:
\"\"\"
{message}
\"\"\"

Return ONLY a JSON object with keys: proactive, rigorous, warm, humorous, concise.
Example: {{"proactive": 4, "rigorous": 2, "warm": 3, "humorous": 1, "concise": 3}}"""


def parse_llm_extraction(response: str, k: int = 5) -> np.ndarray:
    """
    Parse LLM extraction response into a k-dim vector.

    Args:
        response: Raw LLM response (expected to be JSON)
        k: Number of dimensions

    Returns:
        k-dim vector in [0, 1]
    """
    dim_names = ["proactive", "rigorous", "warm", "humorous", "concise"]

    # Try to extract JSON from response
    try:
        # Find JSON block
        json_match = re.search(r'\{[^}]+\}', response)
        if json_match:
            data = json.loads(json_match.group())
        else:
            data = json.loads(response)
    except (json.JSONDecodeError, AttributeError):
        # Fallback: try to find numbers
        vec = np.full(k, 0.5, dtype=np.float64)
        for i, dim in enumerate(dim_names[:k]):
            pattern = rf'"{dim}"\s*:\s*(\d)'
            match = re.search(pattern, response)
            if match:
                vec[i] = (int(match.group(1)) - 1) / 4.0  # Map 1-5 → 0-1
        return vec

    vec = np.zeros(k, dtype=np.float64)
    for i, dim in enumerate(dim_names[:k]):
        if dim in data:
            vec[i] = (float(data[dim]) - 1) / 4.0  # Map 1-5 → 0-1
        else:
            vec[i] = 0.5

    return vec
