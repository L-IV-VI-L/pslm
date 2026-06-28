"""
PSLM v2 Core: Personality Slow-Learning Modulator.

A lightweight (< 2KB) framework for lifetime-scale personality evolution
via Hebbian co-activation + prompt injection. Model-agnostic, black-box only.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


@dataclass
class PSLMConfig:
    """Configuration for PSLM v2."""
    # Core parameters
    k: int = 5                          # Number of personality dimensions
    eta_0: float = 0.01                 # Initial learning rate
    tau: float = 200.0                  # Plasticity decay time constant (turns)
    gamma: float = 0.001                # Homeostatic decay rate
    epsilon: float = 0.1                # Lateral coupling strength

    # Lateral coupling matrix (k x k, identity + small off-diagonal)
    W: Optional[np.ndarray] = None

    # Dimension names and pole labels
    dim_names: Tuple[str, ...] = (
        "proactive_reactive",
        "rigorous_casual",
        "warm_analytical",
        "humorous_serious",
        "concise_verbose",
    )
    dim_labels: Tuple[Tuple[str, str], ...] = (
        ("proactive", "reactive"),
        ("rigorous", "casual"),
        ("warm", "analytical"),
        ("humorous", "serious"),
        ("concise", "verbose"),
    )

    # Prompt templates for soft blending (per dimension, per pole)
    templates: Optional[Dict[str, Tuple[str, str]]] = None

    def __post_init__(self):
        if self.W is None:
            # Default: identity + small coupling between adjacent dims
            self.W = np.eye(self.k) + self.epsilon * _default_coupling(self.k)

        if self.templates is None:
            self.templates = _default_templates()


def _default_coupling(k: int) -> np.ndarray:
    """Create default coupling: adjacent dimensions are weakly coupled."""
    W = np.zeros((k, k))
    for i in range(k - 1):
        W[i, i + 1] = 0.5
        W[i + 1, i] = 0.5
    return W


def _default_templates() -> Dict[str, Tuple[str, str]]:
    """Default prompt templates for each dimension's two poles."""
    return {
        "proactive_reactive": (
            "You tend to take initiative, suggest actions, and lead the conversation forward.",
            "You tend to wait for input, respond thoughtfully to requests, and follow the user's lead.",
        ),
        "rigorous_casual": (
            "You are precise, detail-oriented, and thorough in your analysis and responses.",
            "You are relaxed, casual, and prioritize big-picture intuition over formal precision.",
        ),
        "warm_analytical": (
            "You are warm, empathetic, and emotionally attuned in your interactions.",
            "You are analytical, objective, and prioritize rational clarity over emotional expression.",
        ),
        "humorous_serious": (
            "You use humor, playfulness, and wit in your communication style.",
            "You maintain a serious, professional, and sober tone in your communication.",
        ),
        "concise_verbose": (
            "You are concise, terse, and get straight to the point with minimal elaboration.",
            "You are thorough, elaborate, and provide detailed explanations with rich context.",
        ),
    }


class PSLM:
    """
    Personality Slow-Learning Modulator v2.

    Maintains a k-dim personality vector P that evolves through Hebbian
    co-activation with plasticity decay, homeostatic pull, and lateral coupling.
    Modulates LLM behavior via soft-blended prompt injection.
    """

    def __init__(self, config: PSLMConfig = None):
        self.config = config or PSLMConfig()
        self.cfg = self.config

        # Personality vector: initialized at midpoint [0.5, 0.5, ...]
        self.P = np.full(self.cfg.k, 0.5, dtype=np.float64)

        # History for analysis
        self.history: List[np.ndarray] = [self.P.copy()]
        self.delta_history: List[float] = []
        self.turn: int = 0

        # Previous delta (for momentum, if needed)
        self._prev_delta: Optional[np.ndarray] = None

    @property
    def eta(self) -> float:
        """Current plasticity: decays exponentially with turns."""
        return self.cfg.eta_0 * np.exp(-self.turn / self.cfg.tau)

    def update(self, u: np.ndarray, a: np.ndarray) -> np.ndarray:
        """
        Apply one Hebbian update step.

        Args:
            u: User feature vector (k-dim, values in [0, 1])
            a: AI response feature vector (k-dim, values in [0, 1])

        Returns:
            Updated P vector.
        """
        assert u.shape == (self.cfg.k,), f"u shape {u.shape} != ({self.cfg.k},)"
        assert a.shape == (self.cfg.k,), f"a shape {a.shape} != ({self.cfg.k},)"

        # Hebbian co-activation (element-wise)
        hebbian = u * a  # (k,)

        # Homeostatic decay: pulls P toward 0.5 (neutral baseline)
        homeostatic = self.cfg.gamma * (self.P - 0.5)

        # Lateral coupling: W @ (P - 0.5) — dimensions influence each other
        lateral = self.cfg.epsilon * (self.cfg.W @ (self.P - 0.5))

        # Full update
        delta = self.eta * hebbian - homeostatic - lateral

        # Apply update and clip to [0, 1]
        self.P = np.clip(self.P + delta, 0.0, 1.0)

        # Record history
        self.history.append(self.P.copy())
        self.delta_history.append(float(np.linalg.norm(delta)))
        self._prev_delta = delta
        self.turn += 1

        return self.P

    def generate_prompt_fragment(self) -> str:
        """
        Generate system prompt fragment via soft blending.

        For each dimension i:
          fragment_i = P_i * T_i_pos + (1-P_i) * T_i_neg

        Returns a natural language paragraph describing current personality.
        """
        lines = ["Currently, your interaction style is:"]
        for i in range(self.cfg.k):
            name = self.cfg.dim_names[i]
            t_pos, t_neg = self.cfg.templates[name]
            p_i = self.P[i]

            # Soft blending: linear interpolation between the two pole descriptions
            # When P_i = 1.0 → fully positive pole; P_i = 0.0 → fully negative pole
            # The blending weight determines the "strength" adverb
            strength = abs(p_i - 0.5) * 2  # 0 (neutral) to 1 (extreme)

            if p_i > 0.55:
                adverb = _strength_adverb(strength, positive=True)
                line = f"- {adverb} {t_pos}"
            elif p_i < 0.45:
                adverb = _strength_adverb(strength, positive=False)
                line = f"- {adverb} {t_neg}"
            else:
                # Near neutral: mention both tendencies mildly
                line = f"- You balance between: {t_pos[:40]}... and {t_neg[:40]}..."

            lines.append(line)

        return "\n".join(lines)

    def get_system_prompt(self, base_prompt: str = "") -> str:
        """Get full system prompt with personality fragment appended."""
        fragment = self.generate_prompt_fragment()
        if base_prompt:
            return f"{base_prompt}\n\n{fragment}"
        return fragment

    def convergence_epoch(self, delta: float = 0.001, consecutive: int = 50) -> int:
        """Find the turn where P converged (|ΔP| < delta for `consecutive` turns)."""
        run = 0
        for t, d in enumerate(self.delta_history):
            if d < delta:
                run += 1
                if run >= consecutive:
                    return t - consecutive + 1
            else:
                run = 0
        return -1  # Not converged

    def reset(self):
        """Reset P to initial state (for repeatability experiments)."""
        self.P = np.full(self.cfg.k, 0.5, dtype=np.float64)
        self.history = [self.P.copy()]
        self.delta_history = []
        self.turn = 0
        self._prev_delta = None

    def get_history_matrix(self) -> np.ndarray:
        """Return history as (T+1, k) matrix."""
        return np.array(self.history)

    def __repr__(self) -> str:
        labels = [f"{l[0][:3]}/{l[1][:3]}" for l in self.cfg.dim_labels]
        p_str = ", ".join(f"{lab}={self.P[i]:.3f}" for i, lab in enumerate(labels))
        return f"PSLM(t={self.turn}, η={self.eta:.4f}, P=[{p_str}])"


def _strength_adverb(strength: float, positive: bool = True) -> str:
    """Map strength [0, 1] to a natural language adverb."""
    if strength < 0.2:
        return "Slightly," if positive else "Barely,"
    elif strength < 0.4:
        return "Somewhat,"
    elif strength < 0.6:
        return "Moderately,"
    elif strength < 0.8:
        return "Strongly,"
    else:
        return "Very strongly,"
