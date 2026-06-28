"""
Conversation simulation for PSLM experiments.

Generates synthetic conversation turns based on persona characteristics
and current PSLM state. Used for rapid prototyping of Hebbian dynamics.
"""

import numpy as np
from typing import Tuple
from .personas import Persona
from .core import PSLM


def simulate_turn(pslm: PSLM, persona: Persona,
                  noise_std: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate one conversation turn.

    Models the interaction as:
    - User features u_i drawn from persona.true_p with Gaussian noise
    - AI response features a_i drawn from current PSLM.P with noise
    - Both clipped to [0, 1]

    This captures the core Hebbian dynamics: when the user's personality (u)
    and AI's personality (P ≈ a) co-activate on dimension i, P_i increases.

    Args:
        pslm: Current PSLM state
        persona: User persona definition
        noise_std: Standard deviation of Gaussian noise added to features

    Returns:
        (u, a) tuple of k-dim vectors in [0, 1]
    """
    k = pslm.cfg.k
    true_p = np.array(persona.true_p, dtype=np.float64)

    # User features: persona's true personality + noise
    u = true_p + np.random.normal(0, noise_std, k)
    u = np.clip(u, 0.0, 1.0)

    # AI response features: current P + noise
    # (The AI's personality influences its response style)
    a = pslm.P + np.random.normal(0, noise_std, k)
    a = np.clip(a, 0.0, 1.0)

    return u, a


def simulate_conversation(pslm: PSLM, persona: Persona,
                          num_turns: int = 500,
                          noise_std: float = 0.15,
                          verbose: bool = False) -> PSLM:
    """
    Run a full simulated conversation between a PSLM instance and a user persona.

    Args:
        pslm: PSLM instance (modified in-place)
        persona: User persona
        num_turns: Number of conversation turns
        noise_std: Noise level in feature extraction
        verbose: Print progress every 50 turns

    Returns:
        The same PSLM instance (now with history populated)
    """
    for t in range(num_turns):
        u, a = simulate_turn(pslm, persona, noise_std)
        pslm.update(u, a)

        if verbose and (t + 1) % 100 == 0:
            print(f"  Turn {t+1}/{num_turns}: P={pslm.P}, η={pslm.eta:.4f}")

    return pslm


def run_user_switch(pslm: PSLM, persona_a: Persona, persona_b: Persona,
                    train_turns: int = 300, switch_turns: int = 200,
                    noise_std: float = 0.15) -> dict:
    """
    Run a user-switch experiment (RQ3).

    1. Train on Persona A for train_turns
    2. Switch to Persona B for switch_turns
    3. Measure how quickly P moves from P*_A toward P*_B

    Returns:
        Dict with pre_switch_P, post_switch_trajectory, switch_cost, etc.
    """
    # Phase 1: Train on Persona A
    simulate_conversation(pslm, persona_a, train_turns, noise_std)
    P_pre_switch = pslm.P.copy()

    # Phase 2: Switch to Persona B
    switch_history = []
    for t in range(switch_turns):
        u, a = simulate_turn(pslm, persona_b, noise_std)
        pslm.update(u, a)
        switch_history.append(pslm.P.copy())

    switch_history = np.array(switch_history)

    # Calculate switch cost
    P_target_a = np.array(persona_a.true_p, dtype=np.float64)
    P_target_b = np.array(persona_b.true_p, dtype=np.float64)
    midpoint = (P_target_a + P_target_b) / 2

    # Find first turn where P crosses the midpoint toward B
    dist_to_a = np.linalg.norm(switch_history - P_target_a, axis=1)
    dist_to_b = np.linalg.norm(switch_history - P_target_b, axis=1)
    crossover = np.argmax(dist_to_b < dist_to_a)
    if dist_to_b[0] < dist_to_a[0]:
        crossover = 0

    return {
        "P_pre_switch": P_pre_switch.tolist(),
        "P_final": pslm.P.tolist(),
        "switch_trajectory": switch_history.tolist(),
        "crossover_turn": int(crossover),
        "final_dist_to_a": float(dist_to_a[-1]),
        "final_dist_to_b": float(dist_to_b[-1]),
    }
