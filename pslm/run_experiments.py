"""
Experiment runner for PSLM v2.

Executes experiments E0-E6 as specified in refine-logs/EXPERIMENT_PLAN.md.
Uses simulation mode for rapid testing of Hebbian dynamics.
"""

import json
import time
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict

from .core import PSLM, PSLMConfig
from .personas import PERSONAS, Persona, get_persona
from .simulate import simulate_conversation, run_user_switch


@dataclass
class ExperimentResult:
    """Container for experiment results."""
    experiment_id: str
    status: str  # "success", "failed", "pending"
    started_at: str
    completed_at: str
    metrics: Dict
    raw_data: Optional[Dict] = None
    notes: str = ""


class ExperimentRunner:
    """Runs PSLM experiments and collects results."""

    def __init__(self, output_dir: str = "experiments/pslm/results",
                 seed: int = 42):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.RandomState(seed)
        np.random.seed(seed)
        self.results: Dict[str, ExperimentResult] = {}

        # Default config
        self.config = PSLMConfig()
        self.persona_names = list(PERSONAS.keys())

    def _now(self) -> str:
        return datetime.now().isoformat()

    def _save_result(self, result: ExperimentResult):
        self.results[result.experiment_id] = result
        path = self.output_dir / f"{result.experiment_id}.json"
        with open(path, 'w') as f:
            json.dump(asdict(result), f, indent=2)

    # ─── E0: Feature Extraction Validation ───
    def run_e0_feature_validation(self) -> ExperimentResult:
        """Validate that simulated feature extraction produces reasonable vectors."""
        eid = "E0_feature_validation"
        started = self._now()

        persona = get_persona("impatient_tech_lead")
        pslm = PSLM(self.config)

        # Generate 100 turns and check that u vectors are close to persona.true_p
        u_vectors = []
        a_vectors = []
        for _ in range(100):
            from .simulate import simulate_turn
            u, a = simulate_turn(pslm, persona, noise_std=0.15)
            u_vectors.append(u)
            a_vectors.append(a)

        u_mean = np.mean(u_vectors, axis=0)
        u_std = np.std(u_vectors, axis=0)
        true_p = np.array(persona.true_p)

        # Pearson r between u_mean and true_p
        r = np.corrcoef(u_mean, true_p)[0, 1]

        # Mean absolute error
        mae = np.mean(np.abs(u_mean - true_p))

        metrics = {
            "num_samples": 100,
            "u_mean": u_mean.tolist(),
            "true_p": true_p.tolist(),
            "pearson_r": float(r),
            "mae": float(mae),
            "u_std_per_dim": u_std.tolist(),
        }

        result = ExperimentResult(
            experiment_id=eid,
            status="success" if r > 0.7 and mae < 0.2 else "marginal",
            started_at=started,
            completed_at=self._now(),
            metrics=metrics,
            notes=f"Feature extraction simulation: r={r:.3f}, mae={mae:.3f}"
        )
        self._save_result(result)
        return result

    # ─── E1: Single-User Convergence ───
    def run_e1_convergence(self, num_turns: int = 500) -> ExperimentResult:
        """Test whether P converges to persona-specific attractors (RQ1)."""
        eid = "E1_convergence"
        started = self._now()

        convergence_data = {}
        for name in self.persona_names:
            persona = get_persona(name)
            pslm = PSLM(self.config)
            simulate_conversation(pslm, persona, num_turns, noise_std=0.15)

            conv_epoch = pslm.convergence_epoch(delta=0.001, consecutive=50)
            history = pslm.get_history_matrix()

            convergence_data[name] = {
                "final_P": pslm.P.tolist(),
                "true_p": list(persona.true_p),
                "convergence_epoch": conv_epoch,
                "final_eta": float(pslm.eta),
                "trajectory": history.tolist(),
                "delta_history": pslm.delta_history,
            }

        # Pairwise cosine distances between final P vectors
        final_Ps = {name: np.array(d["final_P"]) for name, d in convergence_data.items()}
        pairwise_distances = {}
        names = list(final_Ps.keys())
        for i, n1 in enumerate(names):
            for j, n2 in enumerate(names):
                if i < j:
                    cos_sim = np.dot(final_Ps[n1], final_Ps[n2]) / (
                        np.linalg.norm(final_Ps[n1]) * np.linalg.norm(final_Ps[n2]) + 1e-8
                    )
                    pairwise_distances[f"{n1}_vs_{n2}"] = float(1 - cos_sim)

        mean_pairwise_dist = np.mean(list(pairwise_distances.values()))

        # Convergence check
        all_converged = all(
            d["convergence_epoch"] >= 0 and d["convergence_epoch"] < num_turns
            for d in convergence_data.values()
        )

        metrics = {
            "num_personas": len(names),
            "num_turns": num_turns,
            "all_converged": all_converged,
            "mean_pairwise_cosine_distance": float(mean_pairwise_dist),
            "pairwise_distances": pairwise_distances,
            "per_persona": convergence_data,
        }

        result = ExperimentResult(
            experiment_id=eid,
            status="success" if all_converged and mean_pairwise_dist > 0.1 else "marginal",
            started_at=started,
            completed_at=self._now(),
            metrics=metrics,
            notes=f"Convergence: all_converged={all_converged}, mean_dist={mean_pairwise_dist:.3f}"
        )
        self._save_result(result)
        return result

    # ─── E2: Critical Period Test ───
    def run_e2_critical_period(self, num_turns: int = 500) -> ExperimentResult:
        """Test whether plasticity decay creates a critical period (RQ2)."""
        eid = "E2_critical_period"
        started = self._now()

        schedules = {
            "exponential": {"eta_0": 0.01, "tau": 200.0},
            "constant": {"eta_0": 0.01, "tau": 1e10},   # Effectively constant
            "step_decay": {"eta_0": 0.01, "tau": 200.0},  # Will override
        }

        schedule_data = {}
        for schedule_name, params in schedules.items():
            cfg = PSLMConfig(**params)
            persona_data = {}

            for persona_name in self.persona_names:
                persona = get_persona(persona_name)
                pslm = PSLM(cfg)

                # Override eta for step decay
                if schedule_name == "step_decay":
                    original_eta_prop = pslm.eta
                    # Simulate step decay by overriding eta property behavior
                    # We'll manually adjust learning rate every 100 turns
                    for t in range(num_turns):
                        if t > 0 and t % 100 == 0:
                            pslm.cfg.eta_0 *= 0.5
                        from .simulate import simulate_turn
                        u, a = simulate_turn(pslm, persona, noise_std=0.15)
                        pslm.update(u, a)
                else:
                    simulate_conversation(pslm, persona, num_turns, noise_std=0.15)

                conv_epoch = pslm.convergence_epoch(delta=0.001, consecutive=50)
                persona_data[persona_name] = {
                    "convergence_epoch": conv_epoch,
                    "final_P": pslm.P.tolist(),
                    "trajectory": pslm.get_history_matrix().tolist(),
                }

            # Average convergence speed across personas
            conv_epochs = [d["convergence_epoch"] for d in persona_data.values()
                          if d["convergence_epoch"] > 0]
            avg_conv = np.mean(conv_epochs) if conv_epochs else num_turns

            schedule_data[schedule_name] = {
                "avg_convergence_epoch": float(avg_conv),
                "per_persona": persona_data,
            }

        # Compare
        exp_conv = schedule_data["exponential"]["avg_convergence_epoch"]
        const_conv = schedule_data["constant"]["avg_convergence_epoch"]

        metrics = {
            "num_turns": num_turns,
            "exponential_avg_conv": exp_conv,
            "constant_avg_conv": const_conv,
            "exponential_wins": exp_conv < const_conv,
            "per_schedule": schedule_data,
        }

        result = ExperimentResult(
            experiment_id=eid,
            status="success" if exp_conv < const_conv else "marginal",
            started_at=started,
            completed_at=self._now(),
            metrics=metrics,
            notes=f"Critical period: exp_conv={exp_conv:.0f}, const_conv={const_conv:.0f}"
        )
        self._save_result(result)
        return result

    # ─── E3: User Switch / Personality Inertia ───
    def run_e3_user_switch(self) -> ExperimentResult:
        """Test personality inertia when switching users (RQ3)."""
        eid = "E3_user_switch"
        started = self._now()

        # Switch from tech_lead (extreme) to patient_student (opposite)
        persona_a = get_persona("impatient_tech_lead")
        persona_b = get_persona("patient_student")

        switch_data = {}
        for train_turns in [50, 100, 200, 300]:
            pslm = PSLM(self.config)
            result = run_user_switch(
                pslm, persona_a, persona_b,
                train_turns=train_turns, switch_turns=200,
                noise_std=0.15
            )
            switch_data[f"train_{train_turns}"] = {
                "crossover_turn": result["crossover_turn"],
                "final_dist_to_a": result["final_dist_to_a"],
                "final_dist_to_b": result["final_dist_to_b"],
                "P_pre_switch": result["P_pre_switch"],
                "P_final": result["P_final"],
            }

        # Check monotonicity: more training → slower crossover
        crossovers = [switch_data[f"train_{t}"]["crossover_turn"]
                      for t in [50, 100, 200, 300]]
        increasing = all(crossovers[i] <= crossovers[i+1]
                        for i in range(len(crossovers)-1))

        metrics = {
            "persona_a": persona_a.name,
            "persona_b": persona_b.name,
            "crossover_turns": {f"train_{t}": switch_data[f"train_{t}"]["crossover_turn"]
                               for t in [50, 100, 200, 300]},
            "inertia_observed": increasing,
            "per_duration": switch_data,
        }

        result = ExperimentResult(
            experiment_id=eid,
            status="success" if increasing else "marginal",
            started_at=started,
            completed_at=self._now(),
            metrics=metrics,
            notes=f"User switch: crossover_increasing={increasing}"
        )
        self._save_result(result)
        return result

    # ─── E4: Trajectory Repeatability ───
    def run_e4_repeatability(self, num_runs: int = 5,
                             num_turns: int = 500) -> ExperimentResult:
        """Test whether P trajectories are repeatable (RQ4)."""
        eid = "E4_repeatability"
        started = self._now()

        repeatability_data = {}
        for persona_name in self.persona_names:
            persona = get_persona(persona_name)
            trajectories = []
            final_Ps = []

            for run in range(num_runs):
                pslm = PSLM(self.config)
                simulate_conversation(pslm, persona, num_turns, noise_std=0.15)
                trajectories.append(pslm.get_history_matrix())
                final_Ps.append(pslm.P.copy())

            # Compute pairwise DTW (approximated as mean L2 distance between trajectories)
            pairwise_dtw = []
            for i in range(num_runs):
                for j in range(i+1, num_runs):
                    # Simplified DTW: mean frame-by-frame L2 distance
                    dtw_approx = np.mean(np.linalg.norm(
                        trajectories[i] - trajectories[j], axis=1
                    ))
                    pairwise_dtw.append(dtw_approx)

            mean_dtw = np.mean(pairwise_dtw) if pairwise_dtw else 0

            # Variance of final P across runs
            final_P_variance = np.var(np.array(final_Ps), axis=0).mean()

            repeatability_data[persona_name] = {
                "mean_pairwise_dtw": float(mean_dtw),
                "final_P_variance": float(final_P_variance),
                "final_Ps": [p.tolist() for p in final_Ps],
            }

        avg_dtw = np.mean([d["mean_pairwise_dtw"]
                          for d in repeatability_data.values()])

        metrics = {
            "num_runs_per_persona": num_runs,
            "num_turns": num_turns,
            "average_dtw": float(avg_dtw),
            "repeatable": bool(avg_dtw < 0.3),
            "per_persona": repeatability_data,
        }

        result = ExperimentResult(
            experiment_id=eid,
            status="success" if avg_dtw < 0.3 else "marginal",
            started_at=started,
            completed_at=self._now(),
            metrics=metrics,
            notes=f"Repeatability: avg_DTW={avg_dtw:.4f}"
        )
        self._save_result(result)
        return result

    # ─── E5: Baseline Comparison ───
    def run_e5_baselines(self, num_turns: int = 500) -> ExperimentResult:
        """Compare PSLM against baselines (RQ6)."""
        eid = "E5_baselines"
        started = self._now()

        baseline_data = {}
        for persona_name in self.persona_names:
            persona = get_persona(persona_name)
            true_p = np.array(persona.true_p)

            # PSLM
            pslm = PSLM(self.config)
            simulate_conversation(pslm, persona, num_turns, noise_std=0.15)
            pslm_final_dist = np.linalg.norm(pslm.P - true_p)

            # Moving Average baseline
            P_ma = np.full(self.config.k, 0.5, dtype=np.float64)
            alpha = 0.05
            ma_history = [P_ma.copy()]
            for t in range(num_turns):
                from .simulate import simulate_turn
                u, _ = simulate_turn(pslm, persona, noise_std=0.15)
                P_ma = alpha * u + (1 - alpha) * P_ma
                ma_history.append(P_ma.copy())
            ma_final_dist = np.linalg.norm(P_ma - true_p)

            # Fixed Profile baseline (no adaptation)
            fixed_dist = np.linalg.norm(np.full(self.config.k, 0.5) - true_p)

            baseline_data[persona_name] = {
                "pslm_final_dist": float(pslm_final_dist),
                "moving_avg_final_dist": float(ma_final_dist),
                "fixed_profile_dist": float(fixed_dist),
                "pslm_wins": bool(pslm_final_dist < ma_final_dist),
            }

        pslm_mean = np.mean([d["pslm_final_dist"] for d in baseline_data.values()])
        ma_mean = np.mean([d["moving_avg_final_dist"] for d in baseline_data.values()])
        fixed_mean = np.mean([d["fixed_profile_dist"] for d in baseline_data.values()])
        pslm_wins_count = sum(1 for d in baseline_data.values() if d["pslm_wins"])

        metrics = {
            "pslm_mean_final_dist": float(pslm_mean),
            "moving_avg_mean_final_dist": float(ma_mean),
            "fixed_profile_dist": float(fixed_mean),
            "pslm_wins_vs_ma": pslm_wins_count,
            "num_personas": len(self.persona_names),
            "per_persona": baseline_data,
        }

        result = ExperimentResult(
            experiment_id=eid,
            status="success" if pslm_mean < ma_mean else "marginal",
            started_at=started,
            completed_at=self._now(),
            metrics=metrics,
            notes=f"Baselines: PSLM={pslm_mean:.4f}, MA={ma_mean:.4f}, Fixed={fixed_mean:.4f}"
        )
        self._save_result(result)
        return result

    # ─── E6: Ablations ───
    def run_e6_ablations(self, num_turns: int = 300) -> ExperimentResult:
        """Ablation study on key hyperparameters."""
        eid = "E6_ablations"
        started = self._now()

        persona = get_persona("impatient_tech_lead")
        true_p = np.array(persona.true_p)

        ablation_results = {}

        # Ablate gamma (homeostatic decay)
        for gamma in [0.0, 0.001, 0.01, 0.1]:
            cfg = PSLMConfig(gamma=gamma)
            pslm = PSLM(cfg)
            simulate_conversation(pslm, persona, num_turns, noise_std=0.15)
            ablation_results[f"gamma_{gamma}"] = {
                "final_P": pslm.P.tolist(),
                "dist_to_true": float(np.linalg.norm(pslm.P - true_p)),
                "converged": pslm.convergence_epoch(delta=0.001, consecutive=50) >= 0,
            }

        # Ablate epsilon (lateral coupling)
        for eps in [0.0, 0.05, 0.1, 0.2]:
            cfg = PSLMConfig(epsilon=eps, gamma=0.001)
            pslm = PSLM(cfg)
            simulate_conversation(pslm, persona, num_turns, noise_std=0.15)
            ablation_results[f"epsilon_{eps}"] = {
                "final_P": pslm.P.tolist(),
                "dist_to_true": float(np.linalg.norm(pslm.P - true_p)),
                "converged": pslm.convergence_epoch(delta=0.001, consecutive=50) >= 0,
            }

        # Ablate k (vector dimensionality)
        for k in [3, 5, 8]:
            # Need to adjust persona true_p to match k
            cfg = PSLMConfig(k=k)
            pslm = PSLM(cfg)
            # Truncate or pad true_p
            if k <= len(true_p):
                truncated = true_p[:k]
            else:
                truncated = np.pad(true_p, (0, k - len(true_p)), constant_values=0.5)

            # Override persona for this run (hack)
            persona_k = Persona(
                name=persona.name,
                description=persona.description,
                true_p=tuple(truncated),
            )
            simulate_conversation(pslm, persona_k, num_turns, noise_std=0.15)
            ablation_results[f"k_{k}"] = {
                "final_P": pslm.P.tolist(),
                "dist_to_true": float(np.linalg.norm(pslm.P - truncated)),
                "converged": pslm.convergence_epoch(delta=0.001, consecutive=50) >= 0,
            }

        metrics = {"ablation_results": ablation_results}

        result = ExperimentResult(
            experiment_id=eid,
            status="success",
            started_at=started,
            completed_at=self._now(),
            metrics=metrics,
            notes="Ablation study complete"
        )
        self._save_result(result)
        return result

    # ─── Run All ───
    def run_all(self) -> Dict[str, ExperimentResult]:
        """Run all experiments E0-E6."""
        print("=" * 60)
        print("PSLM v2 Experiment Suite")
        print("=" * 60)

        experiments = [
            ("E0", self.run_e0_feature_validation),
            ("E1", self.run_e1_convergence),
            ("E2", self.run_e2_critical_period),
            ("E3", self.run_e3_user_switch),
            ("E4", self.run_e4_repeatability),
            ("E5", self.run_e5_baselines),
            ("E6", self.run_e6_ablations),
        ]

        for eid, run_fn in experiments:
            print(f"\n{'─'*40}")
            print(f"Running {eid}...")
            start = time.time()
            try:
                result = run_fn()
                elapsed = time.time() - start
                print(f"  {eid}: {result.status} ({elapsed:.1f}s)")
                print(f"  {result.notes}")
            except Exception as e:
                print(f"  {eid}: FAILED - {e}")
                result = ExperimentResult(
                    experiment_id=eid,
                    status="failed",
                    started_at=self._now(),
                    completed_at=self._now(),
                    metrics={"error": str(e)},
                    notes=f"Exception: {e}"
                )
                self._save_result(result)

        print(f"\n{'='*60}")
        print(f"All experiments complete. Results in {self.output_dir}/")
        self._write_summary()
        return self.results

    def _write_summary(self):
        """Write a summary CSV of all results."""
        summary_path = self.output_dir / "SUMMARY.md"
        lines = [
            "# PSLM v2 Experiment Summary",
            f"Date: {self._now()}",
            "",
            "| Experiment | Status | Key Metric |",
            "|-----------|--------|------------|",
        ]
        for eid, r in self.results.items():
            key_metric = r.notes[:60] if r.notes else str(list(r.metrics.keys())[:3])
            lines.append(f"| {eid} | {r.status} | {key_metric} |")

        with open(summary_path, 'w') as f:
            f.write("\n".join(lines))


if __name__ == "__main__":
    runner = ExperimentRunner()
    runner.run_all()
