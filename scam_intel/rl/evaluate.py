"""Train Q-learning on several seeds and compare with baselines on seen and held-out scammers.

Run: PYTHONPATH=. python -m scam_intel.rl.evaluate
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .env import SCAMMERS_HELD_OUT, SCAMMERS_TRAIN, ScamCallEnv
from .policies import RandomPolicy, run_episode, train_q, tune_rule

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "rl_policy_metrics.json"
SEEDS, TRAIN_EPISODES, EVAL_EPISODES = 10, 60_000, 4_000


def evaluate_seed(seed: int) -> dict:
    policies = {"random": RandomPolicy(seed), "rule": tune_rule(seed), "q_learning": train_q(TRAIN_EPISODES, seed)}
    out = {}
    for split, scammers in (("seen", SCAMMERS_TRAIN), ("held_out", SCAMMERS_HELD_OUT)):
        for name, p in policies.items():
            env = ScamCallEnv(scammers, seed=500_000 + seed)
            eps = [run_episode(env, p) for _ in range(EVAL_EPISODES)]
            out[f"{split}/{name}"] = {k: float(np.mean([e[k] for e in eps])) for k in eps[0]}
    return out


def main() -> None:
    start = time.time()
    with ProcessPoolExecutor(max_workers=5) as pool:
        runs = list(pool.map(evaluate_seed, range(SEEDS)))
    summary = {
        key: {m: {"mean": round(float(np.mean([r[key][m] for r in runs])), 3),
                  "std": round(float(np.std([r[key][m] for r in runs], ddof=1)), 3)} for m in runs[0][key]}
        for key in runs[0]
    }
    report = {"is_simulation": True, "seeds": SEEDS, "train_episodes": TRAIN_EPISODES,
              "eval_episodes_per_seed": EVAL_EPISODES, "seconds": round(time.time() - start, 1), "results": summary}
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    for k, v in summary.items():
        print(f"{k:22s}", {m: f"{x['mean']}±{x['std']}" for m, x in v.items()})
    print("seconds", report["seconds"])


if __name__ == "__main__":
    main()
