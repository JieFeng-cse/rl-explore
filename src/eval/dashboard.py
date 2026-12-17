"""
Leaderboard & Learning Curve Plotter across Rounds.
Run via: /data/jiefeng/agent-exploration/rl/.venv/bin/python -m src.eval.dashboard
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.envs.suite import ALL_TASKS, TASK_SPECS
from src.eval.protocol import RESULTS_ROOT, summarize_all_results

FIG_DIR = Path("/data/jiefeng/agent-exploration/rl/figures")


def print_leaderboard(summary: Dict[str, Dict[str, dict]]) -> str:
    algos = sorted(summary.keys())
    lines: List[str] = []
    header = f"{'Task':23s} | " + " | ".join(f"{a:22s}" for a in algos)
    lines.append(header)
    lines.append("-" * len(header))
    for tid in ALL_TASKS:
        cells = []
        for a in algos:
            rec = summary[a].get(tid)
            if rec is None:
                cells.append(f"{'---':22s}")
            else:
                iqm = rec["final_iqm"]
                std = rec["final_std"]
                n = rec["n_seeds"]
                cells.append(f"{iqm:8.1f}±{std:6.1f} (n={n})")
        lines.append(f"{tid:23s} | " + " | ".join(cells))
    table = "\n".join(lines)
    print(table)
    return table


def plot_learning_curves(summary: Dict[str, Dict[str, dict]], out_name: str = "learning_curves_grid.png") -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), dpi=160)
    axes_flat = axes.ravel()
    algos = sorted(summary.keys())
    cmap = plt.get_cmap("tab10")

    for idx, tid in enumerate(ALL_TASKS):
        ax = axes_flat[idx]
        for a_idx, algo in enumerate(algos):
            if algo.endswith("_2m"):
                continue
            rec = summary[algo].get(tid)
            if rec is None or not rec["curve"]:
                continue
            steps = np.array([c["step"] for c in rec["curve"]], dtype=np.float64) / 1e3
            iqms = np.array([c["iqm"] for c in rec["curve"]], dtype=np.float64)
            stds = np.array([c["std"] for c in rec["curve"]], dtype=np.float64)
            color = cmap(a_idx % 10)
            lw = 2.4 if not algo.startswith(("ppo", "simba_sac")) else 1.8
            ls = "--" if algo.startswith("ppo") else ("-." if algo == "simba_sac" else "-")
            ax.plot(steps, iqms, label=algo, color=color, linewidth=lw, linestyle=ls)
            ax.fill_between(steps, iqms - 0.5 * stds, iqms + 0.5 * stds, color=color, alpha=0.14)

        ax.set_title(f"{tid}\n({TASK_SPECS[tid].regime})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Env Steps (×1k)", fontsize=9)
        ax.set_ylabel("Eval Return (IQM)", fontsize=9)
        ax.grid(True, alpha=0.3)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if not handles:
        for ax in axes_flat:
            h, l = ax.get_legend_handles_labels()
            if h:
                handles, labels = h, l
                break
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 6), fontsize=10, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = FIG_DIR / out_name
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    s = summarize_all_results(RESULTS_ROOT)
    print_leaderboard(s)
    if s:
        p = plot_learning_curves(s)
        print(f"\nSaved learning curves grid -> {p}")
