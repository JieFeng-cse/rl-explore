"""
Generate Figure 10 (`figures/fig10_external_robotics_2m_generalization.png`):
4-panel 2,000,000-step learning curves + final/peak success comparison across external modern robotics tasks:
  - ManiSkill3 `PickCube-v1` (SAPIEN 3 / NVIDIA PhysX 5, Franka 42D obs / 7D SE(3)+Gripper)
  - ManiSkill3 `StackCube-v1` (NVIDIA PhysX 5 Multi-Stage Stack & Release, 48D / 7D)
  - ManiSkill3 `PegInsertionSide-v1` (NVIDIA PhysX 5 +-3mm 6-DoF Rigid-Mesh Insertion, 43D / 7D)
  - Gymnasium-Robotics `AdroitHandDoor-v1` (28-DoF Shadow Dexterous Hand Latch + Door, 39D / 28D)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.eval.protocol import RESULTS_ROOT

FIG_DIR = Path("/data/jiefeng/agent-exploration/rl/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_fig10() -> Path:
    s2m = json.loads((RESULTS_ROOT / "external_robotics_2m_summary.json").read_text())["results"]

    tasks = [
        ("ms3_pick_cube", "Ext-T1: ManiSkill3 PickCube-v1\n(PhysX 5, Franka 42D/7D SE(3), 2M Steps)"),
        ("ms3_stack_cube", "Ext-T2: ManiSkill3 StackCube-v1\n(PhysX 5 Multi-Stage Stack+Release, 2M Steps)"),
        ("ms3_peg_insert_side", "Ext-T3: ManiSkill3 PegInsertionSide-v1\n(PhysX 5 ±3mm 6-DoF Mesh Contact, 2M Steps)"),
        ("adroit_hand_door", "Ext-T4: AdroitHandDoor-v1\n(28-DoF 5-Finger Dexterous Hand, 2M Steps)"),
    ]
    algos = [
        ("ppo_gae_2m", "PPO+GAE (2M GPU-Parallel)", "#7f7f7f", "--o", 1.9),
        ("simbav2_sac_2m", "SimBaV2-SAC (ICML 2025, 500k Grad Steps)", "#1f77b4", "-.s", 2.1),
        ("pmcc_u_2m", "PMCC-Unified ({1,5,20,50} + 30k Timer)", "#ff7f0e", "-^", 2.3),
        ("pmcc_c8_scalefree_2m", "PMCC-Clean c8 (3-Anchor Scale-Free Unbounded)", "#9467bd", ":d", 2.2),
        ("pmcc_clean_2m", "PMCC-Clean c11 (Scale-Free Quartet + Log-Arc, 0-Timer)", "#d62728", "-*", 3.0),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(22.5, 5.8), dpi=180)
    for idx, (tid, title) in enumerate(tasks):
        ax = axes[idx]
        for akey, albl, col, st, lw in algos:
            rec = s2m.get(akey, {}).get(tid)
            if not rec or not rec.get("curve"):
                continue
            steps = np.array([c["step"] for c in rec["curve"]], dtype=np.float64) / 1e6
            iqms = np.array([c["iqm"] for c in rec["curve"]], dtype=np.float64)
            stds = np.array([c["std"] for c in rec["curve"]], dtype=np.float64)
            f_succ = rec.get("final_success_rate_mean")
            pk_succ = rec.get("peak_success_rate_mean")
            lbl = albl
            ax.plot(steps, iqms, st, label=lbl, color=col, linewidth=lw, markersize=5.2)
            ax.fill_between(steps, iqms - 0.35 * stds, iqms + 0.35 * stds, color=col, alpha=0.10)

            if f_succ is not None and pk_succ is not None and akey in ("pmcc_clean_2m", "pmcc_u_2m", "simbav2_sac_2m") and (idx == 0 or idx == 3):
                y_end = float(iqms[-1])
                y_off = 8 if akey == "pmcc_clean_2m" else (-18 if akey == "pmcc_u_2m" else -26)
                ax.annotate(
                    f"Succ: {100*f_succ:.1f}%",
                    xy=(float(steps[-1]), y_end),
                    xytext=(-56, y_off),
                    textcoords="offset points",
                    fontsize=8.0,
                    fontweight="bold",
                    color=col,
                )

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Environment Interactions (Millions of Steps)", fontsize=9.8, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Held-Out 16-Episode Return (IQM ± Std)", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        "Zero-Tuning 2M-Step External Modern Robotics Generalization: Scale-Free PMCC-Clean vs. Manual-Horizon PMCC-Unified & Baselines",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=3, fontsize=9.6, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.79])
    out = FIG_DIR / "fig10_external_robotics_2m_generalization.png"
    fig.savefig(out)
    plt.close(fig)
    print("Generated ->", out, flush=True)
    return out


if __name__ == "__main__":
    make_fig10()
