"""Draw the README figures for the frozen version 10 benchmark and print the per-task results table.

Run from the repository root:
    .venv_ext/bin/python -m src.eval.make_version10_readme_figures
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.eval.paper_benchmark import normalize_run_score

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "results" / "paper_v10_benchmark"
VERSION8 = ROOT / "results" / "clean_rl_wave8" / "v8_opt_unified"
FIGURES = ROOT / "figures"

HELD_OUT_TASKS = [
    "hb_h1hand_walk", "hb_h1hand_stair", "hb_h1hand_balance_hard", "hb_h1hand_door",
    "ms3_lift_peg_upright", "ms3_poke_cube", "ms3_rotate_valve", "ms3_allegro_rotate_cube",
    "adroit_hand_hammer", "adroit_hand_relocate", "dmc_dog_trot", "dmc_acrobot_swingup",
    "dmc_finger_turn_hard", "mw_assembly", "mw_pick_place", "ant_posonly_delayed20",
]

BLUE, ORANGE = "#257de0", "#f47230"
INK, SECONDARY_INK, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": SECONDARY_INK,
    "xtick.color": SECONDARY_INK, "ytick.color": SECONDARY_INK, "text.color": INK,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.titlesize": 9, "axes.titleweight": "bold",
})


def load_runs(folder, task=None):
    """Return {task: [run, ...]} for every result file in a folder."""
    runs = {}
    for path in sorted(folder.glob("*_seed*.json")):
        run = json.loads(path.read_text())
        if run.get("checkpoints") and (task is None or run["task_id"] == task):
            runs.setdefault(run["task_id"], []).append(run)
    return runs


def reports_success(run):
    return run["checkpoints"][-1].get("success_rate", -1.0) >= 0.0


def curve(run, use_success):
    steps = np.array([c["step"] for c in run["checkpoints"]]) / 1e6
    key = "success_rate" if use_success else "iqm_return"
    return steps, np.array([c[key] for c in run["checkpoints"]])


def draw_runs(ax, runs, color, label):
    use_success = reports_success(runs[0])
    curves = [curve(r, use_success) for r in runs]
    for steps, values in curves:
        ax.plot(steps, values, color=color, linewidth=0.8, alpha=0.45)
    shortest = min(len(v) for _, v in curves)
    mean = np.mean([v[:shortest] for _, v in curves], axis=0)
    ax.plot(curves[0][0][:shortest], mean, color=color, linewidth=2, label=label)
    return use_success


def learning_curves_figure(version10, baseline):
    tasks = [t for t in version10 if t not in HELD_OUT_TASKS] + [t for t in HELD_OUT_TASKS if t in version10]
    columns = 6
    rows = int(np.ceil(len(tasks) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(18, 3.0 * rows))
    for ax, task in zip(axes.flat, tasks):
        if task in baseline:
            draw_runs(ax, baseline[task], ORANGE, "SimBaV2 with history (1 seed)")
        use_success = draw_runs(ax, version10[task], BLUE, "Version 10 (mean, thin lines are seeds)")
        group = "held-out" if task in HELD_OUT_TASKS else "development"
        ax.set_title(f"{task}\n{group}, {len(version10[task])} seed(s)", loc="left")
        ax.set_ylabel("success rate" if use_success else "return")
        if use_success:
            ax.set_ylim(-0.03, 1.03)
    for ax in axes.flat[len(tasks):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("environment steps (millions)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=2, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIGURES / "version10_learning_curves_by_task.png", dpi=110)
    plt.close(fig)


def final_score_figure(version10, baseline):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharex=True)
    groups = [
        ("Development tasks", [t for t in version10 if t not in HELD_OUT_TASKS]),
        ("Held-out tasks (first run after the settings were frozen)", [t for t in HELD_OUT_TASKS if t in version10]),
    ]
    for ax, (title, tasks) in zip(axes, groups):
        scores = {t: [normalize_run_score(t, r) for r in version10[t]] for t in tasks}
        tasks = sorted(tasks, key=lambda t: np.mean(scores[t]))
        for y, task in enumerate(tasks):
            ax.barh(y, np.mean(scores[task]), height=0.55, color=BLUE, label="Version 10, mean over seeds" if y == 0 else None)
            ax.scatter(scores[task], [y] * len(scores[task]), s=22, color="white", edgecolor=INK, linewidth=0.8, zorder=3,
                       label="Version 10, one seed" if y == 0 else None)
            if task in baseline:
                ax.scatter([normalize_run_score(task, baseline[task][0])], [y], s=60, marker="D", color=ORANGE,
                           edgecolor="white", linewidth=1, zorder=4, label="SimBaV2 with history, one seed" if "b" not in ax.__dict__ else None)
                ax.__dict__["b"] = True
        ax.set_yticks(range(len(tasks)), tasks)
        ax.set_title(title, loc="left")
        ax.set_xlabel("normalized final score (1 = solved or reference return)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 1.25)
    axes[0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "version10_final_score_by_task.png", dpi=120)
    plt.close(fig)


def learning_speed_figure(version10):
    tasks = ["mw_peg_insert", "dmc_cartpole_sparse", "halfcheetah_latentphys", "walker2d_posonly"]
    version8 = load_runs(VERSION8)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, task in zip(axes, tasks):
        draw_runs(ax, version8[task], ORANGE, "Version 8 (300 thousand steps)")
        use_success = draw_runs(ax, version10[task], BLUE, "Version 10 (500 thousand steps)")
        ax.set_title(task, loc="left")
        ax.set_ylabel("success rate" if use_success else "return")
        ax.set_xlabel("environment steps (millions)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES / "version10_versus_version8_learning_speed.png", dpi=120)
    plt.close(fig)


def print_results_table(version10, baseline):
    print("| Task | Group | Steps (millions) | Seeds | Measure | Version 10 final, per seed | SimBaV2 with history, one seed |")
    print("|---|---|---|---|---|---|---|")
    tasks = [t for t in version10 if t not in HELD_OUT_TASKS] + [t for t in HELD_OUT_TASKS if t in version10]

    def final(run, use_success):
        last = run["checkpoints"][-1]
        return f"{last['success_rate']:.2f}" if use_success else f"{last['iqm_return']:,.0f}"

    for task in tasks:
        runs = version10[task]
        use_success = reports_success(runs[0])
        group = "held-out" if task in HELD_OUT_TASKS else "development"
        base = final(baseline[task][0], use_success) if task in baseline else "not finished"
        print(f"| `{task}` | {group} | {runs[0]['budget_steps'] / 1e6:g} | {len(runs)} | "
              f"{'success rate' if use_success else 'return'} | {' / '.join(final(r, use_success) for r in runs)} | {base} |")


if __name__ == "__main__":
    version10 = load_runs(BENCHMARK / "v10_unified")
    baseline = load_runs(BENCHMARK / "simbav2_sac_m_hist16_ar1")
    learning_curves_figure(version10, baseline)
    final_score_figure(version10, baseline)
    learning_speed_figure(version10)
    print_results_table(version10, baseline)
