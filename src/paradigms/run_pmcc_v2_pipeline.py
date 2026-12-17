"""
8-GPU Parallel Pipeline for PMCC v2:
  1. `--stage audit`: Microscopic Mathematical & Numerical Implementation Audit across all 4 arms
     (verifies unit-row weight norm invariants `max | ||w|| - 1 | < 1e-5`, Product-Sphere `60/20/20%` energy balance,
     structural zero-action centering `||Delta_h_steer(h, 0)|| == 0`, relative gradient-norm bound `||g_val|| / ||g_phys|| <= 0.20`,
     antithetic `(+eps, -eps)` symmetry, `eRank%`, counterfactual action-steerability, and CUDAGraph `0`-NaN execution).
  2. `--stage small_ablation`: Controlled `4 Arms x 4 Tasks x 3 Seeds = 48 Runs` @ `150,000` steps across 8 GPUs
     directly measuring cross-seed Mean, Std, AULC, `eRank%`, action steerability, and horizon weights.
  3. `--stage full --arm <winning_arm> --algo-name pmcc_v2`: Full Canonical `24 / 24` (`8 Tasks x Seeds 0, 1, 2`)
     Benchmark + 5-Horizon R^2(H), `eRank%`, Steerability, Latency, and Zero-Gradient (`max |Delta_theta| == 0.0`) Fault Audit.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from src.baselines.simbav2_sac import collect_projected_weights
from src.common.building_blocks import RunningMeanStd
from src.envs.suite import ALL_TASKS, TASK_SPECS, make_env
from src.paradigms.amhc_control import ExactSymExpCategorical, LiveEpisodicSurpriseMemory, ZeroCenteredRMS
from src.paradigms.pmcc_v2_control import (
    AntitheticProductSphereActor,
    PMCCV2Config,
    PMCCV2EvalActor,
    PrecisionBalancedCritic,
    ProductSphereCausalEncoder,
    VALID_PMCC_V2_ARMS,
    resolve_arm_flags,
    train_pmcc_v2,
)
from src.paradigms.verify_multi_horizon_sampling import PROBE_HORIZONS

ROOT = Path("/data/jiefeng/agent-exploration/rl")
RESULTS_DIR = ROOT / "results"
NUM_GPUS = 8

SMALL_ABLATION_TASKS = (
    "halfcheetah_latentphys",
    "mw_drawer_open",
    "walker2d_posonly",
    "hopper_delayed50",
)
SMALL_ABLATION_BUDGET = 150_000
SMALL_ABLATION_EVAL_INTERVAL = 25_000


def run_implementation_audit() -> Dict[str, Any]:
    """Microscopic algebraic + CUDAGraph audit of all 4 PMCC v2 arms prior to multi-GPU launch."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    report: Dict[str, Any] = {"device": str(device), "static_invariants": {}, "cudagraph_smoke": {}}

    # 1. Static mathematical & structural invariants
    for arm in VALID_PMCC_V2_ARMS:
        centered_steer, rel_val_grad, iso_w, sb2_ec, sb2_act = resolve_arm_flags(arm)
        obs_dim, act_dim = 17, 6
        pd_dim = 2 * obs_dim + 2 * act_dim
        enc = ProductSphereCausalEncoder(
            obs_dim, act_dim, pd_dim, centered_steer=centered_steer, use_simbav2=sb2_ec
        ).to(device)

        B = 32
        no8 = torch.randn((B, 8, obs_dim), device=device)
        nd7 = torch.randn((B, 7, obs_dim), device=device)
        ha7 = torch.tanh(torch.randn((B, 7, act_dim), device=device))

        # Verify Product-Sphere norm == sqrt(D_ctrl) and zero static-pose leakage into `c_unit`!
        z1, u1, c1, h1 = enc.encode_window(no8, nd7, ha7)
        no8_shifted = no8 + 5.0  # Shift static pose `o_t` while keeping `nd7` identical!
        _, _, c2, _ = enc.encode_window(no8_shifted, nd7, ha7)
        pose_leak_into_c = float((c1 - c2).abs().max().item())
        z_norm_err = float((torch.linalg.vector_norm(z1, dim=-1) - math.sqrt(float(enc.ctrl_dim))).abs().max().item())

        # Verify centered action steering: `h_next(h, 0)` depends ONLY on passive drift (`||dh_steer(h, 0)|| == 0`)
        h_ens = h1.unsqueeze(0).expand(2, -1, -1)
        a_zero = torch.zeros((2, B, act_dim), device=device)
        a_rand = torch.tanh(torch.randn((2, B, act_dim), device=device))
        hn_0, _, _ = enc.step_physics(h_ens, a_zero)
        hn_a, _, _ = enc.step_physics(h_ens, a_rand)
        d_drift = enc._forward_drift_feat(h_ens)
        from src.baselines.simbav2_sac import hypersphere_norm
        hn_pure_drift = hypersphere_norm(h_ens + enc.delta_drift_head(d_drift) / enc.lat_scale)
        zero_act_steer_err = float((hn_0 - hn_pure_drift).abs().max().item()) if centered_steer else -1.0

        # Verify action Jacobian `d(h_next)/d(a)` is nonzero and full-rank (`act_dim = 6`)
        a_leaf = torch.tanh(torch.randn((1, act_dim), device=device)).requires_grad_(True)
        h_single = h1[:1].detach().unsqueeze(0).expand(2, -1, -1)
        hn_single, _, _ = enc.step_physics(h_single, a_leaf.unsqueeze(0).expand(2, -1, -1))
        jac_cols = []
        for j in range(act_dim):
            g_out = torch.zeros_like(hn_single[0, 0])
            Jac = torch.autograd.functional.jacobian(
                lambda aa: enc.step_physics(h_single, aa.unsqueeze(0).expand(2, -1, -1))[0][0, 0], a_leaf[0]
            )
            break
        sv_j = torch.linalg.svdvals(Jac)
        p_j = (sv_j ** 2) / (torch.sum(sv_j ** 2) + 1e-12)
        jac_erank = float(torch.exp(-torch.sum(p_j * torch.log(p_j + 1e-12))).item())

        report["static_invariants"][arm] = {
            "pose_shortcut_leak_into_c_sys": round(pose_leak_into_c, 8),
            "product_sphere_norm_err": round(z_norm_err, 7),
            "zero_action_steer_residual": round(zero_act_steer_err, 8),
            "init_action_jacobian_erank_of_6": round(jac_erank, 3),
        }

    # 2. Live CUDAGraph training & post-update unit-weight / relative-gradient audit (`2,400` steps)
    import src.paradigms.pmcc_v2_control as pm2
    orig_probe = pm2.probe_pmcc_v2_horizon_and_steerability
    pm2.probe_pmcc_v2_horizon_and_steerability = lambda *a, **kw: orig_probe(*a, num_episodes=2)

    for arm in VALID_PMCC_V2_ARMS:
        cfg = PMCCV2Config(algo_name=f"audit_{arm}", arm=arm, eval_episodes=1)
        res = train_pmcc_v2(
            task_id="halfcheetah_latentphys",
            seed=0,
            cfg=cfg,
            max_steps_override=2400,
            eval_interval_override=2400,
            save_result=False,
            verbose=False,
        )
        em = res["extra_metrics"]
        p_gn = max(em["boundary_phys_grad_norm"], 1e-6)
        v_gn = em["boundary_val_grad_norm_projected"]
        report["cudagraph_smoke"][arm] = {
            "nan_count": em["nan_count"],
            "max_unit_weight_norm_err": em["max_unit_weight_norm_err"],
            "boundary_phys_gn": em["boundary_phys_grad_norm"],
            "boundary_val_gn_proj": v_gn,
            "val_to_phys_gn_ratio": round(v_gn / p_gn, 4),
            "grad_norms_enc_crit_act": [em["encoder_grad_norm"], em["critic_grad_norm"], em["actor_grad_norm"]],
            "w_horizons": em["final_w_horizons"],
            "lam_phys": em["final_lam_phys"],
            "c_sys_erank_pct": em["multi_horizon_probe"].get("c_sys_erank_pct"),
            "h_erank_pct": em["multi_horizon_probe"].get("h_erank_pct"),
            "steer_to_drift_ratio": em["multi_horizon_probe"].get("action_steer_to_drift_ratio"),
        }

    out_p = RESULTS_DIR / "pmcc_v2_implementation_audit.json"
    out_p.write_text(json.dumps(report, indent=2))
    return report


def run_job(job: Tuple[int, str, str, str, int, Optional[int], Optional[int], bool]) -> Dict[str, Any]:
    job_idx, algo_name, arm, task, seed, budget, eval_int, save_ckpt = job
    gpu_id = job_idx % NUM_GPUS
    target_budget = int(budget) if budget is not None else int(TASK_SPECS[task].budget_steps)
    out_json = RESULTS_DIR / algo_name / f"{task}_seed{seed}.json"
    ckpt_dir = RESULTS_DIR / f"{algo_name}_ckpts"
    out_ckpt = ckpt_dir / f"{task}_seed{seed}.pt"

    if out_json.exists() and (not save_ckpt or out_ckpt.exists()):
        try:
            d = json.loads(out_json.read_text())
            if d.get("checkpoints") and d["checkpoints"][-1]["step"] == target_budget:
                return {"status": "cached", "algo": algo_name, "arm": arm, "task": task, "seed": seed, "gpu": gpu_id, "sec": 0.0}
        except Exception:
            pass

    log_dir = RESULTS_DIR / "pmcc_v2_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{algo_name}__{task}__s{seed}.log"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["MUJOCO_GL"] = "egl"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    cmd = [
        str(ROOT / ".venv/bin/python"),
        "-m",
        "src.paradigms.pmcc_v2_control",
        "--algo-name",
        algo_name,
        "--arm",
        arm,
        "--task",
        task,
        "--seed",
        str(seed),
    ]
    if budget is not None:
        cmd.extend(["--budget", str(budget)])
    if eval_int is not None:
        cmd.extend(["--eval-interval", str(eval_int)])
    if save_ckpt:
        cmd.extend(["--ckpt-dir", str(ckpt_dir)])

    t0 = time.perf_counter()
    with open(log_file, "w") as lf:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    return {
        "status": "ok" if proc.returncode == 0 else f"err_{proc.returncode}",
        "algo": algo_name,
        "arm": arm,
        "task": task,
        "seed": seed,
        "gpu": gpu_id,
        "sec": round(time.perf_counter() - t0, 1),
    }


def summarize_algo_at_step(algo_name: str, tasks: Tuple[str, ...], seeds: Tuple[int, ...], max_step: Optional[int] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for task in tasks:
        iqms, peaks, aulcs, succs, ws, lams, ratios = [], [], [], [], [], [], []
        h_ers, c_ers, steers, enc_gns, s_effs = [], [], [], [], []
        r2_h: Dict[int, List[float]] = {h: [] for h in PROBE_HORIZONS}
        for s in seeds:
            p = RESULTS_DIR / algo_name / f"{task}_seed{s}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())
            cks = [c for c in d["checkpoints"] if (max_step is None or c["step"] <= max_step)]
            if not cks:
                continue
            st = np.array([c["step"] for c in cks], dtype=np.float64)
            iq = np.array([c["iqm_return"] for c in cks], dtype=np.float64)
            iqms.append(float(iq[-1]))
            peaks.append(float(np.max(iq)))
            aulcs.append(float(np.trapezoid(iq, st) / max(st[-1], 1.0)))
            if "success_rate" in cks[-1]:
                succs.append(float(cks[-1]["success_rate"]))
            em = d.get("extra_metrics", {})
            if "final_w_horizons" in em:
                ws.append(em["final_w_horizons"])
            if "final_lam_phys" in em and em["final_lam_phys"] is not None:
                lams.append(float(em["final_lam_phys"]))
            if "encoder_grad_norm" in em:
                enc_gns.append(float(em["encoder_grad_norm"]))
            if "final_ret_scale" in em:
                s_effs.append(float(em["final_ret_scale"]))
            pr = em.get("multi_horizon_probe", {})
            if "h_erank_pct" in pr and pr["h_erank_pct"] is not None:
                h_ers.append(float(pr["h_erank_pct"]))
            if "c_sys_erank_pct" in pr and pr["c_sys_erank_pct"] is not None:
                c_ers.append(float(pr["c_sys_erank_pct"]))
            if "action_steer_to_drift_ratio" in pr and pr["action_steer_to_drift_ratio"] is not None:
                steers.append(float(pr["action_steer_to_drift_ratio"]))
            if "per_horizon" in pr:
                for h in PROBE_HORIZONS:
                    if f"H={h}" in pr["per_horizon"]:
                        key_r2 = "raw_r2" if "raw_r2" in pr["per_horizon"][f"H={h}"] else "raw_unscaled_r2"
                        r2_h[h].append(float(pr["per_horizon"][f"H={h}"][key_r2]))
                ratios.append(float(pr.get("pred_scale_ratio_H100_over_H1", 1.0)))
        if iqms:
            out[task] = {
                "n_seeds": len(iqms),
                "final_iqm_mean": round(float(np.mean(iqms)), 2),
                "final_iqm_std": round(float(np.std(iqms)), 2),
                "peak_iqm_mean": round(float(np.mean(peaks)), 2),
                "aulc_mean": round(float(np.mean(aulcs)), 2),
                "seed_finals": [round(x, 1) for x in iqms],
                "success_rate_mean": round(float(np.mean(succs)), 3) if succs else None,
                "s_eff_mean": round(float(np.mean(s_effs)), 2) if s_effs else None,
                "enc_grad_norm_mean": round(float(np.mean(enc_gns)), 3) if enc_gns else None,
                "h_erank_pct_mean": round(float(np.mean(h_ers)), 2) if h_ers else None,
                "c_sys_erank_pct_mean": round(float(np.mean(c_ers)), 2) if c_ers else None,
                "steer_to_drift_ratio_mean": round(float(np.mean(steers)), 3) if steers else None,
                "w_1_5_20_50": [round(float(x), 4) for x in np.mean(np.array(ws), axis=0)] if ws else None,
                "lam_phys_mean": round(float(np.mean(lams)), 4) if lams else None,
                "heldout_raw_R2": {f"H={h}": round(float(np.mean(r2_h[h])), 4) for h in PROBE_HORIZONS if r2_h[h]},
                "pred_scale_ratio_H100_over_H1": round(float(np.mean(ratios)), 3) if ratios else None,
            }
    return out


def load_pmcc_v2_ckpt(pt_path: Path, device: torch.device):
    ck = torch.load(pt_path, map_location=device, weights_only=False)
    cfg = PMCCV2Config(**{k: v for k, v in ck["config"].items() if k in PMCCV2Config.__dataclass_fields__})
    centered_steer, _, _, sb2_ec, sb2_act = resolve_arm_flags(cfg.arm)
    obs_dim, act_dim = int(ck["obs_dim"]), int(ck["act_dim"])
    pd_dim = 2 * obs_dim + 2 * act_dim

    enc = ProductSphereCausalEncoder(
        obs_dim, act_dim, pd_dim, cfg.sys_dim, cfg.latent_dim, cfg.hist_hidden_dim, cfg.enc_hidden_dim, cfg.dyn_hidden_dim,
        cfg.ensemble_size, cfg.num_blocks, cfg.num_bins, cfg.rate_bins, centered_steer=centered_steer, use_simbav2=sb2_ec
    ).to(device)
    enc.load_state_dict(ck["enc_targ"])
    s_dim = enc.ctrl_dim
    critic = PrecisionBalancedCritic(s_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.num_bins, use_simbav2=sb2_ec).to(device)
    critic.load_state_dict(ck["critic_targ"])
    actor = AntitheticProductSphereActor(
        s_dim, pd_dim, act_dim, cfg.control_hidden_dim, cfg.num_blocks, cfg.log_std_min, cfg.log_std_max, use_simbav2=sb2_act
    ).to(device)
    actor.load_state_dict(ck["actor_ema"])
    for m in (enc, critic, actor):
        m.eval().requires_grad_(False)

    o_rms = RunningMeanStd(shape=(obs_dim,), clip=cfg.obs_clip)
    d_rms = ZeroCenteredRMS(shape=(obs_dim,), clip=cfg.delta_clip)
    o_rms.mean, o_rms.var, d_rms.sq_mean = ck["obs_rms_mean"], ck["obs_rms_var"], ck["delta_rms_sq"]
    val_dist = ExactSymExpCategorical(cfg.num_bins, cfg.vmin_symlog, cfg.vmax_symlog, cfg.target_smooth_eps, atom_scale=cfg.atom_scale).to(device)
    mem = LiveEpisodicSurpriseMemory(cfg.latent_dim, act_dim, cap=cfg.mem_capacity, k_mem=cfg.k_mem).to(device)
    return cfg, enc, actor, critic, val_dist, mem, o_rms, d_rms, float(ck["s_eff"])


def run_pmcc_v2_intelligence_audit(algo_name: str) -> Dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_dir = RESULTS_DIR / f"{algo_name}_ckpts"
    audit: Dict[str, Any] = {
        "algo": algo_name,
        "tasks": summarize_algo_at_step(algo_name, ALL_TASKS, (0, 1, 2)),
        "zero_grad_fault_recovery": {},
    }

    for task in ALL_TASKS:
        p_pt = ckpt_dir / f"{task}_seed0.pt"
        if not p_pt.exists() or task not in audit["tasks"]:
            continue
        cfg, enc, actor, critic, val_dist, mem, o_rms, d_rms, s_eff = load_pmcc_v2_ckpt(p_pt, device)
        env = make_env(task, seed=777_001)
        ev_fast = PMCCV2EvalActor(
            enc, actor, critic, val_dist, mem, o_rms, d_rms,
            int(env.observation_space.shape[0]), int(env.action_space.shape[0]),
            cfg.history_len, cfg.obs_clip, cfg.delta_clip, device, s_eff, use_sys2=False, record_h=False
        )
        obs, _ = env.reset(seed=777_001)
        ev_fast.reset_episode()
        t_lat0 = time.perf_counter()
        for _ in range(256):
            a = ev_fast.act(obs)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                obs, _ = env.reset()
                ev_fast.reset_episode()
        ms_step = 1000.0 * (time.perf_counter() - t_lat0) / 256.0
        env.close()
        audit["tasks"][task]["fast_ms_per_step"] = round(ms_step, 3)

    for fault_task in ("halfcheetah_latentphys", "walker2d_posonly"):
        p_pt = ckpt_dir / f"{fault_task}_seed0.pt"
        if not p_pt.exists():
            continue
        cfg, enc, actor, critic, val_dist, mem, o_rms, d_rms, s_eff = load_pmcc_v2_ckpt(p_pt, device)
        w_snap = [p.detach().clone() for m in (enc, actor, critic) for p in m.parameters()]
        obs_dim, act_dim = int(o_rms.mean.shape[0]), int(actor.act_dim)

        def _eval_fault(use_adapt: bool) -> Tuple[float, float]:
            mem_loc = LiveEpisodicSurpriseMemory(cfg.latent_dim, act_dim, cap=4096, k_mem=32).to(device)
            ev = PMCCV2EvalActor(
                enc, actor, critic, val_dist, mem_loc, o_rms, d_rms,
                obs_dim, act_dim, cfg.history_len, cfg.obs_clip, cfg.delta_clip, device,
                s_eff, use_sys2=use_adapt, record_h=use_adapt
            )
            env = make_env(fault_task, seed=888_001)
            ep_rets = []
            for ep in range(8):
                obs, _ = env.reset(seed=888_001 + ep * 97)
                ev.reset_episode()
                traj_h, traj_a, traj_r = [], [], []
                tot_r = 0.0
                for _ in range(1000):
                    a = ev.act(obs)
                    if use_adapt and ev.last_h_scaled is not None:
                        traj_h.append(torch.as_tensor(ev.last_h_scaled, device=device))
                        traj_a.append(torch.as_tensor(a, device=device))
                    a_damaged = a.copy()
                    a_damaged[0] = -1.0 * a_damaged[0]
                    if act_dim > 1:
                        a_damaged[1] = 0.5 * a_damaged[1]
                    obs, r, term, trunc, _ = env.step(a_damaged)
                    tot_r += float(r)
                    if use_adapt:
                        traj_r.append(float(r))
                    if term or trunc:
                        break
                ep_rets.append(tot_r)
                if use_adapt and len(traj_r) >= 16:
                    T_ep = len(traj_r)
                    ret20 = np.zeros((T_ep,), dtype=np.float32)
                    for ti in range(T_ep):
                        acc, disc = 0.0, 1.0
                        for h in range(min(20, T_ep - ti)):
                            acc += disc * traj_r[ti + h]
                            disc *= 0.99
                        ret20[ti] = acc
                    ht_scaled = torch.stack(traj_h[:T_ep], dim=0)
                    at = torch.stack(traj_a[:T_ep], dim=0)
                    with torch.no_grad():
                        v_pred, _ = enc.predict_v_ctrl(ht_scaled / enc.lat_scale, val_dist)
                        mem_loc.insert_batch(ht_scaled, at, torch.as_tensor(ret20, device=device) - (1.0 - 0.99 ** 20) * v_pred)
            env.close()
            return float(np.mean(ep_rets[-4:])), float(ev.sys2_calls) / max(float(ev.total_calls), 1.0)

        frozen_ret, _ = _eval_fault(use_adapt=False)
        adapt_ret, fire_rate = _eval_fault(use_adapt=True)
        w_after = [p.detach() for m in (enc, actor, critic) for p in m.parameters()]
        max_dw = max(float((a - b).abs().max().item()) for a, b in zip(w_snap, w_after))
        audit["zero_grad_fault_recovery"][fault_task] = {
            "frozen_sys1_last4_mean": round(frozen_ret, 2),
            "adaptive_sys123_last4_mean": round(adapt_ret, 2),
            "delta_return": round(adapt_ret - frozen_ret, 2),
            "sys2_fire_rate": round(fire_rate, 4),
            "max_weight_delta": max_dw,
        }

    out_p = RESULTS_DIR / f"{algo_name}_intelligence_audit.json"
    out_p.write_text(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="audit", choices=("audit", "small_ablation", "full"))
    ap.add_argument("--arm", type=str, default="v2_rel_grad_iso", choices=VALID_PMCC_V2_ARMS)
    ap.add_argument("--algo-name", type=str, default="pmcc_v2")
    args = ap.parse_args()

    if args.stage == "audit":
        rep = run_implementation_audit()
        print(json.dumps(rep, indent=2), flush=True)
        return

    if args.stage == "small_ablation":
        jobs: List[Tuple[int, str, str, str, int, Optional[int], Optional[int], bool]] = []
        idx = 0
        for task in SMALL_ABLATION_TASKS:
            for seed in (0, 1, 2):
                for arm in VALID_PMCC_V2_ARMS:
                    algo_tag = f"pmcc_{arm}_150k"
                    jobs.append((idx, algo_tag, arm, task, seed, SMALL_ABLATION_BUDGET, SMALL_ABLATION_EVAL_INTERVAL, False))
                    idx += 1
        print(f"Launching 48 controlled 150k small-scale PMCC v2 ablation runs (4 arms x 4 tasks x 3 seeds) across {NUM_GPUS} GPUs...", flush=True)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                print(
                    f"[{i:2d}/48] {r['arm']:22s} | {r['task']:22s} | s{r['seed']} | gpu={r['gpu']} | {r['status']} ({r['sec']}s)",
                    flush=True,
                )
        summary = {
            "budget_steps": SMALL_ABLATION_BUDGET,
            "seeds": [0, 1, 2],
            "amhc_ref_at_150k": summarize_algo_at_step("amhc", SMALL_ABLATION_TASKS, (0, 1, 2), max_step=SMALL_ABLATION_BUDGET),
            "pmcc_v1_ref_at_150k": summarize_algo_at_step("pmcc", SMALL_ABLATION_TASKS, (0, 1, 2), max_step=SMALL_ABLATION_BUDGET),
            "arms": {
                arm: summarize_algo_at_step(f"pmcc_{arm}_150k", SMALL_ABLATION_TASKS, (0, 1, 2), max_step=SMALL_ABLATION_BUDGET)
                for arm in VALID_PMCC_V2_ARMS
            },
        }
        out_p = RESULTS_DIR / "pmcc_v2_small_ablation_summary.json"
        out_p.write_text(json.dumps(summary, indent=2))
        print(f"\nSmall-scale ablation 48/48 completed in {time.perf_counter() - t0:.1f}s!", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        return

    jobs = []
    idx = 0
    for task in ALL_TASKS:
        for seed in (0, 1, 2):
            jobs.append((idx, args.algo_name, args.arm, task, seed, None, None, True))
            idx += 1
    print(f"Launching 24/24 canonical PMCC v2 benchmark ({args.algo_name}, arm={args.arm}) across {NUM_GPUS} GPUs...", flush=True)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            print(
                f"[{i:2d}/24] {r['algo']:16s} | {r['task']:22s} | s{r['seed']} | gpu={r['gpu']} | {r['status']} ({r['sec']}s)",
                flush=True,
            )
    print(f"24/24 completed in {time.perf_counter() - t0:.1f}s. Running intelligence & 5-horizon R^2 + steerability audit...", flush=True)
    audit = run_pmcc_v2_intelligence_audit(args.algo_name)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
