"""CPU policy checks of trusted local CleanRL policy files. Run from the repo root."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.clean_rl.eval_actor import CleanCPUEvalActor
from src.clean_rl.networks import CausalWorldModel, CleanGaussianActor
from src.eval.external_robotics_generalization import make_external_or_suite_env
from src.eval.protocol import compute_iqm

BASE = 800_000
EPISODES = 32
V2 = "v2_td1_fast_proj"
V3 = "v3_lambda_unit"
APPLE = "ms3_unitree_g1_place_apple"


def load_actor(path, enc_path=None, rms_path=None):
    d = torch.load(path, map_location="cpu", weights_only=False)
    if enc_path:
        d["enc_targ"] = torch.load(enc_path, map_location="cpu", weights_only=False)["enc_targ"]
    if rms_path:
        alt = torch.load(rms_path, map_location="cpu", weights_only=False)
        for k in ("obs_mean", "obs_var", "delta_sq_mean"):
            d[k] = alt[k]
    cfg = SimpleNamespace(**d["config"])
    obs = SimpleNamespace(mean=d["obs_mean"], var=d["obs_var"])
    delta = SimpleNamespace(sq_mean=d["delta_sq_mean"])
    o, a = len(obs.mean), len(d["actor_ema"]["fc_pd.bias"])
    enc = CausalWorldModel(o, a, cfg.use_action_bypass, cfg.phys_horizon, cfg.sys_dim,
                           cfg.mh_dim, cfg.hist_hidden_dim, cfg.enc_hidden_dim,
                           cfg.dyn_hidden_dim, cfg.ensemble_size, cfg.num_blocks, cfg.num_bins)
    act = CleanGaussianActor(enc.ctrl_dim, enc.pd_dim, a, cfg.ctrl_hidden_dim,
                             cfg.num_blocks, cfg.log_std_min, cfg.log_std_max)
    enc.load_state_dict(d["enc_targ"])
    act.load_state_dict(d["actor_ema"])
    return d["step"], CleanCPUEvalActor(enc, act, obs, delta, o, a, cfg.history_len,
                                         cfg.obs_clip, cfg.delta_clip)


def episode(env, actor, seed, apple):
    obs, _ = env.reset(seed=seed)
    actor.reset_episode()
    total = 0.
    ever = False
    if apple:
        raw = env._env.unwrapped
        goal = raw.bowl.pose.p[0].cpu().numpy().copy()
        above = goal + np.array([0., 0., .15])
        start = raw.apple.pose.p[0].cpu().numpy().copy()
        xyz, grasp = [], []
    while True:
        obs, r, term, trunc, info = env.step(actor.act(obs))
        total += r
        ever |= bool(info.get("is_success", False))
        if apple:
            xyz.append(raw.apple.pose.p[0].cpu().numpy().copy())
            grasp.append(bool(raw.evaluate()["is_grasped"].item()))
        if term or trunc:
            break
    out = dict(seed=seed, ret=total)
    if "is_success" in info:
        out.update(success=ever, final_step_success=bool(info["step_success"]))
    if apple:
        p = np.array(xyz)
        dist = np.linalg.norm(p - above, axis=1)
        gap = np.linalg.norm(p - goal, axis=1)
        out.update(grasp_steps=sum(grasp), start_dist=float(np.linalg.norm(start-above)),
                   closest_above=float(dist.min()), closest_bowl=float(gap.min()),
                   above=bool(dist.min() < .025), placed=bool(gap.min() <= .05),
                   max_lift=float((p[:, 2]-start[2]).max()),
                   max_lift_grasp=float((p[grasp, 2]-start[2]).max(initial=0.)),
                   best_xy_gain=float(np.linalg.norm(start[:2]-goal[:2])-np.linalg.norm(p[:, :2]-goal[:2],axis=1).min()))
    return out


def check(wave, algo, task, seed, tag="final"):
    path = Path(f"results/clean_rl_wave{wave}/{algo}_ckpts/{task}_seed{seed}_{tag}.pt")
    if not path.exists():
        return
    step, actor = load_actor(path)
    env = make_external_or_suite_env(task, seed=BASE)
    try:
        rows = [episode(env, actor, BASE+131*i, task == APPLE) for i in range(EPISODES)]
    finally:
        env.close()
    summary = {k: round(float(np.mean([r[k] for r in rows])), 5) for k in rows[0] if k != "seed"}
    summary["iqm"] = round(float(compute_iqm(np.array([r["ret"] for r in rows]))), 3)
    print(json.dumps(dict(path=str(path), step=step, summary=summary, episodes=rows)), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    task = sys.argv[1]
    for seed in range(3):
        if task == APPLE:
            check("3_apple", V2, task, seed, "best")
        elif task == "ms3_stack_cube":
            check("2_ms3", V2, task, seed)
        elif task == "adroit_hand_door":
            check("2", V2, task, seed)
        else:
            for wave, algo in [("2", V2), ("3", V3)]:
                for tag in ["final", "best"]:
                    check(wave, algo, task, seed, tag)
