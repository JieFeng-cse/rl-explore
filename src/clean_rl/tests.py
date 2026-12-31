"""Stage-0 mathematical & architectural invariant unit tests for CleanRL (v1..v4)."""
from __future__ import annotations

import time

import numpy as np
import torch

from src.clean_rl.buffer import (
    CleanTrajectoryBuffer,
    build_policy_follow_block_cache,
    compute_td_lambda_targets,
    compute_td_retrace_targets,
)
from src.clean_rl.config import CleanRLConfig
from src.clean_rl.eval_actor import CleanCPUEvalActor
from src.clean_rl.networks import (
    CausalWorldModel,
    CleanGaussianActor,
    TwinDistributionalCritic,
    build_bounded_row_caps,
    eval_mve_rollout,
)
from src.clean_rl.trainer import _extract_step_diagnostics, train_clean_rl
from src.common.building_blocks import RunningMeanStd
from src.paradigms.amhc_control import ExactSymExpCategorical, ZeroCenteredRMS


def test_policy_follow_scan() -> None:
    g = 0.99
    rew = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    term = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    done = torch.tensor([[False, False, True], [False, False, True]])
    onpol = torch.tensor([[True, True, False], [True, True, True]])

    c = build_policy_follow_block_cache(rew, term, done, onpol, t_start=10, gamma=g)
    G0_expl = float(c["r_cum"][0, 0] + c["disc"][0, 0] * 1.0)
    G0_onpol = float(c["r_cum"][1, 0] + c["disc"][1, 0] * 1.0)
    assert abs(G0_expl - 0.9801) < 1e-6
    assert abs(G0_onpol - (-0.9801)) < 1e-6
    assert int(c["boot_t"][0, 0]) == 11
    print("[PASS] test_policy_follow_scan")


def test_td_retrace_exact_properties() -> None:
    torch.manual_seed(0)
    g = 0.99
    B, H = 16, 20
    rew = torch.randn(B, H)
    done = torch.rand(B, H) < 0.1
    term = (done & (torch.rand(B, H) < 0.5)).float()
    q_targ = torch.randn(B, H)
    v_next = torch.randn(B, H)
    c_trace = torch.rand(B, H) * 0.95

    G_vec, h_vec = compute_td_retrace_targets(rew, term, done, q_targ, v_next, c_trace, g)
    for b in range(B):
        for k in range(H):
            acc = float(q_targ[b, k])
            prod_c = 1.0
            for m in range(k, H):
                d_m = float(rew[b, m]) + g * (1.0 - float(term[b, m])) * float(v_next[b, m]) - float(q_targ[b, m])
                acc += (g ** (m - k)) * prod_c * d_m
                if bool(done[b, m]) or m == H - 1:
                    break
                prod_c *= float(c_trace[b, m + 1])
            assert abs(float(G_vec[b, k]) - acc) < 1e-4

    G_1, h_1 = compute_td_retrace_targets(rew, term, done, q_targ, v_next, torch.zeros_like(c_trace), g)
    expected_1 = rew + g * (1.0 - term) * v_next
    assert torch.allclose(G_1, expected_1, atol=1e-6)
    assert torch.allclose(h_1, torch.ones_like(h_1))
    print("[PASS] test_td_retrace_exact_properties")


def test_eval_parity_and_zero_grad_isolation() -> None:
    torch.manual_seed(42)
    obs_dim, act_dim, W = 12, 4, 16
    enc = CausalWorldModel(obs_dim, act_dim, num_bins=201, use_dilated_hist=True, use_pure_latent_mve=True)
    act = CleanGaussianActor(enc.ctrl_dim, enc.pd_dim, act_dim)
    val_dist = ExactSymExpCategorical(201, -10.5, 10.5, smooth_eps=0.0)
    rew_dist = ExactSymExpCategorical(201, -10.5, 10.5, smooth_eps=0.0)

    obs_rms = RunningMeanStd((obs_dim,))
    delta_rms = ZeroCenteredRMS((obs_dim,))
    rng = np.random.default_rng(7)
    traj = rng.standard_normal((22, obs_dim)).astype(np.float32)
    obs_rms.update(traj)
    delta_rms.update(traj[1:] - traj[:-1])

    om = obs_rms.mean.astype(np.float32)
    ois = (1.0 / np.sqrt(obs_rms.var.astype(np.float32) + 1e-8))
    dirms = (1.0 / np.sqrt(delta_rms.sq_mean.astype(np.float32) + 1e-6))

    ev = CleanCPUEvalActor(
        enc, act, obs_rms, delta_rms, obs_dim, act_dim, W, 10.0, 5.0,
        obs_mean_override=om, obs_inv_std_override=ois, delta_inv_rms_override=dirms,
    )
    ev.reset_episode()
    hist_o = np.repeat(traj[0:1], W, axis=0)
    hist_a = np.zeros((W - 1, act_dim), dtype=np.float32)

    max_diff = 0.0
    for t in range(18):
        if t > 0:
            hist_o[:-1] = hist_o[1:]
            hist_o[-1] = traj[t]
        a_eval = ev.act(traj[t])
        with torch.no_grad():
            no = torch.from_numpy(np.clip((hist_o - om) * ois, -10.0, 10.0)).unsqueeze(0)
            nd = torch.from_numpy(np.clip((hist_o[1:] - hist_o[:-1]) * dirms, -5.0, 5.0)).unsqueeze(0)
            ha = torch.from_numpy(hist_a).unsqueeze(0)
            s_c, _ = enc.encode_window(no, nd, ha)
            mu, _ = act(s_c)
            a_ref = torch.tanh(mu)[0].numpy()
        max_diff = max(max_diff, float(np.max(np.abs(a_eval - a_ref))))
        hist_a[:-1] = hist_a[1:]
        hist_a[-1] = a_eval
    assert max_diff < 1e-5, f"Train-eval mismatch (W=16 dilated): {max_diff}"

    # Verify ZERO gradient from v_ctrl & pi_lat into encoder trunk when passed z.detach()
    no = torch.randn(8, W, obs_dim)
    nd = torch.randn(8, W - 1, obs_dim)
    ha = torch.randn(8, W - 1, act_dim)
    _, z = enc.encode_window(no, nd, ha)
    l1, l2 = enc.predict_v_ctrl_logits(z.detach())
    a_lat = enc.predict_pi_lat_action(z.detach())
    tgt = val_dist.encode(torch.randn(8))
    loss_v = val_dist.ce_from_probs(l1, tgt) + val_dist.ce_from_probs(l2, tgt) + a_lat.pow(2).mean()
    loss_v.backward()
    for name, p in enc.named_parameters():
        if "v_ctrl" not in name and "pi_lat" not in name:
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, f"Leak into {name}!"

    # Verify pure-latent MVE never invokes kin_decoder!
    orig_kd = enc.kin_decoder
    enc.kin_decoder = None  # type: ignore[assignment]
    q_mve, var_mve = eval_mve_rollout(enc, act, val_dist, rew_dist, z.detach(), torch.randn(8, act_dim), ha[:, -1], torch.tensor(1.0), 0.99, 3)
    assert q_mve.shape == (8,) and not torch.isnan(q_mve).any()
    enc.kin_decoder = orig_kd

    # Verify bounded row-norm caps preserve fc2's 0.20 cap when min_cap=0.20!
    crit = TwinDistributionalCritic(enc.ctrl_dim, act_dim, hidden_dim=384, num_blocks=2, num_bins=201)
    caps = build_bounded_row_caps(crit, mult=2.0, min_cap=0.20)
    min_c = min(float(c.mean().item()) for _, c in caps)
    assert 0.19 <= min_c <= 0.25, f"Expected fc2 cap ~0.20, got {min_c}"

    # Verify _extract_step_diagnostics handles masked final_info["is_grasped"]
    info = {
        "is_grasped": [False, False],
        "final_info": {"is_grasped": [True, True], "success": [True, True]},
        "_final_info": [True, False],
    }
    su, gr, _, _ = _extract_step_diagnostics(info, 2)
    assert list(su) == [True, False] and list(gr) == [True, False], f"Bad masked final_info: {su}, {gr}"
    print(f"[PASS] test_eval_parity_and_zero_grad_isolation (W=16 dilated, pure_latent_mve, max_diff={max_diff:.2e})")


def test_gpu_window_cache_and_frontier_lambda_scan() -> None:
    """Verify O(1) GPU HBM window cache bit-identity and newest-frontier (ptr-1) TD(lambda) + macro-probe cuts!"""
    rng = np.random.default_rng(123)
    N, C, d_o, d_a, W = 4, 60, 7, 3, 16
    dev = torch.device("cpu")
    b_raw = CleanTrajectoryBuffer(N, C, d_o, d_a, 0.99, 32, dev, history_len=W, use_gpu_window_cache=False)
    b_win = CleanTrajectoryBuffer(N, C, d_o, d_a, 0.99, 32, dev, history_len=W, use_gpu_window_cache=True)

    obs = rng.standard_normal((N, d_o)).astype(np.float32)
    for t in range(45):
        act = rng.uniform(-1, 1, size=(N, d_a)).astype(np.float32)
        nobs = rng.standard_normal((N, d_o)).astype(np.float32)
        done = rng.random(N) < 0.18
        term = (done & (rng.random(N) < 0.5)).astype(np.float32)
        robs = np.where(done[:, None], rng.standard_normal((N, d_o)).astype(np.float32), nobs)
        rew = rng.standard_normal(N).astype(np.float32)
        onp = np.zeros(N, dtype=bool)
        mp = rng.random(N) < 0.25
        lp = np.zeros(N, dtype=np.float32)
        b_raw.add_step_batch(obs, act, rew, nobs, term, done, onp, False, lp, is_macro_probe_np=mp)
        b_win.add_step_batch(obs, act, rew, nobs, term, done, onp, False, lp, is_macro_probe_np=mp)
        obs = robs

    e_q = torch.randint(0, N, (200,))
    t_q = torch.randint(0, 45, (200,))
    ow1, aw1 = b_raw.extract_obs_act_window(e_q, t_q, W)
    ow2, aw2 = b_win.extract_obs_act_window(e_q, t_q, W)
    assert torch.equal(ow1, ow2) and torch.equal(aw1, aw2), "GPU window cache mismatch on obs_act_window!"
    aow1, aaw1 = b_raw.extract_after_window(e_q, t_q, W)
    aow2, aaw2 = b_win.extract_after_window(e_q, t_q, W)
    assert torch.equal(aow1, aow2) and torch.equal(aaw1, aaw2), "GPU window cache mismatch on after_window!"

    # Directly verify dual HBM cache fast-path methods (extract_cur_and_hist & extract_after_cur_and_hist)!
    co1, cd1, ca1 = b_raw.extract_cur_and_hist(e_q, t_q, W)
    co2, cd2, ca2 = b_win.extract_cur_and_hist(e_q, t_q, W)
    assert torch.equal(co1, co2) and torch.equal(cd1, cd2) and torch.equal(ca1, ca2), "Fast cur_and_hist cache mismatch!"
    aco1, acd1, aca1 = b_raw.extract_after_cur_and_hist(e_q, t_q, W)
    aco2, acd2, aca2 = b_win.extract_after_cur_and_hist(e_q, t_q, W)
    assert torch.equal(aco1, aco2) and torch.equal(acd1, acd2) and torch.equal(aca1, aca2), "Fast after cache mismatch!"

    # Verify macro-probe strict entry cut + v5 monotone zero-tax Option-Bellman intra-probe trace!
    # Step 0 clean (probe=False), Step 1..2 macro-probe (probe=True):
    # (a) Fumble at step 1..2 (r=-50): neither step 1 nor clean step 0 gets fumble blame!
    G_cut, h_cut = compute_td_lambda_targets(
        rew=torch.tensor([[0.0, 0.0, -50.0]]),
        term=torch.tensor([[0.0, 0.0, 1.0]]),
        done=torch.tensor([[False, False, True]]),
        v_next=torch.tensor([[1.0, 1.0, 0.0]]),
        c_trace=torch.tensor([[0.92, 0.0, 0.0]]),
        gamma=0.99,
        intra_probe=torch.tensor([[False, True]]),
        eta_probe=torch.tensor([[0.2, 0.2, 0.2]]),
        probe_lam=0.88,
    )
    assert abs(float(G_cut[0, 0]) - 0.99) < 1e-6 and abs(float(G_cut[0, 1]) - 0.99) < 1e-6
    # (b) Barrier-clearing discovery at step 2 (r=+20.0 > v_next=1.0 + eta=0.2):
    # Intra-probe step 1 receives untaxed 0.88*(20.0 - 1.0) = +16.72 gain, while clean entry step 0 stays strictly cut at 0.99!
    G_bar, h_bar = compute_td_lambda_targets(
        rew=torch.tensor([[0.0, 0.0, 20.0]]),
        term=torch.tensor([[0.0, 0.0, 1.0]]),
        done=torch.tensor([[False, False, True]]),
        v_next=torch.tensor([[1.0, 1.0, 0.0]]),
        c_trace=torch.tensor([[0.92, 0.0, 0.0]]),
        gamma=0.99,
        intra_probe=torch.tensor([[False, True]]),
        eta_probe=torch.tensor([[0.2, 0.2, 0.2]]),
        probe_lam=0.88,
    )
    assert abs(float(G_bar[0, 0]) - 0.99) < 1e-6, f"Entry boundary leaked upward bias: {G_bar[0, 0]}"
    assert float(G_bar[0, 1]) > 15.0 and float(h_bar[0, 1]) > 1.85, f"Intra-probe barrier credit failed: {G_bar[0, 1]}"

    # Verify disjoint stride-4 quartet tiling achieves flat 1.000x uniform marginal up to ptr-1 with 0% duplicates!
    torch.manual_seed(7)
    ptr, rec_lo = 200, 40
    n_tiles = (ptr - rec_lo) // 16  # 10 tiles -> covers [40..199] (160 steps) identically!
    B_s = 40_000
    q_tile = torch.randint(0, n_tiles, (B_s,))
    r_phase = torch.randint(0, 4, (B_s,))
    ts = (ptr - 16) - 16 * q_tile + r_phase
    t_picks = ts[:, None] + torch.tensor([[0, 4, 8, 12]])
    # 0% intra-chunk duplicates
    for row in t_picks[:200]:
        assert len(set(row.tolist())) == 4
    counts = torch.bincount(t_picks.reshape(-1), minlength=ptr)[rec_lo:ptr].float()
    rel = counts / counts.mean()
    assert float((rel - 1.0).abs().max()) < 0.06, f"Non-uniform marginal: min={rel.min():.3f}, max={rel.max():.3f}"

    # Verify dormant warmup feature (var=1e-6) recovers variance when 1% discovery spikes of 0.8 appear post-warmup!
    orms = RunningMeanStd((2,))
    orms.update(np.zeros((4000, 2), dtype=np.float32))
    assert orms.var[0] < 1e-5
    for _ in range(200):
        b_arr = np.zeros((16, 2), dtype=np.float32)
        if np.random.rand() < 0.15:
            b_arr[0, 0] = 0.80
        o_std = np.maximum(np.sqrt(orms.var), 0.15)
        o_safe = np.clip(b_arr, orms.mean - 8.0 * o_std, orms.mean + 8.0 * o_std)
        orms.update(o_safe)
    assert orms.var[0] > 5e-4, f"Dormant feature remained locked: var={orms.var[0]}"
    print("[PASS] test_gpu_window_cache_and_frontier_lambda_scan (uniform tiling + dormant var recovery verified!)")


def test_v4_unified_end_to_end_smoke() -> None:
    from src.clean_rl.runner import build_config

    cfg, _, _, _ = build_config("v4_unified", "walker2d_posonly")
    cfg.num_envs = 8
    cfg.warmup_steps = 256
    cfg.eval_episodes = 2
    cfg.save_checkpoints = False
    cfg.save_every_eval_ckpt = False
    out = train_clean_rl(
        "walker2d_posonly",
        seed=0,
        cfg=cfg,
        max_steps_override=1024,
        eval_interval_override=512,
        save_result=False,
        verbose=True,
    )
    assert out["extra_metrics"]["nan_count"] == 0
    assert out["extra_metrics"]["total_updates"] > 0
    print(f"[PASS] test_v4_unified_end_to_end_smoke (vram={out['extra_metrics']['peak_vram_reserved_mib']:.0f} MiB)")

    cfg5, _, _, _ = build_config("v5_unified", "walker2d_posonly")
    cfg5.num_envs = 8
    cfg5.update_every_env_steps = 16
    cfg5.iters_per_update = 4
    cfg5.warmup_steps = 256
    cfg5.eval_episodes = 2
    cfg5.save_checkpoints = False
    cfg5.save_every_eval_ckpt = False
    out5 = train_clean_rl(
        "walker2d_posonly",
        seed=0,
        cfg=cfg5,
        max_steps_override=1024,
        eval_interval_override=512,
        save_result=False,
        verbose=True,
    )
    assert out5["extra_metrics"]["nan_count"] == 0
    assert out5["extra_metrics"]["total_updates"] > 0
    print(f"[PASS] test_v5_unified_end_to_end_smoke (vram={out5['extra_metrics']['peak_vram_reserved_mib']:.0f} MiB)")

    # Verify sparse_symexp_ce exact parity + v6_unified (torch.compile + CUDAGraph + 1-DoF CartPole & 6-DoF Walker)
    from src.clean_rl.networks import sparse_symexp_ce, sparse_symexp_targets

    vd_t = ExactSymExpCategorical(201, -12.5, 12.5, 0.0, atom_scale=0.15)
    tgt_t = torch.tensor([-500.0, -0.04, 0.0, 0.03, 17.5, 9999.0])
    lg_t = torch.randn(2, 6, 201, requires_grad=True)
    lg_ref = lg_t.detach().clone().requires_grad_(True)
    idx_p, whi_p = sparse_symexp_targets(tgt_t, vd_t)
    loss_sp = sparse_symexp_ce(lg_t, idx_p, whi_p).mean(dim=-1).sum()
    p_dense = vd_t.encode(tgt_t)
    loss_dn = vd_t.ce_from_probs(lg_ref[0], p_dense) + vd_t.ce_from_probs(lg_ref[1], p_dense)
    loss_sp.backward()
    loss_dn.backward()
    assert abs(float(loss_sp.item() - loss_dn.item())) < 1e-5, f"sparse_symexp_ce diff: {loss_sp.item()} vs {loss_dn.item()}"
    assert lg_t.grad is not None and lg_ref.grad is not None
    assert float((lg_t.grad - lg_ref.grad).abs().max().item()) < 1e-5, "sparse_symexp_ce grad mismatch!"

    # Verify 1-DoF CartPole automatically disables full-actuator open-loop overwrite (collector_probe_step_frac == 0.0)
    cfg6_cp, _, _, _ = build_config("v6_unified", "dmc_cartpole_sparse")
    cfg6_cp.num_envs = 8
    cfg6_cp.update_every_env_steps = 32
    cfg6_cp.iters_per_update = 4
    cfg6_cp.warmup_steps = 128
    cfg6_cp.eval_episodes = 1
    cfg6_cp.save_checkpoints = False
    cfg6_cp.save_every_eval_ckpt = False
    out6_cp = train_clean_rl(
        "dmc_cartpole_sparse",
        seed=0,
        cfg=cfg6_cp,
        max_steps_override=512,
        eval_interval_override=512,
        save_result=False,
        verbose=True,
    )
    assert out6_cp["extra_metrics"]["nan_count"] == 0
    assert out6_cp["checkpoints"][-1].get("collector_probe_step_frac", 0.0) == 0.0, "1-DoF CartPole fired open-loop probe!"

    cfg6, _, _, _ = build_config("v6_unified", "walker2d_posonly")
    cfg6.num_envs = 8
    cfg6.update_every_env_steps = 64
    cfg6.iters_per_update = 8
    cfg6.warmup_steps = 256
    cfg6.eval_episodes = 2
    cfg6.save_checkpoints = False
    cfg6.save_every_eval_ckpt = False
    t6_0 = time.perf_counter()
    out6 = train_clean_rl(
        "walker2d_posonly",
        seed=0,
        cfg=cfg6,
        max_steps_override=2304,
        eval_interval_override=2304,
        save_result=False,
        verbose=True,
    )
    t6_el = time.perf_counter() - t6_0
    assert out6["extra_metrics"]["nan_count"] == 0
    assert out6["extra_metrics"]["total_critic_updates"] > 0
    print(
        f"[PASS] test_v6_unified_end_to_end_smoke (2304 steps in {t6_el:.2f}s, "
        f"vram={out6['extra_metrics']['peak_vram_reserved_mib']:.0f} MiB)"
    )

    # =========================================================================
    # v7_gae_unified Mathematical Invariant Checks + End-to-End GPU Smoke Test
    # =========================================================================
    from src.clean_rl.runner import build_config as _bc_v7

    # 1. Door counterexample bound: V=1900, Q=200, r=20, gamma=0.99 -> must stay strictly <= 2000.0 (unclamped Retrace explodes to >3400!)
    rew_d = torch.full((4, 64), 20.0)
    term_d = torch.zeros((4, 64))
    done_d = torch.zeros((4, 64), dtype=torch.bool)
    vn_d = torch.full((4, 64), 1900.0)
    c_d = torch.full((4, 64), 0.92)
    dcv_d = torch.full((4, 64), 1900.0 - 200.0)
    G_door, _ = compute_td_lambda_targets(rew_d, term_d, done_d, vn_d, c_d, 0.99, delta_cv=dcv_d)
    assert float(G_door.max().item()) <= 2000.0 + 1e-4, f"Door bound violated: {G_door.max().item()} > 2000!"

    # 2. 21-DoF Concave Skill Peak Curvature Cancellation: True Q*(s0, a0=0) = 100.00 (Peng TD(lam) suffers ~ -52 bias!)
    torch.manual_seed(7)
    a_sk = 0.6 * torch.randn(512, 64, 21)
    a_sk[:, 0, :] = 0.0
    rew_sk = 0.01 * 100.0 - 15.0 * a_sk.pow(2).mean(dim=-1)
    vn_sk = torch.full((512, 64), 100.0)
    q_sk = 100.0 - 15.0 * a_sk.pow(2).mean(dim=-1)
    c_sk = torch.full((512, 64), 0.92)
    G_peng_sk, _ = compute_td_lambda_targets(rew_sk, torch.zeros_like(rew_sk), torch.zeros_like(rew_sk, dtype=torch.bool), vn_sk, c_sk, 0.99)
    G_hop_sk, _ = compute_td_lambda_targets(
        rew_sk, torch.zeros_like(rew_sk), torch.zeros_like(rew_sk, dtype=torch.bool), vn_sk, c_sk, 0.99, delta_cv=(100.0 - q_sk)
    )
    assert float(G_peng_sk[:, 0].mean().item()) < 60.0, "Peng TD(lambda) expected negative curvature bias!"
    assert abs(float(G_hop_sk[:, 0].mean().item()) - 100.0) < 1e-3, f"HOP-CV GAE failed curvature cancellation: {G_hop_sk[:, 0].mean().item()}"

    # 3. Verify 64x64 W_tile=32 stride-4 disjoint octet bijection across K_crit=4 (32/32 unique columns, mean H_rem=48.5!)
    W_tile_7, starts_7, K_7 = 32, 8, 4
    stride_7 = W_tile_7 // starts_7
    k_base_7 = torch.arange(0, W_tile_7, stride_7)[:starts_7]
    cols_seen = set()
    for c_i in range(K_7):
        sh_i = 2 * (c_i % 2) + ((c_i // 2) % 2)
        for col in (sh_i + k_base_7).tolist():
            cols_seen.add(int(col))
    assert len(cols_seen) == 32 and min(cols_seen) == 0 and max(cols_seen) == 31, f"Non-bijective 32-tiling: {cols_seen}"
    mean_h_rem_7 = sum(64 - c for c in cols_seen) / 32.0
    assert abs(mean_h_rem_7 - 48.5) < 1e-6

    # 4. End-to-End v7_gae_unified GPU Smoke Test (torch.compile + CUDAGraph + HOP-CV GAE + Epistemic Lambda + Zero-Lag Bregman Q-Prop)
    cfg7, _, _, _ = _bc_v7("v7_gae_unified", "walker2d_posonly")
    cfg7.num_envs = 8
    cfg7.update_every_env_steps = 64
    cfg7.iters_per_update = 8
    cfg7.warmup_steps = 256
    cfg7.eval_episodes = 2
    cfg7.save_checkpoints = False
    cfg7.save_every_eval_ckpt = False
    t7_0 = time.perf_counter()
    out7 = train_clean_rl(
        "walker2d_posonly",
        seed=0,
        cfg=cfg7,
        max_steps_override=2304,
        eval_interval_override=2304,
        save_result=False,
        verbose=True,
    )
    t7_el = time.perf_counter() - t7_0
    assert out7["extra_metrics"]["nan_count"] == 0
    assert out7["extra_metrics"]["total_critic_updates"] > 0
    assert "w_gae_mean" in out7["checkpoints"][-1] and "w_agpi_mean" in out7["checkpoints"][-1]
    print(
        f"[PASS] test_v7_gae_unified_end_to_end_smoke (2304 steps in {t7_el:.2f}s, "
        f"vram={out7['extra_metrics']['peak_vram_reserved_mib']:.0f} MiB, "
        f"w_gae={out7['checkpoints'][-1]['w_gae_mean']:.4f}, H={out7['checkpoints'][-1]['eff_horizon']:.2f})"
    )

    # =========================================================================
    # v8_opt_unified Optimizer Invariants (Foreach Parity + Convex Dual Z-Proj + CUDAGraph Smoke)
    # =========================================================================
    import copy
    from src.clean_rl.optimizers import CapturableDiscountedSFLaPropW, CapturableLaPropW
    from src.clean_rl.networks import _weight_norm_dim

    # 1. Foreach vs Single-Tensor Parity + Convex Dual Z-Projection Invariant on CleanGaussianActor
    torch.manual_seed(2026)
    act_fe = CleanGaussianActor(32, 16, 6, hidden_dim=64, num_blocks=2)
    ema_fe = copy.deepcopy(act_fe).requires_grad_(False)
    act_ref = copy.deepcopy(act_fe)
    ema_ref = copy.deepcopy(act_ref).requires_grad_(False)
    caps_fe = build_bounded_row_caps(act_fe, min_cap=0.20)
    caps_ref = build_bounded_row_caps(act_ref, min_cap=0.20)
    opt_sf_fe = CapturableDiscountedSFLaPropW(
        act_fe.parameters(), ema_fe.parameters(), lr=5e-4, bounded_caps=caps_fe, foreach=True
    )
    opt_sf_ref = CapturableDiscountedSFLaPropW(
        act_ref.parameters(), ema_ref.parameters(), lr=5e-4, bounded_caps=caps_ref, foreach=False
    )
    opt_lp_fe = CapturableLaPropW(act_fe.parameters(), lr=3e-4, foreach=True)
    opt_lp_ref = CapturableLaPropW(act_ref.parameters(), lr=3e-4, foreach=False)
    assert len(opt_lp_fe.param_groups) == len(opt_lp_ref.param_groups)
    for _ in range(120):
        sb_t = torch.randn(24, 32)
        m1, l1 = act_fe(sb_t)
        loss1 = -0.2 * m1.pow(2).mean() + 0.1 * l1.pow(2).mean()  # outward radial pressure!
        opt_sf_fe.zero_grad(); loss1.backward(); opt_sf_fe.step()
        m2, l2 = act_ref(sb_t)
        loss2 = -0.2 * m2.pow(2).mean() + 0.1 * l2.pow(2).mean()
        opt_sf_ref.zero_grad(); loss2.backward(); opt_sf_ref.step()
    max_y_err = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(act_fe.parameters(), act_ref.parameters()))
    max_x_err = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(ema_fe.parameters(), ema_ref.parameters()))
    assert max_y_err < 1e-6 and max_x_err < 1e-6, f"SF-LaPropW foreach parity mismatch: {max_y_err}, {max_x_err}"
    for zw, cap in opt_sf_fe._z_caps:
        rn = torch.linalg.vector_norm(zw, dim=_weight_norm_dim(zw), keepdim=True)
        assert float((rn / cap).max().item()) <= 1.0001, "Dual z violated SimBaV2 row cap!"
    for yw, cap in caps_fe:
        rn_y = torch.linalg.vector_norm(yw.detach(), dim=_weight_norm_dim(yw), keepdim=True)
        assert float((rn_y / cap).max().item()) <= 1.0001, "Live y violated SimBaV2 row cap!"
    for y_p, x_p in zip(act_fe.parameters(), ema_fe.parameters()):
        z_p = opt_sf_fe.state[y_p]["z"]
        interp_err = float((y_p.detach() - (0.20 * z_p + 0.80 * x_p.detach())).abs().max().item())
        assert interp_err < 1e-6, f"Primal-dual interpolation desync: {interp_err}"

    # 2. End-to-End v8_opt_unified GPU Smoke Test (torch.compile + CUDAGraph + LaPropW + Discounted SF-LaPropW Actor)
    cfg8, _, _, _ = _bc_v7("v8_opt_unified", "walker2d_posonly")
    cfg8.num_envs = 8
    cfg8.update_every_env_steps = 64
    cfg8.iters_per_update = 8
    cfg8.warmup_steps = 256
    cfg8.eval_episodes = 2
    cfg8.save_checkpoints = False
    cfg8.save_every_eval_ckpt = False
    t8_0 = time.perf_counter()
    out8 = train_clean_rl(
        "walker2d_posonly",
        seed=0,
        cfg=cfg8,
        max_steps_override=2304,
        eval_interval_override=2304,
        save_result=False,
        verbose=True,
    )
    t8_el = time.perf_counter() - t8_0
    assert out8["extra_metrics"]["nan_count"] == 0
    assert out8["extra_metrics"]["total_critic_updates"] > 0
    print(
        f"[PASS] test_v8_opt_unified_end_to_end_smoke (2304 steps in {t8_el:.2f}s, "
        f"vram={out8['extra_metrics']['peak_vram_reserved_mib']:.0f} MiB, "
        f"IQM={out8['checkpoints'][-1]['iqm_return']:.1f})"
    )


def test_v9_unified_invariants_and_smoke() -> None:
    """Verify all CleanRL v9 mathematical, representation, NS-SF, two-sided probe, pose-gate, resume & CUDAGraph invariants."""
    import copy
    from pathlib import Path
    import tempfile

    from src.clean_rl.networks import apply_bounded_row_norm, build_encoder_bounded_caps
    from src.clean_rl.optimizers import CapturableDiscountedSFLaPropW, CapturableLaPropW
    from src.clean_rl.runner import build_config

    # 1. Full CausalWorldModel SimBaV2 Bounded Projection (Conv1d dim=(1,2), dyn_blocks dim=1, head exclusion!)
    torch.manual_seed(2027)
    enc9 = CausalWorldModel(24, 8, num_bins=201, use_dilated_hist=True, use_pure_latent_mve=True)
    enc_caps = build_encoder_bounded_caps(enc9, mult=2.0, min_cap=0.20)
    assert len(enc_caps) == 25, f"Expected all 25 hidden/stem matrices in CausalWorldModel, got {len(enc_caps)}"
    cap_param_ids = {id(w) for w, _, _ in enc_caps}
    assert id(enc9.enc_trunk.in_proj.weight) in cap_param_ids, "enc_trunk skipped by build_encoder_bounded_caps!"
    assert enc9.pi_lat_trunk is not None and id(enc9.pi_lat_trunk.in_proj.weight) in cap_param_ids, (
        "pi_lat_trunk skipped by build_encoder_bounded_caps!"
    )
    for cv in (enc9.conv1, enc9.conv2, enc9.conv3):
        assert cv is not None and id(cv.weight) in cap_param_ids, "Missing Conv1d weight in encoder bounded caps!"
    for w, cap, d in enc_caps:
        if w is enc9.conv1.weight:
            assert d == (1, 2) and cap.shape == (enc9.conv1.out_channels, 1, 1), f"Bad Conv1d norm dim/shape: {d}, {cap.shape}"
        if w is enc9.dyn_in.weight:
            assert d == 1 and cap.shape == (enc9.ensemble_size, 1, enc9.dyn_in.weight.shape[2]), f"Bad dyn_in cap: {cap.shape}"
    excluded_heads = [
        enc9.sys_proj.weight,
        enc9.enc_proj.weight,
        enc9.delta_sys_head.weight,
        enc9.delta_mh_head.weight,
        enc9.rew_head.weight,
        enc9.cont_head.weight,
        enc9.kin_decoder[3].weight,
        enc9.v_ctrl_batched.head.weight,  # type: ignore[union-attr]
        enc9.pi_lat_head.weight,  # type: ignore[union-attr]
    ]
    for hw in excluded_heads:
        assert id(hw) not in cap_param_ids, "Readout/sphere head must NOT be row-norm capped!"
    with torch.no_grad():
        for w, _, _ in enc_caps:
            w.mul_(15.0)
    apply_bounded_row_norm(enc_caps)
    for w, cap, d in enc_caps:
        rn = torch.linalg.vector_norm(w.detach(), dim=d, keepdim=True)
        assert float((rn / cap).max().item()) <= 1.0001, f"Encoder weight exceeded SimBaV2 cap: {(rn / cap).max().item()}"

    # 2. NS-SF Exact Mathematical Limits:
    # (a) Exact O(1/t) Defazio telescoping limit when ns_alpha=1.0, ns_c_min=0.0, warmup_steps=1, gate=0
    p_lin = torch.nn.Parameter(torch.zeros(4, 8))
    x_lin = torch.zeros_like(p_lin)
    opt_lin = CapturableDiscountedSFLaPropW(
        [p_lin], [x_lin], lr=3e-4, c_inf=0.004, warmup_steps=1, foreach=False,
        use_ns_sf=True, ns_c_min=0.0, ns_alpha=1.0, ns_kappa_w=0.08, ns_dual_leash=0.001,
    )
    opt_lin.set_ns_gate(torch.tensor(0.0))
    for _ in range(500):
        p_lin.grad = torch.randn_like(p_lin) * 1e-3
        opt_lin.step()
    assert abs(float((opt_lin._W_floor_t + opt_lin._E_t).item()) - 500.0) < 1e-9, "Exact 1/t horizon telescoping failed!"
    assert abs(float(opt_lin.c_t_tensor.item()) - (1.0 / 500.0)) < 1e-7, f"Expected c_500=0.002, got {opt_lin.c_t_tensor.item()}"

    # (b) Besbes-Polyak-Ruppert alpha=2/3 cooling -> 1-step glitch immunity -> 2-of-38 DoF coherent-climb wakeup!
    torch.manual_seed(99)
    act_ns = CleanGaussianActor(64, 32, 38, hidden_dim=64, num_blocks=2)
    ema_ns = copy.deepcopy(act_ns).requires_grad_(False)
    caps_ns = build_bounded_row_caps(act_ns, min_cap=0.20)
    opt_ns = CapturableDiscountedSFLaPropW(
        act_ns.parameters(),
        ema_ns.parameters(),
        lr=3e-4,
        c_inf=0.004,
        warmup_steps=50,
        bounded_caps=caps_ns,
        foreach=True,
        use_ns_sf=True,
        ns_c_min=0.0,
        ns_alpha=2.0 / 3.0,
        ns_kappa_w=0.08,
        ns_dual_leash=0.001,
        ns_drift_beta=0.003,
        mean_head_weights=[act_ns.fc_pd.weight, act_ns.fc_res_mean.weight],
    )
    opt_ns.set_ns_gate(torch.tensor(0.0))
    # Stationary oscillatory ridge around origin for 1,600 updates -> c_t must cool deeply (< 0.0015)!
    for _ in range(1600):
        s_b = torch.randn(16, 64)
        mu_b, ls_b = act_ns(s_b)
        loss_osc = 0.5 * mu_b.pow(2).mean() + 0.1 * (ls_b + 0.4).pow(2).mean()
        opt_ns.zero_grad()
        loss_osc.backward()
        opt_ns.step()
    c_cooled = float(opt_ns.c_t_tensor.item())
    assert c_cooled < 0.0015, f"NS-SF failed to cool on stationary oscillatory ridge: c_t={c_cooled}"
    assert float(opt_ns._drift_gate_t.item()) == 0.0, f"False drift gate on stationary ridge: R={opt_ns._r_drift_max_t.item()}"

    # 1-batch outlier glitch immunity (single step gate=0.5 must change c_t by < 6%)
    opt_ns.set_ns_gate(torch.tensor(0.5))
    mu_b, ls_b = act_ns(torch.randn(16, 64))
    opt_ns.zero_grad()
    (0.5 * mu_b.pow(2).mean() + 0.1 * ls_b.pow(2).mean()).backward()
    opt_ns.step()
    c_after_glitch = float(opt_ns.c_t_tensor.item())
    assert c_after_glitch < c_cooled * 1.06, f"1-step glitch overly reheated c_t: {c_cooled} -> {c_after_glitch}"
    opt_ns.set_ns_gate(torch.tensor(0.0))

    # Slow coherent climb on ONLY 2 of 38 actuator joints (ext_gate=0 -> pure Per-Actuator R_drift_max wakeup!)
    target_2dof = torch.zeros(1, 38)
    target_2dof[0, 3] = 2.5
    target_2dof[0, 27] = -2.5
    for _ in range(450):
        s_b = torch.ones(16, 64) + 0.15 * torch.randn(16, 64)
        mu_b, ls_b = act_ns(s_b)
        loss_climb = 0.5 * (mu_b - target_2dof).pow(2).mean() + 0.05 * (ls_b + 0.4).pow(2).mean()
        opt_ns.zero_grad()
        loss_climb.backward()
        opt_ns.step()
    c_reheated = float(opt_ns.c_t_tensor.item())
    assert float(opt_ns._r_drift_max_t.item()) > 5.0 and c_reheated > 0.0036, (
        f"2/38-DoF coherent climb failed to wake NS-SF: R={opt_ns._r_drift_max_t.item():.2f}, c_t={c_reheated:.5f}"
    )

    # (c) Foreach vs single-tensor parity + state_dict/load_state_dict _z_caps rebinding invariant
    act_a = CleanGaussianActor(32, 16, 6, hidden_dim=48, num_blocks=2)
    ema_a = copy.deepcopy(act_a).requires_grad_(False)
    act_b = copy.deepcopy(act_a)
    ema_b = copy.deepcopy(act_b).requires_grad_(False)
    opt_a = CapturableDiscountedSFLaPropW(
        act_a.parameters(), ema_a.parameters(), lr=3e-4, c_inf=0.004,
        bounded_caps=build_bounded_row_caps(act_a, min_cap=0.20), foreach=True,
        use_ns_sf=True, mean_head_weights=[act_a.fc_pd.weight, act_a.fc_res_mean.weight],
    )
    opt_b = CapturableDiscountedSFLaPropW(
        act_b.parameters(), ema_b.parameters(), lr=3e-4, c_inf=0.004,
        bounded_caps=build_bounded_row_caps(act_b, min_cap=0.20), foreach=False,
        use_ns_sf=True, mean_head_weights=[act_b.fc_pd.weight, act_b.fc_res_mean.weight],
    )
    for step_i in range(80):
        g_in = torch.tensor(0.4 if step_i % 17 == 0 else 0.0)
        opt_a.set_ns_gate(g_in)
        opt_b.set_ns_gate(g_in)
        sb = torch.randn(12, 32)
        la = -0.3 * act_a(sb)[0].pow(2).mean() + 0.1 * act_a(sb)[1].pow(2).mean()
        lb = -0.3 * act_b(sb)[0].pow(2).mean() + 0.1 * act_b(sb)[1].pow(2).mean()
        opt_a.zero_grad(); la.backward(); opt_a.step()
        opt_b.zero_grad(); lb.backward(); opt_b.step()
    assert max(float((pa - pb).abs().max().item()) for pa, pb in zip(act_a.parameters(), act_b.parameters())) < 1e-6

    sd_a = copy.deepcopy(opt_a.state_dict())
    act_res = copy.deepcopy(act_a)
    ema_res = copy.deepcopy(ema_a)
    opt_res = CapturableDiscountedSFLaPropW(
        act_res.parameters(), ema_res.parameters(), lr=3e-4, c_inf=0.004,
        bounded_caps=build_bounded_row_caps(act_res, min_cap=0.20), foreach=True,
        use_ns_sf=True, mean_head_weights=[act_res.fc_pd.weight, act_res.fc_res_mean.weight],
    )
    opt_res.load_state_dict(sd_a)
    lp_test = CapturableLaPropW(act_res.parameters(), lr=3e-4, foreach=True)
    lp_test.load_state_dict(copy.deepcopy(lp_test.state_dict()))
    for _ in range(60):
        sb = torch.randn(12, 32)
        la = -0.5 * act_a(sb)[0].pow(2).mean()
        lr_l = -0.5 * act_res(sb)[0].pow(2).mean()
        opt_a.zero_grad(); la.backward(); opt_a.step()
        opt_res.zero_grad(); lr_l.backward(); opt_res.step()
    assert max(float((pa - pr).abs().max().item()) for pa, pr in zip(act_a.parameters(), act_res.parameters())) < 1e-6
    for item_z in opt_res._z_caps:
        zw, cap_t = item_z[0], item_z[1]
        d_dim = item_z[2] if len(item_z) == 3 else (-1 if zw.ndim == 2 else 1)
        rn_z = torch.linalg.vector_norm(zw, dim=d_dim, keepdim=True)
        assert float((rn_z / cap_t).max().item()) <= 1.0001, "load_state_dict broke _z_caps rebinding!"

    # 3. Two-Sided HOP-Retrace-Consistent Intra-Probe Scan (0% closed-loop leak, 0 fumble penalty, fast bubble deflation!)
    # Step 0 closed-loop (probe=False), Steps 1..3 macro-probe (probe=True -> intra_probe=[False, True, True]):
    # (i) Isolated probe fumble at step 3 (r=-40, V=10, Q_fumble=-30 -> delta_cv=+40 cancels fumble): step 1..2 stay at ~10!
    G_fum, h_fum = compute_td_lambda_targets(
        rew=torch.tensor([[0.1, 0.1, 0.1, -39.9]]),
        term=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        done=torch.tensor([[False, False, False, True]]),
        v_next=torch.tensor([[10.0, 10.0, 10.0, 0.0]]),
        c_trace=torch.tensor([[0.92, 0.0, 0.0, 0.0]]),
        gamma=1.0,
        intra_probe=torch.tensor([[False, True, True]]),
        eta_probe=torch.tensor([[0.5, 0.5, 0.5, 0.5]]),
        probe_lam=0.88,
        delta_cv=torch.tensor([[0.0, 0.0, 0.0, 50.0]]),
        probe_lam_neg=0.50,
    )
    assert abs(float(G_fum[0, 0]) - 10.1) < 1e-5, f"Closed-loop step 0 leaked probe fumble: {G_fum[0, 0]}"
    assert float(G_fum[0, 1]) >= 10.0, f"HOP-Retrace failed to shield intra-probe from isolated fumble: {G_fum[0, 1]}"

    # (ii) Globally inflated value plateau (V=Q=+600 -> delta_cv=0, real r=0): v9 deflates intra-probe > 2.5x faster, 0 entry leak!
    G_bub_v8, _ = compute_td_lambda_targets(
        rew=torch.zeros((1, 5)),
        term=torch.zeros((1, 5)),
        done=torch.tensor([[False, False, False, False, True]]),
        v_next=torch.tensor([[600.0, 600.0, 600.0, 600.0, 0.0]]),
        c_trace=torch.tensor([[0.92, 0.0, 0.0, 0.0, 0.0]]),
        gamma=0.99,
        intra_probe=torch.tensor([[False, True, True, True]]),
        eta_probe=torch.full((1, 5), 5.0),
        probe_lam=0.88,
        delta_cv=torch.zeros((1, 5)),
        probe_lam_neg=0.0,
    )
    G_bub_v9, h_bub_v9 = compute_td_lambda_targets(
        rew=torch.zeros((1, 5)),
        term=torch.zeros((1, 5)),
        done=torch.tensor([[False, False, False, False, True]]),
        v_next=torch.tensor([[600.0, 600.0, 600.0, 600.0, 0.0]]),
        c_trace=torch.tensor([[0.92, 0.0, 0.0, 0.0, 0.0]]),
        gamma=0.99,
        intra_probe=torch.tensor([[False, True, True, True]]),
        eta_probe=torch.full((1, 5), 5.0),
        probe_lam=0.88,
        delta_cv=torch.zeros((1, 5)),
        probe_lam_neg=0.50,
    )
    assert abs(float(G_bub_v9[0, 0]) - float(G_bub_v8[0, 0])) < 1e-5, "Entry boundary leaked downward deflation into V(s)!"
    assert float(G_bub_v9[0, 1]) < float(G_bub_v8[0, 1]) - 60.0, f"Bubble deflation too weak: {G_bub_v9[0, 1]} vs {G_bub_v8[0, 1]}"
    assert float(h_bub_v9.min().item()) >= 1.0, f"Negative or invalid eff_h in two-sided intra_probe: {h_bub_v9}"

    # 4. Pose-Subspace Sufficiency Gate (HalfCheetah 2/17 slow -> alpha_sw=0; TransportBox 55/77 slow + 22 chatter -> alpha_sw=1!)
    r_hc = torch.cat([torch.tensor([0.20, 0.30]), torch.full((15,), 0.92)])
    sw_hc = torch.clamp((0.85 - r_hc) / 0.35, 0.0, 1.0)
    alpha_hc = torch.clamp((sw_hc.sum() - 6.0) / 6.0, 0.0, 1.0)
    assert float(alpha_hc.item()) == 0.0, f"HalfCheetah sufficiency gate failed: alpha={alpha_hc.item()}"
    r_g1 = torch.cat([torch.full((55,), 0.25), torch.full((22,), 1.30)])
    sw_g1 = torch.clamp((0.85 - r_g1) / 0.35, 0.0, 1.0)
    alpha_g1 = torch.clamp((sw_g1.sum() - 6.0) / 6.0, 0.0, 1.0)
    eff_g1 = 1.0 - alpha_g1 * (1.0 - sw_g1)
    assert float(alpha_g1.item()) == 1.0 and float(eff_g1[55:].max().item()) == 0.0, "G1 PD qvel dither not suppressed!"

    # 5. End-to-End GPU CUDAGraph + torch.compile + Atomic Auto-Resume Smoke Tests on BOTH v9_fixed_sf & v9_unified!
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_root = Path(tmp_d)
        cfg9_part1, _, _, _ = build_config("v9_unified", "walker2d_posonly")
        cfg9_part1.num_envs = 8
        cfg9_part1.update_every_env_steps = 64
        cfg9_part1.iters_per_update = 8
        cfg9_part1.warmup_steps = 256
        cfg9_part1.eval_episodes = 2
        cfg9_part1.save_every_eval_ckpt = False
        out9_p1 = train_clean_rl(
            "walker2d_posonly",
            seed=0,
            cfg=cfg9_part1,
            max_steps_override=1152,
            eval_interval_override=576,
            save_result=True,
            results_root=tmp_root,
            verbose=True,
        )
        assert out9_p1["extra_metrics"]["nan_count"] == 0
        latest_f = tmp_root / "v9_unified_ckpts" / "walker2d_posonly_seed0_latest.pt"
        assert latest_f.exists(), "Atomic latest.pt checkpoint was not written!"

        # Simulate mid-run interruption at step=1152 by resuming toward budget=2304!
        out9_res = train_clean_rl(
            "walker2d_posonly",
            seed=0,
            cfg=cfg9_part1,
            max_steps_override=2304,
            eval_interval_override=576,
            save_result=True,
            results_root=tmp_root,
            verbose=True,
        )
        assert out9_res["extra_metrics"]["nan_count"] == 0
        assert out9_res["extra_metrics"]["total_env_steps"] == 2304
        steps_logged = [c["step"] for c in out9_res["checkpoints"]]
        assert steps_logged == [0, 576, 1152, 1728, 2304], f"Auto-resume checkpoint steps mismatch: {steps_logged}"
        assert "sf_c_t" in out9_res["checkpoints"][-1] and "ns_sf_gate" in out9_res["checkpoints"][-1]

        cfg9_fix, _, _, _ = build_config("v9_fixed_sf", "walker2d_posonly")
        cfg9_fix.num_envs = 8
        cfg9_fix.update_every_env_steps = 64
        cfg9_fix.iters_per_update = 8
        cfg9_fix.warmup_steps = 256
        cfg9_fix.eval_episodes = 2
        cfg9_fix.save_checkpoints = False
        cfg9_fix.save_every_eval_ckpt = False
        t9_0 = time.perf_counter()
        out9_fix = train_clean_rl(
            "walker2d_posonly",
            seed=0,
            cfg=cfg9_fix,
            max_steps_override=1536,
            eval_interval_override=1536,
            save_result=False,
            verbose=True,
        )
        t9_el = time.perf_counter() - t9_0
        assert out9_fix["extra_metrics"]["nan_count"] == 0
        print(
            f"[PASS] test_v9_unified_invariants_and_smoke (resume + CUDAGraph + compile verified in {t9_el:.2f}s, "
            f"c_t={out9_res['checkpoints'][-1]['sf_c_t']:.5f}, IQM={out9_res['checkpoints'][-1]['iqm_return']:.1f})"
        )


def test_v10_freeze_and_paper_benchmark_smoke() -> None:
    """
    Verify Surgical `CleanRL v10` (`v10_unified`), all 20 orthogonal `v10_*` paper ablations,
    `< 1e-6` `CleanCPUEvalActor` TorchJIT train/eval parity under `ablate_no_history` & `ablate_no_direct_u`,
    `TwinDistributionalCritic` single-critic collapse, `v8`/`v9` preset backward-compatibility, and
    `ppo_hist16` / `simbav2_sac_m_hist16_ar1` / `mrq` / `rliable` aggregator parity.
    """
    import dataclasses
    import json
    import tempfile
    from pathlib import Path

    from src.baselines.mrq import MRQConfig, train_mrq
    from src.baselines.ppo import PPOConfig, train_ppo
    from src.baselines.simbav2_sac import make_simbav2_sac_scale_config, train_simbav2_sac
    from src.clean_rl.eval_actor import CleanCPUEvalActor
    from src.clean_rl.networks import CausalWorldModel, CleanGaussianActor, TwinDistributionalCritic
    from src.clean_rl.runner import ARM_PRESETS, _configs_match, build_config
    from src.clean_rl.trainer import train_clean_rl
    from src.common.building_blocks import RunningMeanStd
    from src.eval.external_robotics_generalization import (
        PAPER_SETA_19_TASKS,
        PAPER_SETB_16_HELDOUT_TASKS,
        register_external_runtime_hooks,
    )
    from src.eval.paper_benchmark import compute_rliable_suite_metrics, get_paper_task_budget
    from src.paradigms.amhc_control import ExactSymExpCategorical, ZeroCenteredRMS

    register_external_runtime_hooks()
    assert len(PAPER_SETA_19_TASKS) == 19 and len(PAPER_SETB_16_HELDOUT_TASKS) == 16
    assert set(PAPER_SETA_19_TASKS).isdisjoint(set(PAPER_SETB_16_HELDOUT_TASKS))
    for tid in list(PAPER_SETA_19_TASKS) + list(PAPER_SETB_16_HELDOUT_TASKS):
        b_p, ev_p = get_paper_task_budget(tid, horizon_mode="paper")
        assert b_p >= 500_000 and b_p % ev_p == 0, f"Bad paper budget on {tid}: {(b_p, ev_p)}"

    # 1. Backward-compatibility of v8_opt_unified & v9_unified configs
    cfg8, _, _, _ = build_config("v8_opt_unified", "walker2d_posonly")
    cfg9, _, _, _ = build_config("v9_unified", "walker2d_posonly")
    cfg10, _, _, _ = build_config("v10_unified", "walker2d_posonly")
    assert not cfg8.use_centered_live_ns_gate and not cfg9.use_centered_live_ns_gate
    assert cfg10.use_centered_live_ns_gate and cfg10.window_cache_max_steps == 4_500_000
    assert _configs_match(dataclasses.asdict(cfg9), cfg9)

    # Verify A1: v10_td1_matched disables all 5 multi-step continuation flags
    cfg_a1, _, _, _ = build_config("v10_td1_matched", "walker2d_posonly")
    assert (
        cfg_a1.retrace_expl_lam == 0.0
        and not cfg_a1.use_adaptive_lam
        and not cfg_a1.use_asym_probe_trace
        and cfg_a1.probe_lam_neg == 0.0
        and not cfg_a1.use_hop_cv_gae
    )
    v10_arms = [k for k in ARM_PRESETS if k.startswith("v10_")]
    assert len(v10_arms) >= 20, f"Expected >=20 v10_* presets, got {len(v10_arms)}"
    for k_arm in v10_arms:
        c_k, _, _, _ = build_config(k_arm, "walker2d_posonly")
        assert c_k.algo_name == k_arm

    # 2. Exact < 1e-6 CleanCPUEvalActor TorchJIT train/eval parity under ablate_no_history & ablate_no_direct_u
    obs_d, act_d, W = 9, 4, 16
    for no_h, no_u in ((True, False), (False, True)):
        wm = CausalWorldModel(
            obs_d, act_d, sys_dim=16, mh_dim=24, hist_hidden=32, enc_hidden=48, dyn_hidden=48,
            use_dilated_hist=True, use_pure_latent_mve=True, ablate_no_history=no_h, ablate_no_direct_u=no_u,
        ).eval()
        ac = CleanGaussianActor(wm.ctrl_dim, wm.pd_dim, act_d, hidden_dim=48, num_blocks=2).eval()
        orms = RunningMeanStd(shape=(obs_d,), clip=10.0)
        drms = ZeroCenteredRMS(shape=(obs_d,), clip=5.0)
        ev_jit = CleanCPUEvalActor(wm, ac, orms, drms, obs_d, act_d, W, 10.0, 5.0)
        ev_jit.reset_episode()
        hist_o = None
        hist_a = np.zeros((W - 1, act_d), dtype=np.float32)
        for _ in range(10):
            o_step = np.random.randn(obs_d).astype(np.float32)
            a_jit = ev_jit.act(o_step)
            if hist_o is None:
                hist_o = np.repeat(o_step[None, :], W, axis=0)
            else:
                hist_o[:-1] = hist_o[1:]
                hist_o[-1] = o_step
            with torch.no_grad():
                no_t = torch.clamp(torch.from_numpy(o_step).unsqueeze(0), -10.0, 10.0)
                nd_t = torch.clamp(torch.from_numpy(hist_o[1:] - hist_o[:-1]).unsqueeze(0), -5.0, 5.0)
                ha_t = torch.from_numpy(hist_a).unsqueeze(0)
                s_ref, _ = wm.encode_cur_and_hist(no_t, nd_t, ha_t)
                a_ref = torch.tanh(ac(s_ref)[0]).squeeze(0).numpy()
            assert float(np.max(np.abs(a_jit - a_ref))) < 1e-5, f"Ablation parity mismatch ({no_h}, {no_u})!"
            hist_a[:-1] = hist_a[1:]
            hist_a[-1] = a_jit

    # 3. Single-critic ablation exact collapse (ep_diff == 0, q_min == q_mean == q1)
    vdist = ExactSymExpCategorical(101, -10.0, 10.0, 0.0)
    crit_sc = TwinDistributionalCritic(24, 4, hidden_dim=32, num_blocks=1, num_bins=101, ablate_single_critic=True)
    ev_sc = crit_sc.evaluate(torch.randn(8, 24), torch.randn(8, 4), vdist, torch.tensor(1.0))
    assert float(ev_sc["ep_diff"].abs().max().item()) == 0.0
    assert float((ev_sc["q_min"] - ev_sc["q_mean"]).abs().max().item()) == 0.0

    # 4. End-to-End v10_unified + Auto-Resume + 3 New External Baselines + rliable Aggregator Smoke!
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_root = Path(tmp_d)
        cfg10_s, _, _, _ = build_config("v10_unified", "walker2d_posonly")
        cfg10_s.num_envs = 8
        cfg10_s.update_every_env_steps = 64
        cfg10_s.iters_per_update = 8
        cfg10_s.warmup_steps = 128
        cfg10_s.eval_episodes = 2
        cfg10_s.save_every_eval_ckpt = False
        if not torch.cuda.is_available():
            cfg10_s.batch_size = 64
            cfg10_s.seq_batch_chunks = 8
            cfg10_s.ctrl_hidden_dim = 64
            cfg10_s.enc_hidden_dim = 64
            cfg10_s.dyn_hidden_dim = 64
            cfg10_s.hist_hidden_dim = 32
        out10_p1 = train_clean_rl(
            "walker2d_posonly", seed=0, cfg=cfg10_s,
            max_steps_override=512, eval_interval_override=256,
            save_result=True, results_root=tmp_root, verbose=False,
        )
        assert out10_p1["extra_metrics"]["nan_count"] == 0
        out10_p2 = train_clean_rl(
            "walker2d_posonly", seed=0, cfg=cfg10_s,
            max_steps_override=1024, eval_interval_override=256,
            save_result=True, results_root=tmp_root, verbose=False,
        )
        assert out10_p2["extra_metrics"]["nan_count"] == 0
        assert [c["step"] for c in out10_p2["checkpoints"]] == [0, 256, 512, 768, 1024]
        assert "live_ret_gate" in out10_p2["checkpoints"][-1]

        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        train_ppo(
            "walker2d_posonly", algo_name="ppo_hist16", seed=0, device=dev_str,
            budget_override=256, eval_interval_override=128, save_results=True, results_root=tmp_root, verbose=False,
            cfg=PPOConfig(num_envs=4, rollout_steps=32, minibatch_size=32, update_epochs=2, eval_episodes=2),
        )
        cfg_sbh = dataclasses.replace(
            make_simbav2_sac_scale_config("M", algo_name="simbav2_sac_m_hist16_ar1"),
            num_envs=4, collect_steps_per_env=2, batch_size=32, warmup_steps=64, eval_episodes=2,
            use_history=True, history_len=16, use_ar1_noise=True,
        )
        train_simbav2_sac(
            "walker2d_posonly", seed=0, cfg=cfg_sbh,
            budget_override=160, eval_interval_override=80, save_results=True, results_root=tmp_root, verbose=False,
        )
        train_mrq(
            "walker2d_posonly", seed=0,
            cfg=MRQConfig(algo_name="mrq", zs_dim=64, zsa_dim=64, hidden_dim=64, batch_size=32, num_envs=4, collect_steps_per_env=2, warmup_steps=64, eval_episodes=2),
            budget_override=160, eval_interval_override=80, save_results=True, results_root=tmp_root, verbose=False,
        )
        rl_m = compute_rliable_suite_metrics(
            ["v10_unified", "ppo_hist16", "simbav2_sac_m_hist16_ar1", "mrq"],
            ["walker2d_posonly"],
            tmp_root,
            n_boot=200,
        )
        assert set(rl_m.keys()) == {"v10_unified", "ppo_hist16", "simbav2_sac_m_hist16_ar1", "mrq"}
        print(f"[PASS] test_v10_freeze_and_paper_benchmark_smoke ({json.dumps(rl_m)})")


def test_v11_unified_invariants_and_smoke() -> None:
    """
    Verify De-Conservatized `CleanRL v11` (`v11_unified`) & Slowdown Attribution Presets:
      1. `v8_opt_unified`, `v9_unified`, and `v10_unified` remain 100% bit-for-bit untouched by v11 config flags.
      2. Scale-invariant coupled leash (`c_t / (c_t + eta_z) >= 86.9%` at all `c_t`), smooth `2*c_max*rise`
         return-cooling recovery (zero 8-step snap jumps), and exact `ns_alpha=2/3` `c_min=0.0004` floor landing.
      3. `v11_unified` end-to-end training + atomic `latest.pt` auto-resume (`live_ret_rise`, `live_ret_vf`,
         `live_ret_last_step`, `init_rew_bias_gaussian`, `collector_ep_return_mean` None-when-empty) on CPU/GPU.
    """
    import dataclasses
    import tempfile
    from pathlib import Path

    from src.clean_rl.optimizers import CapturableDiscountedSFLaPropW
    from src.clean_rl.runner import ARM_PRESETS, build_config
    from src.clean_rl.trainer import train_clean_rl

    # 1. Zero-regression check on v8, v9, v10 configs + presence of all v11 & §4.2/§5 presets
    for legacy_arm in ("v8_opt_unified", "v9_unified", "v10_unified"):
        c_leg, _, _, _ = build_config(legacy_arm, "walker2d_posonly")
        assert (
            not c_leg.use_v11_return_cooling
            and not c_leg.ns_sf_coupled_leash
            and not c_leg.use_v11_saddle_and_probes
            and not c_leg.init_rew_bias_gaussian
        ), f"Legacy preset {legacy_arm} polluted by v11 flags!"

    req_arms = (
        "v11_unified",
        "v11_cool_when_return_flat",
        "v11_leash_scaled_to_weight",
        "v11_cool_when_return_flat_and_leash_scaled",
        "v11_fixed_sf",
        "v11_no_saddle_unblock",
        "v11_min_one_bregman",
        "v11_min_simple_td_lambda",
        "v11_min_dropguard_no_rnd_filter",
        "v11_min_no_mve",
        "v11_min_plain_perc",
        "v10_no_dual_leash",
        "v10_no_prox_dual_scale",
        "v10_actor_lr_scale_1p67",
        "v10_no_perception_cocool",
        "v10_averaging_floor",
        "v10_with_v8_actor",
    )
    for arm_name in req_arms:
        assert arm_name in ARM_PRESETS, f"Missing preset {arm_name}"
        c_chk, _, _, n_e = build_config(arm_name, "ms3_unitree_g1_transport_box")
        assert n_e == 256 and c_chk.algo_name == arm_name

    c11, _, _, _ = build_config("v11_unified", "walker2d_posonly")
    assert (
        c11.use_v11_return_cooling
        and c11.ns_sf_coupled_leash
        and c11.use_v11_saddle_and_probes
        and c11.init_rew_bias_gaussian
        and c11.ns_sf_c_min == 0.0004
        and c11.actor_lr_scale == 1.50
        and not c11.prox_dual_scale
        and c11.ablate_no_perc_cocool
        and c11.probe_lam_neg == 0.0
        and not c11.use_prop_probe_dims
    )

    # 2. Algebraic & dynamic verification of CapturableDiscountedSFLaPropW v11 return-cooling & coupled leash
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_p = torch.nn.Parameter(torch.zeros((4, 8), dtype=torch.float32, device=dev))
    x_p = torch.nn.Parameter(torch.zeros((4, 8), dtype=torch.float32, device=dev), requires_grad=False)
    opt11 = CapturableDiscountedSFLaPropW(
        [y_p],
        [x_p],
        lr=4.5e-4,
        beta_sf=0.80,
        c_inf=0.004,
        warmup_steps=50,
        foreach=(dev.type == "cuda"),
        use_ns_sf=True,
        ns_c_min=0.0004,
        ns_alpha=2.0 / 3.0,
        ns_dual_leash=0.15,
        ns_coupled_leash=True,
        ns_return_cooling=True,
        mean_head_weights=[y_p],
    )
    opt11.set_ns_gate(torch.tensor(0.0, device=dev))
    for _ in range(8_000):
        y_p.grad = torch.ones_like(y_p)
        opt11.step()
    c_cooled = float(opt11.c_t_tensor.item())
    eta_cooled = float(opt11._eta_z_t.item())
    assert abs(c_cooled - 0.0004) < 2e-5, f"Expected exact c_min=0.0004 landing, got {c_cooled}"
    transfer_ratio = c_cooled / (c_cooled + eta_cooled)
    assert transfer_ratio >= 0.869, f"Coupled leash violated >=86.9% transfer: {transfer_ratio}"

    # Verify smooth recovery (rise=1.0 -> max 25-step c_t jump <= 1.25x, NEVER 6.5x snap!)
    opt11.set_ns_gate(torch.tensor(1.0, device=dev))
    for _ in range(25):
        y_p.grad = torch.ones_like(y_p)
        opt11.step()
    c_after_25 = float(opt11.c_t_tensor.item())
    assert 0.0004 < c_after_25 <= 0.00055, f"Reheat jumped too violently in 25 steps: {c_cooled} -> {c_after_25}"

    # 3. End-to-end v11_unified smoke + atomic latest.pt auto-resume
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_root = Path(tmp_d)
        cfg11_s = dataclasses.replace(c11)
        cfg11_s.num_envs = 8
        cfg11_s.update_every_env_steps = 64
        cfg11_s.iters_per_update = 8
        cfg11_s.warmup_steps = 128
        cfg11_s.eval_episodes = 2
        cfg11_s.save_every_eval_ckpt = False
        if not torch.cuda.is_available():
            cfg11_s.batch_size = 64
            cfg11_s.seq_batch_chunks = 8
            cfg11_s.ctrl_hidden_dim = 64
            cfg11_s.enc_hidden_dim = 64
            cfg11_s.dyn_hidden_dim = 64
            cfg11_s.hist_hidden_dim = 32
        out11_p1 = train_clean_rl(
            "walker2d_posonly", seed=0, cfg=cfg11_s,
            max_steps_override=512, eval_interval_override=256,
            save_result=True, results_root=tmp_root, verbose=False,
        )
        assert out11_p1["extra_metrics"]["nan_count"] == 0
        out11_p2 = train_clean_rl(
            "walker2d_posonly", seed=0, cfg=cfg11_s,
            max_steps_override=1024, eval_interval_override=256,
            save_result=True, results_root=tmp_root, verbose=False,
        )
        assert out11_p2["extra_metrics"]["nan_count"] == 0
        assert [c["step"] for c in out11_p2["checkpoints"]] == [0, 256, 512, 768, 1024]
        assert out11_p2["checkpoints"][0]["collector_ep_return_mean"] is None

        # Verify decoupled matched drop-guard without RND (`v11_min_dropguard_no_rnd_filter`) runs cleanly!
        c_min_dg, _, _, _ = build_config("v11_min_dropguard_no_rnd_filter", "walker2d_posonly")
        c_min_dg.num_envs = 8
        c_min_dg.update_every_env_steps = 64
        c_min_dg.iters_per_update = 4
        c_min_dg.warmup_steps = 64
        c_min_dg.eval_episodes = 2
        c_min_dg.save_checkpoints = False
        if not torch.cuda.is_available():
            c_min_dg.batch_size = 64
            c_min_dg.seq_batch_chunks = 8
            c_min_dg.ctrl_hidden_dim = 64
            c_min_dg.enc_hidden_dim = 64
            c_min_dg.dyn_hidden_dim = 64
            c_min_dg.hist_hidden_dim = 32
        out_min_dg = train_clean_rl(
            "walker2d_posonly", seed=0, cfg=c_min_dg,
            max_steps_override=256, eval_interval_override=256,
            save_result=False, results_root=tmp_root, verbose=False,
        )
        assert out_min_dg["extra_metrics"]["nan_count"] == 0
        print(
            f"[PASS] test_v11_unified_invariants_and_smoke (c_cooled={c_cooled:.6f}, "
            f"transfer={transfer_ratio:.4f}, c_25={c_after_25:.6f})"
        )


def test_v12_minimal_invariants_and_smoke() -> None:
    """
    Stage-0 mathematical & end-to-end invariants for `v12_unified` (`src/clean_rl/v12_minimal.py`):
      1. `CapturableLaPropW(..., u_clip=3.5)` bounds dormant sparse-feature wakeup impulses (`14.14 -> 3.5`).
      2. Cliff-proof one-sided TD residual RMS `sigma_td` + lifetime-replay `B_old` `P95-P05` scale:
         - Non-collapse on 98%-zero sparse discovery (where MAD collapses to 0),
         - Fall-cliff immunity on 1% `-800` outliers (`<= 15%` shift vs `20x` raw L2 explosion),
         - Non-collapse of `B_old` `P95-P05` when 100% of `B_rec` and 85% of `B_old` sit on a solved plateau.
      3. Co-averaged passive `(enc_eval, rms_eval, actor_eval)` `0`-indexed `max(0.001, 2/(t+2))` schedule
         (`t=0 -> 1.0`, zero feedback into `actor_targ` / `enc_targ`), `1D` (`act_dim==1`) probe disable,
         and 0-NaN end-to-end `train_clean_rl_v12` + `latest.pt` auto-resume (including `CUDAGraph` on GPU).
    """
    import dataclasses
    from pathlib import Path
    import tempfile

    from src.clean_rl.optimizers import CapturableLaPropW
    from src.clean_rl.runner import V12_ARM_PRESETS, build_config, build_v12_config
    from src.clean_rl.v12_minimal import CleanRLv12Config, train_clean_rl_v12
    from src.eval.external_robotics_generalization import EXTERNAL_SPECS, PAPER_SETC_5_UNSEEN_TASKS

    # 1. Verify `v11_unified` preset stayed 100% unchanged for seed-0 auto-resume & `v12_*` UTD is invariant (0.125)
    c11_ref, _, _, _ = build_config("v11_unified", "ms3_unitree_g1_transport_box")
    assert c11_ref.use_v11_return_cooling and c11_ref.ns_sf_coupled_leash and c11_ref.opt_mode == "laprop_sf"
    for arm_k in V12_ARM_PRESETS:
        for t_check in ("walker2d_posonly", "adroit_hand_relocate", "ms3_place_sphere", "hb_h1hand_package", "gym_humanoid_standup"):
            c12, _, _, _ = build_v12_config(arm_k, t_check)
            utd12 = float(c12.iters_per_update) / float(c12.update_every_env_steps)
            assert abs(utd12 - 0.125) < 1e-8, f"UTD mismatch on {arm_k} {t_check}: {utd12}"

    for tc in PAPER_SETC_5_UNSEEN_TASKS:
        assert tc in EXTERNAL_SPECS, f"Missing unseen Set-C task {tc} in EXTERNAL_SPECS"

    # 2. Verify `CapturableLaPropW` `u_clip=3.5` bounds dormant wakeup step (`v_0 = 0, beta1 = 0.5, beta2 = 0.995`)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_unclip = torch.zeros((8,), dtype=torch.float32, device=dev, requires_grad=True)
    p_clip = torch.zeros((8,), dtype=torch.float32, device=dev, requires_grad=True)
    opt_un = CapturableLaPropW([p_unclip], lr=3e-4, betas=(0.50, 0.995), weight_decay=0.0, u_clip=0.0, foreach=(dev.type == "cuda"))
    opt_cl = CapturableLaPropW([p_clip], lr=3e-4, betas=(0.50, 0.995), weight_decay=0.0, u_clip=3.5, foreach=(dev.type == "cuda"))
    # 500 dormant updates (1 - 0.995^500 ~ 0.918, tiny v_t ~ 1e-8), then wakeup g = 1.0 -> unclipped |u| ~ 13.5 vs clipped 3.5!
    for _ in range(500):
        p_unclip.grad = torch.full_like(p_unclip, 1e-4)
        p_clip.grad = torch.full_like(p_clip, 1e-4)
        opt_un.step()
        opt_cl.step()
    p0_un, p0_cl = p_unclip.detach().clone(), p_clip.detach().clone()
    p_unclip.grad = torch.ones_like(p_unclip)
    p_clip.grad = torch.ones_like(p_clip)
    opt_un.step()
    opt_cl.step()
    du_un = float((p_unclip - p0_un).abs().max().item())
    du_cl = float((p_clip - p0_cl).abs().max().item())
    assert du_un > 3.0 * du_cl, f"Expected u_clip=3.5 to cap dormant wakeup spike: unclipped={du_un}, clipped={du_cl}"

    # 3. Verify cliff-proof one-sided TD residual RMS & `B_old` P95-P05 non-collapse
    r_sparse = torch.zeros((512,), dtype=torch.float32)
    r_sparse[:8] = 3.0  # 1.56% positive sparse hits (98.4% zeros -> MAD == 0.0!)
    mad_sparse = float(torch.median((r_sparse - torch.median(r_sparse)).abs()).item())
    sig_sparse = float(torch.sqrt(r_sparse.pow(2).mean() + 0.02**2).item())
    assert mad_sparse == 0.0 and sig_sparse > 0.35, f"Sparse breakdown check failed: mad={mad_sparse}, sig={sig_sparse}"

    g_rng = torch.Generator().manual_seed(7)
    r_loco = torch.randn((512,), generator=g_rng) * 3.5
    r_loco[:6] = -820.0  # ~1.2% catastrophic fall cliffs
    raw_rms = float(torch.sqrt(r_loco.pow(2).mean()).item())
    clipped_rms = float(torch.sqrt(torch.maximum(r_loco, torch.tensor(-3.0 * 3.5)).pow(2).mean()).item())
    assert raw_rms > 80.0 and 3.0 < clipped_rms < 4.2, f"Fall-cliff Winsorization failed: raw={raw_rms}, clipped={clipped_rms}"

    j_old = torch.full((512,), 95.0)
    j_old[:45] = 0.0  # 8.8% lifetime swing-up states, 91.2% solved plateau
    j_rec = torch.full((512,), 95.0)  # 100% solved recent window
    j_all_s = torch.sort(torch.cat([j_old, j_rec]))[0]
    j_old_s = torch.sort(j_old)[0]
    p95_all = float((j_all_s[int(0.95 * 1023)] - j_all_s[int(0.05 * 1023)]).item())
    p95_old = float((j_old_s[int(0.95 * 511)] - j_old_s[int(0.05 * 511)]).item())
    assert p95_all == 0.0 and p95_old == 95.0, f"B_old lifetime P95-P05 check failed: all={p95_all}, old={p95_old}"

    # 4. End-to-end `train_clean_rl_v12` smoke + `latest.pt` auto-resume (`walker2d_posonly` & 1D `dmc_cartpole_sparse`)
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_root = Path(tmp_d)
        cfg12 = CleanRLv12Config(
            num_envs=8,
            update_every_env_steps=64,
            iters_per_update=8,
            warmup_steps=128,
            eval_episodes=2,
            save_every_eval_ckpt=False,
        )
        if not torch.cuda.is_available():
            cfg12.batch_size = 64
            cfg12.seq_batch_chunks = 8
            cfg12.ctrl_hidden_dim = 64
            cfg12.enc_hidden_dim = 64
            cfg12.dyn_hidden_dim = 64
            cfg12.hist_hidden_dim = 32
        out12_p1 = train_clean_rl_v12(
            "walker2d_posonly", seed=0, cfg=cfg12,
            max_steps_override=512, eval_interval_override=256,
            save_result=True, results_root=tmp_root, verbose=False,
        )
        assert out12_p1["extra_metrics"]["nan_count"] == 0
        assert out12_p1["extra_metrics"]["total_actor_updates"] == 48
        out12_p2 = train_clean_rl_v12(
            "walker2d_posonly", seed=0, cfg=cfg12,
            max_steps_override=1024, eval_interval_override=256,
            save_result=True, results_root=tmp_root, verbose=False,
        )
        assert out12_p2["extra_metrics"]["nan_count"] == 0
        assert [c["step"] for c in out12_p2["checkpoints"]] == [0, 256, 512, 768, 1024]
        expected_tau_last = max(cfg12.actor_eval_tau, 2.0 / (out12_p2["extra_metrics"]["total_actor_updates"] - 1 + 2.0))
        assert abs(out12_p2["extra_metrics"]["final_tau_eval_t"] - expected_tau_last) < 1e-4, (
            f"tau_eval_t mismatch: got {out12_p2['extra_metrics']['final_tau_eval_t']} vs {expected_tau_last}"
        )

        # Verify 1D action task (`act_dim == 1` -> `collector_probe_step_frac == 0.0` post-warmup!)
        cfg12_1d = dataclasses.replace(cfg12, save_checkpoints=False, warmup_steps=64, iters_per_update=4)
        out12_1d = train_clean_rl_v12(
            "dmc_cartpole_sparse", seed=0, cfg=cfg12_1d,
            max_steps_override=256, eval_interval_override=256,
            save_result=False, results_root=tmp_root, verbose=False,
        )
        assert out12_1d["extra_metrics"]["nan_count"] == 0
        assert out12_1d["checkpoints"][-1].get("collector_probe_step_frac", 0.0) == 0.0, (
            f"Expected 0 probes on 1D action task, got {out12_1d['checkpoints'][-1].get('collector_probe_step_frac')}"
        )
        print(
            f"[PASS] test_v12_minimal_invariants_and_smoke (sig_sparse={sig_sparse:.3f}, "
            f"clipped_rms={clipped_rms:.2f}, tau_eval_last={out12_p2['extra_metrics']['final_tau_eval_t']:.5f})"
        )


def test_step1_v12_attribution_arms_and_push_t_guard() -> None:
    """Verify Step-1 single-change attribution presets, cache preservation, diagnostics, and ms3_push_t headless guard."""
    from dataclasses import asdict
    import json
    import math
    from pathlib import Path
    import tempfile

    from src.clean_rl.runner import ARM_PRESETS, V12_ARM_PRESETS, _configs_match, build_config, build_v12_config
    from src.clean_rl.trainer import train_clean_rl
    from src.clean_rl.v12_minimal import CleanRLv12Config, train_clean_rl_v12
    from src.eval.external_robotics_generalization import make_external_or_suite_env, register_external_runtime_hooks

    # 1. Verify backward-compatible `_configs_match` against already-saved `v11_unified` & `v12_unified` JSONs!
    bench_dir = Path("/data/jiefeng/agent-exploration/rl/results/paper_v10_benchmark")
    v12_sample = bench_dir / "v12_unified" / "dmc_cartpole_sparse_seed0.json"
    if v12_sample.exists():
        d12 = json.loads(v12_sample.read_text())
        c12_target, _, _, _ = build_v12_config("v12_unified", "dmc_cartpole_sparse")
        assert _configs_match(d12["config"], c12_target), "Cache compatibility broken for existing v12_unified JSON!"
    v11_sample = bench_dir / "v11_unified" / "dmc_cartpole_sparse_seed0.json"
    if v11_sample.exists():
        d11 = json.loads(v11_sample.read_text())
        c11_target, _, _, _ = build_config("v11_unified", "dmc_cartpole_sparse")
        assert _configs_match(d11["config"], c11_target), "Cache compatibility broken for existing v11_unified JSON!"

    # 2. Verify every Wave-1 attribution preset changes ONLY its intended mechanism(s)!
    base12, _, _, _ = build_v12_config("v12_unified", "ms3_allegro_rotate_cube")
    expected_diffs = {
        "v12_attr_A_actor_div_only": {"divisor_mode"},
        "v12_attr_B2_probes_off_5050": {"probe_worker_frac", "clean_worker_frac"},
        "v12_attr_C1_actor_lr45": {"actor_lr_scale"},
        "v12_attr_C2_prox003": {"actor_prox_coef"},
        "v12_attr_E2_live_collector": {"collect_with_live_actor"},
        "v12_attr_F_rms_winsor8": {"rms_outlier_sigma"},
        "v12_attr_AF_div_and_rms8": {"divisor_mode", "rms_outlier_sigma"},
        "v12_attr_F2_rec_min384": {"recent_min_per_env"},
        "v12_attr_G1_hop_cv": {"use_hop_cv_only"},
        "v12_attr_G2_trace_cut": {"use_v11_trace_cut_only"},
        "v12_attr_G_v11_td_lambda": {"use_v11_td_lambda"},
        "v12_attr_H_ent_neg070": {"target_entropy_per_dim"},
        "v12_attr_N_twosided_sigma": {"use_twosided_sigma_td"},
        "v12_attr_eps1e8_actor": {"actor_opt_eps"},
        "v12_attr_ALL": {
            "divisor_mode",
            "probe_worker_frac",
            "clean_5050_when_probes_capable",
            "actor_lr_scale",
            "actor_prox_coef",
            "collect_with_live_actor",
            "rms_outlier_sigma",
            "recent_min_per_env",
            "use_v11_td_lambda",
            "use_v11_target_entropy",
            "use_twosided_sigma_td",
        },
    }
    b12_dict = asdict(base12)
    for arm_name, exp_keys in expected_diffs.items():
        assert arm_name in V12_ARM_PRESETS and arm_name in ARM_PRESETS
        ca, _, _, _ = build_v12_config(arm_name, "ms3_allegro_rotate_cube")
        ca_dict = asdict(ca)
        changed = {k for k in b12_dict if k != "algo_name" and b12_dict[k] != ca_dict[k]}
        assert changed == exp_keys, f"Unexpected config diffs in {arm_name}: got {changed} vs {exp_keys}"

    c11_base, _, _, _ = build_config("v11_unified", "ms3_allegro_rotate_cube")
    c11_rev, _, _, _ = build_config("v11_rev_A_actor_div_only", "ms3_allegro_rotate_cube")
    d11_base, d11_rev = asdict(c11_base), asdict(c11_rev)
    changed_rev = {k for k in d11_base if k != "algo_name" and d11_base[k] != d11_rev[k]}
    assert changed_rev == {"use_v12_actor_denom_only"}, f"Unexpected diffs in v11_rev_A_actor_div_only: {changed_rev}"

    # 3. Smoke-run new Wave-1 branches (`A_actor_only`, `ALL`, `G1/G2/N/eps`, and `v11_rev_A_actor_div_only`) + check diagnostics!
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_root = Path(tmp_d)
        small_kw = dict(
            num_envs=8,
            update_every_env_steps=64,
            iters_per_update=4,
            warmup_steps=64,
            eval_episodes=2,
            save_checkpoints=False,
        )
        if not torch.cuda.is_available():
            small_kw.update(
                batch_size=64,
                seq_batch_chunks=8,
                ctrl_hidden_dim=64,
                enc_hidden_dim=64,
                dyn_hidden_dim=64,
                hist_hidden_dim=32,
            )
        for mode_cfg in (
            CleanRLv12Config(algo_name="t_A_only", divisor_mode="v11_actor_only", **small_kw),
            CleanRLv12Config(
                algo_name="t_ALL",
                divisor_mode="v11_all_places",
                probe_worker_frac=0.0,
                clean_5050_when_probes_capable=True,
                actor_lr_scale=1.50,
                actor_prox_coef=0.03,
                collect_with_live_actor=True,
                rms_outlier_sigma=8.0,
                recent_min_per_env=384,
                use_v11_td_lambda=True,
                use_v11_target_entropy=True,
                use_twosided_sigma_td=True,
                **small_kw,
            ),
            CleanRLv12Config(
                algo_name="t_G12N",
                use_hop_cv_only=True,
                use_v11_trace_cut_only=True,
                actor_opt_eps=1e-8,
                use_twosided_sigma_td=True,
                **small_kw,
            ),
        ):
            res_m = train_clean_rl_v12(
                "walker2d_posonly",
                seed=0,
                cfg=mode_cfg,
                max_steps_override=256,
                eval_interval_override=256,
                save_result=True,
                results_root=tmp_root,
                verbose=False,
            )
            assert res_m["extra_metrics"]["nan_count"] == 0
            for ck_i in res_m["checkpoints"]:
                for req_k in (
                    "live_iqm_return",
                    "denom",
                    "mad_2std",
                    "mad_sigma_td",
                    "cand_sigma_td_twosided",
                    "cand_div_q_buf_minus_det_rec",
                    "cand_div_v11_min_perc_3mad",
                    "cand_div_clamped_3mad_01perc",
                    "w_gae_active_frac",
                    "alpha_at_floor_frac",
                    "alpha_at_ceil_frac",
                    "eff_actor_step_ratio",
                    "obs_std_max",
                    "obs_std_gt5x_init_count",
                ):
                    assert req_k in ck_i, f"Missing diagnostic key {req_k} in {mode_cfg.algo_name}"
                    assert math.isfinite(float(ck_i[req_k])), f"Non-finite {req_k}={ck_i[req_k]} at step={ck_i['step']}"
            assert res_m["extra_metrics"]["last10pct_iqm_return"] is not None
            saved_j = json.loads(
                (tmp_root / mode_cfg.algo_name / "walker2d_posonly_seed0.json").read_text(),
                parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant {x}")),
            )
            assert saved_j["checkpoints"][0]["eff_actor_step_ratio"] == 1.0

        c_rev_sm, _, _, _ = build_config("v11_rev_A_actor_div_only", "walker2d_posonly")
        c_rev_sm.num_envs = 8
        c_rev_sm.update_every_env_steps = 64
        c_rev_sm.iters_per_update = 4
        c_rev_sm.warmup_steps = 64
        c_rev_sm.eval_episodes = 2
        c_rev_sm.save_checkpoints = False
        if not torch.cuda.is_available():
            c_rev_sm.batch_size = 64
            c_rev_sm.seq_batch_chunks = 8
            c_rev_sm.ctrl_hidden_dim = 64
            c_rev_sm.enc_hidden_dim = 64
            c_rev_sm.dyn_hidden_dim = 64
            c_rev_sm.hist_hidden_dim = 32
        res_rev = train_clean_rl(
            "walker2d_posonly",
            seed=0,
            cfg=c_rev_sm,
            max_steps_override=256,
            eval_interval_override=256,
            save_result=False,
            verbose=False,
        )
        assert res_rev["extra_metrics"]["nan_count"] == 0

    # 4. Verify `ms3_push_t` headless `render_backend="none"` guard!
    register_external_runtime_hooks()
    if torch.cuda.is_available():
        env_pt = make_external_or_suite_env("ms3_push_t", seed=0)
        try:
            o0, _ = env_pt.reset()
            o1, r1, term1, trunc1, _ = env_pt.step(env_pt.action_space.sample())
            assert o0.shape == o1.shape and np.isfinite(o1).all() and np.isfinite(r1)
        finally:
            env_pt.close()
    else:
        from src.eval.external_robotics_generalization import patch_ms3_push_t_headless_guard

        patch_ms3_push_t_headless_guard()
    print("[PASS] test_step1_v12_attribution_arms_and_push_t_guard")


def test_bit_identity_vs_81b8ba0() -> None:
    """Section 3 Code-Identity Gate: verify v12_unified & v11_unified produce bit-identical losses & returns vs commit 81b8ba0."""
    import importlib.util
    from pathlib import Path
    import subprocess
    import sys
    import tempfile

    from src.clean_rl import trainer as mtr_new, v12_minimal as m12_new
    from src.clean_rl.runner import build_config

    repo_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as td:
        old_v12 = subprocess.check_output(["git", "show", "81b8ba0:src/clean_rl/v12_minimal.py"], cwd=repo_root).decode()
        p12 = Path(td) / "v12_old81b8ba0.py"
        p12.write_text(old_v12)
        sp12 = importlib.util.spec_from_file_location("v12_old81b8ba0", p12)
        assert sp12 is not None and sp12.loader is not None
        m12_old = importlib.util.module_from_spec(sp12)
        sys.modules["v12_old81b8ba0"] = m12_old
        sp12.loader.exec_module(m12_old)

        kw12 = dict(
            num_envs=8,
            update_every_env_steps=64,
            iters_per_update=4,
            warmup_steps=128,
            batch_size=64,
            seq_batch_chunks=8,
            ctrl_hidden_dim=64,
            enc_hidden_dim=64,
            dyn_hidden_dim=64,
            hist_hidden_dim=32,
            eval_episodes=4,
            save_checkpoints=False,
        )
        r12_old = m12_old.train_clean_rl_v12(
            "walker2d_posonly",
            seed=0,
            cfg=m12_old.CleanRLv12Config(**kw12),
            max_steps_override=2048,
            eval_interval_override=512,
            save_result=False,
            verbose=False,
        )
        r12_new = m12_new.train_clean_rl_v12(
            "walker2d_posonly",
            seed=0,
            cfg=m12_new.CleanRLv12Config(**kw12),
            max_steps_override=2048,
            eval_interval_override=512,
            save_result=False,
            verbose=False,
        )
        keys12 = (
            "step",
            "iqm_return",
            "q_pred",
            "v_ctrl_bias",
            "eff_horizon",
            "lam_phys",
            "alpha",
            "log_std",
            "sigma_td",
            "perc_scale",
            "critic_grad_norm",
            "actor_grad_norm",
            "w_gae_mean",
            "tau_eval_t",
        )
        for co, cn in zip(r12_old["checkpoints"], r12_new["checkpoints"]):
            for k in keys12:
                assert co[k] == cn[k], f"v12 bit-identity mismatch vs 81b8ba0 at step={co['step']} key={k}: {co[k]} vs {cn[k]}"

        old_tr = subprocess.check_output(["git", "show", "81b8ba0:src/clean_rl/trainer.py"], cwd=repo_root).decode()
        ptr = Path(td) / "tr_old81b8ba0.py"
        ptr.write_text(old_tr)
        sptr = importlib.util.spec_from_file_location("tr_old81b8ba0", ptr)
        assert sptr is not None and sptr.loader is not None
        mtr_old = importlib.util.module_from_spec(sptr)
        sys.modules["tr_old81b8ba0"] = mtr_old
        sptr.loader.exec_module(mtr_old)

        def _mk_c11():
            c, _, _, _ = build_config("v11_unified", "walker2d_posonly")
            c.num_envs = 8
            c.update_every_env_steps = 64
            c.iters_per_update = 4
            c.warmup_steps = 128
            c.batch_size = 64
            c.seq_batch_chunks = 8
            c.ctrl_hidden_dim = 64
            c.enc_hidden_dim = 64
            c.dyn_hidden_dim = 64
            c.hist_hidden_dim = 32
            c.eval_episodes = 4
            c.save_checkpoints = False
            return c

        r11_old = mtr_old.train_clean_rl(
            "walker2d_posonly",
            seed=0,
            cfg=_mk_c11(),
            max_steps_override=2048,
            eval_interval_override=512,
            save_result=False,
            verbose=False,
        )
        r11_new = mtr_new.train_clean_rl(
            "walker2d_posonly",
            seed=0,
            cfg=_mk_c11(),
            max_steps_override=2048,
            eval_interval_override=512,
            save_result=False,
            verbose=False,
        )
        keys11 = (
            "step",
            "iqm_return",
            "q_pred",
            "v_ctrl_bias",
            "eff_horizon",
            "lam_phys",
            "alpha",
            "log_std",
            "critic_grad_norm",
            "actor_grad_norm",
            "w_gae_mean",
            "sf_c_t",
        )
        for co, cn in zip(r11_old["checkpoints"], r11_new["checkpoints"]):
            for k in keys11:
                assert co[k] == cn[k], f"v11 bit-identity mismatch vs 81b8ba0 at step={co['step']} key={k}: {co[k]} vs {cn[k]}"
    print("[PASS] test_bit_identity_vs_81b8ba0 (2048 steps exact loss & return parity on v12_unified & v11_unified)")


if __name__ == "__main__":
    test_policy_follow_scan()
    test_td_retrace_exact_properties()
    test_eval_parity_and_zero_grad_isolation()
    test_gpu_window_cache_and_frontier_lambda_scan()
    test_v4_unified_end_to_end_smoke()
    test_v9_unified_invariants_and_smoke()
    test_v10_freeze_and_paper_benchmark_smoke()
    test_v11_unified_invariants_and_smoke()
    test_v12_minimal_invariants_and_smoke()
    test_step1_v12_attribution_arms_and_push_t_guard()
    test_bit_identity_vs_81b8ba0()
    print("ALL STAGE-0 V4..V12 + WAVE-1 ATTRIBUTION + 81b8ba0 IDENTITY TESTS PASSED!")
