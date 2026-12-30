"""CUDAGraph-capturable _foreach LaPropW & Non-Stationarity-Gated Schedule-Free LaPropW optimizers for CleanRL v8/v9."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer

from src.clean_rl.networks import _weight_norm_dim, apply_bounded_row_norm, project_unit_row_norm


class CapturableLaPropW(Optimizer):
    """
    100% CUDAGraph-capturable `_foreach` Precondition-Before-Momentum LaPropW (Ziyin et al., 2020):
      - Normalizes `u_t = g_t / (sqrt(v_hat_t) + eps)` BEFORE accumulating `m_t = b1 * m_{t-1} + (1 - b1) * u_t`,
        bounding dormant ExactSymExp high-bin first-hit impulses to `<= (1 - b1)/sqrt(1 - b2) * lr` (`~1.41x lr` vs
        `13.5x-31.8x` phantom coasting in AdamW) and cutting post-outlier `v_t` paralysis `2x` (`beta2 = 0.995`).
      - Uses strictly ATen `.Scalar`, `.Tensor` (`_foreach_mul`), and `.List` overloads (zero `.item()` host syncs).
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | List[dict],
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.90, 0.995),
        eps: float = 1e-5,
        weight_decay: float = 1e-5,
        u_clip: float = 0.0,
        foreach: bool = True,
    ):
        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
            u_clip=float(u_clip),
            foreach=bool(foreach),
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            p_list = [p for p in group["params"] if p.requires_grad]
            if not p_list:
                continue
            dev = p_list[0].device
            group["b1_pow_t"] = torch.tensor(1.0, dtype=torch.float32, device=dev)
            group["b2_pow_t"] = torch.tensor(1.0, dtype=torch.float32, device=dev)
            for p in p_list:
                st = self.state[p]
                st["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        saved_pows: List[Tuple[Optional[float], Optional[float]]] = []
        for g in state_dict.get("param_groups", []):
            b1p = float(g["b1_pow_t"].item() if isinstance(g.get("b1_pow_t"), torch.Tensor) else g["b1_pow_t"]) if "b1_pow_t" in g else None
            b2p = float(g["b2_pow_t"].item() if isinstance(g.get("b2_pow_t"), torch.Tensor) else g["b2_pow_t"]) if "b2_pow_t" in g else None
            saved_pows.append((b1p, b2p))
        super().load_state_dict(state_dict)
        for idx, group in enumerate(self.param_groups):
            p_list = [p for p in group["params"] if p is not None]
            if not p_list:
                continue
            dev = p_list[0].device
            b1_val, b2_val = saved_pows[idx] if idx < len(saved_pows) else (None, None)
            group["b1_pow_t"] = torch.tensor(1.0 if b1_val is None else b1_val, dtype=torch.float32, device=dev)
            group["b2_pow_t"] = torch.tensor(1.0 if b2_val is None else b2_val, dtype=torch.float32, device=dev)
            for p in p_list:
                st = self.state[p]
                for k in ("m", "v"):
                    if k in st and isinstance(st[k], torch.Tensor):
                        st[k] = st[k].to(device=dev, dtype=p.dtype)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            b1, b2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            u_clip = float(group.get("u_clip", 0.0))
            use_fe = bool(group["foreach"])

            ps, gs, ms, vs = [], [], [], []
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if len(st) == 0:
                    st["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                ps.append(p)
                gs.append(p.grad)
                ms.append(st["m"])
                vs.append(st["v"])
            if not ps:
                continue

            dev = ps[0].device
            if "b1_pow_t" not in group or not isinstance(group["b1_pow_t"], torch.Tensor) or group["b1_pow_t"].device != dev:
                b1_init = float(group["b1_pow_t"]) if "b1_pow_t" in group else 1.0
                b2_init = float(group["b2_pow_t"]) if "b2_pow_t" in group else 1.0
                group["b1_pow_t"] = torch.tensor(b1_init, dtype=torch.float32, device=dev)
                group["b2_pow_t"] = torch.tensor(b2_init, dtype=torch.float32, device=dev)
            b1_pow_t: torch.Tensor = group["b1_pow_t"]
            b2_pow_t: torch.Tensor = group["b2_pow_t"]
            b1_pow_t.mul_(b1)
            b2_pow_t.mul_(b2)

            bc2_inv_sqrt = torch.rsqrt(1.0 - b2_pow_t)
            step_size_t = (-lr) / (1.0 - b1_pow_t)

            if use_fe:
                if wd != 0.0:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                torch._foreach_mul_(vs, b2)
                torch._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
                denoms = torch._foreach_sqrt(vs)
                torch._foreach_mul_(denoms, bc2_inv_sqrt)
                torch._foreach_add_(denoms, eps)
                us = torch._foreach_div(gs, denoms)
                if u_clip > 0.0:
                    torch._foreach_clamp_min_(us, -u_clip)
                    torch._foreach_clamp_max_(us, u_clip)
                torch._foreach_mul_(ms, b1)
                torch._foreach_add_(ms, us, alpha=1.0 - b1)
                steps = torch._foreach_mul(ms, step_size_t)
                torch._foreach_add_(ps, steps)
            else:
                for p, g, m_buf, v_buf in zip(ps, gs, ms, vs):
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    v_buf.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    denom = v_buf.sqrt().mul_(bc2_inv_sqrt).add_(eps)
                    u_val = g / denom
                    if u_clip > 0.0:
                        u_val = u_val.clamp(-u_clip, u_clip)
                    m_buf.mul_(b1).add_(u_val, alpha=1.0 - b1)
                    p.add_(m_buf * step_size_t)

        return loss


class CapturableDiscountedSFLaPropW(Optimizer):
    """
    100% CUDAGraph-capturable `_foreach` Schedule-Free LaPropW for CleanRL Actor (v8 Discounted & v9 NS-SF):
      - Unifies live `actor` (`params` === `y_t = (1 - beta_sf) * z_t + beta_sf * x_t`) and `actor_ema`
        (`primal_params` === `x_t`) in-place with 0 `.train()/.eval()` mode switches and 0 redundant EMA lag.
      - When `use_ns_sf=False` (v8 / v9_fixed_sf): smooth exponential-forgetting horizon
        `W_t = (1 - c_inf) * W_{t-1} + w_t, c_t = w_t / W_t` transitions C^inf-smoothly from `1/t` to `c_inf`.
      - When `use_ns_sf=True` (v9_unified Non-Stationarity-Gated Schedule-Free):
        * Besbes-Polyak-Ruppert Excess-Horizon recurrence (`ns_alpha = 2/3` or `1.0`, `ns_c_min = 0.0`):
          `W_floor_t = (1 - c_max) * W_floor_{t-1} + w_t`,
          `E_t = (1 - max(c_min, g_t * kappa_w)) * E_{t-1} + (1 - g_t) * (c_max - c_min) * W_floor_{t-1}`,
          `W_eff_t = W_floor_t * (1 + E_t / W_floor_t) ** ns_alpha`, `c_t = w_t / W_eff_t -> 0` under stationarity
          (satisfying both Robbins-Monro conditions `sum c_t = inf, sum c_t^2 < inf`), while flushing `E_t` in
          `~8` updates on stage breakthroughs (`g_t -> 1`)!
        * Per-Actuator-Row Multi-Lag Drift-to-Diffusion sensor (`R_drift_max` across `[fc_pd.weight, fc_res_mean.weight]`)
          combined with external Bellman/Q-Prop non-stationarity gate (`set_ns_gate`) + stationary dual nullspace
          centering `eta_z(t) = ns_dual_leash * (1 - g_t) * w_lr`.
      - Convex Dual `Z`-Projection: projects dual `z_{t+1}` onto SimBaV2 bounded row-norm balls BEFORE convex
        interpolation into `x_{t+1}` and `y_{t+1}` (preserving exact row caps on all 3 sequences by convexity).
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        primal_params: Iterable[torch.Tensor],
        lr: float = 5e-4,
        beta_sf: float = 0.80,
        beta2: float = 0.995,
        inner_mom: float = 0.50,
        eps: float = 1e-5,
        weight_decay: float = 1e-5,
        c_inf: float = 0.005,
        warmup_steps: int = 200,
        u_clip: float = 3.5,
        bounded_caps: Optional[List[Any]] = None,
        unit_proj_weights: Optional[List[torch.Tensor]] = None,
        ema_unit_proj_weights: Optional[List[torch.Tensor]] = None,
        foreach: bool = True,
        use_ns_sf: bool = False,
        ns_c_min: float = 0.0,
        ns_alpha: float = 2.0 / 3.0,
        ns_kappa_w: float = 0.08,
        ns_dual_leash: float = 0.001,
        ns_drift_beta: float = 0.003,
        ns_coupled_leash: bool = False,
        ns_return_cooling: bool = False,
        mean_head_weights: Optional[List[torch.Tensor]] = None,
    ):
        p_list = list(params)
        x_list = list(primal_params)
        assert len(p_list) == len(x_list) and len(p_list) > 0, "params and primal_params must align 1-to-1"
        defaults = dict(
            lr=float(lr),
            beta_sf=float(beta_sf),
            beta2=float(beta2),
            inner_mom=float(inner_mom),
            eps=float(eps),
            weight_decay=float(weight_decay),
            c_inf=float(c_inf),
            warmup_steps=int(max(1, warmup_steps)),
            u_clip=float(u_clip),
            foreach=bool(foreach),
            use_ns_sf=bool(use_ns_sf),
            ns_c_min=float(max(0.0, ns_c_min)),
            ns_alpha=float(ns_alpha),
            ns_kappa_w=float(ns_kappa_w),
            ns_dual_leash=float(max(0.0, ns_dual_leash)),
            ns_drift_beta=float(ns_drift_beta),
            ns_coupled_leash=bool(ns_coupled_leash),
            ns_return_cooling=bool(ns_return_cooling),
        )
        super().__init__(p_list, defaults)

        dev = p_list[0].device
        self._dev = dev
        self._p_list: List[torch.Tensor] = p_list
        self._x_list: List[torch.Tensor] = x_list
        self._x_map = {id(p): x for p, x in zip(p_list, x_list)}
        self._step_t = torch.zeros((), dtype=torch.float32, device=dev)
        self._W_t = torch.zeros((), dtype=torch.float32, device=dev)
        self._W_floor_t = torch.zeros((), dtype=torch.float64, device=dev)
        self._E_t = torch.zeros((), dtype=torch.float64, device=dev)
        self._c_t = torch.ones((), dtype=torch.float32, device=dev)
        self._c_t_list: List[torch.Tensor] = [self._c_t] * len(p_list)
        self._eta_z_t = torch.zeros((), dtype=torch.float32, device=dev)
        self._eta_z_t_list: List[torch.Tensor] = [self._eta_z_t] * len(p_list)
        self._b2_pow_t = torch.tensor(1.0, dtype=torch.float32, device=dev)
        self._bm_pow_t = torch.tensor(1.0, dtype=torch.float32, device=dev)
        self._bu_pow_t = torch.tensor(1.0, dtype=torch.float32, device=dev)

        self._ext_gate_t = torch.zeros((), dtype=torch.float32, device=dev)
        self._drift_gate_t = torch.zeros((), dtype=torch.float32, device=dev)
        self._r_drift_max_t = torch.zeros((), dtype=torch.float32, device=dev)
        self._g_eff_t = torch.ones((), dtype=torch.float32, device=dev)

        self._mean_head_params: List[torch.Tensor] = []
        p_id_set = {id(p) for p in p_list}
        if mean_head_weights:
            for hw in mean_head_weights:
                if id(hw) in p_id_set and hw.ndim == 2:
                    self._mean_head_params.append(hw)
        act_rows = int(self._mean_head_params[0].shape[0]) if self._mean_head_params else 0
        if any(int(hw.shape[0]) != act_rows for hw in self._mean_head_params):
            self._mean_head_params = []
            act_rows = 0
        self._q_bar_act = torch.zeros((max(1, act_rows),), dtype=torch.float32, device=dev)
        self._has_mean_heads = len(self._mean_head_params) > 0 and act_rows > 0
        self._mean_head_id_set = {id(hw) for hw in self._mean_head_params}

        for p, x in zip(p_list, x_list):
            x.data.copy_(p.data)
            st = self.state[p]
            st["z"] = p.detach().clone()
            st["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            if inner_mom > 0.0:
                st["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            if id(p) in self._mean_head_id_set:
                st["u_bar"] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)

        self._bounded_cap_specs: List[Tuple[torch.Tensor, torch.Tensor, Any]] = []
        if bounded_caps:
            for item in bounded_caps:
                if len(item) == 3:
                    yw, cap, d = item
                else:
                    yw, cap = item
                    d = None
                self._bounded_cap_specs.append((yw, cap.to(device=dev, dtype=yw.dtype), d))

        self._x_unit_mats: List[torch.Tensor] = list(ema_unit_proj_weights) if ema_unit_proj_weights else []
        self._y_unit_mats: List[torch.Tensor] = list(unit_proj_weights) if unit_proj_weights else []
        self._z_caps: List[Any] = []
        self._z_unit_mats: List[torch.Tensor] = []
        self._rebind_state_views()

    def _rebind_state_views(self) -> None:
        self._z_caps = [
            (self.state[yw]["z"], cap_t) if d is None else (self.state[yw]["z"], cap_t, d)
            for yw, cap_t, d in self._bounded_cap_specs
        ]
        self._z_unit_mats = [self.state[yw]["z"] for yw in self._y_unit_mats]

    @property
    def c_t_tensor(self) -> torch.Tensor:
        return self._c_t

    @property
    def excess_horizon_f32(self) -> torch.Tensor:
        return self._E_t.to(torch.float32)

    @torch.no_grad()
    def set_ns_gate(self, gate_0d: torch.Tensor) -> None:
        self._ext_gate_t.copy_(torch.clamp(gate_0d.detach().to(dtype=torch.float32, device=self._dev), 0.0, 1.0))

    def state_dict(self) -> Dict[str, Any]:
        sd = super().state_dict()
        sd["sf_scalars"] = {
            "step_t": float(self._step_t.item()),
            "W_t": float(self._W_t.item()),
            "W_floor_t": float(self._W_floor_t.item()),
            "E_t": float(self._E_t.item()),
            "c_t": float(self._c_t.item()),
            "eta_z_t": float(self._eta_z_t.item()),
            "b2_pow_t": float(self._b2_pow_t.item()),
            "bm_pow_t": float(self._bm_pow_t.item()),
            "bu_pow_t": float(self._bu_pow_t.item()),
            "ext_gate_t": float(self._ext_gate_t.item()),
            "drift_gate_t": float(self._drift_gate_t.item()),
            "r_drift_max_t": float(self._r_drift_max_t.item()),
            "g_eff_t": float(self._g_eff_t.item()),
            "q_bar_act": self._q_bar_act.detach().cpu(),
            "primal_x": [x.detach().cpu().clone() for x in self._x_list],
            "cap_tensors": [cap_t.detach().cpu().clone() for _, cap_t, _ in self._bounded_cap_specs],
        }
        return sd

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        sf_sc = state_dict.get("sf_scalars", None)
        sd_clean = {k: v for k, v in state_dict.items() if k != "sf_scalars"}
        super().load_state_dict(sd_clean)
        dev = self._dev
        b_m = float(self.param_groups[0].get("inner_mom", 0.0))
        for p in self._p_list:
            st = self.state[p]
            for k in ("z", "v", "m"):
                if k in st and isinstance(st[k], torch.Tensor):
                    st[k] = st[k].to(device=dev, dtype=p.dtype)
            if "z" not in st:
                st["z"] = p.detach().clone()
            if "v" not in st:
                st["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            if b_m > 0.0 and "m" not in st:
                st["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            if id(p) in self._mean_head_id_set:
                if "u_bar" in st and isinstance(st["u_bar"], torch.Tensor):
                    st["u_bar"] = st["u_bar"].to(device=dev, dtype=torch.float32)
                else:
                    st["u_bar"] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)
        if isinstance(sf_sc, dict):
            self._step_t.fill_(float(sf_sc.get("step_t", 0.0)))
            self._W_t.fill_(float(sf_sc.get("W_t", 0.0)))
            self._W_floor_t.fill_(float(sf_sc.get("W_floor_t", float(sf_sc.get("W_t", 0.0)))))
            self._E_t.fill_(float(sf_sc.get("E_t", 0.0)))
            self._c_t.fill_(float(sf_sc.get("c_t", 1.0)))
            self._eta_z_t.fill_(float(sf_sc.get("eta_z_t", 0.0)))
            self._b2_pow_t.fill_(float(sf_sc.get("b2_pow_t", 1.0)))
            self._bm_pow_t.fill_(float(sf_sc.get("bm_pow_t", 1.0)))
            self._bu_pow_t.fill_(float(sf_sc.get("bu_pow_t", 1.0)))
            self._ext_gate_t.fill_(float(sf_sc.get("ext_gate_t", 0.0)))
            self._drift_gate_t.fill_(float(sf_sc.get("drift_gate_t", 0.0)))
            self._r_drift_max_t.fill_(float(sf_sc.get("r_drift_max_t", 0.0)))
            self._g_eff_t.fill_(float(sf_sc.get("g_eff_t", 1.0)))
            q_saved = sf_sc.get("q_bar_act", None)
            if isinstance(q_saved, torch.Tensor) and q_saved.shape == self._q_bar_act.shape:
                self._q_bar_act.copy_(q_saved.to(device=dev, dtype=torch.float32))
            saved_x = sf_sc.get("primal_x", None)
            if isinstance(saved_x, list) and len(saved_x) == len(self._x_list):
                for x_dst, x_src in zip(self._x_list, saved_x):
                    if isinstance(x_src, torch.Tensor) and x_src.shape == x_dst.shape:
                        x_dst.data.copy_(x_src.to(device=x_dst.device, dtype=x_dst.dtype))
            saved_caps = sf_sc.get("cap_tensors", None)
            if isinstance(saved_caps, list) and len(saved_caps) == len(self._bounded_cap_specs):
                for (_, cap_dst, _), cap_src in zip(self._bounded_cap_specs, saved_caps):
                    if isinstance(cap_src, torch.Tensor) and cap_src.shape == cap_dst.shape:
                        cap_dst.copy_(cap_src.to(device=cap_dst.device, dtype=cap_dst.dtype))
        self._rebind_state_views()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = float(group["lr"])
        beta_sf = float(group["beta_sf"])
        b2 = float(group["beta2"])
        b_m = float(group["inner_mom"])
        eps = float(group["eps"])
        wd = float(group["weight_decay"])
        c_inf = float(group["c_inf"])
        t_warm = float(max(1, group["warmup_steps"]))
        u_clip = float(group["u_clip"])
        use_fe = bool(group["foreach"])
        use_ns_sf = bool(group.get("use_ns_sf", False))

        self._step_t.add_(1.0)
        self._b2_pow_t.mul_(b2)
        bc2_inv_sqrt = torch.rsqrt(1.0 - self._b2_pow_t)

        w_lr = torch.clamp(self._step_t / t_warm, max=1.0)
        w_t = w_lr * w_lr

        ys, xs, zs, vs, ms, gs = [], [], [], [], [], []
        mean_head_slots: List[Tuple[int, torch.Tensor]] = []
        for p in group["params"]:
            if p.grad is None:
                continue
            st = self.state[p]
            slot_idx = len(ys)
            ys.append(p)
            xs.append(self._x_map[id(p)])
            zs.append(st["z"])
            vs.append(st["v"])
            if b_m > 0.0:
                ms.append(st["m"])
            gs.append(p.grad)
            if use_ns_sf and self._has_mean_heads and id(p) in self._mean_head_id_set:
                mean_head_slots.append((slot_idx, st["u_bar"]))
        if not ys:
            return loss

        c_list = self._c_t_list if len(ys) == len(self._c_t_list) else ([self._c_t] * len(ys))

        if b_m > 0.0:
            self._bm_pow_t.mul_(b_m)
            step_z_t = ((-lr) * w_lr) / (1.0 - self._bm_pow_t)
        else:
            step_z_t = (-lr) * w_lr
        wd_z_t = (-lr * wd) * w_lr

        if use_fe:
            torch._foreach_mul_(vs, b2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
            denoms = torch._foreach_sqrt(vs)
            torch._foreach_mul_(denoms, bc2_inv_sqrt)
            torch._foreach_add_(denoms, eps)
            us = torch._foreach_div(gs, denoms)
            if u_clip > 0.0:
                torch._foreach_clamp_min_(us, -u_clip)
                torch._foreach_clamp_max_(us, u_clip)
        else:
            us = []
            for v_buf, g in zip(vs, gs):
                v_buf.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                u_val = g / v_buf.sqrt().mul_(bc2_inv_sqrt).add_(eps)
                if u_clip > 0.0:
                    u_val = torch.clamp(u_val, -u_clip, u_clip)
                us.append(u_val)

        if use_ns_sf:
            c_max = c_inf
            c_min = min(float(group.get("ns_c_min", 0.0)), c_max)
            ns_alpha = float(group.get("ns_alpha", 2.0 / 3.0))
            kappa_w = float(group.get("ns_kappa_w", 0.08))
            eta_z0 = float(group.get("ns_dual_leash", 0.001))
            b_u = float(group.get("ns_drift_beta", 0.003))
            use_coupled_leash = bool(group.get("ns_coupled_leash", False))
            use_ret_cooling = bool(group.get("ns_return_cooling", False))

            if mean_head_slots and (not use_ret_cooling):
                self._bu_pow_t.mul_(1.0 - b_u)
                u_bar_sq_sum = torch.zeros_like(self._q_bar_act)
                u_cur_sq_sum = torch.zeros_like(self._q_bar_act)
                for s_idx, u_bar_buf in mean_head_slots:
                    u_cur_f = us[s_idx].float()
                    u_bar_buf.mul_(1.0 - b_u).add_(u_cur_f, alpha=b_u)
                    u_bar_sq_sum = u_bar_sq_sum + u_bar_buf.pow(2).sum(dim=-1)
                    u_cur_sq_sum = u_cur_sq_sum + u_cur_f.pow(2).sum(dim=-1)
                self._q_bar_act.mul_(1.0 - b_u).add_(u_cur_sq_sum, alpha=b_u)
                # Exact finite-t white-noise normalization: E[R_a(t)] == 1.0000 for ALL t >= 1!
                norm_mult = (2.0 - b_u) / (b_u * (1.0 + self._bu_pow_t))
                r_drift_max = norm_mult * (u_bar_sq_sum / (self._q_bar_act + 1e-12)).max()
                self._r_drift_max_t.copy_(r_drift_max)
                g_drift = torch.clamp((r_drift_max - 2.5) / 2.5, 0.0, 1.0)
                self._drift_gate_t.copy_(g_drift)
            else:
                g_drift = torch.zeros((), dtype=torch.float32, device=self._dev)
                self._drift_gate_t.zero_()

            warm_gate = (self._step_t <= t_warm).to(torch.float32)
            g_t = torch.maximum(torch.maximum(self._ext_gate_t, g_drift), warm_gate)
            self._g_eff_t.copy_(g_t)

            w_t_64 = w_t.to(torch.float64)
            g_64 = g_t.to(torch.float64)
            wf_prev = self._W_floor_t.clone()
            self._W_floor_t.mul_(1.0 - c_max).add_(w_t_64)
            wf_safe = torch.clamp(self._W_floor_t, min=1e-12)
            if use_ret_cooling:
                # Smooth horizon-matched recovery (1.0 * c_max * rise, ~173-update half-life; ZERO 8-step snap-crash!)
                e_decay = c_max * g_64
                self._E_t.mul_(1.0 - e_decay).add_((1.0 - g_64) * c_max * wf_prev)
                if 0.0 < c_min < c_max:
                    r_max = (c_max / c_min) ** (1.0 / max(ns_alpha, 1e-3)) - 1.0
                    self._E_t.copy_(torch.minimum(self._E_t, r_max * self._W_floor_t))
                elif c_min >= c_max:
                    self._E_t.zero_()
                if abs(ns_alpha - 1.0) < 1e-7:
                    w_eff = wf_safe + self._E_t
                else:
                    w_eff = wf_safe * torch.pow(1.0 + (self._E_t / wf_safe), ns_alpha)
                self._W_t.copy_(w_eff.to(torch.float32))
                self._c_t.copy_(torch.clamp((w_t_64 / w_eff).to(torch.float32), min=c_min, max=1.0))
            else:
                e_decay = torch.clamp(g_64 * kappa_w, min=c_min)
                self._E_t.mul_(1.0 - e_decay).add_((1.0 - g_64) * (c_max - c_min) * wf_prev)
                if abs(ns_alpha - 1.0) < 1e-7:
                    w_eff = wf_safe + self._E_t
                else:
                    w_eff = wf_safe * torch.pow(1.0 + (self._E_t / wf_safe), ns_alpha)
                self._W_t.copy_(w_eff.to(torch.float32))
                self._c_t.copy_(torch.clamp((w_t_64 / w_eff).to(torch.float32), max=1.0))

            if eta_z0 > 0.0:
                if use_coupled_leash:
                    self._eta_z_t.copy_(torch.clamp((eta_z0 * (1.0 - g_t)) * self._c_t * w_lr, max=1.0))
                else:
                    self._eta_z_t.copy_((eta_z0 * (1.0 - g_t)) * w_lr)
                if use_fe:
                    eta_list = (
                        self._eta_z_t_list if len(zs) == len(self._eta_z_t_list) else ([self._eta_z_t] * len(zs))
                    )
                    torch._foreach_lerp_(zs, xs, eta_list)
                else:
                    for z_buf, x_buf in zip(zs, xs):
                        z_buf.lerp_(x_buf, self._eta_z_t)
        else:
            self._W_t.mul_(1.0 - c_inf).add_(w_t)
            self._c_t.copy_(w_t / self._W_t)
            self._g_eff_t.fill_(1.0)

        if use_fe:
            if b_m > 0.0:
                torch._foreach_mul_(ms, b_m)
                torch._foreach_add_(ms, us, alpha=1.0 - b_m)
                d_z = torch._foreach_mul(ms, step_z_t)
            else:
                d_z = torch._foreach_mul(us, step_z_t)
            if wd != 0.0:
                torch._foreach_add_(zs, torch._foreach_mul(ys, wd_z_t))
            torch._foreach_add_(zs, d_z)
        else:
            for idx, (y, z, u_val) in enumerate(zip(ys, zs, us)):
                if b_m > 0.0:
                    m_buf = ms[idx]
                    m_buf.mul_(b_m).add_(u_val, alpha=1.0 - b_m)
                    d_step = m_buf * step_z_t
                else:
                    d_step = u_val * step_z_t
                if wd != 0.0:
                    z.add_(y * wd_z_t)
                z.add_(d_step)

        if self._z_caps:
            apply_bounded_row_norm(self._z_caps)
        elif self._z_unit_mats:
            project_unit_row_norm(self._z_unit_mats)

        if use_fe:
            torch._foreach_lerp_(xs, zs, c_list)
            torch._foreach_copy_(ys, zs)
            torch._foreach_lerp_(ys, xs, beta_sf)
        else:
            for y, x, z in zip(ys, xs, zs):
                x.lerp_(z, self._c_t)
                y.copy_(z).lerp_(x, beta_sf)

        if self._z_unit_mats:
            if self._x_unit_mats:
                project_unit_row_norm(self._x_unit_mats)
            if self._y_unit_mats:
                project_unit_row_norm(self._y_unit_mats)

        return loss
