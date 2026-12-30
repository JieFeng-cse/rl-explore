"""Additional protocol and target checks for the CleanRL review."""
import numpy as np
import torch
from src.clean_rl.buffer import compute_td_lambda_targets
from src.clean_rl.tests import (
    test_eval_parity_and_zero_grad_isolation, test_policy_follow_scan, test_td_retrace_exact_properties,
)
from src.clean_rl.trainer import _extract_step_diagnostics
from src.eval.external_robotics_2m_benchmark import StandardizedGPUBatchEnv


def check_door():
    env = StandardizedGPUBatchEnv("adroit_hand_door", 1, 1)
    try:
        env.reset(seed=1)
        ends = []
        for i in range(1, 403):
            before, after, reward, terminal, done = env.step(np.zeros((1, env.act_dim)))
            if done[0]:
                ends.append(i)
                assert not terminal[0]
                np.testing.assert_array_equal(before[0], env.last_infos["final_obs"][0])
                assert not np.array_equal(before[0], after[0])
            if i in (201, 401):
                print("Door action", i, "reward", reward.item())
                assert reward.item() != 0
        assert ends == [200, 400]
        print("Door truncations", ends)
    finally:
        env.close()


def check_lambda():
    torch.manual_seed(900)
    r, v, c = torch.randn(25,64), torch.randn(25,64), torch.rand(25,64)
    done = torch.rand(25,64) < 0.15
    term = (done & (torch.rand(25,64) < 0.5)).float()
    g, h = compute_td_lambda_targets(r, term, done, v, c, .99)
    for b in range(r.shape[0]):
        for start in range(r.shape[1]):
            weight, target, horizon = 1., 0., 0.
            for k in range(start, r.shape[1]):
                follow = 0. if k == r.shape[1]-1 or done[b,k] else float(c[b,k+1])
                target += .99**(k-start) * weight * (float(r[b,k]) + .99*(1-float(term[b,k]))*(1-follow)*float(v[b,k]))
                horizon += weight
                weight *= follow
                if not weight:
                    break
            assert abs(target-float(g[b,start])) < 1e-5 and abs(horizon-float(h[b,start])) < 1e-5
    print("Lambda agrees with forward accumulation on 1,600 starts")
    term = torch.tensor([[0.,1.]])
    g, _ = compute_td_lambda_targets(torch.tensor([[0.,-10.]]),term,term.bool(),
                                     torch.tensor([[1.,0.]]),torch.tensor([[0.,.9]]),.99)
    print("Lambda target before exploratory failure", g[0,0].item())
    print("Contribution of a unit payout at step 50 with c=.92 at every step", (.99*.92)**49)


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_policy_follow_scan()
    test_td_retrace_exact_properties()
    test_eval_parity_and_zero_grad_isolation()
    check_lambda()
    info = {"is_grasped":[False], "final_info":{"is_grasped":[True],"success":[True]}, "_final_info":[True]}
    print("Terminal success and grasp as logged", _extract_step_diagnostics(info,1)[:2])
    check_door()
