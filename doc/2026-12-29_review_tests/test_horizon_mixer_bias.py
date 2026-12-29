"""Feed the project's own horizon-weight rules four UNBIASED noisy return estimates of the same true value (0)
and measure the mean of the mixed target. An unbiased mixer returns ~0. Units: fraction of the return scale."""
import torch, math, sys
sys.path.insert(0, '/data/jiefeng/agent-exploration/rl')
from src.paradigms.pmcc_clean import CleanMultiHorizonCritic
torch.manual_seed(0)
crit = CleanMultiHorizonCritic(10, 2)
B = 400_000; g = 0.99
s = torch.tensor(1.0)
u1, u2 = torch.rand(B), torch.rand(B)
lo, hi = math.log(2.0), math.log(100.0); mid = 0.5 * (lo + hi)
n_low = torch.exp(lo + u1 * (mid - lo)).floor(); n_high = torch.exp(mid + u2 * (hi - mid)).floor()
steps = torch.stack([torch.ones(B), n_low, n_high, torch.full((B,), 100.0)], 1)
var_acc = 1 - g ** (2 * (steps - 1))
zeros4 = torch.zeros(B, 4); ones4 = torch.ones(B, 4)
def run(noise_1, noise_mc, dev):
    # each anchor: true value 0 plus independent zero-mean noise; longer look-ahead = noisier (Monte Carlo)
    y = torch.randn(B, 4) * (noise_1 + noise_mc * var_acc.sqrt())
    sb = torch.full((B,), 0.10); sb4 = torch.full((B, 4), 0.10)
    raw_dev = torch.full((B, 4), dev) * (steps > 1.5); ex = zeros4
    out = {}
    w = crit.scalefree_timerfree_weights(sb, y, raw_dev, ex, torch.zeros(B), ones4, steps, g, s)
    out['c8-c11 rule'] = (w * y).sum(1)
    kw = dict(sig_boot_sq_vec=sb4, raw_var_z=torch.full((B,), 0.05), y_all=y, raw_dev_vec=raw_dev, ex_dev_vec=ex,
              is_old_col=torch.zeros(B, 1), alive_vec=ones4, steps_vec=steps, gamma=g, s_reg=s, d_pol_ext=zeros4)
    out['v8/m1 rule'] = (crit.scalefree_principled_weights(**kw) * y).sum(1)
    out['v15-v16 rule'] = (crit.scalefree_principled_weights(**kw, use_dev_credit_hygiene=True, use_anti_ratchet=True) * y).sum(1)
    out['v18 rule'] = (crit.scalefree_principled_weights(**kw, use_dev_credit_hygiene=True, use_anti_ratchet=True, cap_sigma_z=True, use_retrace_trunc=True) * y).sum(1)
    out['v19 rule'] = (crit.scalefree_principled_weights(**kw, use_unbiased_retrace=True, use_retrace_trunc=True) * y).sum(1)
    out['v22 rule (weights ignore outcomes)'] = (crit.scalefree_principled_weights(**kw, use_clean_retrace=True) * y).sum(1)
    out['plain average (reference)'] = y.mean(1)
    return {k: (v.mean().item(), v.std().item() / math.sqrt(B)) for k, v in out.items()}
for noise_1, noise_mc, dev in [(0.05, 0.3, 0.15), (0.05, 1.0, 0.15), (0.2, 1.0, 0.15), (0.05, 1.0, 0.6)]:
    print(f'\nnoise of 1-step anchor={noise_1}, extra noise of longest anchor={noise_mc}, exploration deviation={dev}')
    for k, (m, se) in run(noise_1, noise_mc, dev).items():
        print(f'  {k:38s} bias of mixed target = {m:+.4f}  (standard error {se:.4f})')
