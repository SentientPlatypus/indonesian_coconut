"""KWI-37 end-to-end PPO proxy on a GPU sim (CARL) with our network sizes.

Actor/critic: separate MLPs 270 -> 2048 -> 2048 -> 1024 -> 1024 (ReLU), actor head 90 lookup
actions, critic head 1. fp32 weights, TF32 matmul ON (matches TM14: "TF32 cublas=1").
Obs: CARL's own GPU ego obs (252 wide for 3v3), zero-padded/truncated to 270. APPROXIMATION:
no ball prediction (our 35 pred cols), no team-ext extras, CARL's rewards (goal/touch-ish).
PPO: 1 epoch, minibatch 100k (micro-batched for VRAM), Adam, clip 0.2, entropy 0.008, GAE.
Batch: 300k agent-steps per iteration (= TM14 timesteps_per_iteration).
Modes: --sim carl | none (random obs, isolates network cost).
"""
import argparse, time, json, subprocess, sys
import torch, torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--team", type=int, default=3)
p.add_argument("--n-sim", type=int, default=1024)
p.add_argument("--iters", type=int, default=4)
p.add_argument("--batch", type=int, default=300_000)
p.add_argument("--mb", type=int, default=100_000)
p.add_argument("--micro", type=int, default=25_000)
p.add_argument("--sim", default="carl")
p.add_argument("--tf32", type=int, default=1)
p.add_argument("--hidden", default="2048,2048,1024,1024")
p.add_argument("--obs", type=int, default=270)
p.add_argument("--tag", default="")
p.add_argument("--bf16", type=int, default=0)
a = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = bool(a.tf32)
torch.backends.cudnn.allow_tf32 = bool(a.tf32)
dev = torch.device("cuda")
import contextlib
ac = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if a.bf16 else contextlib.nullcontext
H = [int(x) for x in a.hidden.split(",")]
NACT = 90

def mlp(i, o):
    L = []; d = i
    for h in H: L += [nn.Linear(d, h), nn.ReLU()]; d = h
    L.append(nn.Linear(d, o)); return nn.Sequential(*L).to(dev)
actor, critic = mlp(a.obs, NACT), mlp(a.obs, 1)
opt_a = torch.optim.Adam(actor.parameters(), lr=5e-5)
opt_c = torch.optim.Adam(critic.parameters(), lr=5e-5)

n_agents = a.n_sim * 2 * a.team
T = max(1, round(a.batch / n_agents))
steps_per_iter = T * n_agents

if a.sim == "carl":
    from carl.gymnasium import CARLTorchVectorEnv
    from carl import ACTION_NVECS
    env = CARLTorchVectorEnv(n_sim=a.n_sim, n_blue=a.team, n_orange=a.team, frameskip=8, copy_outputs=False)
    o = env.reset()
    nv = torch.tensor(ACTION_NVECS, device=dev)
    g = torch.Generator(device=dev); g.manual_seed(0)
    table = (torch.rand((NACT, len(ACTION_NVECS)), device=dev, generator=g) * nv).long().float()
    def to_obs(o):
        o = o if torch.is_tensor(o) else o.obs if hasattr(o, "obs") else torch.as_tensor(o)
        o = o.as_subclass(torch.Tensor) if isinstance(o, torch.Tensor) else o
        w = o.shape[1]
        if w >= a.obs: return o[:, :a.obs].contiguous()
        return torch.nn.functional.pad(o, (0, a.obs - w))
    obs = to_obs(o)
    def step(act_idx):
        o, r, term, trunc, _ = env.step(table[act_idx])
        return to_obs(o), r, (term | trunc)
else:
    obs = torch.randn(n_agents, a.obs, device=dev)
    def step(act_idx):
        return torch.randn(n_agents, a.obs, device=dev), torch.zeros(n_agents, device=dev), torch.zeros(n_agents, dtype=torch.bool, device=dev)

B_obs = torch.empty(T, n_agents, a.obs, device=dev)
B_act = torch.empty(T, n_agents, dtype=torch.long, device=dev)
B_lp = torch.empty(T, n_agents, device=dev)
B_rew = torch.empty(T, n_agents, device=dev)
B_done = torch.empty(T, n_agents, device=dev)

def vram():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"]).decode().split(",")
    return int(o[0]), int(o[1])

res = []
for it in range(a.iters):
    torch.cuda.synchronize(); t0 = time.perf_counter(); t_inf = 0.0; t_sim = 0.0
    with torch.no_grad():
        for t in range(T):
            s0 = time.perf_counter()
            with ac(): logits = actor(obs).float()
            act = torch.distributions.Categorical(logits=logits).sample()
            lp = torch.log_softmax(logits, -1).gather(1, act[:, None])[:, 0]
            torch.cuda.synchronize(); s1 = time.perf_counter()
            B_obs[t] = obs; B_act[t] = act; B_lp[t] = lp
            obs, r, d = step(act)
            B_rew[t] = r; B_done[t] = d.float()
            torch.cuda.synchronize(); s2 = time.perf_counter()
            t_inf += s1 - s0; t_sim += s2 - s1
    torch.cuda.synchronize(); t1 = time.perf_counter()
    # value inference over the batch + GAE
    flat = B_obs.view(-1, a.obs)
    with torch.no_grad():
        with ac(): val = torch.cat([critic(flat[i:i + a.micro]).float() for i in range(0, flat.shape[0], a.micro)])[:, 0].view(T, n_agents)
        nxt = critic(obs)[:, 0]
        adv = torch.zeros_like(val); last = torch.zeros(n_agents, device=dev)
        for t in reversed(range(T)):
            nv_ = nxt if t == T - 1 else val[t + 1]
            nd = 1 - B_done[t]
            delta = B_rew[t] + 0.995 * nv_ * nd - val[t]
            last = delta + 0.995 * 0.95 * nd * last; adv[t] = last
        ret = (adv + val).view(-1); advf = adv.view(-1); advf = (advf - advf.mean()) / (advf.std() + 1e-8)
    torch.cuda.synchronize(); t2 = time.perf_counter()
    N = flat.shape[0]; perm = torch.randperm(N, device=dev); actf = B_act.view(-1); lpf = B_lp.view(-1)
    for s in range(0, N, a.mb):
        idx = perm[s:s + a.mb]; opt_a.zero_grad(set_to_none=True); opt_c.zero_grad(set_to_none=True)
        for m in range(0, idx.shape[0], a.micro):
            j = idx[m:m + a.micro]; x = flat[j]; w = j.shape[0] / idx.shape[0]
            with ac(): logits = actor(x).float()
            logp_all = torch.log_softmax(logits, -1)
            lp_new = logp_all.gather(1, actf[j][:, None])[:, 0]
            ratio = torch.exp(lp_new - lpf[j]); A = advf[j]
            pl = -torch.min(ratio * A, ratio.clamp(0.8, 1.2) * A).mean()
            ent = -(logp_all.exp() * logp_all).sum(-1).mean()
            ((pl - 0.008 * ent) * w).backward()
            with ac(): cv = critic(x).float()
            vl = ((cv[:, 0] - ret[j]) ** 2).mean(); (vl * w).backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 0.5); nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
        opt_a.step(); opt_c.step()
    torch.cuda.synchronize(); t3 = time.perf_counter()
    vm, ut = vram()
    row = dict(tag=a.tag, sim=a.sim, team=a.team, n_sim=a.n_sim, T=T, steps=steps_per_iter, it=it,
               collect_s=round(t1 - t0, 3), infer_s=round(t_inf, 3), sim_s=round(t_sim, 3),
               value_gae_s=round(t2 - t1, 3), update_s=round(t3 - t2, 3), total_s=round(t3 - t0, 3),
               collect_sps=round(steps_per_iter / (t1 - t0)), total_sps=round(steps_per_iter / (t3 - t0)),
               consume_sps=round(steps_per_iter / (t3 - t1)), vram_used_mib=vm)
    res.append(row); print(json.dumps(row), flush=True)
