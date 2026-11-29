import sys, time, subprocess, torch, json
from carl.gymnasium import CARLTorchVectorEnv
from carl import ACTION_NVECS
def vram():
    o = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"]).decode().split(",")
    return int(o[0]), int(o[1])
team = int(sys.argv[1]); secs = float(sys.argv[2])
for n in [int(x) for x in sys.argv[3].split(",")]:
    if vram()[0] > 20000: print("VRAM guard, stop", flush=True); break
    env = CARLTorchVectorEnv(n_sim=n, n_blue=team, n_orange=team, frameskip=8, copy_outputs=False)
    env.reset()
    nv = torch.tensor(ACTION_NVECS, device=env.device); shape = env.action_space.shape
    def act(): return (torch.rand(shape, device=env.device) * nv).long().to(torch.float32)
    for _ in range(20): env.step(act())
    torch.cuda.synchronize(); t0 = time.time(); steps = 0
    while time.time() - t0 < secs:
        for _ in range(10): env.step(act())
        torch.cuda.synchronize(); steps += 10
    el = time.time() - t0; vm, ut = vram()
    print(json.dumps(dict(sim="CARL@57d9d7a", team=team, n_sim=n, env_steps_s=round(steps*n/el), arena_ticks_s=round(steps*n*8/el), car_steps_s=round(steps*n*2*team/el), vram_used_mib=vm, util=ut)), flush=True)
    env.close(); del env; torch.cuda.empty_cache()
