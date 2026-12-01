#!/usr/bin/env python3
"""V2 phase 1: BC + DAgger from Ripple with a KL anchor to TM13 (EXPERIMENTS.md "V2").

    python bc_dagger.py --actor start.safetensors --teacher tm13.safetensors \
        --ripple data/r0 [data/r1 ...] --team data/team2.f32 data/team3.f32 --out bc.pt \
        [--steps 6000] [--batch 8192] [--lr 1e-4] [--kl 1.0] [--smooth 0.1]

Loss = CE(student, Ripple label) on the `indococo-train v2-dagger` rows (1v1, every car: Ripple-driven and
student-driven states, label = Ripple's two ts4 decisions quantized to the 90 table)
     + kl * KL(TM13 || student) on TM13's own 2v2/3v3 states (`indococo-train normal-obs`), so team play is kept.
Same actor layout and .pt output as tools/bc/bc_pretrain.py (FR5/FR6), which `indococo-train import` reads.
A fixed 2% of each Ripple file (contiguous tail, whole games stay together mostly) is held out: val CE / top-1 /
agreement are logged with the train numbers to <out>_log.jsonl.
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bc"))
from bc_pretrain import load_st, net, fwd  # noqa: E402  (same 270 -> 2048,2048,1024,1024 -> 90 MLP)

OBS, ACT = 270, 90


def load_ripple(prefixes):
    xs, ys, ms = [], [], []
    for p in prefixes:
        x = np.fromfile(p + ".obs.f32", np.float32).reshape(-1, OBS)
        y = np.fromfile(p + ".act.u8", np.uint8)
        m = np.fromfile(p + ".meta.u8", np.uint8)
        assert len(x) == len(y) == len(m), p
        xs.append(x); ys.append(y); ms.append(m)
    return xs, ys, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor", required=True)
    ap.add_argument("--teacher", required=True, help="KL anchor for team play (TM13 actor .safetensors)")
    ap.add_argument("--ripple", nargs="+", required=True)
    ap.add_argument("--team", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl", type=float, default=1.0)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--val", type=float, default=0.02)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    sd, tsd = load_st(a.actor), load_st(a.teacher)
    assert sd["model.0.weight"].shape[1] == OBS == tsd["model.0.weight"].shape[1], "V2 is obs270"
    student, teacher = net(OBS), net(OBS)
    student.load_state_dict(sd); teacher.load_state_dict(tsd)
    student.to(dev); teacher.to(dev).eval()
    xs, ys, ms = load_ripple(a.ripple)
    tr_x, tr_y, va_x, va_y, va_m = [], [], [], [], []
    for x, y, m in zip(xs, ys, ms):
        cut = int(len(x) * (1 - a.val))
        tr_x.append(x[:cut]); tr_y.append(y[:cut]); va_x.append(x[cut:]); va_y.append(y[cut:]); va_m.append(m[cut:])
    cx = torch.from_numpy(np.concatenate(tr_x)).to(dev)
    cy = torch.from_numpy(np.concatenate(tr_y).astype(np.int64)).to(dev)
    vx = torch.from_numpy(np.concatenate(va_x)).to(dev)
    vy = torch.from_numpy(np.concatenate(va_y).astype(np.int64)).to(dev)
    vm = torch.from_numpy(np.concatenate(va_m)).to(dev)
    nx = torch.from_numpy(np.concatenate([np.fromfile(p, np.float32).reshape(-1, OBS) for p in a.team])).to(dev)
    nv = nx[-min(20000, len(nx) // 50):]
    print(f"ripple rows train {len(cx)} val {len(vx)}, team rows {len(nx)}", flush=True)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.1)
    log = open(os.path.splitext(a.out)[0] + "_log.jsonl", "w")

    @torch.no_grad()
    def evaluate():
        student.eval()
        out = {}
        lv, lt = [], []
        for i in range(0, len(vx), 16384):
            lv.append(fwd(student, vx[i:i + 16384])); lt.append(fwd(teacher, vx[i:i + 16384]))
        lv, lt = torch.cat(lv), torch.cat(lt)
        out["val_ce"] = F.cross_entropy(lv, vy).item()
        out["val_top1"] = (lv.argmax(1) == vy).float().mean().item()
        ripple_car = (vm & 2) > 0
        out["val_top1_ripple_driven"] = (lv.argmax(1) == vy)[ripple_car].float().mean().item()
        out["val_top1_student_states"] = (lv.argmax(1) == vy)[~ripple_car].float().mean().item()
        out["tm13_val_top1"] = (lt.argmax(1) == vy).float().mean().item()   # how far Ripple is from TM13 in 1v1
        tl = F.log_softmax(fwd(teacher, nv), 1); sl = F.log_softmax(fwd(student, nv), 1)
        out["team_kl_val"] = (tl.exp() * (tl - sl)).sum(1).mean().item()
        out["team_argmax_agree_val"] = (sl.argmax(1) == tl.argmax(1)).float().mean().item()
        student.train()
        return out

    t0 = time.time()
    first = evaluate(); first["step"] = 0
    print(json.dumps(first), flush=True); log.write(json.dumps(first) + "\n")
    for step in range(1, a.steps + 1):
        i = torch.randint(len(cx), (a.batch,), device=dev); j = torch.randint(len(nx), (a.batch,), device=dev)
        lc = fwd(student, cx[i])
        ce = F.cross_entropy(lc, cy[i], label_smoothing=a.smooth)
        with torch.no_grad():
            tl = F.log_softmax(fwd(teacher, nx[j]), 1)
        sl = F.log_softmax(fwd(student, nx[j]), 1)
        kl = (tl.exp() * (tl - sl)).sum(1).mean()
        loss = ce + a.kl * kl
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0 or step == a.steps:
            r = dict(step=step, ce=ce.item(), acc=(lc.argmax(1) == cy[i]).float().mean().item(), kl=kl.item(),
                     lr=sched.get_last_lr()[0], s=round(time.time() - t0, 1))
            if step % 1000 == 0 or step == a.steps:
                r.update(evaluate())
            print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
    from collections import OrderedDict
    torch.save(OrderedDict({k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()}), a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
