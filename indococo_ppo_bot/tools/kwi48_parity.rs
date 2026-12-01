//! KWI-48 scratch (never committed): GPU parity of the full-GPU TM13 path against a KWI48_DUMP stream.
//! usage: KWI48_DEBUG_TERMS=1 zstd -dc dump.k48.zst | kwi48-parity [max_print]
//! Every dumped reset / step goes through `Gpu48` (CUDA kernels + the RocketGPU ball prediction) for its game; the
//! device rewards (per term and total), terminal flags and 270 obs columns are compared with the CPU values.
use std::collections::HashMap;
use std::io::Read;

use rlgymppo_utils::rlgym::rocketsim::Gpu48;

const SLOTS: usize = 64;
const W: usize = 270;
const MAXC: usize = 6;

#[derive(Default, Clone)]
struct Err {
    n: u64,
    bad: u64,
    exact: u64,
    nonzero: u64,
    nonfinite: u64,
    max_abs: f64,
    max_rel: f64,
}
impl Err {
    fn add(&mut self, r: f32, g: f32, atol: f64, rtol: f64) -> bool {
        self.n += 1;
        if r != 0.0 {
            self.nonzero += 1;
        }
        if !g.is_finite() || !r.is_finite() {
            if !(g.is_nan() && r.is_nan()) {
                self.nonfinite += 1;
                return true;
            }
            return false;
        }
        let e = (f64::from(g) - f64::from(r)).abs();
        if e == 0.0 {
            self.exact += 1;
        }
        self.max_abs = self.max_abs.max(e);
        if f64::from(r).abs() > 1e-6 {
            self.max_rel = self.max_rel.max(e / f64::from(r).abs());
        }
        let bad = e > atol + rtol * f64::from(r).abs();
        if bad {
            self.bad += 1;
        }
        bad
    }
}

fn block_of(c: usize) -> &'static str {
    match c {
        0..9 => "ball",
        9..43 => "pads",
        43..52 => "flags",
        52..72 => "own_car",
        72..86 => "ext14",
        86..90 => "team_extra",
        90..148 => "ally_slots",
        148..235 => "opp_slots",
        235..265 => "pred_ball",
        _ => "big_pad",
    }
}

fn main() {
    let max_print: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(10);
    let pb = Gpu48::pack_bytes();
    assert_eq!(pb, indococo_bot::kwi48::PACK_BYTES, "pack layout");
    let mut gpu = Gpu48::new(SLOTS, 2, 1, 0);
    let mut packs = vec![0u8; SLOTS * pb];
    let mut mode = vec![0u8; SLOTS];
    let mut perm = vec![0xFFu8; SLOTS * MAXC];
    let mut slots: HashMap<u64, usize> = HashMap::new();
    let mut obs_link: HashMap<u64, usize> = HashMap::new();
    let mut perm_of: HashMap<u64, Vec<u8>> = HashMap::new();
    let mut reset_obs: HashMap<usize, Vec<f32>> = HashMap::new();
    let mut names: Vec<String> = Vec::new();
    let mut eraw: Vec<Err> = Vec::new();
    let mut ewtd: Vec<Err> = Vec::new();
    let mut etot = Err::default();
    let mut ecol = vec![Err::default(); W];
    let mut eterm = [Err::default(), Err::default()];
    let (mut steps, mut resets, mut obs_rows, mut skipped, mut printed) = (0u64, 0u64, 0u64, 0u64, 0usize);
    let mut by_n = [0u64; 7];
    let mut last_kind = u32::MAX;
    let mut last_rec1: Option<u64> = None;
    let mut pending_obs: Option<(u64, Vec<f32>)> = None;
    let mut last_step_slot: Option<usize> = None;
    let mut buf = Vec::new();
    std::io::stdin().lock().read_to_end(&mut buf).expect("stdin");
    let mut o = 0usize;
    let rd_u32 = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let rd_u64 = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let f32s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let mut compare_obs = |slot: usize, rows: &[f32], gpu_obs: &[f32], ecol: &mut Vec<Err>, printed: &mut usize, tick: u64| {
        let n = rows.len() / W;
        for i in 0..n {
            for c in 0..W {
                let r = rows[i * W + c];
                let g = gpu_obs[(slot * MAXC + i) * W + c];
                if ecol[c].add(r, g, 0.0, 0.0) && *printed < max_print {
                    *printed += 1;
                    println!("MISMATCH obs col {c} ({}) car {i}/{n} tick {tick} ref {r:.9} gpu {g:.9}", block_of(c));
                }
            }
        }
        n as u64
    };
    while o + 16 <= buf.len() {
        let kind = rd_u32(&buf, o);
        let key = rd_u64(&buf, o + 4);
        let len = rd_u32(&buf, o + 12) as usize;
        if o + 16 + len > buf.len() {
            break;
        }
        let p = &buf[o + 16..o + 16 + len];
        o += 16 + len;
        match kind {
            0 => {
                let nt = rd_u32(p, 0) as usize;
                let mut q = 4;
                for _ in 0..nt {
                    let l = rd_u32(p, q) as usize;
                    names.push(String::from_utf8_lossy(&p[q + 4..q + 4 + l]).into_owned());
                    q += 4 + l + 8;
                }
                eraw = vec![Err::default(); nt];
                ewtd = vec![Err::default(); nt];
            }
            1 => {
                perm_of.insert(key, p.to_vec());
                last_rec1 = Some(key);
            }
            6 => {
                let old = rd_u64(p, 0);
                if let Some(s) = slots.remove(&old) {
                    slots.insert(key, s);
                }
                if let Some(s) = obs_link.remove(&old) {
                    obs_link.insert(key, s);
                }
                if let Some(v) = perm_of.remove(&old) {
                    perm_of.insert(key, v);
                }
                if let Some((k, _)) = pending_obs.as_mut() {
                    if *k == old {
                        *k = key;
                    }
                }
                if last_rec1 == Some(old) {
                    last_rec1 = Some(key);
                }
                continue; // keep last_kind
            }
            2 => {
                let next = slots.len();
                let slot = *slots.entry(key).or_insert(next);
                assert!(slot < SLOTS, "more than {SLOTS} games in the dump");
                let ncars = rd_u32(p, 8) as usize;
                let mut pm = [0xFFu8; MAXC];
                if last_kind == 1 {
                    let ok = last_rec1.unwrap();
                    obs_link.insert(ok, slot);
                    if let Some(v) = perm_of.get(&ok) {
                        if v.len() == ncars {
                            pm[..ncars].copy_from_slice(v);
                        }
                    }
                }
                packs[slot * pb..(slot + 1) * pb].copy_from_slice(&p[..pb]);
                mode.fill(0);
                mode[slot] = 2;
                perm[slot * MAXC..(slot + 1) * MAXC].copy_from_slice(&pm);
                gpu.step(&packs, &mode, Some(&perm), None, 0);
                reset_obs.insert(slot, gpu.obs[slot * MAXC * W..(slot + 1) * MAXC * W].to_vec());
                resets += 1;
                last_step_slot = None;
            }
            3 => {
                let rows = f32s(p);
                if last_kind == 2 {
                    // reset obs: the reset just replayed for the linked game
                    if let Some(&slot) = obs_link.get(&key) {
                        let ro = reset_obs.remove(&slot).unwrap_or_default();
                        if ro.len() == MAXC * W {
                            let mut full = vec![0.0f32; SLOTS * MAXC * W];
                            full[slot * MAXC * W..(slot + 1) * MAXC * W].copy_from_slice(&ro);
                            obs_rows += compare_obs(slot, &rows, &full, &mut ecol, &mut printed, 0);
                        }
                    } else {
                        skipped += 1;
                    }
                } else {
                    pending_obs = Some((key, rows));
                }
            }
            4 => {
                let Some(&slot) = slots.get(&key) else {
                    skipped += 1;
                    last_kind = kind;
                    continue;
                };
                let ncars = rd_u32(p, 8) as usize;
                let gs = rd_u64(p, pb);
                let sl = rd_u32(p, pb + 8) as usize;
                let mut q = pb + 12 + sl;
                packs[slot * pb..(slot + 1) * pb].copy_from_slice(&p[..pb]);
                mode.fill(0);
                mode[slot] = 1;
                gpu.step(&packs, &mode, None, None, gs);
                let (raw, wtd) = gpu.debug_terms(names.len());
                let nt = names.len();
                for pass in 0..2 {
                    for t in 0..nt {
                        for i in 0..ncars {
                            let r = f32::from_le_bytes(p[q..q + 4].try_into().unwrap());
                            q += 4;
                            let src = if pass == 0 { &raw } else { &wtd };
                            let g = src[(slot * nt + t) * MAXC + i] as f32;
                            let e = if pass == 0 { &mut eraw[t] } else { &mut ewtd[t] };
                            if e.add(r, g, 1e-6, 1e-5) && printed < max_print {
                                printed += 1;
                                println!("MISMATCH {} {} car {i}/{ncars} step {steps} ref {r:.9} gpu {g:.9}", if pass == 0 { "raw" } else { "wtd" }, names[t]);
                            }
                        }
                    }
                }
                for i in 0..ncars {
                    let r = f32::from_le_bytes(p[q..q + 4].try_into().unwrap());
                    q += 4;
                    let g = gpu.rew[slot * MAXC + i];
                    if etot.add(r, g, 1e-5, 1e-5) && printed < max_print {
                        printed += 1;
                        println!("MISMATCH total car {i}/{ncars} step {steps} ref {r:.9} gpu {g:.9}");
                    }
                }
                if let Some((ok, rows)) = pending_obs.take() {
                    let linked = *obs_link.entry(ok).or_insert(slot);
                    if linked == slot {
                        let tick = rd_u64(p, 0);
                        let go = gpu.obs.clone();
                        obs_rows += compare_obs(slot, &rows, &go, &mut ecol, &mut printed, tick);
                    } else {
                        skipped += 1;
                    }
                }
                steps += 1;
                by_n[ncars.min(6)] += 1;
                last_step_slot = Some(slot);
            }
            5 => {
                if let Some(slot) = last_step_slot.take() {
                    for k in 0..2 {
                        let r = f32::from(p[k]);
                        let g = f32::from(gpu.term[slot * 2 + k]);
                        if eterm[k].add(r, g, 0.0, 0.0) && printed < max_print {
                            printed += 1;
                            println!("MISMATCH {} step {steps} ref {r} gpu {g}", if k == 0 { "terminal" } else { "truncated" });
                        }
                    }
                }
            }
            _ => {}
        }
        last_kind = kind;
    }
    let (rb, ex) = gpu.pred_counts();
    println!(
        "GPU parity: steps {steps} (1v1 {} / 2v2 {} / 3v3 {}), resets {resets}, games {}, obs rows {obs_rows}, unpaired records {skipped}, pred rebuilds {rb} extends {ex} (GPU {:.2} s)",
        by_n[2], by_n[4], by_n[6], slots.len(), gpu.gpu_s
    );
    println!("rewards: tolerance |d| <= 1e-6 + 1e-5|ref| on the f32 values (total: 1e-5 + 1e-5|ref|)");
    println!("{:<18} {:>9} {:>8} {:>9} {:>11} {:>11} {:>6} {:>6} | {:>9} {:>11} {:>11} {:>6}", "term", "samples", "nonzero", "exact", "raw_maxabs", "raw_maxrel", "bad", "nonfin", "exact", "wtd_maxabs", "wtd_maxrel", "bad");
    for t in 0..names.len() {
        let (a, b) = (&eraw[t], &ewtd[t]);
        println!("{:<18} {:>9} {:>8} {:>9} {:>11.3e} {:>11.3e} {:>6} {:>6} | {:>9} {:>11.3e} {:>11.3e} {:>6}", names[t], a.n, a.nonzero, a.exact, a.max_abs, a.max_rel, a.bad, a.nonfinite + b.nonfinite, b.exact, b.max_abs, b.max_rel, b.bad);
    }
    let e = &etot;
    println!("{:<18} {:>9} {:>8} {:>9} {:>11.3e} {:>11.3e} {:>6} {:>6}", "TOTAL", e.n, e.nonzero, e.exact, e.max_abs, e.max_rel, e.bad, e.nonfinite);
    for (k, nm) in ["terminal", "truncated"].iter().enumerate() {
        let e = &eterm[k];
        println!("{:<18} {:>9} {:>8} {:>9}  mismatches {}", nm, e.n, e.nonzero, e.exact, e.bad);
    }
    println!("obs: tolerance exact (f32 bitwise)");
    println!("{:<11} {:>5} {:>10} {:>12} {:>12} {:>10} {:>9}", "block", "cols", "values", "max_abs", "max_rel", "mismatch", "nonfinite");
    for b in ["ball", "pads", "flags", "own_car", "ext14", "team_extra", "ally_slots", "opp_slots", "pred_ball", "big_pad"] {
        let mut s = Err::default();
        let mut nc = 0;
        for c in 0..W {
            if block_of(c) == b {
                nc += 1;
                let x = &ecol[c];
                s.n += x.n;
                s.bad += x.bad;
                s.nonfinite += x.nonfinite;
                s.max_abs = s.max_abs.max(x.max_abs);
                s.max_rel = s.max_rel.max(x.max_rel);
            }
        }
        println!("{:<11} {:>5} {:>10} {:>12.3e} {:>12.3e} {:>10} {:>9}", b, nc, s.n, s.max_abs, s.max_rel, s.bad, s.nonfinite);
    }
    println!("per column (max_abs, mismatches) where not exact:");
    for c in 0..W {
        if ecol[c].bad > 0 {
            println!("  col {c:3} {:<10} max_abs {:.3e} mismatches {}", block_of(c), ecol[c].max_abs, ecol[c].bad);
        }
    }
}
