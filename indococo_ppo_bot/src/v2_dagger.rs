//! V2 phase 1 (BC + DAgger from Ripple) data collection for `indococo-train` (EXPERIMENTS.md "V2"):
//!
//! ```text
//! indococo-train v2-dagger <student_ckpt> <ripple_dir> <steps> <threads> <beta> <out_prefix> [seed]
//! ```
//!
//! Games (team size from INDOCOCO_TEAM_SIZE, Ripple is a 1v1 bot so V2 uses 1) where Ripple drives one team and
//! the student checkpoint (sampled, CPU) the other, kickoff starts, as in `ripple-h2h`. Ripple runs at its own
//! tick skip 4 (two decisions per 8-tick step) for EVERY car: on its own cars it drives, on the student's cars it
//! only labels, and with probability `beta` per car-step the student's car executes Ripple's two decisions instead
//! of the student's action (DAgger mixing: beta = 1 is plain BC on Ripple-driven states, beta = 0 pure on-policy).
//! The env's held controls (the prev-action obs floats) are what actually ran, so rows stay consistent either way.
//!
//! Label per car-step = Ripple's two ts4 controls quantized to the 90-entry table with the KWI-41 quantizer
//! (block mean, jump = any half, boost / handbrake = mean >= 0.5, weighted nearest: ground or air weights, ties ->
//! the car's previous label). Writes `<out>.obs.f32` (obs_size floats per row), `<out>.act.u8` (label) and
//! `<out>.meta.u8` (bit 0: the car executed Ripple's controls this step, bit 1: Ripple's own car, bit 2: on
//! ground), one row per car-step for every car, and prints one JSON summary line.
//!
//! shortcut: Ripple's action queue on a student car holds Ripple's own past decisions even when the student drove,
//! so its label there is "what Ripple would execute now given its own plan", not a replanned action.
use super::*;
use indococo_bot::ripple as rx;
use rlgymppo::ExternalPolicy;
use std::io::Write;

const ENVS: usize = 8;
const W_GROUND: [f32; 8] = [1., 1., 0., 0., 0., 4., 4., 1.];
const W_AIR: [f32; 8] = [0.25, 0., 1., 1., 1., 4., 4., 0.25];

fn ctl8(c: &rlgymppo::rlgym::rocketsim::CarControls) -> [f32; 8] {
    [c.throttle, c.steer, c.pitch, c.yaw, c.roll, f32::from(c.jump), f32::from(c.boost), f32::from(c.handbrake)]
}

/// KWI-41 `quantize` (gate_eval.py / extract_bc.py) for one car and one 8-tick block of two ts4 halves.
pub(super) fn quantize(table: &[[f32; 8]], halves: [[f32; 8]; 2], ground: bool, prev: usize) -> usize {
    let mut v = [0f32; 8];
    for k in 0..8 {
        v[k] = 0.5 * (halves[0][k] + halves[1][k]);
    }
    v[5] = halves[0][5].max(halves[1][5]);
    v[6] = f32::from(v[6] >= 0.5);
    v[7] = f32::from(v[7] >= 0.5);
    let w = if ground { W_GROUND } else { W_AIR };
    let mut best = (f32::INFINITY, prev);
    for (i, row) in table.iter().enumerate() {
        let mut d: f32 = (0..8).map(|k| (v[k] - row[k]).powi(2) * w[k]).sum();
        if i == prev {
            d -= 1e-6;
        }
        if d < best.0 {
            best = (d, i);
        }
    }
    best.1
}

pub fn dagger(args: &[String]) {
    init_from_default(true).expect("load collision meshes");
    let ckpt = PathBuf::from(&args[0]);
    let rdir = PathBuf::from(&args[1]);
    let steps: usize = args[2].parse().expect("steps");
    let threads: usize = args[3].parse().expect("threads");
    let beta: f64 = args[4].parse().expect("beta");
    let out = PathBuf::from(&args[5]);
    let seed: u64 = args.get(6).map_or(41, |s| s.parse().expect("seed"));
    let per = steps.div_ceil(threads);
    let t0 = std::time::Instant::now();
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind: indococo_bot::setters::SetterKind::Kickoff }];
    let res: Vec<(Vec<f32>, Vec<u8>, Vec<u8>, [u64; 6])> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (ckpt, rdir, mix) = (&ckpt, &rdir, &mix);
                s.spawn(move || worker(mix, ckpt, rdir, per, beta, seed * 1000 + t as u64))
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    });
    let w = obs_size();
    let [mut fo, mut fa, mut fm] = [".obs.f32", ".act.u8", ".meta.u8"].map(|e| {
        std::io::BufWriter::new(std::fs::File::create(format!("{}{e}", out.display())).expect("create"))
    });
    let mut tot = [0u64; 6];
    let mut rows = 0usize;
    for (o, a, m, c) in &res {
        assert_eq!(o.len(), a.len() * w);
        for x in o {
            fo.write_all(&x.to_le_bytes()).expect("write");
        }
        fa.write_all(a).expect("write");
        fm.write_all(m).expect("write");
        rows += a.len();
        for i in 0..6 {
            tot[i] += c[i];
        }
    }
    let [steps_done, wins, losses, draws, exec_rows, agree] = tot;
    println!(
        "{}",
        serde_json::json!({
            "student": ckpt, "ripple": rdir, "beta": beta, "team_size": indococo_bot::obs::team_size(),
            "steps": steps_done, "rows": rows, "obs_width": w,
            "student_rows_ripple_executed": exec_rows,
            "student_rows_label_eq_student_action": agree,
            "games": wins + losses + draws, "student_wins": wins, "student_losses": losses, "draws": draws,
            "seconds": t0.elapsed().as_secs_f64(),
        })
    );
}

struct G {
    env: BotEnv,
    state: GameState,
    obs: Vec<Vec<f32>>,
    student_team: u8,
    prev_label: Vec<usize>,
}

fn worker(mix: &[WeightedSetter], ckpt: &Path, rdir: &Path, steps: usize, beta: f64, seed: u64) -> (Vec<f32>, Vec<u8>, Vec<u8>, [u64; 6]) {
    let dev = Device::flex();
    let actor = load_actor(ckpt, &dev);
    let ripple = rx::RipplePolicy::load_cpu(rdir).expect("ripple weights");
    ripple.set_seed(seed);
    let lut = indococo_bot::action::LookupNoMask::default();
    let table: Vec<[f32; 8]> = (0..N_ACTIONS).map(|i| ctl8(&lut.controls(i))).collect();
    let mut rng = SmallRng::seed_from_u64(seed);
    let rw = ripple.obs_width();
    let new_game = |k: usize| -> G {
        let mut env = create_env(&RewardConfig::default(), mix);
        let (state, obs, _) = env.reset();
        let n = state.cars.len();
        G { env, state, obs, student_team: (k % 2) as u8, prev_label: vec![0; n] }
    };
    let mut gs: Vec<G> = (0..ENVS).map(new_game).collect();
    let (mut o, mut a, mut m) = (Vec::new(), Vec::new(), Vec::new());
    let mut c = [0u64; 6];
    let mut robs: Vec<f32> = Vec::new();
    let mut rmask: Vec<bool> = Vec::new();
    let mut done = 0usize;
    while done < steps {
        // student actions for the student cars of every game
        let sobs: Vec<&Vec<f32>> = gs
            .iter()
            .flat_map(|g| g.state.cars.iter().zip(&g.obs).filter(|((info, _), _)| info.team as u8 == g.student_team).map(|(_, o)| o))
            .collect();
        let rows = super::bc_cli::logits(&actor, &sobs, &dev);
        let mut it = rows.iter();
        let mut acts: Vec<Vec<usize>> = Vec::with_capacity(ENVS);
        let mut exec: Vec<Vec<bool>> = Vec::with_capacity(ENVS);
        for g in &gs {
            let mut ga = Vec::new();
            let mut ge = Vec::new();
            for (info, _) in &g.state.cars {
                let student = info.team as u8 == g.student_team;
                ga.push(if student { super::bc_cli::pick(it.next().expect("row"), false, &mut rng) } else { 0 });
                ge.push(!student || rng.random_bool(beta));
            }
            acts.push(ga);
            exec.push(ge);
        }
        for (g, ga) in gs.iter_mut().zip(&acts) {
            g.env.pre_step(&g.state, ga);
        }
        let ground: Vec<Vec<bool>> = gs.iter().map(|g| g.state.cars.iter().map(|(_, cs)| cs.is_on_ground()).collect()).collect();
        // two Ripple decisions (ts4) for every car of every game, batched per half
        let mut halves: Vec<Vec<[[f32; 8]; 2]>> = gs.iter().map(|g| vec![[[0.0; 8]; 2]; g.state.cars.len()]).collect();
        for h in 0..2 {
            let n: usize = gs.iter().map(|g| g.state.cars.len()).sum();
            robs.resize(n * rw, 0.0);
            rmask.resize(n * rx::N_ACTIONS, false);
            let mut r = 0;
            for g in &gs {
                for i in 0..g.state.cars.len() {
                    ripple.build(&g.state, i, &mut robs[r * rw..(r + 1) * rw], &mut rmask[r * rx::N_ACTIONS..(r + 1) * rx::N_ACTIONS]);
                    r += 1;
                }
            }
            let ra = ripple.infer(&robs, &rmask, n);
            let mut r = 0;
            for (k, g) in gs.iter_mut().enumerate() {
                for i in 0..g.state.cars.len() {
                    let ctl = rx::controls_of(ra[r]);
                    halves[k][i][h] = ctl8(&ctl);
                    if exec[k][i] {
                        g.env.arena.set_car_controls(i, ctl);
                    }
                    r += 1;
                }
                g.env.step_physics(4);
                if h == 0 {
                    g.state = g.env.current_state();
                }
            }
        }
        for (k, g) in gs.iter_mut().enumerate() {
            for i in 0..g.state.cars.len() {
                let label = quantize(&table, halves[k][i], ground[k][i], g.prev_label[i]);
                g.prev_label[i] = label;
                let ripple_car = g.state.cars[i].0.team as u8 != g.student_team;
                if !ripple_car {
                    c[4] += u64::from(exec[k][i]);
                    c[5] += u64::from(label == acts[k][i]);
                }
                o.extend_from_slice(&g.obs[i]);
                a.push(label as u8);
                m.push(u8::from(exec[k][i]) | (u8::from(ripple_car) << 1) | (u8::from(ground[k][i]) << 2));
            }
            let res = g.env.post_step();
            c[0] += 1;
            done += 1;
            if res.is_terminal || res.truncated {
                let view = g.env.get_shared_info().view(&res.state);
                match view.scoring_team() {
                    Some(t) if t == g.student_team => c[1] += 1,
                    Some(_) => c[2] += 1,
                    None => c[3] += 1,
                }
                let team = g.student_team;
                *g = new_game(usize::from(team));
            } else {
                (g.state, g.obs) = (res.state, res.obs);
            }
        }
    }
    (o, a, m, c)
}
