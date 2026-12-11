//! V2i search distillation (Emmett Johnson's spec, 2026-12-11; README "V2i distillation pipeline").
//!
//! Teacher labels for an auxiliary cross-entropy term next to PPO, produced off the rollout loop:
//!
//! * **Capture** ([capture], called from SharedInfo::pre_physics on the collect thread after the step's controls are set):
//!   picks armed chain states (stream A) and high-leverage states (stream B), copies the env's CPU arena into a pooled
//!   arena and try-sends it on a bounded channel. Never blocks: a full queue or an empty pool drops the snapshot.
//! * **Teachers** (src/bin/train.rs distill_teachers): CPU threads label snapshots with chain_search (stream A: plan_entry on a
//!   dash intent, plan on an armed landing / chain_seed spawn) or the batched 1 s planner (stream B, only overrides).
//!   The winning controls map to the nearest of the 90 discrete actions ([nearest_action]).
//! * **Ring** ([Ring]): per-stream FIFO halves of a fixed capacity, oldest evicted; [Ring::sample] draws ~50/50.
//! * **Loss** (fork patch v2/patches/indococo-ppo-v2i-distill.patch): per PPO mini-batch, CE(pi(obs), teacher action) with
//!   weight [capped_weight] (base 0.05, eff_weight * CE <= cap_frac * PPO policy-loss reference).
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Mutex, OnceLock};

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rlgymppo_utils::rlgym::GameState;
use rlgymppo_utils::rocketsim::{Arena, CarControls, Vec3A};
use serde::Deserialize;

use crate::action::{LookupNoMask, N_ACTIONS};

pub const STREAM_CHAIN: u8 = 0;
pub const STREAM_PLANNER: u8 = 1;

/// [distill] of the train config. Defaults = Emmett's V2i spec (d2500 gate for stream A on regular episodes, ungated on
/// chain_seed; planner PLAN_STRIDE 16, K 4, M 2, mix leaf).
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DistillCfg {
    pub enabled: bool,
    /// Base aux CE weight.
    pub weight: f32,
    /// eff_weight * CE <= cap_frac * reference.
    pub cap_frac: f32,
    /// Cap reference: "magnitude" = mean |clipped surrogate| of the mini-batch (default), "signed" = |PPO policy loss|
    /// (the signed mean, ~1e-4 with normalized advantages, which would hold the weight near 0).
    pub cap_ref: String,
    /// Teacher rows per PPO mini-batch; the aux term starts once the ring holds min_fill rows.
    pub batch: usize,
    pub min_fill: usize,
    /// Ring capacity (rows, split evenly between the two streams).
    pub ring_cap: usize,
    /// Teacher threads per stream and rayon threads per teacher.
    pub chain_threads: usize,
    pub chain_pool: usize,
    pub planner_threads: usize,
    pub planner_pool: usize,
    /// Pooled snapshot arenas per stream and team size (= max snapshots in flight).
    pub queue: usize,
    /// Capture probability per qualifying (env, car, step).
    pub p_chain: f64,
    pub p_planner: f64,
    /// Stream A gate on regular episodes (Emmett's d2500: car >= gate_dist from the ball, no opponent within gate_opp of
    /// the ball closing on it; no closing-speed term).
    pub gate_dist: f32,
    pub gate_opp: f32,
    pub plan_stride: u8,
    pub plan_k: usize,
    pub plan_m: usize,
    pub plan_margin: f32,
}

impl Default for DistillCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            weight: 0.05,
            cap_frac: 0.10,
            cap_ref: "magnitude".into(),
            batch: 1024,
            min_fill: 1024,
            ring_cap: 20_000,
            chain_threads: 2,
            chain_pool: 2,
            planner_threads: 2,
            planner_pool: 2,
            queue: 8,
            p_chain: 0.5,
            p_planner: 0.01,
            gate_dist: 2500.0,
            gate_opp: 1000.0,
            plan_stride: 16,
            plan_k: 4,
            plan_m: 2,
            plan_margin: 0.1,
        }
    }
}

/// Aux weight after the cap: min(base, cap_frac * |reference| / aux), 0 for a non-finite / non-positive aux.
#[must_use]
pub fn capped_weight(base: f32, cap_frac: f32, aux: f32, reference: f32) -> f32 {
    if !(aux.is_finite() && reference.is_finite()) || aux <= 0.0 || base <= 0.0 {
        return 0.0;
    }
    base.min(cap_frac.max(0.0) * reference.abs() / aux)
}

/// Fixed-capacity teacher buffer: (obs, teacher action) per stream, each stream holding at most cap / 2 rows (oldest
/// evicted), so a fast stream never pushes the other out and labels stay fresh as the policy changes.
pub struct Ring {
    half: usize,
    q: [VecDeque<(Vec<f32>, u16)>; 2],
}

impl Ring {
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self { half: (cap / 2).max(1), q: [VecDeque::new(), VecDeque::new()] }
    }

    pub fn push(&mut self, stream: u8, obs: Vec<f32>, act: usize) {
        assert!(act < N_ACTIONS, "teacher action {act} out of range");
        let q = &mut self.q[usize::from(stream.min(1))];
        if q.len() >= self.half {
            q.pop_front();
        }
        q.push_back((obs, act as u16));
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.q[0].len() + self.q[1].len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn stream_len(&self, s: u8) -> usize {
        self.q[usize::from(s.min(1))].len()
    }

    /// n rows (with replacement): half from each stream when both hold rows, else all from the filled one. Returns the
    /// flat obs (n x width), actions, and rows drawn per stream.
    pub fn sample(&self, n: usize, rng: &mut SmallRng) -> Option<(Vec<f32>, Vec<i64>, [usize; 2])> {
        if self.is_empty() || n == 0 {
            return None;
        }
        let na = match (self.q[0].is_empty(), self.q[1].is_empty()) {
            (false, false) => n / 2,
            (false, true) => n,
            _ => 0,
        };
        let width = self.q[0].front().or(self.q[1].front()).map_or(0, |r| r.0.len());
        let (mut obs, mut acts) = (Vec::with_capacity(n * width), Vec::with_capacity(n));
        for k in 0..n {
            let q = &self.q[usize::from(k >= na)];
            let (o, a) = &q[rng.random_range(0..q.len())];
            obs.extend_from_slice(o);
            acts.push(i64::from(*a));
        }
        Some((obs, acts, [na, n - na]))
    }
}

/// Dodge direction of a jump input as RocketSim reads it: (forward = -pitch, side = yaw + roll), clamped.
fn dodge_vec(c: &CarControls) -> (f32, f32) {
    (-c.pitch, (c.yaw + c.roll).clamp(-1.0, 1.0))
}

/// Nearest discrete action to a search control. A jump control only maps to jump actions, matched on the dodge direction
/// first (the press is what the search found); a no-jump control only maps to no-jump actions, matched on all axes.
#[must_use]
pub fn nearest_action(c: &CarControls) -> usize {
    static TABLE: OnceLock<Vec<CarControls>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let p = LookupNoMask::default();
        (0..N_ACTIONS).map(|i| p.controls(i)).collect()
    });
    let b = |x: bool| f32::from(u8::from(x));
    let dist = |a: &CarControls| -> f32 {
        let sq = |x: f32| x * x;
        if a.jump != c.jump {
            return f32::INFINITY;
        }
        if c.jump {
            let ((f0, s0), (f1, s1)) = (dodge_vec(c), dodge_vec(a));
            4.0 * (sq(f0 - f1) + sq(s0 - s1)) + 0.25 * (sq(a.throttle - c.throttle) + sq(b(a.boost) - b(c.boost)) + sq(b(a.handbrake) - b(c.handbrake))) + 0.1 * sq(a.steer - c.steer)
        } else {
            sq(a.pitch - c.pitch) + sq(a.yaw - c.yaw) + sq(a.roll - c.roll) + sq(a.throttle - c.throttle) + sq(a.steer - c.steer) + 0.5 * (sq(b(a.boost) - b(c.boost)) + sq(b(a.handbrake) - b(c.handbrake)))
        }
    };
    (0..table.len()).min_by(|&i, &j| dist(&table[i]).total_cmp(&dist(&table[j]))).expect("action table")
}

/// What a teacher should search on a snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A policy dash intent (held = the V2 macro releases a held jump this step).
    Entry { held: bool },
    /// An armed landing (dash landed within the last step) or a chain_seed spawn.
    Link,
    /// A high-leverage state for the 1 s planner.
    Plan,
}

/// A captured state: the env's arena (pooled copy), the car and its policy controls for this step.
pub struct Snap {
    pub kind: Kind,
    pub arena: Arena,
    pub car: usize,
    pub base: CarControls,
}

impl Snap {
    #[must_use]
    pub fn stream(&self) -> u8 {
        if self.kind == Kind::Plan { STREAM_PLANNER } else { STREAM_CHAIN }
    }
}

/// Process-wide distillation state: config, snapshot channels and arena pools, the ring and counters.
pub struct Hub {
    pub cfg: DistillCfg,
    tx: [SyncSender<Snap>; 2],
    rx: [Mutex<Option<Receiver<Snap>>>; 2],
    /// Free pooled arenas per stream and cars-per-team (index 1..=3) and how many each pool has built.
    pool: [[Mutex<(Vec<Arena>, usize)>; 4]; 2],
    pub ring: Mutex<Ring>,
    rng: Mutex<SmallRng>,
    pub offered: [AtomicU64; 2],
    pub dropped: [AtomicU64; 2],
    pub searched: [AtomicU64; 2],
    pub labels: [AtomicU64; 2],
    /// Learner side: (sum CE, sum eff weight, sum top-1 agreement, sum signed |policy loss|, sum magnitude, mini-batches).
    learn: Mutex<[f64; 6]>,
    last_report: Mutex<(std::time::Instant, u64)>,
}

static HUB: OnceLock<Hub> = OnceLock::new();
static ON: AtomicBool = AtomicBool::new(false);

/// Installs the hub (once per process) and turns capture on.
pub fn install(cfg: DistillCfg) -> &'static Hub {
    let q = cfg.queue.max(1);
    let (ta, ra) = sync_channel(q);
    let (tb, rb) = sync_channel(q);
    let ring = Ring::new(cfg.ring_cap);
    let hub = HUB.get_or_init(|| Hub {
        cfg,
        tx: [ta, tb],
        rx: [Mutex::new(Some(ra)), Mutex::new(Some(rb))],
        pool: Default::default(),
        ring: Mutex::new(ring),
        rng: Mutex::new(SmallRng::seed_from_u64(0x5eed_d157)),
        offered: Default::default(),
        dropped: Default::default(),
        searched: Default::default(),
        labels: Default::default(),
        learn: Mutex::new([0.0; 6]),
        last_report: Mutex::new((std::time::Instant::now(), 0)),
    });
    ON.store(hub.cfg.enabled, Relaxed);
    hub
}

#[must_use]
pub fn hub() -> Option<&'static Hub> {
    HUB.get()
}

impl Hub {
    /// The receiver of a stream (taken once; teachers of a stream share it behind a mutex).
    pub fn take_rx(&self, stream: u8) -> Option<Receiver<Snap>> {
        self.rx[usize::from(stream.min(1))].lock().ok()?.take()
    }

    /// Returns a snapshot's arena to its pool.
    pub fn recycle(&self, s: Snap) {
        let per = (s.arena.num_cars() / 2).clamp(1, 3);
        if let Ok(mut p) = self.pool[usize::from(s.stream())][per].lock() {
            p.0.push(s.arena);
        }
    }

    pub fn push_label(&self, stream: u8, obs: Vec<f32>, act: usize) {
        self.labels[usize::from(stream.min(1))].fetch_add(1, Relaxed);
        if let Ok(mut r) = self.ring.lock() {
            r.push(stream, obs, act);
        }
    }

    fn offer(&self, kind: Kind, arena: &Arena, car: usize) {
        let stream = if kind == Kind::Plan { STREAM_PLANNER } else { STREAM_CHAIN };
        let si = usize::from(stream);
        self.offered[si].fetch_add(1, Relaxed);
        let per = (arena.num_cars() / 2).clamp(1, 3);
        // a free pooled arena (state copy, cheap) or a new clone while the pool is below its size; else drop
        let pooled = {
            let Ok(mut p) = self.pool[si][per].try_lock() else {
                self.dropped[si].fetch_add(1, Relaxed);
                return;
            };
            match p.0.pop() {
                Some(mut a) => {
                    a.copy_state_from(arena);
                    Some(a)
                }
                None if p.1 < self.cfg.queue.max(1) => {
                    p.1 += 1;
                    Some(arena.clone())
                }
                None => None,
            }
        };
        let Some(a) = pooled else {
            self.dropped[si].fetch_add(1, Relaxed);
            return;
        };
        let snap = Snap { kind, arena: a, car, base: *arena.get_car_controls(car) };
        match self.tx[si].try_send(snap) {
            Ok(()) => {}
            Err(TrySendError::Full(s) | TrySendError::Disconnected(s)) => {
                self.dropped[si].fetch_add(1, Relaxed);
                self.recycle(s);
            }
        }
    }

    /// Learner: a teacher batch of n rows once the ring holds min_fill rows.
    pub fn sample_batch(&self) -> Option<(Vec<f32>, Vec<i64>, usize)> {
        let ring = self.ring.lock().ok()?;
        if ring.len() < self.cfg.min_fill.max(1) {
            return None;
        }
        let mut rng = self.rng.lock().ok()?;
        let (obs, acts, _) = ring.sample(self.cfg.batch.max(1), &mut rng)?;
        let n = acts.len();
        Some((obs, acts, n))
    }

    /// Learner: capped weight for this mini-batch from its CE and the two PPO references.
    #[must_use]
    pub fn weight(&self, ce: f32, signed_abs: f32, magnitude: f32) -> f32 {
        let r = if self.cfg.cap_ref == "signed" { signed_abs } else { magnitude };
        capped_weight(self.cfg.weight, self.cfg.cap_frac, ce, r)
    }

    pub fn record(&self, ce: f32, w: f32, agree: f32, signed_abs: f32, magnitude: f32) {
        if let Ok(mut l) = self.learn.lock() {
            for (k, v) in [ce, w, agree, signed_abs, magnitude].into_iter().enumerate() {
                l[k] += f64::from(v);
            }
            l[5] += 1.0;
        }
    }

    /// Distill/* metrics since the last call.
    pub fn report(&self) -> Vec<(String, f64)> {
        let (len, a, b) = self.ring.lock().map_or((0, 0, 0), |r| (r.len(), r.stream_len(0), r.stream_len(1)));
        let l = self.learn.lock().map(|mut l| std::mem::replace(&mut *l, [0.0; 6])).unwrap_or([0.0; 6]);
        let total = self.labels[0].load(Relaxed) + self.labels[1].load(Relaxed);
        let rate = self.last_report.lock().map_or(0.0, |mut lr| {
            let dt = lr.0.elapsed().as_secs_f64().max(1e-3);
            let r = (total - lr.1) as f64 / dt;
            *lr = (std::time::Instant::now(), total);
            r
        });
        let n = l[5].max(1.0);
        let mut out = vec![
            ("Distill/buf_len".to_string(), len as f64),
            ("Distill/chain_frac".to_string(), a as f64 / len.max(1) as f64),
            ("Distill/planner_frac".to_string(), b as f64 / len.max(1) as f64),
            ("Distill/labels_per_s".to_string(), rate),
            ("Distill/aux_batches".to_string(), l[5]),
        ];
        if l[5] > 0.0 {
            out.extend([
                ("Distill/loss".to_string(), l[0] / n),
                ("Distill/weight_eff".to_string(), l[1] / n),
                ("Distill/top1_agree".to_string(), l[2] / n),
                ("Distill/ppo_pl_abs".to_string(), l[3] / n),
                ("Distill/ppo_pl_mag".to_string(), l[4] / n),
                ("Distill/aux_share".to_string(), l[1] * l[0] / l[4].max(1e-12)),
            ]);
        }
        for (s, name) in [(0usize, "chain"), (1, "planner")] {
            out.push((format!("Distill/{name}_offered"), self.offered[s].load(Relaxed) as f64));
            out.push((format!("Distill/{name}_dropped"), self.dropped[s].load(Relaxed) as f64));
            out.push((format!("Distill/{name}_searched"), self.searched[s].load(Relaxed) as f64));
            out.push((format!("Distill/{name}_labels"), self.labels[s].load(Relaxed) as f64));
        }
        out
    }
}

/// The learner's view (fork patch indococo-ppo-v2i-distill.patch).
impl rlgymppo::distill::Source for Hub {
    fn sample(&self) -> Option<(Vec<f32>, Vec<i64>, usize)> {
        self.sample_batch()
    }
    fn weight(&self, ce: f32, signed_abs: f32, magnitude: f32) -> f32 {
        Hub::weight(self, ce, signed_abs, magnitude)
    }
    fn record(&self, ce: f32, w: f32, agree: f32, signed_abs: f32, magnitude: f32) {
        Hub::record(self, ce, w, agree, signed_abs, magnitude);
    }
    fn report(&self) -> Vec<(String, f64)> {
        Hub::report(self)
    }
}

/// Per-env capture state kept in SharedInfo: dodge-in-air flag per car (armed-landing detection at step resolution) and
/// whether this is the episode's first step (a chain_seed spawn is an armed landing).
#[derive(Clone, Debug, Default)]
pub struct CaptureState {
    pub dodge_air: Vec<bool>,
    pub fresh: bool,
}

/// Collect thread, per env and step, after the step's controls are set and before its physics. Cheap unless capture is
/// on; never blocks (pool try_lock, channel try_send).
pub fn capture(arena: &Arena, state: &GameState, setter: &str, drill: bool, cs: &mut CaptureState, rng: &mut SmallRng) {
    if !ON.load(Relaxed) {
        return;
    }
    let Some(h) = HUB.get() else { return };
    let n = arena.num_cars();
    if cs.dodge_air.len() != n {
        cs.dodge_air = vec![false; n];
    }
    let seeded = setter == "chain_seed";
    let fresh = std::mem::take(&mut cs.fresh);
    let ball = state.ball.phys;
    let g = crate::chain_search::Gate { on: true, dist: h.cfg.gate_dist, opp: h.cfg.gate_opp, close: f32::INFINITY };
    for i in 0..n {
        let st = arena.get_car_state(i);
        let w = crate::chain_search::wheels(st);
        let landed = cs.dodge_air[i] && w >= 3 && st.phys.pos.z < crate::chain_search::POP_Z;
        if st.has_flipped && w < 3 {
            cs.dodge_air[i] = true;
        } else if landed || st.is_on_ground() && !st.has_flipped {
            cs.dodge_air[i] = false;
        }
        let now = arena.get_car_controls(i);
        let dir = now.pitch <= 0.0 && now.pitch.abs() + now.yaw.abs() + now.roll.abs() >= rlgymppo::dash_macro::DODGE_DEADZONE;
        let low = st.phys.pos.z < rlgymppo::dash_macro::MAX_Z && !st.is_demoed;
        let flip_left = !st.has_flipped && !st.has_double_jumped;
        // dash intent: a fresh dodge press after a floor jump, or the macro releasing a held jump (held = true)
        let fresh_press = now.jump && dir && !st.prev_controls().jump && st.has_jumped && flip_left && !st.is_on_ground() && low;
        let held = rlgymppo::dash_macro::enabled() && rlgymppo::dash_macro::wants_release(st.prev_controls(), now, st);
        let kind = if fresh_press || held {
            Some(Kind::Entry { held })
        } else if (seeded && fresh && i < 2) || (landed && crate::chain_search::flip_ready(st)) {
            Some(Kind::Link)
        } else {
            None
        };
        if let Some(k) = kind {
            let team = |j: usize| state.cars.get(j).map(|c| c.0.team as u8);
            let opps: Vec<(Vec3A, Vec3A)> = (0..n).filter(|&j| team(j) != team(i)).map(|j| { let p = arena.get_car_state(j).phys; (p.pos, p.vel) }).collect();
            let ungated = seeded;
            if (ungated || crate::chain_search::gate_block(&g, (st.phys.pos, st.phys.vel), (ball.pos, ball.vel), &opps) == 0) && rng.random_bool(h.cfg.p_chain.clamp(0.0, 1.0)) {
                h.offer(k, arena, i);
            }
            continue;
        }
        // stream B: kickoffs (ball at rest at center), Galactus drills, shots / saves (ball within 1500 of the car and
        // within 3000 of a goal line or moving > 1500 uu/s toward one)
        let bp = ball.pos;
        let kickoff = bp.x.abs() < 1.0 && bp.y.abs() < 1.0 && ball.vel.length() < 1.0;
        let near = (st.phys.pos - bp).length() < 1500.0;
        let goalward = bp.y.abs() > 2120.0 || ball.vel.y.abs() > 1500.0;
        if (kickoff || drill || near && goalward) && rng.random_bool(h.cfg.p_planner.clamp(0.0, 1.0)) {
            h.offer(Kind::Plan, arena, i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_holds_the_aux_share_under_the_limit() {
        // small aux: the base weight; large aux: capped so w * aux == cap * |ref|
        assert_eq!(capped_weight(0.05, 0.10, 0.1, 1.0), 0.05);
        let w = capped_weight(0.05, 0.10, 3.0, 0.8);
        assert!((w * 3.0 - 0.08).abs() < 1e-6, "w {w}");
        for (aux, r) in [(0.01, 1e-4), (2.5, -0.3), (4.4, 2.0), (1e-6, 1e-6)] {
            let w = capped_weight(0.05, 0.10, aux, r);
            assert!(w <= 0.05 && w * aux <= 0.10 * r.abs() + 1e-9, "aux {aux} ref {r}: w {w}");
        }
        assert_eq!(capped_weight(0.05, 0.10, f32::NAN, 1.0), 0.0);
        assert_eq!(capped_weight(0.05, 0.10, 1.0, f32::INFINITY), 0.0);
        assert_eq!(capped_weight(0.05, 0.10, 0.0, 1.0), 0.0);
    }

    #[test]
    fn ring_evicts_oldest_per_stream_and_samples_balanced() {
        let mut r = Ring::new(8); // 4 per stream
        for k in 0..10 {
            r.push(STREAM_CHAIN, vec![k as f32, 0.0], k);
        }
        assert_eq!(r.stream_len(STREAM_CHAIN), 4);
        let mut rng = SmallRng::seed_from_u64(1);
        let (obs, acts, split) = r.sample(64, &mut rng).expect("rows");
        assert_eq!(split, [64, 0], "one stream filled: all from it");
        assert!(acts.iter().all(|&a| (6..10).contains(&a)), "oldest evicted: {acts:?}");
        assert_eq!(obs.len(), 128);
        assert!(obs.chunks(2).zip(&acts).all(|(o, &a)| o[0] == a as f32), "rows stay paired");
        for k in 0..3 {
            r.push(STREAM_PLANNER, vec![100.0 + k as f32, 1.0], 50 + k);
        }
        let (_, acts, split) = r.sample(64, &mut rng).expect("rows");
        assert_eq!(split, [32, 32]);
        assert_eq!(acts.iter().filter(|&&a| a >= 50).count(), 32);
        assert_eq!(r.len(), 7);
        assert!(Ring::new(4).sample(4, &mut rng).is_none());
    }

    #[test]
    fn search_controls_map_to_matching_dodges() {
        let table = LookupNoMask::default();
        for (k, &(pitch, roll)) in crate::chain_search::DIRS.iter().enumerate() {
            let c = CarControls { jump: true, pitch, roll, throttle: 0.0, handbrake: true, ..CarControls::DEFAULT };
            let a = table.controls(nearest_action(&c));
            assert!(a.jump, "dir {k}: mapped action must press jump");
            let ((f0, s0), (f1, s1)) = (dodge_vec(&c), dodge_vec(&a));
            assert_eq!((f0.signum() as i32 * i32::from(f0 != 0.0), s0.signum() as i32 * i32::from(s0 != 0.0)), (f1.signum() as i32 * i32::from(f1 != 0.0), s1.signum() as i32 * i32::from(s1 != 0.0)), "dir {k}: {c:?} -> {a:?}");
        }
        // a wait (no jump) never maps to a jump action, and the table's own actions map to themselves (or an exact twin)
        let w = table.controls(nearest_action(&crate::chain_search::wait_ctl(-1.0)));
        assert!(!w.jump);
        for i in 0..N_ACTIONS {
            let c = table.controls(i);
            let j = nearest_action(&c);
            assert_eq!(format!("{:?}", table.controls(j)), format!("{c:?}"), "action {i} -> {j}");
        }
    }

    /// The mapped discrete action executes the search's diagonal dodge in the sim, both as an entry (a floor jump held one
    /// step, then the press through the V2 macro's 1-tick release, as the trainer steps it; forward diagonals must dodge) and as a chain link (from a
    /// Titan link-seed landing). The mapped action must dodge exactly when the raw search control does, with the same
    /// flip-torque direction.
    #[test]
    fn mapped_action_executes_the_diagonal_dodge() {
        use crate::chain_search::{Cand, DIRS, cand_ctl};
        use rlgymppo::rlgym::rocketsim::{CarBodyConfig, GameMode, Team, init};
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let table = LookupNoMask::default();
        let sgn = |x: f32| if x > 0.05 { 1 } else if x < -0.05 { -1 } else { 0 };
        // 8 ticks of ctl (V2 macro release on the first tick); returns (dodged, flip torque signs)
        let step = |a: &mut Arena, c: usize, ctl: CarControls| {
            a.set_car_controls(c, ctl);
            let rel = rlgymppo::dash_macro::release(a);
            a.step_tick();
            rlgymppo::dash_macro::restore(a, &rel);
            for _ in 0..7 {
                a.step_tick();
            }
            let st = a.get_car_state(c);
            (st.has_flipped, (sgn(st.flip_rel_torque.x), sgn(st.flip_rel_torque.y)))
        };
        let diag = [1usize, 2, 5, 6];
        // entry: kickoff spawn, settle, jump held one step, then the dodge press
        let mut entry = Arena::new(GameMode::Soccar);
        let c = entry.add_car(Team::Blue, CarBodyConfig::OCTANE);
        entry.reset_to_random_kickoff(Some(0));
        for _ in 0..60 {
            entry.step_tick();
        }
        step(&mut entry, c, CarControls { jump: true, ..CarControls::DEFAULT });
        let mut entry_dodges = 0;
        for &d in &diag {
            let raw = cand_ctl(Cand { delay: 0, dir: d, roll: 0 }, 0, &CarControls::DEFAULT);
            let mapped = table.controls(nearest_action(&raw));
            let (mut a, mut b) = (entry.clone(), entry.clone());
            let (ra, ma) = (step(&mut a, c, raw), step(&mut b, c, mapped));
            assert_eq!(ra, ma, "entry dir {d} {:?}: raw {ra:?} vs mapped {ma:?} ({mapped:?})", DIRS[d]);
            // the macro only gives the press back to forward / sideways dodges (pitch <= 0); backward stays a held jump
            if DIRS[d].0 <= 0.0 {
                assert!(ra.0, "entry dir {d} {:?}: forward diagonal must dodge", DIRS[d]);
                assert!(ra.1 .0 != 0 && ra.1 .1 != 0, "entry dir {d}: diagonal torque on both axes {:?}", ra.1);
                entry_dodges += 1;
            }
        }
        assert!(entry_dodges >= 2, "both forward diagonals must be tested");
        // chain link: Titan land seed (armed landing pose), press now
        let mut link = Arena::new(GameMode::Soccar);
        let c = link.add_car(Team::Blue, CarBodyConfig::OCTANE);
        link.sleep_ball();
        link.edit_ball_state(|b| b.phys.pos = Vec3A::new(3500.0, 4500.0, 93.0));
        let s = crate::chain_seed::link_seeds().iter().find(|s| !s.pre).expect("a land seed");
        link.set_car_state_full(c, crate::chain_stage0::link_car(s, None));
        link.step_tick();
        let mut flipped = 0;
        for &d in &diag {
            let raw = cand_ctl(Cand { delay: 0, dir: d, roll: 0 }, 0, &CarControls::DEFAULT);
            let mapped = table.controls(nearest_action(&raw));
            let (mut a, mut b) = (link.clone(), link.clone());
            let (ra, ma) = (step(&mut a, c, raw), step(&mut b, c, mapped));
            assert_eq!(ra, ma, "link dir {d}: raw {ra:?} vs mapped {ma:?} ({mapped:?})");
            flipped += usize::from(ra.0);
        }
        assert!(flipped > 0, "the link seed must allow a link dodge");
    }
}
