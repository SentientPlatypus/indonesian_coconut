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
//! * **IPC teacher mode** ([DistillCfg::ipc] set, required on the CUDA RocketGPU build where every arena call takes
//!   KWI45_LOCK): the trainer never clones an arena. [capture] encodes the step's state (cars, ball, pads, the car's
//!   policy controls) plus the exact obs rows the trainer built ([ipc] wire format) and try-sends the frame to a client
//!   thread that writes it to a Unix socket; a reader thread pushes the returned (obs, action, stream) labels into the
//!   ring. The teacher is a separate CPU-build process (`indococo-train-eval distill-teacher <train toml>`,
//!   [ipc::serve]): it rebuilds the state in a pooled CPU arena, runs the same teacher threads and writes labels back.
//! * **Ring** ([Ring]): per-stream FIFO halves of a fixed capacity, oldest evicted; [Ring::sample] draws ~50/50.
//! * **Loss** (fork patch v2/patches/indococo-ppo-v2i-distill.patch): per PPO mini-batch, CE(pi(obs), teacher action) with
//!   weight [capped_weight] (base 0.05, eff_weight * CE <= cap_frac * PPO policy-loss reference).
use std::collections::VecDeque;
use std::os::unix::net::UnixStream;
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
/// V2k-e rev 8: a stream A label of an armed landing (Kind::Link). Counted and ringed as stream A; on the trainer it also
/// feeds the re-press planner line (src/repress.rs). Only on the label wire / push_label, never a ring half.
pub const STREAM_LINK: u8 = 2;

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
    /// IPC teacher mode: Unix socket path of the CPU teacher process (`distill-teacher`); "" = in-process teachers
    /// (refused on the CUDA RocketGPU build, see [check_mode]).
    pub ipc: String,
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
            ipc: String::new(),
        }
    }
}

/// True on the CUDA RocketGPU trainer build (feature kwi45_cpu_pred is only set by `build_v2.sh cuda`) or a CUDA sim
/// backend at runtime: every arena call there serializes on KWI45_LOCK, so in-process teachers starve the rollout.
#[must_use]
pub fn cuda_sim_build() -> bool {
    cfg!(feature = "kwi45_cpu_pred") || std::env::var("RLGYMPPO_SIM_BACKEND").is_ok_and(|v| v.starts_with("rocketgpu_cuda"))
}

/// Trainer-side mode check: in-process teachers are refused on the CUDA build (they stalled V2i at 0 iterations,
/// 2026-12-11); the IPC teacher mode is always allowed.
pub fn check_mode(cfg: &DistillCfg, cuda: bool) -> Result<(), String> {
    if cfg.enabled && cfg.ipc.is_empty() && cuda {
        return Err("[distill] in-process teachers on the CUDA RocketGPU build starve the trainer (KWI45_LOCK); set [distill] ipc and run `distill-teacher` on the CPU build".into());
    }
    Ok(())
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
    /// IPC mode: the trainer's own obs rows for this state (every car), so labels pair with exactly what the policy saw.
    pub obs: Option<Vec<Vec<f32>>>,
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
    /// Learner side: (sum CE, sum eff weight, sum top-1 agreement, sum signed |policy loss|, sum magnitude, mini-batches,
    /// mini-batches where the cap bound (eff weight < base), sum eff weight x CE).
    learn: Mutex<[f64; 8]>,
    last_report: Mutex<(std::time::Instant, u64)>,
    /// Trainer, IPC mode: encoded snapshot frames to the socket client thread (bounded, try_send).
    ipc_tx: Option<SyncSender<Vec<u8>>>,
    /// Trainer, IPC mode: the client is connected to the teacher.
    pub ipc_up: AtomicBool,
    /// Teacher process: labels go back over this socket instead of into the ring.
    teacher: bool,
    pub label_out: Mutex<Option<UnixStream>>,
}

static HUB: OnceLock<Hub> = OnceLock::new();
static ON: AtomicBool = AtomicBool::new(false);

/// Trainer: installs the hub (once per process) and turns capture on; in IPC mode also starts the socket client.
pub fn install(cfg: DistillCfg) -> &'static Hub {
    let ipc = !cfg.ipc.is_empty();
    let (itx, irx) = sync_channel(cfg.queue.max(1) * 4);
    let hub = install_with(cfg, false, ipc.then_some(itx));
    ON.store(hub.cfg.enabled, Relaxed);
    IPC.store(ipc && hub.cfg.enabled, Relaxed);
    if ipc && hub.cfg.enabled {
        let path = hub.cfg.ipc.clone();
        std::thread::Builder::new().name("distill-ipc".into()).spawn(move || ipc::client(&path, &irx, hub)).expect("spawn ipc client");
    }
    hub
}

/// Teacher process: the hub without capture (snapshots arrive over IPC; labels go back over the socket).
pub fn install_teacher(cfg: DistillCfg) -> &'static Hub {
    let hub = install_with(cfg, true, None);
    ON.store(false, Relaxed);
    hub
}

fn install_with(cfg: DistillCfg, teacher: bool, ipc_tx: Option<SyncSender<Vec<u8>>>) -> &'static Hub {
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
        learn: Mutex::new([0.0; 8]),
        last_report: Mutex::new((std::time::Instant::now(), 0)),
        ipc_tx,
        ipc_up: AtomicBool::new(false),
        teacher,
        label_out: Mutex::new(None),
    });
    hub
}

/// Trainer obs rows are stashed for capture only in IPC mode (in-process teachers rebuild obs themselves).
static IPC: AtomicBool = AtomicBool::new(false);

#[must_use]
pub fn stash_obs() -> bool {
    IPC.load(Relaxed)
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
        let ring_stream = if stream == STREAM_LINK { STREAM_CHAIN } else { stream.min(1) };
        self.labels[usize::from(ring_stream)].fetch_add(1, Relaxed);
        if self.teacher {
            let frame = ipc::encode_label(stream, act, &obs);
            if let Ok(mut out) = self.label_out.lock() {
                if out.as_mut().is_some_and(|s| ipc::write_frame(s, &frame).is_err()) {
                    *out = None;
                }
            }
            return;
        }
        if stream == STREAM_LINK {
            crate::repress::push_planner(&obs, act);
        }
        if let Ok(mut r) = self.ring.lock() {
            r.push(ring_stream, obs, act);
        }
    }

    fn offer(&self, kind: Kind, arena: &Arena, car: usize, obs: &[Vec<f32>]) {
        let si = usize::from(if kind == Kind::Plan { STREAM_PLANNER } else { STREAM_CHAIN });
        self.offered[si].fetch_add(1, Relaxed);
        // IPC mode: no arena clone on the trainer, just an encoded frame (dropped when the client queue is full or no
        // trainer obs rows were stashed for this state)
        if let Some(tx) = &self.ipc_tx {
            if obs.len() != arena.num_cars() || tx.try_send(ipc::encode_snap(kind, arena, car, obs)).is_err() {
                self.dropped[si].fetch_add(1, Relaxed);
            }
            return;
        }
        let Some(a) = self.pooled(si, arena) else {
            self.dropped[si].fetch_add(1, Relaxed);
            return;
        };
        self.submit(Snap { kind, arena: a, car, base: *arena.get_car_controls(car), obs: None });
    }

    /// A free pooled arena holding `src`'s state (cheap copy) or a new clone while the pool is below its size; None = drop.
    fn pooled(&self, si: usize, src: &Arena) -> Option<Arena> {
        let per = (src.num_cars() / 2).clamp(1, 3);
        let mut p = self.pool[si][per].try_lock().ok()?;
        match p.0.pop() {
            Some(mut a) => {
                a.copy_state_from(src);
                Some(a)
            }
            None if p.1 < self.cfg.queue.max(1) => {
                p.1 += 1;
                Some(src.clone())
            }
            None => None,
        }
    }

    /// Teacher process: a decoded IPC snapshot into a pooled arena (from `template`, same cars) and onto its stream.
    pub fn submit_wire(&self, w: ipc::WireSnap, template: &Arena) {
        let si = usize::from(if w.kind == Kind::Plan { STREAM_PLANNER } else { STREAM_CHAIN });
        self.offered[si].fetch_add(1, Relaxed);
        let Some(mut a) = self.pooled(si, template) else {
            self.dropped[si].fetch_add(1, Relaxed);
            return;
        };
        if !ipc::apply(&w, &mut a) {
            self.dropped[si].fetch_add(1, Relaxed);
            self.recycle(Snap { kind: w.kind, arena: a, car: 0, base: CarControls::DEFAULT, obs: None });
            return;
        }
        self.submit(Snap { kind: w.kind, arena: a, car: w.car, base: w.base, obs: Some(w.obs) });
    }

    fn submit(&self, snap: Snap) {
        let si = usize::from(snap.stream());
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
            // cap hit: the 10% cap (not the base weight) set this mini-batch's weight
            l[6] += f64::from(u8::from(w < self.cfg.weight * (1.0 - 1e-6)));
            l[7] += f64::from(w) * f64::from(ce);
        }
    }

    /// Distill/* metrics since the last call.
    pub fn report(&self) -> Vec<(String, f64)> {
        let (len, a, b) = self.ring.lock().map_or((0, 0, 0), |r| (r.len(), r.stream_len(0), r.stream_len(1)));
        let l = self.learn.lock().map(|mut l| std::mem::replace(&mut *l, [0.0; 8])).unwrap_or([0.0; 8]);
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
            ("Distill/ipc_connected".to_string(), f64::from(u8::from(self.ipc_up.load(Relaxed)))),
        ];
        if l[5] > 0.0 {
            out.extend([
                ("Distill/loss".to_string(), l[0] / n),
                ("Distill/weight_eff".to_string(), l[1] / n),
                ("Distill/cap_hit_rate".to_string(), l[6] / n),
                ("Distill/top1_agree".to_string(), l[2] / n),
                ("Distill/ppo_pl_abs".to_string(), l[3] / n),
                ("Distill/ppo_pl_mag".to_string(), l[4] / n),
                // sum(w x CE) / sum(magnitude): <= cap_frac when the cap holds (was sum(w) x sum(CE) / sum(mag), n x too big)
                ("Distill/aux_share".to_string(), l[7] / l[4].max(1e-12)),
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
    /// IPC mode: the obs rows the trainer built for the current decision state (stashed by the obs builder).
    pub obs: Vec<Vec<f32>>,
    /// Teacher / planner scratch envs: never capture (their rollouts must not feed snapshots back into the hub).
    pub off: bool,
}

/// Collect thread, per env and step, after the step's controls are set and before its physics. Cheap unless capture is
/// on; never blocks (pool try_lock, channel try_send).
pub fn capture(arena: &Arena, state: &GameState, setter: &str, drill: bool, cs: &mut CaptureState, rng: &mut SmallRng) {
    if cs.off || !ON.load(Relaxed) {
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
                h.offer(k, arena, i, &cs.obs);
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
            h.offer(Kind::Plan, arena, i, &cs.obs);
        }
    }
}

/// V2i IPC teacher protocol (Unix socket, local only). Every message is a frame: u32 LE payload length, then the
/// payload (little endian throughout):
/// * snapshot (trainer -> teacher): 0xA5, version, kind (0 entry, 1 entry held, 2 link, 3 plan), car, n cars, base
///   controls, ball (pos, rot 3x3 cols, vel, ang vel, sleeping, deactivation time), pads (u16 count, cooldowns), per car
///   (team, step controls, full car state incl. contact flags and previous controls), obs rows (u16 rows, u32 width, f32s).
/// * label (teacher -> trainer): 0x5A, version, stream, u16 action, u32 width, the trainer obs row it labels.
/// Decoders validate magic / version / counts / ranges / finite obs and return None on anything else.
pub mod ipc {
    use std::io::{Read, Write};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::mpsc::Receiver;

    use rlgymppo_utils::rocketsim::{ActivationState, Arena, BallState, BoostPadState, CarControls, CarState, Mat3A, Vec3A};

    use super::{Hub, Kind};
    use crate::action::N_ACTIONS;

    const SNAP: u8 = 0xA5;
    const LABEL: u8 = 0x5A;
    const VERSION: u8 = 1;
    /// Frame size guard (a 3v3 snapshot with 6 obs rows of 270 floats is ~8 KB).
    pub const MAX_FRAME: usize = 1 << 20;

    struct W(Vec<u8>);
    impl W {
        fn u8(&mut self, v: u8) {
            self.0.push(v);
        }
        fn b(&mut self, v: bool) {
            self.0.push(u8::from(v));
        }
        fn u16(&mut self, v: u16) {
            self.0.extend_from_slice(&v.to_le_bytes());
        }
        fn u32(&mut self, v: u32) {
            self.0.extend_from_slice(&v.to_le_bytes());
        }
        fn u64(&mut self, v: u64) {
            self.0.extend_from_slice(&v.to_le_bytes());
        }
        fn f(&mut self, v: f32) {
            self.0.extend_from_slice(&v.to_le_bytes());
        }
        fn v3(&mut self, v: Vec3A) {
            v.to_array().into_iter().for_each(|x| self.f(x));
        }
        fn m3(&mut self, m: Mat3A) {
            m.to_cols_array().into_iter().for_each(|x| self.f(x));
        }
        fn ctl(&mut self, c: &CarControls) {
            [c.throttle, c.steer, c.pitch, c.yaw, c.roll].into_iter().for_each(|x| self.f(x));
            self.u8(u8::from(c.jump) | u8::from(c.boost) << 1 | u8::from(c.handbrake) << 2);
        }
    }

    struct R<'a>(&'a [u8], usize);
    impl R<'_> {
        fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
            let s = self.0.get(self.1..self.1 + N)?;
            self.1 += N;
            s.try_into().ok()
        }
        fn u8(&mut self) -> Option<u8> {
            self.take::<1>().map(|b| b[0])
        }
        fn b(&mut self) -> Option<bool> {
            self.u8().map(|v| v != 0)
        }
        fn u16(&mut self) -> Option<u16> {
            self.take().map(u16::from_le_bytes)
        }
        fn u32(&mut self) -> Option<u32> {
            self.take().map(u32::from_le_bytes)
        }
        fn u64(&mut self) -> Option<u64> {
            self.take().map(u64::from_le_bytes)
        }
        fn f(&mut self) -> Option<f32> {
            self.take().map(f32::from_le_bytes)
        }
        fn v3(&mut self) -> Option<Vec3A> {
            Some(Vec3A::new(self.f()?, self.f()?, self.f()?))
        }
        fn m3(&mut self) -> Option<Mat3A> {
            let mut a = [0.0f32; 9];
            for x in &mut a {
                *x = self.f()?;
            }
            Some(Mat3A::from_cols_array(&a))
        }
        fn ctl(&mut self) -> Option<CarControls> {
            let (throttle, steer, pitch, yaw, roll) = (self.f()?, self.f()?, self.f()?, self.f()?, self.f()?);
            let bits = self.u8()?;
            Some(CarControls { throttle, steer, pitch, yaw, roll, jump: bits & 1 != 0, boost: bits & 2 != 0, handbrake: bits & 4 != 0 })
        }
        fn rows(&mut self) -> Option<Vec<Vec<f32>>> {
            let (n, width) = (usize::from(self.u16()?), self.u32()? as usize);
            if n * width * 4 > MAX_FRAME {
                return None;
            }
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let mut row = Vec::with_capacity(width);
                for _ in 0..width {
                    let x = self.f()?;
                    if !x.is_finite() {
                        return None;
                    }
                    row.push(x);
                }
                out.push(row);
            }
            Some(out)
        }
        fn done(&self) -> bool {
            self.1 == self.0.len()
        }
    }

    fn put_rows(w: &mut W, rows: &[Vec<f32>]) {
        w.u16(rows.len() as u16);
        w.u32(rows.first().map_or(0, Vec::len) as u32);
        rows.iter().flatten().for_each(|&x| w.f(x));
    }

    fn put_car(w: &mut W, s: &CarState) {
        w.v3(s.phys.pos);
        w.m3(s.phys.rot_mat);
        w.v3(s.phys.vel);
        w.v3(s.phys.ang_vel);
        for v in [s.has_jumped, s.has_double_jumped, s.has_flipped, s.is_flipping, s.is_jumping, s.jump_hold_broken, s.is_supersonic, s.is_boosting, s.is_auto_flipping, s.is_demoed, s.is_on_ground()] {
            w.b(v);
        }
        w.v3(s.flip_rel_torque);
        w.u32(s.jump_ticks);
        for v in [s.flip_time, s.air_time, s.air_time_since_jump, s.boost, s.handbrake_val, s.supersonic_grace_timer, s.time_since_boosted, s.boosting_time, s.auto_flip_timer, s.auto_flip_torque_scale, s.bump_cooldown_timer, s.demo_respawn_timer] {
            w.f(v);
        }
        w.u32(s.bump_cooldown_victim.map_or(u32::MAX, |v| v as u32));
        w.b(s.last_extra_hit_tick.is_some());
        w.u64(s.last_extra_hit_tick.unwrap_or(0));
        for c in s.wheels_with_contact() {
            w.b(c.is_some());
        }
        w.ctl(s.prev_controls());
    }

    // shortcut: wheel normals, world contact normal and the RocketGPU-internal V2e/V2f link-window state are not sent
    // (contact is re-raycast on the next tick; V2i runs with the link trigger off); upgrade with a raw rg_get_car blob
    // if teacher / trainer rollouts are ever compared tick for tick.
    fn get_car(r: &mut R) -> Option<CarState> {
        let mut s = CarState::DEFAULT;
        s.phys.pos = r.v3()?;
        s.phys.rot_mat = r.m3()?;
        s.phys.vel = r.v3()?;
        s.phys.ang_vel = r.v3()?;
        let mut f = [false; 11];
        for x in &mut f {
            *x = r.b()?;
        }
        [s.has_jumped, s.has_double_jumped, s.has_flipped, s.is_flipping, s.is_jumping, s.jump_hold_broken, s.is_supersonic, s.is_boosting, s.is_auto_flipping, s.is_demoed] = [f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9]];
        s.flip_rel_torque = r.v3()?;
        s.jump_ticks = r.u32()?;
        let mut v = [0.0f32; 12];
        for x in &mut v {
            *x = r.f()?;
        }
        [s.flip_time, s.air_time, s.air_time_since_jump, s.boost, s.handbrake_val, s.supersonic_grace_timer, s.time_since_boosted, s.boosting_time, s.auto_flip_timer, s.auto_flip_torque_scale, s.bump_cooldown_timer, s.demo_respawn_timer] = v;
        let victim = r.u32()?;
        s.bump_cooldown_victim = (victim != u32::MAX).then_some(victim as usize);
        let (has_hit, hit) = (r.b()?, r.u64()?);
        s.last_extra_hit_tick = has_hit.then_some(hit);
        let mut wheels = [false; 4];
        for x in &mut wheels {
            *x = r.b()?;
        }
        s.set_contact_flags(f[10], wheels);
        s.set_prev_controls(r.ctl()?);
        Some(s)
    }

    /// Trainer: one snapshot frame payload (state of every car, ball, pads, the step's controls and `obs`).
    #[must_use]
    pub fn encode_snap(kind: Kind, arena: &Arena, car: usize, obs: &[Vec<f32>]) -> Vec<u8> {
        let mut w = W(Vec::with_capacity(512 + obs.len() * obs.first().map_or(0, Vec::len) * 4));
        let n = arena.num_cars();
        w.u8(SNAP);
        w.u8(VERSION);
        w.u8(match kind {
            Kind::Entry { held: false } => 0,
            Kind::Entry { held: true } => 1,
            Kind::Link => 2,
            Kind::Plan => 3,
        });
        w.u8(car as u8);
        w.u8(n as u8);
        w.ctl(arena.get_car_controls(car));
        let b = arena.get_ball_state();
        w.v3(b.phys.pos);
        w.m3(b.phys.rot_mat);
        w.v3(b.phys.vel);
        w.v3(b.phys.ang_vel);
        w.b(b.activation_state == ActivationState::Sleeping);
        w.f(b.deactivation_time);
        let np = arena.num_boost_pads();
        w.u16(np as u16);
        (0..np).for_each(|i| w.f(arena.get_boost_pad_state(i).cooldown));
        for i in 0..n {
            w.u8(arena.get_car_info(i).team as u8);
            w.ctl(arena.get_car_controls(i));
            put_car(&mut w, arena.get_car_state(i));
        }
        put_rows(&mut w, obs);
        w.0
    }

    /// A decoded snapshot (teacher side).
    pub struct WireSnap {
        pub kind: Kind,
        pub car: usize,
        pub base: CarControls,
        pub ball: BallState,
        pub pads: Vec<f32>,
        pub cars: Vec<(u8, CarControls, CarState)>,
        pub obs: Vec<Vec<f32>>,
    }

    impl WireSnap {
        #[must_use]
        pub fn per_team(&self) -> usize {
            (self.cars.len() / 2).clamp(1, 3)
        }
    }

    #[must_use]
    pub fn decode_snap(buf: &[u8]) -> Option<WireSnap> {
        let mut r = R(buf, 0);
        if r.u8()? != SNAP || r.u8()? != VERSION {
            return None;
        }
        let kind = match r.u8()? {
            0 => Kind::Entry { held: false },
            1 => Kind::Entry { held: true },
            2 => Kind::Link,
            3 => Kind::Plan,
            _ => return None,
        };
        let (car, n) = (usize::from(r.u8()?), usize::from(r.u8()?));
        if !(2..=6).contains(&n) || car >= n {
            return None;
        }
        let base = r.ctl()?;
        let mut ball = BallState::DEFAULT;
        ball.phys.pos = r.v3()?;
        ball.phys.rot_mat = r.m3()?;
        ball.phys.vel = r.v3()?;
        ball.phys.ang_vel = r.v3()?;
        ball.activation_state = if r.b()? { ActivationState::Sleeping } else { ActivationState::Active };
        ball.deactivation_time = r.f()?;
        let np = usize::from(r.u16()?);
        let pads = (0..np).map(|_| r.f()).collect::<Option<Vec<_>>>()?;
        let mut cars = Vec::with_capacity(n);
        for _ in 0..n {
            let team = r.u8()?;
            let ctl = r.ctl()?;
            let mut st = get_car(&mut r)?;
            st.controls = ctl;
            cars.push((team, ctl, st));
        }
        let obs = r.rows()?;
        (r.done() && obs.len() == n).then_some(WireSnap { kind, car, base, ball, pads, cars, obs })
    }

    /// Teacher: writes a decoded snapshot into an arena with the same cars (count and teams). False = shape mismatch.
    pub fn apply(w: &WireSnap, arena: &mut Arena) -> bool {
        if arena.num_cars() != w.cars.len() || arena.num_boost_pads() != w.pads.len() {
            return false;
        }
        if (0..w.cars.len()).any(|i| arena.get_car_info(i).team as u8 != w.cars[i].0) {
            return false;
        }
        arena.set_ball_state(w.ball);
        for (i, &cd) in w.pads.iter().enumerate() {
            arena.set_boost_pad_state(i, BoostPadState { cooldown: cd });
        }
        for (i, (_, ctl, st)) in w.cars.iter().enumerate() {
            arena.set_car_state_full(i, *st);
            arena.set_car_controls(i, *ctl);
        }
        true
    }

    #[must_use]
    pub fn encode_label(stream: u8, act: usize, obs: &[f32]) -> Vec<u8> {
        let mut w = W(Vec::with_capacity(12 + obs.len() * 4));
        w.u8(LABEL);
        w.u8(VERSION);
        w.u8(stream);
        w.u16(act as u16);
        w.u32(obs.len() as u32);
        obs.iter().for_each(|&x| w.f(x));
        w.0
    }

    /// (stream, action, obs row); None on a malformed frame, an action outside the table or a non-finite obs.
    #[must_use]
    pub fn decode_label(buf: &[u8]) -> Option<(u8, usize, Vec<f32>)> {
        let mut r = R(buf, 0);
        if r.u8()? != LABEL || r.u8()? != VERSION {
            return None;
        }
        let (stream, act, width) = (r.u8()?, usize::from(r.u16()?), r.u32()? as usize);
        if stream > super::STREAM_LINK || act >= N_ACTIONS || width * 4 > MAX_FRAME {
            return None;
        }
        let obs = (0..width).map(|_| r.f().filter(|x| x.is_finite())).collect::<Option<Vec<_>>>()?;
        r.done().then_some((stream, act, obs))
    }

    pub fn write_frame(s: &mut impl Write, payload: &[u8]) -> std::io::Result<()> {
        let mut buf = Vec::with_capacity(4 + payload.len());
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
        s.write_all(&buf)
    }

    pub fn read_frame(s: &mut impl Read) -> std::io::Result<Vec<u8>> {
        let mut len = [0u8; 4];
        s.read_exact(&mut len)?;
        let n = u32::from_le_bytes(len) as usize;
        if n > MAX_FRAME {
            return Err(std::io::Error::other(format!("frame of {n} bytes > {MAX_FRAME}")));
        }
        let mut buf = vec![0u8; n];
        s.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Trainer: connects (retrying every second, so the teacher may start before or after the trainer), writes queued
    /// snapshot frames and pushes the labels a reader thread gets back into the ring. Only this thread and its reader
    /// block on the socket; the collect loop only ever try_sends into `rx`'s bounded queue.
    pub fn client(path: &str, rx: &Receiver<Vec<u8>>, hub: &'static Hub) {
        let mut logged = false;
        loop {
            let mut s = match UnixStream::connect(path) {
                Ok(s) => s,
                Err(e) => {
                    if !logged {
                        println!("DISTILL ipc: waiting for the teacher at {path} ({e})");
                        logged = true;
                    }
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    continue;
                }
            };
            println!("DISTILL ipc: connected to {path}");
            logged = false;
            hub.ipc_up.store(true, Relaxed);
            if let Ok(mut rd) = s.try_clone() {
                std::thread::Builder::new()
                    .name("distill-ipc-rx".into())
                    .spawn(move || {
                        while let Ok(f) = read_frame(&mut rd) {
                            match decode_label(&f) {
                                Some((stream, act, obs)) if obs.len() == crate::obs::obs_size() => hub.push_label(stream, obs, act),
                                _ => eprintln!("DISTILL ipc: bad label frame ({} bytes) dropped", f.len()),
                            }
                        }
                    })
                    .expect("spawn ipc reader");
            }
            loop {
                let Ok(m) = rx.recv() else { return };
                if write_frame(&mut s, &m).is_err() {
                    break;
                }
            }
            hub.ipc_up.store(false, Relaxed);
            let _ = s.shutdown(std::net::Shutdown::Both);
            println!("DISTILL ipc: teacher connection lost; reconnecting");
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    }

    /// Teacher process: listens on `path` (a stale socket file from an earlier teacher is replaced; any other file is
    /// refused), serves one trainer connection at a time (the launcher restarts the trainer every 100M-step chunk) and
    /// feeds decoded snapshots to the hub's teacher threads; labels go back through `hub.label_out`.
    pub fn serve(hub: &'static Hub, path: &str, template: &dyn Fn(usize) -> Arena) {
        use std::os::unix::fs::FileTypeExt;
        if let Ok(m) = std::fs::symlink_metadata(path) {
            assert!(m.file_type().is_socket(), "{path} exists and is not a socket; refusing to replace it");
            std::fs::remove_file(path).expect("remove stale teacher socket");
        }
        let l = UnixListener::bind(path).unwrap_or_else(|e| panic!("bind {path}: {e}"));
        println!("DISTILL teacher listening on {path}");
        let mut tmpl: [Option<Arena>; 4] = Default::default();
        for conn in l.incoming() {
            let Ok(mut s) = conn else { continue };
            println!("DISTILL teacher: trainer connected");
            *hub.label_out.lock().expect("label_out") = s.try_clone().ok();
            let mut bad = 0u64;
            while let Ok(f) = read_frame(&mut s) {
                let Some(w) = decode_snap(&f).filter(|w| w.obs.iter().all(|o| o.len() == crate::obs::obs_size())) else {
                    bad += 1;
                    if bad.is_power_of_two() {
                        eprintln!("DISTILL teacher: {bad} bad snapshot frames dropped");
                    }
                    continue;
                };
                let per = w.per_team();
                let t = tmpl[per].get_or_insert_with(|| template(per));
                hub.submit_wire(w, t);
            }
            *hub.label_out.lock().expect("label_out") = None;
            println!("DISTILL teacher: trainer disconnected");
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
    #[test]
    fn aux_share_and_cap_hit_rate_are_per_batch_means() {
        let (tx, rx) = sync_channel(1);
        let (ta, ra) = sync_channel(1);
        let h = Hub { cfg: DistillCfg::default(), tx: [tx, ta], rx: [Mutex::new(Some(rx)), Mutex::new(Some(ra))], pool: Default::default(), ring: Mutex::new(Ring::new(4)), rng: Mutex::new(SmallRng::seed_from_u64(0)), offered: Default::default(), dropped: Default::default(), searched: Default::default(), labels: Default::default(), learn: Mutex::new([0.0; 8]), last_report: Mutex::new((std::time::Instant::now(), 0)), ipc_tx: None, ipc_up: AtomicBool::new(false), teacher: false, label_out: Mutex::new(None) };
        // three capped mini-batches (w x CE = 0.1 x mag) and one at the base weight
        for (ce, mag) in [(15.0f32, 0.6f32), (16.0, 0.6), (15.0, 0.6), (0.5, 0.6)] {
            let w = h.weight(ce, 0.0, mag);
            h.record(ce, w, 0.0, 0.0, mag);
        }
        let r: std::collections::HashMap<String, f64> = h.report().into_iter().collect();
        assert!((r["Distill/cap_hit_rate"] - 0.75).abs() < 1e-9, "{r:?}");
        assert!(r["Distill/aux_share"] <= 0.10 + 1e-6, "aux share {} must respect the cap", r["Distill/aux_share"]);
    }

    #[test]
    fn in_process_teachers_refused_on_cuda() {
        let on = DistillCfg { enabled: true, ..DistillCfg::default() };
        assert!(check_mode(&on, true).is_err(), "in-process on CUDA must be refused");
        assert!(check_mode(&on, false).is_ok());
        assert!(check_mode(&DistillCfg { ipc: "/tmp/x.sock".into(), ..on.clone() }, true).is_ok(), "IPC mode is fine on CUDA");
        assert!(check_mode(&DistillCfg::default(), true).is_ok(), "disabled = nothing to refuse");
    }

    #[test]
    fn label_frames_round_trip_and_reject_garbage() {
        let obs: Vec<f32> = (0..7).map(|k| k as f32 * 0.5).collect();
        let f = ipc::encode_label(STREAM_PLANNER, 42, &obs);
        assert_eq!(ipc::decode_label(&f), Some((STREAM_PLANNER, 42, obs.clone())));
        assert!(ipc::decode_label(&ipc::encode_label(STREAM_CHAIN, N_ACTIONS, &obs)).is_none(), "action out of range");
        assert!(ipc::decode_label(&ipc::encode_label(STREAM_CHAIN, 1, &[f32::NAN])).is_none(), "non-finite obs");
        assert!(ipc::decode_label(&f[..f.len() - 1]).is_none(), "truncated");
        let mut cur = std::io::Cursor::new(Vec::new());
        ipc::write_frame(&mut cur, &f).expect("write");
        cur.set_position(0);
        assert_eq!(ipc::read_frame(&mut cur).expect("read"), f);
        let mut big = std::io::Cursor::new(((ipc::MAX_FRAME + 1) as u32).to_le_bytes().to_vec());
        assert!(ipc::read_frame(&mut big).is_err(), "oversized frame refused");
        // V2k-e rev 8: the landing-label stream crosses the wire; anything above it is refused
        assert_eq!(ipc::decode_label(&ipc::encode_label(STREAM_LINK, 3, &obs)), Some((STREAM_LINK, 3, obs.clone())));
        assert!(ipc::decode_label(&ipc::encode_label(STREAM_LINK + 1, 3, &obs)).is_none(), "unknown stream");
    }

    /// Planner / teacher scratch envs (CaptureState::off) never offer a snapshot, even with capture on and every gate
    /// passing; the same state with off = false does.
    #[test]
    fn capture_skips_scratch_envs() {
        use crate::setters::{SetterKind, WeightedSetter};
        use rlgymppo::rlgym::rocketsim::init;
        let _ = init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true);
        let hub = install(DistillCfg { enabled: true, p_planner: 1.0, p_chain: 1.0, queue: 64, ..DistillCfg::default() });
        let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind: SetterKind::Kickoff }];
        let mut env = crate::env::create_env_sized(&crate::rewards::RewardConfig::default(), &mix, 1);
        env.reset();
        let st = env.current_state();
        let mut rng = SmallRng::seed_from_u64(3);
        let offered = || hub.offered[1].load(Relaxed);
        let mut cs = CaptureState { off: true, ..CaptureState::default() };
        let before = offered();
        capture(&env.arena, &st, "kickoff", false, &mut cs, &mut rng);
        assert_eq!(offered(), before, "scratch env captured");
        cs.off = false;
        capture(&env.arena, &st, "kickoff", false, &mut cs, &mut rng);
        assert!(offered() > before, "kickoff state with p_planner 1 must offer");
    }
}
