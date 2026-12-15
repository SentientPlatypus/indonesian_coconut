//! V2k-e rev 8 Titan re-press imitation term (Emmett's conditions, Gene / team 2026-12-15; README "rev 8 re-press").
//!
//! An auxiliary target-SET cross-entropy next to PPO (fork hook `rlgymppo::set_distill`, patch
//! v2/patches/indococo-ppo-v2ke8-repress.patch, applied on top of the V2i distill patch) that acts only on the dodge-or-not
//! press in the window after a dash landing:
//! * **Titan timing line** (offline, [LINE_TITAN]): Chiefs' 6,622 Titan chain links (assets/repress/titan_landing_labels.csv,
//!   trimmed from replay-analysis/chain_curriculum/titan_landing_teacher_labels.csv). Each landing state (and the pre-dodge
//!   state when it is a separate floor-pose frame) is rebuilt in a CPU arena once at install, our obs is built for the
//!   Titan car, and the label is "press now" = the dodge SET (every action with jump + a dodge direction,
//!   `dash_macro::link_candidate`): loss = -log(sum of pi over the set), so direction is not taught. Row weight 1 when
//!   Titan's next dodge came <= heavy_ticks after the landing, tail_weight up to window_ticks, late_weight beyond (label
//!   "not yet" = the complement; default 0 = skipped). Pre-dodge rows weigh 1.
//! * **Planner line** (online, [LINE_PLANNER]): V2i stream A chain_search labels on our own armed landings (Kind::Link only,
//!   i.e. grounded at the landing step; entry labels are not used), routed here by [push_planner]. A press label is a
//!   singleton (timing + direction); a no-press label is the no-dodge set (timing only, no steer / throttle target).
//! * **Titan direction line** (offline, [LINE_TITAN_DIR], knob titan_dir_weight, default 0 = off): singleton CE on the
//!   nearest action of Titan's intended dodge direction (torque class, else impulse class); noisy (61.5% agreement).
//! Weight per line = capped_weight(weight x fade x line factor, cap_frac / active lines, CE, |clipped surrogate|), fade = 1
//! for hold_steps after fade_from, then linear to 0 over fade_steps (cumulative agent steps). Metrics: Repress/*.
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rlgymppo_utils::rocketsim::{BallState, CarControls, CarState, Vec3A};
use serde::Deserialize;

use crate::action::{LookupNoMask, N_ACTIONS};
use crate::distill::{Ring, capped_weight, nearest_action};

pub const LINE_TITAN: usize = 0;
pub const LINE_PLANNER: usize = 1;
pub const LINE_TITAN_DIR: usize = 2;
const LINES: [&str; 3] = ["titan_timing", "planner", "titan_dir"];
/// Physics ticks per second (the gap columns are seconds).
const TICKS: f32 = 120.0;

const TITAN_CSV: &str = include_str!("../assets/repress/titan_landing_labels.csv");

/// [repress] of the train config (absent or enabled = false = off: nothing installed, no extra forward).
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RepressCfg {
    pub enabled: bool,
    /// Base weight of a line before fade and cap.
    pub weight: f32,
    /// Whole-term cap: each active line's w x CE <= cap_frac / active lines x mean |clipped surrogate|.
    pub cap_frac: f32,
    /// Cumulative agent steps where the hold starts (0 = the steps of the checkpoint this process starts from).
    pub fade_from: u64,
    pub hold_steps: u64,
    /// Linear fade to 0 after the hold (0 = no fade).
    pub fade_steps: u64,
    /// Offline Titan rows on / rows per mini-batch.
    pub titan: bool,
    pub titan_batch: usize,
    /// Titan landing rows: weight 1 when the next dodge came <= heavy_ticks after landing, tail_weight up to window_ticks,
    /// late_weight beyond (as "not yet"; 0 = skipped). Pre-dodge floor rows (pre_rows) weigh 1.
    pub heavy_ticks: f32,
    pub window_ticks: f32,
    pub tail_weight: f32,
    pub late_weight: f32,
    pub pre_rows: bool,
    /// Outer link window (s): Titan rows with a longer gap are dropped.
    pub window_s: f32,
    /// Titan direction line factor (0 = off).
    pub titan_dir_weight: f32,
    /// Online planner rows per mini-batch, ring capacity and the fill before the line starts.
    pub planner_batch: usize,
    pub planner_min_fill: usize,
    pub ring_cap: usize,
}

impl Default for RepressCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            weight: 0.05,
            cap_frac: 0.05,
            fade_from: 0,
            hold_steps: 200_000_000,
            fade_steps: 800_000_000,
            titan: true,
            titan_batch: 256,
            heavy_ticks: 20.0,
            window_ticks: 32.0,
            tail_weight: 0.5,
            late_weight: 0.0,
            pre_rows: true,
            window_s: 0.6,
            titan_dir_weight: 0.0,
            planner_batch: 256,
            planner_min_fill: 256,
            ring_cap: 20_000,
        }
    }
}

/// Fade factor at cumulative agent step `steps` (1 through the hold, then linear to 0).
#[must_use]
pub fn fade(cfg: &RepressCfg, from: u64, steps: u64) -> f32 {
    let t = steps.saturating_sub(from.saturating_add(cfg.hold_steps));
    if cfg.fade_steps == 0 {
        return 1.0;
    }
    (1.0 - t as f64 / cfg.fade_steps as f64).clamp(0.0, 1.0) as f32
}

/// Per action: true = a dodge press (jump + a dodge direction, the link trigger's choice).
#[must_use]
pub fn dodge_set() -> &'static [bool] {
    static SET: OnceLock<Vec<bool>> = OnceLock::new();
    SET.get_or_init(|| {
        let p = LookupNoMask::default();
        (0..N_ACTIONS).map(|i| rlgymppo::dash_macro::link_candidate(&p.controls(i))).collect()
    })
}

fn set_mask(press: bool) -> Vec<f32> {
    dodge_set().iter().map(|&d| f32::from(u8::from(d == press))).collect()
}

fn one_hot(a: usize) -> Vec<f32> {
    (0..N_ACTIONS).map(|i| f32::from(u8::from(i == a))).collect()
}

/// A rebuilt replay state: cars in arena order (blue, orange, blue, ...), the labelled car and the ball.
#[derive(Clone, Debug)]
pub struct ReplayState {
    pub per_team: usize,
    pub car: usize,
    pub cars: Vec<CarState>,
    pub ball: BallState,
}

/// One Titan row before obs: the state, the timing label (true = press now), its weight and Titan's intended direction
/// action (when known).
#[derive(Clone, Debug)]
pub struct TitanLabel {
    pub state: ReplayState,
    pub press: bool,
    pub w: f32,
    pub dir_act: Option<usize>,
    pub pre: bool,
}

/// Nearest action of a dodge toward a direction class (forward / forward_left / ... / back, as Chiefs' *_lr columns).
#[must_use]
pub fn dir_action(class: &str) -> Option<usize> {
    let h = std::f32::consts::FRAC_1_SQRT_2;
    let (f, s) = match class {
        "forward" => (1.0, 0.0),
        "forward_left" => (h, -h),
        "forward_right" => (h, h),
        "side_left" => (0.0, -1.0),
        "side_right" => (0.0, 1.0),
        "back_left" => (-h, -h),
        "back_right" => (-h, h),
        "back" => (-1.0, 0.0),
        _ => return None,
    };
    // RocketSim dodge direction = (forward = -pitch, side = yaw + roll)
    Some(nearest_action(&CarControls { jump: true, throttle: 1.0, pitch: -f, yaw: s, ..CarControls::DEFAULT }))
}

/// Parses the Titan link CSV into labelled states (no obs yet). Skips the non-contiguous pre row's link, rows past the
/// outer window and, with late_weight 0, late landing rows.
pub fn parse_titan(text: &str, cfg: &RepressCfg) -> Result<Vec<TitanLabel>, String> {
    let mut lines = text.lines();
    let head: Vec<String> = crate::demo_drill::csv_split(lines.next().ok_or("empty Titan csv")?);
    let col = |name: &str| head.iter().position(|h| h == name).ok_or(format!("Titan csv: no column {name}"));
    let idx = |name: &str| col(name);
    let (mode, team, gap, pre_eq, pre_ok, pre_floor) =
        (idx("mode")?, idx("team")?, idx("gap_land_to_dodge_s")?, idx("pre_equals_land")?, idx("pre_contiguous")?, idx("pre_floor_pose")?);
    let (tq, imp) = (idx("next_dodge_dir_torque_lr")?, idx("next_dir_lr")?);
    let car_cols = |p: &str| -> Result<Vec<usize>, String> {
        ["x", "y", "z", "vx", "vy", "vz", "wx", "wy", "wz", "qx", "qy", "qz", "qw", "boost"].iter().map(|c| col(&format!("{p}{c}"))).collect()
    };
    let mut out = Vec::new();
    for (n, line) in lines.enumerate() {
        let f = crate::demo_drill::csv_split(line);
        if f.len() != head.len() {
            return Err(format!("Titan csv row {}: {} fields, header {}", n + 2, f.len(), head.len()));
        }
        let num = |i: usize| f[i].trim().parse::<f32>().map_err(|e| format!("Titan csv row {} col {}: {e}", n + 2, head[i]));
        if f[pre_ok].trim() != "1" {
            continue;
        }
        let per_team = match f[mode].trim() {
            "1v1" => 1,
            "2v2" => 2,
            "3v3" => 3,
            m => return Err(format!("Titan csv row {}: mode {m}", n + 2)),
        };
        let gap_s = num(gap)?;
        if gap_s > cfg.window_s {
            continue;
        }
        // replay frames are 30 fps: ticks = frames x 4 (Chiefs' gap_land_to_dodge_ticks_approx)
        let ticks = (gap_s * 30.0).round() * (TICKS / 30.0);
        let my_team = num(team)? as usize;
        let dir_act = dir_action(f[tq].trim()).or_else(|| dir_action(f[imp].trim()));
        let phase = |p: &str| -> Result<ReplayState, String> {
            let car = |pre: &str| -> Result<CarState, String> {
                let c = car_cols(pre)?;
                let v: Vec<f32> = c.iter().map(|&i| num(i)).collect::<Result<_, _>>()?;
                let q = [v[9], v[10], v[11], v[12]];
                let qn = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                let mut s = CarState::DEFAULT;
                s.phys.pos = Vec3A::new(v[0], v[1], v[2]);
                s.phys.vel = Vec3A::new(v[3], v[4], v[5]);
                s.phys.ang_vel = Vec3A::new(v[6], v[7], v[8]);
                s.phys.rot_mat = crate::galactus_drill::quat_mat(q.map(|x| x / qn));
                s.boost = v[13].clamp(0.0, 100.0);
                Ok(s)
            };
            // arena order: blue 0, orange 1, blue 2, ...; the labelled car takes its team's first slot, teammates the next
            // ones, opponents the other team's (Chiefs' order: teammates first, then opponents)
            let slot = |t: usize, k: usize| 2 * k + t;
            let mut cars = vec![absent_car(); 2 * per_team];
            cars[slot(my_team, 0)] = car(&format!("{p}_"))?;
            let (mut mates, mut opps) = (1, 0);
            for k in 1..2 * per_team {
                let t = num(col(&format!("{p}_car{k}_team"))?)? as usize;
                let present = f[col(&format!("{p}_car{k}_present"))?].trim() == "1";
                let s = if t == my_team {
                    mates += 1;
                    slot(t, mates - 1)
                } else {
                    opps += 1;
                    slot(t.min(1), opps - 1)
                };
                if s >= cars.len() {
                    return Err(format!("Titan csv row {}: too many cars on team {t}", n + 2));
                }
                if present {
                    cars[s] = car(&format!("{p}_car{k}_"))?;
                }
            }
            let mut ball = BallState::DEFAULT;
            let b: Vec<f32> = ["x", "y", "z", "vx", "vy", "vz"].iter().map(|c| col(&format!("{p}_ball_{c}")).and_then(num)).collect::<Result<_, _>>()?;
            ball.phys.pos = Vec3A::new(b[0], b[1], b[2]);
            ball.phys.vel = Vec3A::new(b[3], b[4], b[5]);
            Ok(ReplayState { per_team, car: slot(my_team, 0), cars, ball })
        };
        let land_w = if ticks <= cfg.heavy_ticks {
            1.0
        } else if ticks <= cfg.window_ticks {
            cfg.tail_weight
        } else {
            cfg.late_weight
        };
        if land_w > 0.0 {
            out.push(TitanLabel { state: phase("land")?, press: ticks <= cfg.window_ticks, w: land_w, dir_act, pre: false });
        }
        if cfg.pre_rows && f[pre_eq].trim() == "0" && f[pre_floor].trim() == "1" {
            out.push(TitanLabel { state: phase("pre")?, press: true, w: 1.0, dir_act, pre: true });
        }
    }
    Ok(out)
}

/// A car slot with no replay sample (demolished / not replicated): demoed, under the field.
fn absent_car() -> CarState {
    let mut s = CarState::DEFAULT;
    s.phys.pos = Vec3A::new(0.0, 0.0, -1000.0);
    s.is_demoed = true;
    s.demo_respawn_timer = 2.0;
    s
}

/// Our obs row of the labelled car in a rebuilt state (fresh obs builder; previous controls default).
// shortcut: the replay has no controller inputs, so the obs' previous-action block is zero and the wheel-contact flags
// read the CarState default (on the ground) even when Titan sat rocked on two wheels; upgrade by tick-settling the car if
// the timing line's agreement on our own landings stays far below the Titan rows'.
pub fn replay_obs(env: &mut crate::env::BotEnv, st: &ReplayState) -> Vec<f32> {
    use rlgymppo_utils::rlgym::Obs as _;
    for (i, c) in st.cars.iter().enumerate() {
        env.arena.set_car_state_full(i, *c);
    }
    env.arena.set_ball_state(st.ball);
    let s = env.current_state();
    env.observations.reset(&s, &mut env.shared_info);
    env.observations.build_obs(&s, &mut env.shared_info).swap_remove(st.car)
}

/// A scratch env of `per_team` a side for obs building (kickoff mix, never captures).
#[must_use]
pub fn scratch_env(per_team: usize) -> crate::env::BotEnv {
    use crate::setters::{SetterKind, WeightedSetter};
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind: SetterKind::Kickoff }];
    let mut e = crate::env::create_env_sized(&crate::rewards::RewardConfig::default(), &mix, per_team);
    e.shared_info.distill_capture_off();
    e
}

struct Row {
    obs: Vec<f32>,
    press: bool,
    w: f32,
    dir_act: Option<usize>,
}

/// Process-wide re-press state: config, Titan rows, the planner ring and the learner's per-line sums.
pub struct Hub {
    pub cfg: RepressCfg,
    from: u64,
    titan: Vec<Row>,
    planner: Mutex<Ring>,
    rng: Mutex<SmallRng>,
    steps: AtomicU64,
    pushed: AtomicU64,
    pushed_press: AtomicU64,
    active: AtomicUsize,
    /// Per line: (sum CE, sum eff weight, sum agreement, batches, cap hits, sum w x CE, sum magnitude).
    learn: Mutex<[[f64; 7]; 3]>,
}

static HUB: OnceLock<Hub> = OnceLock::new();

#[must_use]
pub fn hub() -> Option<&'static Hub> {
    HUB.get()
}

/// Installs the hub (once per process): builds the Titan rows' obs. `start_steps` = cumulative steps of the checkpoint
/// this process resumes (the fade origin when cfg.fade_from is 0).
pub fn install(cfg: RepressCfg, start_steps: u64) -> Result<&'static Hub, String> {
    let hub = Hub::build(cfg, start_steps)?;
    Ok(HUB.get_or_init(|| hub))
}

impl Hub {
    /// The hub without installing it (Titan rows' obs built here).
    pub fn build(cfg: RepressCfg, start_steps: u64) -> Result<Self, String> {
    let labels = if cfg.titan { parse_titan(TITAN_CSV, &cfg)? } else { Vec::new() };
    let mut envs: [Option<crate::env::BotEnv>; 4] = Default::default();
    let titan: Vec<Row> = labels
        .iter()
        .map(|l| {
            let env = envs[l.state.per_team].get_or_insert_with(|| scratch_env(l.state.per_team));
            Row { obs: replay_obs(env, &l.state), press: l.press, w: l.w, dir_act: l.dir_act }
        })
        // a team size whose obs width is not the policy's (obs_team off) cannot feed the policy
        .filter(|r| r.obs.len() == crate::obs::obs_size())
        .collect();
    if cfg.titan && titan.is_empty() {
        return Err(format!("no Titan row has the policy's obs width {}", crate::obs::obs_size()));
    }
    if titan.len() < labels.len() {
        println!("REPRESS: {} of {} Titan rows dropped (obs width != {})", labels.len() - titan.len(), labels.len(), crate::obs::obs_size());
    }
    let from = if cfg.fade_from > 0 { cfg.fade_from } else { start_steps };
    // the planner line uses one ring half (Ring splits its capacity between two streams)
    let ring = Ring::new(cfg.ring_cap.saturating_mul(2));
    Ok(Hub {
        cfg,
        from,
        titan,
        planner: Mutex::new(ring),
        rng: Mutex::new(SmallRng::seed_from_u64(0x7e_9e55)),
        steps: AtomicU64::new(start_steps),
        pushed: AtomicU64::new(0),
        pushed_press: AtomicU64::new(0),
        active: AtomicUsize::new(1),
        learn: Mutex::new([[0.0; 7]; 3]),
    })
    }
}

/// Collect side: `n` agent steps happened (the fade clock). No-op without a hub.
pub fn tick(n: usize) {
    if let Some(h) = HUB.get() {
        h.steps.fetch_add(n as u64, Relaxed);
    }
}

/// V2i stream A label of an armed landing (Kind::Link): the online planner line. No-op without a hub.
pub fn push_planner(obs: &[f32], act: usize) {
    if let Some(h) = HUB.get() {
        h.push(obs, act);
    }
}

impl Hub {
    /// One online planner label (an armed landing's stream A action).
    pub fn push(&self, obs: &[f32], act: usize) {
        self.pushed.fetch_add(1, Relaxed);
        self.pushed_press.fetch_add(u64::from(dodge_set()[act]), Relaxed);
        if let Ok(mut r) = self.planner.lock() {
            r.push(0, obs.to_vec(), act);
        }
    }

    #[must_use]
    pub fn fade_now(&self) -> f32 {
        fade(&self.cfg, self.from, self.steps.load(Relaxed))
    }

    #[must_use]
    pub fn titan_rows(&self) -> usize {
        self.titan.len()
    }

    fn line_factor(&self, k: usize) -> f32 {
        if k == LINE_TITAN_DIR { self.cfg.titan_dir_weight } else { 1.0 }
    }

    /// This mini-batch's batches (lines with rows and a positive weight).
    pub fn batches(&self) -> Vec<(usize, rlgymppo::set_distill::SetBatch)> {
        let f = self.fade_now();
        let mut out = Vec::new();
        if f <= 0.0 || self.cfg.weight <= 0.0 {
            return out;
        }
        let Ok(mut rng) = self.rng.lock() else { return out };
        let titan = |n: usize, rng: &mut SmallRng, dir: bool| -> Option<rlgymppo::set_distill::SetBatch> {
            let pool: Vec<usize> = (0..self.titan.len()).filter(|&i| !dir || self.titan[i].dir_act.is_some() && self.titan[i].press).collect();
            if pool.is_empty() || n == 0 {
                return None;
            }
            let mut b = rlgymppo::set_distill::SetBatch { obs: Vec::new(), mask: Vec::new(), row_w: Vec::new(), rows: n };
            for _ in 0..n {
                let r = &self.titan[pool[rng.random_range(0..pool.len())]];
                b.obs.extend_from_slice(&r.obs);
                b.mask.extend(match (dir, r.dir_act) {
                    (true, Some(a)) => one_hot(a),
                    _ => set_mask(r.press),
                });
                b.row_w.push(r.w);
            }
            Some(b)
        };
        if self.cfg.titan {
            if let Some(b) = titan(self.cfg.titan_batch, &mut rng, false) {
                out.push((LINE_TITAN, b));
            }
            if self.cfg.titan_dir_weight > 0.0 {
                if let Some(b) = titan(self.cfg.titan_batch, &mut rng, true) {
                    out.push((LINE_TITAN_DIR, b));
                }
            }
        }
        if let Ok(ring) = self.planner.lock() {
            if ring.len() >= self.cfg.planner_min_fill.max(1) {
                if let Some((obs, acts, _)) = ring.sample(self.cfg.planner_batch.max(1), &mut rng) {
                    let rows = acts.len();
                    let mask = acts.iter().flat_map(|&a| {
                        let a = a as usize;
                        if dodge_set()[a] { one_hot(a) } else { set_mask(false) }
                    });
                    out.push((LINE_PLANNER, rlgymppo::set_distill::SetBatch { obs, mask: mask.collect(), row_w: vec![1.0; rows], rows }));
                }
            }
        }
        self.active.store(out.len().max(1), Relaxed);
        out
    }

    #[must_use]
    pub fn line_weight(&self, k: usize, ce: f32, magnitude: f32) -> f32 {
        let base = self.cfg.weight * self.fade_now() * self.line_factor(k);
        capped_weight(base, self.cfg.cap_frac / self.active.load(Relaxed) as f32, ce, magnitude)
    }

    pub fn record(&self, k: usize, ce: f32, w: f32, agree: f32, magnitude: f32) {
        let base = self.cfg.weight * self.fade_now() * self.line_factor(k);
        if let Ok(mut l) = self.learn.lock() {
            let l = &mut l[k.min(2)];
            l[0] += f64::from(ce);
            l[1] += f64::from(w);
            l[2] += f64::from(agree);
            l[3] += 1.0;
            l[4] += f64::from(u8::from(w < base * (1.0 - 1e-6)));
            l[5] += f64::from(w) * f64::from(ce);
            l[6] += f64::from(magnitude);
        }
    }

    /// Repress/* metrics since the last call (per-line lines only for lines that ran).
    pub fn report(&self) -> Vec<(String, f64)> {
        let l = self.learn.lock().map(|mut l| std::mem::replace(&mut *l, [[0.0; 7]; 3])).unwrap_or([[0.0; 7]; 3]);
        let buf = self.planner.lock().map_or(0, |r| r.len());
        let pushed = self.pushed.load(Relaxed);
        let mut out = vec![
            ("Repress/fade".to_string(), f64::from(self.fade_now())),
            ("Repress/titan_rows".to_string(), self.titan.len() as f64),
            ("Repress/planner_buf".to_string(), buf as f64),
            ("Repress/planner_labels".to_string(), pushed as f64),
            ("Repress/planner_press_share".to_string(), self.pushed_press.load(Relaxed) as f64 / pushed.max(1) as f64),
        ];
        let (mut wce, mut mag) = (0.0, 0.0);
        for (k, s) in l.iter().enumerate() {
            if s[3] == 0.0 {
                continue;
            }
            let n = s[3];
            let name = LINES[k];
            out.extend([
                (format!("Repress/{name}_ce"), s[0] / n),
                (format!("Repress/{name}_weight_eff"), s[1] / n),
                (format!("Repress/{name}_agree"), s[2] / n),
                (format!("Repress/{name}_batches"), n),
                (format!("Repress/{name}_cap_hit_rate"), s[4] / n),
            ]);
            wce += s[5];
            mag = f64::max(mag, s[6]);
        }
        if mag > 0.0 {
            // sum over lines of w x CE / sum of the mini-batch magnitudes: <= cap_frac when the cap holds
            out.push(("Repress/aux_share".to_string(), wce / mag));
        }
        out
    }
}

/// The learner's view (fork patch indococo-ppo-v2ke8-repress.patch).
impl rlgymppo::set_distill::SetSource for Hub {
    fn sample_sets(&self) -> Vec<(usize, rlgymppo::set_distill::SetBatch)> {
        self.batches()
    }
    fn set_weight(&self, k: usize, ce: f32, magnitude: f32) -> f32 {
        self.line_weight(k, ce, magnitude)
    }
    fn set_record(&self, k: usize, ce: f32, w: f32, agree: f32, magnitude: f32) {
        self.record(k, ce, w, agree, magnitude);
    }
    fn set_report(&self) -> Vec<(String, f64)> {
        self.report()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> RepressCfg {
        RepressCfg { enabled: true, ..RepressCfg::default() }
    }

    #[test]
    fn fade_holds_then_falls_linearly_to_zero() {
        let c = RepressCfg { hold_steps: 100, fade_steps: 200, ..cfg() };
        assert_eq!(fade(&c, 1000, 0), 1.0);
        assert_eq!(fade(&c, 1000, 1100), 1.0);
        assert!((fade(&c, 1000, 1200) - 0.5).abs() < 1e-6);
        assert_eq!(fade(&c, 1000, 1300), 0.0);
        assert_eq!(fade(&c, 1000, u64::MAX), 0.0);
        assert_eq!(fade(&RepressCfg { fade_steps: 0, ..c }, 0, u64::MAX), 1.0, "fade_steps 0 = no fade");
    }

    /// The dodge set is exactly the link trigger's choice (jump + a dodge direction); press / no-press masks partition it.
    #[test]
    fn dodge_set_partitions_the_actions() {
        let p = LookupNoMask::default();
        let d = dodge_set();
        assert_eq!(d.len(), N_ACTIONS);
        let n = d.iter().filter(|&&x| x).count();
        assert!(n > 0 && n < N_ACTIONS, "{n} dodge actions");
        for (i, &x) in d.iter().enumerate() {
            let c = p.controls(i);
            assert_eq!(x, c.jump && c.pitch.abs() + c.yaw.abs() + c.roll.abs() >= 0.5, "action {i}");
        }
        let (a, b) = (set_mask(true), set_mask(false));
        assert!(a.iter().zip(&b).all(|(x, y)| x + y == 1.0));
        for class in ["forward", "forward_left", "forward_right", "side_left", "side_right", "back_left", "back_right", "back"] {
            assert!(d[dir_action(class).expect(class)], "{class} maps to a dodge action");
        }
        assert!(dir_action("").is_none());
        let fwd = p.controls(dir_action("forward").unwrap());
        assert!(fwd.pitch < 0.0 && fwd.yaw.abs() < 0.5, "forward dodge = pitch down: {fwd:?}");
        let right = p.controls(dir_action("side_right").unwrap());
        assert!(right.yaw + right.roll > 0.0, "right dodge = yaw / roll right: {right:?}");
    }

    /// The bundled Titan csv: 6,622 links minus the one non-contiguous one; land rows by gap class (heavy 1 / tail 0.5 /
    /// late skipped), pre rows only on separate floor-pose frames; Titan in its team's first slot; absent cars demoed.
    #[test]
    fn titan_rows_parse_with_window_weights() {
        let rows = parse_titan(TITAN_CSV, &cfg()).expect("Titan csv");
        let land: Vec<_> = rows.iter().filter(|r| !r.pre).collect();
        let pre = rows.len() - land.len();
        let heavy = land.iter().filter(|r| r.w == 1.0).count();
        let tail = land.iter().filter(|r| r.w == 0.5).count();
        eprintln!("titan rows {} (land {} = heavy {heavy} + tail {tail}, pre {pre})", rows.len(), land.len());
        assert!(land.iter().all(|r| r.press), "late rows are skipped at late_weight 0");
        // Chiefs' frame counts: <= 20 ticks 5,285, 20-32 1,004 (the asset keeps gap seconds to 1 ms, so +-a few rows)
        assert!(heavy.abs_diff(5285) <= 5 && tail.abs_diff(1004) <= 5, "{heavy} / {tail}");
        assert!((5150..=5200).contains(&pre), "{pre}");
        assert!(rows.iter().all(|r| r.state.car == 0 && r.state.cars.len() == 2 * r.state.per_team), "Titan is blue car 0");
        let dir = rows.iter().filter(|r| r.dir_act.is_some()).count();
        assert!(dir as f32 > 0.99 * rows.len() as f32, "{dir} of {} rows have a direction", rows.len());
        // first row (1v1 G1, Titan landing at (-1683.9, -2338.9, 27.9), Disco at (1525.8, 1897.4, 69.0))
        let r0 = &rows[0].state;
        assert!((r0.cars[0].phys.pos - Vec3A::new(-1683.9, -2338.9, 27.9)).length() < 0.1);
        assert!((r0.cars[1].phys.pos - Vec3A::new(1525.8, 1897.4, 69.0)).length() < 0.1);
        assert!((r0.cars[0].boost - 32.2).abs() < 0.01 && r0.cars[0].phys.rot_mat.z_axis.z > 0.9);
        let absent = rows.iter().flat_map(|r| r.state.cars.iter()).filter(|c| c.is_demoed).count();
        assert!(absent > 0, "some 2v2 / 3v3 rows have cars without samples");
        let late = parse_titan(TITAN_CSV, &RepressCfg { late_weight: 0.25, ..cfg() }).expect("Titan csv");
        let nl = late.iter().filter(|r| !r.press).count();
        assert!(nl.abs_diff(333) <= 5 && late.iter().filter(|r| !r.press).all(|r| r.w == 0.25 && !r.pre), "{nl} late rows");
    }

    /// Our obs of rebuilt Titan states: obs width, finite, and the land and pre frames of a link differ.
    #[test]
    fn titan_states_build_our_obs() {
        rlgymppo_utils::rocketsim::init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let rows = parse_titan(TITAN_CSV, &cfg()).expect("Titan csv");
        let mut envs: [Option<crate::env::BotEnv>; 4] = Default::default();
        let mut seen = [false; 4];
        let mut obs = Vec::new();
        for r in rows.iter().take(400) {
            let env = envs[r.state.per_team].get_or_insert_with(|| scratch_env(r.state.per_team));
            let o = replay_obs(env, &r.state);
            assert_eq!(o.len(), crate::obs::obs_size());
            assert!(o.iter().all(|x| x.is_finite()));
            seen[r.state.per_team] = true;
            obs.push(o);
        }
        assert!(seen[1], "1v1 rows built");
        let (i, _) = rows.iter().enumerate().take(400).find(|(_, r)| r.pre).expect("a pre row");
        assert_ne!(obs[i], obs[i - 1], "pre and land frames differ");
    }

    fn hub_with(cfg: RepressCfg) -> Hub {
        Hub::build(cfg, 1000).expect("hub")
    }

    /// Batches: the Titan timing line always (dodge-set / complement masks, row weights), the planner line only once its
    /// ring holds min_fill labels (press = singleton, no press = no-dodge set), the direction line only when its knob is on;
    /// weights fade and cap; each line reports on its own metric names.
    #[test]
    fn lines_masks_weights_and_metrics() {
        rlgymppo_utils::rocketsim::init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let h = hub_with(RepressCfg { titan_batch: 64, planner_batch: 32, planner_min_fill: 4, hold_steps: 0, fade_steps: 1000, ..cfg() });
        // test globals: obs_team off, so only the 1v1 rows have the policy's width (the trainer's team obs fits all modes)
        assert!(h.titan_rows() > 1_500, "{}", h.titan_rows());
        let b = h.batches();
        assert_eq!(b.iter().map(|(k, _)| *k).collect::<Vec<_>>(), vec![LINE_TITAN], "no planner rows yet, direction off");
        let t = &b[0].1;
        assert_eq!((t.rows, t.row_w.len(), t.mask.len(), t.obs.len()), (64, 64, 64 * N_ACTIONS, 64 * crate::obs::obs_size()));
        assert!(t.mask.chunks(N_ACTIONS).all(|m| m == set_mask(true).as_slice()), "every kept Titan row says press now");
        let w = crate::obs::obs_size();
        let press = dodge_set().iter().position(|&d| d).unwrap();
        let wait = dodge_set().iter().position(|&d| !d).unwrap();
        for k in 0..4 {
            h.push(&vec![k as f32; w], if k % 2 == 0 { press } else { wait });
        }
        let b = h.batches();
        let (_, p) = b.iter().find(|(k, _)| *k == LINE_PLANNER).expect("planner line after min_fill");
        for (m, o) in p.mask.chunks(N_ACTIONS).zip(p.obs.chunks(w)) {
            if o[0] as usize % 2 == 0 {
                assert_eq!(m, one_hot(press).as_slice(), "a press label is the exact action");
            } else {
                assert_eq!(m, set_mask(false).as_slice(), "a no-press label is the no-dodge set");
            }
        }
        // two active lines share the cap; fade halves the base at +500 steps past the origin, 0 at +1000
        assert_eq!(h.line_weight(LINE_TITAN, 0.01, 1.0), 0.05, "base when the cap is loose");
        assert!((h.line_weight(LINE_TITAN, 1.0, 0.5) - 0.0125).abs() < 1e-6, "cap 0.05 / 2 lines x 0.5 / CE 1");
        tick(0);
        h.steps.store(1500, Relaxed);
        assert!((h.line_weight(LINE_PLANNER, 0.01, 1.0) - 0.025).abs() < 1e-6);
        h.steps.store(2000, Relaxed);
        assert!(h.batches().is_empty(), "faded out: no lines, no extra forward");
        let hd = hub_with(RepressCfg { titan_dir_weight: 0.2, titan_batch: 16, ..cfg() });
        let b = hd.batches();
        let (_, d) = b.iter().find(|(k, _)| *k == LINE_TITAN_DIR).expect("direction line");
        assert!(d.mask.chunks(N_ACTIONS).all(|m| m.iter().sum::<f32>() == 1.0 && dodge_set()[m.iter().position(|&x| x == 1.0).unwrap()]));
        assert!((hd.line_weight(LINE_TITAN_DIR, 0.01, 1.0) - 0.01).abs() < 1e-6, "0.05 x 0.2");
        hd.record(LINE_TITAN, 0.7, 0.03, 0.6, 1.0);
        hd.record(LINE_PLANNER, 2.0, 0.01, 0.2, 1.0);
        let m: std::collections::HashMap<String, f64> = hd.report().into_iter().collect();
        assert!((m["Repress/titan_timing_ce"] - 0.7).abs() < 1e-6 && (m["Repress/planner_ce"] - 2.0).abs() < 1e-6);
        assert!((m["Repress/titan_timing_agree"] - 0.6).abs() < 1e-6 && (m["Repress/planner_weight_eff"] - 0.01).abs() < 1e-6);
        assert!(!m.contains_key("Repress/titan_dir_ce"), "a line that did not run has no metric line");
        assert!(m["Repress/titan_rows"] > 1_500.0 && m.contains_key("Repress/fade") && m.contains_key("Repress/planner_labels"));
    }

    /// The fork's set CE (rlgymppo::set_distill::set_ce): -log of the set's mass, weighted over rows; top-1-in-set agreement.
    #[test]
    fn fork_set_ce_matches_hand_math() {
        use burn::prelude::*;
        let dev = Default::default();
        let p = [[0.1f32, 0.2, 0.7], [0.5, 0.25, 0.25]];
        let lp = Tensor::<2>::from_floats([[p[0][0].ln(), p[0][1].ln(), p[0][2].ln()], [p[1][0].ln(), p[1][1].ln(), p[1][2].ln()]], &dev);
        let mask = Tensor::<2>::from_floats([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]], &dev);
        let w = Tensor::<1>::from_floats([1.0, 3.0], &dev);
        let (ce, agree) = rlgymppo::set_distill::set_ce(lp, mask, w);
        let ce = ce.into_data().to_vec::<f32>().unwrap()[0];
        let agree = agree.into_data().to_vec::<f32>().unwrap()[0];
        let want = -(0.3f32.ln() + 3.0 * 0.75f32.ln()) / 4.0;
        assert!((ce - want).abs() < 1e-4, "{ce} vs {want}");
        // row 0's argmax (action 2) is outside its set, row 1's (action 0) inside: agreement 3 / 4
        assert!((agree - 0.75).abs() < 1e-5, "{agree}");
    }
}
