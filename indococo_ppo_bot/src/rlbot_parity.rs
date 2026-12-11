//! `indococo-rlbot --parity <seconds>`: offline deploy-vs-training check, no Rocket League.
//!
//! A reference RocketSim 1v1 (car 0 Blue, car 1 Orange, the RLBot slot order of a bot-vs-bot match) is stepped at
//! 120 Hz. Car 0 is driven like the trainer drives it (8-tick holds, V2 1-tick release, per-tick V2f windowed link
//! trigger on the true sim state,
//! obs from the true arena). Car 1 is driven by the real RLBot agent (`Bot`): every tick the reference arena becomes a
//! `GamePacket`, the agent ticks on it (enricher shadow sim, obs, dash macro / link trigger) and the controls it pushes
//! are applied to car 1. At every decision the agent's obs row is diffed against the trainer obs of the same car, and
//! dodges / double jumps per car are counted. A second pass drives car 1 the trainer way as the control.
use super::*;
use rlbot_rocketsim::rlbot::flat::{
    BallInfo, BoostPadState as RlbotPad, CollisionShape, ControllableInfo, CustomBot, FieldInfo, GameMode as RlbotMode,
    GamePacket, MatchConfiguration, MatchPhase, Physics, PlayerClass, PlayerConfiguration, PlayerLoadout, Rotator,
    SphereShape, Vector3,
};
use rlbot_rocketsim::rlbot::util::PacketQueue;
use rlbot_rocketsim::to_rlbot::ArenaExt;
use rlgymppo_utils::rlgym::GameState;
use rlgymppo_utils::rocketsim::{Arena, CarBodyConfig, CarState, Team};

const IDS: [i32; 2] = [100, 200];

fn match_config() -> MatchConfiguration {
    let cfg = |team: u32, player_id: i32| PlayerConfiguration {
        variety: PlayerClass::CustomBot(Box::new(CustomBot {
            name: format!("car{team}"),
            loadout: Some(Box::new(PlayerLoadout { car_id: 23, ..PlayerLoadout::default() })),
            ..CustomBot::default()
        })),
        team,
        player_id,
    };
    MatchConfiguration {
        game_mode: RlbotMode::Soccar,
        player_configurations: vec![cfg(0, IDS[0]), cfg(1, IDS[1])],
        ..MatchConfiguration::default()
    }
}

fn v3(v: rlgymppo_utils::rlgym::rocketsim::Vec3A) -> Vector3 {
    Vector3 { x: v.x, y: v.y, z: v.z }
}

fn packet(arena: &Arena, mc: &MatchConfiguration, frame: u32) -> GamePacket {
    let mut p = GamePacket::default();
    p.match_info.frame_num = frame;
    p.match_info.match_phase = MatchPhase::Active;
    p.match_info.world_gravity_z = -650.0;
    p.players = arena.to_rlbot_players(mc).expect("arena -> RLBot players");
    // Diagnostic: what if real packets fill a field differently from the schema? (INDOCOCO_PARITY_PERTURB)
    let perturb = std::env::var("INDOCOCO_PARITY_PERTURB").unwrap_or_default();
    for pl in &mut p.players {
        match perturb.as_str() {
            "demo0" => {
                if pl.demolished_timeout == -1.0 {
                    pl.demolished_timeout = 0.0;
                }
            }
            "jumped_sticky" => {
                if pl.air_state != rlbot_rocketsim::rlbot::flat::AirState::OnGround || pl.physics.location.z > 18.0 {
                    pl.has_jumped = true;
                }
            }
            "no_input" => pl.last_input = Default::default(),
            _ => {}
        }
    }
    if perturb == "frame_const" {
        p.match_info.frame_num = 0;
    }
    let s = arena.get_arena_state();
    p.balls.push(BallInfo {
        physics: Physics {
            location: v3(s.ball.phys.pos),
            rotation: Rotator::default(),
            velocity: v3(s.ball.phys.vel),
            angular_velocity: v3(s.ball.phys.ang_vel),
        },
        shape: CollisionShape::SphereShape(Box::new(SphereShape { diameter: arena.mutator_config().ball_radius * 2.0 })),
        charge_level: -1,
        target_speed: 0.0,
    });
    p.boost_pads = (0..arena.num_boost_pads())
        .map(|i| {
            let cd = arena.get_boost_pad_state(i).cooldown;
            let max = if arena.get_boost_pad_config(i).is_big {
                arena.mutator_config().boost_pad_cooldown_big
            } else {
                arena.mutator_config().boost_pad_cooldown_small
            };
            RlbotPad { is_active: cd <= 0.0, timer: if cd <= 0.0 { 0.0 } else { max - cd } }
        })
        .collect();
    p
}

fn state(arena: &Arena) -> GameState {
    let s = arena.get_arena_state();
    GameState {
        game_mode: s.game_mode(),
        tick_count: s.tick_count,
        ball: s.ball,
        cars: s.cars,
        boost_pads: s.boost_pads,
        events: Vec::new(),
    }
}

/// Per-tick trainer controls: the V2 1-tick jump release on a decision tick (`dash_macro::release`, host side, against
/// the previous step's held controls = RocketGPU `last_controls`, which keeps the host input), then the V2f windowed
/// link trigger (RocketGPU `StepEnvPreTickCar`; rising edge vs the jump actually applied last tick = stock RocketSim
/// `prev_controls` here) with this car's link window.
fn train_applied(
    held: CarControls,
    prev_held: &CarControls,
    st: &CarState,
    decide: bool,
    win: &rlgymppo_rlbot::dash_macro::LinkWindow,
    age: &mut rlgymppo_rlbot::dash_macro::PressAge,
) -> CarControls {
    use rlgymppo_rlbot::dash_macro as dm;
    let mut a = held;
    if decide && dm::enabled() && dm::wants_release(prev_held, &held, st) {
        a.jump = false;
    }
    // V2f2: the kernel's raw press age counts the host input after the release, every tick.
    let press_age = age.tick(a.jump);
    if dm::link_trigger_enabled() && dm::link_candidate(&a) {
        a.jump = dm::link_jump(&a, st, st.prev_controls().jump, win.armed(), press_age);
    }
    a
}

#[derive(Default)]
struct Counts {
    dodges: [u32; 2],
    low_dodges: [u32; 2],
    double_jumps: [u32; 2],
    jumps: [u32; 2],
    /// Chiefs' replay proxy, per tick: dodge -> 3+ wheels in floor pose within 0.25 s, and links (a dodge within 0.3 s
    /// of the previous proxy dash's landing). Same rule as `chain_dash::ReplayProxyDash`, at tick resolution.
    proxy_dashes: [u32; 2],
    proxy_links: [u32; 2],
}

/// Per-car tick state of the replay-proxy count (`Counts::proxy_*`).
#[derive(Clone, Copy, Default)]
struct ProxyTick {
    dodge_tick: Option<usize>,
    last_land: Option<usize>,
}

struct Pass {
    counts: Counts,
    decisions: usize,
    agree: usize,
    col_abs: Vec<f64>,
    col_max: Vec<f32>,
    link_ready_diff: usize,
    link_ticks: usize,
}

fn argmax(policy: &Policy, rows: &[Vec<f32>], dev: &Device) -> Vec<usize> {
    let lookup = LookupNoMask::default();
    let n = lookup.get_action_space(&SharedInfo::default());
    let masks = vec![vec![true; n]; rows.len()];
    let idx: Vec<usize> = (0..rows.len()).collect();
    policy.react_deterministic_indexed(rows, &masks, &idx, dev)
}

fn one_pass(seconds: usize, deploy: bool, dup: usize, lag: usize, seed: u64) -> Pass {
    let width = V2DefaultObs::default().get_obs_space(&SharedInfo::default());
    let dev = Device::flex();
    let lookup = LookupNoMask::default();
    let policy = IndococoConfig::load_policy(width, lookup.get_action_space(&SharedInfo::default()), &dev);
    let mut arena = Arena::new(GameMode::Soccar);
    arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
    arena.add_car(Team::Orange, CarBodyConfig::OCTANE);
    arena.reset_to_random_kickoff(Some(seed));
    let mc = match_config();
    let mut queue = PacketQueue::default();
    let mut bot = Bot::new(
        1,
        ControllableInfo { index: 1, identifier: IDS[1] },
        Arc::new(mc.clone()),
        Arc::new(FieldInfo::default()),
        &mut queue,
    );
    let mut ref_obs = V2DefaultObs::default();
    let mut si = SharedInfo::default();
    let mut held = [CarControls::default(); 2];
    let mut prev_held = [CarControls::default(); 2];
    let mut pass = Pass {
        counts: Counts::default(),
        decisions: 0,
        agree: 0,
        col_abs: vec![0.0; width],
        col_max: vec![0.0; width],
        link_ready_diff: 0,
        link_ticks: 0,
    };
    let mut prev: [CarState; 2] = [*arena.get_car_state(0), *arena.get_car_state(1)];
    let mut win = [rlgymppo_rlbot::dash_macro::LinkWindow::default(); 2];
    let mut ages = [rlgymppo_rlbot::dash_macro::PressAge::default(); 2];
    let mut proxy = [ProxyTick::default(); 2];
    let ticks = seconds * 120;
    // Input latency: the controls the agent pushes for packet t reach the physics `lag` ticks later.
    let mut in_flight: std::collections::VecDeque<CarControls> = std::collections::VecDeque::new();
    for t in 0..ticks {
        let gs = state(&arena);
        let decide = t % TICK_SKIP as usize == 0;
        let mut ref_row1 = None;
        if decide {
            rlgymppo_rlbot::v2e_rlbot::store_wheels_arena(&arena);
            let rows = ref_obs.build_obs(&gs, &mut si);
            let acts = argmax(&policy, &rows, &dev);
            prev_held = held;
            held[0] = lookup.controls(acts[0]);
            held[1] = lookup.controls(acts[1]);
            // The trainer reads RocketSim's own flip_time; the pack builder rebuilds it (`obs::pack_flip_time`).
            let mut r1 = rows[1].clone();
            let base = obs::PRED_OBS_SIZE;
            // V2e (348-wide) only: the 270-wide V2d layout has no flip_time columns.
            if r1.len() > base + 3 * indococo_bot::v2e::V2E_CAR_COLS + 11 {
                let ft = |c: usize| arena.get_car_state(c).flip_time.clamp(0.0, indococo_bot::v2e::TIMER_CLAMP_S);
                r1[base + 11] = ft(1);
                r1[base + 3 * indococo_bot::v2e::V2E_CAR_COLS + 11] = ft(0);
            }
            ref_row1 = Some((r1, acts[1]));
        }
        // The agent's side channel holds its own shadow wheels from its previous tick, as in a live match.
        rlgymppo_rlbot::v2e_rlbot::store_wheels_arena(bot.0.shadow_arena());
        let pk = packet(&arena, &mc, t as u32);
        // PacketSendRate 240 on a 120 Hz game: each frame's packet can arrive twice; the last input before the
        // physics tick is the one Rocket League applies.
        for _ in 0..dup {
            bot.tick(&pk, &mut queue);
        }
        if let Some((row, a_ref)) = ref_row1 {
            let dep = bot.0.last_obs();
            if dep.len() == width {
                pass.decisions += 1;
                let a_dep = argmax(&policy, &[dep.to_vec()], &dev)[0];
                pass.agree += usize::from(a_dep == a_ref);
                for k in 0..width {
                    let d = (dep[k] - row[k]).abs();
                    pass.col_abs[k] += f64::from(d);
                    pass.col_max[k] = pass.col_max[k].max(d);
                }
            }
        }
        // Link-trigger readiness on the agent's shadow state vs the true state (car 1).
        if let Some(sh) = bot.0.shadow_arena_car(1) {
            // The link-ready condition of `dash_macro::link_jump` (V2f2 never drops, so readiness is what can differ).
            let ready = |s: &CarState| {
                let w = s.wheels_with_contact().iter().filter(|w| w.is_some()).count();
                w < 3 && !s.has_jumped && !s.has_flipped && !s.has_double_jumped && !s.is_demoed && s.phys.pos.z < 150.0
            };
            let (truth, shadow) = (ready(arena.get_car_state(1)), ready(sh));
            pass.link_ticks += 1;
            pass.link_ready_diff += usize::from(truth != shadow);
        }
        let c0 = train_applied(held[0], &prev_held[0], arena.get_car_state(0), decide, &win[0], &mut ages[0]);
        let c1 = if deploy {
            in_flight.push_back(bot.0.last_sent());
            if in_flight.len() > lag { in_flight.pop_front().unwrap_or_default() } else { CarControls::default() }
        } else {
            train_applied(held[1], &prev_held[1], arena.get_car_state(1), decide, &win[1], &mut ages[1])
        };
        arena.set_car_controls(0, c0);
        arena.set_car_controls(1, c1);
        arena.step_tick();
        for c in 0..2 {
            let now = *arena.get_car_state(c);
            win[c].after_tick(&now);
            let p = &prev[c];
            if now.has_flipped && !p.has_flipped {
                pass.counts.dodges[c] += 1;
                if now.phys.pos.z < 60.0 {
                    pass.counts.low_dodges[c] += 1;
                }
            }
            let wheels = |s: &CarState| s.wheels_with_contact().iter().filter(|w| w.is_some()).count();
            let pos = now.phys.pos;
            let floor = pos.z <= 40.0 && pos.x.abs() <= 4000.0 && pos.y.abs() <= 5040.0 && now.phys.rot_mat.z_axis.z > 0.5;
            let px = &mut proxy[c];
            if now.has_flipped && !p.has_flipped {
                pass.counts.proxy_links[c] += u32::from(matches!(px.last_land, Some(l) if t - l <= 36));
                px.dodge_tick = Some(t);
            }
            if let Some(t0) = px.dodge_tick {
                if t - t0 > 30 {
                    px.dodge_tick = None;
                } else if wheels(&now) >= 3 && wheels(p) < 3 {
                    px.dodge_tick = None;
                    if floor {
                        pass.counts.proxy_dashes[c] += 1;
                        px.last_land = Some(t);
                    }
                }
            }
            pass.counts.double_jumps[c] += u32::from(now.has_double_jumped && !p.has_double_jumped);
            pass.counts.jumps[c] += u32::from(now.has_jumped && !p.has_jumped);
            prev[c] = now;
        }
        let b = arena.get_arena_state().ball.phys.pos;
        if b.y.abs() > 5150.0 || t % (120 * 60) == 120 * 60 - 1 {
            arena.reset_to_random_kickoff(None);
            prev = [*arena.get_car_state(0), *arena.get_car_state(1)];
            win = Default::default();
            ages = Default::default();
            proxy = Default::default();
        }
    }
    pass
}

/// V2f scripted control-parity gate: one held-control script (kickoff flip, ground front flip, half-flip, aerial dodge
/// after a jump, chain link after a dash landing), one entry per 8-tick decision, drives car 1 of two identical 1v1
/// arenas: the trainer way (`train_applied`, V2 release + windowed trigger) and through the RLBot agent
/// (`Bot::set_script`, two packets per frame = the frame-dedup path). Every tick the applied controls must be
/// identical (throttle, steer, pitch, yaw, roll, jump, boost, handbrake). Returns (ticks, dodges of the trainer car).
fn script_gate() -> (usize, Vec<(usize, f32)>) {
    let c = |throttle: f32, pitch: f32, roll: f32, jump: bool, boost: bool| CarControls { throttle, pitch, roll, jump, boost, ..CarControls::DEFAULT };
    let mut script = Vec::new();
    let mut seg = |ctl: CarControls, n: usize| script.extend(std::iter::repeat_n(ctl, n));
    // kickoff flip
    seg(c(1.0, 0.0, 0.0, false, true), 6);
    seg(c(1.0, 0.0, 0.0, true, true), 1);
    seg(c(1.0, -1.0, 0.0, true, true), 1);
    seg(c(1.0, 0.0, 0.0, false, false), 24);
    // ground front flip (4 wheels down)
    seg(c(1.0, -1.0, 0.0, true, false), 2);
    seg(c(1.0, 0.0, 0.0, false, false), 24);
    // half-flip: reverse, jump, let go, backflip, cancel + roll
    seg(c(-1.0, 0.0, 0.0, false, false), 6);
    seg(c(0.0, 0.0, 0.0, true, false), 1);
    seg(c(0.0, 0.0, 0.0, false, false), 1);
    seg(c(0.0, 1.0, 0.0, true, false), 1);
    seg(c(0.0, -1.0, 1.0, false, false), 3);
    seg(c(1.0, 0.0, 0.0, false, false), 24);
    // aerial dodge after a held jump
    seg(c(1.0, 0.0, 0.0, true, false), 3);
    seg(c(1.0, 0.0, 0.0, false, false), 1);
    seg(c(1.0, -1.0, 0.0, true, false), 1);
    seg(c(1.0, 0.0, 0.0, false, false), 24);
    // chain: wavedash entry (jump, jump + forward), then jump + forward held through the landing window
    seg(c(1.0, 0.0, 0.0, true, false), 1);
    seg(c(1.0, -1.0, 0.0, true, false), 1);
    seg(c(1.0, 0.0, 0.0, false, false), 5);
    seg(c(1.0, -1.0, 0.0, true, false), 8);
    seg(c(1.0, 0.0, 0.0, false, false), 10);
    // V2f2: wavedash, then a fresh jump + forward press on 4 wheels inside the window (wait <= 2 ticks, then raw)
    seg(c(1.0, 0.0, 0.0, true, false), 1);
    seg(c(1.0, -1.0, 0.0, true, false), 1);
    seg(c(1.0, 0.0, 0.0, false, false), 6);
    seg(c(1.0, -1.0, 0.0, true, false), 1);
    seg(c(1.0, 0.0, 0.0, false, false), 1);
    seg(c(1.0, -1.0, 0.0, true, false), 1);
    seg(c(1.0, 0.0, 0.0, false, false), 10);
    let mk = || {
        let mut a = Arena::new(GameMode::Soccar);
        a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.add_car(Team::Orange, CarBodyConfig::OCTANE);
        a.reset_to_random_kickoff(Some(11));
        a
    };
    let (mut at, mut ad) = (mk(), mk());
    let mc = match_config();
    let mut queue = PacketQueue::default();
    let mut bot = Bot::new(1, ControllableInfo { index: 1, identifier: IDS[1] }, Arc::new(mc.clone()), Arc::new(FieldInfo::default()), &mut queue);
    bot.0.set_script(script.iter().copied());
    let mut win = rlgymppo_rlbot::dash_macro::LinkWindow::default();
    let mut age = rlgymppo_rlbot::dash_macro::PressAge::default();
    let (mut held, mut prev_held) = (CarControls::default(), CarControls::default());
    let ticks = script.len() * TICK_SKIP as usize;
    let mut dodges = Vec::new();
    let key = |c: &CarControls| (c.throttle, c.steer, c.pitch, c.yaw, c.roll, c.jump, c.boost, c.handbrake);
    for t in 0..ticks {
        let decide = t % TICK_SKIP as usize == 0;
        if decide {
            prev_held = held;
            held = script[t / TICK_SKIP as usize];
        }
        rlgymppo_rlbot::v2e_rlbot::store_wheels_arena(bot.0.shadow_arena());
        let pk = packet(&ad, &mc, t as u32);
        bot.tick(&pk, &mut queue);
        bot.tick(&pk, &mut queue);
        let ct = train_applied(held, &prev_held, at.get_car_state(1), decide, &win, &mut age);
        let cd = bot.0.last_sent();
        assert_eq!(key(&ct), key(&cd), "V2f control parity: tick {t} (decision {}) trainer {ct:?} vs RLBot {cd:?}", t / 8);
        let before = at.get_car_state(1).has_flipped;
        at.set_car_controls(1, ct);
        ad.set_car_controls(1, cd);
        at.step_tick();
        ad.step_tick();
        let now = *at.get_car_state(1);
        win.after_tick(&now);
        if now.has_flipped && !before {
            dodges.push((t / TICK_SKIP as usize, now.phys.pos.z));
        }
    }
    (ticks, dodges)
}

pub fn run(seconds: usize) {
    let width = choose_model(1);
    init_meshes();
    if rlgymppo_rlbot::dash_macro::link_trigger_enabled() {
        let (ticks, dodges) = script_gate();
        println!("V2f control parity gate: {ticks} ticks identical (trainer vs RLBot agent, 2 packets per frame); trainer car dodges (decision, z) {dodges:?}");
        assert!(dodges.len() >= 5, "scripted kickoff / front / half / aerial dodges: only {dodges:?}");
    }
    let names: Vec<String> = (0..width).map(col_name).collect();
    let mut control_dodges = 0;
    let lag: usize = std::env::var("INDOCOCO_PARITY_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    for (label, deploy, dup) in [
        ("trainer-driven car 1 (control)", false, 1),
        ("RLBot agent drives car 1, one packet per frame", true, 1),
        ("RLBot agent drives car 1, two packets per frame (PacketSendRate 240)", true, 2),
    ] {
        println!("-- input lag {lag} tick(s)");
        let p = one_pass(seconds, deploy, dup, lag, 7);
        let mins = seconds as f64 / 60.0;
        println!("== {label}: {seconds}s, {} decisions compared", p.decisions);
        for c in 0..2 {
            println!(
                "   car {c}: dodges {:.1}/min (low z<60: {:.1}/min), double jumps {:.1}/min, jumps {:.1}/min",
                f64::from(p.counts.dodges[c]) / mins,
                f64::from(p.counts.low_dodges[c]) / mins,
                f64::from(p.counts.double_jumps[c]) / mins,
                f64::from(p.counts.jumps[c]) / mins
            );
            println!(
                "   car {c}: replay-proxy floor dashes {:.2}/min, links {:.2}/min",
                f64::from(p.counts.proxy_dashes[c]) / mins,
                f64::from(p.counts.proxy_links[c]) / mins
            );
        }
        let agree = p.agree as f64 / p.decisions.max(1) as f64;
        println!(
            "   agent vs trainer argmax agreement on car 1: {:.1}%; link-ready mismatch shadow vs truth: {:.2}% of ticks",
            100.0 * agree,
            100.0 * p.link_ready_diff as f64 / p.link_ticks.max(1) as f64
        );
        if deploy {
            // Self-check: the agent must keep dodging when the trainer-driven car does (the 0-dodge bug was the link
            // trigger re-running on a repeated frame) and pick the trainer's action on most decisions.
            assert!(control_dodges == 0 || p.counts.dodges[1] > 0, "{label}: agent made 0 dodges, control made {control_dodges}");
            assert!(agree >= 0.85, "{label}: argmax agreement {:.1}% < 85%", 100.0 * agree);
        } else {
            control_dodges = p.counts.dodges[1];
        }
        let mut cols: Vec<usize> = (0..width).collect();
        cols.sort_by(|&a, &b| p.col_abs[b].partial_cmp(&p.col_abs[a]).unwrap());
        for &k in cols.iter().take(14) {
            if p.col_abs[k] == 0.0 {
                break;
            }
            println!(
                "   obs[{k:3}] {:<28} mean|d| {:.4} max|d| {:.4}",
                names[k],
                p.col_abs[k] / p.decisions.max(1) as f64,
                p.col_max[k]
            );
        }
    }
    println!("parity OK");
}

/// Coarse column names for the parity report (V2e block named per column).
fn col_name(k: usize) -> String {
    let base = obs::PRED_OBS_SIZE;
    if k >= base {
        let j = k - base;
        let slot = ["own", "ally1", "ally2", "opp1", "opp2", "opp3"][j / indococo_bot::v2e::V2E_CAR_COLS];
        return format!("v2e {slot} {}", indococo_bot::v2e::col_name(j % indococo_bot::v2e::V2E_CAR_COLS));
    }
    format!("base {k}")
}

/// `--chain-search-selftest <seconds>`: the parity harness's 1v1 (car 0 trainer-driven plain policy, car 1 the real RLBot
/// agent through generated packets, one packet per frame) with the deploy entry + chain search on for car 1. Asserts the
/// search fired (entry and chain plans > 0) and its plan wall time p99 stays under INDOCOCO_CHAIN_SEARCH_BUDGET_MS
/// (default 30). The harness is synchronous: a slow plan cannot skip frames here (in a live match it can; the agent then
/// sends a skipped press on the next frame and counts it as late).
pub fn search_selftest(seconds: usize) {
    assert!(indococo_bot::deploy_search::enabled(), "--chain-search-selftest needs the search on");
    let width = choose_model(1);
    init_meshes();
    let budget: f64 = std::env::var("INDOCOCO_CHAIN_SEARCH_BUDGET_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(30.0);
    let p = one_pass(seconds, true, 1, 0, 7);
    let s = indococo_bot::deploy_search::stats();
    let mins = seconds as f64 / 60.0;
    println!("chain-search selftest: model width {width}, {seconds}s 1v1, {} agent decisions", p.decisions);
    for (c, who) in [(0, "car 0 plain policy (trainer-driven)"), (1, "car 1 RLBot agent + chain search")] {
        println!(
            "   {who}: dodges {:.1}/min, replay-proxy floor dashes {:.2}/min, links {:.2}/min",
            f64::from(p.counts.dodges[c]) / mins,
            f64::from(p.counts.proxy_dashes[c]) / mins,
            f64::from(p.counts.proxy_links[c]) / mins
        );
    }
    println!("   {}", indococo_bot::deploy_search::summary(&s));
    let all: Vec<f64> = s.entry_ms.iter().chain(&s.chain_ms).copied().collect();
    let p99 = indococo_bot::deploy_search::quantile(&all, 0.99);
    assert!(s.entry_plans > 0, "the entry search never fired ({} dash intents, blocked {:?})", s.entry_intents, s.entry_blocked);
    assert!(s.chain_plans > 0, "the chain search never fired");
    assert!(p99 < budget, "search plan p99 {p99:.1} ms >= budget {budget} ms");
    println!("chain-search selftest OK (plan p99 {p99:.1} ms < {budget} ms)");
}
