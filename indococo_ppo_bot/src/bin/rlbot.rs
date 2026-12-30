//! RLBot v5 agent: the indococo policies on Burn Flex (CPU).
//!
//! With no model flags, the bot loads the newest actor under `weights/`
//! next to the executable and uses it for 1v1 and team modes. A file can
//! be a bare `.bpk` pasted into `weights/` (for example
//! `weights/v2d_74841M.bpk`) or the existing `weights/<name>/actor.bpk`
//! layout. Newest is by mtime (then path). The start-up log names the
//! file, its size, and the actor input width.
//!
//! V2 defaults (no flags): dash macro on, wheel obs on, tick skip 8,
//! obs 270. `--dash-macro` / `--obs-wheels` still turn those on;
//! `--no-dash-macro` / `--no-obs-wheels` and `RLGYMPPO_DASH_MACRO=0` /
//! `INDOCOCO_OBS_WHEELS=0` turn them off. `--1v1` / `--team` /
//! `INDOCOCO_1V1_MODEL` / `INDOCOCO_TEAM_MODEL` still pick a named
//! model or a path (a `.bpk` file or a checkpoint directory).
//! `INDOCOCO_WEIGHTS` (a `.bpk` or a checkpoint directory) overrides
//! both choices.
//!
//! The obs mode follows the chosen actor's input width: 92 base, 106 FR8
//! extended (ST runs), 235 TM1/TM2 team-ext (any team size, 1v1 included),
//! 270 TM3 team-ext + ball prediction. Auto-discovered weights must be
//! 270-wide; a mismatch is a hard error, never a silent fallback.
//!
//! `--selftest <1|2|3>` runs the same model choice offline for that many
//! cars per team: a RocketSim match where every car is driven by the
//! policy, printing the model, obs width and an action summary.
//!
//! `--chain-search` (or `INDOCOCO_CHAIN_SEARCH=1`, or a `chain_search.on` file next to the exe) turns on the
//! deploy entry + chain search (`indococo_bot::deploy_search`, off by default; `bot_chain_search.toml` launches it).
//! `--chain-search-selftest <seconds>` runs it offline through the parity harness and asserts it fires and stays
//! under `INDOCOCO_CHAIN_SEARCH_BUDGET_MS` (default 30) at p99.
//!
//! `--dash-macro` sets `RLGYMPPO_DASH_MACRO=1` (ts8 1-tick jump release, same
//! trigger as the V2 trainer). `--obs-wheels` sets `INDOCOCO_OBS_WHEELS=1`
//! (partial wheel contact in the on_ground column; obs width stays 270).

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;

use burn::module::Module;
use burn::tensor::Device;
use indococo_bot::action::LookupNoMask;
use indococo_bot::consts::TICK_SKIP;
use indococo_bot::env::{create_env_sized, SharedInfo};
use indococo_bot::obs::{self, V2DefaultObs};
use indococo_bot::rewards::RewardConfig;
use indococo_bot::setters::default_mix;
use indococo_bot::LAYERS;
use rlbot_rocketsim::rlbot::agents::{run_bot_agents, BotAgent};
use rlbot_rocketsim::rlbot::flat::{ControllableInfo, FieldInfo, GamePacket, MatchConfiguration};
use rlbot_rocketsim::rlbot::util::{AgentEnvironment, PacketQueue};
use rlbot_rocketsim::rlbot::RLBotConnection;
use rlgymppo_model::{Net, NormSelection, Policy, PolicyConfig};
use rlgymppo_rlbot::{ConfigurablePpoBot, PpoBotConfig, RlbotAction};
use rlgymppo_utils::rlgym::{Action as _, Obs as _};
use rlgymppo_utils::rocketsim::{init_from_mem, CarControls, GameMode};
use rustc_hash::FxHashMap;

/// Python `DiscreteFF` architecture: no shared head, no normalization.
struct IndococoConfig;

impl PpoBotConfig for IndococoConfig {
    fn policy_config(input_size: usize, action_size: usize) -> PolicyConfig {
        PolicyConfig {
            input_size,
            action_size,
            actor_layer_sizes: LAYERS.to_vec(),
            shared_head_layer_sizes: vec![],
            norm: NormSelection::None,
        }
    }

    fn checkpoint_path() -> PathBuf {
        actor_path()
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    }

    fn load_policy(input_size: usize, action_size: usize, device: &Device) -> Policy {
        let path = actor_path();
        let config = Self::policy_config(input_size, action_size);
        // No shared head: load the actor file directly so a bare
        // `weights/foo.bpk` works, not only `weights/<name>/actor.bpk`.
        let actor = Net::new(
            input_size,
            action_size,
            config.actor_layer_sizes,
            device,
            None,
            true,
        )
        .try_load_file(&path)
        .unwrap_or_else(|error| panic!("load actor from {}: {error}", path.display()));
        Policy {
            shared_head: None,
            actor,
        }
    }

    fn tick_hook() -> Option<Box<dyn rlgymppo_rlbot::TickHook>> {
        indococo_bot::deploy_search::enabled().then(|| Box::new(indococo_bot::deploy_search::DeploySearch::new()) as Box<dyn rlgymppo_rlbot::TickHook>)
    }
}

/// Newtype so the RLBot crate's trait can be implemented here.
#[derive(Default)]
struct Actions(LookupNoMask);

impl RlbotAction for Actions {
    fn get_action(&self, action_index: usize) -> CarControls {
        self.0.controls(action_index)
    }
}

impl<SI> rlgymppo_utils::rlgym::Action<SI> for Actions
where
    LookupNoMask: rlgymppo_utils::rlgym::Action<SI>,
{
    type Input = <LookupNoMask as rlgymppo_utils::rlgym::Action<SI>>::Input;

    fn get_tick_skip() -> u8 {
        <LookupNoMask as rlgymppo_utils::rlgym::Action<SI>>::get_tick_skip()
    }

    fn get_action_delay() -> u8 {
        <LookupNoMask as rlgymppo_utils::rlgym::Action<SI>>::get_action_delay()
    }

    fn get_action_space(&self, si: &SI) -> usize {
        self.0.get_action_space(si)
    }

    fn reset(&mut self, state: &rlgymppo_utils::rlgym::GameState, si: &mut SI) {
        self.0.reset(state, si);
    }

    fn parse_actions<'a>(
        &'a mut self,
        actions: &[Self::Input],
        state: &rlgymppo_utils::rlgym::GameState,
        si: &'a mut SI,
    ) -> &'a [(usize, CarControls)] {
        self.0.parse_actions(actions, state, si)
    }

    fn get_action_masks(
        &mut self,
        state: &rlgymppo_utils::rlgym::GameState,
        si: &mut SI,
    ) -> Vec<Vec<bool>> {
        self.0.get_action_masks(state, si)
    }
}

macro_rules! meshes {
    ($($n:literal),*) => {
        [$(include_bytes!(concat!("../../../collision_meshes/soccar/mesh_", $n, ".cmf")).as_slice()),*]
    };
}

const SOCCAR_MESHES: [&[u8]; 16] =
    meshes!("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15");

/// Command line / environment model choice. `None` on a model field means
/// auto-pick the newest file under `weights/` (same file for 1v1 and team).
struct Choice {
    one: Option<String>,
    team: Option<String>,
    selftest: Option<usize>,
    parity: Option<usize>,
    chain_search: bool,
    search_selftest: Option<usize>,
    dash_macro: bool,
    obs_wheels: bool,
}

fn usage() -> ! {
    eprintln!(
        "usage: indococo-rlbot [--1v1 <name>|<dir>|<file.bpk>] [--team <name>|<dir>|<file.bpk>]\n\
         [--selftest 1|2|3] [--parity <seconds>] [--dash-macro] [--obs-wheels] [--no-dash-macro] [--no-obs-wheels]\n\
         [--chain-search] [--chain-search-selftest <seconds>]\n\
         env: INDOCOCO_1V1_MODEL, INDOCOCO_TEAM_MODEL, INDOCOCO_WEIGHTS (overrides both),\n\
         RLGYMPPO_DASH_MACRO=1|0, INDOCOCO_OBS_WHEELS=1|0\n\
         defaults: newest .bpk under weights/ for every mode; dash macro on, wheel obs on, tick skip {TICK_SKIP}"
    );
    std::process::exit(2)
}

/// `1` is on, any other non-empty value is off, unset is `default`.
fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => v == "1",
        _ => default,
    }
}

fn env_opt(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn parse_args() -> Choice {
    let mut c = Choice {
        one: env_opt("INDOCOCO_1V1_MODEL"),
        team: env_opt("INDOCOCO_TEAM_MODEL"),
        selftest: None,
        parity: None,
        chain_search: env_flag("INDOCOCO_CHAIN_SEARCH", false) || chain_search_file(),
        search_selftest: None,
        dash_macro: env_flag("RLGYMPPO_DASH_MACRO", true),
        obs_wheels: env_flag("INDOCOCO_OBS_WHEELS", true),
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let (key, inline) = match a.split_once('=') {
            Some((k, v)) => (k.to_string(), Some(v.to_string())),
            None => (a.clone(), None),
        };
        let mut val = || {
            inline
                .clone()
                .or_else(|| args.next())
                .unwrap_or_else(|| usage())
        };
        match key.as_str() {
            "--1v1" | "--1v1-model" | "--duel" => c.one = Some(val()),
            "--team" | "--team-model" => c.team = Some(val()),
            "--selftest" => {
                c.selftest = Some(
                    val()
                        .parse()
                        .ok()
                        .filter(|n| (1..=3).contains(n))
                        .unwrap_or_else(|| usage()),
                );
            }
            "--parity" => c.parity = Some(val().parse().unwrap_or_else(|_| usage())),
            "--chain-search" => c.chain_search = true,
            "--chain-search-selftest" => {
                c.search_selftest = Some(val().parse().unwrap_or_else(|_| usage()));
                c.chain_search = true;
            }
            "--dash-macro" => c.dash_macro = true,
            "--obs-wheels" => c.obs_wheels = true,
            "--no-dash-macro" => c.dash_macro = false,
            "--no-obs-wheels" => c.obs_wheels = false,
            "-h" | "--help" => usage(),
            _ => eprintln!("indococo-rlbot: ignoring unknown argument {a:?}"),
        }
    }
    c
}

static CHOICE: OnceLock<Choice> = OnceLock::new();
/// Resolved actor `.bpk` for this process (set once, before loading).
static ACTOR: OnceLock<PathBuf> = OnceLock::new();

fn actor_path() -> PathBuf {
    ACTOR
        .get()
        .cloned()
        .expect("model chosen before the policy loads")
}

/// A `chain_search.on` file next to the executable turns the deploy search on (like `debug_ctrl.on`).
fn chain_search_file() -> bool {
    std::env::current_exe().ok().and_then(|exe| exe.parent().map(|d| d.join("chain_search.on").exists())).unwrap_or(false)
}

/// `weights/` next to the executable.
fn weights_root() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("weights")))
        .unwrap_or_else(|| PathBuf::from("weights"))
}

fn is_bpk(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bpk"))
}

fn mtime(path: &Path) -> SystemTime {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

/// Actors Gene can paste or keep in the pack: `weights/*.bpk` and
/// `weights/<name>/actor.bpk`.
///
/// shortcut: one level only, no recursive walk; upgrade if a deeper tree
/// becomes a supported layout.
fn list_actor_files(weights: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(weights) else {
        return out;
    };
    for ent in entries.flatten() {
        let path = ent.path();
        if path.is_file() && is_bpk(&path) {
            out.push(path);
        } else if path.is_dir() {
            let actor = path.join("actor.bpk");
            if actor.is_file() {
                out.push(actor);
            }
        }
    }
    out
}

fn newest_actor(weights: &Path) -> Result<PathBuf, String> {
    if !weights.is_dir() {
        return Err(format!(
            "indococo-rlbot: weights folder {} is missing. Create it and paste a .bpk there \
             (for example {}/v2d_74841M.bpk), or use the {}/<name>/actor.bpk layout.",
            weights.display(),
            weights.display(),
            weights.display()
        ));
    }
    let mut files = list_actor_files(weights);
    if files.is_empty() {
        return Err(format!(
            "indococo-rlbot: no .bpk in {}. Paste a file like {}/v2d_74841M.bpk, \
             or put actor.bpk in a subfolder (weights/<name>/actor.bpk).",
            weights.display(),
            weights.display()
        ));
    }
    files.sort_by(|a, b| mtime(a).cmp(&mtime(b)).then_with(|| a.cmp(b)));
    Ok(files.pop().expect("non-empty after the empty check"))
}

/// A model name, a checkpoint directory, or a `.bpk` file path.
fn resolve_spec(spec: &str, weights: &Path) -> PathBuf {
    let path = if spec.contains('/') || spec.contains('\\') {
        PathBuf::from(spec)
    } else {
        weights.join(spec.to_ascii_lowercase())
    };
    if path.is_file() {
        path
    } else {
        path.join("actor.bpk")
    }
}

/// Checkpoint `.bpk` for `per_team` cars per team.
fn model_file(per_team: usize) -> PathBuf {
    if let Some(path) = env_opt("INDOCOCO_WEIGHTS") {
        return resolve_spec(&path, &weights_root());
    }
    let c = CHOICE.get().expect("args parsed");
    let spec = if per_team > 1 {
        c.team.as_deref()
    } else {
        c.one.as_deref()
    };
    if let Some(spec) = spec {
        return resolve_spec(spec, &weights_root());
    }
    // Same auto file for 1v1 and team. Discover once so both modes agree.
    ACTOR
        .get()
        .cloned()
        .unwrap_or_else(|| newest_actor(&weights_root()).unwrap_or_else(|e| panic!("{e}")))
}

/// Input width of an `actor.bpk` (or a bare `.bpk`).
fn actor_input_width(path: &Path) -> usize {
    use burn_store::{BurnpackStore, ModuleStore};
    assert!(
        path.is_file(),
        "{} not found (paste a .bpk into weights/ or use weights/<name>/actor.bpk; see README)",
        path.display()
    );
    let mut store = BurnpackStore::from_file(path);
    store
        .get_tensor("linear_layers.0.weight")
        .unwrap_or_else(|e| panic!("read {}: {e:?}", path.display()))
        .unwrap_or_else(|| panic!("{}: no linear_layers.0.weight", path.display()))
        .shape[0]
}

fn format_bytes(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

/// Fail loudly when the actor width is not the width the obs builder will
/// emit. Never silently pad, crop, or switch to a different net.
fn assert_width_matches(path: &Path, actor_width: usize, obs_width: usize) {
    assert!(
        actor_width == obs_width,
        "indococo-rlbot: refused to load {}: actor input width is {actor_width}, \
         but the obs builder is {obs_width}-wide. This is not a silent fallback. \
         Paste a matching .bpk, or pass --1v1/--team for a net with a known layout \
         (92, 106, {}, {}).",
        path.display(),
        obs::TEAM_OBS_SIZE,
        obs::PRED_OBS_SIZE
    );
}

/// Picks the model for `per_team` cars per team and fixes the obs mode to
/// its input width. Returns the width.
fn choose_model(per_team: usize) -> usize {
    let path = model_file(per_team);
    let width = actor_input_width(&path);
    let auto = CHOICE.get().is_some_and(|c| {
        env_opt("INDOCOCO_WEIGHTS").is_none()
            && if per_team > 1 {
                c.team.is_none()
            } else {
                c.one.is_none()
            }
    });
    // Auto-picked pack weights are V2 (270). Do not silently drop to a
    // 92/106/235 layout when someone pastes the wrong file.
    let v2e_width = obs::PRED_OBS_SIZE + indococo_bot::v2e::V2E_LEN;
    if auto && width != obs::PRED_OBS_SIZE && width != v2e_width {
        panic!(
            "indococo-rlbot: refused to load {}: actor input width is {width}, \
             but this pack's default obs builder is {}-wide (V2 team-ext + prediction, \
             obs_wheels {}) or {v2e_width}-wide (V2e: + 78 wheel / suspension columns). This is not a silent \
             fallback. Paste a 270- or {v2e_width}-wide V2 actor, or pass --1v1/--team to load a net with a \
             different layout.",
            path.display(),
            obs::PRED_OBS_SIZE,
            obs::obs_wheels()
        );
    }
    // V2e: a 348-wide actor turns on the 78 V2e obs columns (shadow-sim wheel data) and the in-step link trigger,
    // with no flags (drop-in weights). A 270-wide actor keeps V2d behaviour.
    let v2e = width == v2e_width;
    indococo_bot::v2e::set_v2e_obs(v2e);
    rlgymppo_rlbot::v2e_rlbot::set_enabled(v2e);
    if v2e && std::env::var_os("INDOCOCO_V2E_LINK_TRIGGER").is_none() {
        // SAFETY: before the agent threads start and before the OnceLock in dash_macro is read.
        unsafe { std::env::set_var("INDOCOCO_V2E_LINK_TRIGGER", "1") };
    }
    // TM1/TM2 team-ext nets (235 inputs) serve 1v1, 2v2 and 3v3; TM3 nets
    // (270) add the ball prediction + nearest big pad, rolled out at runtime
    // on a ball-only arena from the embedded meshes.
    let pred = width == obs::PRED_OBS_SIZE || v2e;
    let team = pred || width == obs::TEAM_OBS_SIZE;
    let ext = if team || width == obs::ext_obs_size_for(1) {
        true
    } else if width == obs::obs_size_for(1) {
        false
    } else {
        panic!(
            "{}: actor input width {width} is no known obs (92, 106, {}, {})",
            path.display(),
            obs::TEAM_OBS_SIZE,
            obs::PRED_OBS_SIZE
        );
    };
    assert!(
        per_team == 1 || team,
        "{}: a {width}-wide 1v1 net cannot play {per_team}v{per_team}; use a team model (--team <name>)",
        path.display()
    );
    assert!(obs::set_obs_team(team), "obs team mode already fixed");
    assert!(obs::set_obs_pred(pred), "obs prediction mode already fixed");
    assert!(obs::set_obs_ext(ext), "obs mode already fixed");
    let obs_width = V2DefaultObs::default().get_obs_space(&SharedInfo::default());
    assert_width_matches(&path, width, obs_width);
    let first = ACTOR.get().is_none();
    let fixed = ACTOR.get_or_init(|| path.clone());
    assert!(
        fixed == &path,
        "model already fixed to {} (wanted {})",
        fixed.display(),
        path.display()
    );
    if first {
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        eprintln!(
            "indococo-rlbot: loaded {} ({} bytes, actor input {width}, \
             {per_team}v{per_team}, extended obs {ext}, team obs {team}, prediction obs {pred}, \
             obs_wheels {}, dash_macro {}, tick_skip {TICK_SKIP}; build {} {DEPLOY_REV}, frame_dedup on, ctrl_log {}, {})",
            path.display(),
            format_bytes(size),
            obs::obs_wheels(),
            std::env::var("RLGYMPPO_DASH_MACRO").is_ok_and(|v| v == "1"),
            env!("INDOCOCO_BUILD_GIT"),
            if rlgymppo_rlbot::ctrl_log::enabled() { "on" } else { "off" },
            if indococo_bot::deploy_search::enabled() {
                let g = indococo_bot::chain_search::gate();
                format!(
                    "chain_search ON (gate {} dist {} opp {} close {}, threads {})",
                    if g.on { "on" } else { "off" },
                    g.dist,
                    g.opp,
                    g.close,
                    indococo_bot::deploy_search::threads()
                )
            } else {
                "chain_search off".to_string()
            }
        );
    }
    width
}

/// Deploy-path revision, bumped with behaviour changes to the RLBot agent (shown in the start-up line).
/// r3: one tick of agent logic per physics frame (frame dedup), pack flip_time parity, opt-in control log.
/// r4: V2f windowed link trigger (armed 0.3 s after a dash landing), scripted control-parity gate.
/// r5: V2f2 "delay, never drop": an armed press waits at most 2 ticks for < 3 wheels, then goes raw.
/// r6: optional entry + chain search (--chain-search / chain_search.on / bot_chain_search.toml); off = r5 behaviour.
/// r7: running own-car air_time_since_jump for obs col 51 after a dodge (the enricher fell back to 1.25).
const DEPLOY_REV: &str = "deploy-r7";

type Inner = ConfigurablePpoBot<V2DefaultObs, Actions, SharedInfo, IndococoConfig>;

/// Picks the model from the match's team sizes, then runs the PPO bot.
struct Bot(Inner);

impl BotAgent for Bot {
    fn new(
        team: u32,
        controllable_info: ControllableInfo,
        match_config: Arc<MatchConfiguration>,
        field_info: Arc<FieldInfo>,
        packet_queue: &mut PacketQueue,
    ) -> Self {
        let mut per_team = [0usize; 2];
        for p in &match_config.player_configurations {
            if let Some(n) = per_team.get_mut(p.team as usize) {
                *n += 1;
            }
        }
        let n = per_team[0].max(per_team[1]).max(1);
        choose_model(n);
        Self(Inner::new(
            team,
            controllable_info,
            match_config,
            field_info,
            packet_queue,
        ))
    }

    fn tick(&mut self, packet: &GamePacket, packet_queue: &mut PacketQueue) {
        self.0.tick(packet, packet_queue);
    }
}

fn init_meshes() {
    let meshes = FxHashMap::from_iter([(
        GameMode::Soccar,
        SOCCAR_MESHES.iter().map(|m| m.to_vec()).collect::<Vec<_>>(),
    )]);
    init_from_mem(meshes, true).expect("load embedded collision meshes");
}

/// Offline check: the chosen model drives every car of a `per_team`v`per_team`
/// RocketSim match (kickoff and other default setters) for 1200 decisions.
fn selftest(per_team: usize) {
    let width = choose_model(per_team);
    init_meshes();
    let mut env = create_env_sized(&RewardConfig::default(), &default_mix(), per_team);
    let mut si = SharedInfo::default();
    let lookup = LookupNoMask::default();
    let obs_width = V2DefaultObs::default().get_obs_space(&si);
    assert_eq!(obs_width, width, "obs builder width differs from the model");
    v2_selfcheck(width);
    let n_actions = lookup.get_action_space(&si);
    let device = Device::flex();
    let policy = IndococoConfig::load_policy(width, n_actions, &device);
    let (mut state, mut o, _) = env.reset();
    assert_eq!(o.len(), 2 * per_team);
    let idx: Vec<usize> = (0..o.len()).collect();
    let mut lookup_m = LookupNoMask::default();
    let mut hist = vec![0usize; n_actions];
    let (mut decisions, mut episodes, mut ms) = (0usize, 1usize, 0f64);
    for _ in 0..1200 {
        assert!(o
            .iter()
            .all(|r| r.len() == width && r.iter().all(|x| x.is_finite())));
        let masks = lookup_m.get_action_masks(&state, &mut si);
        let t = std::time::Instant::now();
        let actions = policy.react_deterministic_indexed(&o, &masks, &idx, &device);
        ms += t.elapsed().as_secs_f64() * 1e3;
        for &a in &actions {
            hist[a] += 1;
        }
        decisions += actions.len();
        let res = indococo_bot::env::step_env(&mut env, &state, &actions);
        let done = res.is_terminal || res.truncated;
        (state, o) = (res.state, res.obs);
        if done {
            let (s, oo, _) = env.reset();
            (state, o) = (s, oo);
            episodes += 1;
        }
    }
    let distinct = hist.iter().filter(|&&c| c > 0).count();
    let top = hist
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| **c)
        .map(|(a, c)| (a, *c))
        .unwrap();
    println!(
        "selftest {per_team}v{per_team}: model {} width {width}, {decisions} decisions over {episodes} episodes, \
         {distinct}/{n_actions} distinct actions (top {} x{}), {:.2} ms/inference batch -> OK",
        actor_path().display(),
        top.0,
        top.1,
        ms / 1200.0
    );
}

/// Width + wheel-obs parity vs the trainer's `obs::wheel_fraction` / `on_ground` column
/// (same `V2DefaultObs` the PPO run used). Does not change obs width.
fn v2_selfcheck(width: usize) {
    use rlgymppo_utils::rlgym::rocketsim::CarState;
    use rlgymppo_utils::rlgym::Obs as _;
    assert_eq!(
        [
            obs::wheel_fraction(0),
            obs::wheel_fraction(1),
            obs::wheel_fraction(2),
            obs::wheel_fraction(3),
            obs::wheel_fraction(4)
        ],
        [0.0, 0.25, 0.5, 1.0, 1.0]
    );
    if !obs::obs_wheels() {
        return;
    }
    assert!(
        width == obs::PRED_OBS_SIZE || width == obs::PRED_OBS_SIZE + indococo_bot::v2e::V2E_LEN,
        "V2b is a 270-wide pred-obs net (348 with the V2e columns); got {width}"
    );
    // Build one ego obs from a fixed car and check the on_ground column (index 1 in car_obs / flags after
    // invert? car_obs starts with ... look at obs.rs). We compare flags-derived value through the public helper.
    let mut grounded = CarState::default();
    grounded.set_contact_flags(true, [true; 4]);
    assert_eq!(obs::on_ground_value(&grounded, true), 1.0);
    let mut partial = CarState::default();
    partial.set_contact_flags(false, [true, true, false, false]);
    assert_eq!(obs::on_ground_value(&partial, false), 0.5);
    let mut air = CarState::default();
    air.set_contact_flags(false, [false; 4]);
    air.phys.pos.z = 200.0;
    assert_eq!(obs::on_ground_value(&air, false), 0.0);
    // The pack and the trainer share V2DefaultObs: a 270-wide build_obs on an empty SharedInfo must match width.
    let si = SharedInfo::default();
    assert_eq!(V2DefaultObs::default().get_obs_space(&si), width);
}

/// The connection errors RLBot produces when the match or server shuts down.
fn is_shutdown(err: &str) -> bool {
    err.contains("UnexpectedEof") || err.contains("connection to core closed") || err.contains("ConnectionReset")
}

#[path = "../rlbot_parity.rs"]
mod parity;

fn main() {
    let choice = parse_args();
    // SAFETY: before any thread or the OnceLock flags in obs_wheels / dash_macro are read.
    if choice.dash_macro {
        unsafe { std::env::set_var("RLGYMPPO_DASH_MACRO", "1") };
    } else {
        // Default is on; an explicit off must reach the trainer helpers that read the env.
        unsafe { std::env::set_var("RLGYMPPO_DASH_MACRO", "0") };
    }
    if choice.obs_wheels {
        unsafe { std::env::set_var("INDOCOCO_OBS_WHEELS", "1") };
    } else {
        unsafe { std::env::set_var("INDOCOCO_OBS_WHEELS", "0") };
    }
    if choice.chain_search {
        unsafe { std::env::set_var("INDOCOCO_CHAIN_SEARCH", "1") };
        indococo_bot::deploy_search::apply_default_gate();
    }
    let selftest_n = choice.selftest;
    let parity_s = choice.parity;
    let search_s = choice.search_selftest;
    assert!(CHOICE.set(choice).is_ok());
    if let Some(s) = search_s {
        parity::search_selftest(s);
        return;
    }
    if let Some(s) = parity_s {
        parity::run(s);
        return;
    }
    if let Some(n) = selftest_n {
        selftest(n);
        return;
    }
    init_meshes();
    let AgentEnvironment {
        server_addr,
        agent_id,
    } = AgentEnvironment::from_env();
    let agent_id = agent_id.unwrap_or_else(|| "indonesian_coconut/indococo-ppo".into());
    // Rocket League closing the match drops the connection: the rlbot crate's agent thread then panics with
    // "channel recv failed" and run_bot_agents returns a connection error. Treat that as a normal shutdown.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_default();
        if msg.contains("channel recv failed") {
            return;
        }
        default_hook(info);
    }));
    let connection = RLBotConnection::new(&server_addr).expect("connect to RLBot");
    let result = run_bot_agents::<Bot>(agent_id, false, false, connection);
    rlgymppo_rlbot::ctrl_log::flush();
    match result {
        Ok(()) => {}
        Err(e) if is_shutdown(&format!("{e:?}")) => eprintln!("indococo-rlbot: RLBot closed the connection; exiting"),
        Err(e) => {
            eprintln!("indococo-rlbot: run RLBot agent: {e:?}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        assert_width_matches, format_bytes, is_bpk, is_shutdown, list_actor_files, newest_actor, resolve_spec,
    };

    #[test]
    fn shutdown_errors_exit_cleanly() {
        // Gene's 2026-12-05 end-of-match error.
        assert!(is_shutdown(
            r#"PacketParseError(Connection(Custom { kind: UnexpectedEof, error: "connection to core closed" }))"#
        ));
        assert!(!is_shutdown("PacketParseError(InvalidFlatbuffer)"));
    }
    use std::fs;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn with_temp_weights<R>(f: impl FnOnce(&Path) -> R) -> R {
        let dir = std::env::temp_dir().join(format!(
            "indococo-rlbot-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let result = catch_unwind(AssertUnwindSafe(|| f(&dir)));
        let _ = fs::remove_dir_all(&dir);
        result.expect("temp-weights test panicked")
    }

    fn touch(path: &Path, offset_secs: u64) {
        let ts = 1_700_000_000 + offset_secs;
        let ok = std::process::Command::new("touch")
            .args(["-d", &format!("@{ts}")])
            .arg(path)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        assert!(ok, "touch {}", path.display());
    }

    #[test]
    fn format_bytes_groups_thousands() {
        assert_eq!(format_bytes(0), "0");
        assert_eq!(format_bytes(31966568), "31,966,568");
    }

    #[test]
    fn is_bpk_is_case_insensitive() {
        assert!(is_bpk(Path::new("v2d_74841M.bpk")));
        assert!(is_bpk(Path::new("V2D.BPK")));
        assert!(!is_bpk(Path::new("actor.pt")));
        assert!(!is_bpk(Path::new("actor")));
    }

    #[test]
    fn newest_actor_prefers_bare_bpk_with_newer_mtime() {
        with_temp_weights(|weights| {
            fs::create_dir(weights.join("v2b")).unwrap();
            let nested = weights.join("v2b").join("actor.bpk");
            let bare = weights.join("v2d_74841M.bpk");
            fs::write(&nested, b"nested").unwrap();
            fs::write(&bare, b"bare").unwrap();
            touch(&nested, 10);
            touch(&bare, 20);
            assert_eq!(newest_actor(weights).unwrap(), bare);
            assert_eq!(list_actor_files(weights).len(), 2);
        });
    }

    #[test]
    fn newest_actor_uses_folder_layout_when_it_is_newer() {
        with_temp_weights(|weights| {
            fs::create_dir(weights.join("v2b")).unwrap();
            let nested = weights.join("v2b").join("actor.bpk");
            let bare = weights.join("older.bpk");
            fs::write(&nested, b"nested").unwrap();
            fs::write(&bare, b"bare").unwrap();
            touch(&bare, 10);
            touch(&nested, 20);
            assert_eq!(newest_actor(weights).unwrap(), nested);
        });
    }

    #[test]
    fn newest_actor_errors_loudly_when_empty() {
        with_temp_weights(|weights| {
            let err = newest_actor(weights).unwrap_err();
            assert!(err.contains("no .bpk"), "{err}");
            assert!(err.contains("v2d_74841M.bpk"), "{err}");
            let missing = weights.join("missing");
            let err = newest_actor(&missing).unwrap_err();
            assert!(err.contains("is missing"), "{err}");
        });
    }

    #[test]
    fn resolve_spec_accepts_name_dir_and_file() {
        with_temp_weights(|weights| {
            fs::create_dir(weights.join("v2b")).unwrap();
            fs::write(weights.join("v2b").join("actor.bpk"), b"x").unwrap();
            let bare = weights.join("v2d_74841M.bpk");
            fs::write(&bare, b"y").unwrap();
            assert_eq!(
                resolve_spec("v2b", weights),
                weights.join("v2b").join("actor.bpk")
            );
            assert_eq!(resolve_spec(bare.to_str().unwrap(), weights), bare);
            let ckpt = weights.join("v2b");
            assert_eq!(
                resolve_spec(ckpt.to_str().unwrap(), weights),
                ckpt.join("actor.bpk")
            );
        });
    }

    #[test]
    fn width_mismatch_is_a_hard_error() {
        let err = catch_unwind(|| {
            assert_width_matches(Path::new("weights/wrong.bpk"), 106, 270);
        })
        .expect_err("must panic");
        let msg = err
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap();
        assert!(msg.contains("refused to load"), "{msg}");
        assert!(msg.contains("not a silent fallback"), "{msg}");
        assert!(msg.contains("106"), "{msg}");
        assert!(msg.contains("270"), "{msg}");
    }

    #[test]
    fn resolve_spec_does_not_need_the_file_to_exist_for_a_name() {
        let weights = PathBuf::from("/tmp/weights-does-not-need-to-exist");
        assert_eq!(
            resolve_spec("V2B", &weights),
            weights.join("v2b").join("actor.bpk")
        );
    }
}
