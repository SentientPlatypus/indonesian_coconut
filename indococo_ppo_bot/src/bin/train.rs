#![recursion_limit = "256"]
//! indococo 1v1 trainer.
//!
//! ```text
//! indococo-train train  <train.toml>                  # train (resumes from checkpoints)
//! indococo-train import <1v1.pt> <checkpoints_dir>    # warm start from the Python policy
//! indococo-train export <checkpoint_dir> <out.safetensors>
//! indococo-train record <reward.toml> <out.jsonl> <steps> [checkpoint_dir]
//! indococo-train rates  <setters.toml> <candidate_ckpt> <opponent_ckpt|self> <steps> [threads]
//! indococo-train curr <level> <episodes> <policy> [threads] [data_prefix] [noise]   # FR5 BC tools
//! indococo-train snapshots <setters.toml> <ckpt> <steps> <threads> <out.f32>  # FR7 replay states
//! indococo-train normal-obs <ckpt> <setters.toml> <steps> <threads> <out.f32>
//! indococo-train galactus-h2h <ckpt> <galactus_dir> <games> [threads] [dump.jsonl]  # Rust Galactus parity
//! indococo-train megabyte-obs <megabyte_dir> <states.jsonl>    # Dump Megabyte obs for validation
//! indococo-train megabyte-h2h <ckpt> <megabyte_dir> <games> [threads]  # Rust Megabyte h2h
//! indococo-train megabyte-logits <megabyte_dir> <obs.jsonl>    # Rust Megabyte logits for parity check
//! indococo-train ripple-h2h <ckpt> <ripple_dir> <games> [threads]  # Rust Ripple h2h (CPU)
//! indococo-train ripple-dump <ripple_dir> <steps> <out.jsonl>  # Dump Ripple tensors for Python parity
//! indococo-train nexto-h2h <ckpt> <nexto_dir> <games> [threads] [dump.jsonl]  # Nexto (TorchScript), team size from INDOCOCO_TEAM_SIZE
//! indococo-train necto-h2h <ckpt> <necto_dir> <games> [threads] [dump.jsonl]  # Necto (TorchScript), same
//! indococo-train learn-replay <train.toml> <ckpt_dir> <memory_dump> <out_dir> [seed]
//! indococo-train reinit-critic <src_ckpt> <dst_dir> <l1,l2,l3,l4> <seed>  # fresh critic, copy actor+stats
//! indococo-train nf-bench <nexto_dir> <team_size 2|3> <rows> <iters> <replicas> <intra_threads> <chunk_rows> <parallel_callers>
//! H2H_REWARD_CONFIG=<reward toml> selects the role params.
//! INDOCOCO_OBS_TEAM=1 indococo-train widen-team <1v1_ckpt> <dst_ckpt>  # TM1 warm start (actor+critic)
//! INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 indococo-train widen-pred <235_ckpt> <dst_ckpt>  # TM3 warm start
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use burn::prelude::*;
use burn::tensor::Device;
use burn_store::{BurnToPyTorchAdapter, ModuleSnapshot, PytorchStore, SafetensorsStore};
use indococo_bot::LAYERS;
use indococo_bot::action::N_ACTIONS;
use indococo_bot::env::{BotEnv, create_env, create_env_sized};
use indococo_bot::events::StepEvents;
use indococo_bot::obs::{base_obs_size, obs_size};
use indococo_bot::resets;
use indococo_bot::rewards::RewardConfig;
use indococo_bot::rewards::StepReward;
use indococo_bot::rewards::flip_reset_use::{FlipResetUse, FlipResetUseParams};
use indococo_bot::setters::{WeightedSetter, default_mix};
use indococo_bot::state::StateView;
use rand::rngs::SmallRng;
use rand::{Rng, RngExt, SeedableRng};
use rlgymppo::rlgym::GameState;
use rlgymppo::rlgym::rocketsim::init_from_default;
use rlgymppo::{
    Actic, ComputePrecision, DecayShape, ExternalOpponent, FixedOpponent, LearnerConfig, LrSchedule, MaskUpload, Net,
    PpoLearnerConfig, SelfPlayConfig, SkillTrackerConfig, TrainPrecision, default_adamw_optimizer,
};
use serde::{Deserialize, Serialize};

#[path = "../bc_cli.rs"]
mod bc_cli;
#[cfg(feature = "ripple")]
#[path = "../v2_dagger.rs"]
mod v2_dagger;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainConfig {
    reward_config: PathBuf,
    checkpoints: PathBuf,
    backend: String,
    threads: usize,
    pools: usize,
    games: usize,
    timesteps_per_iteration: usize,
    mini_batch_size: usize,
    epochs: usize,
    policy_lr: f32,
    critic_lr: f32,
    entropy: f32,
    gamma: f32,
    lambda: f32,
    policy_bf16: bool,
    critic_bf16: bool,
    save_every: u64,
    keep_checkpoints: usize,
    iterations: u64,
    self_play_old_versions: bool,
    skill_tracker: bool,
    /// Critic-only warm-up: until the run has this many cumulative steps, the
    /// policy learning rate is 0, so AdamW leaves the actor unchanged and only
    /// the critic learns. Use after `import`, whose critic is untrained.
    #[serde(default)]
    critic_warmup_steps: u64,
    /// V2 chain dashing: the ts8 dash macro (`rlgymppo::dash_macro`, sets `RLGYMPPO_DASH_MACRO=1`). Default off.
    #[serde(default)]
    dash_macro: bool,
    /// V2 wheel-contact obs in the on_ground column (`indococo_bot::obs::obs_wheels`, sets `INDOCOCO_OBS_WHEELS=1`).
    #[serde(default)]
    obs_wheels: bool,
    /// Learning-rate schedule for policy and critic (default: constant).
    #[serde(default)]
    lr_schedule: LrScheduleConfig,
    /// Frozen opponents mixed into self-play.
    #[serde(default)]
    opponents: OpponentsConfig,
    /// Weighted reset mix, see `indococo_bot::setters`.
    #[serde(default = "default_mix")]
    state_setters: Vec<WeightedSetter>,
    /// Gather rollout N+1 with the pre-update policy while rollout N is
    /// trained (one iteration of policy lag; KWI-31 A/B passed). Default on.
    /// `async_collect = false` or `INDOCOCO_ASYNC_COLLECT=0` keeps the
    /// sequential loop.
    #[serde(default = "default_async_collect")]
    async_collect: bool,
    /// Where Galactus and Megabyte run. `default` is the historical
    /// placement (both on CUDA, the calling thread's stream). `cuda` is
    /// that placement plus a side stream and TF32 off for their forward.
    /// `cpu` forces both onto the CPU.
    #[serde(default)]
    league_bots_device: LeagueBotsDevice,
    /// High-priority CUDA stream for collection when `async_collect` is on.
    /// Default false keeps today's low-priority pool stream.
    #[serde(default)]
    collect_stream_priority: bool,
    /// Process-global LibTorch intra-op threads. 0 = do not call set_num_threads.
    #[serde(default)]
    nf_intra_threads: usize,
    /// Action-mask upload path. Default `"i64"` is today's conversion to the
    /// device int dtype. `"u8"` uploads bytes and casts on the GPU. `"auto"`
    /// skips the upload when every mask is 1, otherwise uses `"u8"`.
    #[serde(default)]
    mask_upload: MaskUpload,
    /// Reusable pinned host f16 buffer for the resident state upload.
    /// Default false keeps today's pageable path. Gated behind a measured split.
    #[serde(default)]
    pinned_upload: bool,
    /// Hidden widths of the critic. Absent / None uses [`LAYERS`] (same as the actor).
    #[serde(default)]
    critic_layers: Option<Vec<usize>>,
    /// ST35: prioritized fictitious self-play over the league (replaces the
    /// static `[opponents]` weights for every rollout pick). See
    /// `indococo_bot::pfsp`.
    #[serde(default)]
    pfsp: Option<indococo_bot::pfsp::PfspConfig>,
    /// TM1 team training (2v2 / 3v3): mode mix and obs slot shuffle.
    #[serde(default)]
    team: Option<TeamTrainConfig>,
    /// TM12 critic-only extra inputs (default empty = off).
    #[serde(default)]
    critic: CriticTrainConfig,
    /// V2i search distillation (src/distill.rs; absent or enabled = false = off).
    #[serde(default)]
    distill: Option<indococo_bot::distill::DistillCfg>,
    /// V2k-e rev 8 Titan re-press term (src/repress.rs; absent or enabled = false = off).
    #[serde(default)]
    repress: Option<indococo_bot::repress::RepressCfg>,
}

/// `[critic]` of the train config (TM12). Default empty = off.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct CriticTrainConfig {
    extra_inputs: Vec<String>,
}

fn default_async_collect() -> bool {
    true
}

/// `INDOCOCO_ASYNC_COLLECT` wins over the toml: `0`/`false`/`off` forces the
/// sequential loop, `1`/`true`/`on` forces the overlap, unset or anything else
/// keeps the toml value.
// shortcut: no warning on an unparsable value; upgrade if a launcher typo ever matters.
fn async_collect_override(env: Option<&str>, cfg: bool) -> bool {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off") => false,
        Some("1" | "true" | "on") => true,
        _ => cfg,
    }
}

/// `[team]` of the train config.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct TeamTrainConfig {
    /// Share of collected EXPERIENCE per cars-per-team, e.g.
    /// `{ "1" = 0.25, "2" = 0.40, "3" = 0.35 }` (arenas are split by
    /// share / cars, see `env::set_mode_mix`). Empty = INDOCOCO_TEAM_SIZE for
    /// every arena. Needs the team-ext obs (INDOCOCO_OBS_TEAM=1) when it
    /// mixes sizes.
    mode_mix: BTreeMap<String, f64>,
    /// Per-episode random slot order within allies and opponents.
    obs_shuffle: bool,
}

impl Default for TeamTrainConfig {
    fn default() -> Self {
        Self {
            mode_mix: BTreeMap::new(),
            obs_shuffle: true,
        }
    }
}

/// Device for the Galactus and Megabyte forwards.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum LeagueBotsDevice {
    #[default]
    Default,
    Cpu,
    Cuda,
}

/// `[lr_schedule]`: constant, or flat until `hold_steps` cumulative steps and
/// then a linear or cosine decay to `min_scale` x the base rates over
/// `decay_steps`. Steps include the critic warm-up.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum LrScheduleConfig {
    #[default]
    Constant,
    Linear {
        hold_steps: u64,
        decay_steps: u64,
        min_scale: f32,
    },
    Cosine {
        hold_steps: u64,
        decay_steps: u64,
        min_scale: f32,
    },
}

impl LrScheduleConfig {
    /// The framework schedule counts PPO updates: one per iteration.
    fn schedule(self, timesteps_per_iteration: u64) -> LrSchedule {
        let (hold_steps, decay_steps, min_scale, shape) = match self {
            Self::Constant => return LrSchedule::Constant,
            Self::Linear {
                hold_steps,
                decay_steps,
                min_scale,
            } => (hold_steps, decay_steps, min_scale, DecayShape::Linear),
            Self::Cosine {
                hold_steps,
                decay_steps,
                min_scale,
            } => (hold_steps, decay_steps, min_scale, DecayShape::Cosine),
        };
        LrSchedule::HoldThenDecay {
            hold_iterations: hold_steps / timesteps_per_iteration,
            decay_iterations: decay_steps.div_ceil(timesteps_per_iteration),
            min_scale,
            shape,
        }
    }
}

/// `[opponents]`: with probability `chance` an iteration is played against
/// a frozen opponent instead of the current policy (on a random side). The
/// opponent is drawn by weight from the saved past versions (as one group,
/// only with `self_play_old_versions`) and the `[[opponents.fixed]]`
/// checkpoints, e.g. the imported `1v1.pt` and kept-best checkpoints.
#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct OpponentsConfig {
    chance: f32,
    past_versions_weight: f32,
    fixed: Vec<FixedOpponentConfig>,
    /// `[[opponents.external]]`: frozen foreign bots ported to Rust
    /// (`kind = "galactus"`, `path` = dir with galactus_weights.{json,bin}).
    external: Vec<ExternalOpponentConfig>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExternalOpponentConfig {
    name: String,
    kind: String,
    path: PathBuf,
    weight: f32,
    /// Nexto / Necto only: share of episodes in which the bot samples
    /// (beta 0.5) instead of playing greedily. Default 0.
    #[serde(default)]
    stochastic: f32,
    /// Nexto / Necto only: play the scripted speedflip kickoff (same as
    /// the eval harness). Default false so existing rollouts stay identical.
    #[serde(default)]
    kickoff_script: bool,
    /// Nexto / Necto: copies of the TorchScript module. Default 1 (today).
    #[serde(default = "default_nf_replicas")]
    replicas: usize,
    /// Nexto / Necto: infer chunk size. 0 = off (today).
    #[serde(default)]
    chunk_rows: usize,
}

fn default_nf_replicas() -> usize {
    1
}

/// `RIPPLE_WEIGHT` overrides a toml `kind = "ripple"` entry. A positive value
/// with no entry adds one at `RIPPLE_DIR` (or the v1.1 default). Zero removes it.
fn ripple_external_specs(cfg: &OpponentsConfig) -> Vec<ExternalOpponentConfig> {
    let env_weight = indococo_bot::ripple::ripple_weight_override();
    let mut found = false;
    let mut specs = Vec::with_capacity(cfg.external.len());
    for o in &cfg.external {
        if o.kind != "ripple" {
            specs.push(o.clone());
            continue;
        }
        found = true;
        if let Some(weight) = indococo_bot::ripple::merged_ripple_weight(Some(o.weight), env_weight)
        {
            let mut spec = o.clone();
            spec.weight = weight;
            specs.push(spec);
        }
    }
    if !found {
        if let Some(weight) = indococo_bot::ripple::merged_ripple_weight(None, env_weight) {
            let path = std::env::var("RIPPLE_DIR")
                .unwrap_or_else(|_| "/home/ubuntu/eval_bots/ripple/bots/v1.1".to_string());
            specs.push(ExternalOpponentConfig {
                name: "ripple".into(),
                kind: "ripple".into(),
                path: PathBuf::from(path),
                weight,
                stochastic: 0.0,
                kickoff_script: false,
                replicas: 1,
                chunk_rows: 0,
            });
        }
    }
    specs
}

/// Loads the external opponents. `league` selects the Galactus and
/// Megabyte device. Ripple keeps its own `RIPPLE_DEVICE` selection.
fn load_external_opponents(
    cfg: &OpponentsConfig,
    dev: &Device,
    league: LeagueBotsDevice,
) -> Vec<ExternalOpponent> {
    ripple_external_specs(cfg)
        .iter()
        .map(|o| {
            let policy: std::sync::Arc<dyn rlgymppo::ExternalPolicy> = match o.kind.as_str() {
                "galactus" => {
                    let gdev = league_galactus_device(league, dev);
                    let mut policy = indococo_bot::galactus::GalactusPolicy::load(&o.path, &gdev)
                        .unwrap_or_else(|e| panic!("opponent {}: {e}", o.name));
                    policy.side_stream = league == LeagueBotsDevice::Cuda;
                    std::sync::Arc::new(policy)
                }
                "megabyte" => {
                    let tch_dev = match league {
                        LeagueBotsDevice::Cpu => tch::Device::Cpu,
                        LeagueBotsDevice::Default | LeagueBotsDevice::Cuda => tch::Device::Cuda(0),
                    };
                    let mut policy = indococo_bot::megabyte::MegabytePolicy::load(&o.path, tch_dev)
                        .unwrap_or_else(|e| panic!("opponent {}: {e}", o.name));
                    policy.side_stream = league == LeagueBotsDevice::Cuda;
                    std::sync::Arc::new(policy)
                }
                "ripple" => std::sync::Arc::new(
                    indococo_bot::ripple::RipplePolicy::load(&o.path)
                        .unwrap_or_else(|e| panic!("opponent {}: {e}", o.name)),
                ),
                // TM4: Nexto / Necto (TorchScript on LibTorch, path = bot dir).
                k @ ("nexto" | "necto") => {
                    let kind = indococo_bot::nectofam::Kind::parse(k).expect("kind");
                    let tch_dev = match league {
                        LeagueBotsDevice::Cpu => tch::Device::Cpu,
                        LeagueBotsDevice::Default | LeagueBotsDevice::Cuda => indococo_bot::nectofam::NfModel::default_device(),
                    };
                    let policy = indococo_bot::nectofam::NfPolicy::load_with(
                        kind,
                        &o.path,
                        tch_dev,
                        o.stochastic,
                        o.replicas.max(1),
                        o.chunk_rows,
                    )
                        .unwrap_or_else(|e| panic!("opponent {}: {e}", o.name))
                        .with_kickoff_script(o.kickoff_script);
                    println!(
                        "LEAGUE {} ({k}): delay {}, stochastic {}, kickoff_script {}, device {:?}, replicas {}, chunk_rows {}",
                        o.name,
                        policy.model.kind.delay(),
                        policy.stochastic,
                        policy.kickoff_script,
                        tch_dev,
                        o.replicas.max(1),
                        o.chunk_rows
                    );
                    std::sync::Arc::new(policy)
                }
                other => panic!("opponent {}: unknown external kind {other:?}", o.name),
            };
            ExternalOpponent { name: o.name.clone(), policy, weight: o.weight }
        })
        .collect()
}

impl Default for OpponentsConfig {
    fn default() -> Self {
        Self {
            chance: 0.15,
            past_versions_weight: 1.0,
            fixed: Vec::new(),
            external: Vec::new(),
        }
    }
}

/// A frozen checkpoint directory (`actor.bpk`) in the training pool.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FixedOpponentConfig {
    name: String,
    checkpoint: PathBuf,
    weight: f32,
}

/// Loads the fixed opponents' actors onto `dev` (the critic is unused).
fn load_fixed_opponents(cfg: &OpponentsConfig, dev: &Device) -> Vec<FixedOpponent> {
    cfg.fixed
        .iter()
        .map(|o| {
            let mut model = new_model(dev);
            let path = o.checkpoint.join("actor.bpk");
            model.actor = load_net_any(&path, NetKind::Actor, dev)
                .unwrap_or_else(|e| panic!("opponent {}: {}: {e}", o.name, path.display()));
            FixedOpponent {
                name: o.name.clone(),
                model,
                weight: o.weight,
            }
        })
        .collect()
}

/// One learner run: the policy learning rate and how many iterations to run (`None` = until stopped).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Phase {
    policy_lr: f32,
    iterations: Option<u64>,
}

/// Splits training into an optional critic-only warm-up and the main PPO phase,
/// given the cumulative steps already in the checkpoint being resumed.
fn plan_phases(cfg: &TrainConfig, done_steps: u64) -> Vec<Phase> {
    let main = Phase {
        policy_lr: cfg.policy_lr,
        iterations: (cfg.iterations > 0).then_some(cfg.iterations),
    };
    if done_steps >= cfg.critic_warmup_steps {
        return vec![main];
    }
    let ts = cfg.timesteps_per_iteration as u64;
    let warmup = Phase {
        policy_lr: 0.0,
        iterations: Some((cfg.critic_warmup_steps - done_steps).div_ceil(ts)),
    };
    vec![warmup, main]
}

/// `cumulative_timesteps` of the newest (highest-numbered) checkpoint, or 0.
fn checkpoint_steps(dir: &Path) -> u64 {
    let newest = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            e.file_name()
                .to_str()?
                .parse::<u64>()
                .ok()
                .map(|n| (n, e.path()))
        })
        .max_by_key(|(n, _)| *n);
    newest
        .and_then(|(_, p)| std::fs::read_to_string(p.join("stats.toml")).ok())
        .and_then(|t| t.parse::<toml::Table>().ok())
        .and_then(|t| t.get("cumulative_timesteps")?.as_integer())
        .map_or(0, |n| n as u64)
}

fn precision(bf16: bool) -> ComputePrecision {
    if bf16 {
        ComputePrecision::Bf16
    } else {
        ComputePrecision::F32
    }
}

#[allow(deprecated)]
fn league_galactus_device(league: LeagueBotsDevice, learner: &Device) -> Device {
    match league {
        LeagueBotsDevice::Cpu => Device::libtorch(),
        LeagueBotsDevice::Default | LeagueBotsDevice::Cuda => learner.clone(),
    }
}

fn device(backend: &str) -> Device {
    match backend {
        #[cfg(feature = "torch")]
        #[allow(deprecated)]
        "torch" => Device::libtorch_cuda(0),
        // CPU LibTorch: used by the frozen-copy smoke so it can run while TM10
        // holds the GPU. Production train templates stay on backend = "torch".
        #[cfg(feature = "torch")]
        #[allow(deprecated)]
        "torch_cpu" => Device::libtorch(),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        other => panic!("backend {other:?} is not compiled in"),
    }
}

fn read_rewards(path: &Path) -> RewardConfig {
    RewardConfig::from_file(path).unwrap_or_else(|e| panic!("reward config: {e}"))
}

fn learner_config(
    cfg: &TrainConfig,
    phase: Phase,
    device: Device,
    fixed_opponents: Vec<FixedOpponent>,
    external_opponents: Vec<ExternalOpponent>,
) -> LearnerConfig {
    let ts = cfg.timesteps_per_iteration;
    LearnerConfig {
        render: false,
        num_pools: cfg.pools,
        num_threads_per_pool: cfg.threads / cfg.pools,
        num_games_per_pool: cfg.games / cfg.pools,
        timesteps_per_save: cfg.save_every,
        checkpoints_limit: Some(cfg.keep_checkpoints),
        checkpoints_folder: cfg.checkpoints.clone(),
        num_additional_iterations: phase.iterations,
        metrics_jsonl: std::env::var("INDOCOCO_METRICS").ok().map(PathBuf::from),
        ppo: PpoLearnerConfig {
            timesteps_per_iteration: ts,
            batch_size: ts,
            mini_batch_size: cfg.mini_batch_size,
            gpu_timestep_buffer_size: ts,
            truncation_value_batch_size: ts,
            epochs: cfg.epochs,
            learning_rate: phase.policy_lr,
            critic_learning_rate: Some(cfg.critic_lr),
            lr_schedule: cfg.lr_schedule.schedule(ts as u64),
            entropy_scale: cfg.entropy,
            normalize_entropy: false,
            standardize_returns: true,
            gamma: cfg.gamma,
            lambda: cfg.lambda,
            precision: TrainPrecision {
                policy: precision(cfg.policy_bf16),
                critic: precision(cfg.critic_bf16),
            },
            mask_upload: cfg.mask_upload,
            pinned_upload: cfg.pinned_upload,
            ..Default::default()
        },
        self_play: SelfPlayConfig {
            save_policy_versions: true,
            ts_per_version: 250_000_000,
            max_old_versions: 10,
            max_saved_versions: Some(20),
            train_against_old_versions: cfg.self_play_old_versions,
            train_against_old_chance: cfg.opponents.chance,
            past_versions_weight: cfg.opponents.past_versions_weight,
            fixed_opponents,
            external_opponents,
        },
        skill_tracker: SkillTrackerConfig {
            enabled: cfg.skill_tracker,
            num_arenas: 12,
            update_interval: 20,
            async_eval: false,
            ..Default::default()
        },
        // The Python DiscreteFF has no input normalization or shared head.
        norm: rlgymppo::NormSelection::None,
        shared_head_layer_sizes: vec![],
        policy_layer_sizes: LAYERS.to_vec(),
        critic_layer_sizes: critic_layer_sizes(cfg),
        render_device: device.clone(),
        device: device.autodiff(),
        skill_tracker_device: None,
        async_collect: cfg.async_collect,
        critic_extra_width: indococo_bot::critic_extras::width(),
        ..Default::default()
    }
}

/// ST35: validates `[pfsp]` against the loaded league and registers the
/// per-rollout opponent-mix hook. Without `[pfsp]` (or `enabled = false`)
/// PFSP stays off and the static weights apply, as before.
fn install_pfsp(cfg: &TrainConfig, fixed: &[FixedOpponent], external: &[ExternalOpponent]) {
    let Some(p) = cfg.pfsp.clone() else { return };
    if p.enabled {
        let names: Vec<&str> = fixed
            .iter()
            .map(|o| o.name.as_str())
            .chain(external.iter().map(|o| o.name.as_str()))
            .collect();
        p.validate(&names).unwrap_or_else(|e| panic!("[pfsp]: {e}"));
        if !cfg.self_play_old_versions && p.past_share > 0.0 {
            println!("PFSP: self_play_old_versions is off, past_share goes to self-play");
        }
        println!(
            "PFSP on: self {:.2}, past {:.2}, league {:.2} over {names:?}; floor {:.3} of league, clamp {:?} of all, pinned {:?}, ema {} games, smooth {}",
            p.self_share, p.past_share, p.league_share(), p.floor, p.clamp, p.pinned, p.ema_games, p.smooth
        );
    }
    indococo_bot::pfsp::install(p);
    rlgymppo::set_opponent_mix_hook(pfsp_mix_hook);
}

fn pfsp_mix_hook(names: &[&str], num_versions: usize) -> Option<rlgymppo::OpponentMix> {
    indococo_bot::pfsp::pick_mix(names, num_versions).map(|m| rlgymppo::OpponentMix {
        chance: m.chance as f32,
        past_weight: m.past as f32,
        weights: m.league.iter().map(|&w| w as f32).collect(),
    })
}

fn train(config: &Path) {
    let text = std::fs::read_to_string(config).expect("read train config");
    let cfg: TrainConfig = toml::from_str(&text).expect("parse train config");
    train_cfg(cfg);
}

fn print_tf32_status() {
    #[cfg(feature = "torch")]
    {
        let cublas = indococo_bot::tf32_cublas();
        let cudnn = indococo_bot::tf32_cudnn();
        let override_flag = std::env::var("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE").ok();
        println!(
            "TF32 cublas={cublas} cudnn={cudnn} TORCH_ALLOW_TF32_CUBLAS_OVERRIDE={override_flag:?}"
        );
        if cublas == 0 && override_flag.as_deref() == Some("1") {
            eprintln!(
                "WARNING: TF32 cublas is OFF despite TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1; not changing it"
            );
        }
    }
}

fn train_cfg(mut cfg: TrainConfig) {
    for (on, var) in [(cfg.dash_macro, "RLGYMPPO_DASH_MACRO"), (cfg.obs_wheels, "INDOCOCO_OBS_WHEELS")] {
        if on {
            // SAFETY: before the collector threads start; both flags are read once (OnceLock) after this.
            unsafe { std::env::set_var(var, "1") };
        }
    }
    println!(
        "v2 chain dash: dash_macro={} obs_wheels={}",
        rlgymppo::dash_macro::enabled(),
        indococo_bot::obs::obs_wheels()
    );
    cfg.async_collect =
        async_collect_override(std::env::var("INDOCOCO_ASYNC_COLLECT").ok().as_deref(), cfg.async_collect);
    println!("async_collect={} (collect N+1 overlaps PPO on N)", cfg.async_collect);
    print_tf32_status();
    if cfg.nf_intra_threads > 0 {
        tch::set_num_threads(cfg.nf_intra_threads as i32);
        println!(
            "nf_intra_threads={} tch::get_num_threads()={}",
            cfg.nf_intra_threads,
            tch::get_num_threads()
        );
    }
    if cfg.async_collect && cfg.collect_stream_priority {
        rlgymppo::set_collect_stream_hook(indococo_bot::install_league_collect_stream_high);
    } else if cfg.async_collect {
        rlgymppo::set_collect_stream_hook(indococo_bot::install_league_collect_stream);
    } else {
        rlgymppo::clear_collect_stream_hook();
    }
    // ST33: setters may condition on the rollout's opponent (opp_weights).
    rlgymppo::set_opponent_pick_hook(indococo_bot::setters::set_current_opponent);
    let rewards = read_rewards(&cfg.reward_config);
    let role_params = rewards.team.roles.clone().unwrap_or_default();
    indococo_bot::critic_extras::install(&cfg.critic.extra_inputs, role_params);
    init_from_default(true).expect("load collision meshes");
    let dev = device(&cfg.backend);
    let fixed = load_fixed_opponents(&cfg.opponents, &dev);
    let external = load_external_opponents(&cfg.opponents, &dev, cfg.league_bots_device);
    install_pfsp(&cfg, &fixed, &external);
    // TM1: rewards read the learner step (team-spirit schedule).
    indococo_bot::team::set_step_source(rlgymppo::cumulative_steps);
    // KWI-48: hooks for RLGYMPPO_SIM_BACKEND=rocketgpu_cuda_fullgpu (unused on every other backend)
    let _ = rlgymppo::FULLGPU_HOOKS.set(rlgymppo::FullGpuHooks { pack: indococo_bot::kwi48::pack, shuffle: indococo_bot::obs::obs_shuffle });
    if let Some(t) = &cfg.team {
        indococo_bot::obs::set_obs_shuffle(t.obs_shuffle && indococo_bot::obs::obs_team());
        if !t.mode_mix.is_empty() {
            let mix: Vec<(usize, f64)> = t
                .mode_mix
                .iter()
                .map(|(k, &p)| (k.parse().unwrap_or_else(|_| panic!("[team] mode_mix key {k:?}")), p))
                .filter(|&(_, p)| p > 0.0)
                .collect();
            let sizes: std::collections::BTreeSet<usize> = mix.iter().map(|m| m.0).collect();
            assert!(
                sizes.len() <= 1 || indococo_bot::obs::obs_team(),
                "[team] mode_mix mixes team sizes: needs INDOCOCO_OBS_TEAM=1 (fixed-width obs)"
            );
            indococo_bot::env::set_mode_mix(&mix);
            println!("TEAM mode_mix (experience share) {mix:?}, obs_team {}, obs_pred {}, obs width {}, shuffle {}", indococo_bot::obs::obs_team(), indococo_bot::obs::obs_pred(), obs_size(), indococo_bot::obs::obs_shuffle());
        } else {
            println!("TEAM team_size {}, obs_team {}, shuffle {}", indococo_bot::obs::team_size(), indococo_bot::obs::obs_team(), indococo_bot::obs::obs_shuffle());
        }
    }
    // V2k-e rev 8: the re-press hub before the V2i teachers, so their first landing labels reach its planner line
    if let Some(r) = cfg.repress.clone().filter(|r| r.enabled) {
        assert!(!rlgymppo_utils::kwi48_dump::fullgpu(), "[repress] needs CPU obs (not the KWI-48 full-GPU backend)");
        let hub = indococo_bot::repress::install(r, checkpoint_steps(&cfg.checkpoints)).unwrap_or_else(|e| panic!("[repress] {e}"));
        println!("REPRESS on: {:?}; {} Titan rows, fade {:.3}", hub.cfg, hub.titan_rows(), hub.fade_now());
        rlgymppo::set_distill::install(hub);
    }
    if let Some(d) = cfg.distill.clone().filter(|d| d.enabled) {
        distill_teachers(d, &cfg.checkpoints);
    }
    for phase in plan_phases(&cfg, checkpoint_steps(&cfg.checkpoints)) {
        println!(
            "PHASE policy_lr={} iterations={:?}",
            phase.policy_lr, phase.iterations
        );
        let (rewards, setters) = (rewards.clone(), cfg.state_setters.clone());
        let mut learner = learner_config(&cfg, phase, dev.clone(), fixed.clone(), external.clone()).init(
            move |id| indococo_bot::env::create_env_for_game(&rewards, &setters, id),
            default_adamw_optimizer(),
        );
        learner.load();
        learner.learn();
    }
    if indococo_bot::obs::obs_pred() {
        let (n, r, ns) = indococo_bot::obs::pred_stats();
        println!(
            "PRED_STATS updates {n} rebuilds {r} ({:.2}%) mean {:.1} us/update",
            100.0 * r as f64 / n.max(1) as f64,
            ns as f64 / 1e3 / n.max(1) as f64
        );
    }
}

/// Fixed probe input used to compare logits across PyTorch and Burn.
fn probe_input() -> Vec<f32> {
    (0..obs_size())
        .map(|i| ((i as f32) * 0.37).sin() * 0.8)
        .collect()
}

fn critic_layer_sizes(cfg: &TrainConfig) -> Vec<usize> {
    cfg.critic_layers.clone().unwrap_or_else(|| LAYERS.to_vec())
}

fn new_model(dev: &Device) -> Actic {
    model_with_input(obs_size(), dev)
}

fn model_with_input(input: usize, dev: &Device) -> Actic {
    model_with_critic_layers(input, dev, &LAYERS)
}

fn model_with_critic_layers(input: usize, dev: &Device, critic_layers: &[usize]) -> Actic {
    Actic::new(
        input,
        N_ACTIONS,
        LAYERS.to_vec(),
        critic_layers.to_vec(),
        &[],
        dev,
        None,
    )
}

/// Copy `actor.bpk` and `stats.toml` from `src`, write a freshly initialized
/// critic of `layers` (burn default Kaiming init, `device.seed(seed)`), and
/// write no optimizer files. Matches how launchers seed `$X/checkpoints/$INIT`.
fn reinit_critic(src: &Path, dst: &Path, layers_spec: &str, seed: u64) {
    let layers: Vec<usize> = layers_spec
        .split(',')
        .map(|s| s.trim().parse().expect("critic layer size"))
        .collect();
    assert!(
        !layers.is_empty(),
        "reinit-critic needs at least one hidden width, got {layers_spec:?}"
    );
    assert!(
        src.join("actor.bpk").is_file(),
        "reinit-critic src must contain actor.bpk: {}",
        src.display()
    );
    assert!(
        src.join("stats.toml").is_file(),
        "reinit-critic src must contain stats.toml: {}",
        src.display()
    );
    std::fs::create_dir_all(dst).unwrap_or_else(|e| {
        panic!("reinit-critic cannot create {}: {e}", dst.display())
    });
    copy_file_unless_same(&src.join("actor.bpk"), &dst.join("actor.bpk"));
    copy_file_unless_same(&src.join("stats.toml"), &dst.join("stats.toml"));
    let dev = Device::flex();
    // Seed immediately before critic init so the seed uniquely determines
    // the new critic (actor init would otherwise consume RNG from the device).
    dev.seed(seed);
    let extra = indococo_bot::critic_extras::width();
    let critic_in = obs_size() + extra;
    let critic = Net::new(critic_in, 1, layers.clone(), &dev, None, true);
    let params = critic.num_params();
    critic
        .save_file(dst.join("critic.bpk"))
        .unwrap_or_else(|e| panic!("reinit-critic save critic.bpk: {e}"));
    println!(
        "reinit-critic ok src={} dst={} critic_layers={:?} seed={seed} critic_in={critic_in} extra={extra} params={params}",
        src.display(),
        dst.display(),
        layers
    );
}

/// Python `DiscreteFF` keys `model.{0,2,4,6,8}` <-> Burn `linear_layers.{0..4}`.
const KEY_MAP: [(&str, &str); 5] = [
    ("model.0.", "linear_layers.0."),
    ("model.2.", "linear_layers.1."),
    ("model.4.", "linear_layers.2."),
    ("model.6.", "linear_layers.3."),
    ("model.8.", "linear_layers.4."),
];

fn print_probe_logits(actor: &rlgymppo::Net, dev: &Device) {
    let x = Tensor::<2>::from_data(TensorData::new(probe_input(), [1, obs_size()]), dev);
    let logits = actor
        .forward(x)
        .into_data()
        .try_to_vec::<f32>()
        .expect("logits");
    println!(
        "PROBE_LOGITS {}",
        serde_json::to_string(&logits).expect("json")
    );
}

/// Writes checkpoint `<out>/1` with the Python actor and a fresh critic.
/// The `.pt` file is only read.
fn import(pt: &Path, out: &Path) {
    let dev = Device::flex();
    let out = out.join("1");
    std::fs::create_dir_all(&out).expect("create checkpoint dir");
    let mut model = new_model(&dev);
    let mut store = PytorchStore::from_file(pt);
    for (from, to) in KEY_MAP {
        store = store.with_key_remapping(format!("^{}", regex_escape(from)), to);
    }
    let result = model.actor.load_from(&mut store).expect("load .pt");
    println!("import: {result:?}");
    print_probe_logits(&model.actor, &dev);
    model
        .actor
        .clone()
        .save_file(out.join("actor.bpk"))
        .expect("save actor");
    model
        .critic
        .clone()
        .save_file(out.join("critic.bpk"))
        .expect("save critic");
    std::fs::write(
        out.join("stats.toml"),
        "cumulative_timesteps = 0\ncumulative_model_updates = 0\ncumulative_epochs = 0\ntransfer_rounds = 0\n\n[return_stat]\nmean = 0.0\nmean_sqr = 0.0\ncount = 0\n",
    )
    .expect("write stats");
    println!("wrote {}", out.display());
}

fn regex_escape(s: &str) -> String {
    s.replace('.', r"\.")
}

/// Exports an actor to PyTorch-layout safetensors (`model.{0,2,4,6,8}`).
fn export(ckpt: &Path, out: &Path) {
    let dev = Device::flex();
    let actor = new_model(&dev)
        .actor
        .try_load_file(ckpt.join("actor.bpk"))
        .expect("load actor");
    let mut store = SafetensorsStore::from_file(out)
        .overwrite(true)
        .with_to_adapter(BurnToPyTorchAdapter);
    for (to, from) in KEY_MAP {
        store = store.with_key_remapping(format!("^{}", regex_escape(from)), to);
    }
    actor.save_into(&mut store).expect("save safetensors");
    print_probe_logits(&actor, &dev);
}

/// Records `steps` environment steps for the parity checks: one JSON line
/// per step with the [`StateView`] and both observations. `reset` marks the
/// first state of an episode (rewards are reset on it, not scored); every
/// other line is scored. Actions come from the checkpoint's policy (argmax,
/// 20% random) when given, otherwise uniformly random.
fn record(reward_toml: &Path, out: &Path, steps: usize, ckpt: Option<&Path>) {
    init_from_default(true).expect("load collision meshes");
    let cfg = read_rewards(reward_toml);
    let dev = Device::flex();
    let actor = ckpt.map(|c| {
        new_model(&dev)
            .actor
            .try_load_file(c.join("actor.bpk"))
            .expect("load actor")
    });
    let mut env = create_env(&cfg, &default_mix());
    let mut rng = SmallRng::seed_from_u64(7);
    let mut lines = Vec::with_capacity(steps);

    let (mut state, mut obs, _) = env.reset();
    let mut reset = true;
    for _ in 0..steps {
        lines.push(record_line(&state, &obs, reset));
        let actions: Vec<usize> = obs
            .iter()
            .map(|o| match &actor {
                Some(a) if rng.random_range(0.0..1.0) > 0.2 => {
                    let x = Tensor::<2>::from_data(TensorData::new(o.clone(), [1, obs_size()]), &dev);
                    let logits = a
                        .forward(x)
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("logits");
                    (0..N_ACTIONS)
                        .max_by(|&i, &j| logits[i].total_cmp(&logits[j]))
                        .expect("actions")
                }
                _ => rng.random_range(0..N_ACTIONS),
            })
            .collect();
        let res = env.step(&state, &actions);
        reset = false;
        (state, obs) = (res.state, res.obs);
        if res.is_terminal || res.truncated {
            // Record the terminal state (it is scored), then start over.
            lines.push(record_line(&state, &obs, false));
            let (s, o, _) = env.reset();
            (state, obs) = (s, o);
            reset = true;
        }
    }
    std::fs::write(out, lines.join("\n")).expect("write recording");
    println!("recorded {} lines to {}", lines.len(), out.display());
}

/// One recorded step: the reward view plus what the Python obs builder needs
/// beyond it (pad timers in `BOOST_LOCATIONS` order, a few car flags).
fn record_line(state: &rlgymppo::rlgym::GameState, obs: &[Vec<f32>], reset: bool) -> String {
    let order = indococo_bot::obs::pad_order(state);
    let pads: Vec<f32> = order
        .iter()
        .map(|&k| state.boost_pads[k].1.cooldown)
        .collect();
    let extra: Vec<_> = state
        .cars
        .iter()
        .map(|(_, c)| {
            serde_json::json!({
                "handbrake": c.handbrake_val,
                "jump": c.controls.jump,
                "controls": indococo_bot::obs::prev_action(c),
                "is_jumping": c.is_jumping,
                "is_supersonic": c.is_supersonic,
            })
        })
        .collect();
    serde_json::json!({
        "reset": reset,
        "state": StateView::from_game_state(state),
        "pads": pads,
        "extra": extra,
        "obs": obs,
    })
    .to_string()
}

/// Flip reset counts of the candidate car in `rates`, for one setter label.
#[derive(Clone, Debug, Default, Serialize)]
struct ResetCounts {
    car_steps: u64,
    /// Episodes started by this setter.
    episodes: u64,
    /// Of those, episodes that start with the candidate in the air (the
    /// setter's flier), and how many of them reset within `EARLY_STEPS`.
    episodes_as_flier: u64,
    flier_episodes_with_early_reset: u64,
    /// Flier episodes whose first reset came after `EARNED_FROM_STEP` steps
    /// of control and within `EARLY_STEPS`: earned, as in the curriculum.
    flier_episodes_with_earned_reset: u64,
    episodes_with_reset: u64,
    /// Episodes with a reset in their first `EARLY_STEPS` steps (3 s): the
    /// setter's own situation, before play moves on.
    episodes_with_early_reset: u64,
    resets: u64,
    resets_old_detector: u64,
    /// Resets followed by a dodge and a goalward touch (`flip_reset_use`'s use).
    uses: u64,
    /// Team goals within 3 s of a reset.
    goals_after_reset: u64,
    /// Demos performed by the candidate (demos-for).
    demos: u64,
    /// Times the candidate got demoed (demos-against).
    demoed: u64,
}

impl ResetCounts {
    fn add(&mut self, o: &Self) {
        self.car_steps += o.car_steps;
        self.episodes += o.episodes;
        self.episodes_as_flier += o.episodes_as_flier;
        self.flier_episodes_with_early_reset += o.flier_episodes_with_early_reset;
        self.flier_episodes_with_earned_reset += o.flier_episodes_with_earned_reset;
        self.episodes_with_reset += o.episodes_with_reset;
        self.episodes_with_early_reset += o.episodes_with_early_reset;
        self.resets += o.resets;
        self.resets_old_detector += o.resets_old_detector;
        self.uses += o.uses;
        self.goals_after_reset += o.goals_after_reset;
        self.demos += o.demos;
        self.demoed += o.demoed;
    }

    fn per_min(&self, n: u64) -> f64 {
        let minutes = self.car_steps as f64 * f64::from(indococo_bot::consts::TICK_SKIP)
            / indococo_bot::consts::TICKS_PER_SECOND
            / 60.0;
        if minutes > 0.0 {
            n as f64 / minutes
        } else {
            0.0
        }
    }

    fn summary(&self) -> serde_json::Value {
        serde_json::json!({
            "counts": self,
            "resets_per_min": self.per_min(self.resets),
            "resets_old_detector_per_min": self.per_min(self.resets_old_detector),
            "uses_per_min": self.per_min(self.uses),
            "demos_per_min": self.per_min(self.demos),
            "demos_against_per_min": self.per_min(self.demoed),
            "episodes_with_reset_share": self.episodes_with_reset as f64 / self.episodes.max(1) as f64,
            "episodes_with_early_reset_share":
                self.episodes_with_early_reset as f64 / self.episodes.max(1) as f64,
            "flier_early_reset_share":
                self.flier_episodes_with_early_reset as f64 / self.episodes_as_flier.max(1) as f64,
            "flier_earned_reset_share":
                self.flier_episodes_with_earned_reset as f64 / self.episodes_as_flier.max(1) as f64,
        })
    }
}

/// Steps (3 s) during which a reset counts as early in its episode.
const EARLY_STEPS: u64 = 45;
/// First step whose reset counts as earned (after 0.33 s of control; see
/// `curriculum::Attempt`).
const EARNED_FROM_STEP: u64 = 6;

/// One environment of the `rates` run, the candidate on car 0 (blue).
struct RateSlot {
    env: BotEnv,
    state: GameState,
    obs: Vec<Vec<f32>>,
    prev: StateView,
    label: &'static str,
    steps_into_episode: u64,
    flier: bool,
    reset_this_episode: bool,
    uses: FlipResetUse,
    goals: FlipResetUse,
}

impl RateSlot {
    fn new(mix: &[WeightedSetter]) -> Self {
        let mut env = create_env(&RewardConfig::default(), mix);
        let (state, obs, _) = env.reset();
        let only = |use_weight, goal_bonus| {
            FlipResetUse::new(FlipResetUseParams {
                obtain: 0.0,
                shot_bonus: 0.0,
                use_weight,
                goal_bonus,
                ..FlipResetUseParams::default()
            })
        };
        let mut slot = Self {
            prev: StateView::from_game_state(&state),
            label: env.get_shared_info().setter(),
            env,
            state,
            obs,
            steps_into_episode: 0,
            flier: false,
            reset_this_episode: false,
            uses: only(1.0, 0.0),
            goals: only(0.0, 1.0),
        };
        slot.start_episode();
        slot
    }

    fn start_episode(&mut self) {
        self.prev = StateView::from_game_state(&self.state);
        self.label = self.env.get_shared_info().setter();
        self.steps_into_episode = 0;
        self.flier = self.prev.cars[0].pos.z > indococo_bot::state::AIRBORNE_MIN_Z;
        self.reset_this_episode = false;
        self.uses.reset(&self.prev);
        self.goals.reset(&self.prev);
    }

    /// Steps with `actions` and counts the candidate's resets into `counts`.
    fn step(&mut self, actions: &[usize], counts: &mut BTreeMap<&'static str, ResetCounts>) {
        let res = self.env.step(&self.state, actions);
        let view = self.env.get_shared_info().view(&res.state);
        let c = counts.entry(self.label).or_default();
        c.car_steps += 1;
        if self.steps_into_episode == 0 {
            c.episodes += 1;
            c.episodes_as_flier += u64::from(self.flier);
        }
        self.steps_into_episode += 1;
        if resets::is_flip_reset(&self.prev.cars[0], &view.cars[0], &view.ball) {
            c.resets += 1;
            if !self.reset_this_episode {
                c.episodes_with_reset += 1;
                let early = self.steps_into_episode <= EARLY_STEPS;
                c.episodes_with_early_reset += u64::from(early);
                c.flier_episodes_with_early_reset += u64::from(early && self.flier);
                let earned = early && self.steps_into_episode >= EARNED_FROM_STEP;
                c.flier_episodes_with_earned_reset += u64::from(earned && self.flier);
            }
            self.reset_this_episode = true;
        }
        let events = StepEvents::between(&self.prev, &view);
        c.resets_old_detector += u64::from(events[0].flip_reset_legacy);
        c.uses += u64::from(self.uses.get_rewards(&view)[0] > 0.0);
        c.goals_after_reset += u64::from(self.goals.get_rewards(&view)[0] > 0.0);
        c.demos += u64::from(events[0].demo);
        c.demoed += u64::from(events[0].demoed);
        (self.state, self.obs, self.prev) = (res.state, res.obs, view);
        if res.is_terminal || res.truncated {
            let (state, obs, _) = self.env.reset();
            (self.state, self.obs) = (state, obs);
            self.start_episode();
        }
    }
}

fn load_actor(ckpt: &Path, dev: &Device) -> Net {
    load_net_any(&ckpt.join("actor.bpk"), NetKind::Actor, dev)
        .unwrap_or_else(|e| panic!("load actor {}: {e}", ckpt.display()))
}

#[derive(Clone, Copy, PartialEq)]
enum NetKind {
    Actor,
    Critic,
}

/// Input width of a saved net (`linear_layers.0.weight` is `[in, out]`).
fn bpk_input_width(path: &Path) -> Result<usize, String> {
    use burn_store::{BurnpackStore, ModuleStore};
    let mut store = BurnpackStore::from_file(path);
    let t = store
        .get_tensor("linear_layers.0.weight")
        .map_err(|e| format!("{}: {e:?}", path.display()))?
        .ok_or_else(|| format!("{}: no linear_layers.0.weight", path.display()))?;
    Ok(t.shape[0])
}

/// Loads an actor or critic for this process's obs width. A pre-FR8 net
/// (base width) loaded in extended mode gets zero weights for the 14 new
/// inputs, so it computes exactly what it computed on the base obs.
fn load_net_any(path: &Path, kind: NetKind, dev: &Device) -> Result<Net, String> {
    let pick = |m: Actic| if kind == NetKind::Actor { m.actor } else { m.critic };
    let width = bpk_input_width(path)?;
    if width == obs_size() {
        return pick(new_model(dev)).try_load_file(path).map_err(|e| format!("{e:?}"));
    }
    // TM3: a 235-wide team-ext net in a prediction process (TM1 / TM2
    // finals, BEST-team, warm starts): zero rows for the 35 prediction
    // inputs appended after its columns.
    if indococo_bot::obs::obs_pred() && width == indococo_bot::obs::TEAM_OBS_SIZE {
        let legacy = pick(model_with_input(width, dev)).try_load_file(path).map_err(|e| format!("{e:?}"))?;
        let mut st = SafetensorsStore::from_bytes(None);
        legacy.save_into(&mut st).map_err(|e| format!("{e:?}"))?;
        let bytes = widen_safetensors(&st.get_bytes().map_err(|e| format!("{e:?}"))?, width, obs_size());
        let mut st = SafetensorsStore::from_bytes(Some(bytes));
        let mut net = pick(new_model(dev));
        net.load_from(&mut st).map_err(|e| format!("{e:?}"))?;
        return Ok(net);
    }
    // TM1: a 106-wide 1v1 net in a team-ext process (league opponents,
    // warm starts): columns mapped onto the team layout, zero elsewhere.
    // V2e: a 270-wide V2d net in a V2e-obs process (warm start, KL anchor, h2h opponents): zero rows for the 78
    // V2e inputs appended after its columns, so it computes exactly what it computed on the 270 obs.
    if indococo_bot::v2e::v2e_obs() && width == indococo_bot::obs::PRED_OBS_SIZE {
        let legacy = pick(model_with_input(width, dev)).try_load_file(path).map_err(|e| format!("{e:?}"))?;
        let mut st = SafetensorsStore::from_bytes(None);
        legacy.save_into(&mut st).map_err(|e| format!("{e:?}"))?;
        let bytes = widen_safetensors(&st.get_bytes().map_err(|e| format!("{e:?}"))?, width, obs_size());
        let mut st = SafetensorsStore::from_bytes(Some(bytes));
        let mut net = pick(new_model(dev));
        net.load_from(&mut st).map_err(|e| format!("{e:?}"))?;
        return Ok(net);
    }
    let one = indococo_bot::obs::ext_obs_size_for(1);
    if indococo_bot::obs::obs_team() && width == one {
        let legacy = pick(model_with_input(one, dev)).try_load_file(path).map_err(|e| format!("{e:?}"))?;
        let mut st = SafetensorsStore::from_bytes(None);
        legacy.save_into(&mut st).map_err(|e| format!("{e:?}"))?;
        let bytes = remap_safetensors(
            &st.get_bytes().map_err(|e| format!("{e:?}"))?,
            one,
            obs_size(),
            indococo_bot::obs::team_col_of_1v1,
        );
        let mut st = SafetensorsStore::from_bytes(Some(bytes));
        let mut net = pick(new_model(dev));
        net.load_from(&mut st).map_err(|e| format!("{e:?}"))?;
        return Ok(net);
    }
    if width != base_obs_size() {
        return Err(format!("{}: input width {width}, this process uses {}", path.display(), obs_size()));
    }
    let legacy = pick(model_with_input(base_obs_size(), dev))
        .try_load_file(path)
        .map_err(|e| format!("{e:?}"))?;
    let mut st = SafetensorsStore::from_bytes(None);
    legacy.save_into(&mut st).map_err(|e| format!("{e:?}"))?;
    let bytes = widen_safetensors(&st.get_bytes().map_err(|e| format!("{e:?}"))?, base_obs_size(), obs_size());
    let mut st = SafetensorsStore::from_bytes(Some(bytes));
    let mut net = pick(new_model(dev));
    net.load_from(&mut st).map_err(|e| format!("{e:?}"))?;
    Ok(net)
}

/// Parses the little-endian u64 header length and JSON header of a
/// safetensors blob. A Burnpack (`.bpk`) or any other prefix is rejected
/// instead of slicing past the buffer (the previous panic at
/// `bytes[8..8 + n]` when `n` was garbage).
fn safetensors_header(bytes: &[u8]) -> (usize, serde_json::Map<String, serde_json::Value>) {
    assert!(
        bytes.len() >= 8,
        "safetensors shorter than the 8-byte header length, got {}",
        bytes.len()
    );
    let n = u64::from_le_bytes(bytes[..8].try_into().expect("header len")) as usize;
    let end = 8 + n;
    assert!(
        end <= bytes.len(),
        "safetensors header len {n} (le) ends at {end} past a {}-byte buffer; not a safetensors file (first8={:02x?})",
        bytes.len(),
        &bytes[..8]
    );
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..end]).expect("safetensors header");
    (n, header)
}

/// Rewrites `linear_layers.0.weight` (`[from, out]`, f32 row-major) as
/// `[to, out]` with zero rows for the new inputs.
fn widen_safetensors(bytes: &[u8], from: usize, to: usize) -> Vec<u8> {
    let (n, header) = safetensors_header(bytes);
    let data = &bytes[8 + n..];
    let mut keys: Vec<(String, serde_json::Value)> = header.into_iter().collect();
    keys.sort_by_key(|(k, v)| if k == "__metadata__" { 0 } else { v["data_offsets"][0].as_u64().unwrap_or(0) + 1 });
    let mut out_header = serde_json::Map::new();
    let mut out_data = Vec::with_capacity(data.len() + (to - from) * 4 * 2048);
    for (k, mut v) in keys {
        if k == "__metadata__" {
            out_header.insert(k, v);
            continue;
        }
        let (a, b) = (v["data_offsets"][0].as_u64().unwrap() as usize, v["data_offsets"][1].as_u64().unwrap() as usize);
        let start = out_data.len();
        out_data.extend_from_slice(&data[a..b]);
        if k == "linear_layers.0.weight" {
            let shape: Vec<usize> = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(shape[0], from, "{k} shape {shape:?}");
            assert_eq!(v["dtype"], "F32");
            out_data.resize(out_data.len() + (to - from) * shape[1] * 4, 0);
            v["shape"] = serde_json::json!([to, shape[1]]);
        }
        v["data_offsets"] = serde_json::json!([start, out_data.len()]);
        out_header.insert(k, v);
    }
    let mut h = serde_json::to_vec(&out_header).expect("header");
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(out_data);
    out
}

/// Rewrites `linear_layers.0.weight` (`[from, out]`, f32 row-major) as
/// `[to, out]`: input row `k` moves to row `map(k)`, all other rows zero.
fn remap_safetensors(bytes: &[u8], from: usize, to: usize, map: fn(usize) -> usize) -> Vec<u8> {
    let (n, header) = safetensors_header(bytes);
    let data = &bytes[8 + n..];
    let mut keys: Vec<(String, serde_json::Value)> = header.into_iter().collect();
    keys.sort_by_key(|(k, v)| if k == "__metadata__" { 0 } else { v["data_offsets"][0].as_u64().unwrap_or(0) + 1 });
    let mut out_header = serde_json::Map::new();
    let mut out_data = Vec::with_capacity(data.len() + to * 4 * 2048);
    for (k, mut v) in keys {
        if k == "__metadata__" {
            out_header.insert(k, v);
            continue;
        }
        let (a, b) = (v["data_offsets"][0].as_u64().unwrap() as usize, v["data_offsets"][1].as_u64().unwrap() as usize);
        let start = out_data.len();
        if k == "linear_layers.0.weight" {
            let shape: Vec<usize> = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(shape[0], from, "{k} shape {shape:?}");
            assert_eq!(v["dtype"], "F32");
            let row = shape[1] * 4;
            let src = &data[a..b];
            let mut w = vec![0u8; to * row];
            for r in 0..from {
                let d = map(r);
                assert!(d < to, "remap row {r} -> {d} out of {to}");
                w[d * row..(d + 1) * row].copy_from_slice(&src[r * row..(r + 1) * row]);
            }
            out_data.extend_from_slice(&w);
            v["shape"] = serde_json::json!([to, shape[1]]);
        } else {
            out_data.extend_from_slice(&data[a..b]);
        }
        v["data_offsets"] = serde_json::json!([start, out_data.len()]);
        out_header.insert(k, v);
    }
    let mut h = serde_json::to_vec(&out_header).expect("header");
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(out_data);
    out
}

/// `widen-team <src_ck> <dst_ck>` (INDOCOCO_OBS_TEAM=1): a team-ext
/// checkpoint from a 106-wide 1v1 one. Actor AND critic first layers are
/// remapped ([`indococo_bot::obs::team_col_of_1v1`]), new columns zero, so
/// the critic keeps its 1v1 values (still run the critic warm-up: team
/// returns differ). stats.toml copied. Verifies on 1v1 states that the
/// widened nets on team-ext obs equal the source nets on the 1v1 obs, and
/// prints the logit change on 2v2/3v3 states (teammates are unseen at step 0).
fn widen_team(src: &Path, dst: &Path) {
    assert!(indococo_bot::obs::obs_team(), "widen-team needs INDOCOCO_OBS_TEAM=1");
    init_from_default(true).expect("load collision meshes");
    let dev = Device::flex();
    std::fs::create_dir_all(dst).expect("create dst");
    let one = indococo_bot::obs::ext_obs_size_for(1);
    let actor = load_net_any(&src.join("actor.bpk"), NetKind::Actor, &dev).expect("actor");
    let critic = load_net_any(&src.join("critic.bpk"), NetKind::Critic, &dev).expect("critic");
    actor.clone().save_file(dst.join("actor.bpk")).expect("save actor");
    critic.clone().save_file(dst.join("critic.bpk")).expect("save critic");
    std::fs::copy(src.join("stats.toml"), dst.join("stats.toml")).expect("copy stats");
    let base_actor = model_with_input(one, &dev).actor.try_load_file(src.join("actor.bpk")).expect("src actor");
    let base_critic = model_with_input(one, &dev).critic.try_load_file(src.join("critic.bpk")).expect("src critic");
    let re_actor = load_net_any(&dst.join("actor.bpk"), NetKind::Actor, &dev).expect("reload actor");
    let mut report = serde_json::Map::new();
    for per_team in 1..=3usize {
        let mut env = indococo_bot::env::create_env_sized(&RewardConfig::default(), &default_mix(), per_team);
        let mut rng = SmallRng::seed_from_u64(11 + per_team as u64);
        let (mut state, mut obs, _) = env.reset();
        let (mut team_rows, mut one_rows) = (Vec::new(), Vec::new());
        for _ in 0..256 {
            let order = indococo_bot::obs::pad_order(&state);
            for (i, o) in obs.iter().enumerate() {
                team_rows.extend_from_slice(o);
                // The 1v1 obs of the same car: own car + FIRST opponent only.
                let mut b = indococo_bot::obs::build_head(&state, i, &order);
                let t = state.cars[i].0.team;
                let opp = (0..state.cars.len()).find(|&j| state.cars[j].0.team != t).expect("opponent");
                let mut two = state.clone();
                two.cars = vec![state.cars[i].clone(), state.cars[opp].clone()];
                let full = indococo_bot::obs::build_one(&two, 0, &order);
                b.extend_from_slice(&full[72..92]);
                let e = indococo_bot::obs::ext_features(&b, indococo_bot::obs::prev_action(&state.cars[i].1));
                b.extend(e);
                one_rows.extend(b);
            }
            let actions: Vec<usize> = obs.iter().map(|_| rng.random_range(0..N_ACTIONS)).collect();
            let res = env.step(&state, &actions);
            (state, obs) = (res.state, res.obs);
            if res.is_terminal || res.truncated {
                let (s, o, _) = env.reset();
                (state, obs) = (s, o);
            }
        }
        let n = team_rows.len() / obs_size();
        let xt = Tensor::<2>::from_data(TensorData::new(team_rows, [n, obs_size()]), &dev);
        let xo = Tensor::<2>::from_data(TensorData::new(one_rows, [n, one]), &dev);
        let maxdiff = |a: Tensor<2>, b: Tensor<2>| -> f32 {
            (a - b).abs().max().into_data().try_to_vec::<f32>().expect("diff")[0]
        };
        report.insert(
            format!("{per_team}v{per_team}"),
            serde_json::json!({
                "rows": n,
                "actor_max_abs_logit_diff": maxdiff(actor.forward(xt.clone()), base_actor.forward(xo.clone())),
                "reloaded_actor_max_abs_logit_diff": maxdiff(re_actor.forward(xt.clone()), base_actor.forward(xo.clone())),
                "critic_max_abs_value_diff": maxdiff(critic.forward(xt), base_critic.forward(xo)),
            }),
        );
    }
    report.insert("dst".into(), serde_json::json!(dst));
    println!("WIDEN_TEAM {}", serde_json::Value::Object(report));
}

/// `widen-pred <src_ck> <dst_ck>` (INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1):
/// a TM3 checkpoint (270 inputs) from a 235-wide team-ext one. Actor AND
/// critic first layers get 35 zero rows at the end (the prediction columns),
/// every other tensor is copied, stats.toml copied. A source that is already
/// 270-wide is copied as is. Verifies on 1v1 / 2v2 / 3v3 env obs that the
/// first-layer weights are the source's bit for bit with exact zeros after
/// them, and reports the max |logit| / |value| difference between the widened
/// nets on the 270 obs and the source nets on its first 235 columns (zero
/// rows only change the float summation order).
fn widen_pred(src: &Path, dst: &Path) {
    use indococo_bot::obs::{PRED_OBS_SIZE, TEAM_OBS_SIZE, obs_pred, obs_team};
    assert!(obs_team() && obs_pred(), "widen-pred needs INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1");
    assert_eq!(obs_size(), PRED_OBS_SIZE);
    init_from_default(true).expect("load collision meshes");
    let dev = Device::flex();
    std::fs::create_dir_all(dst).expect("create dst");
    let width = bpk_input_width(&src.join("actor.bpk")).expect("actor width");
    let cwidth = bpk_input_width(&src.join("critic.bpk")).expect("critic width");
    assert_eq!(width, cwidth, "actor / critic input widths differ");
    if width == PRED_OBS_SIZE {
        for f in ["actor.bpk", "critic.bpk", "stats.toml"] {
            std::fs::copy(src.join(f), dst.join(f)).expect("copy");
        }
        println!("WIDEN_PRED {}", serde_json::json!({"already": PRED_OBS_SIZE, "dst": dst}));
        return;
    }
    assert_eq!(width, TEAM_OBS_SIZE, "widen-pred needs a {TEAM_OBS_SIZE}-wide source, got {width}");
    let actor = load_net_any(&src.join("actor.bpk"), NetKind::Actor, &dev).expect("actor");
    let critic = load_net_any(&src.join("critic.bpk"), NetKind::Critic, &dev).expect("critic");
    actor.clone().save_file(dst.join("actor.bpk")).expect("save actor");
    critic.clone().save_file(dst.join("critic.bpk")).expect("save critic");
    std::fs::copy(src.join("stats.toml"), dst.join("stats.toml")).expect("copy stats");
    let base_actor = model_with_input(width, &dev).actor.try_load_file(src.join("actor.bpk")).expect("src actor");
    let base_critic = model_with_input(width, &dev).critic.try_load_file(src.join("critic.bpk")).expect("src critic");
    let re_actor = load_net_any(&dst.join("actor.bpk"), NetKind::Actor, &dev).expect("reload actor");
    let re_critic = load_net_any(&dst.join("critic.bpk"), NetKind::Critic, &dev).expect("reload critic");
    let mut report = serde_json::Map::new();
    report.insert("actor_first_layer_exact".into(), serde_json::json!(first_layer_extends(&base_actor, &re_actor, width)));
    report.insert("critic_first_layer_exact".into(), serde_json::json!(first_layer_extends(&base_critic, &re_critic, width)));
    for per_team in 1..=3usize {
        let mut env = indococo_bot::env::create_env_sized(&RewardConfig::default(), &default_mix(), per_team);
        let mut rng = SmallRng::seed_from_u64(31 + per_team as u64);
        let (mut state, mut obs, _) = env.reset();
        let (mut rows, mut base_rows) = (Vec::new(), Vec::new());
        for _ in 0..256 {
            for o in &obs {
                rows.extend_from_slice(o);
                base_rows.extend_from_slice(&o[..width]);
            }
            let actions: Vec<usize> = obs.iter().map(|_| rng.random_range(0..N_ACTIONS)).collect();
            let res = env.step(&state, &actions);
            (state, obs) = (res.state, res.obs);
            if res.is_terminal || res.truncated {
                let (s, o, _) = env.reset();
                (state, obs) = (s, o);
            }
        }
        let n = rows.len() / obs_size();
        let x = Tensor::<2>::from_data(TensorData::new(rows, [n, obs_size()]), &dev);
        let xb = Tensor::<2>::from_data(TensorData::new(base_rows, [n, width]), &dev);
        let maxdiff = |a: Tensor<2>, b: Tensor<2>| -> f32 {
            (a - b).abs().max().into_data().try_to_vec::<f32>().expect("diff")[0]
        };
        report.insert(
            format!("{per_team}v{per_team}"),
            serde_json::json!({
                "rows": n,
                "actor_max_abs_logit_diff": maxdiff(actor.forward(x.clone()), base_actor.forward(xb.clone())),
                "reloaded_actor_max_abs_logit_diff": maxdiff(re_actor.forward(x.clone()), base_actor.forward(xb.clone())),
                "critic_max_abs_value_diff": maxdiff(critic.forward(x), base_critic.forward(xb)),
            }),
        );
    }
    report.insert("dst".into(), serde_json::json!(dst));
    println!("WIDEN_PRED {}", serde_json::Value::Object(report));
}

/// `widen-v2e <src_ck> <dst_ck>` (INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 INDOCOCO_V2E_OBS=1): a 348-wide V2e
/// checkpoint from a 270-wide V2d one. Actor AND critic first layers get 78 zero rows at the end (the V2e columns),
/// stats.toml copied. Verifies the first-layer rows are the source's bit for bit with exact zeros after them and
/// reports the max |logit| / |value| difference on real env obs (first 270 columns) and with the new columns set to
/// arbitrary nonzero values (zero weights: still identical).
fn widen_v2e(src: &Path, dst: &Path) {
    use indococo_bot::obs::{PRED_OBS_SIZE, obs_pred, obs_team};
    assert!(obs_team() && obs_pred() && indococo_bot::v2e::v2e_obs(), "widen-v2e needs INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 INDOCOCO_V2E_OBS=1");
    let to = obs_size();
    assert_eq!(to, PRED_OBS_SIZE + indococo_bot::v2e::V2E_LEN);
    init_from_default(true).expect("load collision meshes");
    let dev = Device::flex();
    std::fs::create_dir_all(dst).expect("create dst");
    let width = bpk_input_width(&src.join("actor.bpk")).expect("actor width");
    let cwidth = bpk_input_width(&src.join("critic.bpk")).expect("critic width");
    assert_eq!(width, cwidth, "actor / critic input widths differ");
    assert_eq!(width, PRED_OBS_SIZE, "widen-v2e needs a {PRED_OBS_SIZE}-wide source, got {width}");
    let actor = load_net_any(&src.join("actor.bpk"), NetKind::Actor, &dev).expect("actor");
    let critic = load_net_any(&src.join("critic.bpk"), NetKind::Critic, &dev).expect("critic");
    actor.clone().save_file(dst.join("actor.bpk")).expect("save actor");
    critic.clone().save_file(dst.join("critic.bpk")).expect("save critic");
    std::fs::copy(src.join("stats.toml"), dst.join("stats.toml")).expect("copy stats");
    let base_actor = model_with_input(width, &dev).actor.try_load_file(src.join("actor.bpk")).expect("src actor");
    let base_critic = model_with_input(width, &dev).critic.try_load_file(src.join("critic.bpk")).expect("src critic");
    let re_actor = model_with_input(to, &dev).actor.try_load_file(dst.join("actor.bpk")).expect("dst actor");
    let re_critic = model_with_input(to, &dev).critic.try_load_file(dst.join("critic.bpk")).expect("dst critic");
    let mut report = serde_json::Map::new();
    report.insert("from".into(), serde_json::json!(width));
    report.insert("to".into(), serde_json::json!(to));
    report.insert("actor_first_layer_exact".into(), serde_json::json!(first_layer_extends(&base_actor, &re_actor, width)));
    report.insert("critic_first_layer_exact".into(), serde_json::json!(first_layer_extends(&base_critic, &re_critic, width)));
    for per_team in 1..=3usize {
        let mut env = indococo_bot::env::create_env_sized(&RewardConfig::default(), &default_mix(), per_team);
        let mut rng = SmallRng::seed_from_u64(41 + per_team as u64);
        let (mut state, mut obs, _) = env.reset();
        let (mut rows, mut base_rows, mut noisy_rows) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..128 {
            for o in &obs {
                assert_eq!(o.len(), to, "obs width");
                rows.extend_from_slice(o);
                base_rows.extend_from_slice(&o[..width]);
                noisy_rows.extend_from_slice(&o[..width]);
                noisy_rows.extend((width..to).map(|k| ((k as f32) * 0.61).sin() * 3.0 - 1.0));
            }
            let actions: Vec<usize> = obs.iter().map(|_| rng.random_range(0..N_ACTIONS)).collect();
            let res = env.step(&state, &actions);
            (state, obs) = (res.state, res.obs);
            if res.is_terminal || res.truncated {
                let (s, o, _) = env.reset();
                (state, obs) = (s, o);
            }
        }
        let n = rows.len() / to;
        let x = Tensor::<2>::from_data(TensorData::new(rows, [n, to]), &dev);
        let xn = Tensor::<2>::from_data(TensorData::new(noisy_rows, [n, to]), &dev);
        let xb = Tensor::<2>::from_data(TensorData::new(base_rows, [n, width]), &dev);
        let maxdiff = |a: Tensor<2>, b: Tensor<2>| -> f32 {
            (a - b).abs().max().into_data().try_to_vec::<f32>().expect("diff")[0]
        };
        report.insert(
            format!("{per_team}v{per_team}"),
            serde_json::json!({
                "rows": n,
                "actor_max_abs_logit_diff": maxdiff(re_actor.forward(x.clone()), base_actor.forward(xb.clone())),
                "actor_max_abs_logit_diff_nonzero_new_cols": maxdiff(re_actor.forward(xn.clone()), base_actor.forward(xb.clone())),
                "critic_max_abs_value_diff": maxdiff(re_critic.forward(x), base_critic.forward(xb.clone())),
                "critic_max_abs_value_diff_nonzero_new_cols": maxdiff(re_critic.forward(xn), base_critic.forward(xb)),
            }),
        );
    }
    report.insert("dst".into(), serde_json::json!(dst));
    println!("WIDEN_V2E {}", serde_json::Value::Object(report));
}

/// True if `wide`'s first-layer weight (`[in, out]`) is `narrow`'s rows bit
/// for bit followed by exact zero rows, and every other tensor is identical.
fn first_layer_extends(narrow: &Net, wide: &Net, from: usize) -> bool {
    let tensors = |m: &Net| -> BTreeMap<String, (Vec<usize>, Vec<u32>)> {
        let mut st = SafetensorsStore::from_bytes(None);
        m.clone().save_into(&mut st).expect("save");
        let bytes = st.get_bytes().expect("bytes");
        let (n, header) = safetensors_header(&bytes);
        let data = &bytes[8 + n..];
        header
            .into_iter()
            .filter(|(k, _)| k != "__metadata__")
            .map(|(k, v)| {
                let (a, b) = (v["data_offsets"][0].as_u64().unwrap() as usize, v["data_offsets"][1].as_u64().unwrap() as usize);
                let shape = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                let bits = data[a..b].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                (k, (shape, bits))
            })
            .collect()
    };
    let (a, b) = (tensors(narrow), tensors(wide));
    a.len() == b.len()
        && a.iter().all(|(k, (sa, va))| {
            let Some((sb, vb)) = b.get(k) else { return false };
            if k == "linear_layers.0.weight" {
                let keep = from * sa[1];
                sa[0] == from && sb[0] > from && sa[1] == sb[1] && vb[..keep] == va[..] && vb[keep..].iter().all(|&x| x == 0)
            } else {
                sa == sb && va == vb
            }
        })
}

/// `widen <src_ck> <dst_ck>`: an FR8 (extended obs) checkpoint from a
/// pre-FR8 one, actor and critic first layers padded with zero weights;
/// stats.toml copied. Prints the max |logit diff| and |value diff| between
/// the source on base obs and the widened nets on extended obs.
fn widen(src: &Path, dst: &Path) {
    assert!(indococo_bot::obs::obs_ext(), "widen needs INDOCOCO_OBS_EXT=1");
    init_from_default(true).expect("load collision meshes");
    let dev = Device::flex();
    std::fs::create_dir_all(dst).expect("create dst");
    let actor = load_net_any(&src.join("actor.bpk"), NetKind::Actor, &dev).expect("actor");
    let critic = load_net_any(&src.join("critic.bpk"), NetKind::Critic, &dev).expect("critic");
    actor.clone().save_file(dst.join("actor.bpk")).expect("save actor");
    critic.clone().save_file(dst.join("critic.bpk")).expect("save critic");
    std::fs::copy(src.join("stats.toml"), dst.join("stats.toml")).expect("copy stats");
    // Verify on real env obs (random + kickoff states) against the source.
    let base_actor = model_with_input(base_obs_size(), &dev).actor.try_load_file(src.join("actor.bpk")).expect("src actor");
    let base_critic = model_with_input(base_obs_size(), &dev).critic.try_load_file(src.join("critic.bpk")).expect("src critic");
    let re_actor = load_net_any(&dst.join("actor.bpk"), NetKind::Actor, &dev).expect("reload actor");
    let mut env = create_env(&RewardConfig::default(), &default_mix());
    let mut rng = SmallRng::seed_from_u64(11);
    let (mut state, mut obs, _) = env.reset();
    let (mut ext_rows, mut base_rows) = (Vec::new(), Vec::new());
    for _ in 0..512 {
        for o in &obs {
            ext_rows.extend_from_slice(o);
            base_rows.extend_from_slice(&o[..base_obs_size()]);
        }
        let actions: Vec<usize> = obs.iter().map(|_| rng.random_range(0..N_ACTIONS)).collect();
        let res = env.step(&state, &actions);
        (state, obs) = (res.state, res.obs);
        if res.is_terminal || res.truncated {
            let (s, o, _) = env.reset();
            (state, obs) = (s, o);
        }
    }
    let n = ext_rows.len() / obs_size();
    let xe = Tensor::<2>::from_data(TensorData::new(ext_rows, [n, obs_size()]), &dev);
    let xb = Tensor::<2>::from_data(TensorData::new(base_rows, [n, base_obs_size()]), &dev);
    let maxdiff = |a: Tensor<2>, b: Tensor<2>| -> f32 {
        (a - b).abs().max().into_data().try_to_vec::<f32>().expect("diff")[0]
    };
    let ext_nonzero = {
        let e = xe.clone().slice([0..n, base_obs_size()..obs_size()]).abs().max();
        e.into_data().try_to_vec::<f32>().expect("ext")[0]
    };
    let out = serde_json::json!({
        "rows": n,
        "ext_max_abs_input": ext_nonzero,
        "actor_max_abs_logit_diff": maxdiff(actor.forward(xe.clone()), base_actor.forward(xb.clone())),
        "reloaded_actor_max_abs_logit_diff": maxdiff(re_actor.forward(xe.clone()), base_actor.forward(xb.clone())),
        "critic_max_abs_value_diff": maxdiff(critic.forward(xe), base_critic.forward(xb)),
        "dst": dst,
    });
    println!("WIDEN {out}");
}

/// Share of `rates` decisions replaced by a random action. Greedy policies
/// from the same kickoff otherwise replay the same game in every env.
const RATES_RANDOM_ACTION: f64 = 0.03;

/// Greedy actions of `actor` for a batch of observations.
fn argmax_actions(actor: &Net, obs: &[&Vec<f32>], dev: &Device) -> Vec<usize> {
    let flat: Vec<f32> = obs.iter().flat_map(|o| o.iter().copied()).collect();
    let x = Tensor::<2>::from_data(TensorData::new(flat, [obs.len(), obs_size()]), dev);
    let logits = actor
        .forward(x)
        .into_data()
        .try_to_vec::<f32>()
        .expect("logits");
    logits
        .chunks(N_ACTIONS)
        .map(|row| {
            (0..N_ACTIONS)
                .max_by(|&i, &j| row[i].total_cmp(&row[j]))
                .expect("actions")
        })
        .collect()
}

fn rates_worker(
    mix: &[WeightedSetter],
    candidate: &Path,
    opponent: Option<&Path>,
    steps: usize,
) -> BTreeMap<&'static str, ResetCounts> {
    const ENVS: usize = 16;
    let dev = Device::flex();
    let cand = load_actor(candidate, &dev);
    let opp = opponent.map(|p| load_actor(p, &dev));
    let mut slots: Vec<RateSlot> = (0..ENVS).map(|_| RateSlot::new(mix)).collect();
    let mut counts = BTreeMap::new();
    let mut rng = SmallRng::seed_from_u64(rand::rng().next_u64());
    let mut explore = |a: usize| {
        if rng.random_bool(RATES_RANDOM_ACTION) {
            rng.random_range(0..N_ACTIONS)
        } else {
            a
        }
    };
    for _ in 0..steps.div_ceil(ENVS) {
        let blue: Vec<&Vec<f32>> = slots.iter().map(|s| &s.obs[0]).collect();
        let orange: Vec<&Vec<f32>> = slots.iter().map(|s| &s.obs[1]).collect();
        let a0 = argmax_actions(&cand, &blue, &dev);
        let a1 = argmax_actions(opp.as_ref().unwrap_or(&cand), &orange, &dev);
        for (i, slot) in slots.iter_mut().enumerate() {
            slot.step(&[explore(a0[i]), explore(a1[i])], &mut counts);
        }
    }
    counts
}

/// Plays `steps` steps (greedy policies with 3% random actions, candidate on
/// blue) over the setter
/// mix in `setters_toml` and prints the candidate's flip reset rates per
/// setter and overall as one JSON line.
fn rates(setters_toml: &Path, candidate: &Path, opponent: &str, steps: usize, threads: usize) {
    #[derive(Deserialize)]
    struct Mix {
        state_setters: Vec<WeightedSetter>,
    }
    init_from_default(true).expect("load collision meshes");
    let text = std::fs::read_to_string(setters_toml).expect("read setters");
    let mix: Mix = toml::from_str(&text).expect("parse setters");
    let opponent = (opponent != "self").then(|| PathBuf::from(opponent));
    let per_thread = steps.div_ceil(threads);
    let results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (mix, opp) = (&mix.state_setters, opponent.as_deref());
                s.spawn(move || rates_worker(mix, candidate, opp, per_thread))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("worker"))
            .collect()
    });
    let mut by_label: BTreeMap<&str, ResetCounts> = BTreeMap::new();
    let mut all = ResetCounts::default();
    for counts in &results {
        for (label, c) in counts {
            by_label.entry(label).or_default().add(c);
            all.add(c);
        }
    }
    let per_setter: serde_json::Map<String, serde_json::Value> = by_label
        .iter()
        .map(|(k, c)| ((*k).to_string(), c.summary()))
        .collect();
    let out = serde_json::json!({
        "candidate": candidate,
        "opponent": opponent.as_deref().map_or("self".into(), |p| p.display().to_string()),
        "setters": setters_toml,
        "steps": steps,
        "all": all.summary(),
        "per_setter": per_setter,
    });
    println!("{out}");
}

/// One PPO update on a dumped rollout, using the same LearnerConfig as
/// `train` (PPO hyperparams, layer sizes, device, checkpoint stats and
/// optimizers). Collection is slimmed so this does not start a 384-game
/// simulator; that does not change the update math.
fn learn_replay(config: &Path, ckpt_dir: &Path, memory_dump: &Path, out_dir: &Path, seed: u64) {
    let text = std::fs::read_to_string(config).expect("read train config");
    let mut cfg: TrainConfig = toml::from_str(&text).expect("parse train config");
    assert!(
        ckpt_dir.join("actor.bpk").is_file(),
        "learn-replay ckpt_dir must contain actor.bpk: {}",
        ckpt_dir.display()
    );
    cfg.checkpoints = ckpt_dir.to_path_buf();
    cfg.opponents = OpponentsConfig::default();
    cfg.pfsp = None;
    cfg.async_collect = false;
    cfg.skill_tracker = false;
    cfg.self_play_old_versions = false;
    cfg.iterations = 0;
    cfg.save_every = u64::MAX / 4;
    // One game per pool is enough to probe obs/action sizes.
    cfg.games = cfg.pools.max(1);
    cfg.threads = cfg.pools.max(1);

    print_tf32_status();
    rlgymppo::clear_collect_stream_hook();
    rlgymppo::set_opponent_pick_hook(indococo_bot::setters::set_current_opponent);
    let rewards = read_rewards(&cfg.reward_config);
    init_from_default(true).expect("load collision meshes");
    let dev = device(&cfg.backend);
    indococo_bot::team::set_step_source(rlgymppo::cumulative_steps);
    if let Some(t) = &cfg.team {
        indococo_bot::obs::set_obs_shuffle(t.obs_shuffle && indococo_bot::obs::obs_team());
        if !t.mode_mix.is_empty() {
            let mix: Vec<(usize, f64)> = t
                .mode_mix
                .iter()
                .map(|(k, &p)| (k.parse().unwrap_or_else(|_| panic!("[team] mode_mix key {k:?}")), p))
                .filter(|&(_, p)| p > 0.0)
                .collect();
            indococo_bot::env::set_mode_mix(&mix);
        }
    }
    let memory = rlgymppo::Memory::load_from_dir(memory_dump)
        .unwrap_or_else(|e| panic!("load memory dump {}: {e}", memory_dump.display()));
    let phase = Phase {
        policy_lr: cfg.policy_lr,
        iterations: Some(1),
    };
    let (rewards, setters) = (rewards, cfg.state_setters.clone());
    let repeat: usize = std::env::var("LEARN_REPLAY_REPEAT")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1);
    let rewards_fn = rewards;
    for i in 0..repeat {
        // Reload the checkpoint and optimizer before every rep so each starts
        // from identical weights. Only rep 0 writes actor/critic/old_values;
        // every rep writes metrics_rep{i}.json.
        let mut learner = learner_config(&cfg, phase, dev.clone(), Vec::new(), Vec::new()).init(
            {
                let rewards = rewards_fn.clone();
                let setters = setters.clone();
                move |id| indococo_bot::env::create_env_for_game(&rewards, &setters, id)
            },
            default_adamw_optimizer(),
        );
        learner.load();
        let dest = if i == 0 {
            out_dir.to_path_buf()
        } else {
            out_dir.join(format!("_rep{i}"))
        };
        learner.learn_replay(&memory, seed, &dest);
        let metrics_src = dest.join("metrics.json");
        let metrics_dest = out_dir.join(format!("metrics_rep{i}.json"));
        if metrics_src != metrics_dest {
            std::fs::copy(&metrics_src, &metrics_dest)
                .unwrap_or_else(|e| panic!("copy {}: {e}", metrics_src.display()));
        } else {
            std::fs::copy(&metrics_src, out_dir.join("metrics_rep0.json"))
                .unwrap_or_else(|e| panic!("copy metrics_rep0: {e}"));
        }
    }
}

fn copy_dir(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let to = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &to)?;
        } else {
            std::fs::copy(entry.path(), &to)?;
        }
    }
    Ok(())
}

/// Newest numeric checkpoint directory, if the folder exists and holds one.
fn newest_checkpoint(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir).ok()?.flatten().filter_map(|e| {
        let name = e.file_name();
        let text = name.to_str()?;
        text.parse::<u64>().ok().map(|n| (n, e.path()))
    }).max_by_key(|(n, _)| *n).map(|(_, p)| p)
}

/// Four training shapes, plus the CPU league placement, each for `iters`
/// PPO updates. Checkpoints are written only under a fresh temp directory.
/// The newest checkpoint in the toml's `checkpoints` path is copied in
/// (read-only) so the step count and network match that run; a missing
/// folder starts from a fresh init. Prints one `SPEED` line per iteration.
/// Iteration 1 has overlap 0. Later iterations report how much of that
/// rollout's collection ran during the previous update.
/// CPU microbench of Nexto `infer`. `intra_threads = 0` leaves LibTorch's
/// default; the process-wide thread count is always printed. `parallel_callers`
/// threads call `infer` at once (2 mimics the two collector pools).
fn nf_bench(
    nexto_dir: &Path,
    team_size: usize,
    rows: usize,
    iters: usize,
    replicas: usize,
    intra_threads: usize,
    chunk_rows: usize,
    parallel_callers: usize,
) {
    use indococo_bot::env::create_env_sized;
    use indococo_bot::nectofam::{Kind, NfPolicy, ROW};
    use rlgymppo::ExternalPolicy;
    use std::time::Instant;

    assert!(
        team_size == 2 || team_size == 3,
        "team_size must be 2 or 3, got {team_size}"
    );
    assert!(rows > 0 && iters > 0, "rows and iters must be positive");
    init_from_default(true).expect("load collision meshes");
    if intra_threads > 0 {
        tch::set_num_threads(intra_threads as i32);
    }
    println!(
        "nf-bench dir={} team_size={team_size} rows={rows} iters={iters} replicas={} intra_threads={intra_threads} chunk_rows={chunk_rows} callers={} tch::get_num_threads()={}",
        nexto_dir.display(),
        replicas.max(1),
        parallel_callers.max(1),
        tch::get_num_threads()
    );
    let policy = NfPolicy::load_with(
        Kind::Nexto,
        nexto_dir,
        tch::Device::Cpu,
        0.0,
        replicas.max(1),
        chunk_rows,
    )
    .unwrap_or_else(|e| panic!("load nexto: {e}"));

    let mut obs = vec![0.0f32; rows * ROW];
    let mut mask = vec![true; 90];
    let mut env = create_env_sized(&RewardConfig::default(), &default_mix(), team_size);
    let (mut state, _, _) = env.reset();
    let mut rng = SmallRng::seed_from_u64(0x6e58_0b00);
    let mut filled = 0usize;
    while filled < rows {
        for car in 0..state.cars.len() {
            if filled >= rows {
                break;
            }
            let start = filled * ROW;
            policy.build(&state, car, &mut obs[start..start + ROW], &mut mask);
            filled += 1;
        }
        let actions: Vec<usize> = (0..state.cars.len())
            .map(|_| rng.random_range(0..90))
            .collect();
        let res = env.step(&state, &actions);
        state = res.state;
        if res.is_terminal || res.truncated {
            let (s, _, _) = env.reset();
            state = s;
        }
    }
    let dummy_masks = vec![true; rows];
    // Warmup.
    let _ = policy.infer(&obs, &dummy_masks, rows);

    let callers = parallel_callers.max(1);
    let mut times_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..callers {
                scope.spawn(|| {
                    let _ = policy.infer(&obs, &dummy_masks, rows);
                });
            }
        });
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let mut sorted = times_ms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let mean = times_ms.iter().sum::<f64>() / n as f64;
    println!(
        "nf-bench ms_per_round n={n} min={:.3} median={:.3} mean={:.3} max={:.3} callers={callers}",
        sorted[0],
        median,
        mean,
        sorted[n - 1]
    );
    for (i, ms) in times_ms.iter().enumerate() {
        println!("  iter {i} {ms:.3} ms");
    }
}

fn speed_variants() -> [(&'static str, bool, bool, LeagueBotsDevice); 7] {
    [
        ("off", false, false, LeagueBotsDevice::Default),
        ("async", true, false, LeagueBotsDevice::Default),
        ("async_prio", true, true, LeagueBotsDevice::Default),
        ("league_cuda", false, false, LeagueBotsDevice::Cuda),
        ("league_cpu", false, false, LeagueBotsDevice::Cpu),
        ("both", true, false, LeagueBotsDevice::Cuda),
        ("both_cpu", true, false, LeagueBotsDevice::Cpu),
    ]
}

fn parse_speed_variants(spec: Option<&str>) -> Vec<(&'static str, bool, bool, LeagueBotsDevice)> {
    let all = speed_variants();
    let Some(spec) = spec.filter(|s| !s.is_empty()) else {
        return all.to_vec();
    };
    spec.split(',')
        .map(|name| {
            let name = name.trim();
            all.iter()
                .copied()
                .find(|(n, _, _, _)| *n == name)
                .unwrap_or_else(|| panic!("unknown SPEED_VARIANTS entry {name:?}"))
        })
        .collect()
}

fn speed_bench_keep() -> bool {
    matches!(std::env::var("SPEED_BENCH_KEEP"), Ok(ref v) if v == "1")
}


/// Parse a train.toml and exit. Used to dry-run rendered launcher configs
/// without starting a trainer (no GPU, no env, no writes).
fn parse_config(path: &Path) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("parse-config: cannot read {}: {e}", path.display());
        std::process::exit(2);
    });
    let cfg: TrainConfig = toml::from_str(&text).unwrap_or_else(|e| {
        eprintln!("parse-config FAIL {}: {e}", path.display());
        std::process::exit(1);
    });
    println!(
        "parse-config ok path={} nf_intra_threads={} async_collect={} collect_stream_priority={} mask_upload={:?} pinned_upload={} critic_layers={:?} epochs={} policy_bf16={} critic_bf16={}",
        path.display(),
        cfg.nf_intra_threads,
        cfg.async_collect,
        cfg.collect_stream_priority,
        cfg.mask_upload,
        cfg.pinned_upload,
        cfg.critic_layers,
        cfg.epochs,
        cfg.policy_bf16,
        cfg.critic_bf16
    );
}

fn speed_bench(config: &Path, iters: u64) {
    assert!(iters > 0, "speed-bench needs at least one iteration");
    let text = std::fs::read_to_string(config).expect("read train config");
    unsafe { std::env::set_var("INDOCOCO_SPEED", "1"); }
    let variants = parse_speed_variants(std::env::var("SPEED_VARIANTS").ok().as_deref());
    println!(
        "speed-bench iters={iters} variants={} (iteration 1 overlap is 0; later lines are the overlapped collect)",
        variants.iter().map(|(n, _, _, _)| *n).collect::<Vec<_>>().join(",")
    );
    for (name, async_collect, collect_stream_priority, league) in variants {
        let mut cfg: TrainConfig = toml::from_str(&text).expect("parse train config");
        // temp_dir honors TMPDIR, which the scratch layout sets to speedup_work/tmp.
        let dir = std::env::temp_dir().join(format!(
            "indococo-speed-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("temp checkpoint dir");
        let live_checkpoints = cfg.checkpoints.clone();
        cfg.async_collect = async_collect;
        cfg.collect_stream_priority = collect_stream_priority;
        cfg.league_bots_device = league;
        cfg.iterations = iters;
        cfg.critic_warmup_steps = 0;
        cfg.save_every = u64::MAX / 4;
        cfg.checkpoints = dir.clone();
        if let Some(src) = newest_checkpoint(&live_checkpoints) {
            let dst = dir.join(src.file_name().unwrap_or_default());
            match copy_dir(&src, &dst) {
                Ok(()) => println!(
                    "VARIANT {name} resumed a read-only copy of {}",
                    src.display()
                ),
                Err(e) => println!(
                    "VARIANT {name} fresh init (copy {} failed: {e})",
                    src.display()
                ),
            }
        } else {
            println!(
                "VARIANT {name} fresh init (no checkpoint under {})",
                live_checkpoints.display()
            );
        }
        unsafe { std::env::set_var("INDOCOCO_METRICS", dir.join("metrics.jsonl")); }
        println!(
            "VARIANT {name} async_collect={async_collect} collect_stream_priority={collect_stream_priority} league_bots_device={league:?} dir={}",
            dir.display()
        );
        train_cfg(cfg);
        if speed_bench_keep() {
            println!("VARIANT {name} kept {}", dir.display());
        } else {
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// Copy `src` to `dst`, but do nothing when they are the same file.
/// `std::fs::copy` of a path onto itself opens the destination with O_TRUNC
/// first, so an in-place `widen-critic-extras a a` used to leave actor.bpk
/// at 0 bytes (KWI-34 arm B, 2026-11-29).
fn copy_file_unless_same(src: &Path, dst: &Path) {
    if src == dst {
        return;
    }
    if let (Ok(a), Ok(b)) = (std::fs::metadata(src), std::fs::metadata(dst)) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if a.dev() == b.dev() && a.ino() == b.ino() {
                return;
            }
        }
    }
    std::fs::copy(src, dst).unwrap_or_else(|e| {
        panic!("copy {} -> {}: {e}", src.display(), dst.display())
    });
}

/// `widen-critic-extras <src_ck> <dst_ck>`: copy actor and stats, widen the
/// critic's first layer by the process-wide critic extra width (zero-init
/// columns). If the critic is already wide, copy it. Prints WIDEN_CRITIC
/// and checks that V is identical at step 0 (zero extras vs the source).
fn widen_critic_extras(src: &Path, dst: &Path) {
    // KWI-34: `CRITIC_EXTRA_INPUTS=global_cars` (comma list) picks the extra
    // set for the CLI (role params do not change the width).
    if let Ok(names) = std::env::var("CRITIC_EXTRA_INPUTS") {
        let names: Vec<String> = names.split(',').map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect();
        indococo_bot::critic_extras::install(&names, Default::default());
    }
    let extra = indococo_bot::critic_extras::width();
    // The CLI is usually run before `train` installs extra_inputs. Default
    // to the TM12 set (width 10) when the process-wide config is still empty,
    // unless the caller set CRITIC_EXTRAS=0.
    let extra = if extra == 0 && std::env::var("CRITIC_EXTRAS").ok().as_deref() != Some("0") {
        10
    } else {
        extra
    };
    init_from_default(true).expect("load collision meshes");
    let dev = Device::flex();
    std::fs::create_dir_all(dst).expect("create dst");
    copy_file_unless_same(&src.join("actor.bpk"), &dst.join("actor.bpk"));
    if src.join("stats.toml") != dst.join("stats.toml") {
        let _ = std::fs::copy(src.join("stats.toml"), dst.join("stats.toml"));
    }
    let from = bpk_input_width(&src.join("critic.bpk")).expect("critic width");
    let to = obs_size() + extra;
    if extra == 0 || from == to {
        if src.join("critic.bpk") != dst.join("critic.bpk") {
            std::fs::copy(src.join("critic.bpk"), dst.join("critic.bpk")).expect("copy critic");
        }
        println!("WIDEN_CRITIC extra={extra} from={from} to={to} copied (no change)");
        return;
    }
    assert_eq!(from, obs_size(), "widen-critic-extras needs a {0}-wide critic, got {from}", obs_size());
    // critic.bpk is a Burnpack, not a safetensors file. Convert, widen the
    // first layer, and write a Burnpack back (writing raw safetensors as .bpk
    // would also fail to reload).
    let src_c = model_with_input(from, &dev)
        .critic
        .try_load_file(src.join("critic.bpk"))
        .expect("src critic");
    let mut st = SafetensorsStore::from_bytes(None);
    src_c.clone().save_into(&mut st).expect("critic to safetensors");
    let wide = widen_safetensors(&st.get_bytes().expect("safetensors bytes"), from, to);
    let mut st = SafetensorsStore::from_bytes(Some(wide));
    let mut dst_c = model_with_input(to, &dev).critic;
    dst_c.load_from(&mut st).expect("load widened critic");
    dst_c.clone().save_file(dst.join("critic.bpk")).expect("write critic");
    // Step-0 identity: source critic on obs equals widened critic on obs||zeros.
    let n = 8;
    let mut rows = Vec::with_capacity(n * from);
    for i in 0..n * from {
        rows.push(((i as f32) * 0.37).sin() * 0.8);
    }
    let x = Tensor::<2>::from_data(TensorData::new(rows.clone(), [n, from]), &dev);
    let mut wide_rows = Vec::with_capacity(n * to);
    for r in 0..n {
        wide_rows.extend_from_slice(&rows[r * from..(r + 1) * from]);
        wide_rows.extend(std::iter::repeat(0.0).take(extra));
    }
    let xw = Tensor::<2>::from_data(TensorData::new(wide_rows, [n, to]), &dev);
    let a = src_c.forward(x).into_data().try_to_vec::<f32>().expect("src v");
    let b = dst_c.forward(xw).into_data().try_to_vec::<f32>().expect("dst v");
    let maxdiff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max);
    println!("WIDEN_CRITIC extra={extra} from={from} to={to} step0_max_abs_value_diff={maxdiff}");
    assert!(maxdiff < 1e-5, "widened critic is not identical at step 0: {maxdiff}");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize| -> &str {
        args.get(i)
            .map_or_else(|| panic!("missing argument {i}"), String::as_str)
    };
    match arg(0) {
        "train" => train(Path::new(arg(1))),
        "distill-teacher" => distill_teacher(Path::new(arg(1))),
        "curr" => bc_cli::curr(&args[1..]),
        "normal-obs" => bc_cli::normal_obs(&args[1..]),
        #[cfg(feature = "ripple")]
        "v2-dagger" => v2_dagger::dagger(&args[1..]),
        "import" => import(Path::new(arg(1)), Path::new(arg(2))),
        "widen" => widen(Path::new(arg(1)), Path::new(arg(2))),
        "widen-team" => widen_team(Path::new(arg(1)), Path::new(arg(2))),
        "widen-pred" => widen_pred(Path::new(arg(1)), Path::new(arg(2))),
        "widen-v2e" => widen_v2e(Path::new(arg(1)), Path::new(arg(2))),
        "trace-v2f" => trace_v2f(Path::new(arg(1)), Path::new(arg(2)), Path::new(arg(3)), arg(4).parse().expect("decisions")),
        "widen-critic-extras" => widen_critic_extras(Path::new(arg(1)), Path::new(arg(2))),
        "export" => export(Path::new(arg(1)), Path::new(arg(2))),
        "record" => record(
            Path::new(arg(1)),
            Path::new(arg(2)),
            arg(3).parse().expect("steps"),
            args.get(4).map(Path::new),
        ),
        "snapshots" => snapshots(
            Path::new(arg(1)),
            Path::new(arg(2)),
            arg(3).parse().expect("steps"),
            arg(4).parse().expect("threads"),
            Path::new(arg(5)),
        ),
        "snapshots-pregoal" => snapshots_pregoal(
            Path::new(arg(1)),
            Path::new(arg(2)),
            arg(3).parse().expect("steps"),
            arg(4).parse().expect("threads"),
            Path::new(arg(5)),
        ),
        "rates" => rates(
            Path::new(arg(1)),
            Path::new(arg(2)),
            arg(3),
            arg(4).parse().expect("steps"),
            args.get(5).map_or(8, |t| t.parse().expect("threads")),
        ),
        "h2h" => h2h(
            Path::new(arg(1)),
            Path::new(arg(2)),
            arg(3).parse().expect("games"),
            args.get(4).map_or(8, |t| t.parse().expect("threads")),
        ),
        "bench-infer" => bench_infer(
            Path::new(arg(1)),
            arg(2).parse().expect("rows"),
            arg(3).parse().expect("iters"),
        ),
        "popoff" => popoff(
            Path::new(arg(1)),
            arg(2).parse().expect("episodes"),
            arg(3),
            args.get(4).map_or(1, |t| t.parse().expect("team size")),
        ),
        "chain-crosscheck" => chain_crosscheck(
            Path::new(arg(1)),
            arg(2).parse().expect("episodes"),
            args.get(3).map_or(1, |t| t.parse().expect("team size")),
        ),
        "chain-search" => chain_search_eval(
            Path::new(arg(1)),
            arg(2),
            arg(3).parse().expect("episodes"),
            arg(4).parse().expect("steps per episode"),
            match arg(5) {
                "search" => true,
                "policy" => false,
                m => panic!("mode search | policy, got {m}"),
            },
            args.get(6).map_or(1, |t| t.parse().expect("workers")),
            args.get(7).map_or(8, |t| t.parse().expect("pool threads")),
        ),
        "critic-gate" => critic_gate(&args[1..]),
        "planner-bench" => planner_bench(&args[1..]),
        "galactus-drill" => galactus_drill_eval(Path::new(arg(1)), arg(2), arg(3).parse().expect("episodes"), arg(4).parse().expect("threads")),
        "galactus-h2h" => galactus_h2h(
            Path::new(arg(1)),
            Path::new(arg(2)),
            arg(3).parse().expect("games"),
            args.get(4).map_or(8, |t| t.parse().expect("threads")),
            args.get(5).map(Path::new),
        ),
        // V2c: RocketGPU demo-credit smoke (src/sim_parity.rs); on a CUDA build the batch path is the CUDA kernel.
        "sim-parity" => match indococo_bot::sim_parity::supersonic_demo_check() {
            Ok(r) => println!("{r}SIM_PARITY OK"),
            Err(r) => {
                println!("{r}SIM_PARITY FAIL");
                std::process::exit(1);
            }
        },
        "megabyte-obs" => megabyte_obs(Path::new(arg(1)), Path::new(arg(2))),
        "megabyte-h2h" => megabyte_h2h(
            Path::new(arg(1)),
            Path::new(arg(2)),
            arg(3).parse().expect("games"),
            args.get(4).map_or(8, |t| t.parse().expect("threads")),
        ),
        "megabyte-logits" => megabyte_logits(Path::new(arg(1)), Path::new(arg(2))),
        "ripple-h2h" => ripple_h2h(
            Path::new(arg(1)),
            Path::new(arg(2)),
            arg(3).parse().expect("games"),
            args.get(4).map_or(8, |t| t.parse().expect("threads")),
            args.get(5).map(|s| s == "--idle-opponent").unwrap_or(false),
        ),
        "ripple-dump" => ripple_dump(
            Path::new(arg(1)),
            arg(2).parse().expect("steps"),
            Path::new(arg(3)),
        ),
        k @ ("nexto-h2h" | "necto-h2h") => nf_h2h(
            indococo_bot::nectofam::Kind::parse(k.trim_end_matches("-h2h")).expect("kind"),
            Path::new(arg(1)),
            Path::new(arg(2)),
            arg(3).parse().expect("games"),
            args.get(4).map_or(8, |t| t.parse().expect("threads")),
            args.get(5).map(Path::new),
        ),
        "parse-config" => parse_config(Path::new(arg(1))),
        "speed-bench" => speed_bench(Path::new(arg(1)), arg(2).parse().expect("iters")),
        "nf-bench" => nf_bench(
            Path::new(arg(1)),
            arg(2).parse().expect("team_size"),
            arg(3).parse().expect("rows"),
            arg(4).parse().expect("iters"),
            arg(5).parse().expect("replicas"),
            arg(6).parse().expect("intra_threads"),
            arg(7).parse().expect("chunk_rows"),
            arg(8).parse().expect("parallel_callers"),
        ),
        "learn-replay" => learn_replay(
            Path::new(arg(1)),
            Path::new(arg(2)),
            Path::new(arg(3)),
            Path::new(arg(4)),
            args.get(5).map_or(0, |s| s.parse().expect("seed")),
        ),
        "reinit-critic" => reinit_critic(
            Path::new(arg(1)),
            Path::new(arg(2)),
            arg(3),
            arg(4).parse().expect("seed"),
        ),
        "reward-audit" => reward_audit(
            Path::new(arg(1)),
            Path::new(arg(2)),
            Path::new(arg(3)),
            arg(4).parse().expect("steps"),
            args.get(5).map_or(6, |t| t.parse().expect("threads")),
        ),
        other => panic!("unknown mode {other:?}"),
    }
}

/// `galactus-h2h`: the candidate checkpoint (greedy) against the Rust
/// Galactus port, first goal wins, kickoff starts, both sides. Galactus holds
/// its previous controls for 7 ticks and applies the new action on the 8th,
/// as in the collector. With `dump`, worker 0 writes its first 4000 Galactus
/// decisions (raw state + Rust obs without slot shuffle + logits + action)
/// for `tools/galactus/parity.py`.
/// V2f2 eval: the kernel's running window-link counts `(trigger, raw)` per car (empty unless `INDOCOCO_V2E_OBS=1` or
/// `INDOCOCO_V2E_CHAIN=1` makes `Arena::v2e_cars` download them).
fn link_counts(arena: &rlgymppo::rlgym::rocketsim::Arena) -> Vec<(u32, u32)> {
    arena.v2e_cars().iter().map(|c| (c.v2f_links_trig, c.v2f_links_raw)).collect()
}

/// Kickoff-spawn seed of Galactus eval game `gid` of the worker seeded `seed`. `reset_to_random_kickoff` keeps only the
/// low 31 bits, so the worker seed sits above the game index and the result is checked distinct after the mask.
fn gal_kickoff_seed(seed: u64, gid: usize) -> u64 {
    ((seed << 20) ^ gid as u64 ^ 0x5eed_0000) & 0x7fff_ffff
}

/// V2g drill smoke / eval: `galactus-drill <ckpt> <musty|double_tap> <episodes> <threads>`, 1v1. The candidate defends,
/// the attacker is the drill's (Galactus playback for `handoff_s`, then the Rust port from INDOCOCO_GALACTUS_DIR; with
/// GDRILL_ATTACKER=playback the whole recorded path). GDRILL_PASSIVE=1 = defender sends no input (the port validation:
/// does the attack still land / score). Prints one JSON line: Drill/* rates (mean over episodes), per spot concede,
/// attack-hit timing vs the recorded hit, env steps / s.
/// V2g pop-off check (Emmett / Chiefs, 2026-12-07): `ckpt` self-play from `setter` (`kickoff` | `chain_seed`), greedy +
/// 3% random, deploy macro as h2h. Every dodge below z 150 from the rocked pose (1-2 wheels at the press tick, z < 40)
/// is logged with the press-tick pose (pre-tick wheels, per-wheel suspension compression, z, vz, roll, roll rate, pitch)
/// and its outcome: pop-off = max z > 40 within 12 ticks, cut at the next dodge. Links use the per-tick truth
/// (h2h_counters::TickLink); a link is `seeded` while its chain runs unbroken from a chain_seed spawn (cars 0 / 1; the
/// spawn counts as an armed landing), `mid` when the next dodge is a link too. Also the spawn pose after 0-3 ticks.
fn popoff(ckpt: &Path, episodes: usize, setter: &str, team_size: usize) {
    use indococo_bot::h2h_counters::{TICK_LAND_MAX, TICK_LINK_MAX};
    init_from_default(true).expect("load collision meshes");
    let kind = match setter {
        "kickoff" => indococo_bot::setters::SetterKind::Kickoff,
        "chain_seed" => indococo_bot::setters::SetterKind::ChainSeed(Default::default()),
        _ => panic!("setter kickoff | chain_seed"),
    };
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind }];
    let dev = Device::flex();
    let na = load_actor(ckpt, &dev);
    let mut nrng = SmallRng::seed_from_u64(4243);
    #[derive(Clone, Copy, Default)]
    struct Pose { w: usize, susp: [f32; 4], z: f32, vz: f32, roll: f32, roll_rate: f32, pitch: f32 }
    #[derive(Clone)]
    struct Ev { pose: Pose, link: bool, seeded: bool, mid: bool, max_z: f32, ticks: usize, done: bool }
    // shortcut: a link's "mid" flag only looks one dodge ahead (the next dodge links to it); fine for pop-off rates.
    #[derive(Default, Clone)]
    struct Car { prev_flipped: bool, dodge_air: bool, t: u64, dodge: Option<(u64, bool)>, armed: Option<u64>, chain_seeded: bool, open: Option<usize>, last_ev: Option<usize> }
    let pose = |arena: &rlgymppo::rlgym::rocketsim::Arena, v2e: &[rlgymppo::rlgym::rocketsim::ffi::RgV2eCar], i: usize| -> Pose {
        let st = arena.get_car_state(i);
        let m = st.phys.rot_mat;
        let (f, rt, u) = (m.x_axis, m.y_axis, m.z_axis);
        let susp = v2e.get(i).map_or([f32::NAN; 4], |c| c.susp_comp_uu);
        Pose { w: st.wheels_with_contact().iter().filter(|x| x.is_some()).count(), susp, z: st.phys.pos.z, vz: st.phys.vel.z,
            roll: (-rt.z).atan2(u.z).to_degrees(), roll_rate: st.phys.ang_vel.dot(f), pitch: f.z.clamp(-1.0, 1.0).asin().to_degrees() }
    };
    let mut evs: Vec<Ev> = Vec::new();
    let mut spawn: Vec<Vec<Pose>> = vec![Vec::new(); 4];
    let mut zero_wheel_presses = 0usize;
    let tick = indococo_bot::consts::TICK_SKIP as usize;
    for _ep in 0..episodes {
        let mut env = indococo_bot::env::create_env_sized(&RewardConfig::default(), &mix, team_size);
        let (mut state, mut obs, _) = env.reset();
        let n = state.cars.len();
        let seeded = setter == "chain_seed";
        let mut cars: Vec<Car> = (0..n).map(|i| Car { prev_flipped: env.arena.get_car_state(i).has_flipped, armed: (seeded && i < 2).then_some(0),
            chain_seeded: seeded && i < 2, ..Car::default() }).collect();
        let mut t_ep = 0usize;
        for _ in 0..(300 * 15) {
            let oa: Vec<&Vec<f32>> = obs.iter().collect();
            let acts: Vec<usize> = argmax_actions(&na, &oa, &dev)
                .into_iter()
                .map(|x| if nrng.random_bool(RATES_RANDOM_ACTION) { nrng.random_range(0..N_ACTIONS) } else { x })
                .collect();
            env.pre_step(&state, &acts);
            let rel = if rlgymppo::dash_macro::enabled() { rlgymppo::dash_macro::release(&mut env.arena) } else { Vec::new() };
            for k in 0..tick {
                let v2e = env.arena.v2e_cars();
                let pre: Vec<Pose> = (0..n).map(|i| pose(&env.arena, &v2e, i)).collect();
                if seeded && t_ep < 4 {
                    for i in 0..2.min(n) {
                        spawn[t_ep].push(pre[i]);
                    }
                }
                env.step_physics(1);
                t_ep += 1;
                if k == 0 && !rel.is_empty() {
                    rlgymppo::dash_macro::restore(&mut env.arena, &rel);
                }
                for i in 0..n {
                    let st = *env.arena.get_car_state(i);
                    let c = &mut cars[i];
                    c.t += 1;
                    let z = st.phys.pos.z;
                    if let Some(e) = c.open {
                        let ev = &mut evs[e];
                        ev.max_z = ev.max_z.max(z);
                        ev.ticks += 1;
                        if ev.ticks >= 12 {
                            ev.done = true;
                            c.open = None;
                        }
                    }
                    let w = st.wheels_with_contact().iter().filter(|x| x.is_some()).count();
                    if st.has_flipped && !c.prev_flipped {
                        if let Some(e) = c.open.take() {
                            evs[e].done = true; // cut at the next dodge
                        }
                        if z < 150.0 {
                            let link = c.armed.is_some_and(|a| c.t - a <= TICK_LINK_MAX);
                            if !link {
                                c.chain_seeded = false;
                            }
                            // the previous dodge's event is mid-chain when this dodge links to it
                            if let (true, Some(e)) = (link, c.last_ev) {
                                evs[e].mid = true;
                            }
                            c.last_ev = None;
                            let p = pre[i];
                            if p.w == 0 {
                                zero_wheel_presses += 1;
                            }
                            if (1..=2).contains(&p.w) && p.z < 40.0 {
                                evs.push(Ev { pose: p, link, seeded: link && c.chain_seeded, mid: false, max_z: z, ticks: 0, done: false });
                                c.open = Some(evs.len() - 1);
                                c.last_ev = Some(evs.len() - 1);
                            }
                            c.dodge = Some((c.t, link));
                        } else {
                            c.dodge = None;
                        }
                        c.armed = None;
                    }
                    c.prev_flipped = st.has_flipped;
                    if st.has_flipped && w < 3 {
                        c.dodge_air = true;
                    }
                    if c.dodge_air && w >= 3 && z < 40.0 {
                        c.dodge_air = false;
                        if let Some((t0, _)) = c.dodge.take() {
                            if c.t - t0 <= TICK_LAND_MAX {
                                c.armed = Some(c.t);
                            }
                        }
                    }
                    if c.armed.is_some_and(|a| c.t - a > TICK_LINK_MAX) {
                        c.armed = None;
                        c.chain_seeded = false;
                    }
                }
            }
            let res = env.post_step();
            if res.is_terminal || res.truncated {
                break;
            }
            (state, obs) = (res.state, res.obs);
        }
    }
    let group = |f: &dyn Fn(&Ev) -> bool| {
        let g: Vec<&Ev> = evs.iter().filter(|e| f(e)).collect();
        let nn = g.len().max(1) as f64;
        let mean = |h: &dyn Fn(&Ev) -> f64| g.iter().map(|e| h(e)).sum::<f64>() / nn;
        let mut wh = [0usize; 3];
        for e in &g {
            wh[e.pose.w.min(2)] += 1;
        }
        let susp: Vec<f64> = (0..4).map(|k| mean(&|e| e.pose.susp[k].into())).collect();
        serde_json::json!({"n": g.len(), "popoff_rate": g.iter().filter(|e| e.max_z > 40.0).count() as f64 / nn,
            "wheels_1_2": [wh[1], wh[2]], "z": mean(&|e| e.pose.z.into()), "vz": mean(&|e| e.pose.vz.into()),
            "abs_roll_deg": mean(&|e| e.pose.roll.abs().into()), "abs_roll_rate": mean(&|e| e.pose.roll_rate.abs().into()),
            "pitch_deg": mean(&|e| e.pose.pitch.into()),
            "susp_comp_uu": susp,
            "susp_max_uu": mean(&|e| e.pose.susp.iter().cloned().fold(0.0f32, f32::max).into())})
    };
    let sp: Vec<serde_json::Value> = spawn.iter().enumerate().map(|(t, ps)| {
        let nn = ps.len().max(1) as f64;
        let m = |h: &dyn Fn(&Pose) -> f64| ps.iter().map(|p| h(p)).sum::<f64>() / nn;
        let mut wh = [0usize; 5];
        for p in ps { wh[p.w.min(4)] += 1; }
        serde_json::json!({"tick": t, "n": ps.len(), "wheels": wh, "z": m(&|p| p.z.into()), "vz": m(&|p| p.vz.into()),
            "abs_roll_deg": m(&|p| p.roll.abs().into()), "pitch_deg": m(&|p| p.pitch.into()), "abs_roll_rate": m(&|p| p.roll_rate.abs().into())})
    }).collect();
    println!("{}", serde_json::json!({
        "a": ckpt, "setter": setter, "episodes": episodes, "team_size": team_size, "zero_wheel_dodges_below_150": zero_wheel_presses,
        "rocked_dodges": group(&|_| true), "links": group(&|e| e.link), "links_seeded": group(&|e| e.seeded),
        "links_natural": group(&|e| e.link && !e.seeded), "non_links": group(&|e| !e.link),
        "links_seeded_mid": group(&|e| e.seeded && e.mid), "links_natural_mid": group(&|e| e.link && !e.seeded && e.mid),
        "links_last": group(&|e| e.link && !e.mid),
        "spawn_pose": if setter == "chain_seed" { serde_json::Value::Array(sp) } else { serde_json::Value::Null },
    }));
}

/// V2g Stage 0 cross-check: `ckpt` self-play (kickoffs, greedy + 3% random as h2h, V2 1-tick release), every car
/// scored per physics tick with the Stage 0 truth (`chain_stage0::Truth` / `score`) and per 8-tick step with the h2h
/// proxy (`ReplayProxyDash`). Prints the totals and how many proxy links have a truth link within one step.
fn chain_crosscheck(ckpt: &Path, episodes: usize, team_size: usize) {
    use indococo_bot::chain_stage0::{score, Truth};
    use indococo_bot::rewards::chain_dash::ReplayProxyDash;
    init_from_default(true).expect("load collision meshes");
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0,
        kind: indococo_bot::setters::SetterKind::Kickoff }];
    let dev = Device::flex();
    let na = load_actor(ckpt, &dev);
    let mut nrng = SmallRng::seed_from_u64(4242);
    let tick = indococo_bot::consts::TICK_SKIP as usize;
    let (mut pd, mut pl, mut matched, mut car_ticks) = (0usize, 0usize, 0usize, 0usize);
    let mut runs = Vec::new();
    let mut examples = Vec::new();
    for ep in 0..episodes {
        let mut env = indococo_bot::env::create_env_sized(&RewardConfig::default(), &mix, team_size);
        let (mut state, mut obs, _) = env.reset();
        let n = state.cars.len();
        let mut truth: Vec<Truth> = (0..n).map(|i| Truth::new(&env.arena.get_car_state(i), false)).collect();
        let mut trace: Vec<Vec<(bool, bool)>> = vec![Vec::new(); n];
        let mut proxy = ReplayProxyDash::default();
        proxy.reset(&indococo_bot::state::StateView::from_game_state(&state));
        let mut plinks: Vec<Vec<usize>> = vec![Vec::new(); n];
        for _ in 0..(300 * 15) {
            let oa: Vec<&Vec<f32>> = obs.iter().collect();
            let acts: Vec<usize> = argmax_actions(&na, &oa, &dev)
                .into_iter()
                .map(|x| if nrng.random_bool(RATES_RANDOM_ACTION) { nrng.random_range(0..N_ACTIONS) } else { x })
                .collect();
            env.pre_step(&state, &acts);
            let rel = if rlgymppo::dash_macro::enabled() { rlgymppo::dash_macro::release(&mut env.arena) } else { Vec::new() };
            for k in 0..tick {
                env.step_physics(1);
                if k == 0 && !rel.is_empty() {
                    rlgymppo::dash_macro::restore(&mut env.arena, &rel);
                }
                for i in 0..n {
                    trace[i].push(truth[i].tick(&env.arena.get_car_state(i)));
                }
            }
            let res = env.post_step();
            for (i, e) in proxy.step(&indococo_bot::state::StateView::from_game_state(&res.state)).into_iter().enumerate() {
                pd += usize::from(e.dash);
                if e.link {
                    pl += 1;
                    plinks[i].push(trace[i].len() - 1);
                }
            }
            if res.is_terminal || res.truncated {
                break;
            }
            (state, obs) = (res.state, res.obs);
        }
        for i in 0..n {
            let r = score(&trace[i], false);
            car_ticks += trace[i].len();
            for &t in &plinks[i] {
                // the proxy sees a dodge at the end of the step it started in: a truth link starting in that step
                let hit = r.link_ticks.iter().any(|&s| s + tick > t && s <= t);
                matched += usize::from(hit);
                if examples.len() < 12 {
                    let lo = t.saturating_sub(60);
                    let ev: Vec<String> = (lo..=t.min(trace[i].len() - 1))
                        .filter(|&u| trace[i][u].0 || trace[i][u].1)
                        .map(|u| format!("{}{}", if trace[i][u].0 { "D" } else { "L" }, u as isize - t as isize))
                        .collect();
                    examples.push(format!("ep{ep} car{i} proxy link at tick {t}: truth link {hit}; events (D dodge / L landing, ticks rel.) {}", ev.join(" ")));
                }
            }
            runs.push(r);
        }
    }
    let (lpl, spl, med, ng) = indococo_bot::chain_stage0::summary(&runs);
    let sum = |f: fn(&indococo_bot::chain_stage0::Run) -> usize| runs.iter().map(f).sum::<usize>();
    let mins = car_ticks as f64 / 120.0 / 60.0;
    for e in &examples {
        eprintln!("{e}");
    }
    println!("{}", serde_json::json!({
        "a": ckpt, "episodes": episodes, "team_size": team_size, "car_minutes": mins,
        "proxy": {"dashes": pd, "links": pl, "links_per_car_min": pl as f64 / mins},
        "truth": {"landings": sum(|r| r.dash_landings), "armed": sum(|r| r.armed_counted), "links": sum(|r| r.armed_with_link),
            "wavedash_links": sum(|r| r.armed_with_strict), "links_per_car_min": sum(|r| r.armed_with_link) as f64 / mins,
            "links_per_armed": lpl, "wavedash_links_per_armed": spl, "median_gap": med, "chained_links": ng},
        "proxy_links_with_truth_link": matched,
    }));
}

/// Offline chain-search eval (Emmett 2026-12-10, src/chain_search.rs): `chain-search <ckpt> <kickoff|chain_seed>
/// <episodes> <steps per episode> <policy|search> [workers] [pool threads]`, 1v1, greedy + 3% random (as h2h), the
/// deploy macro's V2 1-tick release. `search`: every car runs a `chain_search::Ctl` (armed landing -> search on a
/// clone of the live arena, tick-level override until the link lands; a chain_seed spawn opens a window at tick 0);
/// `policy`: V2g2 alone. Scored per tick with the Stage 0 truth. Prints one JSON line: links per armed landing, chain
/// lengths, landing -> link and link start -> start ticks, link pop-off (z > 40 before landing / 48 ticks), link dodge
/// directions, and per-decision search ms on the pool and on 1 thread (every CHAIN_SEARCH_T1_EVERY-th decision,
/// default 10; the two plans must match).
fn chain_search_eval(ckpt: &Path, setter: &str, episodes: usize, steps: usize, search: bool, workers: usize, pool_n: usize) {
    init_from_default(true).expect("load collision meshes");
    let kind = match setter {
        "kickoff" => indococo_bot::setters::SetterKind::Kickoff,
        "chain_seed" => indococo_bot::setters::SetterKind::ChainSeed(Default::default()),
        _ => panic!("setter kickoff | chain_seed"),
    };
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind }];
    // CHAIN_SEARCH_AIR=1: the pre-landing air-roll search (also runs in "policy" mode off the chain search: no, search only)
    let air = search && std::env::var("CHAIN_SEARCH_AIR").is_ok_and(|v| v == "1");
    // CHAIN_SEARCH_ENTRY=1: the entry-dash search (dodge direction + timing when the policy starts a dash)
    let entry = search && std::env::var("CHAIN_SEARCH_ENTRY").is_ok_and(|v| v == "1");
    let t1_every: usize = std::env::var("CHAIN_SEARCH_T1_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
    // CHAIN_SEARCH_TEAM=n: cars per team (default 1). CHAIN_SEARCH_AB=1: only side A (alternating teams) searches, side B plays plain.
    let team_size: usize = std::env::var("CHAIN_SEARCH_TEAM").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let ab = std::env::var("CHAIN_SEARCH_AB").is_ok_and(|v| v == "1");
    let per = episodes.div_ceil(workers);
    let t0 = std::time::Instant::now();
    let parts: Vec<ChainSearchAcc> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..workers)
            .map(|w| {
                let mix = &mix;
                s.spawn(move || chain_search_worker(mix, ckpt, setter == "chain_seed", per, steps, search, air, entry, team_size, ab, pool_n, t1_every, 9100 + w as u64))
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    });
    let mut acc = ChainSearchAcc::default();
    for p in parts {
        acc.merge(p);
    }
    let (lpl, spl, _, _) = indococo_bot::chain_stage0::summary(&acc.runs);
    let sum = |f: fn(&indococo_bot::chain_stage0::Run) -> usize| acc.runs.iter().map(f).sum::<usize>();
    let mut lens: Vec<usize> = acc.runs.iter().flat_map(|r| r.chain_lens.iter().copied()).collect();
    lens.sort_unstable();
    let mut gaps: Vec<usize> = acc.runs.iter().flat_map(|r| r.gaps.iter().copied()).collect();
    gaps.sort_unstable();
    let window = rlgymppo::dash_macro::V2F_LINK_WINDOW_TICKS as usize;
    let mut l2l: Vec<usize> = acc.runs.iter().flat_map(|r| r.land_to_dodge.iter().copied().filter(|&d| d <= window)).collect();
    l2l.sort_unstable();
    let qu = |v: &[usize], p: f64| v.get(((v.len() as f64 - 1.0).max(0.0) * p).round() as usize).copied().map_or(f64::NAN, |x| x as f64);
    let qf = |v: &mut Vec<f64>, p: f64| {
        v.sort_by(f64::total_cmp);
        v.get(((v.len() as f64 - 1.0).max(0.0) * p).round() as usize).copied().unwrap_or(f64::NAN)
    };
    let n_links: usize = acc.link_dirs.iter().sum();
    let dirs: serde_json::Map<String, serde_json::Value> = indococo_bot::h2h_counters::TICK_DIRS
        .iter()
        .enumerate()
        .map(|(i, d)| ((*d).to_string(), serde_json::json!(acc.link_dirs[i] as f64 / n_links.max(1) as f64)))
        .collect();
    let mut chosen_dirs = [0usize; 5];
    let mut chosen_l2p: Vec<usize> = Vec::new();
    for &(l2p, dir, _, _) in &acc.chosen {
        let (p, r) = indococo_bot::chain_search::DIRS[dir];
        chosen_dirs[indococo_bot::h2h_counters::dodge_dir(-r, -p)] += 1;
        chosen_l2p.push(l2p);
    }
    chosen_l2p.sort_unstable();
    let mut rolls = [0usize; 3];
    for &(_, _, r, delay) in &acc.chosen {
        // a press with no wait (delay 0) has no roll input
        if delay > 0 {
            rolls[r] += 1;
        }
    }
    let car_min = acc.car_ticks as f64 / 120.0 / 60.0;
    let (mut am, mut pr, mut pp, mut ag) = (acc.air_ms.clone(), Vec::<f64>::new(), Vec::<f64>::new(), acc.air_gain.clone());
    for &(r, p, _) in &acc.pose {
        (pr.push(f64::from(r)), pp.push(f64::from(p)));
    }
    ag.sort_by(f32::total_cmp);
    let (mut em, mut eg) = (acc.entry_ms.clone(), acc.entry_gain.clone());
    eg.sort_by(f32::total_cmp);
    let lq = |f: fn(&(f32, f32, f32)) -> f32, p: f64| {
        let mut v: Vec<f32> = acc.land.iter().map(f).collect();
        v.sort_by(f32::total_cmp);
        v.get(((v.len() as f64 - 1.0).max(0.0) * p).round() as usize).copied()
    };
    let (mut tp, mut t1) = (acc.ms_pool.clone(), acc.ms_one.clone());
    println!("{}", serde_json::json!({
        "a": ckpt, "setter": setter, "mode": if search { "search" } else { "policy" }, "episodes": per * workers, "steps": steps,
        "car_minutes": car_min, "seconds": t0.elapsed().as_secs_f64(),
        "armed": sum(|r| r.armed_counted), "links": sum(|r| r.armed_with_link), "wavedash_links": sum(|r| r.armed_with_strict),
        "links_per_armed": lpl, "wavedash_links_per_armed": spl, "links_per_car_min": sum(|r| r.armed_with_link) as f64 / car_min.max(1e-9),
        "chains": lens.len(), "chain_mean": lens.iter().sum::<usize>() as f64 / lens.len().max(1) as f64,
        "chain_median": qu(&lens, 0.5), "chain_max": lens.last().copied().unwrap_or(0),
        "chain_hist_1_to_10plus": (1..=10).map(|k| lens.iter().filter(|&&l| if k == 10 { l >= 10 } else { l == k }).count()).collect::<Vec<_>>(),
        "land_to_link_p10_p50_p90": [qu(&l2l, 0.1), qu(&l2l, 0.5), qu(&l2l, 0.9)], "land_to_link_n": l2l.len(),
        "link_start_to_start_p10_p50_p90": [qu(&gaps, 0.1), qu(&gaps, 0.5), qu(&gaps, 0.9)], "chained_gaps_n": gaps.len(),
        "link_popoff": acc.link_pops as f64 / acc.link_n.max(1) as f64, "link_popoff_n": acc.link_n,
        "link_dirs": dirs,
        "ab": {"on": ab, "team_size": team_size, "games_a_win_b_win_draw": acc.games,
            "gate": {"on": indococo_bot::chain_search::gate().on, "intents": acc.gate_intents, "armed_ball_near_opp_closing_fast": acc.gate_why},
            "sides": acc.side.iter().map(|sd| {
                let mut ls: Vec<usize> = sd.runs.iter().flat_map(|r| r.chain_lens.iter().copied()).collect();
                ls.sort_unstable();
                serde_json::json!({"car_minutes": sd.car_ticks as f64 / 7200.0, "goals": sd.goals, "touch_steps": sd.touch_steps, "hard_steps": sd.hard_steps,
                    "armed": sd.runs.iter().map(|r| r.armed_counted).sum::<usize>(), "links": sd.runs.iter().map(|r| r.armed_with_link).sum::<usize>(),
                    "chains": ls.len(), "chain_len_sum": ls.iter().sum::<usize>(),
                    "pos_n_single_first_mid_last": sd.pos_n, "pos_pop": sd.pos_pop, "search_pos_n": sd.spos_n, "search_pos_pop": sd.spos_pop})
            }).collect::<Vec<_>>()},
        "landing": {"n": acc.land.len(), "vz_p10_p50_p90": [lq(|x| x.0, 0.1), lq(|x| x.0, 0.5), lq(|x| x.0, 0.9)],
            "abs_roll_rate_p10_p50_p90": [lq(|x| x.1, 0.1), lq(|x| x.1, 0.5), lq(|x| x.1, 0.9)], "abs_roll_deg_p10_p50_p90": [lq(|x| x.2, 0.1), lq(|x| x.2, 0.5), lq(|x| x.2, 0.9)]},
        "entry": {"on": entry, "decisions": acc.entry_dec, "moved": acc.entry_moved, "armed_cands_mean": acc.entry_armed_cands as f64 / acc.entry_dec.max(1) as f64,
            "gain_p10_p50_p90": [eg.get(eg.len() / 10), eg.get(eg.len() / 2), eg.get(eg.len() * 9 / 10)], "ms_p50": qf(&mut em, 0.5), "ms_p99": qf(&mut em, 0.99)},
        "air": {"on": air, "decisions": acc.air_dec, "moved": acc.air_moved, "gain_p10_p50_p90": [ag.get(ag.len() / 10), ag.get(ag.len() / 2), ag.get(ag.len() * 9 / 10)],
            "ms_p50": qf(&mut am, 0.5), "ms_p99": qf(&mut am, 0.99),
            "pose_n": acc.pose.len(), "pose_ok": acc.pose.iter().filter(|p| p.2).count() as f64 / acc.pose.len().max(1) as f64,
            "pose_roll_p10_p50_p90": [qf(&mut pr.clone(), 0.1), qf(&mut pr, 0.5), 0.0], "pose_pitch_p10_p50_p90": [qf(&mut pp.clone(), 0.1), qf(&mut pp, 0.5), 0.0]},
        "search": {"decisions": acc.ms_pool.len(), "link_decisions": acc.link_decisions, "presses": acc.chosen.len(),
            "valid_cands_mean": acc.valid as f64 / acc.ms_pool.len().max(1) as f64, "rearmed_cands_mean": acc.rearmed as f64 / acc.ms_pool.len().max(1) as f64,
            "pressed_land_to_press_p10_p50_p90": [qu(&chosen_l2p, 0.1), qu(&chosen_l2p, 0.5), qu(&chosen_l2p, 0.9)],
            "pressed_dirs_fwd_fwddiag_side_back": &chosen_dirs[..4], "pressed_wait_roll_0_m1_p1_after_a_wait": rolls,
            "pool_threads": pool_n, "ms_pool_p50": qf(&mut tp, 0.5), "ms_pool_p99": qf(&mut tp, 0.99), "ms_pool_max": tp.last().copied().unwrap_or(f64::NAN),
            "ms_1thread_n": acc.ms_one.len(), "ms_1thread_p50": qf(&mut t1, 0.5), "ms_1thread_p99": qf(&mut t1, 0.99),
            "plan_mismatch_1_vs_pool": acc.mismatch,
            "search_links": acc.search_links, "search_link_popoff": acc.search_link_pops as f64 / acc.search_links.max(1) as f64,
            "first_decisions": acc.first_dec, "first_decisions_with_valid_link": acc.first_dec_valid as f64 / acc.first_dec.max(1) as f64,
            "decisions_with_valid_link": acc.dec_valid as f64 / acc.ms_pool.len().max(1) as f64, "ms_cold_scratch_build": acc.ms_cold},
    }));
}

/// Per-side A/B counters (side 0 = the searched side A, side 1 = plain B; a plain run puts every car on side 0).
#[derive(Default)]
struct SideAcc {
    runs: Vec<indococo_bot::chain_stage0::Run>,
    car_ticks: usize,
    /// 8-tick steps with a ball touch by a car of this side / of those with the ball >= 2300 uu/s after the step.
    touch_steps: usize,
    hard_steps: usize,
    goals: usize,
    /// Links / pop-offs by chain position (0 single, 1 first of a longer chain, 2 mid, 3 last of a longer chain), all
    /// links and search presses.
    pos_n: [usize; 4],
    pos_pop: [usize; 4],
    spos_n: [usize; 4],
    spos_pop: [usize; 4],
}

#[derive(Default)]
struct ChainSearchAcc {
    side: [SideAcc; 2],
    /// A wins / B wins / draws (A/B only).
    games: [usize; 3],
    /// Entry-gate counters: dash intents seen / by gate verdict (0 armed, 1 ball near, 2 opponent closing).
    gate_intents: usize,
    gate_why: [usize; 4],
    runs: Vec<indococo_bot::chain_stage0::Run>,
    car_ticks: usize,
    link_n: usize,
    link_pops: usize,
    link_dirs: [usize; 5],
    /// Search presses: (ticks from the window's landing to the press, dir, wait roll, delay from its decision).
    chosen: Vec<(usize, usize, usize, usize)>,
    link_decisions: usize,
    valid: usize,
    rearmed: usize,
    ms_pool: Vec<f64>,
    ms_one: Vec<f64>,
    /// Links started by a search press / of those, popped off (z > 40 before landing / 48 ticks).
    search_links: usize,
    search_link_pops: usize,
    /// First decisions of a window (age 0) / with >= 1 valid link candidate; all decisions with >= 1 valid candidate.
    first_dec: usize,
    first_dec_valid: usize,
    dec_valid: usize,
    /// Decisions that built the scratch arenas (first on the pool / first on 1 thread per worker).
    ms_cold: Vec<f64>,
    mismatch: usize,
    /// Air search: decisions / that moved off the policy / pose-score gain over keeping / ms per decision (not the cold one).
    air_dec: usize,
    air_moved: usize,
    air_gain: Vec<f32>,
    air_ms: Vec<f64>,
    /// (|roll|, pitch, is Titan's pose) AIR_SETTLE ticks after every armed landing.
    pose: Vec<(f32, f32, bool)>,
    /// Entry search: decisions / that moved off the policy's dash / armed candidates / pose-score gain / ms per decision.
    entry_dec: usize,
    entry_moved: usize,
    entry_armed_cands: usize,
    entry_gain: Vec<f32>,
    entry_ms: Vec<f64>,
    /// (vz, |roll rate| rad/s, |roll| deg) at every armed landing tick.
    land: Vec<(f32, f32, f32)>,
}

impl ChainSearchAcc {
    fn merge(&mut self, o: Self) {
        for sd in 0..2 {
            let (a, b) = (&mut self.side[sd], &o.side[sd]);
            a.runs.extend(b.runs.iter().cloned());
            (a.car_ticks, a.touch_steps, a.hard_steps, a.goals) = (a.car_ticks + b.car_ticks, a.touch_steps + b.touch_steps, a.hard_steps + b.hard_steps, a.goals + b.goals);
            for k in 0..4 {
                a.pos_n[k] += b.pos_n[k];
                a.pos_pop[k] += b.pos_pop[k];
                a.spos_n[k] += b.spos_n[k];
                a.spos_pop[k] += b.spos_pop[k];
            }
        }
        for k in 0..3 {
            self.games[k] += o.games[k];
        }
        for k in 0..4 {
            self.gate_why[k] += o.gate_why[k];
        }
        self.gate_intents += o.gate_intents;
        self.runs.extend(o.runs);
        self.car_ticks += o.car_ticks;
        self.link_n += o.link_n;
        self.link_pops += o.link_pops;
        for i in 0..5 {
            self.link_dirs[i] += o.link_dirs[i];
        }
        self.chosen.extend(o.chosen);
        self.link_decisions += o.link_decisions;
        self.valid += o.valid;
        self.rearmed += o.rearmed;
        self.ms_pool.extend(o.ms_pool);
        self.ms_one.extend(o.ms_one);
        self.ms_cold.extend(o.ms_cold);
        self.search_links += o.search_links;
        self.search_link_pops += o.search_link_pops;
        self.first_dec += o.first_dec;
        self.first_dec_valid += o.first_dec_valid;
        self.dec_valid += o.dec_valid;
        self.mismatch += o.mismatch;
        self.air_dec += o.air_dec;
        self.air_moved += o.air_moved;
        self.air_gain.extend(o.air_gain);
        self.air_ms.extend(o.air_ms);
        self.pose.extend(o.pose);
        self.entry_dec += o.entry_dec;
        self.entry_moved += o.entry_moved;
        self.entry_armed_cands += o.entry_armed_cands;
        self.entry_gain.extend(o.entry_gain);
        self.entry_ms.extend(o.entry_ms);
        self.land.extend(o.land);
    }
}

#[allow(clippy::too_many_arguments)]
fn chain_search_worker(
    mix: &[WeightedSetter], ckpt: &Path, seeded: bool, episodes: usize, steps: usize, search: bool, air: bool, entry: bool, team_size: usize, a_only: bool, pool_n: usize, t1_every: usize, seed: u64,
) -> ChainSearchAcc {
    use indococo_bot::chain_search::{AIR_EVERY, AirCand, Ctl, ENTRY_HORIZON, EntryCand, Scratch, Want, air_ctl, air_trigger, entry_ctl, plan, plan_air, plan_entry, pose_deg, pose_ok};
    use indococo_bot::chain_stage0::{Truth, WAVEDASH, score};
    use rlgymppo::rlgym::rocketsim::CarControls;
    let dev = Device::flex();
    let na = load_actor(ckpt, &dev);
    let mut nrng = SmallRng::seed_from_u64(seed);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(pool_n).build().expect("pool");
    let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool1");
    let (mut scratch, mut scratch1) = (Scratch::default(), Scratch::default());
    let tick = indococo_bot::consts::TICK_SKIP as usize;
    let mut acc = ChainSearchAcc::default();
    let mut n_dec = 0usize;
    let mut t1_built = false;
    for _ep in 0..episodes {
        let mut env = indococo_bot::env::create_env_sized(&RewardConfig::default(), mix, team_size);
        let (mut state, mut obs, _) = env.reset();
        let n = state.cars.len();
        // A/B: the searched side alternates every episode (a_only); otherwise every car searches (side 0 = all)
        let a_team = if a_only { (_ep % 2) as u8 } else { 0 };
        let teams: Vec<u8> = state.cars.iter().map(|(ci, _)| ci.team as u8).collect();
        let srch: Vec<bool> = (0..n).map(|i| search && (!a_only || teams[i] == a_team)).collect();
        let side_of = |i: usize| if a_only { usize::from(teams[i] != a_team) } else { 0 };
        let (mut touch_steps, mut hard_steps, mut goal_team) = ([0usize; 2], [0usize; 2], None::<u8>);
        let mut truth: Vec<Truth> = (0..n).map(|i| Truth::new(env.arena.get_car_state(i), false)).collect();
        let mut trace: Vec<Vec<(bool, bool)>> = vec![Vec::new(); n];
        let mut zs: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut dirs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut last_start: Vec<Option<usize>> = vec![None; n];
        let mut ctl: Vec<Ctl> = vec![Ctl::default(); n];
        let mut over = vec![false; n];
        let mut win_open: Vec<Option<usize>> = vec![None; n];
        let mut search_starts: Vec<Vec<usize>> = vec![Vec::new(); n];
        // air-roll search: the held candidate (cand, decision tick, base controls) / ticks at which an armed landing's pose is read
        let mut air_cmd: Vec<Option<(Option<AirCand>, usize, CarControls)>> = vec![None; n];
        let mut pose_at: Vec<Vec<usize>> = vec![Vec::new(); n];
        // entry-dash search: the held plan (cand, decision tick, policy controls)
        let mut entry_cmd: Vec<Option<(Option<EntryCand>, usize, CarControls)>> = vec![None; n];
        if search && seeded {
            // shortcut: decisions start at tick 1, so tick 0 runs the policy's first action; fine for a 1-tick lag.
            for (i, c) in ctl.iter_mut().enumerate().take(2.min(n)) {
                // the spawn is the armed landing (trace tick 0); the first actionable tick is 1
                c.open(1);
                win_open[i] = Some(1);
            }
        }
        for _ in 0..steps {
            let oa: Vec<&Vec<f32>> = obs.iter().collect();
            let acts: Vec<usize> = argmax_actions(&na, &oa, &dev)
                .into_iter()
                .map(|x| if nrng.random_bool(RATES_RANDOM_ACTION) { nrng.random_range(0..N_ACTIONS) } else { x })
                .collect();
            env.pre_step(&state, &acts);
            let pol: Vec<CarControls> = (0..n).map(|i| *env.arena.get_car_controls(i)).collect();
            let rel = if rlgymppo::dash_macro::enabled() { rlgymppo::dash_macro::release(&mut env.arena) } else { Vec::new() };
            for k in 0..tick {
                let t = trace[0].len();
                if search {
                    for i in 0..n {
                        if !srch[i] {
                            continue;
                        }
                        // a dash intent: the macro is releasing a held jump (held), or a fresh dodge press right after a floor jump
                        let (held, fresh) = {
                            let (cs, now) = (env.arena.get_car_state(i), &pol[i]);
                            let dodge = now.pitch <= 0.0 && now.pitch.abs() + now.yaw.abs() + now.roll.abs() >= rlgymppo::dash_macro::DODGE_DEADZONE;
                            (
                                rel.iter().any(|&(c, _)| c == i),
                                now.jump && dodge && !cs.prev_controls().jump && cs.has_jumped && !cs.has_flipped && !cs.has_double_jumped && !cs.is_on_ground() && !cs.is_demoed && cs.phys.pos.z < rlgymppo::dash_macro::MAX_Z,
                            )
                        };
                        let mut armed_gate = true;
                        if entry && k == 0 && (held || fresh) && entry_cmd[i].is_none_or(|(_, t0, _)| t >= t0 + ENTRY_HORIZON) {
                            // Emmett's arming gate (CHAIN_SEARCH_GATE=1): far from the ball, no opponent closing on it
                            let opps: Vec<_> = (0..n).filter(|&j| teams[j] != teams[i]).map(|j| { let p = env.arena.get_car_state(j).phys; (p.pos, p.vel) }).collect();
                            let why = indococo_bot::chain_search::gate_block(&indococo_bot::chain_search::gate(), { let c = env.arena.get_car_state(i).phys; (c.pos, c.vel) }, { let b = env.arena.get_ball_state().phys; (b.pos, b.vel) }, &opps);
                            acc.gate_intents += 1;
                            acc.gate_why[usize::from(why)] += 1;
                            armed_gate = why == 0;
                        }
                        if entry && armed_gate && k == 0 && (held || fresh) && entry_cmd[i].is_none_or(|(_, t0, _)| t >= t0 + ENTRY_HORIZON) {
                            let c0 = std::time::Instant::now();
                            let ep = plan_entry(&env.arena, i, pol[i], held, &pool, &mut scratch);
                            let ms = c0.elapsed().as_secs_f64() * 1e3;
                            if acc.entry_dec > 0 { acc.entry_ms.push(ms) }
                            acc.entry_dec += 1;
                            acc.entry_moved += usize::from(ep.cand.is_some());
                            acc.entry_armed_cands += ep.n_armed;
                            acc.entry_gain.push(ep.score - ep.noop);
                            entry_cmd[i] = Some((ep.cand, t, pol[i]));
                        }
                        if let Some((Some(c), t0, base)) = entry_cmd[i]
                            && t < t0 + ENTRY_HORIZON
                        {
                            env.arena.set_car_controls(i, entry_ctl(c, t - t0, &base));
                            over[i] = true;
                            continue;
                        }
                        if air && air_trigger(env.arena.get_car_state(i)) {
                            if air_cmd[i].is_none_or(|(_, t0, _)| t >= t0 + AIR_EVERY) {
                                let c0 = std::time::Instant::now();
                                let ap = plan_air(&env.arena, i, pol[i], &pool, &mut scratch);
                                let ms = c0.elapsed().as_secs_f64() * 1e3;
                                if acc.air_dec > 0 { acc.air_ms.push(ms) }
                                acc.air_dec += 1;
                                acc.air_moved += usize::from(ap.cand.is_some());
                                acc.air_gain.push(ap.score - ap.noop);
                                air_cmd[i] = Some((ap.cand, t, pol[i]));
                            }
                            let (cand, t0, base) = air_cmd[i].expect("air cmd");
                            if let Some(c) = cand {
                                env.arena.set_car_controls(i, air_ctl(c, t - t0, &base));
                                over[i] = true;
                                continue;
                            }
                        } else {
                            air_cmd[i] = None;
                        }
                        let mut w = ctl[i].want(t);
                        if let Want::Plan(md) = w {
                            let c0 = std::time::Instant::now();
                            let p = plan(&env.arena, i, pol[i], md, &pool, &mut scratch);
                            // the first decision builds the scratch arenas (one-off clones): timed apart
                            let ms = c0.elapsed().as_secs_f64() * 1e3;
                            if n_dec == 0 { acc.ms_cold.push(ms) } else { acc.ms_pool.push(ms) }
                            n_dec += 1;
                            if n_dec % t1_every.max(1) == 0 {
                                let c1 = std::time::Instant::now();
                                let p1 = plan(&env.arena, i, pol[i], md, &pool1, &mut scratch1);
                                let ms = c1.elapsed().as_secs_f64() * 1e3;
                                if t1_built { acc.ms_one.push(ms) } else { acc.ms_cold.push(ms) }
                                t1_built = true;
                                acc.mismatch += usize::from(p1 != p);
                            }
                            (acc.valid, acc.rearmed) = (acc.valid + p.n_valid, acc.rearmed + p.n_rearmed);
                            acc.link_decisions += usize::from(p.link.is_some());
                            acc.dec_valid += usize::from(p.n_valid > 0);
                            if md + 1 == indococo_bot::chain_search::LINK_WINDOW {
                                acc.first_dec += 1;
                                acc.first_dec_valid += usize::from(p.n_valid > 0);
                            }
                            ctl[i].decide(t, &p, pol[i]);
                            w = ctl[i].want(t);
                        }
                        match w {
                            Want::Ctl(c) => {
                                env.arena.set_car_controls(i, c);
                                over[i] = true;
                            }
                            _ => {
                                if over[i] {
                                    env.arena.set_car_controls(i, pol[i]);
                                }
                                over[i] = false;
                            }
                        }
                    }
                }
                env.step_physics(1);
                if k == 0 && !rel.is_empty() {
                    // overridden cars get their search controls again before the next tick
                    rlgymppo::dash_macro::restore(&mut env.arena, &rel);
                }
                for i in 0..n {
                    let st = *env.arena.get_car_state(i);
                    let (s, l) = truth[i].tick(&st);
                    let tt = trace[i].len();
                    if s {
                        last_start[i] = Some(tt);
                        let tq = st.flip_rel_torque;
                        dirs[i].push(indococo_bot::h2h_counters::dodge_dir(tq.x, tq.y));
                        if search && ctl[i].commit.is_some() && win_open[i].is_some() {
                            let (c, _) = ctl[i].commit.expect("commit");
                            acc.chosen.push((tt + 1 - win_open[i].expect("win"), c.dir, c.roll, c.delay));
                            search_starts[i].push(tt);
                        }
                    } else {
                        dirs[i].push(usize::MAX);
                    }
                    let armed = l && last_start[i].is_some_and(|s0| tt - s0 <= WAVEDASH);
                    if l {
                        last_start[i] = None;
                    }
                    if l {
                        entry_cmd[i] = None;
                    }
                    if armed {
                        pose_at[i].push(tt + indococo_bot::chain_search::AIR_SETTLE);
                        acc.land.push((st.phys.vel.z, st.phys.ang_vel.dot(st.phys.rot_mat.x_axis).abs(), pose_deg(&st).0));
                    }
                    if pose_at[i].first() == Some(&tt) {
                        pose_at[i].remove(0);
                        let (roll, pitch) = pose_deg(&st);
                        acc.pose.push((roll, pitch, pose_ok(&st)));
                    }
                    trace[i].push((s, l));
                    zs[i].push(st.phys.pos.z);
                    if search && srch[i] {
                        ctl[i].observe(tt + 1, s, l, armed);
                        if l {
                            win_open[i] = armed.then_some(tt + 1);
                        } else if s {
                            win_open[i] = None;
                        }
                    }
                }
                if seeded && trace[0].len() == 1 {
                    for tr in trace.iter_mut().take(2.min(n)) {
                        tr[0].1 = true;
                    }
                }
            }
            let res = env.post_step();
            {
                let view = env.get_shared_info().view(&res.state);
                let fast = res.state.ball.phys.vel.length() >= 2300.0;
                for (i, c) in view.cars.iter().enumerate() {
                    if c.ball_touches > 0 {
                        touch_steps[side_of(i)] += 1;
                        hard_steps[side_of(i)] += usize::from(fast);
                    }
                }
                if res.is_terminal && res.state.is_ball_scored() {
                    goal_team = Some(u8::from(res.state.ball.phys.pos.y < 0.0)); // y > 0 = blue (team 0) scored
                }
            }
            if res.is_terminal || res.truncated {
                break;
            }
            (state, obs) = (res.state, res.obs);
        }
        for sd in 0..2 {
            acc.side[sd].touch_steps += touch_steps[sd];
            acc.side[sd].hard_steps += hard_steps[sd];
        }
        if a_only {
            match goal_team {
                Some(g) if g == a_team => { acc.side[0].goals += 1; acc.games[0] += 1 }
                Some(_) => { acc.side[1].goals += 1; acc.games[1] += 1 }
                None => acc.games[2] += 1,
            }
        }
        for i in 0..n {
            let r = score(&trace[i], seeded && i < 2);
            acc.car_ticks += trace[i].len();
            acc.side[side_of(i)].car_ticks += trace[i].len();
            for (kk, &s0) in r.link_ticks.iter().enumerate() {
                let end = (s0 + 48).min(trace[i].len());
                let land = (s0 + 1..end).find(|&u| trace[i][u].1).unwrap_or(end);
                let pop = zs[i][s0..land].iter().any(|&z| z > 40.0);
                acc.link_n += 1;
                acc.link_pops += usize::from(pop);
                let (sd, pos) = (side_of(i), usize::from(r.link_pos.get(kk).copied().unwrap_or(0)));
                acc.side[sd].pos_n[pos] += 1;
                acc.side[sd].pos_pop[pos] += usize::from(pop);
                if search_starts[i].contains(&s0) {
                    acc.search_links += 1;
                    acc.search_link_pops += usize::from(pop);
                    acc.side[sd].spos_n[pos] += 1;
                    acc.side[sd].spos_pop[pos] += usize::from(pop);
                }
                if let Some(&d) = dirs[i].get(s0).filter(|&&d| d < 5) {
                    acc.link_dirs[d] += 1;
                }
            }
            acc.side[side_of(i)].runs.push(r.clone());
            acc.runs.push(r);
        }
    }
    acc
}

/// One critic's values for a batch of observations (the forward the trainer's value head runs; the output is the
/// return-normalized value, so only its ordering is meaningful across checkpoints).
fn critic_values(net: &Net, obs: &[&Vec<f32>], dev: &Device) -> Vec<f32> {
    let flat: Vec<f32> = obs.iter().flat_map(|o| o.iter().copied()).collect();
    let x = Tensor::<2>::from_data(TensorData::new(flat, [obs.len(), obs_size()]), dev);
    net.forward(x).into_data().try_to_vec::<f32>().expect("values")
}

/// Offline critic gate (Emmett's 1 s planner spec, 2026-12-10): `critic-gate <actor ckpt> <critic A ckpt> <critic B ckpt>
/// <mode> <episodes> <workers> <out.csv>`; modes `selfplay-kickoff`, `selfplay-default` (default setter mix) and
/// `drill-musty`, `drill-double_tap` (Galactus drill from the replay seed banks, offsets in CRITIC_GATE_OFFSETS,
/// "actual" spot only without noise when CRITIC_GATE_ACTUAL=1, else the default spot mix). The actor (greedy + 3% random
/// as h2h, deploy macro) plays every car; both critics are read on every CRITIC_GATE_STRIDE-th step (selfplay, default
/// 3) or every step (drill) for every car (drill: the defender). Rows carry the state, both values and the goal /
/// episode-end ticks so `tools/critic_gate.py` can label any window. Read-only: no training, no weights written.
fn critic_gate(args: &[String]) {
    use rlgymppo::CriticExtraProvider as _;
    init_from_default(true).expect("load collision meshes");
    let (actor_p, ca_p, cb_p, mode) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]), PathBuf::from(&args[2]), args[3].as_str());
    let episodes: usize = args[4].parse().expect("episodes");
    let workers: usize = args[5].parse().expect("workers");
    let out = PathBuf::from(&args[6]);
    let stride: usize = std::env::var("CRITIC_GATE_STRIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(3).max(1);
    let team_size: usize = std::env::var("INDOCOCO_TEAM_SIZE").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    // CRITIC_GATE_STEPS: steps per episode (default: the whole episode); CRITIC_GATE_BOTH=1: drill rows for the attacker too;
    // CRITIC_GATE_DIR: drill seed bank dir (<set>_seeds.csv + <set>_paths.csv), e.g. the real shot / goal states.
    let max_steps: usize = std::env::var("CRITIC_GATE_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(300 * 15 / (indococo_bot::consts::TICK_SKIP as usize).max(1) * 8);
    let both = std::env::var("CRITIC_GATE_BOTH").is_ok_and(|v| v == "1");
    let drill_set = mode.strip_prefix("drill-").map(str::to_owned);
    let kind = match (&drill_set, mode) {
        (Some(set), _) => {
            let attacker = if std::env::var("GDRILL_ATTACKER").as_deref() == Ok("playback") { indococo_bot::galactus_drill::Attacker::Playback } else { indococo_bot::galactus_drill::Attacker::Galactus };
            if attacker == indococo_bot::galactus_drill::Attacker::Galactus {
                assert!(indococo_bot::galactus_drill::port_available(), "set INDOCOCO_GALACTUS_DIR");
            }
            let mut d = indococo_bot::galactus_drill::GalactusDrill { set: set.clone(), attacker, dir: std::env::var("CRITIC_GATE_DIR").ok(), ..Default::default() };
            if let Ok(o) = std::env::var("CRITIC_GATE_OFFSETS") {
                d.offsets = o.split(',').map(|x| x.parse().expect("offset")).collect();
            }
            if std::env::var("CRITIC_GATE_ACTUAL").is_ok_and(|v| v == "1") {
                d.spots = indococo_bot::galactus_drill::Spots { actual: 1.0, goal_line: 0.0, back_post: 0.0, shadow_back: 0.0, front_post: 0.0, backboard_read: 0.0, upfield: 0.0, late_side: 0.0 };
                (d.pos_noise, d.vel_noise, d.mirror) = (0.0, 0.0, 0.0);
            }
            Some(indococo_bot::setters::SetterKind::GalactusDrill(d))
        }
        (None, "selfplay-kickoff") => Some(indococo_bot::setters::SetterKind::Kickoff),
        (None, "selfplay-default") => None,
        _ => panic!("mode selfplay-kickoff | selfplay-default | drill-<set>"),
    };
    let mix: Vec<WeightedSetter> = match kind {
        Some(k) => vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind: k }],
        None => indococo_bot::setters::default_mix(),
    };
    let file = std::sync::Mutex::new(std::io::BufWriter::new(std::fs::File::create(&out).expect("out csv")));
    let per = episodes.div_ceil(workers);
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for w in 0..workers {
            let (mix, file, drill_set, actor_p, ca_p, cb_p) = (&mix, &file, &drill_set, &actor_p, &ca_p, &cb_p);
            s.spawn(move || {
                use std::io::Write as _;
                let dev = Device::flex();
                let na = load_actor(actor_p, &dev);
                let ca = load_net_any(&ca_p.join("critic.bpk"), NetKind::Critic, &dev).expect("critic A");
                let cb = load_net_any(&cb_p.join("critic.bpk"), NetKind::Critic, &dev).expect("critic B");
                let mut nrng = SmallRng::seed_from_u64(31_000 + w as u64);
                let tick = indococo_bot::consts::TICK_SKIP as usize;
                for ep in 0..per {
                    let epid = w * per + ep;
                    let mut env = indococo_bot::env::create_env_sized(&RewardConfig::default(), mix, team_size);
                    let (mut state, mut obs, _) = env.reset();
                    let n = state.cars.len();
                    let mut rows: Vec<(String, u64, usize)> = Vec::new(); // (csv prefix, tick, car)
                    let (mut goal_tick, mut goal_team) = (-1i64, -1i32);
                    let mut end_tick = 0u64;
                    let mut dstat = String::new();
                    for step in 0..max_steps {
                        let st0 = state.tick_count;
                        let oa: Vec<&Vec<f32>> = obs.iter().collect();
                        let acts: Vec<usize> = argmax_actions(&na, &oa, &dev)
                            .into_iter()
                            .map(|x| if nrng.random_bool(RATES_RANDOM_ACTION) { nrng.random_range(0..N_ACTIONS) } else { x })
                            .collect();
                        // rows: the drill defender every step, selfplay every car on stride steps
                        let rec: Vec<usize> = if drill_set.is_some() {
                            env.get_shared_info().drill().map(|d| if both { vec![1 - d.attacker, d.attacker] } else { vec![1 - d.attacker] }).unwrap_or_default()
                        } else if step % stride == 0 {
                            (0..n).collect()
                        } else {
                            Vec::new()
                        };
                        if !rec.is_empty() {
                            let ro: Vec<&Vec<f32>> = rec.iter().map(|&i| &obs[i]).collect();
                            let (va, vb) = (critic_values(&ca, &ro, &dev), critic_values(&cb, &ro, &dev));
                            let b = state.ball.phys;
                            for (k, &i) in rec.iter().enumerate() {
                                let (ci, c) = &state.cars[i];
                                let p = c.phys;
                                let extra = match env.get_shared_info().drill() {
                                    Some(d) => format!("{},{},{},{:.3},{:.3},{}", d.bank.seeds[d.seed].key, d.spot, d.bank.seeds[d.seed].offset_s, d.bank.seeds[d.seed].t_hit, st0.saturating_sub(d.start_tick) as f32 / 120.0, d.def_team),
                                    None => ",,,,,".to_string(),
                                };
                                let (gx, gy, gz) = state.cars.iter().enumerate().find(|(j, _)| *j != i).map_or((0.0, 0.0, 0.0), |(_, (_, g))| (g.phys.pos.x, g.phys.pos.y, g.phys.pos.z));
                                rows.push((format!(
                                    "{mode},{epid},{step},{st0},{i},{},{:.5},{:.5},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.0},{:.1},{:.1},{:.1},{extra}",
                                    ci.team as u8, va[k], vb[k], b.pos.x, b.pos.y, b.pos.z, b.vel.x, b.vel.y, b.vel.z,
                                    p.pos.x, p.pos.y, p.pos.z, p.vel.x, p.vel.y, p.vel.z, c.boost, gx, gy, gz), st0, i));
                            }
                        }
                        env.pre_step(&state, &acts);
                        if drill_set.is_some() {
                            let st = state.clone();
                            env.shared_info.pre_physics(&mut env.arena, &st);
                        }
                        let rel = if rlgymppo::dash_macro::enabled() { rlgymppo::dash_macro::release(&mut env.arena) } else { Vec::new() };
                        if rel.is_empty() {
                            env.step_physics(indococo_bot::consts::TICK_SKIP);
                        } else {
                            env.step_physics(1);
                            rlgymppo::dash_macro::restore(&mut env.arena, &rel);
                            env.step_physics(indococo_bot::consts::TICK_SKIP - 1);
                        }
                        let res = env.post_step();
                        end_tick = res.state.tick_count;
                        let scored = res.state.is_ball_scored();
                        if res.is_terminal && scored && goal_tick < 0 {
                            goal_tick = res.state.tick_count as i64;
                            goal_team = i32::from(res.state.ball.phys.pos.y < 0.0); // y > 0 = blue (team 0) scored
                        }
                        if res.is_terminal || res.truncated {
                            if let Some(d) = env.get_shared_info().drill() {
                                use indococo_bot::galactus_drill::End;
                                let (kind, conceded) = match d.end {
                                    Some(End::Goal { conceded }) => ("goal", conceded),
                                    Some(End::Save) => ("save", false),
                                    Some(End::Clear) => ("clear", false),
                                    _ => ("timeout", false),
                                };
                                dstat = format!("{kind},{},{},{}", u8::from(conceded), u8::from(d.touched_first), d.attack_hit.unwrap_or(-1.0));
                            }
                            break;
                        }
                        (state, obs) = (res.state, res.obs);
                    }
                    let mut f = file.lock().expect("out lock");
                    for (pre, tk, _car) in rows {
                        // a selfplay row's label: ticks to the goal (-1 none), the scoring team, the episode's last tick
                        let dt = if goal_tick >= 0 { goal_tick - tk as i64 } else { -1 };
                        writeln!(f, "{pre},{dt},{goal_team},{end_tick},{dstat}").expect("write");
                    }
                    f.flush().expect("flush");
                }
            });
        }
    });
    eprintln!("critic-gate {mode}: {} episodes in {:.1}s -> {}", per * workers, t0.elapsed().as_secs_f64(), out.display());
}


/// A kickoff env of `per_team` cars per team for a teacher (its arena takes snapshot states, its obs builder labels them).
fn teacher_env(per_team: usize) -> BotEnv {
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind: indococo_bot::setters::SetterKind::Kickoff }];
    let mut e = create_env_sized(&RewardConfig::default(), &mix, per_team);
    e.shared_info.distill_capture_off();
    e.reset();
    e
}

/// Copies `root` into the teacher env and builds every car's obs on the CPU (obs builder reset first: fresh ball-prediction
/// cache and slot shuffle).
// shortcut: in-process mode only (IPC snapshots ship the trainer's obs rows): obs from a fresh builder (the training env's
// rolling prediction cache / episode slot permutation are not copied; the shuffled slots are trained to be order-free).
fn teacher_obs(env: &mut BotEnv, root: &rlgymppo::rlgym::rocketsim::Arena) -> Vec<Vec<f32>> {
    use rlgymppo::rlgym::Obs as _;
    env.arena.copy_state_from(root);
    let st = env.current_state();
    env.observations.reset(&st, &mut env.shared_info);
    env.observations.build_obs(&st, &mut env.shared_info)
}

/// V2i (src/distill.rs, README "V2i distillation pipeline"): installs the hub as the learner's distillation source. IPC
/// mode ([distill] ipc set; required on the CUDA build): only the socket client starts here, the teachers run in the
/// separate CPU `distill-teacher` process. In-process mode (CPU builds only, [indococo_bot::distill::check_mode]): the
/// teacher threads start in this process.
fn distill_teachers(d: indococo_bot::distill::DistillCfg, ckpts: &Path) {
    assert!(!rlgymppo_utils::kwi48_dump::fullgpu(), "[distill] needs CPU obs (not the KWI-48 full-GPU backend)");
    indococo_bot::distill::check_mode(&d, indococo_bot::distill::cuda_sim_build()).unwrap_or_else(|e| panic!("{e}"));
    let hub = indococo_bot::distill::install(d.clone());
    // V2k-e rev 8: weight 0 = teachers / labels only (they feed [repress]'s planner line), no V2i aux term
    if d.weight > 0.0 {
        rlgymppo::distill::install(hub);
    } else {
        println!("DISTILL weight 0: labels only, no V2i aux term");
    }
    if d.ipc.is_empty() {
        println!("DISTILL on (in-process teachers): {d:?}");
        spawn_teachers(hub, &d, ckpts);
    } else {
        println!("DISTILL on (IPC teacher at {}): {d:?}", d.ipc);
    }
}

/// V2i IPC teacher process (`indococo-train-eval distill-teacher <rendered train toml>`): the CPU RocketGPU build (no
/// CUDA, no KWI45_LOCK) runs the teacher threads on snapshots from the trainer's socket ([distill] ipc) and writes labels
/// back. Planner weights follow the newest checkpoint in the toml's `checkpoints` dir. Logs DISTILL_TEACHER counters
/// every 60 s.
fn distill_teacher(config: &Path) {
    let text = std::fs::read_to_string(config).expect("read train config");
    let cfg: TrainConfig = toml::from_str(&text).expect("parse train config");
    assert!(!indococo_bot::distill::cuda_sim_build(), "distill-teacher must run the CPU build (no CUDA sim backend)");
    for (on, var) in [(cfg.dash_macro, "RLGYMPPO_DASH_MACRO"), (cfg.obs_wheels, "INDOCOCO_OBS_WHEELS")] {
        if on {
            // SAFETY: before any teacher thread starts; both flags are read once (OnceLock) after this.
            unsafe { std::env::set_var(var, "1") };
        }
    }
    let d = cfg.distill.clone().filter(|d| d.enabled && !d.ipc.is_empty()).expect("[distill] enabled with ipc set");
    init_from_default(true).expect("load collision meshes");
    let hub = indococo_bot::distill::install_teacher(d.clone());
    println!("DISTILL_TEACHER {d:?}; obs width {}, dash_macro {}", obs_size(), rlgymppo::dash_macro::enabled());
    spawn_teachers(hub, &d, &cfg.checkpoints);
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(60));
        let r: Vec<String> = hub.report().into_iter().filter(|(k, _)| k.ends_with("_offered") || k.ends_with("_dropped") || k.ends_with("_searched") || k.ends_with("_labels") || k.ends_with("labels_per_s")).map(|(k, v)| format!("{k}={v:.1}")).collect();
        println!("DISTILL_TEACHER {}", r.join(" "));
    });
    indococo_bot::distill::ipc::serve(hub, &d.ipc, &|per| teacher_env(per).arena.clone());
}

/// Stream A label for a snapshot: plan_entry on a dash intent, plan on an armed landing / chain_seed spawn. A press inside
/// the step's first half is labelled as the press (the action holds 8 ticks); a later press as the wait / drive controls
/// of this step (the next decision re-plans). None = nothing armed / valid.
fn chain_label(kind: indococo_bot::distill::Kind, arena: &rlgymppo::rlgym::rocketsim::Arena, car: usize, base: rlgymppo::rlgym::rocketsim::CarControls, pool: &rayon::ThreadPool, scratch: &mut indococo_bot::chain_search::Scratch) -> Option<rlgymppo::rlgym::rocketsim::CarControls> {
    use indococo_bot::chain_search::{ENTRY_DELAYS, LAST_DECISION, cand_ctl, entry_ctl, plan, plan_entry};
    use indococo_bot::distill::Kind;
    match kind {
        Kind::Entry { held } => {
            let p = plan_entry(arena, car, base, held, pool, scratch);
            (p.n_armed > 0).then(|| p.cand.map_or(base, |c| entry_ctl(c, if ENTRY_DELAYS[c.delay] < 4 { ENTRY_DELAYS[c.delay] } else { 0 }, &base)))
        }
        Kind::Link => {
            let p = plan(arena, car, base, LAST_DECISION, pool, scratch);
            (p.n_valid > 0).then(|| p.link.map_or(base, |c| cand_ctl(c, if c.delay < 4 { c.delay } else { 0 }, &base)))
        }
        Kind::Plan => None,
    }
}

/// The trainer's obs rows when the snapshot carries them (IPC mode) and they fit this process, else None.
fn wire_obs(snap: &mut indococo_bot::distill::Snap) -> Option<Vec<Vec<f32>>> {
    snap.obs.take().filter(|o| o.len() == snap.arena.num_cars() && o.iter().all(|r| r.len() == obs_size()))
}

/// The teacher threads (both modes). Stream A threads label dash intents and armed landings / chain_seed spawns
/// ([chain_label]); stream B threads run the batched 1 s planner with the newest checkpoint's actor + critic and keep only
/// overrides. Labels pair with the trainer's own obs row when the snapshot carries it (IPC), else with obs rebuilt here.
/// Teachers never touch the GPU; they only block on their own snapshot channel.
fn spawn_teachers(hub: &'static indococo_bot::distill::Hub, d: &indococo_bot::distill::DistillCfg, ckpts: &Path) {
    use indococo_bot::distill::{Kind, STREAM_CHAIN, STREAM_LINK, STREAM_PLANNER, nearest_action};
    use std::sync::{Arc, Mutex};
    let ck = newest_checkpoint(ckpts).expect("[distill] needs a checkpoint for the planner teacher");
    println!("DISTILL teachers: {} chain x {} + {} planner x {} threads; planner weights {}", d.chain_threads, d.chain_pool, d.planner_threads, d.planner_pool, ck.display());
    let rx_a = Arc::new(Mutex::new(hub.take_rx(STREAM_CHAIN).expect("chain rx")));
    for t in 0..d.chain_threads {
        let (rx, pool_n) = (rx_a.clone(), d.chain_pool.max(1));
        std::thread::Builder::new().name(format!("distill-chain-{t}")).spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(pool_n).build().expect("chain teacher pool");
            let mut scratch: [indococo_bot::chain_search::Scratch; 4] = Default::default();
            let mut envs: [Option<BotEnv>; 4] = Default::default();
            loop {
                let Ok(mut snap) = rx.lock().expect("chain rx").recv() else { return };
                let per = (snap.arena.num_cars() / 2).clamp(1, 3);
                let obs = wire_obs(&mut snap).unwrap_or_else(|| teacher_obs(envs[per].get_or_insert_with(|| teacher_env(per)), &snap.arena));
                hub.searched[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let label = chain_label(snap.kind, &snap.arena, snap.car, snap.base, &pool, &mut scratch[per]);
                if let (Some(c), Some(o)) = (label, obs.get(snap.car)) {
                    // V2k-e rev 8: armed-landing labels carry STREAM_LINK (same ring half; also the re-press planner line)
                    hub.push_label(if snap.kind == Kind::Link { STREAM_LINK } else { STREAM_CHAIN }, o.clone(), nearest_action(&c));
                }
                hub.recycle(snap);
            }
        }).expect("spawn chain teacher");
    }
    let rx_b = Arc::new(Mutex::new(hub.take_rx(STREAM_PLANNER).expect("planner rx")));
    for t in 0..d.planner_threads {
        let (rx, ck, d, ckpts) = (rx_b.clone(), ck.clone(), d.clone(), ckpts.to_path_buf());
        std::thread::Builder::new().name(format!("distill-plan-{t}")).spawn(move || {
            let dev = Device::flex();
            let load = |ck: &Path| -> Result<(Net, Net), String> {
                Ok((load_net_any(&ck.join("actor.bpk"), NetKind::Actor, &dev)?, load_net_any(&ck.join("critic.bpk"), NetKind::Critic, &dev)?))
            };
            let (mut ck, (mut actor, mut critic)) = (ck.clone(), load(&ck).expect("planner teacher actor / critic"));
            let mut checked = std::time::Instant::now();
            // no decision delay: the label is the action at the decision itself (the live 3-tick delay is a deploy concern)
            let cfg = PlanCfg { k: d.plan_k, m: d.plan_m, margin: d.plan_margin, stride: d.plan_stride.max(1), delay: 0, ..PlanCfg::from_env() };
            let mut planners: [Option<Planner>; 4] = Default::default();
            let mut envs: [Option<BotEnv>; 4] = Default::default();
            let mut rng = SmallRng::seed_from_u64(77_000 + t as u64);
            loop {
                let Ok(mut snap) = rx.lock().expect("planner rx").recv() else { return };
                // follow the newest checkpoint (5 min poll); a half-written one fails to load and the old weights stay
                if checked.elapsed().as_secs() >= 300 {
                    checked = std::time::Instant::now();
                    if let Some(n) = newest_checkpoint(&ckpts).filter(|n| *n != ck) {
                        match load(&n) {
                            Ok((a, c)) => {
                                (actor, critic) = (a, c);
                                println!("DISTILL planner teacher {t}: weights {}", n.display());
                                ck = n;
                            }
                            Err(e) => eprintln!("DISTILL planner teacher {t}: keep {} ({} failed: {e})", ck.display(), n.display()),
                        }
                    }
                }
                let per = (snap.arena.num_cars() / 2).clamp(1, 3);
                let env = envs[per].get_or_insert_with(|| teacher_env(per));
                // the root env always gets this state (the planner rolls out from it); the root obs are the trainer's when sent
                let built = teacher_obs(env, &snap.arena);
                let obs = wire_obs(&mut snap).unwrap_or(built);
                let planner = planners[per].get_or_insert_with(|| Planner::new(cfg, d.planner_pool.max(1), per));
                hub.searched[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if obs.len() == snap.arena.num_cars() {
                    let p = planner.plan(env, &obs, snap.car, nearest_action(&snap.base), &actor, &critic, &dev, &mut rng);
                    if p.overridden {
                        hub.push_label(STREAM_PLANNER, obs[snap.car].clone(), p.act);
                    }
                }
                hub.recycle(snap);
            }
        }).expect("spawn planner teacher");
    }
}

/// Cars' controls for one policy step, holding the dash-macro 1-tick release as the eval loops do: advance `n` ticks.
fn run_ticks(env: &mut BotEnv, n: u8) {
    if n == 0 {
        return;
    }
    let rel = if rlgymppo::dash_macro::enabled() { rlgymppo::dash_macro::release(&mut env.arena) } else { Vec::new() };
    if rel.is_empty() {
        env.step_physics(n);
    } else {
        env.step_physics(1);
        rlgymppo::dash_macro::restore(&mut env.arena, &rel);
        env.step_physics(n - 1);
    }
}

/// Raw actor logits (n * N_ACTIONS, row-major) for a batch of observations.
fn actor_logits(actor: &Net, obs: &[&Vec<f32>], dev: &Device) -> Vec<f32> {
    let flat: Vec<f32> = obs.iter().flat_map(|o| o.iter().copied()).collect();
    let x = Tensor::<2>::from_data(TensorData::new(flat, [obs.len(), obs_size()]), dev);
    actor.forward(x).into_data().try_to_vec::<f32>().expect("logits")
}

fn gumbel(rng: &mut SmallRng) -> f32 {
    -(-rng.random_range(1e-9f32..1.0).ln()).ln()
}

/// Planner knobs (env PLAN_*): K top actions, M Gumbel-tail actions, override margin, decision delay in ticks, rollout
/// horizon in 8-tick steps (PLAN_HORIZON 15 = 120 ticks = 1 s), rollout decision stride in ticks (PLAN_STRIDE, default 8: after
/// the first 8-tick step the rollout policy re-decides every PLAN_STRIDE ticks and holds its action in between), sampling
/// temperature, ball-term weight, goal-terminal value, leaf (critic | ball | mix), ball horizon s.
#[derive(Clone, Copy, Debug)]
struct PlanCfg {
    k: usize,
    m: usize,
    margin: f32,
    delay: u8,
    horizon: usize,
    temp: f32,
    ball_w: f32,
    goal_v: f32,
    leaf: u8,
    ball_h: f32,
    stride: u8,
}

impl PlanCfg {
    fn from_env() -> Self {
        let f = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let leaf = match std::env::var("PLAN_LEAF").as_deref() {
            Ok("critic") => 0,
            Ok("ball") => 1,
            _ => 2,
        };
        Self {
            k: f("PLAN_K", 12.0) as usize,
            m: f("PLAN_M", 4.0) as usize,
            margin: f("PLAN_MARGIN", 0.1),
            delay: f("PLAN_DELAY", 3.0) as u8,
            horizon: f("PLAN_HORIZON", 15.0) as usize,
            temp: f("PLAN_TEMP", 0.5),
            ball_w: f("PLAN_BALL_W", 1.4),
            goal_v: f("PLAN_GOAL_V", 2.0),
            leaf,
            ball_h: f("PLAN_BALL_H", 3.0),
            stride: (f("PLAN_STRIDE", 8.0) as u8).max(1),
        }
    }
}

/// What a rollout env holds after an 8-tick step: the observation rows (empty once the ball is scored), the scoring team, the ball.
struct Leaf {
    obs: Vec<Vec<f32>>,
    scored_by: Option<u8>,
    ball: ([f32; 3], [f32; 3]),
}

fn leaf_of(env: &mut BotEnv) -> Leaf {
    use rlgymppo::rlgym::Obs as _;
    let st = env.current_state();
    let b = st.ball.phys;
    let scored = st.is_ball_scored();
    let obs = if scored { Vec::new() } else { env.observations.build_obs(&st, &mut env.shared_info) };
    Leaf { obs, scored_by: scored.then(|| u8::from(b.pos.y < 0.0)), ball: ([b.pos.x, b.pos.y, b.pos.z], [b.vel.x, b.vel.y, b.vel.z]) }
}

struct Planner {
    cfg: PlanCfg,
    scratch: Vec<BotEnv>,
    pool: rayon::ThreadPool,
    mix: Vec<WeightedSetter>,
    team_size: usize,
}

struct PlanOut {
    act: usize,
    overridden: bool,
    n_cands: usize,
    ms: f64,
    /// of ms: the actor / critic forward passes (the rest is the parallel rollout sim, obs building and bookkeeping)
    infer_ms: f64,
}

impl Planner {
    fn new(cfg: PlanCfg, threads: usize, team_size: usize) -> Self {
        let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind: indococo_bot::setters::SetterKind::Kickoff }];
        Self { cfg, scratch: Vec::new(), pool: rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("planner pool"), mix, team_size }
    }

    /// Plan one 8-tick decision for `car` from the root arena: candidates (PPO top-k, keep-current, Gumbel tail) are rolled out
    /// `horizon` policy steps (both sides sample at `temp`; the first step runs PPO for `delay` ticks, then the candidate, as a plan
    /// that lands late), scored at the leaf (critic / ball term / mix) or by the goal terminal, and the override margin picks.
    #[allow(clippy::too_many_arguments)]
    fn plan(&mut self, root: &BotEnv, root_obs: &[Vec<f32>], car: usize, keep: usize, actor: &Net, critic: &Net, dev: &Device, rng: &mut SmallRng) -> PlanOut {
        use rayon::prelude::*;
        let t0 = std::time::Instant::now();
        let c = self.cfg;
        let n = root_obs.len();
        let all: Vec<&Vec<f32>> = root_obs.iter().collect();
        let mut infer = 0.0f64;
        let ti = std::time::Instant::now();
        // every forward runs inside the planner's pool, so the batched GEMM uses PLAN_THREADS threads (not the global pool)
        let logits = self.pool.install(|| actor_logits(actor, &all, dev));
        infer += ti.elapsed().as_secs_f64() * 1e3;
        let row = |i: usize| &logits[i * N_ACTIONS..(i + 1) * N_ACTIONS];
        let ppo: Vec<usize> = (0..n).map(|i| (0..N_ACTIONS).max_by(|&a, &b| row(i)[a].total_cmp(&row(i)[b])).expect("actions")).collect();
        let gum: Vec<f32> = (0..N_ACTIONS).map(|_| gumbel(rng)).collect();
        let cands = indococo_bot::planner::candidates(row(car), keep, c.k, c.m, &gum);
        let nc = cands.len();
        while self.scratch.len() < nc {
            let mut e = create_env_sized(&RewardConfig::default(), &self.mix, self.team_size);
            e.shared_info.distill_capture_off();
            e.reset();
            self.scratch.push(e);
        }
        for e in self.scratch.iter_mut().take(nc) {
            e.arena.copy_state_from(&root.arena);
        }
        // step 0: PPO for the first delay ticks, then the candidate (candidate 0 is PPO itself: one unsplit step)
        self.pool.install(|| {
            self.scratch[..nc].par_iter_mut().zip(cands.par_iter()).for_each(|(e, &a)| {
                let st = e.current_state();
                let mut acts = ppo.clone();
                if a == ppo[car] || c.delay == 0 {
                    acts[car] = a;
                    e.pre_step(&st, &acts);
                    run_ticks(e, 8);
                } else {
                    e.pre_step(&st, &acts);
                    run_ticks(e, c.delay);
                    acts[car] = a;
                    e.apply_actions(&st, &acts);
                    run_ticks(e, 8 - c.delay);
                }
            });
        });
        let mut leaves: Vec<Leaf> = self.pool.install(|| self.scratch[..nc].par_iter_mut().map(leaf_of).collect());
        // lockstep rollout: every live candidate advances together; one batched actor forward (all live candidates x all
        // cars) per rollout decision, then dt ticks with those actions held, until the horizon (in ticks) is reached
        for dt in indococo_bot::planner::rollout_chunks(c.horizon * 8, 8, usize::from(c.stride)) {
            let alive: Vec<usize> = (0..nc).filter(|&i| leaves[i].scored_by.is_none()).collect();
            if alive.is_empty() {
                break;
            }
            let rows: Vec<&Vec<f32>> = alive.iter().flat_map(|&i| leaves[i].obs.iter()).collect();
            let ti = std::time::Instant::now();
            let lg = self.pool.install(|| actor_logits(actor, &rows, dev));
            infer += ti.elapsed().as_secs_f64() * 1e3;
            // one Gumbel draw per (car, action) per step, shared by every candidate (common random numbers)
            let noise: Vec<f32> = (0..n * N_ACTIONS).map(|_| gumbel(rng)).collect();
            let acts: Vec<Vec<usize>> = (0..alive.len())
                .map(|a| {
                    (0..n)
                        .map(|i| {
                            let base = (a * n + i) * N_ACTIONS;
                            (0..N_ACTIONS)
                                .max_by(|&x, &y| (lg[base + x] / c.temp + noise[i * N_ACTIONS + x]).total_cmp(&(lg[base + y] / c.temp + noise[i * N_ACTIONS + y])))
                                .expect("actions")
                        })
                        .collect()
                })
                .collect();
            let mut live: Vec<(usize, &mut BotEnv)> = self.scratch[..nc].iter_mut().enumerate().filter(|(i, _)| alive.contains(i)).collect();
            let new: Vec<(usize, Leaf)> = self.pool.install(|| {
                live.par_iter_mut()
                    .enumerate()
                    .map(|(a, (i, e))| {
                        let st = e.current_state();
                        e.pre_step(&st, &acts[a]);
                        run_ticks(e, dt);
                        (*i, leaf_of(e))
                    })
                    .collect()
            });
            for (i, l) in new {
                leaves[i] = l;
            }
        }
        // leaf scores
        let team = (car % 2) as u8;
        let sign = if team == 0 { 1.0 } else { -1.0 };
        let open: Vec<usize> = (0..nc).filter(|&i| leaves[i].scored_by.is_none()).collect();
        let vals = if c.leaf == 1 || open.is_empty() {
            vec![0.0; open.len()]
        } else {
            let rows: Vec<&Vec<f32>> = open.iter().map(|&i| &leaves[i].obs[car]).collect();
            let ti = std::time::Instant::now();
            let v = self.pool.install(|| critic_values(critic, &rows, dev));
            infer += ti.elapsed().as_secs_f64() * 1e3;
            v
        };
        let mut scores = vec![0.0f32; nc];
        for (j, &i) in open.iter().enumerate() {
            let b = indococo_bot::planner::ball_term(leaves[i].ball.0, leaves[i].ball.1, sign, c.ball_h);
            scores[i] = match c.leaf {
                0 => vals[j],
                1 => c.ball_w * b,
                _ => vals[j] + c.ball_w * b,
            };
        }
        for i in 0..nc {
            if let Some(t) = leaves[i].scored_by {
                scores[i] = if t == team { c.goal_v } else { -c.goal_v };
            }
        }
        let pick = indococo_bot::planner::choose(&scores, c.margin);
        PlanOut { act: cands[pick], overridden: pick != 0, n_cands: nc, ms: t0.elapsed().as_secs_f64() * 1e3, infer_ms: infer }
    }
}

/// Offline planner A/B on a drill seed bank (Chiefs' real shot / goal states or the musty / double-tap seeds):
/// `planner-bench <actor ckpt> <critic ckpt dir> <set> <episodes> <workers> <plain|plan> <out.csv>`. The attacker plays back the recorded
/// path (GDRILL_ATTACKER=playback), the defender is the V2g2 policy (greedy, 3% random actions as h2h) either plain or
/// overridden by the planner every step. Rows: seed key, spot, offset, end kind, conceded, plan stats. Drill bank env as
/// critic-gate (CRITIC_GATE_DIR, CRITIC_GATE_OFFSETS, CRITIC_GATE_ACTUAL); PLAN_* knobs in [PlanCfg]; PLAN_THREADS per worker.
fn planner_bench(args: &[String]) {
    use rlgymppo::CriticExtraProvider as _;
    init_from_default(true).expect("load collision meshes");
    let (actor_p, critic_p, set) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]), args[2].clone());
    let episodes: usize = args[3].parse().expect("episodes");
    let workers: usize = args[4].parse().expect("workers");
    let plan_on = match args[5].as_str() {
        "plan" => true,
        "plain" => false,
        m => panic!("mode plain | plan, got {m}"),
    };
    let out = PathBuf::from(&args[6]);
    let threads: usize = std::env::var("PLAN_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let max_steps: usize = std::env::var("PLAN_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(150);
    let cfg = PlanCfg::from_env();
    let mut d = indococo_bot::galactus_drill::GalactusDrill { set: set.clone(), attacker: indococo_bot::galactus_drill::Attacker::Playback, dir: std::env::var("CRITIC_GATE_DIR").ok(), ..Default::default() };
    if let Ok(o) = std::env::var("CRITIC_GATE_OFFSETS") {
        d.offsets = o.split(',').map(|x| x.parse().expect("offset")).collect();
    }
    if std::env::var("CRITIC_GATE_ACTUAL").is_ok_and(|v| v == "1") {
        d.spots = indococo_bot::galactus_drill::Spots { actual: 1.0, goal_line: 0.0, back_post: 0.0, shadow_back: 0.0, front_post: 0.0, backboard_read: 0.0, upfield: 0.0, late_side: 0.0 };
        (d.pos_noise, d.vel_noise, d.mirror) = (0.0, 0.0, 0.0);
    }
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind: indococo_bot::setters::SetterKind::GalactusDrill(d) }];
    let file = std::sync::Mutex::new(std::io::BufWriter::new(std::fs::File::create(&out).expect("out csv")));
    let ms_all = std::sync::Mutex::new(Vec::<(f64, f64, f64)>::new());
    let per = episodes.div_ceil(workers);
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for w in 0..workers {
            let (mix, file, ms_all, actor_p, critic_p) = (&mix, &file, &ms_all, &actor_p, &critic_p);
            s.spawn(move || {
                use std::io::Write as _;
                let dev = Device::flex();
                let na = load_actor(actor_p, &dev);
                let critic = load_net_any(&critic_p.join("critic.bpk"), NetKind::Critic, &dev).expect("critic");
                let mut nrng = SmallRng::seed_from_u64(52_000 + w as u64);
                let mut planner = Planner::new(cfg, threads, 1);
                for _ep in 0..per {
                    let mut env = create_env_sized(&RewardConfig::default(), mix, 1);
                    let (mut state, mut obs, _) = env.reset();
                    let (key, spot, off, def) = match env.get_shared_info().drill() {
                        Some(d) => (d.bank.seeds[d.seed].key.clone(), format!("{}", d.spot), d.bank.seeds[d.seed].offset_s, 1 - d.attacker),
                        None => panic!("planner-bench needs a drill setter"),
                    };
                    let (mut keep, mut n_plans, mut n_over, mut ms_sum) = (0usize, 0usize, 0usize, 0.0f64);
                    for _ in 0..max_steps {
                        let oa: Vec<&Vec<f32>> = obs.iter().collect();
                        let mut acts = argmax_actions(&na, &oa, &dev);
                        let mut over: Option<usize> = None;
                        if plan_on {
                            let p = planner.plan(&env, &obs, def, keep, &na, &critic, &dev, &mut nrng);
                            n_plans += 1;
                            ms_sum += p.ms;
                            ms_all.lock().expect("ms").push((p.ms, p.infer_ms, p.n_cands as f64));
                            if p.overridden {
                                n_over += 1;
                                over = Some(p.act);
                            }
                            let _ = p.n_cands;
                        }
                        let ppo_def = acts[def];
                        let mut noisy = |a: usize| if nrng.random_bool(RATES_RANDOM_ACTION) { nrng.random_range(0..N_ACTIONS) } else { a };
                        // plain / no override: one action for the whole step; override: PPO until the plan lands, then the plan
                        let (first, exec) = match over {
                            Some(a) => (ppo_def, noisy(a)),
                            None => {
                                let x = noisy(ppo_def);
                                (x, x)
                            }
                        };
                        acts[def] = first;
                        let delay = if over.is_some() { cfg.delay } else { 0 };
                        env.pre_step(&state, &acts);
                        let st = state.clone();
                        env.shared_info.pre_physics(&mut env.arena, &st);
                        if delay > 0 {
                            run_ticks(&mut env, delay);
                            // the plan lands after the delay: the defender takes the override, the playback attacker keeps its controls
                            let mut a2 = acts.clone();
                            a2[def] = exec;
                            use rlgymppo::rlgym::Action as _;
                            let parsed = env.action.parse_actions(&a2, &st, &mut env.shared_info);
                            if let Some(&(ci, ctl)) = parsed.iter().find(|(ci, _)| *ci == def) {
                                env.arena.set_car_controls(ci, ctl);
                            }
                            run_ticks(&mut env, indococo_bot::consts::TICK_SKIP - delay);
                        } else {
                            run_ticks(&mut env, indococo_bot::consts::TICK_SKIP);
                        }
                        keep = exec;
                        let res = env.post_step();
                        if res.is_terminal || res.truncated {
                            break;
                        }
                        (state, obs) = (res.state, res.obs);
                    }
                    let (kind, conceded, touched) = match env.get_shared_info().drill() {
                        Some(d) => {
                            use indococo_bot::galactus_drill::End;
                            match d.end {
                                Some(End::Goal { conceded }) => ("goal", conceded, d.touched_first),
                                Some(End::Save) => ("save", false, d.touched_first),
                                Some(End::Clear) => ("clear", false, d.touched_first),
                                _ => ("timeout", false, d.touched_first),
                            }
                        }
                        None => ("none", false, false),
                    };
                    let mut f = file.lock().expect("out lock");
                    writeln!(f, "{key},{spot},{off},{def},{kind},{},{},{n_plans},{n_over},{ms_sum:.1}", u8::from(conceded), u8::from(touched)).expect("write");
                    f.flush().expect("flush");
                }
            });
        }
    });
    let rows = ms_all.into_inner().expect("ms");
    let mut inf: Vec<f64> = rows.iter().map(|r| r.1).collect();
    inf.sort_by(f64::total_cmp);
    let cands_mean = rows.iter().map(|r| r.2).sum::<f64>() / rows.len().max(1) as f64;
    let mut ms: Vec<f64> = rows.iter().map(|r| r.0).collect();
    ms.sort_by(f64::total_cmp);
    let q = |p: f64| ms.get(((ms.len() as f64 - 1.0).max(0.0) * p).round() as usize).copied().unwrap_or(f64::NAN);
    println!("{}", serde_json::json!({
        "set": set, "mode": args[5], "episodes": per * workers, "cfg": format!("{cfg:?}"), "threads": threads, "workers": workers,
        "plans": ms.len(), "infer_ms_p50": inf.get(inf.len() / 2), "cands_mean": cands_mean, "ms_p50": q(0.5), "ms_p90": q(0.9), "ms_p99": q(0.99), "ms_max": ms.last().copied().unwrap_or(f64::NAN),
        "seconds": t0.elapsed().as_secs_f64(),
    }));
}

fn galactus_drill_eval(ckpt: &Path, set: &str, episodes: usize, threads: usize) {
    use indococo_bot::galactus_drill::{Attacker, GalactusDrill};
    init_from_default(true).expect("load collision meshes");
    let attacker = match std::env::var("GDRILL_ATTACKER").as_deref() {
        Ok("playback") => Attacker::Playback,
        _ => Attacker::Galactus,
    };
    if attacker == Attacker::Galactus {
        assert!(indococo_bot::galactus_drill::port_available(), "set INDOCOCO_GALACTUS_DIR (Rust Galactus weights)");
    }
    let drill = GalactusDrill { set: set.to_string(), attacker, ..Default::default() };
    let mix = vec![WeightedSetter {
        opp_weights: Default::default(),
        mode_weights: Default::default(),
        weight: 1.0,
        kind: indococo_bot::setters::SetterKind::GalactusDrill(drill),
    }];
    let passive = std::env::var("GDRILL_PASSIVE").is_ok_and(|v| v == "1");
    let per = episodes.div_ceil(threads);
    let t0 = std::time::Instant::now();
    let res: Vec<(Vec<(String, f64)>, Vec<f32>, u64)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|t| {
            let mix = &mix;
            s.spawn(move || drill_worker(mix, ckpt, per, passive, 7100 + t as u64))
        }).collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    });
    let mut sums: std::collections::BTreeMap<String, (f64, f64)> = Default::default();
    let (mut errs, mut steps) = (Vec::new(), 0u64);
    for (m, e, st) in res {
        for (k, v) in m {
            let x = sums.entry(k).or_default();
            x.0 += v;
            x.1 += 1.0;
        }
        errs.extend(e);
        steps += st;
    }
    errs.sort_by(f32::total_cmp);
    let q = |p: f64| errs.get(((errs.len() as f64 - 1.0).max(0.0) * p) as usize).copied().unwrap_or(f32::NAN);
    let within = errs.iter().filter(|e| e.abs() <= 0.15).count() as f64 / errs.len().max(1) as f64;
    let rates: serde_json::Map<String, serde_json::Value> = sums.into_iter().map(|(k, (s, n))| (k, serde_json::json!({"mean": s / n, "n": n}))).collect();
    let secs = t0.elapsed().as_secs_f64();
    println!("{}", serde_json::json!({
        "a": ckpt, "set": set, "attacker": format!("{attacker:?}"), "passive": passive, "episodes": per * threads,
        "rates": rates, "attack_hit_minus_recorded_s": {"p10": q(0.1), "p50": q(0.5), "p90": q(0.9), "within_0p15": within, "n": errs.len()},
        "env_steps": steps, "seconds": secs, "env_steps_per_s": steps as f64 / secs,
    }));
}

/// One thread of [`galactus_drill_eval`]: 8 envs, greedy candidate (3% random actions as h2h), drill hook before physics
/// exactly as `sim.rs` (pre_step -> drill pre_physics -> V2 1-tick release -> 8 ticks).
fn drill_worker(mix: &[WeightedSetter], ckpt: &Path, episodes: usize, passive: bool, seed: u64) -> (Vec<(String, f64)>, Vec<f32>, u64) {
    use rlgymppo::CriticExtraProvider as _;
    const ENVS: usize = 8;
    let dev = Device::flex();
    let na = load_actor(ckpt, &dev);
    let mut nrng = SmallRng::seed_from_u64(seed);
    let (mut out, mut errs, mut steps, mut done) = (Vec::new(), Vec::new(), 0u64, 0usize);
    struct G {
        env: BotEnv,
        state: GameState,
        obs: Vec<Vec<f32>>,
    }
    let new_game = || {
        let mut env = indococo_bot::env::create_env_sized(&RewardConfig::default(), mix, 1);
        let (state, obs, _) = env.reset();
        G { env, state, obs }
    };
    let mut gs: Vec<G> = (0..ENVS).map(|_| new_game()).collect();
    let mut live = ENVS.min(episodes);
    while done < episodes {
        let oa: Vec<&Vec<f32>> = gs.iter().take(live).flat_map(|g| g.obs.iter()).collect();
        let aa = argmax_actions(&na, &oa, &dev);
        let mut ia = 0;
        for g in gs.iter_mut().take(live) {
            let acts: Vec<usize> = g.obs.iter().map(|_| {
                let x = aa[ia];
                ia += 1;
                if nrng.random_bool(RATES_RANDOM_ACTION) { nrng.random_range(0..N_ACTIONS) } else { x }
            }).collect();
            g.env.pre_step(&g.state, &acts);
            if passive {
                if let Some(d) = g.env.get_shared_info().drill() {
                    let def = 1 - d.attacker;
                    g.env.arena.set_car_controls(def, rlgymppo::rlgym::rocketsim::CarControls::DEFAULT);
                }
            }
            let st = g.state.clone();
            g.env.shared_info.pre_physics(&mut g.env.arena, &st);
            let rel = if rlgymppo::dash_macro::enabled() { rlgymppo::dash_macro::release(&mut g.env.arena) } else { Vec::new() };
            if rel.is_empty() {
                g.env.step_physics(indococo_bot::consts::TICK_SKIP);
            } else {
                g.env.step_physics(1);
                rlgymppo::dash_macro::restore(&mut g.env.arena, &rel);
                g.env.step_physics(indococo_bot::consts::TICK_SKIP - 1);
            }
            let res = g.env.post_step();
            steps += 1;
            if res.is_terminal || res.truncated {
                if let Some(d) = g.env.get_shared_info().drill() {
                    out.extend(d.metrics());
                    let spot = d.spot;
                    let conceded = matches!(d.end, Some(indococo_bot::galactus_drill::End::Goal { conceded: true }));
                    out.push((format!("concede@{spot}"), f64::from(u8::from(conceded))));
                    if let Some(h) = d.attack_hit {
                        errs.push(h - d.bank.seeds[d.seed].t_hit);
                    }
                }
                done += 1;
                *g = new_game();
            } else {
                (g.state, g.obs) = (res.state, res.obs);
            }
        }
        live = ENVS.min(episodes.saturating_sub(done)).max(1);
    }
    (out, errs, steps)
}

fn galactus_h2h(ckpt: &Path, gdir: &Path, games: usize, threads: usize, dump: Option<&Path>) {
    init_from_default(true).expect("load collision meshes");
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(),
        weight: 1.0,
        kind: indococo_bot::setters::SetterKind::Kickoff,
    }];
    let per = games.div_ceil(threads);
    let t0 = std::time::Instant::now();
    let res: Vec<[u64; 11]> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let mix = &mix;
                let dump = if t == 0 { dump } else { None };
                s.spawn(move || galactus_worker(mix, ckpt, gdir, per, dump, 9000 + t as u64))
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    });
    let mut tot = [0u64; 11];
    for r in &res {
        for i in 0..11 {
            tot[i] += r[i];
        }
    }
    let [w, l, d, steps, car_steps, dodges, ko_cars, ko_flips, half, links_trig, links_raw] = tot;
    // V2f flip counters for the candidate side (h2h_counters::FlipCounter), per car-minute at 15 steps/s.
    let car_min = (car_steps as f64 / (120.0 / 8.0 * 60.0)).max(1e-9);
    let out = serde_json::json!({
        "a": ckpt, "b": "galactus(rust)", "games": w + l + d, "wins": w, "losses": l, "draws": d,
        "win_rate_decisive": if w + l > 0 { w as f64 / (w + l) as f64 } else { 0.5 },
        "steps": steps, "jitter": h2h_jitter(false), "seconds": t0.elapsed().as_secs_f64(),
        "dodges_per_car_min_a": dodges as f64 / car_min, "half_flips_per_car_min_a": half as f64 / car_min,
        "links_trigger_per_car_min_a": links_trig as f64 / car_min, "links_raw_per_car_min_a": links_raw as f64 / car_min,
        "kickoff_flips_a": ko_flips, "kickoff_cars_a": ko_cars,
        "kickoff_flip_rate_a": ko_flips as f64 / ko_cars.max(1) as f64,
        "link_trigger_a": h2h_link_side(ckpt),
    });
    println!("{out}");
}

fn v3(v: rlgymppo::rlgym::rocketsim::Vec3A) -> [f32; 3] {
    [v.x, v.y, v.z]
}

/// Kickoff spawn jitter for the scripted-opponent harnesses, matching
/// `tools/pool_eval/poolkit/match.py`: every car moves by up to 60 uu in x and
/// y and turns by up to 4 degrees, the ball stays at the center. Without it a
/// greedy learner against a deterministic bot only ever plays one game per
/// kickoff spawn (10 distinct 1v1 games), so a 400-game score is really a
/// score over those few lines. On by default for `nexto-h2h`/`necto-h2h`;
/// `H2H_JITTER=1` turns it on for `galactus-h2h`/`megabyte-h2h` (off there by
/// default so old numbers stay comparable), `H2H_JITTER=0` turns it off.
fn h2h_jitter(default: bool) -> bool {
    std::env::var("H2H_JITTER").map(|v| v != "0").unwrap_or(default)
}

fn jittered_reset(env: &mut BotEnv, rng: Option<&mut SmallRng>) -> (GameState, Vec<Vec<f32>>) {
    jittered_reset_seeded(env, rng, None)
}

/// [`jittered_reset`] with `kickoff_seed`: the kickoff spawn is drawn from that seed (`reset_to_random_kickoff(Some)`)
/// instead of the OS-random pick of `KickoffState`, so an eval game is reproducible and distinct per seed.
fn jittered_reset_seeded(env: &mut BotEnv, rng: Option<&mut SmallRng>, kickoff_seed: Option<u64>) -> (GameState, Vec<Vec<f32>>) {
    use rlgymppo::rlgym::{Obs as _, SharedInfoProvider as _};
    let (state, obs, _) = env.reset();
    if let Some(s) = kickoff_seed {
        env.arena.reset_to_random_kickoff(Some(s));
    }
    // H2H_KICKOFF_FIX=1 (diagnostic, off by default; EXPERIMENTS.md "Eval
    // fidelity"): undo two Rust-port reset artifacts the C++ engine does not
    // have: wheel contacts unknown on the first tick after a state set, and
    // flip_time = 0, which pitch-locks air control for 0.3 s (PITCHLOCK_EXTRA_TIME)
    // although the car has not flipped.
    let kickoff_fix = std::env::var("H2H_KICKOFF_FIX").map(|v| v == "1").unwrap_or(false);
    if rng.is_none() && !kickoff_fix && kickoff_seed.is_none() {
        return (state, obs);
    }
    if let Some(rng) = rng {
        const UU: f32 = 60.0;
        let yaw = 4.0f32.to_radians();
        for i in 0..state.cars.len() {
            let mut car = env.arena.get_car_state(i).clone();
            car.phys.pos.x += rng.random_range(-UU..UU);
            car.phys.pos.y += rng.random_range(-UU..UU);
            let a = rng.random_range(-yaw..yaw);
            car.phys.rot_mat = rlgymppo::rlgym::rocketsim::Mat3A::from_rotation_z(a) * car.phys.rot_mat;
            env.arena.set_car_state(i, car.core());
        }
    }
    if kickoff_fix {
        for i in 0..state.cars.len() {
            env.arena.edit_car_state_full(i, |s| s.flip_time = 1.0);
        }
        for i in 0..state.cars.len() {
            env.arena.refresh_car_contacts(i);
        }
    }
    let state = env.current_state();
    env.shared_info.reset(&state);
    env.observations.reset(&state, &mut env.shared_info);
    let obs = env.observations.build_obs(&state, &mut env.shared_info);
    (state, obs)
}

fn galactus_worker(
    mix: &[WeightedSetter],
    ckpt: &Path,
    gdir: &Path,
    games: usize,
    dump: Option<&Path>,
    seed: u64,
) -> [u64; 11] {
    use indococo_bot::galactus as gx;
    use rlgymppo::ExternalPolicy;
    use std::io::Write;
    const ENVS: usize = 8;
    let dev = Device::flex();
    let na = load_actor(ckpt, &dev);
    let gal = gx::GalactusPolicy::load(gdir, &dev).expect("galactus weights");
    let mut dump = dump.map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("dump")));
    let mut dumped = 0usize;
    // out: wins, losses, draws, steps, candidate car-steps, dodges, kickoff cars, kickoff flips, half-flips,
    // window links via the trigger, window links raw
    let mut out = [0u64; 11];
    let mut started = 0usize;
    struct G {
        env: BotEnv,
        state: GameState,
        obs: Vec<Vec<f32>>,
        a_team: u8,
        live: bool,
        flips: indococo_bot::h2h_counters::FlipCounter,
        links: indococo_bot::h2h_counters::LinkCounter,
        gid: usize,
    }
    // V2f2 eval seeding. Both policies here are greedy, so with OS-random kickoff spawns and no noise the 104 games
    // collapse onto a few dozen (spawn, side) pairs (EXPERIMENTS.md "V2f2 eval seeding"). Now every game gets its own
    // reproducible seed: the kickoff spawn (`reset_to_random_kickoff(Some(game_seed))`), the +-60 uu / +-4 deg spawn
    // jitter (`H2H_JITTER=0` turns it off) and the candidate's 3% random actions (`RATES_RANDOM_ACTION`, as in h2h)
    // come from `seed` + the game's index in this worker. `GAL_LEGACY_SEEDING=1` restores the old behaviour (for
    // measuring the duplicate rate only).
    let legacy = std::env::var("GAL_LEGACY_SEEDING").is_ok_and(|v| v == "1");
    let mut jrng = if legacy { h2h_jitter(false).then(|| SmallRng::seed_from_u64(rand::rng().next_u64())) } else { h2h_jitter(true).then(|| SmallRng::seed_from_u64(seed)) };
    let mut nrng = SmallRng::seed_from_u64(seed ^ 0x6761_6c61_6374_7573);
    let mut traj = traj_writer("galactus", seed);
    // V2f: the link trigger arms only the candidate's team (and only for a V2e-wide net); Galactus plays raw.
    let link_a = h2h_link_side(ckpt);
    let mut new_game = |k: usize, started: &mut usize| -> G {
        let a_team = (k % 2) as u8;
        rlgymppo::rlgym::rocketsim::Arena::v2f_set_link_teams(h2h_link_mask(link_a, false, a_team));
        let mut env = create_env(&RewardConfig::default(), mix);
        let gid = *started;
        let kseed = (!legacy).then(|| gal_kickoff_seed(seed, gid));
        let (state, obs) = jittered_reset_seeded(&mut env, jrng.as_mut(), kseed);
        let live = *started < games;
        *started += 1;
        let mut flips = indococo_bot::h2h_counters::FlipCounter::default();
        flips.reset(&env.get_shared_info().view(&state));
        let mut links = indococo_bot::h2h_counters::LinkCounter::default();
        links.reset(&link_counts(&env.arena));
        G { env, state, obs, a_team, live, flips, links, gid }
    };
    let mut gs: Vec<G> = (0..ENVS).map(|k| new_game(k, &mut started)).collect();
    let mut gobs = vec![0.0f32; gx::OBS_SIZE];
    let mut gmask = vec![false; gx::N_ACTIONS];
    while gs.iter().any(|g| g.live) {
        let mut oa = Vec::new();
        for g in gs.iter().filter(|g| g.live) {
            for (i, (info, _)) in g.state.cars.iter().enumerate() {
                if info.team as u8 == g.a_team {
                    oa.push(&g.obs[i]);
                }
            }
        }
        let aa = argmax_actions(&na, &oa, &dev);
        let mut ia = 0;
        for k in 0..ENVS {
            if !gs[k].live {
                continue;
            }
            let g = &mut gs[k];
            let mut acts = Vec::new();
            let mut ext = Vec::new();
            for (i, (info, car)) in g.state.cars.iter().enumerate() {
                if info.team as u8 == g.a_team {
                    let x = aa[ia];
                    acts.push(if !legacy && nrng.random_bool(RATES_RANDOM_ACTION) { nrng.random_range(0..N_ACTIONS) } else { x });
                    ia += 1;
                } else {
                    acts.push(0);
                    gal.build(&g.state, i, &mut gobs, &mut gmask);
                    let logits = gal.logits(&gobs, 1);
                    let a = gx::masked_argmax(&logits, &gmask, 1)[0];
                    if let Some(f) = dump.as_mut().filter(|_| dumped < 4000) {
                        let pred = gx::ball_prediction(&g.state.ball);
                        let plain = gx::build_obs_with_pred(&g.state, i, &pred, false);
                        let order = indococo_bot::obs::pad_order(&g.state);
                        let cars: Vec<_> = g.state.cars.iter().map(|(ci, c)| serde_json::json!({
                            "team": ci.team as u8, "pos": v3(c.phys.pos), "vel": v3(c.phys.vel),
                            "ang_vel": v3(c.phys.ang_vel),
                            "rot": [v3(c.phys.rot_mat.x_axis), v3(c.phys.rot_mat.y_axis), v3(c.phys.rot_mat.z_axis)],
                            "boost": c.boost, "on_ground": indococo_bot::obs::flags(c).on_ground,
                            "has_flipped": c.has_flipped, "has_double_jumped": c.has_double_jumped,
                            "air_time_since_jump": c.air_time_since_jump, "is_demoed": c.is_demoed,
                            "has_jumped": c.has_jumped,
                            "controls": [c.controls.throttle, c.controls.steer, c.controls.pitch, c.controls.yaw,
                                c.controls.roll, f32::from(c.controls.jump), f32::from(c.controls.boost), f32::from(c.controls.handbrake)],
                        })).collect();
                        let lp = gal.logits(&plain, 1);
                        let ap = gx::masked_argmax(&lp, &gmask, 1)[0];
                        let pads: Vec<f32> = order.iter().map(|&p| g.state.boost_pads[p].1.cooldown).collect();
                        let line = serde_json::json!({
                            "car": i, "cars": cars, "pads": pads,
                            "ball": {"pos": v3(g.state.ball.phys.pos), "vel": v3(g.state.ball.phys.vel), "ang_vel": v3(g.state.ball.phys.ang_vel)},
                            "obs": plain, "mask": gmask, "logits": lp, "action": ap, "action_played": a,
                        });
                        writeln!(f, "{line}").expect("dump write");
                        dumped += 1;
                    }
                    ext.push((i, car.controls, gx::controls_of(a)));
                }
            }
            g.env.pre_step(&g.state, &acts);
            for &(i, held, _) in &ext {
                g.env.arena.set_car_controls(i, held);
            }
            // V2 1-tick dash-macro release for the candidate's cars only (as `env::step_env` in training / h2h).
            let mut rel = Vec::new();
            if rlgymppo::dash_macro::enabled() {
                for i in 0..g.env.arena.num_cars() {
                    if ext.iter().any(|e| e.0 == i) {
                        continue;
                    }
                    let st = g.env.arena.get_car_state(i);
                    let now = *g.env.arena.get_car_controls(i);
                    if rlgymppo::dash_macro::wants_release(st.prev_controls(), &now, st) {
                        rel.push((i, now));
                    }
                }
                for &(i, now) in &rel {
                    g.env.arena.set_car_controls(i, rlgymppo::rlgym::rocketsim::CarControls { jump: false, ..now });
                }
            }
            if rel.is_empty() {
                g.env.step_physics(gx::ACTION_DELAY);
            } else {
                g.env.step_physics(1);
                rlgymppo::dash_macro::restore(&mut g.env.arena, &rel);
                g.env.step_physics(gx::ACTION_DELAY - 1);
            }
            for &(i, _, new) in &ext {
                g.env.arena.set_car_controls(i, new);
            }
            g.env.step_physics(gx::TICK_SKIP - gx::ACTION_DELAY);
            let res = g.env.post_step();
            out[3] += 1;
            {
                let view = g.env.get_shared_info().view(&res.state);
                traj_line(&mut traj, g.gid, g.a_team, &view, res.is_terminal || res.truncated);
                let fe = g.flips.step(&view);
                let lk = g.links.step(&link_counts(&g.env.arena));
                for (i, c) in view.cars.iter().enumerate() {
                    if c.team != g.a_team {
                        continue;
                    }
                    let (lt, lr) = lk.get(i).copied().unwrap_or((0, 0));
                    out[9] += u64::from(lt);
                    out[10] += u64::from(lr);
                    out[4] += 1;
                    out[5] += u64::from(fe.dodges[i]);
                    out[8] += u64::from(fe.half_flips[i]);
                    if let Some(kd) = &fe.kickoff_done {
                        out[6] += 1;
                        out[7] += u64::from(kd[i]);
                    }
                }
            }
            if res.is_terminal || res.truncated {
                let view = g.env.get_shared_info().view(&res.state);
                match view.scoring_team() {
                    Some(t) if t == g.a_team => out[0] += 1,
                    Some(_) => out[1] += 1,
                    None => out[2] += 1,
                }
                *g = new_game(k, &mut started);
            } else {
                (g.state, g.obs) = (res.state, res.obs);
            }
        }
    }
    out
}

/// `nexto-h2h` / `necto-h2h`: the candidate checkpoint (greedy, CPU) against
/// Nexto or Necto (their TorchScript nets on LibTorch, CPU, one intra-op
/// thread per worker) in this process's team mode (`INDOCOCO_TEAM_SIZE`, both
/// sides, kickoff starts, first goal wins, 300 s / 30 s no-touch = draw).
/// The bots are replayed tick by tick as their RLBot `bot.py` runs them
/// ([`indococo_bot::nectofam::NfBot`]): own obs builder, decision 1 tick
/// after each 8-tick boundary, controls 6 (Nexto) / 7 (Necto) ticks later,
/// the scripted speedflip for the kickoff taker (`NF_KICKOFF=0` turns it
/// off), Nexto sampling during kickoffs. `NF_STOCHASTIC=<p>`: share of games
/// in which the bot samples (beta 0.5) every decision; default 0 (greedy, as
/// in RLBot). Works with any checkpoint width the process can load
/// (106 / 235 / 270 with the matching INDOCOCO_OBS_* flags). With `dump`,
/// worker 0 writes its first 3000 bot decisions (state, Rust obs, logits)
/// for `tools/nectofam/parity.py`. Kickoff spawns are jittered as in the
/// Python pool eval (see [`h2h_jitter`]; `H2H_JITTER=0` turns it off).
fn nf_h2h(kind: indococo_bot::nectofam::Kind, ckpt: &Path, dir: &Path, games: usize, threads: usize, dump: Option<&Path>) {
    if std::env::var("INDOCOCO_OBS_EXT").is_err() {
        // SAFETY: before any thread is spawned.
        unsafe { std::env::set_var("INDOCOCO_OBS_EXT", "1") };
    }
    tch::set_num_threads(1);
    init_from_default(true).expect("load collision meshes");
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind: indococo_bot::setters::SetterKind::Kickoff }];
    let stochastic: f32 = std::env::var("NF_STOCHASTIC").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let script = std::env::var("NF_KICKOFF").map_or(true, |v| v != "0");
    let per = games.div_ceil(threads);
    let t0 = std::time::Instant::now();
    let res: Vec<[u64; 6]> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let mix = &mix;
                let dump = if t == 0 { dump } else { None };
                s.spawn(move || nf_worker(kind, mix, ckpt, dir, per, 9100 + t as u64, stochastic, script, dump))
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    });
    let mut tot = [0u64; 6];
    for r in &res {
        for i in 0..6 {
            tot[i] += r[i];
        }
    }
    let [w, l, d, steps, decisions, scripted] = tot;
    let out = serde_json::json!({
        "a": ckpt, "b": format!("{}(torchscript)", kind.name()), "team_size": indococo_bot::obs::team_size(),
        "games": w + l + d, "wins": w, "losses": l, "draws": d,
        "win_rate_decisive": if w + l > 0 { w as f64 / (w + l) as f64 } else { 0.5 },
        "steps": steps, "bot_decisions": decisions, "scripted_kickoffs": scripted,
        "delay": kind.delay(), "stochastic": stochastic, "kickoff_script": script,
        "jitter": h2h_jitter(true),
        "device": format!("{:?}", indococo_bot::nectofam::NfModel::default_device()),
        "seconds": t0.elapsed().as_secs_f64(),
    });
    println!("{out}");
}

#[allow(clippy::too_many_arguments)]
fn nf_worker(
    kind: indococo_bot::nectofam::Kind,
    mix: &[WeightedSetter],
    ckpt: &Path,
    dir: &Path,
    games: usize,
    seed: u64,
    stochastic: f32,
    script: bool,
    dump: Option<&Path>,
) -> [u64; 6] {
    use indococo_bot::nectofam as nf;
    use std::collections::HashMap;
    use std::io::Write;
    const ENVS: usize = 8;
    const DUMP_MAX: usize = 3000;
    let dev = Device::flex();
    let jitter = h2h_jitter(true);
    let na = load_actor(ckpt, &dev);
    let model = nf::NfModel::load(kind, dir, nf::NfModel::default_device()).unwrap_or_else(|e| panic!("{e}"));
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut dump = dump.map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("dump")));
    let mut dumped = 0usize;
    let mut out = [0u64; 6];
    let mut traj = traj_writer(kind.name(), seed);
    let mut tap = tick_tap_writer(kind.name(), seed);
    let mut started = 0usize;
    struct G {
        env: BotEnv,
        state: GameState,
        obs: Vec<Vec<f32>>,
        a_team: u8,
        bots: Vec<Option<nf::NfBot>>,
        seq: Vec<u32>,
        uid: usize,
        live: bool,
    }
    let mut new_game = |k: usize, started: &mut usize, rng: &mut SmallRng| -> G {
        let mut env = create_env(&RewardConfig::default(), mix);
        let (state, obs) = jittered_reset(&mut env, jitter.then_some(&mut *rng));
        let a_team = (k % 2) as u8;
        let stoch = stochastic > 0.0 && rng.random::<f32>() < stochastic;
        let bots = state
            .cars
            .iter()
            .map(|(info, _)| (info.team as u8 != a_team).then(|| nf::NfBot::new(kind, stoch, script)))
            .collect();
        let n = state.cars.len();
        let live = *started < games;
        let uid = *started;
        *started += 1;
        G { env, state, obs, a_team, bots, seq: vec![0; n], uid, live }
    };
    let mut gs: Vec<G> = (0..ENVS).map(|k| new_game(k, &mut started, &mut rng)).collect();
    let lpr = match kind {
        nf::Kind::Nexto => 90,
        nf::Kind::Necto => 12,
    };
    while gs.iter().any(|g| g.live) {
        let mut oa = Vec::new();
        for g in gs.iter().filter(|g| g.live) {
            for (i, (info, _)) in g.state.cars.iter().enumerate() {
                if info.team as u8 == g.a_team {
                    oa.push(&g.obs[i]);
                }
            }
        }
        let aa = argmax_actions(&na, &oa, &dev);
        let mut ia = 0;
        for g in gs.iter_mut().filter(|g| g.live) {
            let acts: Vec<usize> = g
                .state
                .cars
                .iter()
                .map(|(info, _)| {
                    if info.team as u8 == g.a_team {
                        ia += 1;
                        aa[ia - 1]
                    } else {
                        0
                    }
                })
                .collect();
            g.env.pre_step(&g.state, &acts);
        }
        for tick in 0..TICK_SKIP_NF {
            let cur: Vec<Option<GameState>> = gs
                .iter()
                .map(|g| g.live.then(|| if tick == 0 { g.state.clone() } else { g.env.current_state() }))
                .collect();
            for (k, st) in cur.iter().enumerate() {
                if let Some(st) = st {
                    tick_tap_line(&mut tap, gs[k].uid, gs[k].a_team, tick, &StateView::from_game_state(st));
                }
            }
            // Decisions due on this tick, batched per entity count.
            let mut reqs: Vec<(usize, usize, nf::NfObs, bool)> = Vec::new();
            for (k, g) in gs.iter_mut().enumerate() {
                let Some(st) = &cur[k] else { continue };
                for (i, b) in g.bots.iter_mut().enumerate() {
                    if let Some((o, s)) = b.as_mut().and_then(|bot| bot.begin_tick(st, i)) {
                        reqs.push((k, i, o, s));
                    }
                }
            }
            let mut decided: HashMap<(usize, usize), usize> = HashMap::new();
            let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (r, q) in reqs.iter().enumerate() {
                groups.entry(q.2.ents).or_default().push(r);
            }
            for (ents, idx) in groups {
                let (mut q, mut kv, mut mk) = (Vec::new(), Vec::new(), Vec::new());
                for &r in &idx {
                    q.extend_from_slice(&reqs[r].2.q);
                    kv.extend_from_slice(&reqs[r].2.kv);
                    mk.extend_from_slice(&reqs[r].2.mask);
                }
                let logits = model.logits(ents, &q, &kv, &mk, idx.len());
                for (j, &r) in idx.iter().enumerate() {
                    let (k, i, ref o, s) = reqs[r];
                    let l = &logits[j * lpr..(j + 1) * lpr];
                    let a = nf::pick(kind, l, s, &mut rng);
                    decided.insert((k, i), a);
                    out[4] += 1;
                    if let Some(f) = dump.as_mut().filter(|_| dumped < DUMP_MAX) {
                        let st = cur[k].as_ref().expect("live");
                        let cars: Vec<_> = st.cars.iter().map(|(ci, c)| {
                            let fl = indococo_bot::obs::flags(c);
                            serde_json::json!({
                                "team": ci.team as u8, "pos": v3(c.phys.pos), "vel": v3(c.phys.vel), "ang_vel": v3(c.phys.ang_vel),
                                "rot": [v3(c.phys.rot_mat.x_axis), v3(c.phys.rot_mat.y_axis), v3(c.phys.rot_mat.z_axis)],
                                "boost": c.boost, "on_ground": fl.on_ground, "has_flipped": c.has_flipped,
                                "has_double_jumped": c.has_double_jumped, "air_time_since_jump": c.air_time_since_jump,
                                "has_jumped": c.has_jumped, "is_demoed": c.is_demoed,
                            })
                        }).collect();
                        let line = serde_json::json!({
                            "kind": kind.name(), "uid": gs[k].uid, "car": i, "seq": gs[k].seq[i], "tick": st.tick_count,
                            "cars": cars,
                            "ball": {"pos": v3(st.ball.phys.pos), "vel": v3(st.ball.phys.vel), "ang_vel": v3(st.ball.phys.ang_vel)},
                            "pads_active": nf::pads_active(st).to_vec(), "kickoff": nf::kickoff_phase(st), "stochastic": s,
                            "ents": o.ents, "q": o.q.to_vec(), "kv": o.kv, "mask": o.mask, "logits": l, "action": a,
                        });
                        writeln!(f, "{line}").expect("dump write");
                        dumped += 1;
                    }
                    gs[k].seq[i] += 1;
                }
            }
            for (k, g) in gs.iter_mut().enumerate() {
                let Some(st) = &cur[k] else { continue };
                for i in 0..g.bots.len() {
                    if let Some(bot) = g.bots[i].as_mut() {
                        let ko = bot.script && nf::kickoff_phase(st) && tick == 0;
                        let c = bot.end_tick(decided.get(&(k, i)).copied(), st, i);
                        if ko && c == nf::kickoff_rows()[0] && g.seq[i] <= 1 {
                            out[5] += 1;
                        }
                        g.env.arena.set_car_controls(i, nf::to_controls(&c));
                    }
                }
                // V2 dash macro for the candidate's cars only (as `step_env`): jump released for the first tick of a decision.
                let rel = if tick == 0 && rlgymppo::dash_macro::enabled() { rlgymppo::dash_macro::release(&mut g.env.arena) } else { Vec::new() };
                let (ours, theirs): (Vec<_>, Vec<_>) = rel.into_iter().partition(|&(i, _)| g.env.arena.get_car_info_and_state(i).0.team as u8 == g.a_team);
                rlgymppo::dash_macro::restore(&mut g.env.arena, &theirs);
                g.env.step_physics(1);
                rlgymppo::dash_macro::restore(&mut g.env.arena, &ours);
            }
        }
        for k in 0..ENVS {
            if !gs[k].live {
                continue;
            }
            let res = gs[k].env.post_step();
            out[3] += 1;
            {
                let tv = gs[k].env.get_shared_info().view(&res.state);
                traj_line(&mut traj, gs[k].uid, gs[k].a_team, &tv, res.is_terminal || res.truncated);
            }
            if res.is_terminal || res.truncated {
                let view = gs[k].env.get_shared_info().view(&res.state);
                match view.scoring_team() {
                    Some(t) if t == gs[k].a_team => out[0] += 1,
                    Some(_) => out[1] += 1,
                    None => out[2] += 1,
                }
                gs[k] = new_game(k, &mut started, &mut rng);
            } else {
                (gs[k].state, gs[k].obs) = (res.state, res.obs);
            }
        }
    }
    if let Some(f) = traj.as_mut() {
        use std::io::Write;
        f.flush().expect("traj flush");
    }
    if let Some(mut f) = dump {
        f.flush().expect("dump flush");
    }
    out
}

const TICK_SKIP_NF: u32 = indococo_bot::nectofam::TICK_SKIP;

/// Spacing analysis: with `TRAJ_DUMP=<prefix>`, `h2h` and `nexto-h2h` /
/// `necto-h2h` workers write one JSON line per policy step (ball, every car:
/// team, pos, vel, boost, demoed, cumulative ball touches, then forward and up
/// unit vectors from the sim rot mat) to `<prefix>.<tag>.<seed>.jsonl`, read by
/// `tools/team_spacing.py`. Extra rotation fields are appended so older readers
/// that use indices 0–9 keep working. Convert to an RLViser episode with
/// `tools/rlviser/traj_to_episode.py`.
type TrajW = Option<std::io::BufWriter<std::fs::File>>;
fn traj_writer(tag: &str, seed: u64) -> TrajW {
    let p = std::env::var("TRAJ_DUMP").ok()?;
    Some(std::io::BufWriter::new(std::fs::File::create(format!("{p}.{tag}.{seed}.jsonl")).expect("traj dump")))
}
/// Per-TICK car state tap for detector checks (`chain_truth`): with `TICK_TAP=<prefix>`, `nexto-h2h` /
/// `necto-h2h` workers write one text line per game tick to `<prefix>.<tag>.<seed>.tick`:
/// `uid tick_in_decision a_team ticks | per car: team flipped flip_time_ms wheels wheels_on_ball hspeed z boost demoed`.
/// `tick_in_decision` 0 is the state the trainer's per-step detectors see.
fn tick_tap_writer(tag: &str, seed: u64) -> TrajW {
    let p = std::env::var("TICK_TAP").ok()?;
    Some(std::io::BufWriter::new(std::fs::File::create(format!("{p}.{tag}.{seed}.tick")).expect("tick tap")))
}
fn tick_tap_line(w: &mut TrajW, gid: usize, a_team: u8, t: u32, v: &StateView) {
    use std::io::Write;
    let Some(f) = w.as_mut() else { return };
    let cars: Vec<String> = v.cars.iter().map(|c| format!("{},{},{},{},{},{:.0},{:.0},{:.0},{}",
        c.team, u8::from(c.has_flipped), (c.flip_time * 1000.0).round(),
        c.wheels_with_contact.iter().filter(|&&w| w).count(), c.wheels_on_ball,
        c.vel.truncate().length(), c.pos.z, c.boost, u8::from(c.is_demoed()))).collect();
    writeln!(f, "{gid} {t} {a_team} {} {}", v.tick_count, cars.join(" ")).expect("tick tap write");
}
fn traj_line(w: &mut TrajW, gid: usize, a_team: u8, v: &StateView, done: bool) {
    use std::io::Write;
    let Some(f) = w.as_mut() else { return };
    let r = |x: f64| x.round();
    let ru = |x: f64| (x * 10000.0).round() / 10000.0; // unit vectors, 4 dp
    let cars: Vec<_> = v.cars.iter().map(|c| serde_json::json!([
        c.team, r(c.pos.x), r(c.pos.y), r(c.pos.z), r(c.vel.x), r(c.vel.y), r(c.vel.z),
        (c.boost * 100.0).round() / 100.0, u8::from(c.is_demoed()), c.ball_touches,
        // shortcut: append sim forward/up so RLViser / record-plays get real rotation (V2c);
        // older readers stop at index 9.
        ru(c.forward.x), ru(c.forward.y), ru(c.forward.z), ru(c.up.x), ru(c.up.y), ru(c.up.z),
    ])).collect();
    let b = &v.ball;
    let s = if done { v.scoring_team().map_or(-1, i64::from) } else { -1 };
    let line = serde_json::json!({"g": gid, "a": a_team, "t": v.tick_count,
        "b": [r(b.pos.x), r(b.pos.y), r(b.pos.z), r(b.vel.x), r(b.vel.y), r(b.vel.z)],
        "c": cars, "d": done, "s": s});
    writeln!(f, "{line}").expect("traj write");
}

/// `megabyte-obs`: dump Megabyte obs for various states.
/// Generates states and runs them for some time to deplete pads, creating non-kickoff obs.
fn megabyte_obs(mdir: &Path, _states_path: &Path) {
    use indococo_bot::megabyte as mx;
    use rlgymppo::ExternalPolicy;
    
    init_from_default(true).expect("load collision meshes");
    let dev = tch::Device::Cuda(0);
    let mb = mx::MegabytePolicy::load(mdir, dev).expect("megabyte weights");
    
    // Generate varied states: kickoffs and mid-game states with some pads consumed
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind: indococo_bot::setters::SetterKind::Kickoff }];
    let mut env = create_env(&RewardConfig::default(), &mix);
    
    eprintln!("Generating observations from simulated states (including depleted pads)...");
    let mut count = 0;
    for seed in 0..20 {
        let (mut state, _, _) = env.reset();
        
        // Advance the state by random steps to create varied pad states
        for _ in 0..(seed % 8) * 20 {
            let acts = vec![0; state.cars.len()];
            env.pre_step(&state, &acts);
            env.step_physics(8);
            state = env.post_step().state;
        }
        
        for car_idx in 0..state.cars.len() {
            let mut obs = vec![0.0f32; mx::OBS_SIZE];
            let mut mask = vec![false; mx::N_ACTIONS];
            mb.build(&state, car_idx, &mut obs, &mut mask);
            let actions = mb.infer(&obs, &mask, 1);
            
            let out = serde_json::json!({
                "state_idx": count,
                "car": car_idx,
                "obs": obs,
                "mask": mask,
                "action": actions[0],
            });
            println!("{out}");
            count += 1;
        }
    }
    eprintln!("✓ Generated {} observations", count);
}

/// `megabyte-logits`: read obs vectors from JSON and output logits + argmax.
/// Each line should be {"obs": [233 floats]}. Outputs {"logits": [90 floats], "action": int}.
fn megabyte_logits(mdir: &Path, obs_file: &Path) {
    use indococo_bot::megabyte as mx;
    use std::io::{BufRead, BufReader};
    
    init_from_default(true).expect("load collision meshes");
    let dev = tch::Device::Cuda(0);
    let mb = mx::MegabytePolicy::load(mdir, dev).expect("megabyte weights");
    
    let f = std::fs::File::open(obs_file).expect("open obs file");
    let reader = BufReader::new(f);
    
    for line in reader.lines() {
        let line = line.expect("read line");
        if line.trim().is_empty() {
            continue;
        }
        
        let json: serde_json::Value = serde_json::from_str(&line).expect("parse JSON");
        let obs_arr = json["obs"].as_array().expect("obs array");
        let obs: Vec<f32> = obs_arr.iter()
            .map(|v| v.as_f64().expect("obs float") as f32)
            .collect();
        
        if obs.len() != mx::OBS_SIZE {
            eprintln!("Warning: expected {} obs, got {}", mx::OBS_SIZE, obs.len());
            continue;
        }
        
        let mask = vec![false; mx::N_ACTIONS];
        let logits = mb.logits(&obs, 1);
        
        // Find argmax
        let mut max_idx = 0;
        let mut max_val = logits[0];
        for (i, &v) in logits.iter().enumerate() {
            if v > max_val {
                max_val = v;
                max_idx = i;
            }
        }
        
        let out = serde_json::json!({
            "logits": logits,
            "action": max_idx,
        });
        println!("{out}");
    }
}

fn megabyte_h2h(ckpt: &Path, mdir: &Path, games: usize, threads: usize) {
    // Ensure obs extension enabled for 106-wide actor (as galactus-h2h does)
    unsafe { std::env::set_var("INDOCOCO_OBS_EXT", "1"); }
    
    init_from_default(true).expect("load collision meshes");
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind: indococo_bot::setters::SetterKind::Kickoff }];
    let per = games.div_ceil(threads);
    let t0 = std::time::Instant::now();
    let res: Vec<[u64; 4]> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|t| {
            let mix = &mix;
            s.spawn(move || megabyte_worker(mix, ckpt, mdir, per))
        }).collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    });
    let mut tot = [0u64; 4];
    for r in &res { for i in 0..4 { tot[i] += r[i]; } }
    let [w, l, d, steps] = tot;
    let out = serde_json::json!({
        "a": ckpt, "b": "megabyte(rust)", "games": w + l + d, "wins": w, "losses": l, "draws": d,
        "win_rate_decisive": if w + l > 0 { w as f64 / (w + l) as f64 } else { 0.5 },
        "steps": steps, "seconds": t0.elapsed().as_secs_f64(),
    });
    println!("{out}");
}

fn megabyte_worker(mix: &[WeightedSetter], ckpt: &Path, mdir: &Path, games: usize) -> [u64; 4] {
    use indococo_bot::megabyte as mx;
    use rlgymppo::ExternalPolicy;
    const ENVS: usize = 8;
    let dev = Device::flex();
    let na = load_actor(ckpt, &dev);
    let mb = mx::MegabytePolicy::load(mdir, tch::Device::Cuda(0)).expect("megabyte weights");
    let mut out = [0u64; 4];
    let mut started = 0usize;
    struct G { env: BotEnv, state: GameState, obs: Vec<Vec<f32>>, a_team: u8, live: bool }
    let mut jrng = h2h_jitter(false).then(|| SmallRng::seed_from_u64(rand::rng().next_u64()));
    let mut new_game = |k: usize, started: &mut usize| -> G {
        let mut env = create_env(&RewardConfig::default(), mix);
        let (state, obs) = jittered_reset(&mut env, jrng.as_mut());
        let live = *started < games;
        *started += 1;
        G { env, state, obs, a_team: (k % 2) as u8, live }
    };
    let mut g: Vec<G> = (0..ENVS).map(|k| new_game(k, &mut started)).collect();
    let mut mb_obs: Vec<f32> = Vec::new();
    let mut mb_mask: Vec<bool> = Vec::new();
    loop {
        let live = g.iter().filter(|e| e.live).count();
        if live == 0 { break; }
        // Candidate actions (greedy), one per candidate car (all team sizes).
        let mut oa = Vec::new();
        for e in g.iter().filter(|e| e.live) {
            for (i, (info, _)) in e.state.cars.iter().enumerate() {
                if info.team as u8 == e.a_team {
                    oa.push(&e.obs[i]);
                }
            }
        }
        let aa = argmax_actions(&na, &oa, &dev);
        let mut ia = 0;
        // TM1: Megabyte drives EVERY car of the other team (was: only the first).
        let mut rows = 0usize;
        mb_obs.clear();
        mb_mask.clear();
        for k in 0..ENVS {
            if !g[k].live { continue; }
            for (i, (info, _)) in g[k].state.cars.iter().enumerate() {
                if info.team as u8 != g[k].a_team {
                    let (off, moff) = (mb_obs.len(), mb_mask.len());
                    mb_obs.resize(off + mx::OBS_SIZE, 0.0);
                    mb_mask.resize(moff + mx::N_ACTIONS, false);
                    mb.build(&g[k].state, i, &mut mb_obs[off..off + mx::OBS_SIZE], &mut mb_mask[moff..moff + mx::N_ACTIONS]);
                    rows += 1;
                }
            }
        }
        let mb_acts = mb.infer(&mb_obs, &mb_mask, rows);
        let mut im = 0;
        // Step environments with action delay protocol
        for k in 0..ENVS {
            if !g[k].live { continue; }
            let e = &mut g[k];
            // Build acts array in game order
            let mut acts = Vec::new();
            let mut ext = Vec::new();  // (car_idx, held_controls, new_controls)
            for (i, (info, car)) in e.state.cars.iter().enumerate() {
                if info.team as u8 == e.a_team {
                    acts.push(aa[ia]);
                    ia += 1;
                } else {
                    acts.push(0);  // placeholder
                    ext.push((i, car.controls, mx::controls_of(mb_acts[im])));
                    im += 1;
                }
            }
            // Apply candidate actions
            e.env.pre_step(&e.state, &acts);
            // Hold Megabyte's previous controls for ACTION_DELAY ticks
            for &(i, held, _) in &ext {
                e.env.arena.set_car_controls(i, held);
            }
            e.env.step_physics(mx::ACTION_DELAY);
            // Apply Megabyte's new controls for remaining ticks
            for &(i, _, new) in &ext {
                e.env.arena.set_car_controls(i, new);
            }
            e.env.step_physics(mx::TICK_SKIP - mx::ACTION_DELAY);
            let res = e.env.post_step();
            out[3] += 1;
            if res.is_terminal || res.truncated {
                let view = g[k].env.get_shared_info().view(&res.state);
                match view.scoring_team() {
                    Some(t) if t == g[k].a_team => out[0] += 1,
                    Some(_) => out[1] += 1,
                    None => out[2] += 1,
                }
                g[k] = new_game(k, &mut started);
            } else {
                (g[k].state, g[k].obs) = (res.state, res.obs);
            }
        }
    }
    out
}

/// `bench-infer <ckpt> <rows> <iters>`: per-decision inference cost of the
/// collector paths (one full-batch submit vs the two indexed submits of an
/// opponent iteration), on the training device.
fn bench_infer(ckpt: &Path, rows: usize, iters: usize) {
    let dev = device("torch");
    let mut a = new_model(&dev);
    a.actor = load_actor(ckpt, &dev);
    let b = a.clone();
    let mut fixed = new_model(&dev);
    fixed.actor = load_actor(ckpt, &dev);
    let w = obs_size();
    let obs: Vec<f32> = (0..rows * w).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
    let half: Vec<usize> = (0..rows).step_by(2).collect();
    let other: Vec<usize> = (1..rows).step_by(2).collect();
    let time = |name: &str, f: &mut dyn FnMut()| {
        for _ in 0..50 { f(); }
        let t = std::time::Instant::now();
        for _ in 0..iters { f(); }
        println!("{name}: {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / iters as f64);
    };
    time("full flat", &mut || { a.submit_react_flat(&obs, rows, w, &[], 0, &dev).wait(); });
    time("indexed half (current)", &mut || { a.submit_react_indexed_flat(&obs, w, &[], 0, &half, &dev).wait(); });
    time("two indexed, same model clone", &mut || {
        let p = a.submit_react_indexed_flat(&obs, w, &[], 0, &half, &dev);
        let q = b.submit_react_indexed_flat(&obs, w, &[], 0, &other, &dev);
        p.wait(); q.wait();
    });
    time("two indexed, separately loaded model", &mut || {
        let p = a.submit_react_indexed_flat(&obs, w, &[], 0, &half, &dev);
        let q = fixed.submit_react_indexed_flat(&obs, w, &[], 0, &other, &dev);
        p.wait(); q.wait();
    });
    time("indexed half (fixed only)", &mut || { fixed.submit_react_indexed_flat(&obs, w, &[], 0, &half, &dev).wait(); });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// TM3 `widen-pred` / `load_net_any` 235 -> 270: first layers of actor
    /// AND critic keep their rows bit for bit with exact zero rows after
    /// them, everything else is identical, and the widened nets give the
    /// source's outputs whatever the 35 new inputs hold.
    #[test]
    fn widen_pred_zero_rows_keep_the_function() {
        let dev = Device::flex();
        let (from, to) = (indococo_bot::obs::TEAM_OBS_SIZE, indococo_bot::obs::PRED_OBS_SIZE);
        assert_eq!((from, to), (235, 270));
        let (n, w) = (model_with_input(from, &dev), model_with_input(to, &dev));
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut vals = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
                })
                .collect()
        };
        let rows = 64;
        let x = vals(rows * from);
        let extra = vals(rows * (to - from));
        let mut xw = Vec::with_capacity(rows * to);
        for r in 0..rows {
            xw.extend_from_slice(&x[r * from..(r + 1) * from]);
            xw.extend_from_slice(&extra[r * (to - from)..(r + 1) * (to - from)]);
        }
        for (narrow, mut wide) in [(n.actor, w.actor), (n.critic, w.critic)] {
            let mut st = SafetensorsStore::from_bytes(None);
            narrow.clone().save_into(&mut st).expect("save");
            let bytes = widen_safetensors(&st.get_bytes().expect("bytes"), from, to);
            let mut st = SafetensorsStore::from_bytes(Some(bytes));
            wide.load_from(&mut st).expect("load widened");
            assert!(first_layer_extends(&narrow, &wide, from), "zero rows / identical tensors");
            let a = narrow.forward(Tensor::<2>::from_data(TensorData::new(x.clone(), [rows, from]), &dev));
            let b = wide.forward(Tensor::<2>::from_data(TensorData::new(xw.clone(), [rows, to]), &dev));
            let d = (a - b).abs().max().into_data().try_to_vec::<f32>().expect("diff")[0];
            assert!(d < 1e-4, "max |output diff| {d}");
        }
    }

    /// `widen_safetensors` keeps existing first-layer rows, zero-pads new
    /// rows, and refuses a non-safetensors (e.g. raw .bpk) blob instead of
    /// slicing past the buffer.
    /// KWI-34: a 270-wide critic widened by the `global_cars` block (172
    /// zero-init columns) gives the same V on obs||zeros at step 0, and the
    /// widened first layer leaves the original columns untouched.
    #[test]
    fn widen_global_cars_keeps_value_at_step0() {
        let dev = Device::flex();
        let from = indococo_bot::obs::PRED_OBS_SIZE;
        let to = from + indococo_bot::critic_extras::GLOBAL_WIDTH;
        let narrow = model_with_input(from, &dev).critic;
        let mut st = SafetensorsStore::from_bytes(None);
        narrow.clone().save_into(&mut st).expect("save");
        let wide_bytes = widen_safetensors(&st.get_bytes().expect("bytes"), from, to);
        let mut st = SafetensorsStore::from_bytes(Some(wide_bytes));
        let mut wide = model_with_input(to, &dev).critic;
        wide.load_from(&mut st).expect("load widened");
        assert!(first_layer_extends(&narrow, &wide, from));
        let rows = 4;
        let x: Vec<f32> = (0..rows * from).map(|i| ((i as f32) * 0.37).sin() * 0.8).collect();
        let mut xw = Vec::with_capacity(rows * to);
        for r in 0..rows {
            xw.extend_from_slice(&x[r * from..(r + 1) * from]);
            xw.extend(std::iter::repeat(0.0).take(to - from));
        }
        let a = narrow.forward(Tensor::<2>::from_data(TensorData::new(x, [rows, from]), &dev));
        let b = wide.forward(Tensor::<2>::from_data(TensorData::new(xw, [rows, to]), &dev));
        let d = (a - b).abs().max().into_data().try_to_vec::<f32>().expect("diff")[0];
        assert!(d < 1e-4, "max |V diff| {d}");
    }

    #[test]
    fn copy_file_unless_same_does_not_truncate() {
        let dir = std::env::temp_dir().join(format!("copy_unless_same_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp");
        let p = dir.join("actor.bpk");
        std::fs::write(&p, b"not-empty").expect("write");
        super::copy_file_unless_same(&p, &p);
        assert_eq!(std::fs::read(&p).expect("read self"), b"not-empty");
        let q = dir.join("other.bpk");
        super::copy_file_unless_same(&p, &q);
        assert_eq!(std::fs::read(&q).expect("read other"), b"not-empty");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn widen_safetensors_round_trip_and_rejects_non_safetensors() {
        let dev = Device::flex();
        let (from, to) = (8usize, 12usize);
        let narrow = model_with_input(from, &dev).critic;
        let mut st = SafetensorsStore::from_bytes(None);
        narrow.clone().save_into(&mut st).expect("save");
        let bytes = st.get_bytes().expect("bytes");
        let wide_bytes = widen_safetensors(&bytes, from, to);
        let mut st = SafetensorsStore::from_bytes(Some(wide_bytes.clone()));
        let mut wide = model_with_input(to, &dev).critic;
        wide.load_from(&mut st).expect("load widened");
        assert!(first_layer_extends(&narrow, &wide, from), "zero rows / identical tensors");
        let rows = 4;
        let x: Vec<f32> = (0..rows * from).map(|i| (i as f32) * 0.17 - 1.0).collect();
        let mut xw = Vec::with_capacity(rows * to);
        for r in 0..rows {
            xw.extend_from_slice(&x[r * from..(r + 1) * from]);
            xw.extend(std::iter::repeat(0.0).take(to - from));
        }
        let a = narrow.forward(Tensor::<2>::from_data(TensorData::new(x, [rows, from]), &dev));
        let b = wide.forward(Tensor::<2>::from_data(TensorData::new(xw, [rows, to]), &dev));
        let d = (a - b).abs().max().into_data().try_to_vec::<f32>().expect("diff")[0];
        assert!(d < 1e-4, "max |output diff| {d}");

        // Round-trip through a Burnpack file, the path widen_critic_extras uses.
        let dir = std::env::temp_dir().join(format!("widen_bpk_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp");
        let src = dir.join("critic.bpk");
        narrow.clone().save_file(&src).expect("save bpk");
        let loaded = model_with_input(from, &dev).critic.try_load_file(&src).expect("reload bpk");
        let mut st = SafetensorsStore::from_bytes(None);
        loaded.save_into(&mut st).expect("bpk to safetensors");
        let again = widen_safetensors(&st.get_bytes().expect("bytes"), from, to);
        assert_eq!(again, wide_bytes, "bpk->safetensors->widen should match a direct widen");
    }

    #[test]
    #[should_panic(expected = "not a safetensors file")]
    fn widen_safetensors_rejects_raw_bpk_header() {
        // 32-byte buffer whose first 8 bytes, read as a little-endian u64,
        // are much larger than the buffer (the critic.bpk failure mode).
        let mut bytes = vec![0u8; 32];
        bytes[..8].copy_from_slice(&31_601_668u64.to_le_bytes());
        let _ = widen_safetensors(&bytes, 8, 12);
    }

    fn cfg(warmup: u64, iterations: u64) -> TrainConfig {
        let text = include_str!("../../config/train.toml");
        let mut c: TrainConfig = toml::from_str(text).expect("train.toml");
        c.critic_warmup_steps = warmup;
        c.iterations = iterations;
        c
    }

    /// TM2 template with the launcher placeholders filled: parses, mode mix
    /// 35/40/25, setter mix sums to 1 with mechanic drills <= 22%.
    #[test]
    fn tm2_train_template_parses() {
        let mut text = include_str!("../../experiments/train_tm2.toml").to_string();
        for (k, v) in [
            ("@RUN@", "/tmp/tm2"), ("@ITERATIONS@", "1"), ("@WARM@", "0"), ("@HOLD@", "0"),
            ("@SNAP@", "/tmp/snap.f32"), ("@PREGOAL@", "/tmp/pregoal"), ("@TPI@", "300_000"), ("@MB@", "100_000"), ("@LR@", "5e-5"),
            ("@ENT@", "0.016"), ("@GAMMA@", "0.995"), ("@OPPCH@", "0.40"), ("@PASTW@", "1.0"),
            ("@DECAY@", "1_000_000_000"), ("@MINLR@", "0.4"),
        ] {
            text = text.replace(k, v);
        }
        assert!(!text.contains('@'), "unfilled placeholder");
        let c: TrainConfig = toml::from_str(&text).expect("train_tm2.toml");
        let mix = &c.team.as_ref().expect("[team]").mode_mix;
        assert_eq!((mix["1"], mix["2"], mix["3"]), (0.35, 0.40, 0.25));
        let total: f32 = c.state_setters.iter().map(|s| s.weight).sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
        let mech: f32 = c
            .state_setters
            .iter()
            .filter(|s| {
                ["backboard_double_tap", "reset_shot", "musty_setup", "air_near_ball", "air_reset"]
                    .contains(&s.kind.label())
            })
            .map(|s| s.weight)
            .sum();
        assert!(mech <= 0.2201, "{mech}");
        let labels: Vec<_> = c.state_setters.iter().map(|s| s.kind.label()).collect();
        assert!(labels.contains(&"reset_shot") && labels.contains(&"musty_setup"));
    }

    fn fill_train_placeholders(text: &str) -> String {
        let mut text = text.to_string();
        for (k, v) in [
            ("@RUN@", "/tmp/tm11"), ("@ITERATIONS@", "1"), ("@WARM@", "0"), ("@HOLD@", "0"),
            ("@SNAP@", "/tmp/snap.f32"), ("@PREGOAL@", "/tmp/pregoal"), ("@TPI@", "300_000"), ("@MB@", "100_000"), ("@LR@", "5e-5"),
            ("@ENT@", "0.016"), ("@GAMMA@", "0.995"), ("@OPPCH@", "0.40"), ("@PASTW@", "1.0"),
            ("@DECAY@", "1_000_000_000"), ("@MINLR@", "0.4"), ("@KEEP@", "3"),
        ] {
            text = text.replace(k, v);
        }
        text
    }

    fn share_of(shares: &[(&str, f32)], label: &str) -> f32 {
        shares.iter().find(|(l, _)| *l == label).map(|(_, w)| *w).unwrap_or(0.0)
    }

    /// V2b train template: train_v2 plus dash_macro / obs_wheels and a 0.08 chain_dash setter; same total weight.
    #[test]
    fn v2b_train_template_parses() {
        let parse = |s: &str| -> TrainConfig { toml::from_str(&fill_train_placeholders(s)).expect("train template") };
        let (a, b) = (parse(include_str!("../../experiments/train_v2.toml")), parse(include_str!("../../experiments/train_v2b.toml")));
        assert!(!a.dash_macro && !a.obs_wheels && b.dash_macro && b.obs_wheels);
        let total = |c: &TrainConfig| c.state_setters.iter().map(|s| s.weight).sum::<f32>();
        assert!((total(&a) - total(&b)).abs() < 1e-5);
        let cd: Vec<_> = b.state_setters.iter().filter(|s| s.kind.label() == "chain_dash").map(|s| s.weight).collect();
        assert_eq!(cd, [0.08]);
    }

    /// V2c train template: V2b's locks (macro, wheels) with the V2c start states; total 1.0; the mix builds.
    #[test]
    fn v2c_train_template_parses() {
        let text = fill_train_placeholders(include_str!("../../experiments/train_v2c.toml"));
        assert!(!text.contains('@'), "unfilled placeholder");
        let c: TrainConfig = toml::from_str(&text).expect("train_v2c.toml");
        assert!(c.dash_macro && c.obs_wheels);
        let total: f32 = c.state_setters.iter().map(|s| s.weight).sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
        let labels: Vec<_> = c.state_setters.iter().map(|s| s.kind.label()).collect();
        for l in ["angled_slow_start", "recovery", "demo_chase", "chain_dash", "kickoff"] {
            assert!(labels.contains(&l), "{l} missing: {labels:?}");
        }
        let _mix = indococo_bot::setters::build_mix::<indococo_bot::env::SharedInfo>(&c.state_setters);
    }

    /// V2d train template: V2c's locks, the V2d start states and mode mix; total 1.0; the mix builds.
    #[test]
    fn v2d_train_template_parses() {
        let text = fill_train_placeholders(include_str!("../../experiments/train_v2d.toml"));
        assert!(!text.contains('@'), "unfilled placeholder");
        let c: TrainConfig = toml::from_str(&text).expect("train_v2d.toml");
        assert!(c.dash_macro && c.obs_wheels);
        let total: f32 = c.state_setters.iter().map(|s| s.weight).sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
        let w = |l: &str| c.state_setters.iter().filter(|s| s.kind.label() == l).map(|s| s.weight).sum::<f32>();
        assert!((w("low_air_turn") - 0.12).abs() < 1e-6 && (w("low_boost_live") - 0.05).abs() < 1e-6);
        assert!(w("low_air_turn") >= 2.0 * w("recovery") - 1e-6, "low_air_turn is at least 2x recovery");
        let _mix = indococo_bot::setters::build_mix::<indococo_bot::env::SharedInfo>(&c.state_setters);
    }

    /// V2i train template: V2h's setters / locks unchanged plus [distill] on with Emmett's spec (base 0.05, cap 10%,
    /// d2500 stream-A gate, planner stride 16 K4 M2).
    #[test]
    fn v2i_train_template_parses() {
        let parse = |s: &str| -> TrainConfig { toml::from_str(&fill_train_placeholders(s)).expect("train template") };
        let (h, i) = (parse(include_str!("../../experiments/train_v2h.toml")), parse(include_str!("../../experiments/train_v2i.toml")));
        assert!(h.distill.is_none());
        let d = i.distill.clone().expect("[distill]");
        assert!(d.enabled && d.weight == 0.05 && d.cap_frac == 0.10 && d.cap_ref == "magnitude");
        assert_eq!((d.gate_dist, d.gate_opp, d.plan_stride, d.plan_k, d.plan_m), (2500.0, 1000.0, 16, 4, 2));
        assert!(d.min_fill >= d.batch && d.ring_cap >= 2 * d.min_fill);
        assert_eq!(d.ipc, "/tmp/tm11/distill.sock", "V2i runs the IPC teacher (the CUDA build refuses in-process teachers)");
        let sig = |c: &TrainConfig| c.state_setters.iter().map(|s| format!("{}:{}", s.kind.label(), s.weight)).collect::<Vec<_>>();
        assert_eq!(sig(&h), sig(&i), "V2h start-state mix unchanged");
        assert!(i.dash_macro && i.obs_wheels && i.epochs == 1 && !i.policy_bf16);
        assert_eq!((h.policy_lr, h.entropy, h.gamma, h.mini_batch_size), (i.policy_lr, i.entropy, i.gamma, i.mini_batch_size));
    }

    /// V2k-e rev 8 train template: [repress] on with the reviewed numbers (code default off), no [distill] (so only the Titan lines run).
    #[test]
    fn v2ke8_train_template_parses() {
        let parse = |s: &str| -> TrainConfig { toml::from_str(&fill_train_placeholders(s)).expect("train template") };
        let (e, e8) = (parse(include_str!("../../experiments/train_v2ke_ts4.toml")), parse(include_str!("../../experiments/train_v2ke8_ts4.toml")));
        assert!(e.repress.is_none() && e.distill.is_none() && e8.distill.is_none());
        let r = e8.repress.clone().expect("[repress]");
        assert!(r.enabled, "Gene approved the build: the v2ke8 config turns re-press on");
        assert_eq!((r.weight, r.cap_frac, r.titan_dir_weight, r.neg_scale), (0.05, 0.05, 0.0, 0.0));
        assert!(r.titan_neg && r.neg_keep.len() == 3);
        // Emmett item 2: an absolute origin (the rev 7 gate-passed save rev 8 starts from), never 0
        assert_eq!(r.fade_from, 78_131_600_000);
        assert!(indococo_bot::repress::check_fade_from(&r, 78_131_600_000).is_ok());
        assert_eq!((r.hold_steps, r.fade_steps), (200_000_000, 800_000_000));
        let d = indococo_bot::repress::RepressCfg::default();
        assert_eq!((d.enabled, d.heavy_ticks, d.window_ticks, d.tail_weight, d.late_weight), (false, r.heavy_ticks, r.window_ticks, r.tail_weight, r.late_weight));
    }

    /// V2i IPC round trip: a trainer env state + its obs -> snapshot frame over a real Unix socket pair -> the teacher
    /// rebuilds a CPU arena (same car / ball state, same physics for 8 ticks) -> chain_search label -> label frame back ->
    /// the trainer's ring holds the trainer's own obs row with a valid stream-A action.
    #[test]
    fn v2i_ipc_round_trip() {
        use indococo_bot::distill::{Kind, Ring, STREAM_CHAIN, ipc, nearest_action};
        use rlgymppo::rlgym::rocketsim::Vec3A;
        let _ = rlgymppo::rlgym::rocketsim::init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true);
        let mut trainer = teacher_env(1);
        trainer.arena.sleep_ball();
        trainer.arena.edit_ball_state(|b| b.phys.pos = Vec3A::new(3500.0, 4500.0, 93.0));
        let seed = indococo_bot::chain_seed::link_seeds().iter().find(|s| !s.pre).expect("a land seed");
        trainer.arena.set_car_state_full(0, indococo_bot::chain_stage0::link_car(seed, None));
        trainer.arena.step_tick();
        let root = trainer.arena.clone();
        let obs = teacher_obs(&mut trainer, &root);
        let (mut a, mut b) = std::os::unix::net::UnixStream::pair().expect("socket pair");
        ipc::write_frame(&mut a, &ipc::encode_snap(Kind::Link, &root, 0, &obs)).expect("send snap");
        let w = ipc::decode_snap(&ipc::read_frame(&mut b).expect("recv snap")).expect("decode snap");
        assert_eq!((w.kind, w.car), (Kind::Link, 0));
        assert_eq!(w.obs, obs, "snapshot carries the trainer's obs rows exactly");
        let rebuilt = || {
            let mut t = teacher_env(1).arena.clone();
            assert!(ipc::apply(&w, &mut t), "same cars / teams / pads");
            t
        };
        let mut teacher = rebuilt();
        for i in 0..root.num_cars() {
            let (x, y) = (root.get_car_state(i), teacher.get_car_state(i));
            assert_eq!((x.phys.pos, x.phys.vel, x.phys.ang_vel, x.phys.rot_mat), (y.phys.pos, y.phys.vel, y.phys.ang_vel, y.phys.rot_mat), "car {i} phys");
            assert_eq!((x.has_jumped, x.has_flipped, x.boost, x.is_on_ground(), x.num_wheels_in_contact()), (y.has_jumped, y.has_flipped, y.boost, y.is_on_ground(), y.num_wheels_in_contact()), "car {i} flags");
        }
        assert_eq!(root.get_ball_state().phys.pos, teacher.get_ball_state().phys.pos);
        let mut src = root.clone();
        for _ in 0..8 {
            src.step_tick();
            teacher.step_tick();
        }
        for i in 0..root.num_cars() {
            let dp = (src.get_car_state(i).phys.pos - teacher.get_car_state(i).phys.pos).length();
            assert!(dp < 1.0, "car {i}: rebuilt arena drifted {dp} uu in 8 ticks");
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().expect("pool");
        let ctl = chain_label(Kind::Link, &rebuilt(), 0, w.base, &pool, &mut Default::default()).expect("the land seed gives a link label");
        let act = nearest_action(&ctl);
        ipc::write_frame(&mut b, &ipc::encode_label(STREAM_CHAIN, act, &w.obs[0])).expect("send label");
        let (stream, got, row) = ipc::decode_label(&ipc::read_frame(&mut a).expect("recv label")).expect("decode label");
        let mut ring = Ring::new(16);
        ring.push(stream, row, got);
        let (ro, ra, split) = ring.sample(4, &mut SmallRng::seed_from_u64(1)).expect("ring rows");
        assert_eq!(split, [4, 0], "stream A only");
        assert!(act < N_ACTIONS && ra.iter().all(|&x| x == act as i64));
        assert_eq!(&ro[..obs[0].len()], obs[0].as_slice(), "ring row = the trainer's obs row");
    }

    /// TM11 train template: per-mode shares match the §2 table; replay is
    /// exactly 0 in 2v2/3v3; defend_carry is in the mix.
    #[test]
    fn tm11_train_template_parses() {
        let text = fill_train_placeholders(include_str!("../../experiments/train_tm11.toml"));
        assert!(!text.contains('@'), "unfilled placeholder");
        let c: TrainConfig = toml::from_str(&text).expect("train_tm11.toml");
        let mix = indococo_bot::setters::build_mix::<indococo_bot::env::SharedInfo>(&c.state_setters);
        let labels: Vec<_> = c.state_setters.iter().map(|s| s.kind.label()).collect();
        assert!(labels.contains(&"defend_carry"), "{labels:?}");
        let cases: &[(usize, Option<&str>, &str, f32)] = &[
            (1, None, "kickoff", 0.15 / 1.09),
            (1, None, "defend_carry", 0.09 / 1.09),
            (1, None, "replay", 0.09 / 1.09),
            (1, None, "team_play", 0.15 / 1.09),
            (2, None, "kickoff", 0.15),
            (2, None, "defend_carry", 0.09),
            (2, None, "replay", 0.0),
            (2, None, "team_play", 0.15),
            (3, None, "kickoff", 0.20 / 1.05),
            (3, None, "defend_carry", 0.09 / 1.05),
            (3, None, "replay", 0.0),
            (3, None, "team_play", 0.15 / 1.05),
            (1, Some("galactus"), "kickoff", 0.15 / 1.25),
            (1, Some("galactus"), "defend_carry", 0.25 / 1.25),
            (1, Some("galactus"), "replay", 0.09 / 1.25),
            (1, Some("galactus"), "team_play", 0.15 / 1.25),
            (2, Some("galactus"), "kickoff", 0.15 / 1.16),
            (2, Some("galactus"), "defend_carry", 0.25 / 1.16),
            (2, Some("galactus"), "replay", 0.0),
            (2, Some("galactus"), "team_play", 0.15 / 1.16),
            (3, Some("galactus"), "kickoff", 0.20 / 1.21),
            (3, Some("galactus"), "defend_carry", 0.25 / 1.21),
            (3, Some("galactus"), "replay", 0.0),
            (3, Some("galactus"), "team_play", 0.15 / 1.21),
        ];
        for &(per_team, opp, label, want) in cases {
            let shares = mix.shares(per_team, opp);
            let got = share_of(&shares, label);
            assert!((got - want).abs() < 1e-4, "{per_team}v vs {opp:?} {label}: got {got} want {want}");
        }
        for per_team in [2usize, 3] {
            let shares = mix.shares(per_team, None);
            assert_eq!(share_of(&shares, "replay"), 0.0, "replay in {per_team}v");
        }
    }

    #[test]
    fn st35_pfsp_section_parses_and_is_off_by_default() {
        assert!(cfg(0, 0).pfsp.is_none());
        let text = format!(
            "{}\n[pfsp]\nself_share = 0.30\npast_share = 0.20\nfloor = 0.03\npinned = [\"HUNT_final\", \"FR4_final\"]\nlog = \"/tmp/pfsp.jsonl\"\n[pfsp.clamp]\ngalactus = [0.20, 0.26]\n",
            include_str!("../../config/train.toml")
        );
        let c: TrainConfig = toml::from_str(&text).expect("train.toml + [pfsp]");
        let p = c.pfsp.expect("pfsp");
        assert!(p.enabled && (p.league_share() - 0.5).abs() < 1e-12);
        assert_eq!(p.clamp["galactus"], [0.20, 0.26]);
        assert_eq!(p.pinned, vec!["HUNT_final".to_string(), "FR4_final".to_string()]);
    }

    /// The PFSP hook's mix reaches rlgymppo's pick: self 0.30, past 0.20,
    /// league 0.50 with Galactus at its 20% clamp floor (prior win rates).
    #[test]
    fn st35_pfsp_hook_drives_the_rlgymppo_pick() {
        use rand::SeedableRng;
        let mut p = indococo_bot::pfsp::PfspConfig::default();
        p.clamp.insert("galactus".into(), [0.20, 0.26]);
        p.pinned = vec!["HUNT_final".into(), "FR4_final".into()];
        let names = ["FR4_final", "ST25_final", "HUNT_final", "ripple", "galactus", "megabyte"];
        p.validate(&names).unwrap();
        indococo_bot::pfsp::install(p);
        let m = pfsp_mix_hook(&names, 3).expect("pfsp on");
        assert!((m.chance - 0.70).abs() < 1e-6 && (m.past_weight - 0.20).abs() < 1e-6);
        assert!((m.weights.iter().sum::<f32>() - 0.50).abs() < 1e-5);
        assert!((m.weights[4] - 0.20).abs() < 1e-5, "galactus {:?}", m.weights);
        assert!((m.weights[0] - 0.015).abs() < 1e-5 && (m.weights[2] - 0.015).abs() < 1e-5);
        // No past versions yet: past goes to self-play, league stays 0.50.
        let m0 = pfsp_mix_hook(&names, 0).unwrap();
        assert!((m0.chance - 0.50).abs() < 1e-6 && m0.past_weight == 0.0);
        // Through SelfPlayConfig::pick_opponent_mix (no opponents loaded, so
        // only self vs past): 30% self-play, 70% past with a 0.7/0.2 mix.
        let cfg = SelfPlayConfig { train_against_old_versions: true, past_versions_weight: 0.0, ..Default::default() };
        let mix = rlgymppo::OpponentMix { chance: 0.7, past_weight: 0.2, weights: vec![] };
        let mut rng = SmallRng::seed_from_u64(5);
        let old = (0..100_000)
            .filter(|_| matches!(cfg.pick_opponent_mix(&mix, 2, &mut rng), Some(rlgymppo::OpponentPick::PastVersion(_))))
            .count();
        assert!((old as f64 / 1e5 - 0.70).abs() < 0.01, "old {old}");
        // Old versions off: never a past pick, all self-play.
        let off = SelfPlayConfig { train_against_old_versions: false, ..Default::default() };
        assert!((0..1000).all(|_| off.pick_opponent_mix(&mix, 2, &mut rng).is_none()));
        indococo_bot::pfsp::install(indococo_bot::pfsp::PfspConfig { enabled: false, ..Default::default() });
        assert!(pfsp_mix_hook(&names, 3).is_none());
    }

    #[test]
    fn warmup_freezes_policy_then_trains() {
        let c = cfg(30_000_000, 0);
        let p = plan_phases(&c, 0);
        assert_eq!(
            p,
            vec![
                Phase {
                    policy_lr: 0.0,
                    iterations: Some(300)
                },
                Phase {
                    policy_lr: c.policy_lr,
                    iterations: None
                },
            ]
        );
    }

    #[test]
    fn warmup_resumes_partially_and_is_skipped_when_done() {
        let c = cfg(30_000_000, 50);
        assert_eq!(plan_phases(&c, 29_950_000)[0].iterations, Some(1));
        assert_eq!(
            plan_phases(&c, 30_000_000),
            vec![Phase {
                policy_lr: c.policy_lr,
                iterations: Some(50)
            }]
        );
        assert_eq!(plan_phases(&cfg(0, 0), 0).len(), 1);
    }

    fn parse(extra: &str) -> TrainConfig {
        let text = format!("{}\n{extra}", include_str!("../../config/train.toml"));
        toml::from_str(&text).expect("train config")
    }

    #[test]
    fn defaults_keep_the_previous_behavior() {
        let c = parse("");
        assert_eq!(c.lr_schedule.schedule(100_000), LrSchedule::Constant);
        assert_eq!(c.opponents.chance, 0.15);
        assert!(c.opponents.fixed.is_empty());
        assert_eq!(c.state_setters, default_mix());
        assert!(c.async_collect, "overlap is the default");
        assert!(!c.collect_stream_priority);
        assert_eq!(c.nf_intra_threads, 0);
        assert_eq!(c.mask_upload, MaskUpload::I64);
        assert!(!c.pinned_upload);
        assert_eq!(c.league_bots_device, LeagueBotsDevice::Default);
    }

    #[test]
    fn speed_flags_parse_and_async_default_on() {
        let c = parse("async_collect = true\nleague_bots_device = \"cuda\"\n");
        assert!(c.async_collect);
        assert_eq!(c.league_bots_device, LeagueBotsDevice::Cuda);
        let cpu = parse("league_bots_device = \"cpu\"\n");
        assert_eq!(cpu.league_bots_device, LeagueBotsDevice::Cpu);
        assert!(cpu.async_collect);
        assert!(!parse("async_collect = false\n").async_collect);
        assert!(!cpu.collect_stream_priority);
        let prio = parse("async_collect = true\ncollect_stream_priority = true\nnf_intra_threads = 4\n");
        assert!(prio.async_collect);
        assert!(prio.collect_stream_priority);
        assert_eq!(prio.nf_intra_threads, 4);
    }

    #[test]
    fn async_collect_env_override() {
        assert!(!async_collect_override(Some("0"), true));
        assert!(!async_collect_override(Some(" Off "), true));
        assert!(async_collect_override(Some("1"), false));
        assert!(async_collect_override(None, true));
        assert!(!async_collect_override(None, false));
        assert!(async_collect_override(Some("maybe"), true));
    }

    #[test]
    fn speed_keys_before_first_table_parse() {
        let base = include_str!("../../config/train.toml");
        let tables = concat!(
            "\n[[opponents.external]]\n",
            "name = \"nexto\"\n",
            "kind = \"nexto\"\n",
            "path = \"/tmp/nexto\"\n",
            "weight = 0.3\n",
            "replicas = 8\n",
            "chunk_rows = 64\n",
        );
        let with_tables = format!("{base}{tables}");
        // Same bug as appending after the last table: these keys must be rejected.
        let after = format!(
            "{with_tables}nf_intra_threads = 2\nasync_collect = true\ncollect_stream_priority = true\n"
        );
        let err = toml::from_str::<TrainConfig>(&after)
            .expect_err("keys after [[opponents.external]] must fail")
            .to_string();
        assert!(
            err.contains("nf_intra_threads")
                || err.contains("unknown")
                || err.contains("did not expect")
                || err.contains("unused"),
            "unexpected deny_unknown_fields error: {err}"
        );

        let keys = "nf_intra_threads = 2\nasync_collect = true\ncollect_stream_priority = true\n";
        let idx = with_tables
            .find("[[opponents.external]]")
            .expect("fixture table");
        let before = format!("{}{}{}", &with_tables[..idx], keys, &with_tables[idx..]);
        let c: TrainConfig = toml::from_str(&before).expect("top-level speed keys");
        assert_eq!(c.nf_intra_threads, 2);
        assert!(c.async_collect);
        assert!(c.collect_stream_priority);
        assert_eq!(c.opponents.external.len(), 1);
        assert_eq!(c.opponents.external[0].replicas, 8);
        assert_eq!(c.opponents.external[0].chunk_rows, 64);
    }

    #[test]
    fn mask_upload_and_pinned_parse_and_default_off() {
        let c = parse("");
        assert_eq!(c.mask_upload, MaskUpload::I64);
        assert!(!c.pinned_upload);
        let on = parse("mask_upload = \"auto\"\npinned_upload = true\n");
        assert_eq!(on.mask_upload, MaskUpload::Auto);
        assert!(on.pinned_upload);
        let u8 = parse("mask_upload = \"u8\"\n");
        assert_eq!(u8.mask_upload, MaskUpload::U8);
        assert!(!u8.pinned_upload);
    }

    #[test]
    fn critic_layers_default_to_layers_and_parse() {
        let c = parse("");
        assert!(c.critic_layers.is_none());
        assert_eq!(critic_layer_sizes(&c), LAYERS.to_vec());
        let small = parse("critic_layers = [1024, 1024, 512, 512]\n");
        assert_eq!(small.critic_layers.as_deref(), Some([1024, 1024, 512, 512].as_slice()));
        assert_eq!(
            critic_layer_sizes(&small),
            vec![1024, 1024, 512, 512]
        );
        assert_eq!(critic_layer_sizes(&c), LAYERS.to_vec());
    }

    #[test]
    fn reinit_critic_round_trip_and_shape_mismatch() {
        let dev = Device::flex();
        let root = std::env::temp_dir().join(format!(
            "indococo-reinit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("time")
                .as_nanos()
        ));
        let src = root.join("src");
        let dst = root.join("dst");
        std::fs::create_dir_all(&src).expect("src dir");
        dev.seed(1);
        let src_model = model_with_input(obs_size(), &dev);
        src_model
            .actor
            .clone()
            .save_file(src.join("actor.bpk"))
            .expect("save src actor");
        src_model
            .critic
            .clone()
            .save_file(src.join("critic.bpk"))
            .expect("save src critic");
        // Minimal stats.toml: only fields with defaults can be omitted if
        // Stats has serde defaults; write a cumulative_timesteps key at least.
        std::fs::write(src.join("stats.toml"), "cumulative_timesteps = 0\n")
            .expect("write stats");
        let layers = [1024usize, 1024, 512, 512];
        let spec = "1024,1024,512,512";
        reinit_critic(&src, &dst, spec, 0);
        assert!(dst.join("actor.bpk").is_file());
        assert!(dst.join("critic.bpk").is_file());
        assert!(dst.join("stats.toml").is_file());
        // No optimizer files.
        for name in ["policy_opt.mpk", "value_opt.mpk", "optimizer.mpk", "policy_opt.bpk", "value_opt.bpk"] {
            assert!(!dst.join(name).exists(), "unexpected optimizer file {name}");
        }
        // Same actor bytes.
        let src_actor = std::fs::read(src.join("actor.bpk")).unwrap();
        let dst_actor = std::fs::read(dst.join("actor.bpk")).unwrap();
        assert_eq!(src_actor, dst_actor, "reinit-critic must copy actor.bpk unchanged");
        // Load with matching critic_layers succeeds.
        let ok = model_with_critic_layers(obs_size(), &dev, &layers)
            .critic
            .try_load_file(dst.join("critic.bpk"));
        assert!(ok.is_ok(), "load with critic_layers should succeed: {ok:?}");
        // Load without (default LAYERS template) fails, and the message is loud.
        let err = model_with_input(obs_size(), &dev)
            .critic
            .try_load_file(dst.join("critic.bpk"))
            .expect_err("load without critic_layers must fail");
        let msg = format!("{err}");
        assert!(
            msg.to_lowercase().contains("shape")
                || msg.to_lowercase().contains("mismatch")
                || msg.contains("2048")
                || msg.contains("1024"),
            "shape-mismatch error should mention shapes, got: {msg}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn speed_variants_default_and_subset() {
        let default = parse_speed_variants(None);
        assert_eq!(
            default.iter().map(|(n, _, _, _)| *n).collect::<Vec<_>>(),
            ["off", "async", "async_prio", "league_cuda", "league_cpu", "both", "both_cpu"]
        );
        let subset = parse_speed_variants(Some("off,async,async_prio"));
        assert_eq!(subset.len(), 3);
        assert_eq!(subset[0].0, "off");
        assert!(!subset[0].1);
        assert!(!subset[0].2);
        assert!(subset[1].1);
        assert!(!subset[1].2);
        assert!(subset[2].1 && subset[2].2);
        assert_eq!(parse_speed_variants(Some("")).len(), 7);
    }

    #[test]
    fn lr_schedule_converts_steps_to_iterations() {
        let c = parse(
            "[lr_schedule]\nkind = \"cosine\"\nhold_steps = 300_000_000\ndecay_steps = 250_000_000\nmin_scale = 0.1",
        );
        let s = c.lr_schedule.schedule(100_000);
        assert_eq!(
            s,
            LrSchedule::HoldThenDecay {
                hold_iterations: 3000,
                decay_iterations: 2500,
                min_scale: 0.1,
                shape: DecayShape::Cosine
            }
        );
        assert_eq!(s.scale(3000), 1.0);
        assert!((s.scale(5500) - 0.1).abs() < 1e-6);
        assert!(toml::from_str::<LrScheduleConfig>("kind = \"step\"").is_err());
    }

    #[test]
    fn opponents_and_state_setters_parse() {
        let c = parse(
            r#"
            [opponents]
            chance = 0.3
            past_versions_weight = 2.0
            [[opponents.fixed]]
            name = "1v1.pt"
            checkpoint = "opponents/1v1"
            weight = 1.0

            [[state_setters]]
            kind = "kickoff"
            weight = 1.0
            [[state_setters]]
            kind = "air_near_ball"
            weight = 1.0
            "#,
        );
        assert_eq!(c.opponents.chance, 0.3);
        assert_eq!(c.opponents.fixed[0].checkpoint, Path::new("opponents/1v1"));
        assert_eq!(c.state_setters.len(), 2);
    }

    /// TM13 train template: entropy 0.008, Galactus clamp [0.10, 0.18],
    /// self_share 0.55, L1+L2 on, L3 off, critic extras empty, pre-goal
    /// replay present at weight 0 with per-mode paths.
    #[test]
    fn tm13_train_template_parses() {
        let text = fill_train_placeholders(include_str!("../../experiments/train_tm13.toml"));
        assert!(!text.contains('@'), "unfilled placeholder");
        let c: TrainConfig = toml::from_str(&text).expect("train_tm13.toml");
        assert!((c.entropy - 0.008).abs() < 1e-9, "entropy {}", c.entropy);
        assert_eq!(c.mask_upload, MaskUpload::Auto);
        assert!(c.pinned_upload);
        assert!(c.critic_layers.is_none(), "L3 small critic must stay off");
        assert!(c.critic.extra_inputs.is_empty(), "{:?}", c.critic.extra_inputs);
        let p = c.pfsp.as_ref().expect("[pfsp]");
        assert!((p.self_share - 0.55).abs() < 1e-9, "self_share {}", p.self_share);
        assert_eq!(p.clamp["galactus"], [0.10, 0.18]);
        let mut found = 0;
        for s in &c.state_setters {
            if let indococo_bot::setters::SetterKind::Replay(r) = &s.kind {
                if !r.paths.is_empty() {
                    found += 1;
                    assert!((s.weight - 0.0).abs() < 1e-9, "pregoal weight {}", s.weight);
                    assert_eq!(r.paths.get("2").map(String::as_str), Some("/tmp/pregoal_2v2.f32"));
                    assert_eq!(r.paths.get("3").map(String::as_str), Some("/tmp/pregoal_3v3.f32"));
                }
            }
        }
        assert_eq!(found, 1, "expected one pre-goal replay setter");
        let total: f32 = c.state_setters.iter().map(|s| s.weight).sum();
        // Same as train_tm12.toml (1v1 replay 0.09 is extra; mode-gated off in 2v2/3v3).
        assert!((total - 1.09).abs() < 1e-5, "setter weights sum to {total}");
    }
}

/// Steps of history kept per env for `snapshots` (a recorded state is taken
/// 0..=SNAP_LAG steps before the trigger, so the policy still has to set up).
const SNAP_LAG: usize = 15;

/// One car in a reset-shaped aerial spot: off the ground above 300 uu, the
/// ball above it (higher than 400 uu) within 1000 uu.
fn aerial_spot(state: &GameState, i: usize) -> bool {
    let car = &state.cars[i].1;
    let (c, b) = (car.phys.pos, state.ball.phys.pos);
    let wheels = car.wheels_with_contact().iter().any(Option::is_some);
    !wheels && c.z > 300.0 && b.z > 400.0 && b.z > c.z + 50.0 && (b - c).length() < 1000.0
}

fn snapshots_worker(mix: &[WeightedSetter], ckpt: &Path, steps: usize, seed: u64) -> Vec<f32> {
    const ENVS: usize = 16;
    let dev = Device::flex();
    let actor = load_actor(ckpt, &dev);
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut envs: Vec<_> = (0..ENVS)
        .map(|_| {
            let mut env = create_env(&RewardConfig::default(), mix);
            let (state, obs, _) = env.reset();
            (env, state, obs, std::collections::VecDeque::<Vec<f32>>::new(), [0u64; 2], 0u64)
        })
        .collect();
    let mut out = Vec::new();
    for _ in 0..steps.div_ceil(ENVS) {
        let obs: Vec<&Vec<f32>> = envs.iter().flat_map(|e| e.2.iter()).collect();
        let acts = argmax_actions(&actor, &obs, &dev);
        for (k, (env, state, o, hist, cool, t)) in envs.iter_mut().enumerate() {
            let label = env.get_shared_info().setter();
            let cars: Vec<_> = state.cars.iter().map(|(_, c)| c).collect();
            hist.push_back(indococo_bot::setters::encode_snapshot(&state.ball, &cars));
            if hist.len() > SNAP_LAG + 1 {
                hist.pop_front();
            }
            *t += 1;
            if matches!(label, "kickoff" | "random") {
                for i in 0..2 {
                    if aerial_spot(state, i) && *t >= cool[i] {
                        let lag = rng.random_range(0..hist.len());
                        out.extend_from_slice(&hist[hist.len() - 1 - lag]);
                        cool[i] = *t + 30;
                    }
                }
            }
            let a: Vec<usize> = (0..2)
                .map(|i| {
                    if rng.random_bool(0.05) { rng.random_range(0..N_ACTIONS) } else { acts[k * 2 + i] }
                })
                .collect();
            let res = env.step(state, &a);
            (*state, *o) = (res.state, res.obs);
            if res.is_terminal || res.truncated {
                let (s2, o2, _) = env.reset();
                (*state, *o) = (s2, o2);
                hist.clear();
                *cool = [0; 2];
                *t = 0;
            }
        }
    }
    out
}

/// Self-play `ckpt` over the setter mix and record aerial states near the
/// ball from kickoff/random episodes (see [`aerial_spot`]) for the `replay`
/// setter. Writes raw little-endian f32 records of `SNAPSHOT_LEN`.
fn snapshots(setters_toml: &Path, ckpt: &Path, steps: usize, threads: usize, out: &Path) {
    #[derive(Deserialize)]
    struct Mix {
        state_setters: Vec<WeightedSetter>,
    }
    init_from_default(true).expect("load collision meshes");
    let mix: Mix = toml::from_str(&std::fs::read_to_string(setters_toml).expect("read setters"))
        .expect("parse setters");
    let per = steps.div_ceil(threads);
    let all: Vec<f32> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let m = &mix.state_setters;
                s.spawn(move || snapshots_worker(m, ckpt, per, 1000 + t as u64))
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("worker")).collect()
    });
    let bytes: Vec<u8> = all.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(out, bytes).expect("write snapshots");
    println!(
        "{{\"snapshots\":{},\"steps\":{steps},\"out\":\"{}\"}}",
        all.len() / indococo_bot::setters::SNAPSHOT_LEN,
        out.display()
    );
}

/// 10 s ring at 15 Hz. On a goal (scored or conceded) emit 2–3 states at
/// random lags of 1–10 s.
const PREGOAL_RING: usize = 150;
const PREGOAL_LAG_MIN: usize = 15;
const PREGOAL_LAG_MAX: usize = 150;

fn snapshots_pregoal_worker(
    mix: &[WeightedSetter],
    ckpt: &Path,
    steps: usize,
    seed: u64,
    per_team: usize,
) -> Vec<f32> {
    const ENVS: usize = 8;
    let n_cars = per_team * 2;
    let dev = Device::flex();
    let actor = load_actor(ckpt, &dev);
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut envs: Vec<_> = (0..ENVS)
        .map(|_| {
            let mut env = create_env_sized(&RewardConfig::default(), mix, per_team);
            let (state, obs, _) = env.reset();
            (
                env,
                state,
                obs,
                std::collections::VecDeque::<Vec<f32>>::new(),
            )
        })
        .collect();
    let mut out = Vec::new();
    for _ in 0..steps.div_ceil(ENVS) {
        let obs: Vec<&Vec<f32>> = envs.iter().flat_map(|e| e.2.iter()).collect();
        let acts = argmax_actions(&actor, &obs, &dev);
        for (k, (env, state, o, hist)) in envs.iter_mut().enumerate() {
            let cars: Vec<(u8, &_)> = state
                .cars
                .iter()
                .map(|(info, c)| (u8::from(!info.team.is_blue()), c))
                .collect();
            hist.push_back(indococo_bot::setters::encode_snapshot_with_teams(&state.ball, &cars));
            if hist.len() > PREGOAL_RING {
                hist.pop_front();
            }
            let a: Vec<usize> = (0..n_cars)
                .map(|i| {
                    if rng.random_bool(0.05) {
                        rng.random_range(0..N_ACTIONS)
                    } else {
                        acts[k * n_cars + i]
                    }
                })
                .collect();
            let res = env.step(state, &a);
            let view = StateView::from_game_state(&res.state);
            if view.goal_scored() && hist.len() >= PREGOAL_LAG_MIN {
                let lo = PREGOAL_LAG_MIN.min(hist.len());
                let hi = PREGOAL_LAG_MAX.min(hist.len());
                let available = hi - lo + 1;
                let n_emit = if available >= 3 { rng.random_range(2..=3) } else { available.max(1) };
                let mut used = std::collections::BTreeSet::new();
                while used.len() < n_emit {
                    used.insert(rng.random_range(lo..=hi));
                }
                for lag in used {
                    let rec = &hist[hist.len() - lag];
                    out.extend_from_slice(rec);
                }
            }
            (*state, *o) = (res.state, res.obs);
            if res.is_terminal || res.truncated {
                let (s2, o2, _) = env.reset();
                (*state, *o) = (s2, o2);
                hist.clear();
            }
        }
    }
    out
}

/// Self-play `ckpt` and, on each goal (scored or conceded), write 2–3
/// versioned N-car snapshots from 1–10 s earlier. Writes
/// `<out_prefix>_2v2.f32` and `<out_prefix>_3v3.f32`.
fn snapshots_pregoal(setters_toml: &Path, ckpt: &Path, steps: usize, threads: usize, out_prefix: &Path) {
    #[derive(Deserialize)]
    struct Mix {
        state_setters: Vec<WeightedSetter>,
    }
    init_from_default(true).expect("load collision meshes");
    let mix: Mix = toml::from_str(&std::fs::read_to_string(setters_toml).expect("read setters"))
        .expect("parse setters");
    let per = steps.div_ceil(threads);
    for per_team in [2usize, 3] {
        let all: Vec<f32> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    let m = &mix.state_setters;
                    s.spawn(move || snapshots_pregoal_worker(m, ckpt, per, 2000 + 100 * per_team as u64 + t as u64, per_team))
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().expect("worker")).collect()
        });
        let rec = indococo_bot::setters::snapshot_record_len(per_team * 2, true);
        let n = if rec == 0 { 0 } else { all.len() / rec };
        let bytes = indococo_bot::setters::write_snapshot_bytes(per_team * 2, true, &all);
        let out = PathBuf::from(format!("{}_{per_team}v{per_team}.f32", out_prefix.display()));
        if let Some(dir) = out.parent() {
            std::fs::create_dir_all(dir).expect("create snapshot dir");
        }
        std::fs::write(&out, bytes).expect("write pregoal snapshots");
        println!(
            "{{\"pregoal_snapshots\":{n},\"mode\":\"{per_team}v{per_team}\",\"steps\":{steps},\"out\":\"{}\"}}",
            out.display()
        );
    }
}


/// Kickoff games of `a` against `b` in this process's team mode
/// (`INDOCOCO_TEAM_SIZE`), greedy with 3% random actions; `a` plays blue in
/// even envs and orange in odd ones. A game ends on a goal or after 300 s
/// (draw). Also counts flip resets and their goalward uses per side (all cars),
/// plus demos-for and demos-against.
/// Prints one JSON line: wins, losses, draws, win_rate_decisive, resets, demos_against.
/// `h2h` counters: 9 classic + TM1 team counters (see `h2h`).
/// TM5 live-play metrics: some teammate pair <800; 2+ cars within 1500 of
/// ball; 2+ within 1000 and closing >=200 uu/s; a living car goalside by
/// >=1500 uu. None while kickoff pending, a teammate demoed, or team <2.
fn live_spacing(v: &StateView, team: u8) -> Option<[bool; 4]> {
    if indococo_bot::team::kickoff_pending(v) { return None; }
    let cars: Vec<_> = v.cars.iter().filter(|c| c.team == team).collect();
    if cars.len() < 2 || cars.iter().any(|c| c.is_demoed()) { return None; }
    let pair = cars.iter().enumerate().any(|(i, c)| cars[i + 1..].iter().any(|o| c.pos.distance(o.pos) < 800.0));
    let near = cars.iter().filter(|c| c.pos.distance(v.ball.pos) < 1500.0).count() >= 2;
    let dc = cars.iter().filter(|c| {
        let d = v.ball.pos - c.pos;
        let n = d.length();
        n > 1e-6 && n < 1000.0 && c.vel.dot(d / n) >= 200.0
    }).count() >= 2;
    let deep = cars.iter().any(|c| c.attack_sign() * (v.ball.pos.y - c.pos.y) >= 1500.0);
    Some([pair, near, dc, deep])
}

#[cfg(test)]
mod spacing_tests {
    use super::*;
    use indococo_bot::state::CarView;
    #[test]
    fn live_spacing_matches_definition() {
        let mut v = StateView::default();
        v.ball.pos.y = 100.0; // not a pending kickoff
        let c = |y: f64, vy: f64| CarView { team: 0, pos: glam::DVec3::new(0.0,y,17.0), vel: glam::DVec3::new(0.0,vy,0.0), ..CarView::default() };
        v.cars = vec![c(-300.0, 1000.0), c(-500.0, 500.0)];
        assert_eq!(live_spacing(&v, 0), Some([true, true, true, false]));
        v.cars[1] = c(-2500.0, 0.0);
        assert_eq!(live_spacing(&v, 0), Some([false, false, false, true]));
        v.cars[1].demo_respawn_timer = 1.0;
        assert_eq!(live_spacing(&v, 0), None);
    }
}

/// TM6 role metrics for one team: the opponents have the ball (an
/// opponent is the closest living car to it, within 1000 uu) in `team`'s
/// half, and whether no living `team` car is within 1500 uu of the ball
/// (the "no challenger" case). None while the kickoff is pending.
fn opp_ball_own_half(v: &StateView, team: u8) -> Option<(bool, bool)> {
    if indococo_bot::team::kickoff_pending(v) { return None; }
    let closest = v.cars.iter().filter(|c| !c.is_demoed()).min_by(|a, b| {
        a.pos.distance(v.ball.pos).partial_cmp(&b.pos.distance(v.ball.pos)).unwrap_or(std::cmp::Ordering::Equal)
    })?;
    let sign = if team == 0 { 1.0 } else { -1.0 };
    let opp_ball = closest.team != team && closest.pos.distance(v.ball.pos) < 1000.0 && sign * v.ball.pos.y < 0.0;
    let challenger = v.cars.iter().any(|c| c.team == team && !c.is_demoed() && c.pos.distance(v.ball.pos) < 1500.0);
    Some((opp_ball, opp_ball && !challenger))
}

#[cfg(test)]
mod role_metric_tests {
    use super::*;
    use indococo_bot::state::CarView;
    #[test]
    fn no_challenger_needs_opponent_ball_in_own_half_and_no_teammate_near() {
        let mut v = StateView::default();
        v.ball.pos.y = -2000.0; // blue half, not a pending kickoff
        let c = |team: u8, y: f64| CarView { team, pos: glam::DVec3::new(0.0, y, 17.0), ..CarView::default() };
        v.cars = vec![c(0, -4500.0), c(1, -1800.0), c(0, 1000.0), c(1, 2000.0)];
        assert_eq!(opp_ball_own_half(&v, 0), Some((true, true)));
        v.cars[0].pos.y = -3000.0; // teammate within 1500 of the ball
        assert_eq!(opp_ball_own_half(&v, 0), Some((true, false)));
        assert_eq!(opp_ball_own_half(&v, 1), Some((false, false)), "orange: ball in blue's half");
        v.ball.pos = glam::DVec3::new(0.0, 0.0, 93.0);
        assert_eq!(opp_ball_own_half(&v, 0), None, "pending kickoff");
    }

    #[test]
    fn h2h_role_params_from_file() {
        use indococo_bot::team::RoleParams;
        let path = format!("{}/experiments/tm11.toml", env!("CARGO_MANIFEST_DIR"));
        let got = h2h_role_params_from(Some(&path));
        assert_eq!(
            got,
            RoleParams { margin: 300.0, hold: 8, obs_tiebreak: true, touch_mode: "hysteresis".into() }
        );
        assert_eq!(h2h_role_params_from(None), RoleParams::default());
        assert_eq!(h2h_role_params_from(Some("")), RoleParams::default());
    }

    /// V2f: only the armed side's team bit is set, whichever team side A plays.
    #[test]
    fn h2h_link_mask_per_side() {
        assert_eq!([h2h_link_mask(true, false, 0), h2h_link_mask(true, false, 1)], [1, 2]);
        assert_eq!([h2h_link_mask(false, true, 0), h2h_link_mask(true, true, 1), h2h_link_mask(false, false, 0)], [2, 3, 0]);
    }

    /// V2f2 eval seeding: every (worker, game) of a Galactus eval gets its own kickoff seed (the old eval had none:
    /// OS-random spawns + greedy policies = duplicate games), and the seed is reproducible.
    #[test]
    fn galactus_game_seeds_are_distinct_and_reproducible() {
        let all: Vec<u64> = (0..8u64).flat_map(|t| (0..40).map(move |g| gal_kickoff_seed(9000 + t, g))).collect();
        let uniq: std::collections::HashSet<_> = all.iter().collect();
        assert_eq!(uniq.len(), all.len(), "8 workers x 40 games: no repeated kickoff seed");
        assert_eq!(gal_kickoff_seed(9003, 7), gal_kickoff_seed(9003, 7));
        assert!(all.iter().all(|&s| s <= 0x7fff_ffff), "fits the engine's 31-bit seed");
    }

    #[test]
    fn n_h2h_in_sync() {
        assert_eq!(N_H2H, 81);
        assert_eq!(N_H2H, indococo_bot::h2h_counters::N_H2H);
    }
}

/// Role hysteresis for h2h role metrics: the run's `[team.roles]` from the reward
/// config named by H2H_REWARD_CONFIG, else RoleParams::default() (legacy h2h).
fn h2h_role_params_from(path: Option<&str>) -> indococo_bot::team::RoleParams {
    use indococo_bot::team::RoleParams;
    match path {
        None | Some("") => RoleParams::default(),
        Some(p) => RewardConfig::from_file(Path::new(p))
            .unwrap_or_else(|e| panic!("H2H_REWARD_CONFIG {p}: {e}"))
            .team
            .roles
            .unwrap_or_default(),
    }
}
fn h2h_role_params() -> indococo_bot::team::RoleParams {
    h2h_role_params_from(std::env::var("H2H_REWARD_CONFIG").ok().as_deref())
}

const N_H2H: usize = 81;

/// V2f: the h2h link trigger arms a side only with `INDOCOCO_V2E_LINK_TRIGGER=1` and a V2e-wide (348) actor at `ck`.
fn h2h_link_side(ck: &Path) -> bool {
    rlgymppo::dash_macro::link_trigger_enabled()
        && indococo_bot::v2e::v2e_obs()
        && bpk_input_width(&ck.join("actor.bpk")).is_ok_and(|w| w == indococo_bot::obs::PRED_OBS_SIZE + indococo_bot::v2e::V2E_LEN)
}

/// V2f: RocketGPU link-trigger team mask (bit 0 Blue, bit 1 Orange) for an h2h arena whose side A plays `a_team`.
fn h2h_link_mask(a_on: bool, b_on: bool, a_team: u8) -> i32 {
    (if a_on { 1 << a_team } else { 0 }) | (if b_on { 1 << (1 - a_team) } else { 0 })
}

/// Column names of `trace-v2f` (one row per car per physics tick).
const TRACE_V2F_COLS: &str = "game,decision,tick_in_step,tick,car,team,side,net,action,\
raw_throttle,raw_steer,raw_pitch,raw_yaw,raw_roll,raw_jump,raw_boost,raw_handbrake,released_jump,\
post_throttle,post_steer,post_pitch,post_yaw,post_roll,post_jump,post_boost,post_handbrake,\
armed,dash_land_age_ticks,armed_press,\
pos_x,pos_y,pos_z,vel_x,vel_y,vel_z,ang_vel_x,ang_vel_y,ang_vel_z,rot_pitch,rot_yaw,rot_roll,\
fwd_x,fwd_y,fwd_z,up_x,up_y,up_z,on_ground,wheels_in_contact,has_jumped,has_double_jumped,has_flipped,\
flip_available,flip_time,air_time_since_jump,boost_amount,is_demoed,dodge_start,ball_x,ball_y,ball_z";

/// V2f smoke trace: one kickoff-start game of `a` (side A, Blue, link trigger armed if 348-wide) vs `b` (side B,
/// Orange; raw if 270-wide) on the RocketGPU CPU arena with the trainer's step (`env::step_env` order: controls set,
/// V2 1-tick release, physics ticks with the kernel trigger), but one tick at a time so every tick is logged:
/// raw = the policy's held controls for the step, released_jump = after the host release, post = the controls the
/// physics applied (`last_controls` after the tick, i.e. after the kernel trigger); car state after the tick.
/// `armed` = the kernel's window state before the tick (`v2f_dash_land_seq`, needs INDOCOCO_V2E_OBS=1).
/// Deterministic argmax actions; a new kickoff after each goal / timeout. Columns: [`TRACE_V2F_COLS`].
fn trace_v2f(a: &Path, b: &Path, out: &Path, decisions: usize) {
    use std::io::Write as _;
    use rlgymppo::rlgym::rocketsim::{Arena, CarControls};
    init_from_default(true).expect("load collision meshes");
    let dev = Device::flex();
    let (na, nb) = (load_actor(a, &dev), load_actor(b, &dev));
    let (la, lb) = (h2h_link_side(a), h2h_link_side(b));
    let mask = h2h_link_mask(la, lb, 0);
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0,
        kind: indococo_bot::setters::SetterKind::Kickoff }];
    Arena::v2f_set_link_teams(mask);
    let mut env = create_env(&RewardConfig::default(), &mix);
    Arena::v2f_set_link_teams(-1);
    let (mut state, mut obs, _) = env.reset();
    let mut w = std::io::BufWriter::new(std::fs::File::create(out).expect("trace csv"));
    writeln!(w, "{TRACE_V2F_COLS}").unwrap();
    let ncols = TRACE_V2F_COLS.split(',').count();
    let (mut game, mut tick) = (0usize, 0u64);
    let mut prev_flip: Vec<bool> = Vec::new();
    let b01 = |x: bool| u8::from(x);
    for d in 0..decisions {
        let view = StateView::from_game_state(&state);
        let teams: Vec<u8> = view.cars.iter().map(|c| c.team).collect();
        let (oa, ob): (Vec<&Vec<f32>>, Vec<&Vec<f32>>) = (
            obs.iter().zip(&teams).filter(|(_, t)| **t == 0).map(|(o, _)| o).collect(),
            obs.iter().zip(&teams).filter(|(_, t)| **t != 0).map(|(o, _)| o).collect(),
        );
        let (aa, ab) = (argmax_actions(&na, &oa, &dev), argmax_actions(&nb, &ob, &dev));
        let (mut ia, mut ib) = (0, 0);
        let acts: Vec<usize> = teams.iter().map(|&t| if t == 0 { ia += 1; aa[ia - 1] } else { ib += 1; ab[ib - 1] }).collect();
        env.pre_step(&state, &acts);
        let n = env.arena.num_cars();
        let raw: Vec<CarControls> = (0..n).map(|i| *env.arena.get_car_controls(i)).collect();
        let released = if rlgymppo::dash_macro::enabled() { rlgymppo::dash_macro::release(&mut env.arena) } else { Vec::new() };
        for k in 0..indococo_bot::consts::TICK_SKIP {
            let rel: Vec<CarControls> = (0..n).map(|i| *env.arena.get_car_controls(i)).collect();
            let v2e_pre = env.arena.v2e_cars();
            env.step_physics(1);
            if k == 0 {
                rlgymppo::dash_macro::restore(&mut env.arena, &released);
            }
            let v2e_post = env.arena.v2e_cars();
            let ball = env.arena.get_ball_state().phys.pos;
            for i in 0..n {
                let st = *env.arena.get_car_state(i);
                let team = teams[i];
                let (armed, age, press) = match (v2e_pre.get(i), v2e_post.get(i)) {
                    (Some(p), Some(q)) => {
                        let age = if p.v2f_dash_land_seq != 0 { i64::from(p.seq) - i64::from(p.v2f_dash_land_seq) } else { -1 };
                        let on = mask & (1 << team) != 0 && age >= 0 && age < 36;
                        (on.to_string(), age.to_string(), (q.v2f_armed_press_seq == p.seq + 1).to_string())
                    }
                    _ => (String::new(), String::new(), String::new()),
                };
                // post = the physics' input after the host release (rel) with the kernel's applied jump bit.
                let mut pc = rel[i];
                if let Some(q) = v2e_post.get(i) {
                    pc.jump = q.v2f_applied_jump != 0;
                }
                let r = raw[i];
                let m = st.phys.rot_mat;
                let (f, rt, u) = (m.x_axis, m.y_axis, m.z_axis);
                let (pitch, yaw, roll) = (f.z.clamp(-1.0, 1.0).asin(), f.y.atan2(f.x), (-rt.z).atan2(u.z));
                let wheels = st.wheels_with_contact().iter().filter(|x| x.is_some()).count();
                let flip_avail = !st.has_flipped && !st.has_double_jumped && !st.is_demoed
                    && (st.is_on_ground() || (st.has_jumped && st.air_time_since_jump < 1.25));
                let row = format!(
                    "{game},{d},{k},{tick},{i},{team},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{armed},{age},{press},\
{},{},{},{},{},{},{},{},{},{pitch},{yaw},{roll},{},{},{},{},{},{},{},{wheels},{},{},{},{},{},{},{},{},{},{},{},{}",
                    if team == 0 { "A" } else { "B" }, if team == 0 { a.display().to_string() } else { b.display().to_string() }, acts[i],
                    r.throttle, r.steer, r.pitch, r.yaw, r.roll, b01(r.jump), b01(r.boost), b01(r.handbrake), b01(rel[i].jump),
                    pc.throttle, pc.steer, pc.pitch, pc.yaw, pc.roll, b01(pc.jump), b01(pc.boost), b01(pc.handbrake),
                    st.phys.pos.x, st.phys.pos.y, st.phys.pos.z, st.phys.vel.x, st.phys.vel.y, st.phys.vel.z,
                    st.phys.ang_vel.x, st.phys.ang_vel.y, st.phys.ang_vel.z, f.x, f.y, f.z, u.x, u.y, u.z,
                    b01(st.is_on_ground()), b01(st.has_jumped), b01(st.has_double_jumped), b01(st.has_flipped), b01(flip_avail),
                    st.flip_time, st.air_time_since_jump, st.boost, b01(st.is_demoed),
                    b01(st.has_flipped && !prev_flip.get(i).copied().unwrap_or(true)), ball.x, ball.y, ball.z
                );
                assert_eq!(row.split(',').count(), ncols, "trace row width");
                writeln!(w, "{row}").unwrap();
            }
            prev_flip = (0..n).map(|i| env.arena.get_car_state(i).has_flipped).collect();
            tick += 1;
        }
        let res = env.post_step();
        if res.is_terminal || res.truncated {
            game += 1;
            (state, obs, _) = env.reset();
            prev_flip.clear();
        } else {
            (state, obs) = (res.state, res.obs);
        }
    }
    w.flush().unwrap();
    println!("TRACE_V2F {{\"out\":\"{}\",\"ticks\":{tick},\"games\":{},\"mask\":{mask},\"cols\":{ncols}}}", out.display(), game + 1);
}

fn h2h(a: &Path, b: &Path, games: usize, threads: usize) {
    init_from_default(true).expect("load collision meshes");
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(),
        weight: 1.0,
        kind: indococo_bot::setters::SetterKind::Kickoff,
    }];
    let per = games.div_ceil(threads);
    let roles = h2h_role_params();
    let res: Vec<([u64; N_H2H], [u64; indococo_bot::h2h_counters::N_TICK], DodgeRecs)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let mix = &mix;
                let roles = roles.clone();
                s.spawn(move || h2h_worker(mix, a, b, per, 7000 + t as u64, roles))
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    });
    let mut tot = [0u64; N_H2H];
    let mut tk = [0u64; indococo_bot::h2h_counters::N_TICK];
    let mut dsplit: DodgeRecs = Default::default();
    for (r, t, d) in &res {
        for i in 0..N_H2H {
            tot[i] += r[i];
        }
        for i in 0..tk.len() {
            tk[i] += t[i];
        }
        for k in 0..2 {
            dsplit.recs[k].extend_from_slice(&d.recs[k]);
            dsplit.high[k] += d.high[k];
            dsplit.chain_starts[k] += d.chain_starts[k];
            dsplit.chain_links[k] += d.chain_links[k];
            for j in 0..8 {
                dsplit.chain_hist[k][j] += d.chain_hist[k][j];
            }
            dsplit.hop[k].extend_from_slice(&d.hop[k]);
            dsplit.hop_unattributed[k] += d.hop_unattributed[k];
        }
    }
    let [w, l, d, ra, rb, ua, ub, da, db] = <[u64; 9]>::try_from(&tot[..9]).expect("9");
    let mut out = serde_json::json!({
        "a": a, "b": b, "team_size": indococo_bot::obs::team_size(),
        "games": w + l + d, "wins": w, "losses": l, "draws": d,
        "win_rate_decisive": if w + l > 0 { w as f64 / (w + l) as f64 } else { 0.5 },
        "resets_a": ra, "resets_b": rb, "uses_a": ua, "uses_b": ub,
        "demos_against_a": da, "demos_against_b": db,
        "bumps_a": tot[55], "bumps_b": tot[56], "demos_a": tot[57], "demos_b": tot[58],
        "roles": serde_json::to_value(&roles).expect("roles"),
    });
    // V2c: every mode (1v1 too). Per car-minute of game time (kickoffs included); time to possession = mean seconds
    // from losing the ball (an opponent touch, or the kickoff) to the side's next touch.
    for (k, s) in ["a", "b"].into_iter().enumerate() {
        let car_min = tot[67 + k] as f64 / (120.0 / 8.0 * 60.0);
        out[format!("demos_per_car_min_{s}")] = (tot[57 + k] as f64 / car_min.max(1e-9)).into();
        out[format!("wavedashes_per_car_min_{s}")] = (tot[59 + k] as f64 / car_min.max(1e-9)).into();
        out[format!("chain_dashes_per_car_min_{s}")] = (tot[61 + k] as f64 / car_min.max(1e-9)).into();
        out[format!("time_to_possession_s_{s}")] = (tot[63 + k] as f64 / tot[65 + k].max(1) as f64 / 15.0).into();
        // V2f flip metrics (FlipCounter): dodges and half-flips per car-minute, share of car-kickoffs with a dodge.
        out[format!("dodges_per_car_min_{s}")] = (tot[69 + k] as f64 / car_min.max(1e-9)).into();
        out[format!("kickoff_flip_rate_{s}")] = (tot[73 + k] as f64 / tot[71 + k].max(1) as f64).into();
        out[format!("half_flips_per_car_min_{s}")] = (tot[75 + k] as f64 / car_min.max(1e-9)).into();
        // V2f2 (eval only): window links per car-minute, trigger-released vs raw pass-through (h2h_counters::LinkCounter).
        out[format!("links_trigger_per_car_min_{s}")] = (tot[77 + k] as f64 / car_min.max(1e-9)).into();
        out[format!("links_raw_per_car_min_{s}")] = (tot[79 + k] as f64 / car_min.max(1e-9)).into();
        // V2g per-tick link counter (Stage 0 truth, h2h_counters::TickLink): the chain gate metric; the proxy
        // (wavedashes / chain_dashes above) stays beside it. Chain length = dodges per chain (start + links).
        use indococo_bot::h2h_counters::{TICK_DIRS, TICK_SIDE};
        let o = k * TICK_SIDE;
        out[format!("tick_dashes_per_car_min_{s}")] = (tk[o] as f64 / car_min.max(1e-9)).into();
        out[format!("tick_links_per_car_min_{s}")] = (tk[o + 1] as f64 / car_min.max(1e-9)).into();
        out[format!("tick_links_per_dash_{s}")] = (tk[o + 1] as f64 / tk[o].max(1) as f64).into();
        out[format!("tick_mean_chain_len_{s}")] = ((tk[o + 2] + tk[o + 1]) as f64 / tk[o + 2].max(1) as f64).into();
        let mut dirs = serde_json::Map::new();
        for (c, name) in TICK_DIRS.iter().enumerate() {
            dirs.insert(name.to_string(), serde_json::json!({"dodges": tk[o + 3 + c], "clean": tk[o + 8 + c],
                "clean_rate": tk[o + 8 + c] as f64 / tk[o + 3 + c].max(1) as f64}));
        }
        out[format!("tick_dodge_dirs_{s}")] = dirs.into();
        // Dodge split (A: link-like floor-pose dodges within 0.6 s of a landing; B: others), see dodge_split.rs.
        out[format!("dodge_split_{s}")] = indococo_bot::dodge_split::report(&dsplit.recs[k], dsplit.high[k]);
        // A links (Emmett 2026-12-07): bucket A dodges with no jump since the landing. Chain length = dodges per A chain
        // (chain start = an armed landing whose dodge was not an A link; + A links after an armed landing), the same
        // shape as tick_mean_chain_len (the old counter, kept above).
        let al = dsplit.recs[k].iter().filter(|r| r.alink).count();
        out[format!("alinks_per_car_min_{s}")] = (al as f64 / car_min.max(1e-9)).into();
        out[format!("alinks_{s}")] = al.into();
        out[format!("alink_chain_starts_{s}")] = dsplit.chain_starts[k].into();
        out[format!("alink_mean_chain_len_{s}")] = ((dsplit.chain_starts[k] + dsplit.chain_links[k]) as f64 / dsplit.chain_starts[k].max(1) as f64).into();
        out[format!("alink_chain_hist_1_to_8plus_{s}")] = serde_json::json!(dsplit.chain_hist[k]);
        if hop_params().is_some() {
            out[format!("hop_pay_{s}")] = hop_report(&dsplit.hop[k], dsplit.hop_unattributed[k]);
        }
    }
    out["link_trigger_mask"] = serde_json::json!({"a": h2h_link_side(a), "b": h2h_link_side(b)});
    // TM1 team metrics (team modes only): per side a / b.
    if indococo_bot::obs::team_size() > 1 {
        let steps = tot[19].max(1) as f64;
        let mins = steps / (120.0 / 8.0 * 60.0);
        let side = |k: usize| serde_json::json!({
            "passes_per_min": tot[9 + k] as f64 / mins,
            "aerial_passes_per_min": tot[11 + k] as f64 / mins,
            "double_taps": tot[13 + k],
            "air_double_touches_per_min": tot[15 + k] as f64 / mins,
            "double_commit_ratio": tot[17 + k] as f64 / steps,
            "kickoff_duplicate_share": tot[20 + k] as f64 / tot[22].max(1) as f64,
            "last_man_back_ratio": tot[23 + k] as f64 / steps,
            // TM5 live-play spacing (skip pending kickoff and demoed teammates).
            "spacing_steps": tot[33 + k],
            "pair_lt800_ratio": tot[25 + k] as f64 / tot[33 + k].max(1) as f64,
            "two_near_ball1500_ratio": tot[27 + k] as f64 / tot[33 + k].max(1) as f64,
            "double_commit_wide_ratio": tot[29 + k] as f64 / tot[33 + k].max(1) as f64,
            "deep_last_man_ratio": tot[31 + k] as f64 / tot[33 + k].max(1) as f64,
            "flip_resets_per_game": ([ra, rb][k] as f64) / ((w + l + d).max(1) as f64),
            // TM6 role metrics (RoleTracker 300 uu / 8 steps; touch role = role before the touch step).
            "role_swaps_per_min": tot[35 + k] as f64 / mins,
            "first_mean_stint_s": steps / 15.0 / ((tot[35 + k] + w + l + d).max(1) as f64),
            "touch_share_first": tot[37 + k] as f64 / (tot[37 + k] + tot[39 + k] + tot[41 + k]).max(1) as f64,
            "touch_share_second": tot[39 + k] as f64 / (tot[37 + k] + tot[39 + k] + tot[41 + k]).max(1) as f64,
            "touch_share_last": tot[41 + k] as f64 / (tot[37 + k] + tot[39 + k] + tot[41 + k]).max(1) as f64,
            "no_challenger_ratio": tot[43 + k] as f64 / steps,
            "opp_ball_own_half_ratio": tot[45 + k] as f64 / steps,
            // TM8 passivity (as reward-audit's behaviour block; live play, no pending kickoff):
            // ball touches per car-minute and the mean distance of the team's deepest living
            // car from its own back wall (lower = sitting deeper).
            "touches_per_car_min": tot[47 + k] as f64 / tot[49 + k].max(1) as f64 * 15.0 * 60.0,
            "deepest_car_depth_uu": tot[53 + k] as f64 / tot[51 + k].max(1) as f64,
            "bumps_per_min": tot[55 + k] as f64 / mins.max(1e-9),
            "demos_per_min": tot[57 + k] as f64 / mins.max(1e-9),
        });
        out["team"] = serde_json::json!({"a": side(0), "b": side(1), "steps": tot[19], "kickoffs": tot[22]});
    }
    println!("{out}");
}

/// Per side (0 = a, 1 = b) dodge records of one h2h worker, merged across workers (`dodge_split`).
#[derive(Default)]
struct DodgeRecs {
    recs: [Vec<indococo_bot::dodge_split::DodgeRec>; 2],
    high: [u64; 2],
    /// A chains (dodge_split): starts, links after an armed landing, finished lengths.
    chain_starts: [u64; 2],
    chain_links: [u64; 2],
    chain_hist: [[u64; 8]; 2],
    /// `INDOCOCO_HOP_PAY=1`: the training chain_dash tracker's links (V2e trace, per tick) with the jump flag.
    hop: [Vec<HopRec>; 2],
    hop_unattributed: [f64; 2],
}

/// One chain_dash link (the tracker's V2e link count went up at a dodge) and the link pay + bonus it got when settled.
#[derive(Clone, Copy, Debug)]
struct HopRec {
    /// A `has_jumped` rising edge since the last floor landing (>= 3 floor wheels, the tracker's own landing), up to
    /// and including the dodge tick.
    jumped: bool,
    /// `has_jumped` at the end of the dodge's decision (shows that the decision-end flag is no jump proxy: rock dodges raise it).
    jumped_end: bool,
    /// Floor wheels at the dodge tick.
    floor_wheels: u32,
    /// The dodge split's call on the same dodge (its press within 1 tick): 0 none (z >= 150 or no match), 1 bucket B,
    /// 2 bucket A with a jump since the landing, 3 A link.
    split: u8,
    pay: f64,
}

#[derive(Clone, Copy, Default)]
struct HopCar {
    prev_floor: bool,
    prev_has_jumped: bool,
    prev_has_flipped: bool,
    jumped: bool,
    open: Option<usize>,
}

/// Per game: the chain_dash tracker with the run's params (HOP_PAY_CONFIG, else H2H_REWARD_CONFIG) and per car state.
struct Hop {
    tracker: indococo_bot::rewards::chain_dash::ChainDashTracker,
    cars: Vec<HopCar>,
}

fn hop_params() -> Option<indococo_bot::rewards::chain_dash::ChainDashParams> {
    if std::env::var("INDOCOCO_HOP_PAY").map_or(true, |v| v != "1") {
        return None;
    }
    let path = std::env::var("HOP_PAY_CONFIG").or_else(|_| std::env::var("H2H_REWARD_CONFIG")).expect("HOP_PAY_CONFIG or H2H_REWARD_CONFIG");
    Some(RewardConfig::from_file(Path::new(&path)).unwrap_or_else(|e| panic!("{path}: {e}")).chain_dash)
}

/// One decision of [`Hop`]: the 8 trace ticks fed one at a time (same per-tick logic as training's batch call), the
/// jump edges `jt[k][car]` from the arena. Links / pay go to `recs[side]`.
fn hop_step(h: &mut Hop, arena: &rlgymppo::rlgym::rocketsim::Arena, view: &StateView, jt: &[Vec<(bool, bool, u8)>], sides: &[usize], recs: &mut [Vec<HopRec>; 2], unattr: &mut [f64; 2]) {
    use indococo_bot::rewards::chain_dash::samples_from_trace;
    let v2e = indococo_bot::v2e::V2eStep::from_arena(arena);
    let n = view.cars.len();
    if v2e.cars.len() != n || jt.len() != 8 {
        return;
    }
    let smp: Vec<_> = (0..n).map(|i| samples_from_trace(&v2e, i, view.tick_count)).collect();
    if smp.iter().any(|x| x.len() != 8) {
        return;
    }
    let fw: Vec<Vec<u32>> = (0..n).map(|i| v2e.ticks(i).iter().map(|t| (t.wheel_floor & 0xF).count_ones()).collect()).collect();
    for k in 0..8 {
        let before: Vec<u32> = (0..n).map(|i| h.tracker.v2e_chain_links(i)).collect();
        let one: Vec<Vec<_>> = (0..n).map(|i| vec![smp[i][k]]).collect();
        let pays = h.tracker.step_v2e(view, &one);
        for i in 0..n {
            let (s, c) = (&smp[i][k], &mut h.cars[i]);
            if !c.prev_floor && s.on_floor {
                c.jumped = false;
            }
            // a jump = has_jumped rising without has_flipped rising on the same tick (RocketSim raises both on a
            // rock dodge's press tick)
            let (hj, hf, _) = jt[k][i];
            if hj && !c.prev_has_jumped && !(hf && !c.prev_has_flipped) {
                c.jumped = true;
            }
            if pays[i].links > 0.0 {
                match c.open {
                    Some(o) => recs[sides[i]][o].pay += pays[i].links,
                    None => unattr[sides[i]] += pays[i].links,
                }
            }
            if pays[i].dodged {
                let after = h.tracker.v2e_chain_links(i);
                c.open = if after > 0 && after == before[i] + 1 {
                    let split = [k, k.saturating_sub(1), (k + 1).min(7)].iter().map(|&j| jt[j][i].2).find(|&x| x > 0).unwrap_or(0);
                    recs[sides[i]].push(HopRec { jumped: c.jumped, jumped_end: view.cars[i].has_jumped, floor_wheels: fw[i][k], split, pay: 0.0 });
                    Some(recs[sides[i]].len() - 1)
                } else {
                    None
                };
            }
            c.prev_floor = s.on_floor;
            (c.prev_has_jumped, c.prev_has_flipped) = (jt[k][i].0, jt[k][i].1);
        }
    }
}

fn hop_report(r: &[HopRec], unattr: f64) -> serde_json::Value {
    let cnt = |f: &dyn Fn(&HopRec) -> bool| r.iter().filter(|x| f(x)).count();
    let sum = |f: &dyn Fn(&HopRec) -> bool| r.iter().filter(|x| f(x)).map(|x| x.pay).sum::<f64>();
    let mut fw = [[0usize; 5]; 2];
    for x in r {
        fw[usize::from(x.jumped)][(x.floor_wheels as usize).min(4)] += 1;
    }
    serde_json::json!({
        "links": r.len(), "paid": cnt(&|x| x.pay > 0.0),
        "links_jumped": cnt(&|x| x.jumped), "links_jumped_paid": cnt(&|x| x.jumped && x.pay > 0.0), "pay_jumped": sum(&|x| x.jumped),
        "links_nojump": cnt(&|x| !x.jumped), "links_nojump_paid": cnt(&|x| !x.jumped && x.pay > 0.0), "pay_nojump": sum(&|x| !x.jumped),
        "jumped_vs_has_jumped_end": {"nojump_end0": cnt(&|x| !x.jumped && !x.jumped_end), "nojump_end1": cnt(&|x| !x.jumped && x.jumped_end),
            "jumped_end0": cnt(&|x| x.jumped && !x.jumped_end), "jumped_end1": cnt(&|x| x.jumped && x.jumped_end)},
        "floor_wheels_at_dodge_0_4": {"nojump": fw[0], "jumped": fw[1]},
        "pay_unattributed": unattr,
        // the same dodges by the dodge split's call: none (z >= 150 / unmatched), B, A with a jump, A link
        "by_split": (["none", "B", "A_jumped", "A_link"].iter().enumerate().map(|(c, n)| (n.to_string(), serde_json::json!({
            "links": cnt(&|x| x.split as usize == c), "paid": cnt(&|x| x.split as usize == c && x.pay > 0.0),
            "pay": sum(&|x| x.split as usize == c), "nojump_pay": sum(&|x| x.split as usize == c && !x.jumped),
        }))).collect::<serde_json::Map<_, _>>()),
    })
}

/// The car's state as the dodge split reads it (after a physics tick).
fn dodge_pose(arena: &rlgymppo::rlgym::rocketsim::Arena, i: usize) -> indococo_bot::dodge_split::Pose {
    let st = arena.get_car_state(i);
    let m = st.phys.rot_mat;
    let w = st.wheels_with_contact().iter().filter(|x| x.is_some()).count();
    indococo_bot::dodge_split::Pose::from_axes(st.has_flipped, st.has_jumped, w, st.phys.pos.z, st.phys.vel.z, m.y_axis.z, m.z_axis.z, (st.flip_rel_torque.x, st.flip_rel_torque.y))
}

fn h2h_worker(mix: &[WeightedSetter], a: &Path, b: &Path, games: usize, seed: u64, roles: indococo_bot::team::RoleParams) -> ([u64; N_H2H], [u64; indococo_bot::h2h_counters::N_TICK], DodgeRecs) {
    const ENVS: usize = 8;
    let dev = Device::flex();
    let (na, nb) = (load_actor(a, &dev), load_actor(b, &dev));
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut out = [0u64; N_H2H];
    let mut tk = [0u64; indococo_bot::h2h_counters::N_TICK];
    let mut dsplit = DodgeRecs::default();
    let hop_p = hop_params();
    let mut started = 0usize;
    struct G {
        tick: Vec<indococo_bot::h2h_counters::TickLink>,
        split: Vec<indococo_bot::dodge_split::DodgeSplit>,
        hop: Option<Hop>,
        env: BotEnv,
        state: GameState,
        obs: Vec<Vec<f32>>,
        prev: StateView,
        a_team: u8,
        uses: FlipResetUse,
        touches: indococo_bot::team::TouchTracker,
        roles: indococo_bot::team::RoleTracker,
        live: bool,
        gid: usize,
        dash: indococo_bot::rewards::chain_dash::ReplayProxyDash,
        clock: indococo_bot::h2h_counters::PossessionClock,
        flips: indococo_bot::h2h_counters::FlipCounter,
        links: indococo_bot::h2h_counters::LinkCounter,
    }
    let mut traj = traj_writer("h2h", seed);
    let (link_a, link_b) = (h2h_link_side(a), h2h_link_side(b));
    let mut new_game = |k: usize, started: &mut usize| -> G {
        // V2f: arm the link trigger only for the side(s) whose net is V2e-wide; a 270-wide net plays raw controls.
        let a_team = (k % 2) as u8;
        rlgymppo::rlgym::rocketsim::Arena::v2f_set_link_teams(h2h_link_mask(link_a, link_b, a_team));
        let mut env = create_env(&RewardConfig::default(), mix);
        let (state, obs, _) = env.reset();
        let prev = StateView::from_game_state(&state);
        let mut uses = FlipResetUse::new(FlipResetUseParams {
            obtain: 0.0,
            shot_bonus: 0.0,
            goal_bonus: 0.0,
            ..FlipResetUseParams::default()
        });
        uses.reset(&prev);
        let mut touches = indococo_bot::team::TouchTracker::default();
        touches.reset(&prev);
        let live = *started < games;
        let gid = *started;
        *started += 1;
        let roles = indococo_bot::team::RoleTracker::new(roles.clone());
        let mut dash = indococo_bot::rewards::chain_dash::ReplayProxyDash::default();
        dash.reset(&prev);
        let clock = indococo_bot::h2h_counters::PossessionClock::new();
        let mut flips = indococo_bot::h2h_counters::FlipCounter::default();
        flips.reset(&prev);
        let mut links = indococo_bot::h2h_counters::LinkCounter::default();
        links.reset(&link_counts(&env.arena));
        let tick = (0..state.cars.len()).map(|i| indococo_bot::h2h_counters::TickLink::new(env.arena.get_car_state(i).has_flipped)).collect();
        let split = (0..state.cars.len()).map(|i| indococo_bot::dodge_split::DodgeSplit::new(dodge_pose(&env.arena, i))).collect();
        let hop = hop_p.clone().map(|p| {
            let mut tracker = indococo_bot::rewards::chain_dash::ChainDashTracker::new(p);
            tracker.reset(&prev);
            Hop { tracker, cars: vec![HopCar::default(); state.cars.len()] }
        });
        G { tick, split, hop, env, state, obs, prev, a_team, uses, touches, roles, live, gid, dash, clock, flips, links }
    };
    let mut gs: Vec<G> = (0..ENVS).map(|k| new_game(k, &mut started)).collect();
    while gs.iter().any(|g| g.live) {
        let mut oa = Vec::new();
        let mut ob = Vec::new();
        for g in gs.iter().filter(|g| g.live) {
            for (i, c) in g.prev.cars.iter().enumerate() {
                if c.team == g.a_team { oa.push(&g.obs[i]); } else { ob.push(&g.obs[i]); }
            }
        }
        let (aa, ab) = (argmax_actions(&na, &oa, &dev), argmax_actions(&nb, &ob, &dev));
        let (mut ia, mut ib) = (0, 0);
        for k in 0..ENVS {
            if !gs[k].live {
                continue;
            }
            let g = &mut gs[k];
            let acts: Vec<usize> = g.prev.cars.iter().map(|c| {
                let x = if c.team == g.a_team { ia += 1; aa[ia - 1] } else { ib += 1; ab[ib - 1] };
                if rng.random_bool(RATES_RANDOM_ACTION) { rng.random_range(0..N_ACTIONS) } else { x }
            }).collect();
            let sides: Vec<usize> = g.prev.cars.iter().map(|c| usize::from(c.team != g.a_team)).collect();
            let (tl, tkr, sp) = (&mut g.tick, &mut tk, &mut g.split);
            let mut jt: Vec<Vec<(bool, bool, u8)>> = Vec::with_capacity(8);
            let res = indococo_bot::env::step_env_ticks(&mut g.env, &g.state, &acts, |arena| {
                let mut row: Vec<(bool, bool, u8)> = (0..tl.len()).map(|i| (arena.get_car_state(i).has_jumped, arena.get_car_state(i).has_flipped, 0)).collect();
                for (i, t) in tl.iter_mut().enumerate() {
                    let st = arena.get_car_state(i);
                    let w = st.wheels_with_contact().iter().filter(|x| x.is_some()).count();
                    let e = t.tick(st.has_flipped, w, st.phys.pos.z, (st.flip_rel_torque.x, st.flip_rel_torque.y));
                    indococo_bot::h2h_counters::tick_link_add(tkr, sides[i], e);
                    let n0 = sp[i].recs.len();
                    sp[i].tick(dodge_pose(arena, i));
                    if let Some(r) = sp[i].recs.get(n0) {
                        row[i].2 = if r.alink { 3 } else if r.bucket_a { 2 } else { 1 };
                    }
                }
                jt.push(row);
            });
            let view = g.env.get_shared_info().view(&res.state);
            if let (Some(h), false) = (g.hop.as_mut(), res.is_terminal || res.truncated) {
                hop_step(h, &g.env.arena, &view, &jt, &sides, &mut dsplit.hop, &mut dsplit.hop_unattributed);
            }
            traj_line(&mut traj, g.gid, g.a_team, &view, res.is_terminal || res.truncated);
            let used = g.uses.get_rewards(&view);
            let events = StepEvents::between(&g.prev, &view);
            for (i, c) in view.cars.iter().enumerate() {
                let side = usize::from(c.team != g.a_team);
                if resets::is_flip_reset(&g.prev.cars[i], c, &view.ball) {
                    out[3 + side] += 1;
                }
                if used[i] > 0.0 {
                    out[5 + side] += 1;
                }
                if events[i].demoed {
                    out[7 + side] += 1;
                }
                out[55 + side] += u64::from(events[i].bump);
                out[57 + side] += u64::from(events[i].demo);
                out[67 + side] += 1;
            }
            // Wavedashes / chain links on Chiefs' replay proxy (`ReplayProxyDash`: dodge -> floor pose <= 0.25 s; link =
            // new dodge <= 0.3 s after a dash landing), so h2h rates compare 1:1 with replay counts. Before 2026-12-07
            // these slots used the looser trainer detector (any world surface, 2-3x higher). Every mode.
            for (i, e) in g.dash.step(&view).into_iter().enumerate() {
                let side = usize::from(view.cars[i].team != g.a_team);
                out[59 + side] += u64::from(e.dash);
                out[61 + side] += u64::from(e.link);
            }
            // V2f flip metrics, every mode.
            let fe = g.flips.step(&view);
            let lk = g.links.step(&link_counts(&g.env.arena));
            for (i, c) in view.cars.iter().enumerate() {
                let side = usize::from(c.team != g.a_team);
                let (lt, lr) = lk.get(i).copied().unwrap_or((0, 0));
                out[77 + side] += u64::from(lt);
                out[79 + side] += u64::from(lr);
                out[69 + side] += u64::from(fe.dodges[i]);
                out[75 + side] += u64::from(fe.half_flips[i]);
                if let Some(k) = &fe.kickoff_done {
                    out[71 + side] += 1;
                    out[73 + side] += u64::from(k[i]);
                }
            }
            let touched = [0, 1].map(|s| view.cars.iter().any(|c| usize::from(c.team != g.a_team) == s && c.ball_touches > 0));
            for (side, steps) in g.clock.step(touched) {
                out[63 + side] += steps;
                out[65 + side] += 1;
            }
            if view.cars.len() > 2 {
                let te = g.touches.step(&view);
                let sd = |car: usize| usize::from(view.cars[car].team != g.a_team);
                for p in &te.passes {
                    out[9 + sd(p.receiver)] += 1;
                    if p.aerial {
                        out[11 + sd(p.receiver)] += 1;
                    }
                }
                if let Some((scorer, _)) = te.double_tap {
                    out[13 + sd(scorer)] += 1;
                }
                for &c in &te.air_doubles {
                    out[15 + sd(c)] += 1;
                }
                if te.kickoff_touched {
                    out[22] += 1;
                    if let Some(t) = te.kickoff_duplicate {
                        out[20 + usize::from(t != g.a_team)] += 1;
                    }
                }
                for (k, team) in [g.a_team, 1 - g.a_team].into_iter().enumerate() {
                    let near = view.cars.iter().filter(|c| c.team == team && !c.is_demoed() && c.pos.distance(view.ball.pos) < 500.0).count();
                    out[17 + k] += u64::from(near >= 2);
                    let back = view.cars.iter().any(|c| c.team == team && !c.is_demoed() && c.attack_sign() * (c.pos.y - view.ball.pos.y) < 0.0);
                    out[23 + k] += u64::from(back);
                    if let Some(m) = live_spacing(&view, team) {
                        out[33 + k] += 1;
                        out[25 + k] += u64::from(m[0]);
                        out[27 + k] += u64::from(m[1]);
                        out[29 + k] += u64::from(m[2]);
                        out[31 + k] += u64::from(m[3]);
                    }
                }
                // TM6 role metrics.
                let before = g.roles.roles().to_vec();
                let sw0 = g.roles.swaps;
                g.roles.update(&view);
                for (k, team) in [g.a_team, 1 - g.a_team].into_iter().enumerate() {
                    let t = usize::from(team);
                    out[35 + k] += g.roles.swaps[t] - sw0[t];
                    if before.len() == view.cars.len() {
                        for (i, c) in view.cars.iter().enumerate() {
                            if c.team == team && c.ball_touches > 0 {
                                match before[i] {
                                    indococo_bot::team::Role::First => out[37 + k] += 1,
                                    indococo_bot::team::Role::Second => out[39 + k] += 1,
                                    indococo_bot::team::Role::Last => out[41 + k] += 1,
                                    indococo_bot::team::Role::Out => {}
                                }
                            }
                        }
                    }
                    if let Some((ob, nc)) = opp_ball_own_half(&view, team) {
                        out[45 + k] += u64::from(ob);
                        out[43 + k] += u64::from(nc);
                    }
                    // TM8 passivity metrics.
                    if !indococo_bot::team::kickoff_pending(&view) {
                        let mut depth = f64::INFINITY;
                        for c in view.cars.iter().filter(|c| c.team == team) {
                            out[49 + k] += 1;
                            out[47 + k] += u64::from(c.ball_touches > 0);
                            if !c.is_demoed() {
                                depth = depth.min(c.attack_sign() * c.pos.y + 5120.0);
                            }
                        }
                        if depth.is_finite() {
                            out[51 + k] += 1;
                            out[53 + k] += depth.max(0.0).round() as u64;
                        }
                    }
                }
                out[19] += 1;
            }
            let done = res.is_terminal || res.truncated;
            if done {
                match view.scoring_team() {
                    Some(t) if t == g.a_team => out[0] += 1,
                    Some(_) => out[1] += 1,
                    None => out[2] += 1,
                }
                for (i, sp) in g.split.iter_mut().enumerate() {
                    sp.finish();
                    let sd = sides[i];
                    dsplit.recs[sd].append(&mut sp.recs);
                    dsplit.high[sd] += sp.high_dodges;
                    dsplit.chain_starts[sd] += sp.chain_starts;
                    dsplit.chain_links[sd] += sp.chain_links;
                    for (h, x) in dsplit.chain_hist[sd].iter_mut().zip(sp.chain_hist) {
                        *h += x;
                    }
                }
                *g = new_game(k, &mut started);
            } else {
                (g.state, g.obs, g.prev) = (res.state, res.obs, view);
            }
        }
    }
    if let Some(f) = traj.as_mut() {
        use std::io::Write;
        f.flush().expect("traj flush");
    }
    (out, tk, dsplit)
}

/// `ripple-h2h`: the candidate checkpoint (greedy, CPU) against the Rust Ripple port,
/// first goal wins, kickoff starts, both sides. Ripple uses tick_skip=4 internally.
#[cfg(feature = "ripple")]
fn ripple_h2h(ckpt: &Path, rdir: &Path, games: usize, threads: usize, idle_opponent: bool) {
    use indococo_bot::ripple as rx;
    init_from_default(true).expect("load collision meshes");
    println!("Starting ripple_h2h: games={}, threads={}, idle={}", games, threads, idle_opponent);
    let mix = vec![WeightedSetter { opp_weights: Default::default(), mode_weights: Default::default(), weight: 1.0, kind: indococo_bot::setters::SetterKind::Kickoff }];
    let per = games.div_ceil(threads);
    let t0 = std::time::Instant::now();
    let res: Vec<[u64; 4]> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|t| {
            let mix = &mix;
            s.spawn(move || ripple_worker(mix, ckpt, rdir, per, idle_opponent))
        }).collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    });
    let mut tot = [0u64; 4];
    for r in &res { for i in 0..4 { tot[i] += r[i]; } }
    let [w, l, d, steps] = tot;
    let out = serde_json::json!({
        "a": ckpt, "b": "ripple(rust)", "games": w + l + d, "wins": w, "losses": l, "draws": d,
        "win_rate_decisive": if w + l > 0 { w as f64 / (w + l) as f64 } else { 0.5 },
        "steps": steps, "seconds": t0.elapsed().as_secs_f64(),
        "steps_per_second": steps as f64 / t0.elapsed().as_secs_f64(),
    });
    println!("{out}");
}

#[cfg(not(feature = "ripple"))]
fn ripple_h2h(_ckpt: &Path, _rdir: &Path, _games: usize, _threads: usize, _idle_opponent: bool) {
    panic!("ripple-h2h requires --features ripple");
}

#[cfg(feature = "ripple")]
fn ripple_worker(mix: &[WeightedSetter], ckpt: &Path, rdir: &Path, games: usize, idle_opponent: bool) -> [u64; 4] {
    use indococo_bot::ripple as rx;
    use rlgymppo::ExternalPolicy;
    use std::io::{self, Write};
    const ENVS: usize = 8;
    let dev = Device::flex();
    let na = load_actor(ckpt, &dev);
    let ripple = rx::RipplePolicy::load(rdir).expect("ripple weights");
    let mut out = [0u64; 4];
    let mut started = 0usize;
    println!("Worker starting: games={}, idle={}", games, idle_opponent);
    io::stdout().flush().unwrap();
    struct G { env: BotEnv, state: GameState, obs: Vec<Vec<f32>>, a_team: u8, live: bool }
    let mut new_game = |k: usize, started: &mut usize| -> G {
        let mut env = create_env(&RewardConfig::default(), mix);
        let (state, obs, _) = env.reset();
        let live = *started < games;
        *started += 1;
        println!("  New game k={}, started={}, live={}", k, *started, live);
        io::stdout().flush().unwrap();
        G { env, state, obs, a_team: (k % 2) as u8, live }
    };
    let mut gs: Vec<G> = (0..ENVS).map(|k| new_game(k, &mut started)).collect();
    let mut robs = vec![0.0f32; ripple.obs_width()];
    let mut rmask = vec![false; rx::N_ACTIONS];
    println!("  Starting game loop, live games: {}", gs.iter().filter(|g| g.live).count());
    io::stdout().flush().unwrap();
    let mut step_count = 0;
    while gs.iter().any(|g| g.live) {
        step_count += 1;
        if step_count % 100 == 1 {
            println!("  Step {}, live: {}", step_count, gs.iter().filter(|g| g.live).count());
            io::stdout().flush().unwrap();
        }
        let aa = if idle_opponent {
            Vec::new() // Not needed for idle opponent
        } else {
            let mut oa = Vec::new();
            for g in gs.iter().filter(|g| g.live) {
                for (i, (info, _)) in g.state.cars.iter().enumerate() {
                    if info.team as u8 == g.a_team {
                        oa.push(&g.obs[i]);
                    }
                }
            }
            argmax_actions(&na, &oa, &dev)
        };
        let mut ia = 0;
        for k in 0..ENVS {
            if !gs[k].live { continue; }
            if step_count == 1 && k == 0 {
                println!("    Env 0 processing...");
                io::stdout().flush().unwrap();
            }
            let g = &mut gs[k];
            let mut acts = Vec::new();
            let mut ripple_car = None;
            for (i, (info, _)) in g.state.cars.iter().enumerate() {
                if info.team as u8 == g.a_team {
                    acts.push(if idle_opponent { 0 } else { aa[ia] });
                    if !idle_opponent { ia += 1; }
                } else {
                    acts.push(0); // Will be overridden by Ripple
                    ripple_car = Some(i);
                }
            }
            
            if step_count == 1 && k == 0 {
                println!("    Pre-step...");
                io::stdout().flush().unwrap();
            }
            // Apply candidate actions
            g.env.pre_step(&g.state, &acts);
            
            if step_count == 1 && k == 0 {
                println!("    Ripple decision...");
                io::stdout().flush().unwrap();
            }
            
            // Ripple makes 2 decisions per 8-tick step
            // Build once to get both decisions (Ripple tracks action history internally)
            if let Some(i) = ripple_car {
                if step_count == 1 && k == 0 {
                    println!("      Ripple.build...");
                    io::stdout().flush().unwrap();
                }
                // Decision 1
                ripple.build(&g.state, i, &mut robs, &mut rmask);
                if step_count == 1 && k == 0 {
                    println!("      Ripple.infer...");
                    io::stdout().flush().unwrap();
                }
                let actions = ripple.infer(&robs, &rmask, 1);
                let action1 = actions[0];
                let controls1 = rx::controls_of(action1);
                g.env.arena.set_car_controls(i, controls1);
                if started <= 2 { 
                    println!("  Step: Ripple car={} action1={} throttle={:.2} steer={:.2} x={:.0} y={:.0}", 
                        i, action1, controls1.throttle, controls1.steer, 
                        g.state.cars[i].1.phys.pos.x, g.state.cars[i].1.phys.pos.y); 
                    io::stdout().flush().unwrap();
                }
            }
            g.env.step_physics(4);

            // Decision 2 sees the arena after those 4 ticks. Assigning into
            // g.state keeps its address, so Ripple's queue stays on the same
            // key. pre_step already applied the candidate for the whole
            // 8-tick interval; this does not build the candidate's obs.
            g.state = g.env.current_state();

            if let Some(i) = ripple_car {
                ripple.build(&g.state, i, &mut robs, &mut rmask);
                let actions = ripple.infer(&robs, &rmask, 1);
                let action2 = actions[0];
                let controls2 = rx::controls_of(action2);
                g.env.arena.set_car_controls(i, controls2);
                if k == 0 { eprintln!("Ripple car={} action2={} throttle={}", i, action2, controls2.throttle); }
            }
            g.env.step_physics(4);
            
            let res = g.env.post_step();
            out[3] += 1;
            
            // Log per-second trajectory
            if out[3] % 120 == 0 {
                let ripple_team = 1 - g.a_team;
                let ripple_car_idx = g.state.cars.iter().position(|(info, _)| info.team as u8 != g.a_team).unwrap();
                let ripple_car = &g.state.cars[ripple_car_idx].1;
                let ball = &g.state.ball;
                println!("  [T={}s] Ripple team={} x={:.0} y={:.0} vx={:.0} vy={:.0} | Ball y={:.0}",
                    out[3] / 120, ripple_team,
                    ripple_car.phys.pos.x, ripple_car.phys.pos.y,
                    ripple_car.phys.vel.x, ripple_car.phys.vel.y,
                    ball.phys.pos.y);
                io::stdout().flush().unwrap();
            }
            
            if res.is_terminal || res.truncated {
                let view = g.env.get_shared_info().view(&res.state);
                let scoring_team = view.scoring_team();
                let ripple_team = 1 - g.a_team; // Ripple is on opposite team
                let ball_y = res.state.ball.phys.pos.y;
                println!("[Game {}] Ripple team={}, Candidate team={}, Scorer={:?}, Ball Y={:.0}", 
                    started, ripple_team, g.a_team, scoring_team, ball_y);
                io::stdout().flush().unwrap();
                match scoring_team {
                    Some(t) if t == g.a_team => out[0] += 1,
                    Some(_) => out[1] += 1,
                    None => out[2] += 1,
                }
                *g = new_game(k, &mut started);
            } else {
                (g.state, g.obs) = (res.state, res.obs);
            }
        }
    }
    out
}

/// `ripple-dump`: writes full game state plus Ripple's chosen action as JSONL.
/// Python parity tool rebuilds obs from state and compares tensors + action.
#[cfg(feature = "ripple")]
fn ripple_dump(rdir: &Path, steps: usize, out: &Path) {
    use indococo_bot::ripple as rx;
    use rlgymppo::ExternalPolicy;
    init_from_default(true).expect("load collision meshes");
    let mix = indococo_bot::setters::default_mix();
    let ripple = rx::RipplePolicy::load(rdir).expect("ripple weights");
    let mut env = create_env(&RewardConfig::default(), &mix);
    let (mut state, mut obs, _) = env.reset();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).expect("open dump"));
    let mut robs = vec![0.0f32; ripple.obs_width()];
    let mut rmask = vec![false; rx::N_ACTIONS];
    use std::io::Write;
    for step in 0..steps {
        ripple.build(&state, 0, &mut robs, &mut rmask);
        let actions = ripple.infer(&robs, &rmask, 1);
        let action = actions[0];
        
        // Extract Rust tensors
        let mut offset = 0;
        let rust_main: Vec<f32> = robs[offset..offset+32].to_vec(); offset += 32;
        let rust_others: Vec<f32> = robs[offset..offset+5*21].to_vec(); offset += 5*21;
        let rust_ball: Vec<f32> = robs[offset..offset+6*9].to_vec(); offset += 6*9;
        let rust_actions: Vec<f32> = robs[offset..offset+6*8].to_vec(); offset += 6*8;
        let rust_boosts: Vec<f32> = robs[offset..offset+34*5].to_vec();
        
        // Serialize full game state
        let cars: Vec<_> = state.cars.iter().map(|(ci, c)| serde_json::json!({
            "team": ci.team as u8,
            "pos": [c.phys.pos.x, c.phys.pos.y, c.phys.pos.z],
            "vel": [c.phys.vel.x, c.phys.vel.y, c.phys.vel.z],
            "ang_vel": [c.phys.ang_vel.x, c.phys.ang_vel.y, c.phys.ang_vel.z],
            "rot_mat": [
                [c.phys.rot_mat.x_axis.x, c.phys.rot_mat.x_axis.y, c.phys.rot_mat.x_axis.z],
                [c.phys.rot_mat.y_axis.x, c.phys.rot_mat.y_axis.y, c.phys.rot_mat.y_axis.z],
                [c.phys.rot_mat.z_axis.x, c.phys.rot_mat.z_axis.y, c.phys.rot_mat.z_axis.z],
            ],
            "boost": c.boost,
            "on_ground": c.is_on_ground(),
            "has_flipped": c.has_flipped,
            "has_double_jumped": c.has_double_jumped,
            "has_jumped": c.has_jumped,
            "air_time_since_jump": c.air_time_since_jump,
            "is_demoed": c.is_demoed,
            "controls": [c.controls.throttle, c.controls.steer, c.controls.pitch, c.controls.yaw,
                c.controls.roll, f32::from(c.controls.jump), f32::from(c.controls.boost), f32::from(c.controls.handbrake)],
        })).collect();
        
        let pads: Vec<_> = state.boost_pads.iter().map(|(_, ps)| serde_json::json!({
            "is_active": ps.is_active(),
            "cooldown": ps.cooldown,
        })).collect();
        
        let line = serde_json::json!({
            "step": step,
            "tick": state.tick_count,
            "ball": {
                "pos": [state.ball.phys.pos.x, state.ball.phys.pos.y, state.ball.phys.pos.z],
                "vel": [state.ball.phys.vel.x, state.ball.phys.vel.y, state.ball.phys.vel.z],
                "ang_vel": [state.ball.phys.ang_vel.x, state.ball.phys.ang_vel.y, state.ball.phys.ang_vel.z],
            },
            "cars": cars,
            "pads": pads,
            "rust_main": rust_main,
            "rust_others": rust_others,
            "rust_ball": rust_ball,
            "rust_actions": rust_actions,
            "rust_boosts": rust_boosts,
            "rust_action": action,
        });
        writeln!(f, "{}", serde_json::to_string(&line).unwrap()).expect("write");
        
        // Apply Ripple's controls directly and step
        let controls = rx::controls_of(action);
        let num_cars = state.cars.len();
        let acts = vec![0; num_cars]; // Placeholder actions for all cars
        env.pre_step(&state, &acts);
        for _ in 0..2 {
            env.arena.set_car_controls(0, controls);
            env.step_physics(4);
        }
        let res = env.post_step();
        state = res.state;
        obs = res.obs;
    }
    println!("Wrote {steps} steps to {}", out.display());
}

#[cfg(not(feature = "ripple"))]
fn ripple_dump(_rdir: &Path, _steps: usize, _out: &Path) {
    panic!("ripple-dump requires --features ripple");
}


// ---------------------------------------------------------------------------
// TM8 AUDIT (scratch only): `reward-audit <reward.toml> <setters.toml> <ckpt>
// <steps> [threads]`. Self-play of <ckpt> (both teams, actions SAMPLED from
// the policy softmax as in training rollouts) over the setter mix of
// <setters.toml> (a train_tm.toml works: only [[state_setters]] is read),
// with the run's real reward config. The learner step for team-spirit /
// ramp schedules is AUDIT_STEP (default 1e12 = every ramp at its end).
// Prints the per (team size, role, phase, term) sums from
// `rewards::combined::audit` as JSON.
fn audit_step() -> u64 {
    std::env::var("AUDIT_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(1_000_000_000_000)
}

fn sample_actions(actor: &Net, obs: &[&Vec<f32>], dev: &Device, rng: &mut SmallRng) -> Vec<usize> {
    let flat: Vec<f32> = obs.iter().flat_map(|o| o.iter().copied()).collect();
    let x = Tensor::<2>::from_data(TensorData::new(flat, [obs.len(), obs_size()]), dev);
    let logits = actor.forward(x).into_data().try_to_vec::<f32>().expect("logits");
    logits
        .chunks(N_ACTIONS)
        .map(|row| {
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f64> = row.iter().map(|&l| f64::from(l - m).exp()).collect();
            let z: f64 = p.iter().sum();
            let mut u = rng.random::<f64>() * z;
            for (k, &pk) in p.iter().enumerate() {
                u -= pk;
                if u <= 0.0 {
                    return k;
                }
            }
            N_ACTIONS - 1
        })
        .collect()
}

static BEH: std::sync::Mutex<[f64; 8]> = std::sync::Mutex::new([0.0; 8]);

fn reward_audit(reward_toml: &Path, setters_toml: &Path, ckpt: &Path, steps: usize, threads: usize) {
    #[derive(Deserialize)]
    struct Mix {
        state_setters: Vec<WeightedSetter>,
    }
    init_from_default(true).expect("load collision meshes");
    indococo_bot::team::set_step_source(audit_step);
    indococo_bot::obs::set_obs_shuffle(true);
    indococo_bot::rewards::combined::audit::ON.store(true, std::sync::atomic::Ordering::Relaxed);
    let cfg = RewardConfig::from_file(reward_toml).expect("reward config");
    let text = std::fs::read_to_string(setters_toml).expect("read setters");
    let mix: Mix = toml::from_str(&text).expect("parse setters");
    let per = steps.div_ceil(threads);
    let t0 = std::time::Instant::now();
    let res: Vec<[u64; 4]> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (cfg, mix) = (&cfg, &mix.state_setters);
                s.spawn(move || {
                    const ENVS: usize = 8;
                    let dev = Device::flex();
                    let na = load_actor(ckpt, &dev);
                    let mut rng = SmallRng::seed_from_u64(4242 + t as u64);
                    let mut envs: Vec<(BotEnv, GameState, Vec<Vec<f32>>)> = (0..ENVS)
                        .map(|_| {
                            let mut env = create_env(cfg, mix);
                            let (st, obs, _) = env.reset();
                            (env, st, obs)
                        })
                        .collect();
                    let mut out = [0u64; 4];
                    // TM8 passivity metrics: [car-steps, touches, team-steps, deepest-car depth sum,
                    // closest-car ball dist sum, pair800 team-steps, double-commit team-steps, live steps]
                    let mut beh = [0f64; 8];
                    let mut done_steps = 0usize;
                    while done_steps < per {
                        let all: Vec<&Vec<f32>> = envs.iter().flat_map(|e| e.2.iter()).collect();
                        let acts = sample_actions(&na, &all, &dev, &mut rng);
                        let mut k = 0;
                        for e in envs.iter_mut() {
                            let n = e.2.len();
                            let a = acts[k..k + n].to_vec();
                            k += n;
                            let r = e.0.step(&e.1, &a);
                            out[0] += 1;
                            {
                                let v = indococo_bot::state::StateView::from_game_state(&r.state);
                                if !indococo_bot::team::kickoff_pending(&v) {
                                    beh[7] += 1.0;
                                    for c in &v.cars {
                                        beh[0] += 1.0;
                                        if c.ball_touches > 0 { beh[1] += 1.0; }
                                    }
                                    for team in [0u8, 1u8] {
                                        let ids: Vec<usize> = (0..v.cars.len()).filter(|&i| v.cars[i].team == team && !v.cars[i].is_demoed()).collect();
                                        if ids.is_empty() { continue; }
                                        beh[2] += 1.0;
                                        let depth = ids.iter().map(|&i| v.cars[i].attack_sign() * v.cars[i].pos.y + 5120.0).fold(f64::INFINITY, f64::min);
                                        beh[3] += depth;
                                        let bd = ids.iter().map(|&i| v.cars[i].pos.distance(v.ball.pos)).fold(f64::INFINITY, f64::min);
                                        beh[4] += bd;
                                        let mut p800 = false;
                                        let mut dc = 0;
                                        for (k, &i) in ids.iter().enumerate() {
                                            let c = &v.cars[i];
                                            let d = v.ball.pos - c.pos;
                                            let dist = d.length();
                                            if dist < 1000.0 && dist > 1e-6 && c.vel.dot(d / dist) > 500.0 { dc += 1; }
                                            for &j in &ids[k + 1..] {
                                                if c.pos.distance(v.cars[j].pos) < 800.0 { p800 = true; }
                                            }
                                        }
                                        if p800 { beh[5] += 1.0; }
                                        if dc >= 2 { beh[6] += 1.0; }
                                    }
                                }
                            }
                            if r.is_terminal || r.truncated {
                                let v = e.0.get_shared_info().view(&r.state);
                                if v.scoring_team().is_some() { out[1] += 1; } else { out[2] += 1; }
                                let (st, obs, _) = e.0.reset();
                                e.1 = st;
                                e.2 = obs;
                            } else {
                                e.1 = r.state;
                                e.2 = r.obs;
                            }
                        }
                        done_steps += ENVS;
                    }
                    for (k, b) in beh.iter().enumerate() {
                        BEH.lock().unwrap()[k] += b;
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    });
    let mut tot = [0u64; 4];
    for r in &res { for i in 0..4 { tot[i] += r[i]; } }
    let agg = indococo_bot::rewards::combined::audit::AGG.lock().unwrap();
    let flags = indococo_bot::rewards::combined::audit::FLAGS.lock().unwrap();
    let rows: Vec<serde_json::Value> = agg.iter().map(|((n, role, phase, term), v)| serde_json::json!({
        "n": n, "role": role, "phase": phase, "term": term,
        "cnt": v[0], "sum_pre": v[1], "abs_pre": v[2], "sum_post": v[3], "abs_post": v[4], "absdev_post": v[5],
    })).collect();
    let fl: serde_json::Map<String, serde_json::Value> = flags.iter().map(|(k, (i, f))| (k.clone(), serde_json::json!({"individual": i, "full": f}))).collect();
    let b = *BEH.lock().unwrap();
    let behaviour = serde_json::json!({
        "touches_per_car_min": b[1] / b[0].max(1.0) * indococo_bot::consts::STEPS_PER_SECOND * 60.0,
        "deepest_car_depth_uu": b[3] / b[2].max(1.0),
        "closest_car_ball_dist_uu": b[4] / b[2].max(1.0),
        "pair800": b[5] / b[2].max(1.0),
        "double_commit": b[6] / b[2].max(1.0),
        "live_steps": b[7],
    });
    let out = serde_json::json!({
        "reward": reward_toml, "setters": setters_toml, "ckpt": ckpt, "team_size": indococo_bot::obs::team_size(),
        "audit_step": audit_step(), "env_steps": tot[0], "goals": tot[1], "timeouts": tot[2],
        "seconds": t0.elapsed().as_secs_f64(), "flags": fl, "rows": rows,
        "behaviour": behaviour,
    });
    println!("{out}");
}
