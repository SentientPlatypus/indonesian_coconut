# rlbot_indococo_ppo

An RLBot v5 package for the V2b policy (67,386.2M steps, branch
`indococo-ppo-V2`). One model for 1v1, 2v2 and 3v3. Source and
training notes: `../indococo_ppo_bot/README.md`.

V2b was trained with obs270 (team-ext + ball prediction),
`INDOCOCO_OBS_WHEELS=1`, and the ts8 dash macro (`RLGYMPPO_DASH_MACRO=1`).
This pack turns those on. The display name, loadout and other cosmetics
are the same as the previous pack.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (indococo-ppo)**: `weights/v2b` in every mode, dash macro and wheel obs on. |
| `indococo-rlbot.exe` | Windows x86_64 binary (cross-built with `x86_64-pc-windows-gnullvm` + llvm-mingw/UCRT). |
| `indococo-rlbot` | Linux x86_64 binary. |
| `weights/v2b/actor.bpk` | V2b actor only, 31,966,568 bytes, same file as `../checkpoints_to_test/v2b_67386M.bpk` (md5 `0108578d7775c8da8578708cbc19c4d7`). |
| `loadout.toml` | Indonesian (red/white) car: Fennec, Stripes decal, Indonesia flag antenna, Palm Tree topper, Peppermint wheels, Candy Cane trail, Fireworks explosion; item ids from RLBotGUI items.csv. |

Both binaries run inference on the CPU with Burn and embed the collision
meshes, so the package needs neither Python nor a GPU. More eval numbers and
flags: `../checkpoints_to_test/v2b_67386M.md`.

## Install on Windows (RLBot GUI)

1. Install [RLBot v5](https://rlbot.org/) if you do not already have it.
2. Copy this whole folder (`rlbot_indococo_ppo`) onto the Windows machine.
   Keep `indococo-rlbot.exe`, `bot.toml`, `loadout.toml` and `weights/v2b/actor.bpk`
   together; the exe looks for `weights/` next to itself.
3. In the RLBot GUI, add this folder (Add bot / browse to `bot.toml`).
4. Drag **Indonesian Coconut (indococo-ppo)** into a 1v1, 2v2 or 3v3 slot and start the match.
5. The RLBot console should print a line like
   `indococo-rlbot: 1v1 -> ...weights\v2b (actor input 270, ... obs_wheels true, dash_macro true)`.
   If `obs_wheels` or `dash_macro` is false, the `run_command` flags were dropped;
   use the `run_command` in `bot.toml` as-is.

You do not need to set environment variables by hand; `bot.toml` passes
`--1v1 v2b --team v2b --dash-macro --obs-wheels`.

## Checking it offline (no Rocket League)

From this folder:

    indococo-rlbot.exe --selftest 1 --1v1 v2b --dash-macro --obs-wheels
    indococo-rlbot.exe --selftest 2 --1v1 v2b --team v2b --dash-macro --obs-wheels
    indococo-rlbot.exe --selftest 3 --1v1 v2b --team v2b --dash-macro --obs-wheels

On Linux, use `./indococo-rlbot` with the same flags. Each drives every car
with the V2b policy in RocketSim, asserts the actor width is 270 and matches
the obs builder, checks the wheel-contact `on_ground` values (0 / 0.25 / 0.5
/ 1.0) against the trainer helper, and prints an action summary ending in `OK`.

## Headless h2h (same timing as training)

The fair eval is the repo trainer / eval binary, not this RLBot pack:

    mkdir -p /tmp/v2b && cp weights/v2b/actor.bpk /tmp/v2b/actor.bpk
    # or use checkpoints_to_test/v2b_67386M.bpk the same way
    export INDOCOCO_OBS_EXT=1 INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1
    export INDOCOCO_OBS_WHEELS=1 RLGYMPPO_DASH_MACRO=1
    INDOCOCO_TEAM_SIZE=1 indococo-train h2h /tmp/v2b <tm13_ckpt_dir> 104 8

The binary must be built from `indococo-ppo-V2` (dash macro + wheel obs).
A pre-V2b `indococo-train` will ignore those flags.

## What the flags do

* `--obs-wheels` / `INDOCOCO_OBS_WHEELS=1`: obs **width stays 270**. The per-car
  `on_ground` column is 1.0 with 3+ wheels in contact, otherwise wheels/4
  (0, 0.25, 0.5) instead of 0. Only partial-contact frames differ from a
  hard 0/1 on_ground flag.
* `--dash-macro` / `RLGYMPPO_DASH_MACRO=1`: at tick skip 8, if the car held
  jump last tick and the new action is jump + a dodge (pitch ≤ 0, airborne
  under 150 uu, flip still available), jump is released for one physics tick
  then the dodge is held for the other 7, matching the trainer.

A model name is a folder under `weights/` holding `actor.bpk`. `bot.toml`
always plays `v2b`. To try another checkpoint in this binary, copy it to
`weights/<name>/actor.bpk` and pass `--1v1 <name> --team <name>` (and keep
`--dash-macro --obs-wheels` for V2b; leave them off for older TM/ST nets
that were not trained with them). A value with a `/` or `\` is a checkpoint
directory path. `INDOCOCO_WEIGHTS` overrides both model flags.

## Rebuilding the binaries

From `indococo_ppo_bot/` on Linux, after `v2/setup_third_party.sh`. Do **not**
run `cargo build --features rlbot` against the default workspace
`Cargo.toml`: that file patches `rocketsim` to RocketGPU for training, and
`rlbot-rocketsim` 0.2.1 needs stock RocketSim 0.3.3 (`vendor/rocketsim`).
`v2/build_rlbot.sh` retargets the patch for the build only, then restores
`Cargo.toml`.

    export CARGO_TARGET_DIR=/tmp/indococo-rlbot-target
    v2/build_rlbot.sh

    # Windows exe (llvm-mingw or equivalent on PATH):
    rustup target add x86_64-pc-windows-gnullvm
    export CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=x86_64-w64-mingw32-clang
    v2/build_rlbot.sh --target x86_64-pc-windows-gnullvm

then copy `$CARGO_TARGET_DIR/dist/indococo-rlbot` and
`$CARGO_TARGET_DIR/x86_64-pc-windows-gnullvm/dist/indococo-rlbot.exe`
into this folder. The committed Windows binary is a normal 64-bit PE; it
is linked with UCRT (gnullvm), not mingw-gcc/msvcrt.

## Parity gaps (RLBot vs the trainer)

The obs builder and the dash-macro trigger are the same code the trainer
uses (`V2DefaultObs`, same constants). In a live RLBot match the
`GameState` is reconstructed from the RLBot packet by `rlbot-rocketsim`
(flip / jump flags and `air_time_since_jump` are mapped from the packet;
wheel contact is left to the enricher's RocketSim collision at the packet
pose). Partial-contact `on_ground` values and the exact flip window can
differ slightly from a training step. Headless `h2h` on RocketSim does not
have that gap. `--selftest` asserts width 270 and the wheel-column values
against the trainer helper; it cannot replay an RLBot packet.
