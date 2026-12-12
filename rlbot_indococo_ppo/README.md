# rlbot_indococo_ppo

An RLBot v5 package for the V2 policies (branch `indococo-ppo-V2`). One
model for 1v1, 2v2 and 3v3. Source and training notes:
`../indococo_ppo_bot/README.md`.

V2d was trained with obs270 (team-ext + ball prediction),
`INDOCOCO_OBS_WHEELS=1`, and the ts8 dash macro (`RLGYMPPO_DASH_MACRO=1`).
V2e uses the same defaults plus 78 extra obs columns (width 348) and an
in-step link trigger. The pack binary reads the actor's input width: a
270-wide file keeps V2d behaviour; a 348-wide file turns V2e obs and the
link trigger on, with no flags. The display name, loadout and other
cosmetics are unchanged.

V2f (2026-12-06): the link trigger is windowed. It is armed only for
0.3 s (36 physics frames) after a dash landing (a dodge, then 3+ wheels
back on the floor, tracked on the shadow sim). Outside that window, and
for a dodge after a jump with the flip left, the agent sends the raw
controls (kickoff flips, ground flips and half-flips work as in V2d). The
1-tick jump release compares against the controls the agent sent on the
previous frame (what the physics applied). `--parity` now starts with a
scripted gate (kickoff flip, ground front flip, half-flip, aerial dodge,
chain entry, a fresh press on 4 wheels inside the window) that requires
trainer and agent controls (two packets per frame) to match on every tick.

V2f2 (deploy-r5): inside the window a jump + direction press waits at
most 2 physics frames for the car to rock onto fewer than 3 wheels (then
it fires as a link dodge); if it doesn't, the raw press goes out (a normal
jump or dodge, as in V2d). A press is never turned into nothing.

To try a checkpoint, paste the `.bpk` into `weights/` and restart the
bot. No flags.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (indococo-ppo)**: plain launch, no flags. The binary loads the newest `.bpk` under `weights/`. |
| `indococo-rlbot.exe` | Windows x86_64 binary (cross-built with `x86_64-pc-windows-gnullvm` + llvm-mingw/UCRT). |
| `indococo-rlbot` | Linux x86_64 binary. |
| `bot_chain_search.toml`, `indococo-rlbot-cs.exe`, `indococo-rlbot-cs` | deploy-r6 chain-search test bot (Windows / Linux), see below. Default bot unchanged. |
| `weights/v2b/actor.bpk` | Bundled V2b actor, 31,966,568 bytes, same file as `../checkpoints_to_test/v2b_67386M.bpk` (md5 `0108578d7775c8da8578708cbc19c4d7`). Used until you paste a newer file into `weights/`. |
| `loadout.toml` | Indonesian (red/white) car: Fennec, Stripes decal, Indonesia flag antenna, Palm Tree topper, Peppermint wheels, Candy Cane trail, Fireworks explosion; item ids from RLBotGUI items.csv. |

Both binaries run inference on the CPU with Burn and embed the collision
meshes, so the package needs neither Python nor a GPU. More eval numbers:
`../checkpoints_to_test/v2f2_77065M.md`, `../checkpoints_to_test/v2e_79470M.md`, `../checkpoints_to_test/v2d_74841M.md` and `../checkpoints_to_test/v2b_67386M.md`.

## Install on Windows (RLBot GUI)

1. Install [RLBot v5](https://rlbot.org/) if you do not already have it.
2. Copy this whole folder (`rlbot_indococo_ppo`) onto the Windows machine.
   Keep `indococo-rlbot.exe`, `bot.toml`, `loadout.toml` and `weights/`
   together; the exe looks for `weights/` next to itself.
3. To play a checkpoint, copy the `.bpk` into `weights/` (for example
   `weights/v2f2_77065M.bpk`). The `weights/<name>/actor.bpk` layout still
   works. If there are several, the newest file by modification time is
   used — remove or rename an older paste such as `v2e_79470M.bpk` so it
   cannot win. Restart the bot after pasting so it reloads. Use this
   folder's deploy-r5 binaries (commits `15ac93b` / `9fe5217`) for a
   348-wide V2f2 file and the V2f2 trigger; an older pre-V2e exe will
   refuse it, and a deploy-r4 exe will not apply the V2f2 trigger.
4. In the RLBot GUI, add this folder (Add bot / browse to `bot.toml`).
5. Drag **Indonesian Coconut (indococo-ppo)** into a 1v1, 2v2 or 3v3 slot and start the match.
6. The RLBot console should print a line like
   `indococo-rlbot: loaded ...weights\v2f2_77065M.bpk (32,605,544 bytes, actor input 348, ... obs_wheels true, dash_macro true, tick_skip 8; build 15ac93b@20261206T0825Z deploy-r5, ...)`.
   A 270-wide paste still logs `actor input 270`. If `obs_wheels` or `dash_macro` is false, an override turned them off. Linux logs `15ac93b@20261206T0824Z deploy-r5`.

You do not need to set flags or environment variables. `bot.toml` runs
`indococo-rlbot.exe` with no arguments. Dash macro, wheel obs and tick
skip 8 are on by default, and the same file is used in every mode.

## Checking it offline (no Rocket League)

From this folder:

    indococo-rlbot.exe --selftest 1
    indococo-rlbot.exe --selftest 2
    indococo-rlbot.exe --selftest 3

On Linux, use `./indococo-rlbot` with the same flags. Each drives every car
with the loaded policy in RocketSim, asserts the actor width matches the
obs builder, checks the wheel-contact `on_ground` values (0 / 0.25 / 0.5
/ 1.0) against the trainer helper, and prints an action summary ending in `OK`.

Deploy parity (no Rocket League): `./indococo-rlbot --parity 300` plays 5 sim minutes where one car is
driven by the real RLBot agent through generated packets (one and two packets per frame, as RLBot sends
at `PacketSendRate=240`) and prints its dodge rate, obs differences against the trainer obs and argmax
agreement, ending in `parity OK`.

## Chain-search test build (deploy-r6)

`bot_chain_search.toml` is a second bot, **Indonesian Coconut (chain search test)**, that runs
`indococo-rlbot-cs.exe --chain-search` (Linux: `./indococo-rlbot-cs`). It uses the same `weights/`
folder and loadout as the main bot; `bot.toml` and `indococo-rlbot(.exe)` are unchanged (deploy-r5).
On top of the policy it adds the search-driven chain dashes from training's offline A/B:

* **Entry search**: when the policy decides to dash (a fresh jump + dodge, or one the V2f2 trigger
  released), a gate checks the shadow arena: the ball must be at least 900 uu away and the car must not be closing on the ball faster than
  1700 uu/s (Chiefs' Titan gate, the deploy default; set `CHAIN_SEARCH_GATE_DIST=2500 CHAIN_SEARCH_GATE_OPP=1000`
  for the safer d2500 gate). If it passes, 105 candidates (13 press delays x 8
  dodge directions + no dash) are rolled out 72 physics ticks on copies of the shadow RocketSim arena,
  and the best entry is executed.
* **Chain-link search**: after a dash lands, the next link (press tick, direction, wait roll) is planned the same
  way inside the 0.3 s link window.
* **First-jump ground entry (new, 2026-12-12)**: before, the search only took over wavedash intents that were already
  airborne, so a ground jump that turned into a plain front flip was left alone. Now, when the policy presses a fresh
  jump on flat floor (on ground, `z < 25`, upright, forward speed >= 350 uu/s and speed < 2150 uu/s, not leaning back:
  `policy.pitch <= 0.1`) and the Titan gate passes, the search plans a ground entry: it swaps the jump for a 1-tick tap
  hop with a gentle nose-up, leans the roll into the dodge direction just before the press, and wavedashes on landing
  tilted on two wheels, then the chain-link search takes over. If no candidate lands armed well enough, the policy's
  own jump runs unchanged. Check (120 s 1v1 `--chain-search-selftest` on `v2i_76064M.bpk`): chain links
  0.50 -> 7.50/min, floor dashes 1.50 -> 10.50/min, 0 late presses, plan p50 3.3 ms / p99 6.2 ms.
* **Live-replay fixes + low-velocity acceleration trigger (2026-12-12)**: from the two live replays of the first-jump
  trigger (live timing was fine; the failures were these): (1) boost is forced off during the tap hop (boost held through
  the hop floated the car above `z 65` and the dodge became a tumble: 0/8 dashes boosting vs 8/11 not); (2) ground entries
  are locked out on a stationary centre-ball kickoff (it had hijacked 6 of 11 kickoffs); (3) 0.5 s (60 ticks) lockout after
  any dodge landing or while a chain window is open, so the entry no longer steals chain links; (4) the live press waits
  up to 3 ticks until `z <= 28.5` while descending (no early no-boost pops). New proactive **low-velocity acceleration
  trigger**: on flat floor at `350-1400 uu/s` forward speed, `throttle > 0.5`, `|steer| < 0.3`, `boost < 50`, policy not
  pressing jump, same Titan gate, at most one plan per 90 ticks, it plans the same ground entry (chain dash as an
  acceleration mechanic).

How to test it live:

1. Copy this folder to Windows as usual (keep `indococo-rlbot-cs.exe` next to `weights/`). Paste the `.bpk` to
   test into `weights/` (for example `weights/v2g2_79841M.bpk`).
2. In the RLBot GUI, add `bot_chain_search.toml` (Add bot / browse to it). It appears as
   **Indonesian Coconut (chain search test)**. Put it against the main bot or against yourself.
3. The console's first line should end with `deploy-r6, ... chain_search ON (gate on dist ... opp ... close ..., threads N)`.
   Every 50 plans it prints a `chain_search:` line with entry intents, how many the gate blocked (near / opp /
   fast), plans, links, late presses and plan ms p50 / p90 / p99. Plans should be about 5 ms p50 and stay under 30 ms;
   if the p99 climbs past `16 ms on a slow PC, set `INDOCOCO_CHAIN_SEARCH_THREADS` (default min(8, cores)).
4. Offline check first, from this folder: `indococo-rlbot-cs.exe --chain-search --chain-search-selftest 60`
   (a 1v1 in RocketSim; car 1 is the real RLBot agent + search). It ends with
   `chain-search selftest OK (plan p99 ... ms < 30 ms)` and prints dodges, dashes and links per minute for both cars.

Other switches: `INDOCOCO_CHAIN_SEARCH=1` or an empty `chain_search.on` file next to the exe also turns the search
on; `CHAIN_SEARCH_GATE=1` with `CHAIN_SEARCH_GATE_DIST` / `CHAIN_SEARCH_GATE_OPP` / `CHAIN_SEARCH_GATE_CLOSE`
overrides the default gate. The Windows exe is built with `x86_64-pc-windows-gnu` (mingw-gcc, msvcrt, only system
DLLs), not gnullvm like the main exe.

## Which build is running, and the control log

The first line the bot prints ends with `build <commit> deploy-r3, frame_dedup on, ctrl_log on|off`.
If it does not say `deploy-r3`, an older exe is running.

Per-frame control log (off by default): create an empty file `debug_ctrl.on` in this folder, or set
`INDOCOCO_DEBUG_CTRL=1` in the environment RLBot is started from (PowerShell: `$env:INDOCOCO_DEBUG_CTRL="1"`).
The bot then writes `indococo_ctrl_debug.csv` here (one row per physics frame, overwritten each start;
`INDOCOCO_DEBUG_CTRL_PATH` sets another path) with the policy action, the held and sent controls, the
packet's jump / dodge / demo flags, z and last input, and the shadow sim's wheel contacts. Delete
`debug_ctrl.on` to turn it off. When the match ends the bot prints `RLBot closed the connection; exiting`
and exits 0.

## Headless h2h (same timing as training)

The fair eval is the repo trainer / eval binary, not this RLBot pack:

    mkdir -p /tmp/v2e && cp ../../checkpoints_to_test/v2e_79470M.bpk /tmp/v2e/actor.bpk
    export INDOCOCO_OBS_EXT=1 INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1
    export INDOCOCO_OBS_WHEELS=1 RLGYMPPO_DASH_MACRO=1
    export INDOCOCO_V2E_OBS=1 INDOCOCO_V2E_LINK_TRIGGER=1
    INDOCOCO_TEAM_SIZE=1 indococo-train h2h /tmp/v2e <tm13_ckpt_dir> 104 8

The binary must be built from `indococo-ppo-V2` with V2e obs support.
A pre-V2b `indococo-train` will ignore the dash/wheel flags; a V2d-only
binary will not build the 348-wide obs.

## Defaults and optional flags

With no flags, this pack:

* loads the newest actor under `weights/` (a bare `*.bpk` or
  `weights/<name>/actor.bpk`) and uses it for 1v1, 2v2 and 3v3
* turns **obs wheels** on (the per-car `on_ground` column is 1.0 with 3+
  wheels in contact, otherwise wheels/4). Width stays 270 for a V2d actor;
  a 348-wide V2e actor also appends the 78 V2e columns and enables the
  in-step link trigger
* turns the **dash macro** on (at tick skip 8, if the car held jump last
  tick and the new action is jump + a dodge (pitch ≤ 0, airborne under
  150 uu, flip still available), jump is released for one physics tick
  then the dodge is held for the other 7, matching the trainer)
* uses tick skip 8

Existing flags still work as overrides:

* `--1v1 <name>` / `--team <name>` (or `INDOCOCO_1V1_MODEL` /
  `INDOCOCO_TEAM_MODEL`): a folder under `weights/`, a checkpoint
  directory path, or a `.bpk` file path. `INDOCOCO_WEIGHTS` overrides
  both.
* `--dash-macro` / `--obs-wheels` force those on; `--no-dash-macro` /
  `--no-obs-wheels` (or `RLGYMPPO_DASH_MACRO=0` / `INDOCOCO_OBS_WHEELS=0`)
  force them off. Leave them off only for older TM/ST nets that were
  not trained with them, and pass `--1v1` / `--team` so a net that is
  not 270- or 348-wide is an explicit choice. Auto-discovered weights
  must be 270- or 348-wide; a mismatch is a hard error, never a silent
  fallback.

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
have that gap. `--selftest` asserts width 270 or 348 and the wheel-column
values against the trainer helper; it cannot replay an RLBot packet.
