# rlbot_indococo_ppo_ts4

RLBot v5 test pack for the **TS4** policies (currently the **V2k-d** checkpoint `1797257421`, 77,465.3M): decisions every 4 physics ticks (30 Hz), 270-wide obs,
dash macro + wheel obs, one model for 1v1 / 2v2 / 3v3. Same loader and loadout as `../rlbot_indococo_ppo/`, but the
binary is built with `--features ts4` (`consts::TICK_SKIP = 4`). **A TS8 pack binary cannot play a TS4 policy** (it
would act at 15 Hz) and this binary cannot play a TS8 policy, so keep the two folders apart. The TS8 pack is untouched.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2k-d TS4 77.5B test)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | Windows (`x86_64-pc-windows-gnu`) / Linux binaries, `dist` profile, build stamp `cfbc283+dirty` (V2j TS4 tip + the `ts4` feature). Chain search is compiled in but untested at TS4: do not pass `--chain-search`. |
| `weights/v2kd_ts4_77465M.bpk` | Run `v2kd_ts4`, checkpoint `1797257421`, **77,465.3M** steps (includes the V2k-d hop fix, 2b746af), saved 2026-12-14 9:10 AM ET. md5 `e407f17e51071895a3cb9f3dd7bbc3e9`. Same blob as `../checkpoints_to_test/v2kd_ts4_77465M.bpk`. It replaced `v2j_ts4_75912M.bpk`, which stays in `../checkpoints_to_test/`. |

Build: `cd indococo_ppo_bot && v2/build_rlbot.sh --features ts4` (for the exe add `--target x86_64-pc-windows-gnu` and
`CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc`).

Checks (no Rocket League; from this folder, `.exe` on Windows): `indococo-rlbot-ts4 --selftest 1` (also `2`, `3`) must
print `tick_skip 4` and `actor input 270` and end in `OK`; `indococo-rlbot-ts4 --parity 300` must end in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2k-d TS4 77.5B test)**
into a 1v1 / 2v2 / 3v3 slot. The first console line must contain `tick_skip 4` and `actor input 270`.

Note: the head-to-heads of this checkpoint against the rollback checkpoint `1797194517` were weak (reported 42.6% 1v1,
24.1% 2v2, 13.9% 3v3, below the 45% line), with heavy chaining. It is packaged because Gene asked to test it himself.
The binaries are unchanged from 2350c54 (deploy obs and actor input 270 unchanged since then).
