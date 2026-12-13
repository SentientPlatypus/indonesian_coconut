# rlbot_indococo_ppo_ts4

RLBot v5 test pack for the **V2j Step 2 (TS4)** policy: decisions every 4 physics ticks (30 Hz), 270-wide obs,
dash macro + wheel obs, one model for 1v1 / 2v2 / 3v3. Same loader and loadout as `../rlbot_indococo_ppo/`, but the
binary is built with `--features ts4` (`consts::TICK_SKIP = 4`). **A TS8 pack binary cannot play a TS4 policy** (it
would act at 15 Hz) and this binary cannot play a TS8 policy, so keep the two folders apart. The TS8 pack is untouched.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2j TS4 test)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | Windows (`x86_64-pc-windows-gnu`) / Linux binaries, `dist` profile, build stamp `cfbc283+dirty` (V2j TS4 tip + the `ts4` feature). Chain search is compiled in but untested at TS4: do not pass `--chain-search`. |
| `weights/v2j_ts4_75912M.bpk` | Run `v2j_ts4`, checkpoint `1797174365`, **75,912.2M** steps (+471.0M into TS4 from 75,441.2M), saved 2026-12-13 10:06 AM ET. md5 `a999757a849cf704a8466e30cb731a49`. Same blob as `../checkpoints_to_test/v2j_ts4_75912M.bpk`. |

Build: `cd indococo_ppo_bot && v2/build_rlbot.sh --features ts4` (for the exe add `--target x86_64-pc-windows-gnu` and
`CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc`).

Checks (no Rocket League; from this folder, `.exe` on Windows): `indococo-rlbot-ts4 --selftest 1` (also `2`, `3`) must
print `tick_skip 4` and `actor input 270` and end in `OK`; `indococo-rlbot-ts4 --parity 300` must end in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2j TS4 test)**
into a 1v1 / 2v2 / 3v3 slot. The first console line must contain `tick_skip 4` and `actor input 270`.
