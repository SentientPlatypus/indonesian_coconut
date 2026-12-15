# rlbot_indococo_ppo_ts4

RLBot v5 test pack for the **TS4** policies (currently the **final V2k-e rev 7** checkpoint `1797354608`, 78,181.7M): decisions every 4 physics ticks (30 Hz), 270-wide obs,
dash macro + wheel obs, one model for 1v1 / 2v2 / 3v3. Same loader and loadout as `../rlbot_indococo_ppo/`, but the
binary is built with `--features ts4` (`consts::TICK_SKIP = 4`). **A TS8 pack binary cannot play a TS4 policy** (it
would act at 15 Hz) and this binary cannot play a TS8 policy, so keep the two folders apart. The TS8 pack is untouched.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2k-e r7 TS4 78.2B final)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | Windows (`x86_64-pc-windows-gnu`) / Linux binaries, `dist` profile, build stamp `cfbc283+dirty` (V2j TS4 tip + the `ts4` feature). Chain search is compiled in but untested at TS4: do not pass `--chain-search`. |
| `weights/v2ke7_ts4_78182M.bpk` | Run `v2ke7_ts4`, checkpoint `1797354608`, **78,181.7M** steps, the last save of V2k-e rev 7 (saved 2026-12-15 12:10 PM ET; rev 7 was stopped at 12:26 PM ET for rev 8). md5 `5c6b4da26fcbad44b3bb5ab69728f5f4`. Same blob as `../checkpoints_to_test/v2ke7_ts4_78182M.bpk`. It replaced `v2ke7_ts4_78031M.bpk`, which stays in `../checkpoints_to_test/`. |

Build: `cd indococo_ppo_bot && v2/build_rlbot.sh --features ts4` (for the exe add `--target x86_64-pc-windows-gnu` and
`CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc`).

Checks (no Rocket League; from this folder, `.exe` on Windows): `indococo-rlbot-ts4 --selftest 1` (also `2`, `3`) must
print `tick_skip 4` and `actor input 270` and end in `OK`; `indococo-rlbot-ts4 --parity 300` must end in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2k-e r7 TS4 78.2B final)**
into a 1v1 / 2v2 / 3v3 slot. The first console line must contain `tick_skip 4` and `actor input 270`.

Note: this is rev 7's final save. It was **not gated**: its gate h2h (vs `1797194517`) started at 12:11 PM ET and was cut off when rev 7 was
stopped at 12:26 PM ET. The last gate PASS is `1797351110` (78,131.6M; 3v3 31.0% / 1v1 36.6% / 2v2 33.8%), the save rev 8 starts from.
It is packaged because Gene asked to test the final rev 7 model himself.
The binaries are unchanged from 2350c54 (deploy obs and actor input 270 unchanged since then).
