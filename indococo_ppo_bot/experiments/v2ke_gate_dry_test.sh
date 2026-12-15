#!/usr/bin/env bash
# Dry-test of experiments/v2ke_gate_watch.sh rev 7: fake W-L results (FAKE_RESULTS + ONE_CK, no h2h, no GPU) against a dummy "trainer" (a sleep
# process this test starts and stops itself by exact PID). RULE=recovery (default): start scores 3v3 40% / 1v1 45% / 2v2 35%; RULE=floor:
# the rev 6 38 / 42% rule. Usage: bash experiments/v2ke_gate_dry_test.sh  (exit 0 = every check passed)
set -u
# a caller's watcher settings (e.g. DRY_RUN=1 from launch_rev7.sh) must not leak into the scenarios
unset DRY_RUN TRAIN_PID TRAIN_WANT FAKE_RESULTS ONE_CK RUN GATE LOG DONE STATE FLOOR_SINGLE FLOOR_TWO KILL_WAIT RULE START_SCORES DROP_ONCE DROP_TWO RECOVERY_AT RECOVERY_DONE
SPS=()
cleanup() { local s; for s in "${SPS[@]}"; do kill -0 "$s" 2>/dev/null && kill "$s" 2>/dev/null; done; return 0; }  # only the sleeps this test started
trap cleanup EXIT
W=${W:-$(dirname "$(readlink -f "$0")")/v2ke_gate_watch.sh}
T=${T:-$(mktemp -d /tmp/v2ke_gate_test.XXXXXX)}; mkdir -p "$T"
pass=0; failn=0
check() { if [[ $1 == "$2" ]]; then echo "  ok: $3"; pass=$((pass+1)); else echo "  FAIL: $3 (got $1, want $2)"; failn=$((failn+1)); fi; }
setup() {  # $1 = scenario name
  R=$T/$1; mkdir -p $R/checkpoints
  echo "/x/1797264298 77565500000" > $R/START
  printf '3v3 0.40 86 130\n1v1 0.45 97 119\n2v2 0.35 76 140\n' > $R/start_scores.txt
  for i in 1 2; do mkdir -p $R/checkpoints/10$i; echo "x" > $R/checkpoints/10$i/actor.bpk; echo "cumulative_timesteps = 776$((i*5+10))500000" > $R/checkpoints/10$i/stats.toml; done
  sleep 900 </dev/null >/dev/null 2>&1 & SP=$!; SPS+=("$SP")
}
gate() {  # $1 = ckpt, $2 = fake results (RULE from the caller's environment, default recovery)
  RUN=$R TRAIN_PID=$SP TRAIN_WANT="sleep 900" KILL_WAIT=1 ONE_CK=$R/checkpoints/$1 FAKE_RESULTS="$2" bash $W > $R/out_$1.txt 2>&1; echo $?
}
alive() { kill -0 $SP 2>/dev/null && echo alive || echo dead; }
# recovery: 3v3 start 40%: 86-130 = 39.8% (-0.2), 78-138 = 36.1% (-3.9), 73-143 = 33.8% (-6.2), 67-149 = 31.0% (-9.0), 63-153 = 29.2% (-10.8)
#           1v1 start 45%: 97-119 = 44.9%, 84-132 = 38.9% (-6.1); 2v2 start 35%: 76-140 = 35.2%
OK3=86-130; OK1=97-119; OK2=76-140
echo "R1: 3v3 -10.8 pts on one save -> stop"
setup R1; rc=$(gate 101 "3v3=63-153 1v1=$OK1 2v2=$OK2"); check $rc 1 "rc 1"; check $(alive) dead "trainer killed"
check $(grep -c ' PASS .* vs start ' $R/out_101.txt) 2 "1v1 and 2v2 still evaluated + logged PASS with the delta vs start"
echo "R2: 3v3 -6.2 then -6.2 -> stop on the second save (state survives the watcher restart between the two)"
setup R2; rc=$(gate 101 "3v3=73-143 1v1=$OK1 2v2=$OK2"); check $rc 0 "save 1 rc 0"; check $(alive) alive "save 1 no kill"
check $(grep -c 'low 1/2' $R/out_101.txt) 1 "save 1 logged low 1/2"
rc=$(gate 102 "3v3=73-143 1v1=$OK1 2v2=$OK2"); check $rc 1 "save 2 rc 1"; check $(alive) dead "save 2 trainer killed"
echo "R3: 3v3 -6.2 then -3.9 -> no stop"
setup R3; gate 101 "3v3=73-143 1v1=$OK1 2v2=$OK2" >/dev/null; rc=$(gate 102 "3v3=78-138 1v1=$OK1 2v2=$OK2"); check $rc 0 "rc 0"; check $(alive) alive "no kill"; kill $SP
echo "R4: 1v1 -6.1 then 3v3 -6.2 (1v1 back to start) -> no stop"
setup R4; gate 101 "3v3=$OK3 1v1=84-132 2v2=$OK2" >/dev/null; rc=$(gate 102 "3v3=73-143 1v1=$OK1 2v2=$OK2"); check $rc 0 "rc 0"; check $(alive) alive "no kill"; kill $SP
echo "R5: 3v3 -9.0 on one save -> no stop"
setup R5; rc=$(gate 101 "3v3=67-149 1v1=$OK1 2v2=$OK2"); check $rc 0 "rc 0"; check $(alive) alive "no kill"; kill $SP
echo "R6: RECOVERY CHECK +200M logged once at the first gated save >= start + 200M (never a stop)"
setup R6; for i in 3 4; do mkdir -p $R/checkpoints/10$i; echo x > $R/checkpoints/10$i/actor.bpk; echo "cumulative_timesteps = 7776$((i*2))500000" > $R/checkpoints/10$i/stats.toml; done
gate 102 "3v3=$OK3 1v1=$OK1 2v2=$OK2" >/dev/null; check $(grep -c 'RECOVERY CHECK' $R/out_102.txt) 0 "+100M: no line"
rc=$(gate 103 "3v3=$OK3 1v1=$OK1 2v2=$OK2"); check $rc 0 "rc 0"; check $(grep -c 'RECOVERY CHECK +200M: 3v3 = 39.8% (target 50.0% = start 40.0% + 10 pts: BELOW; log only' $R/out_103.txt) 1 "+201M: line logged, target = start + 10 pts"
gate 104 "3v3=$OK3 1v1=$OK1 2v2=$OK2" >/dev/null; check $(grep -c 'RECOVERY CHECK' $R/out_104.txt) 0 "logged only once"; kill $SP
echo "R7: no start score file -> refuses to start (exit 2), nothing killed"
setup R7; rm $R/start_scores.txt; rc=$(gate 101 "3v3=0-216 1v1=0-216 2v2=0-216"); check $rc 2 "exit 2"; check $(alive) alive "untouched"; kill $SP
echo "A (RULE=floor, rev 6): 3v3 37.0% on a single save -> stop"
setup A; rc=$(RULE=floor gate 101 "3v3=80-136 1v1=108-108 2v2=108-108"); check $rc 1 "rc 1"; check $(alive) dead "trainer killed"
echo "B (RULE=floor): 1v1 41.2% then 41.2% -> stop on the second save"
setup B; rc=$(RULE=floor gate 101 "3v3=108-108 1v1=89-127 2v2=108-108"); check $rc 0 "save 1 rc 0"
rc=$(RULE=floor gate 102 "3v3=108-108 1v1=89-127 2v2=108-108"); check $rc 1 "save 2 rc 1"; check $(alive) dead "save 2 trainer killed"
echo "E: 2v2 h2h error (no result) + 3v3 -6.2 -> logged ERROR, no kill; next save 3v3 -6.2 again -> stop"
setup E; rc=$(gate 101 "3v3=73-143 1v1=$OK1"); check $rc 0 "rc 0"; check $(alive) alive "no kill on error"
check $(grep -c '2v2 ERROR' $R/out_101.txt) 1 "2v2 ERROR logged"
rc=$(gate 102 "3v3=73-143 1v1=$OK1 2v2=$OK2"); check $rc 1 "two-in-a-row still caught after the error save"; check $(alive) dead "killed"
echo "F: DRY_RUN=1 with 3v3 -10.8 -> WOULD STOP, not killed"
setup F; rc=$(RUN=$R TRAIN_PID=$SP TRAIN_WANT="sleep 900" DRY_RUN=1 ONE_CK=$R/checkpoints/101 FAKE_RESULTS="3v3=63-153 1v1=$OK1 2v2=$OK2" bash $W > $R/out.txt 2>&1; echo $?)
check $rc 1 "rc 1"; check $(alive) alive "not killed"; check $(grep -c 'WOULD STOP' $R/out.txt) 1 "WOULD STOP logged"; kill $SP
echo "G: PID whose cmdline is not the trainer -> refuses to start"
sleep 901 </dev/null >/dev/null 2>&1 & SP2=$!; SPS+=("$SP2"); R=$T/G; mkdir -p $R; echo "/x 1" > $R/START; printf '3v3 0.4\n1v1 0.4\n2v2 0.4\n' > $R/start_scores.txt
rc=$(RUN=$R TRAIN_PID=$SP2 TRAIN_WANT="sleep 900" ONE_CK=$R FAKE_RESULTS="3v3=0-216" bash $W >/dev/null 2>&1; echo $?); check $rc 2 "exit 2, nothing killed"; check $(kill -0 $SP2 2>/dev/null && echo alive) alive "other process untouched"; kill $SP2
echo "summary: $pass passed, $failn failed (scratch dir $T)"
exit $(( failn ? 1 : 0 ))
