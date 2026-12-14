#!/usr/bin/env bash
# Dry-test of experiments/v2ke_gate_watch.sh rev 6: fake W-L results (FAKE_RESULTS + ONE_CK, no h2h, no GPU) against a dummy "trainer" (a sleep
# process this test starts and stops itself by exact PID). Usage: bash experiments/v2ke_gate_dry_test.sh  (exit 0 = every check passed)
set -u
# a caller's watcher settings (e.g. DRY_RUN=1 from launch_rev6.sh) must not leak into the scenarios
unset DRY_RUN TRAIN_PID TRAIN_WANT FAKE_RESULTS ONE_CK RUN GATE LOG DONE STATE FLOOR_SINGLE FLOOR_TWO KILL_WAIT
SPS=()
cleanup() { local s; for s in "${SPS[@]}"; do kill -0 "$s" 2>/dev/null && kill "$s" 2>/dev/null; done; return 0; }  # only the sleeps this test started
trap cleanup EXIT
W=${W:-$(dirname "$(readlink -f "$0")")/v2ke_gate_watch.sh}
T=${T:-$(mktemp -d /tmp/v2ke_gate_test.XXXXXX)}; mkdir -p "$T"
pass=0; failn=0
check() { if [[ $1 == "$2" ]]; then echo "  ok: $3"; pass=$((pass+1)); else echo "  FAIL: $3 (got $1, want $2)"; failn=$((failn+1)); fi; }
setup() {  # $1 = scenario name
  R=$T/$1; mkdir -p $R/checkpoints
  echo "/x/1797221072 76763900000" > $R/START
  for i in 1 2; do mkdir -p $R/checkpoints/10$i; echo "x" > $R/checkpoints/10$i/actor.bpk; echo "cumulative_timesteps = 7681$((i*4))000000" > $R/checkpoints/10$i/stats.toml; done
  sleep 900 </dev/null >/dev/null 2>&1 & SP=$!; SPS+=("$SP")
}
gate() {  # $1 = ckpt, $2 = fake results
  RUN=$R TRAIN_PID=$SP TRAIN_WANT="sleep 900" KILL_WAIT=1 ONE_CK=$R/checkpoints/$1 FAKE_RESULTS="$2" bash $W > $R/out_$1.txt 2>&1; echo $?
}
alive() { kill -0 $SP 2>/dev/null && echo alive || echo dead; }
# 80-136 = 37.0%, 89-127 = 41.2%, 95-121 = 44.0%, 108-108 = 50%
echo "A: 3v3 37.0% on a single save -> stop"
setup A; rc=$(gate 101 "3v3=80-136 1v1=108-108 2v2=108-108"); check $rc 1 "rc 1"; check $(alive) dead "trainer killed"
check $(grep -c ' PASS ' $R/out_101.txt) 2 "1v1 and 2v2 still evaluated + logged PASS (no early stop)"
echo "B: 1v1 41.2% then 41.2% -> stop on the second save (state survives the watcher restart between the two)"
setup B; rc=$(gate 101 "3v3=108-108 1v1=89-127 2v2=108-108"); check $rc 0 "save 1 rc 0"; check $(alive) alive "save 1 no kill"
check "$(grep -c '^1v1 0.41' $R/h2h/gate_state.txt)" 1 "state file has 1v1 41.2%"
rc=$(gate 102 "3v3=108-108 1v1=89-127 2v2=108-108"); check $rc 1 "save 2 rc 1"; check $(alive) dead "save 2 trainer killed"
echo "C: 1v1 41.2% then 44.0% -> no stop"
setup C; gate 101 "3v3=108-108 1v1=89-127 2v2=108-108" >/dev/null; rc=$(gate 102 "3v3=108-108 1v1=95-121 2v2=108-108"); check $rc 0 "rc 0"; check $(alive) alive "no kill"; kill $SP
echo "D: 1v1 41.2% then 3v3 41.2% (1v1 back to 50%) -> no stop"
setup D; gate 101 "3v3=108-108 1v1=89-127 2v2=108-108" >/dev/null; rc=$(gate 102 "3v3=89-127 1v1=108-108 2v2=108-108"); check $rc 0 "rc 0"; check $(alive) alive "no kill"; kill $SP
echo "E: 2v2 h2h error (no result) + 1v1 41.2% -> logged ERROR, no kill; next save 1v1 41.2% again -> stop"
setup E; rc=$(gate 101 "3v3=108-108 1v1=89-127"); check $rc 0 "rc 0"; check $(alive) alive "no kill on error"
check $(grep -c '2v2 ERROR' $R/out_101.txt) 1 "2v2 ERROR logged"
rc=$(gate 102 "3v3=108-108 1v1=89-127 2v2=108-108"); check $rc 1 "two-in-a-row still caught after the error save"; check $(alive) dead "killed"
echo "F: DRY_RUN=1 with 3v3 37.0% -> WOULD STOP, not killed"
setup F; rc=$(RUN=$R TRAIN_PID=$SP TRAIN_WANT="sleep 900" DRY_RUN=1 ONE_CK=$R/checkpoints/101 FAKE_RESULTS="3v3=80-136 1v1=108-108 2v2=108-108" bash $W > $R/out.txt 2>&1; echo $?)
check $rc 1 "rc 1"; check $(alive) alive "not killed"; check $(grep -c 'WOULD STOP' $R/out.txt) 1 "WOULD STOP logged"; kill $SP
echo "G: PID whose cmdline is not the trainer -> refuses to start"
sleep 901 </dev/null >/dev/null 2>&1 & SP2=$!; SPS+=("$SP2"); R=$T/G; mkdir -p $R; echo "/x 1" > $R/START
rc=$(RUN=$R TRAIN_PID=$SP2 TRAIN_WANT="sleep 900" ONE_CK=$R FAKE_RESULTS="3v3=0-216" bash $W >/dev/null 2>&1; echo $?); check $rc 2 "exit 2, nothing killed"; check $(kill -0 $SP2 2>/dev/null && echo alive) alive "other process untouched"; kill $SP2
echo "summary: $pass passed, $failn failed (scratch dir $T)"
exit $(( failn ? 1 : 0 ))
