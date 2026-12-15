#!/usr/bin/env bash
# V2k-e rev 7: RULE=recovery (default; the start save is V2k-d, which loses most games to 1797194517, so fixed 38 / 42% floors would stop it
# at once): per mode, relative to that mode's START score (the start save's own gate h2h, $START_SCORES: "<n>v<n> <wr> <wins> <losses>" per
# line, written by /opt/dlami/nvme/v2/v2kd_start_h2h/run_seed.sh and copied into the run dir by launch_rev7.sh), STOP if a save is MORE than
# DROP_ONCE (0.10) below start once, OR more than DROP_TWO (0.05) below start on two gated saves in a row of that mode. PASS lines carry the
# delta vs start. At the first gated save >= resume step + RECOVERY_AT (200M) it logs "RECOVERY CHECK +200M: 3v3 = X% (target Y% = start + 10 pts: MET|BELOW)" once
# (review only, never a stop). RULE=floor = the rev 6 rule below, unchanged.
# Rev 6 header:
# V2k-e H2H auto-stop watcher, rev 6 (rule agreed by Emmett 2026-12-14, relative to the V2k-c start save's own score: 3v3 46.3%, 1v1 48.1%,
# 2v2 49.1% vs 1797194517 at 216 games, sd ~3.4 pts; rev 5's single 45% floor stopped a healthy run on a 44.4% 1v1).
# Usage (tmux "v2ke6_gate"): RUN=<run> TRAIN_PID=<exact trainer PID> bash <run>/v2ke_gate_watch.sh
# Every POLL s it looks for a new checkpoint (numeric dir in $RUN/checkpoints with actor.bpk + stats.toml, cumulative_timesteps > the resume
# step in $RUN/START, untouched for SETTLE s) and runs v2ke_h2h_gate.sh on it: ALL three modes every save (no early stop at the first bad mode).
# Stop rule, per mode (win_rate_decisive = W / (W + L)):
#   STOP if any mode < FLOOR_SINGLE (0.38) on this save, OR < FLOOR_TWO (0.42) on this save AND on that SAME mode's previous gated result.
#   Otherwise PASS per mode with its W-L (a single 38-42% result is logged as "low 1/2" and remembered).
# State: the last gated result per mode is kept in $STATE ($RUN/h2h/gate_state.txt: "<mode> <wr> <ckpt> <step>"), so a watcher restart keeps
# the two-in-a-row memory. It is written before any kill.
# Errors (gate exit 2 / a mode with no result): logged, never a kill; the modes that did report are still judged. A mode with no result keeps
# its previous state line.
# shortcut: "previous" = the previous GATED result of that mode (an errored or SKIPPED save in between does not reset it); revisit if gates
# start failing often.
# Trainer PID: TRAIN_PID, or resolved once from the exact launcher command line; stored in $RUN/gate_train.pid and re-verified (exact cmdline)
# before any kill. Never pattern-kills.
# Test hooks: DRY_RUN=1 never kills (logs WOULD STOP). ONE_CK=<dir> gates one checkpoint and exits (rc 1 = stop rule tripped).
# FAKE_RESULTS="3v3=W-L 1v1=W-L 2v2=W-L" (with ONE_CK) skips the h2h and uses those W-L counts (a missing mode = an h2h error).
# TRAIN_WANT overrides the expected trainer cmdline; KILL_WAIT (30 s) is the wait after SIGTERM.
# shortcut: if saves arrive faster than a gate (~35 min for 3 modes per 50M save at ~23k SPS), only the newest pending save is gated and the
# older ones are logged SKIPPED; revisit if SPS rises a lot.
set -uo pipefail
RUN=${RUN:-/home/ubuntu/ippo_runs/v2ke7_ts4}
GATE=${GATE:-$RUN/v2ke_h2h_gate.sh}
LOG=${LOG:-$RUN/logs/gate.log}
DONE=${DONE:-$RUN/h2h/gated.txt}
STATE=${STATE:-$RUN/h2h/gate_state.txt}
FLOOR_SINGLE=${FLOOR_SINGLE:-0.38}
FLOOR_TWO=${FLOOR_TWO:-0.42}
RULE=${RULE:-recovery}
START_SCORES=${START_SCORES:-$RUN/start_scores.txt}
DROP_ONCE=${DROP_ONCE:-0.10}
DROP_TWO=${DROP_TWO:-0.05}
RECOVERY_AT=${RECOVERY_AT:-200000000}
RECOVERY_GAIN=${RECOVERY_GAIN:-0.10}   # +200M review target = the 3v3 start score + 10 pts (log only, never a stop)
RECOVERY_DONE=${RECOVERY_DONE:-$RUN/h2h/recovery_check.txt}
POLL=${POLL:-60}
SETTLE=${SETTLE:-60}
KILL_WAIT=${KILL_WAIT:-30}
DRY_RUN=${DRY_RUN:-0}
FAKE_RESULTS=${FAKE_RESULTS:-}
ONE_CK=${ONE_CK:-}
WANT=${TRAIN_WANT:-"$RUN/indococo-train train $RUN/train_v2ke_ts4.toml"}
MODES="3v3 1v1 2v2"
mkdir -p "$RUN/h2h" "$(dirname "$LOG")" "$(dirname "$STATE")"; touch "$DONE" "$STATE"
log() { echo "$(date '+%F %T %Z') $*" | tee -a "$LOG"; }
cmdline() { tr "\0" " " 2>/dev/null < "/proc/$1/cmdline" | sed 's/ $//'; }
lt() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 < b + 0) }'; }
pct() { awk -v a="$1" 'BEGIN { printf "%.1f%%", 100 * a }'; }
below() { awk -v s="$1" -v w="$2" -v d="$3" 'BEGIN { exit !(s - w > d + 1e-12) }'; }   # w more than d below s
dpts() { awk -v s="$1" -v w="$2" 'BEGIN { printf "%+.1f pts", 100 * (w - s) }'; }
case $RULE in
  floor) ;;
  recovery)
    declare -A SW=()
    while read -r m wr _; do [[ -n ${m:-} ]] && SW[$m]=$wr; done < "$START_SCORES" 2>/dev/null
    for m in $MODES; do [[ ${SW[$m]:-} =~ ^[0-9.]+$ ]] || { log "gate: RULE=recovery needs a start score for $m in $START_SCORES (got '${SW[$m]:-}'); exiting"; exit 2; }; done;;
  *) log "gate: RULE must be recovery or floor, got '$RULE'; exiting"; exit 2;;
esac

# resolve the trainer PID by its exact command line (no pattern kill anywhere)
PID=${TRAIN_PID:-}
if [[ -z $PID ]]; then
  mapfile -t cands < <(for p in /proc/[0-9]*; do p=${p#/proc/}; [[ "$(cmdline "$p")" == "$WANT" ]] && echo "$p"; done)
  [[ ${#cands[@]} -eq 1 ]] || { log "gate: expected exactly 1 trainer with cmdline '$WANT', found ${#cands[@]} (${cands[*]:-none}); exiting"; exit 2; }
  PID=${cands[0]}
fi
[[ "$(cmdline "$PID")" == "$WANT" ]] || { log "gate: PID $PID cmdline '$(cmdline "$PID")' != '$WANT'; exiting"; exit 2; }
echo "$PID" > "$RUN/gate_train.pid"
read -r _ START < "$RUN/START" || { log "gate: no $RUN/START"; exit 2; }
if [[ $RULE == recovery ]]; then
  log "gate: watching $RUN (trainer PID $PID, resume step $START, RULE=recovery: stop > $(pct "$DROP_ONCE") below start once or > $(pct "$DROP_TWO") below start twice in a row per mode; start 3v3 $(pct "${SW[3v3]}") 1v1 $(pct "${SW[1v1]}") 2v2 $(pct "${SW[2v2]}") from $START_SCORES; recovery check at +$((RECOVERY_AT / 1000000))M, dry_run=$DRY_RUN${FAKE_RESULTS:+, fake results})"
else
  log "gate: watching $RUN (trainer PID $PID, resume step $START, stop < $(pct "$FLOOR_SINGLE") once or < $(pct "$FLOOR_TWO") twice in a row per mode, dry_run=$DRY_RUN${FAKE_RESULTS:+, fake results})"
fi

steps_of() { sed -nE 's/^cumulative_timesteps = ([0-9]+).*/\1/p' "$1/stats.toml" 2>/dev/null | head -1; }

gate_one() {  # $1 = checkpoint dir; returns 1 if the stop rule tripped
  local ck=$1 name rc out steps m w l wr prev line reasons=() low=()
  name=$(basename "$ck"); steps=$(steps_of "$ck")
  log "gate: $name step $steps: h2h start (all modes)"
  if [[ -n $FAKE_RESULTS ]]; then
    out=""; rc=0
    for m in $MODES; do
      line=$(tr ' ' '\n' <<< "$FAKE_RESULTS" | sed -n "s/^$m=//p")
      if [[ $line =~ ^([0-9]+)-([0-9]+)$ ]]; then
        w=${BASH_REMATCH[1]}; l=${BASH_REMATCH[2]}
        out+="RESULT $name $m wins=$w losses=$l draws=0 wr=$(awk -v w="$w" -v l="$l" 'BEGIN { print (w + l > 0) ? w / (w + l) : 0 }') 0s (fake)"$'\n'
      else rc=2; out+="v2ke_h2h_gate: $name $m h2h failed (fake: no result)"$'\n'; fi
    done
  else
    out=$(RUN="$RUN" bash "$GATE" "$ck" 2>&1); rc=$?
  fi
  while IFS= read -r line; do [[ -n $line ]] && log "gate:   $line"; done <<< "$out"
  [[ -z $FAKE_RESULTS ]] && echo "$name $steps rc=$rc" >> "$DONE"
  local -A pw=() pck=()
  while read -r m wr c s; do [[ -n ${m:-} ]] && { pw[$m]=$wr; pck[$m]="$c $s"; }; done < "$STATE"
  local newstate=""
  for m in $MODES; do
    line=$(grep -E "^RESULT [^ ]+ $m " <<< "$out" | tail -1)
    w=$(sed -nE 's/.* wins=([0-9]+).*/\1/p' <<< "$line"); l=$(sed -nE 's/.* losses=([0-9]+).*/\1/p' <<< "$line")
    wr=$(sed -nE 's/.* wr=([0-9.eE+-]+).*/\1/p' <<< "$line")
    if [[ -z $w || -z $l || -z $wr ]]; then
      log "gate: $name step $steps $m ERROR: no result (rc=$rc); not judged, previous state kept"
      [[ -n ${pw[$m]:-} ]] && newstate+="$m ${pw[$m]} ${pck[$m]}"$'\n'
      continue
    fi
    prev=${pw[$m]:-}
    newstate+="$m $wr $name $steps"$'\n'
    if [[ $RULE == recovery ]]; then
      local sw=${SW[$m]} dl; dl="$(dpts "$sw" "$wr") vs start $(pct "$sw")"
      if below "$sw" "$wr" "$DROP_ONCE"; then
        reasons+=("$m $(pct "$wr") ($w-$l) $dl: more than $(pct "$DROP_ONCE") below start on one save")
        log "gate: $name step $steps $m FAIL $(pct "$wr") ($w-$l) $dl (more than $(pct "$DROP_ONCE") below)"
      elif below "$sw" "$wr" "$DROP_TWO" && [[ -n $prev ]] && below "$sw" "$prev" "$DROP_TWO"; then
        reasons+=("$m $(pct "$wr") ($w-$l) $dl after $(pct "$prev") at ${pck[$m]% *}: more than $(pct "$DROP_TWO") below start twice in a row")
        log "gate: $name step $steps $m FAIL $(pct "$wr") ($w-$l) $dl, more than $(pct "$DROP_TWO") below two saves in a row (previous $(pct "$prev") at ${pck[$m]% *})"
      elif below "$sw" "$wr" "$DROP_TWO"; then
        low+=("$m")
        log "gate: $name step $steps $m PASS $(pct "$wr") ($w-$l) $dl, low 1/2 (more than $(pct "$DROP_TWO") below; a second one in a row stops the run)"
      else
        log "gate: $name step $steps $m PASS $(pct "$wr") ($w-$l) $dl"
      fi
      continue
    fi
    if lt "$wr" "$FLOOR_SINGLE"; then
      reasons+=("$m $(pct "$wr") ($w-$l) < $(pct "$FLOOR_SINGLE") on one save")
      log "gate: $name step $steps $m FAIL $(pct "$wr") ($w-$l) < $(pct "$FLOOR_SINGLE")"
    elif lt "$wr" "$FLOOR_TWO" && [[ -n $prev ]] && lt "$prev" "$FLOOR_TWO"; then
      reasons+=("$m $(pct "$wr") ($w-$l) < $(pct "$FLOOR_TWO") after $(pct "$prev") at ${pck[$m]% *}")
      log "gate: $name step $steps $m FAIL $(pct "$wr") ($w-$l) < $(pct "$FLOOR_TWO") two saves in a row (previous $(pct "$prev") at ${pck[$m]% *})"
    elif lt "$wr" "$FLOOR_TWO"; then
      low+=("$m")
      log "gate: $name step $steps $m PASS $(pct "$wr") ($w-$l), low 1/2 (< $(pct "$FLOOR_TWO"); a second one in a row stops the run)"
    else
      log "gate: $name step $steps $m PASS $(pct "$wr") ($w-$l)"
    fi
  done
  printf '%s' "$newstate" > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"
  # rev 7: one review line at the first gated save >= resume + RECOVERY_AT (never a stop; marker file so a watcher restart does not repeat it)
  if [[ $RULE == recovery && ! -s $RECOVERY_DONE && $steps =~ ^[0-9]+$ ]] && (( steps >= START + RECOVERY_AT )); then
    line=$(grep -E "^RESULT [^ ]+ 3v3 " <<< "$out" | tail -1); wr=$(sed -nE 's/.* wr=([0-9.eE+-]+).*/\1/p' <<< "$line")
    if [[ -n $wr ]]; then
      tgt=$(awk -v s="${SW[3v3]}" -v g="$RECOVERY_GAIN" 'BEGIN { print s + g }'); verdict=MET; if lt "$wr" "$tgt"; then verdict=BELOW; fi
      log "gate: RECOVERY CHECK +$((RECOVERY_AT / 1000000))M: 3v3 = $(pct "$wr") (target $(pct "$tgt") = start $(pct "${SW[3v3]}") + $(awk -v g="$RECOVERY_GAIN" 'BEGIN { printf "%g", 100 * g }') pts: $verdict; log only, $name step $steps)"
      echo "$name $steps 3v3 $wr" > "$RECOVERY_DONE"
    fi
  fi
  if (( ${#reasons[@]} == 0 )); then
    if [[ $rc == 0 ]]; then log "gate: $name step $steps PASS (all modes; low once: ${low[*]:-none})"; else
      log "gate: $name step $steps no stop (rc=$rc: some modes errored; no kill, watcher continues)"; fi
    return 0
  fi
  local why; why=$(IFS=';'; echo "${reasons[*]}")
  if [[ "$(cmdline "$PID")" != "$WANT" ]]; then
    log "gate: $name step $steps STOP RULE ($why), but PID $PID is no longer the trainer (cmdline '$(cmdline "$PID")'); nothing killed"; return 1
  fi
  if [[ $DRY_RUN == 1 ]]; then log "gate: $name step $steps STOP RULE ($why): WOULD STOP trainer PID $PID (dry run, not killed)"; return 1; fi
  kill "$PID"; sleep "$KILL_WAIT"
  if kill -0 "$PID" 2>/dev/null; then log "gate: STOPPED? sent SIGTERM to PID $PID at step $steps ($why) but it is still alive after $KILL_WAIT s"; else
    log "gate: STOPPED trainer PID $PID: $name (step $steps): $why (vs 1797194517)"; fi
  return 1
}

if [[ -n $ONE_CK ]]; then gate_one "$ONE_CK"; rc=$?; log "gate: one-shot done (rc $rc)"; exit $rc; fi

while true; do
  if ! kill -0 "$PID" 2>/dev/null || [[ "$(cmdline "$PID")" != "$WANT" ]]; then log "gate: trainer PID $PID has exited; watcher stops"; exit 0; fi
  now=$(date +%s); pending=()
  for d in $(ls -1 "$RUN/checkpoints" 2>/dev/null | grep -E '^[0-9]+$' | sort -n); do
    ck=$RUN/checkpoints/$d
    grep -q "^$d " "$DONE" && continue
    [[ -s $ck/actor.bpk && -s $ck/stats.toml ]] || continue
    s=$(steps_of "$ck"); [[ $s =~ ^[0-9]+$ ]] || continue
    (( s > START )) || continue
    (( now - $(stat -c %Y "$ck") >= SETTLE )) || continue
    pending+=("$ck")
  done
  if (( ${#pending[@]} > 0 )); then
    for ((i = 0; i < ${#pending[@]} - 1; i++)); do
      p=${pending[$i]}; log "gate: $(basename "$p") step $(steps_of "$p") SKIPPED (a newer save is pending)"; echo "$(basename "$p") $(steps_of "$p") skipped" >> "$DONE"
    done
    gate_one "${pending[-1]}" || { [[ $DRY_RUN == 1 ]] || exit 1; }
  fi
  sleep "$POLL"
done
