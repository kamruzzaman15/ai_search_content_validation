#!/bin/bash
# Unattended follow-up for the natural-questions task:
# wait for code approval -> tests -> collect v2_run1 -> wait 15 h -> v2_run2 -> LLM labeling -> analyze.
# Stops at the first failure; everything is logged to outputs/brand_study/chain_v2.log.
set -o pipefail
REPO=/home/kamruzzaman1/ai_search/ai-search-content-copilot/ai_search_content_validation
APP=$REPO/ai-search-content-copilot
CONSOLE=$REPO/agent_workflow/runs/latest_console.log
LOG=$APP/outputs/brand_study/chain_v2.log
CLAUDE=$(ls -d ~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude | sort | tail -1)
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
stop() { say "STOPPED: $*"; exit 1; }
cd "$APP" || exit 1

say "waiting for the agent workflow to finish"
until grep -q '^Finished:\|Traceback\|^Stopped\.' "$CONSOLE"; do sleep 60; done
grep -q '^Finished: APPROVED' "$CONSOLE" || stop "workflow did not finish APPROVED: $(tail -1 "$CONSOLE")"

say "running tests"
python3 -m pytest tests -q 2>&1 | tail -1 | tee -a "$LOG"
python3 -m pytest tests -q >/dev/null 2>&1 || stop "tests failed"

# The v2 CLI was written by the agents; a headless Claude reads the docs and writes the exact commands.
say "asking Claude for the v2 commands"
"$CLAUDE" -p --model opus --effort high --permission-mode dontAsk --allowedTools "Read,Grep,Glob" >"$APP/outputs/brand_study/v2_commands.sh" <<'EOF' || stop "could not get v2 commands"
Read ai-search-content-copilot's brand_study README section and brand_study/cli.py in the current folder.
Output ONLY a bash script (no markdown fences, no commentary) that defines exactly these four functions,
each running the real `python3 -m brand_study ...` commands with the flags this code actually supports:
  collect_run1()  - collect run v2_run1 over the whole v2 query set (queries_v2.csv), non-interactive (--yes)
  collect_run2()  - same for v2_run2
  label()         - LLM-judge labeling of all items from all collected runs (v1 and v2), non-interactive, homepage fetch on
  analyze_all()   - produce the report for the v2 runs (including the wording section), and also the default report
Precede each collect command with the matching --dry-run command. Never print or reference the API key.
EOF
grep -q 'collect_run1' "$APP/outputs/brand_study/v2_commands.sh" || stop "v2 commands file looks wrong"
source "$APP/outputs/brand_study/v2_commands.sh"

say "collecting v2_run1"
collect_run1 2>&1 | tee -a "$LOG" || stop "v2_run1 collection failed"
say "v2_run1 done; waiting 15 hours before v2_run2 (until $(date -d '+15 hours' '+%F %T'))"
sleep $((15 * 3600))

say "collecting v2_run2"
collect_run2 2>&1 | tee -a "$LOG" || stop "v2_run2 collection failed"
say "LLM labeling (new items only; local models pulled and deleted)"
label 2>&1 | tee -a "$LOG" || stop "labeling failed"
say "analyzing"
analyze_all 2>&1 | tee -a "$LOG" || stop "analysis failed"
ollama list | tee -a "$LOG"
say "ALL DONE"
