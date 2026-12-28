#!/bin/bash
# Restarts whatever is unfinished after a reboot (run from cron @reboot, or by hand). Safe to run repeatedly:
# finished stages leave marker files and are skipped; SerpApi results and LLM votes are cached, so nothing is paid twice.
#   Part 1: v2_run2 -> Claude judge -> (wait for a free GPU) -> Gemma/Qwen judges -> analyze
#   Part 2: resume the build workflow from its last finished step
export PATH=/home/kamruzzaman1/anaconda3/bin:/snap/bin:/usr/local/bin:/usr/bin:/bin
REPO=/home/kamruzzaman1/ai_search/ai-search-content-copilot/ai_search_content_validation
APP=$REPO/ai-search-content-copilot
STATE=$APP/outputs/brand_study/state
PART2_RUN=$REPO/agent_workflow/runs/20261112-002000
mkdir -p "$STATE"

part1() {
    set -o pipefail
    local LOG=$APP/outputs/brand_study/chain_v2.log
    say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
    cd "$APP" || return 1
    source "$APP/outputs/brand_study/v2_commands.sh"; set +eu
    # A reboot leaves the labeling lock behind; drop it when no llm-label process is running.
    pgrep -f "^python3 -m brand_study llm-label" >/dev/null || rm -f "$APP/outputs/brand_study/llm_labels/.llm_label.lock"
    if [ ! -e "$STATE/v2_run2.done" ]; then
        say "collecting v2_run2"
        collect_run2 2>&1 | tee -a "$LOG" && touch "$STATE/v2_run2.done" || { say "STOPPED: v2_run2 failed"; return 1; }
    fi
    if [ ! -e "$STATE/label_claude.done" ]; then
        say "LLM labeling: Claude judge"
        python3 -m brand_study llm-label --runs run1,run2,v2_run1,v2_run2 --judges claude --fetch --yes 2>&1 | tee -a "$LOG" \
            && touch "$STATE/label_claude.done" || { say "STOPPED: Claude labeling failed"; return 1; }
    fi
    if [ ! -e "$STATE/label_local.done" ]; then
        # The GPU is shared: each batch runs on the GPU when it has room for the model, otherwise on the CPU.
        export BRAND_STUDY_GPU_FALLBACK=cpu BRAND_STUDY_CPU_THREADS=12  # half the cores: the machine crashed under full load
        # Private Ollama server (same binary, own port, models under $HOME): a crash mid-download leaves broken
        # partial blobs, and in the system models folder only sudo can remove them.
        export OLLAMA_HOST=127.0.0.1:11435 OLLAMA_BASE_URL=http://127.0.0.1:11435
        export OLLAMA_MODELS=$HOME/.ollama_private/models BRAND_STUDY_OLLAMA_MODELS_DIR=$HOME/.ollama_private/models
        mkdir -p "$OLLAMA_MODELS"
        if ! curl -sf "$OLLAMA_BASE_URL/api/version" >/dev/null; then
            find "$OLLAMA_MODELS" -name '*-partial*' -delete 2>/dev/null  # broken by the last crash; download afresh
            nohup ollama serve >>"$APP/outputs/brand_study/ollama_private.log" 2>&1 &
            for _ in $(seq 30); do curl -sf "$OLLAMA_BASE_URL/api/version" >/dev/null && break; sleep 2; done
        fi
        # A model left installed by a reboot would be reused and then kept; remove ours so the helper pulls
        # (and later deletes) a clean copy.
        for m in gemma4:31b qwen3.8:27b; do ollama list | grep -q "^$m " && ollama rm "$m"; done
        say "LLM labeling: Gemma and Qwen (pull -> use -> delete; GPU when free, else CPU)"
        label 2>&1 | tee -a "$LOG" && touch "$STATE/label_local.done" || { say "STOPPED: local labeling failed"; return 1; }
    fi
    if [ ! -e "$STATE/analyze.done" ]; then
        say "analyzing"
        analyze_all 2>&1 | tee -a "$LOG" && touch "$STATE/analyze.done" || { say "STOPPED: analysis failed"; return 1; }
        say "PART 1 DONE"
    fi
}

part2() {
    cd "$REPO" || return 1
    grep -q '^Finished:' "$REPO/agent_workflow/runs/part2_console.log" 2>/dev/null && return 0
    python3 -u agent_workflow/orchestrate.py --task-file agent_workflow/tasks/part2_geo_experiment.md \
        --workdir ai-search-content-copilot --config agent_workflow/roles.part2.json --timeout 10800 --yes \
        --resume "$PART2_RUN" 2>&1 | tee -a "$REPO/agent_workflow/runs/part2_console.log"
}

part2fix() {
    cd "$REPO" || return 1
    grep -q '^Finished:' "$REPO/agent_workflow/runs/part2_fix_console.log" 2>/dev/null && return 0
    python3 -u agent_workflow/orchestrate.py --task-file agent_workflow/tasks/part2_fixes.md \
        --plan-file agent_workflow/tasks/part2_fixes_plan.md \
        --workdir ai-search-content-copilot --config agent_workflow/roles.part2.json --timeout 10800 --yes \
        --resume "$REPO/agent_workflow/runs/part2_fix" 2>&1 | tee -a "$REPO/agent_workflow/runs/part2_fix_console.log"
}

case "$1" in
    part1) part1 ;;
    part2) part2 ;;
    part2fix) part2fix ;;
    *)
        sleep 60  # let Ollama and the network come up after boot
        tmux has-session -t part1 2>/dev/null || tmux new-session -d -s part1 "$0 part1; echo '[part 1 chain stopped]'; read"
        tmux has-session -t part2 2>/dev/null || tmux new-session -d -s part2 "$0 part2; echo '[part 2 build stopped]'; read"
        tmux has-session -t part2fix 2>/dev/null || tmux new-session -d -s part2fix "$0 part2fix; echo '[part 2 fix round stopped]'; read"
        ;;
esac
