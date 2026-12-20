#!/usr/bin/env bash
# fork/update.sh [--check]: rebase the fork's `fast` stack onto upstream master, build it and test it.
#
#   fork/update.sh           rebase `fast` and its g/* markers in this checkout (it must be on `fast`, clean)
#   fork/update.sh --check   the weekly dry run: rebase a copy in a scratch worktree, change no branch,
#                            write a report (what landed upstream, which group conflicts, build, tests)
#
# GPU tests run only when the card is free (no llama-server or llama-bench running), under gpu-guard.
# Nothing is pushed: see fork/AGENTS.md.
set -uo pipefail

FORK_GROUPS=(g/tools g/vk-matvec g/vk-fa-fold g/qwen4exp g/spec-draft g/vk-moe-rows)
REPO=$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)
TMP=${FORK_TMP:-$HOME/dev/tmp}
GUARD=${GPU_GUARD:-$HOME/dev/llm-bench/tools/gpu-guard.sh}
DEV=${FORK_TEST_DEV:-Vulkan1}
TEST_OPS=MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT,GATED_DELTA_NET,GATED_DELTA_NET_CACHE_FUSION,GDN_PROLOGUE,GDN_PROLOGUE_FUSION,DSV4_HC_PRE,DSV4_HC_POST,HC_POST_NORM

check=0
[[ ${1:-} == --check ]] && check=1

say() { echo "$*" | tee -a "$REPORT"; }

# the group a commit of the old stack belongs to: the first marker that contains it
group_of() {
    local c=$1 g
    for g in "${FORK_GROUPS[@]}"; do
        if git -C "$REPO" merge-base --is-ancestor "$c" "$g" 2>/dev/null; then echo "$g"; return; fi
    done
    echo "fork (top commit)"
}

git -C "$REPO" fetch -q upstream || { echo "fetch failed"; exit 1; }
old_fast=$(git -C "$REPO" rev-parse fast)
behind=$(git -C "$REPO" rev-list --count fast..upstream/master)

if (( check )); then
    WT=$TMP/fork-check
    REPORT=$TMP/fork-check-report.md
    : > "$REPORT"
    [[ -d $WT ]] || git -C "$REPO" worktree add -q --detach "$WT" fast
    git -C "$WT" rebase --abort 2>/dev/null
    git -C "$WT" checkout -q --detach fast
    say "# fork check $(date -I)"
    say "fast $(git -C "$REPO" rev-parse --short fast) is $behind commits behind upstream/master $(git -C "$REPO" rev-parse --short upstream/master)"
else
    WT=$REPO
    REPORT=$TMP/fork-update-report.md
    : > "$REPORT"
    [[ $(git -C "$WT" branch --show-current) == fast ]] || { echo "check out fast first"; exit 1; }
    [[ -z $(git -C "$WT" status --porcelain --untracked-files=no) ]] || { echo "the checkout has changes"; exit 1; }
    say "# fork update $(date -I): fast $behind commits behind upstream/master"
fi
(( behind == 0 )) && { say "up to date"; exit 0; }

# commits upstream already has (same patch): git drops them, say which group they were in
while read -r mark c; do
    [[ $mark == - ]] && say "landed upstream: $(git -C "$REPO" log -1 --format='%h %s' "$c") [$(group_of "$c")]"
done < <(git -C "$REPO" cherry upstream/master fast)

refs=--no-update-refs
(( check )) || refs=--update-refs
if ! git -C "$WT" -c rerere.enabled=true rebase -q $refs upstream/master >/dev/null 2>&1; then
    c=$(git -C "$WT" rev-parse -q --verify REBASE_HEAD)
    say "CONFLICT in $(group_of "$c"): $(git -C "$REPO" log -1 --format='%h %s' "$c")"
    say "files: $(git -C "$WT" diff --name-only --diff-filter=U | tr '\n' ' ')"
    git -C "$WT" rebase --abort
    exit 2
fi
say "rebased cleanly"

if ! { cmake -S "$WT" -B "$WT/build-vk" -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON >/dev/null &&
       cmake --build "$WT/build-vk" -j "$(nproc)" --target test-backend-ops llama-server llama-bench > "$TMP/fork-build.log" 2>&1; }; then
    say "BUILD FAILED: $(grep -m3 'error' "$TMP/fork-build.log" | tr '\n' ' ')"
    exit 3
fi
say "build ok"

if pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null; then
    say "GPU tests skipped: the card is in use"
    exit 0
fi
"$GUARD" "$WT/build-vk/bin/test-backend-ops" test -o "$TEST_OPS" -b "$DEV" > "$TMP/fork-test.log" 2>&1
status=$?
say "tests: $(grep -E 'tests passed' "$TMP/fork-test.log" | tail -1 | xargs) (exit $status)"
grep -E '^\s+FAIL|\[FAIL\]' "$TMP/fork-test.log" | head -5 | while read -r l; do say "  $l"; done
(( check )) || say "old fast was $old_fast; push with: git push --force-with-lease=fast:$old_fast mine fast"
exit $status
