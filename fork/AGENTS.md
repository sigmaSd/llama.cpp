# This fork

sigmaSd/llama.cpp, branch `fast`: upstream master (ggml-org/llama.cpp) plus a few groups of commits for one
RX 7600 XT (RDNA3, Vulkan), kept as a linear stack that is rebased onto master, never merged. `.github/README.md`
is the page GitHub shows: each group, its numbers on the card, its upstream links. `fork/benchmarks.md` has the
method and the full numbers. Upstream's `AGENTS.md` rules for posting to ggml-org still apply.

## The stack

Remotes: `upstream` = ggml-org (fetches master only, no tags), `mine` = sigmaSd (where `fast` is pushed), `origin`
is the old MBZUAI fork and is not used.

Groups, bottom to top. A local branch marks the top commit of each (`g/*`, never pushed):

1. `g/tools`: perf logger op shapes, env overrides for experiments. No speed change.
2. `g/vk-matvec`: Vulkan mat-vec kernels (RDNA3 workgroups, IQ3 integer dot, flat-view tile loads).
   The IQ3 tiles replace upstream's from #34121 in `mul_mat_vecq_funcs.glsl`; IQ2 uses upstream's.
3. `g/vk-fa-fold`: coopmat1 flash attention folds the tokens of a small GQA batch into one tile.
4. `g/qwen4exp`: Qwen4exp hyper-connection and delta-net kernels.
5. `g/spec-draft`: MTP draft head over common tokens, `--spec-draft-p-chain`.
6. `g/vk-moe-rows`: PR 35907's row-per-lane `MUL_MAT_ID` kernel (its author's commit, kept as theirs), then our IQ
   types and the default on discrete RDNA3. If upstream lands another form of it, compare before dropping ours.
7. the `fork` commit on top: this file, `CLAUDE.md`, `fork/update.sh`, `fork/benchmarks.md`, `.github/README.md`, `.github/workflows/fork.yml`.

The ROCm FA fix lives apart on branch `rocm` (upstream master + one commit), not in `fast`.

## Working on it

- Start of a session: `git fetch upstream` and say how many commits `fast` is behind `upstream/master`. Past about
  a week, offer to run `fork/update.sh`.
- A fix to a commit: `git commit --fixup=<commit>`, then `git rebase -i --autosquash --update-refs upstream/master`.
  Every commit should build on its own.
- New work goes into the group it belongs to (reorder with an interactive rebase, `--update-refs` keeps the
  markers right). A new group gets a marker branch `g/<name>`, a line in `FORK_GROUPS` in `fork/update.sh`, a
  section in `.github/README.md` and in this file.
- When a group's code changes, re-measure its numbers in the README or mark them "stale" there.
- A group upstream merged (same patch: the rebase drops it; a different patch: drop ours by hand after comparing)
  leaves the stack, and its README section moves to "Landed upstream".
- Tests run under `~/dev/llm-bench/tools/gpu-guard.sh`, only when the card is free (no llama-server running).
  Fork tests live in upstream's split files under `tests/test-backend-ops/`.
- Benches: `fork/benchmarks.md` says how; results go in ~/dev/llm-bench.

## Updating

`fork/update.sh --check` (the weekly task) rebases a copy in `~/dev/tmp/fork-check` and writes
`~/dev/tmp/fork-check-report.md`: commits that landed upstream, the group that conflicts, build, tests. It changes
no branch. `fork/update.sh` (on `fast`, clean) does the real rebase with `--update-refs`, then builds and tests.
rerere is on: check a reused resolution before trusting it. Tag a known-good state as `fast-YYYY-MM-DD`.

## CI

`.github/workflows/fork.yml` builds `fast` on each push and runs the fork's test ops on llvmpipe (no coopmat and
no integer dot there, so the FA fold and the new mat-vecs are only tested on the card). Upstream's workflows are disabled in sigmaSd/llama.cpp. A rebase
can bring a new upstream workflow, which GitHub enables: after pushing, disable every workflow but this one:
`gh workflow list -R sigmaSd/llama.cpp --json name,path,state -q '.[] | select(.state=="active" and (.path | endswith("/fork.yml") | not)) | .path' | xargs -rn1 basename | xargs -rn1 gh workflow disable -R sigmaSd/llama.cpp`

## Never without the owner's yes

Pushing (`git push --force-with-lease=fast:<old sha> mine fast`), anything posted to GitHub (PRs, issues,
comments), deleting branches or tags.
