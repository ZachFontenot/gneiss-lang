# Multi-Agent & Swarm Development Workflow

This document is the **coordinator playbook** for planning, dispatching, reviewing, and merging work in Gneiss. Dispatched implementation workers do **not** need this file; they follow the Worker rules in [AGENTS.md](../AGENTS.md).

## 1. Spec-First & Clean Checkpoints

1. **Spec before code:** Before starting a stage or feature slice, write or update the owning contract in `docs/` covering exact syntax/schemas, invariants, and concrete positive/negative acceptance IDs.
2. **Clean checkpoints on `main`:** Commit each verified milestone or slice before dispatching the next worktree so every worker starts from a clean `git status` and produces a focused, reviewable diff.
3. **Never implement feature slices directly on `main`:** The top-level coordinator session handles decisions, specs, dispatch, review, verification, and merge gates. Only edit code directly on `main` when the user explicitly overrides this rule.

## 2. Picking the Right Execution Mode

| Need | Mode | Typical model / tool |
| --- | --- | --- |
| Multi-angle research, architecture review, audit, or verification spikes | **`swarm` skill** (Code Mode parallel read-only workers + 1 lossless strong synthesis pass) | Cheap parallel scouts → 1 strong synthesizer |
| File-disjoint surface slices, docs/examples, stdlib modules, parallel battle-test hunters (`tests/battle_*.rs`) | **Headless OpenCode swarm** (isolated worktrees) | `openai/gpt-6.1-terra` |
| Tightly coupled compiler passes (`modules.gneiss`, `resolve.gneiss`, `infer.gneiss`), VM/concurrency core, specs, Lean proofs, synthesis/hardening passes | **Single strong worker** (headless OpenCode or Rex/Codex) | `openai/gpt-6.3-astra` |

Keep every dispatched worker scoped to **one small, file-disjoint deliverable** with:
- Exact target files (exclusive write ownership)
- Explicit non-goals
- Concrete acceptance IDs and exact targeted verification commands
- Pointer to [code-design.md](code-design.md) and the owning contract in `docs/`

## 3. Dispatching Headless OpenCode Workers (Default)

Write the full worker prompt to a scratch file, then launch an isolated headless worktree without cluttering Rex tabs or panes:

```sh
opencode run --worktree <slice> --model <provider/model> --auto --archived \
  --title "<slice>" --file /path/to/prompt.txt \
  "Follow all instructions in the attached prompt file."
```

After a worker finishes:
1. Inspect the worker's diff against the slice boundary, [code-design.md](code-design.md) hot-path audit, test granularity, timings, and behavior assertions.
2. Run targeted tests and `cargo clippy --all-targets -- -D warnings`.
3. Cherry-pick the verified commit(s) onto `main` (or send a short targeted follow-up pass), then prune the temporary worktree and branch.

## 4. Dispatching Interactive Codex/Astra Runs via Rex

Use Rex only when an interactive TUI session is needed:

- Identify panes first with `rex whoami --json` and `rex session inspect --json`; never send input to your own pane.
- Write the full worker prompt to a scratch file to avoid shell-quoting and TUI paste issues.
- **Single sequential worker (reuse existing worker pane, preserving layout):**
  Quit any open Codex session cleanly to return to the shell prompt, then launch a fresh 0%-context session:
  ```sh
  rex send -b <WORKER_BLOCK_ID> 'codex "$(cat /path/to/prompt.txt)"' && \
    rex send-key -b <WORKER_BLOCK_ID> enter
  ```
  *(If reusing an already-running Codex TUI directly, check `bracketed_paste` via `rex block call -b <target> modes` and wrap multi-line text in `\033[200~...\033[201~`.)*
- **Parallel interactive workers (avoid cluttering tiled layout):** Launch background interactive tabs with isolated worktrees:
  ```sh
  rex run --interactive -c "$PWD" --label "<slice>" --focus=false --json -- \
    codex --worktree "$(cat /path/to/prompt.txt)"
  ```
  Always pass `--interactive` to Rex whenever `rex run` launches `codex` or `codex exec` so interactive zsh startup adds the Codex CLI directory to `PATH`.
- **Completion callback ping:** Include the coordinator pane's full block ID in interactive worker prompts:
  ```sh
  rex send -b <COORDINATOR_BLOCK_ID> "Done: <1-line summary>. Ready for review." && \
    rex send-key -b <COORDINATOR_BLOCK_ID> enter
  ```
  *(Include a fallback instruction to skip the ping and finish normally if the worker's sandbox blocks the Rex socket.)*

## 5. Worker Verification Rules (Include in Every Worker Prompt)

- **No background `cargo test` + `sleep` polling:** Run tests synchronously — polling loops re-bill the full context window on every turn.
- **Targeted checks only inside workers:** Run only `cargo test --test <slice> ...` for the slice and directly affected regressions, `cargo clippy --all-targets -- -D warnings`, and `fmt --check` on touched `.gneiss` files.
- **Bootstrap fixed point:** When a worker must check the 3-stage self-hosting fixed point, run `cargo test --release --test bootstrap` (~15s) rather than debug `bootstrap` (~3–4 min).
- **Pre-Done self-audit:** Every worker must inspect per-test elapsed times (`>2s` debug or `>0.25s` release is a red flag) and check its diff against the 4 hot-path rules in [code-design.md](code-design.md).

## 6. Adversarial Battle-Testing & Milestone Merge Gate

Before closing a feature milestone:
1. **Battle-test wave:** Dispatch parallel cheap hunters (`openai/gpt-6.1-terra`) on disjoint `tests/battle_*.rs` files attacking soundness, caching/invalidation, scoping/opacity, VM cost model / `--release` scaling, and live-editing edge cases.
2. **Hardening pass:** If hunters uncover real bugs or scaling issues, synthesize findings and run one focused strong worker (`openai/gpt-6.3-astra`) to fix and harden them.
   Before merging, move unique cases out of temporary `battle_*.rs` targets
   into the owning suites or a behavior-named target. Compare fixtures as
   well as test bodies: a different backend or worker configuration can
   exercise a distinct path. See [coverage ownership](testing.md#coverage-ownership).
   For live, VM persistent map, scheduler, worker, or native runtime changes, also run
   `tear test tools/tear-models --runs 200 --max-steps 30`; pin minimal
   regressions in `tests/`. Before releases or under `/goal`, use
   `tear test tools/tear-models --runs 2000 --max-steps 40 --keep-going`.
   Tear is a standalone workspace, not part of every edit or root workspace tests.
3. **Coordinator merge gate on `main`:** Run the full milestone checks on `main`:
   - `GNEISS_REQUIRE_FORMAL=1 cargo test`
   - `cargo clippy --all-targets -- -D warnings`
   - Emacs ERT suite (when `emacs/` is touched)
   - Release build / bootstrap check as applicable
4. Commit a clean checkpoint before starting the next milestone.
