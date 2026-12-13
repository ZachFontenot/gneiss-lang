# Tear models

This standalone workspace is excluded from root `cargo test --workspace`, so
normal builds do not compile `tear-host` or require its network dependency.
`gneiss-live-session` exercises publication, retained roots, repair and GC,
including stale handle inspection. `gneiss-vm-pmap` compares four persistent
map snapshots against BTreeMap, including shared snapshots and later edits.
Both models use safe Rust. The latter tests the VM map, not the native runtime
map's unsafe ABI.

Install Tear with
`cargo install --locked --git https://github.com/anomalyco/tear tear-cli`
or use `@anomaly/tear`.

## Cadence

- Every change: run `cargo test`; pin minimal regressions in `tests/` for
  every bug found by Tear.
- When changing `src/live/`, `src/vm/pmap.rs`, `src/vm/scheduler/`, `src/vm/workers/`, or
  `crates/gneiss-rt/`, and before the corresponding milestone:
  `tear test tools/tear-models --runs 200 --max-steps 30`
- Before releases or under `/goal`:
  `tear test tools/tear-models --runs 2000 --max-steps 40 --keep-going`

Replay a reported token with
`tear test tools/tear-models --replay <tpbt1_...> --twice`.
