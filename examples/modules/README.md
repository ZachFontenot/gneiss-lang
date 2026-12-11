# Static modules: ordered maps and sets

From the repository root:

```sh
cargo run -- check examples/modules/main.gneiss
cargo run -- run examples/modules/main.gneiss
cargo run -- fmt --check examples/modules/ordered.gneiss examples/modules/main.gneiss
```

The program prints `Static modules: maps, sets, aliases and sealed views passed.`
and exits with status zero. These are ordinary self-hosted user modules; they are
not part of the Stage 0 bootstrap source graph.

`ordered.gneiss` defines `Ord`, ascending and descending integer orders, string
order, and the two-argument `MakePairOrd` functor. `MakeMap` uses the supplied
comparator for lookup. Its persistent association list has linear lookup and
constant-time insertion; a newer entry shadows an older entry with the same key.
`MakeSet` uses a persistent list with linear membership and insertion. Neither
implementation promises balanced-tree performance.

`main.gneiss` demonstrates:

- Applicative identity: `IntMap` and `AliasMap` accept the same value because
  `IntOrdAlias` refers to the same canonical argument. `ReverseMap` has a different
  nominal map type, even though both key types are integers.
- Opaque projection: `OpaqueIntMap` exposes `Key = Int` through `:where`, but hides
  its `Map` equation and the `Empty`/`Entry` constructors. Use its own `empty`,
  `singleton`, `insert` and `lookup` operations to create and consume values.
- Opaque functor results: `MakeSet` seals each result while sharing `Item = K.T`.
  `StringSet` accepts strings but does not expose its list constructors.
- Ordered arguments: `PairOrd` compares integers ascending in the first field
  and descending in the second. Its public record constructor can produce keys
  for a further application, `PairMap`.

For a live session, run `cargo run -- repl examples/modules/main.gneiss`. Try
`(IntMap.singleton 1 true)`, `(StringSet.contains? "Ada" StringSet.empty)`, or
`,doc OpaqueIntMap.lookup`. Completion after `OpaqueIntMap.` exposes its public
interface; `OpaqueIntMap.Entry` is intentionally inaccessible.
