import GneissCore.ConcurrencyTransfer
import GneissCore.ConcurrencyLive
import GneissCore.ConcurrencyDelivery

/-! Phase B1 models the scheduler boundary of the erased CEK machine. The
receiver owns a copy of its reachable graph, a channel owns its FIFO, and one
generation publication covers every quiescent task and every live channel.

The typed host interface requires each channel ID to keep a single payload
type. Wright's value restriction (`valueRestricted`) is enforced in `Verify`
and `Program`: polymorphic `let` and top-level `CoreDef` bindings require a
non-expansive RHS, rejecting polymorphic `chan-new[a] 1 : ∀a. Chan a` while
permitting eta-expanded channel factories `(fn [_] (chan-new 1))`. -/

namespace GneissCore.Concurrency

open HeapSpec Transfer

/-- Applying `chan-new` is expansive, so polymorphic bindings of an allocated
    channel cannot be typed under Core `HasType`. -/
theorem polymorphic_chan_new_rejected {T : TypeEnv} {G : GlobalEnv} {L : Locals}
    {vs : List Nat} {id : LocalId} {p : TyVarId} {ps : List TyVarId}
    {valTy resultTy : CoreType} {tyArgs : List CoreType} {cap body : CoreExpr} :
    ¬ HasType T G L vs
        (.letExpr id (p :: ps) valTy (.app (.prim "chan-new" tyArgs) cap) body)
        resultTy := by
  intro typed
  cases typed with
  | letExpr _ _ _ _ _ _ vr =>
    simp [valueRestricted, isNonExpansive, isCtorAppSpine] at vr

/-- Eta-expanding `chan-new` under a lambda yields a non-expansive factory. -/
theorem eta_expanded_chan_new_non_expansive (param : LocalId) (paramTy : CoreType)
    (tyArgs : List CoreType) (cap : CoreExpr) :
    isNonExpansive (.lam param paramTy (.app (.prim "chan-new" tyArgs) cap)) = true :=
  rfl

/-- The copied root resolves in the receiver. Every cycle based at that root
survives, the exact slab charge holds, and every object targets receiver slots.
`transfer_node` and `transfer_liveBytes` give the per-object byte refinements. -/
theorem transfer_sound (different : src.owner ≠ dst.owner)
    (source : LocalEdges src) (destination : LocalEdges dst)
    (wellFormed : HeapWF dst.heap) (accounted : Accounted dst.heap)
    (rootLive : src.nodes[root]? = some (some node)) :
    let result := transfer src dst root
    let addr := relocate dst (region src root) root
    HeapWF result.heap ∧ Accounted result.heap ∧
    (∃ clone, result.nodes[addr.slot]? = some (some clone) ∧
      clone.identity = node.identity ∧ clone.views.map BytesView.viewBytes =
        node.views.map BytesView.viewBytes ∧
      ∀ v ∈ clone.views, v.start = 0 ∧ v.len = v.backing.size) ∧
    (∀ steps, Walk src root steps root → Walk result addr.slot steps addr.slot) ∧
    (∀ n, some n ∈ result.nodes → ∀ r ∈ n.refs,
      r.owner ≠ src.owner ∧ ∃ target, result.nodes[r.slot]? = some (some target)) := by
  have reach : Reachable src root root := ⟨0, .nil⟩
  obtain ⟨clone, lookup, _, _, ident, _, _, contents, _, tight⟩ := transfer_node (dst := dst) reach rootLive
  exact ⟨transfer_wf wellFormed, transfer_accounted accounted, ⟨clone, lookup, ident, contents, tight⟩,
    fun _ walk => transfer_walk reach walk,
    fun _ present _ edge => transfer_disjoint different source destination present edge⟩

/-- After the atomic switch every task can resume at its old result type and
each queued value still has the channel's original element type. -/
theorem publication_preserves_tasks_and_messages (old : Live.WellTyped c)
    (sources : ∀ s ∈ c.snapshot.slots, s.Certified c.generation)
    (states : ∀ t ∈ c.snapshot.tasks, t.Certified c.generation)
    (verified : WellTypedGeneration next.types next) (clear : ¬ Live.Obstacle c next) :
    (∀ t ∈ c.snapshot.tasks, HasTypeState next.types next t.state t.result) ∧
    (∀ ch ∈ c.snapshot.channels, ∀ msg ∈ ch.state.buf,
      HasTypeVal next.types next.schemes [] msg.value ch.payload) := by
  have published := Live.concurrent_live_update_preservation old sources states verified clear
  exact ⟨fun _ ht => published.task_state _ ht, fun _ hc _ hm => published.buffered_message hc hm⟩

end GneissCore.Concurrency
