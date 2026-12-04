import GneissCore.ConcurrencyState
import GneissCore.ConcurrencyChannels

/-! Each quiescent task retains its private heap values and its complete CEK
state. All tasks and channels consult the same published generation. -/
namespace GneissCore.Concurrency.Live

/-- Erasure drops type annotations in pinned code. The retained source
certificate records a nominal footprint for that code and its captures. -/
structure Retained where
  value : RuntimeValue
  nominal : TypeId → Prop

structure Slot where
  retained : Retained
  ty : CoreType

def Slot.Typed (s : Slot) (g : GenTable) :=
  HasTypeVal g.types g.schemes [] s.retained.value s.ty

/-- This obligation is independent of any candidate generation. -/
structure Slot.Certified (s : Slot) (g : GenTable) : Prop where
  closed : NominallyClosed g.types s.retained.nominal
  source : FootprintedValue g.types g.schemes s.retained.nominal [] s.retained.value s.ty
  covers : ∀ id, RuntimeTypeRoots g.schemes s.retained.value s.ty id → s.retained.nominal id

structure Task where
  state : MachineState
  result : CoreType
  footprint : State.Support
  privateValues : List Slot

structure Task.Certified (task : Task) (g : GenTable) : Prop where
  closed : NominallyClosed g.types task.footprint.nominal
  resultType : TypesWithin task.footprint.nominal task.result
  state : State.Certificate g task.footprint task.state task.result

/-- A single closed payload type applies to every message in the queue,
including offers owned by parked senders in the rendezvous case. -/
structure TypedChannel where
  payload : CoreType
  state : ConcurrencyChannels.Channel Retained

def TypedChannel.messages (c : TypedChannel) : List Retained :=
  c.state.buf ++ c.state.senders.map Prod.snd

def TypedChannel.slots (c : TypedChannel) : List Slot :=
  c.messages.map fun v => ⟨v, c.payload⟩

structure Snapshot where
  userRoots : List Slot
  tasks : List Task
  channels : List TypedChannel

def Snapshot.slots (s : Snapshot) : List Slot :=
  s.userRoots ++ s.tasks.flatMap Task.privateValues ++ s.channels.flatMap TypedChannel.slots

structure Configuration where
  generation : GenTable
  snapshot : Snapshot

def Configuration.publish (c : Configuration) (next : GenTable) : Configuration :=
  { c with generation := next }

structure WellTyped (c : Configuration) : Prop where
  generation : WellTypedGeneration c.generation.types c.generation
  values : ∀ slot ∈ c.snapshot.slots, slot.Typed c.generation
  task_result : ∀ task ∈ c.snapshot.tasks, checkTy c.generation.types [] task.result = .ok ()
  task_state : ∀ task ∈ c.snapshot.tasks,
    HasTypeState c.generation.types c.generation task.state task.result
  channels : ∀ chan ∈ c.snapshot.channels,
    checkTy c.generation.types [] chan.payload = .ok () ∧ ConcurrencyChannels.Bounded chan.state

/-- Layouts used by a channel's declared element type remain live even when
the queue and the list of parked senders are both empty. -/
def UsesType (c : Configuration) (id : TypeId) : Prop :=
  (∃ slot ∈ c.snapshot.slots, slot.retained.nominal id) ∨
  (∃ task ∈ c.snapshot.tasks, task.footprint.nominal id) ∨
  (∃ chan ∈ c.snapshot.channels, TypeFootprint c.generation.types chan.payload.UsesType id)

def UsesDef (c : Configuration) (id : DefId) : Prop :=
  (∃ slot ∈ c.snapshot.slots, slot.retained.value.UsesDef id) ∨
  (∃ task ∈ c.snapshot.tasks, task.footprint.global id)

/-- An edit is blocked by a changed or removed reachable nominal layout or a
changed or removed global scheme used by retained code or data. -/
inductive Obstacle (c : Configuration) (next : GenTable) : Prop where
  | nominal {id : TypeId} : UsesType c id → typeDecl c.generation.types id ≠ typeDecl next.types id →
      Obstacle c next
  | global {id : DefId} : UsesDef c id → lookup id c.generation.schemes ≠ lookup id next.schemes →
      Obstacle c next

theorem concurrent_live_update_preservation (old : WellTyped c)
    (sources : ∀ slot ∈ c.snapshot.slots, slot.Certified c.generation)
    (states : ∀ task ∈ c.snapshot.tasks, task.Certified c.generation)
    (verified : WellTypedGeneration next.types next) (clear : ¬ Obstacle c next) :
    WellTyped (c.publish next) := by
  classical
  have nominal (id) (used : UsesType c id) :
      typeDecl c.generation.types id = typeDecl next.types id :=
    Classical.byContradiction fun changed => clear (.nominal used changed)
  have global (id) (used : UsesDef c id) :
      lookup id c.generation.schemes = lookup id next.schemes :=
    Classical.byContradiction fun changed => clear (.global used changed)
  refine ⟨verified, ?_, ?_, ?_, ?_⟩
  · intro slot hs
    have cert := sources slot hs
    apply live_update_preservation (old.values slot hs)
    refine ⟨slot.retained.nominal, cert.closed, cert.source, cert.covers, ?_, ?_⟩
    · exact fun id used => nominal id (.inl ⟨slot, hs, used⟩)
    · exact fun id used => global id (.inl ⟨slot, hs, used⟩)
  · intro task ht
    have same := checkTy_footprint_transport c.generation.types next.types [] task.result fun id used =>
      nominal id (.inr (.inl ⟨task, ht, (states task ht).resultType id used⟩))
    exact same.symm.trans (old.task_result task ht)
  · intro task ht
    have cert := states task ht
    exact cert.state.transport ⟨cert.closed,
      fun id used => nominal id (.inr (.inl ⟨task, ht, used⟩)),
      fun id used => global id (.inr ⟨task, ht, used⟩)⟩
  · intro chan hc
    obtain ⟨checked, bounded⟩ := old.channels chan hc
    have same := checkTy_footprint_transport c.generation.types next.types [] chan.payload
      fun id used => nominal id (.inr (.inr ⟨chan, hc, .root used⟩))
    exact ⟨same.symm.trans checked, bounded⟩

theorem WellTyped.buffered_message (ok : WellTyped c) (member : chan ∈ c.snapshot.channels)
    (queued : message ∈ chan.state.buf) :
    HasTypeVal c.generation.types c.generation.schemes [] message.value chan.payload := by
  apply ok.values ⟨message, chan.payload⟩
  apply List.mem_append_right
  exact List.mem_flatMap.mpr ⟨chan, member, List.mem_map.mpr
    ⟨message, List.mem_append_left _ queued, rfl⟩⟩

end GneissCore.Concurrency.Live
