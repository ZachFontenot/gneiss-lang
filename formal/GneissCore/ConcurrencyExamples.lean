import GneissCore.Concurrency

namespace GneissCore.Concurrency.Examples

def world : World where
  types := []
  globals := []
  scopes := 1
  path := fun _ => []
  unique := fun i j _ => Subsingleton.elim i j
  channels := 1
  element := fun _ => .prim .int
  capacity := fun _ => 1
  owner := fun _ => 0
  result := fun _ => .prim .int
  daemon := fun i => i == 1

def root : Scope world := ⟨0, by decide⟩
def pipe : Channel world := ⟨0, by decide⟩
def value : Val world (.prim .int) := ⟨.lit (.int 42), .lit⟩
def empty : Stack world := {}

def cleanup : Hook world := by
  have code : HasType [] [] [] [] (.lam 0 (.prim .unit) (.lit .unit))
      (.fun (.prim .unit) (.prim .unit)) :=
    .lam (inner := [(0, .mono (.prim .unit))]) (by simp [checkTy]) rfl .lit
  exact ⟨_, HasTypeVal.closure (captures := []) (by simp [LocalsClosed]) code
    (by simp [lookup]) (by simp [lookup])⟩

def start (hooks : List (Hook world)) : Machine world where
  phase := fun _ => .open
  hooks := fun _ => hooks
  next := 0
  fiber := fun _ => .ready empty
  buffer := fun _ => ⟨[], Nat.zero_le _, false⟩
  turns := 0
  live := []

private theorem initial (hs) : MachineWF (start hs) :=
  ⟨fun _ _ _ => Nat.le_refl _, by simp [start], by simp [start]⟩

def pair (hs) := spawn (spawn (start hs) empty) empty

private theorem leaf : ∀ t : Scope world, Under world root t → root ≠ t → False :=
  fun t _ ne => ne (world.unique root t rfl)

def sent := updateBuffer (pair []) pipe ⟨[value], by decide, false⟩
def received := edit (updateBuffer sent pipe ⟨[], by decide, false⟩) 1
  (.ready (push empty ⟨_, value⟩))
def produced := edit received 0 (.done (.ok value))
def consumed := edit produced 1 (.done (.ok value))
def finalState := close (cancel consumed root) root

theorem producer_consumer :
    Steps (start []) finalState ∧
    received.fiber 1 = .ready (push empty ⟨_, value⟩) ∧
    (finalState.buffer pipe).queue = [] ∧ finalState.phase root = .closed ∧
    (∀ i, i < finalState.next → Terminal (finalState.fiber i)) := by
  have trace : Steps (start []) finalState := by
    refine .next (n := spawn (start []) empty) (.fork rfl rfl) ?_
    refine .next (n := pair []) (.forkDaemon rfl rfl) ?_
    refine .next (n := sent) (.transfer (.chanSendBuffered (i := 0) (c := pipe)
      ⟨by decide, empty, rfl⟩ value rfl (by decide))) ?_
    refine .next (n := received) (.transfer (.chanRecvBuffered (i := 1) (c := pipe)
      (m := sent) (k := empty) (v := value) (tail := []) (by decide) rfl rfl (by decide))) ?_
    refine .next (n := produced) (.instruction (i := 0) (by decide)
      (.fiberFinishOk (k := empty) value)) ?_
    refine .next (n := consumed) (.instruction (i := 1) (by decide)
      (.fiberFinishOk (k := push empty ⟨_, value⟩) value)) ?_
    exact .next (.cancelSwitch root)
      (.next (.closeSwitch (s := root) rfl rfl (fun t h ne => (leaf t h ne).elim)) .refl)
  have wf := steps_preserves_wf (initial []) trace
  exact ⟨trace, rfl, rfl, rfl, fun i hi =>
    (close_switch_no_orphans wf (s := root) rfl).2 i hi ⟨[], rfl⟩⟩

def waiting := edit (pair [cleanup]) 1 (.blocked empty (.recv pipe))
def failed := trap waiting 0 "boom"
def released := {failed with hooks := put failed.hooks root []}
def drained := close released root

theorem trap_cleanup :
    Steps (start []) drained ∧
    waiting.fiber 1 = .blocked empty (.recv pipe) ∧
    failed.fiber 0 = .done (.error (.trapped "boom")) ∧
    failed.fiber 1 = .done (.error .cancelled) ∧ failed.hooks root = [cleanup] ∧
    drained.hooks root = [] ∧ drained.phase root = .closed ∧ MachineWF drained := by
  have trace : Steps (start []) drained := by
    have register : Step (start []) (start [cleanup]) := by
      have eq : put (start []).hooks root [cleanup] = (start [cleanup]).hooks := by
        funext t
        have same := world.unique root t rfl
        subst t
        rfl
      have step := Step.onRelease (m := start []) (s := root) rfl cleanup
      change Step (start []) {(start []) with hooks := put (start []).hooks root [cleanup]} at step
      rw [eq] at step
      exact step
    refine .next register ?_
    refine .next (n := spawn (start [cleanup]) empty) (.fork rfl rfl) ?_
    refine .next (n := pair [cleanup]) (.forkDaemon rfl rfl) ?_
    refine .next (n := waiting) (.instruction (i := 1) (by decide)
      (.chanBlockRecv (c := pipe) (k := empty) rfl rfl)) ?_
    refine .next (n := failed) (.fiberTrapBoundary (i := 0) ⟨by decide, empty, rfl⟩ "boom") ?_
    refine .next (n := released) (.runReleaseHook (s := root) (h := cleanup)
      (tail := []) rfl rfl (fun t h ne => (leaf t h ne).elim)) ?_
    exact .next (.closeSwitch (s := root) rfl rfl (fun t h ne => (leaf t h ne).elim)) .refl
  exact ⟨trace, rfl, rfl, rfl, rfl, rfl, rfl, steps_preserves_wf (initial _) trace⟩

theorem escaped_fork_rejected (daemon : Bool) :
    tryFork drained root daemon empty = (false, drained) := by
  have closed : drained.phase root = .closed := rfl
  simp [tryFork, closed]

def bytes := BytesView.ofArray #[7, 9]
def payload : Node := ⟨.bytes ⟨bytes.viewBytes⟩, [], some bytes, by
  intro b hb; cases hb; rfl⟩
def packet : Node := ⟨.vec [payload.value], [⟨0, 0⟩], none, by simp⟩
def source : Heap := ⟨0, [payload, packet]⟩
def target : Heap := ⟨1, [⟨.lit (.int 3), [], none, by simp⟩]⟩

theorem bytes_copy :
    LocalHeap (copyRegion source target) ∧
    HasTypeVal [] [] [] (relocate target payload).value (.prim .bytes) ∧
    (relocate target payload).view = some bytes ∧
    (relocate target packet).edges = [⟨1, 1⟩] := by
  have h := copy_pure_value_preserves_typing_and_disjoint_heap source target (by decide)
    (by simp [LocalHeap, source, payload, packet]) (by simp [LocalHeap, target])
    payload (by simp [source]) (T := []) (G := []) (ty := .prim .bytes) .bytes
  exact ⟨h.2.1, h.2.2.2.2.1, h.2.2.2.2.2, rfl⟩

end GneissCore.Concurrency.Examples
