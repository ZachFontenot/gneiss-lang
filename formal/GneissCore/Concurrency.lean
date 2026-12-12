import GneissCore.ValueTyping
import GneissCore.BytesView

namespace GneissCore.Concurrency

/- Static indices describe a finite scope/channel topology and the sequence
of allocation sites of a trace. Fiber slots at or past next are inaccessible.
Lexical paths give the forest its strict (length-decreasing) parent order. -/
structure World where
  types : TypeEnv
  globals : GlobalEnv
  scopes : Nat
  path : Fin scopes → List Nat
  unique : ∀ i j, path i = path j → i = j
  channels : Nat
  element : Fin channels → CoreType
  capacity : Fin channels → Nat
  owner : Nat → Fin scopes
  result : Nat → CoreType
  daemon : Nat → Bool

abbrev Scope (w : World) := Fin w.scopes
abbrev Channel (w : World) := Fin w.channels
abbrev Val (w : World) (t : CoreType) :=
  { v : RuntimeValue // HasTypeVal w.types w.globals [] v t }
abbrev Cell (w : World) := (t : CoreType) × Val w t
abbrev Hook (w : World) := Val w (.fun (.prim .unit) (.prim .unit))

variable {w : World}

def Under (w : World) (s t : Scope w) := w.path s <+: w.path t
instance (s t : Scope w) : Decidable (Under w s t) := by unfold Under; infer_instance

theorem forest_acyclic (s t : Scope w) (a : Under w s t) (b : Under w t s) :
    s = t := by
  obtain ⟨x, hx⟩ := a
  obtain ⟨y, hy⟩ := b
  have lx := congrArg List.length hx
  have ly := congrArg List.length hy
  simp only [List.length_append] at lx ly
  have empty : x = [] := List.length_eq_zero_iff.mp (by omega)
  exact w.unique s t (by simpa [empty] using hx)

inductive Phase where
  | open | cancelling | closed
  deriving DecidableEq

def rank : Phase → Nat
  | .open => 0
  | .cancelling => 1
  | .closed => 2

inductive FiberError where
  | trapped (msg : String)
  | cancelled

abbrev Answer (w : World) (i : Nat) := Except FiberError (Val w (w.result i))

inductive Wait (w : World) where
  | send (c : Channel w) (value : Val w (w.element c))
  | recv (c : Channel w)
  | await (target : Nat)

structure Stack (w : World) where
  operands : List (Cell w) := []
  locals : List (Cell w) := []
  frames : List (Cell w) := []

inductive State (w : World) (i : Nat) where
  | ready (k : Stack w)
  | blocked (k : Stack w) (ticket : Wait w)
  | done (out : Answer w i)

structure Buffer (w : World) (c : Channel w) where
  queue : List (Val w (w.element c))
  bounded : queue.length ≤ w.capacity c
  closed : Bool

structure Machine (w : World) where
  phase : Scope w → Phase
  hooks : Scope w → List (Hook w)
  next : Nat
  fiber : (i : Nat) → State w i
  buffer : (c : Channel w) → Buffer w c
  turns : Nat
  live : List (Cell w)

def Terminal {i} (f : State w i) := ∃ r, f = .done r

def Valid {i} (m : Machine w) (f : State w i) : Prop :=
  match f with
  | .done _ => True
  | .ready _ => m.phase (w.owner i) = .open
  | .blocked _ t => m.phase (w.owner i) = .open ∧
      match t with
      | .await j => j < m.next
      | _ => True

/- Buffer bounds, slot/owner/handle distinctions, typed roots, hook signatures,
and result and waiter payload types are intrinsic. Tickets live in the fiber
itself: replacing a blocked state removes its only registration. -/
structure MachineWF (m : Machine w) : Prop where
  ordered : ∀ s t, Under w s t → rank (m.phase s) ≤ rank (m.phase t)
  drained : ∀ s, m.phase s = .closed → m.hooks s = []
  valid : ∀ i, i < m.next → Valid m (m.fiber i)

def put {α : Type} [DecidableEq α] {β : α → Type} (f : (i : α) → β i)
    (i : α) (v : β i) (j : α) : β j :=
  if h : i = j then h ▸ v else f j

def edit (m : Machine w) (i : Nat) (f : State w i) : Machine w :=
  {m with fiber := put m.fiber i f}

def spawn (m : Machine w) (k : Stack w) : Machine w :=
  {edit m m.next (.ready k) with next := m.next + 1}

def tryFork (m : Machine w) (s : Scope w) (daemon : Bool) (k : Stack w) :=
  if m.phase s = .open ∧ w.owner m.next = s ∧ w.daemon m.next = daemon then
    (true, spawn m k)
  else (false, m)

def stop {i} : State w i → State w i
  | .done r => .done r
  | _ => .done (.error .cancelled)

def cancel (m : Machine w) (s : Scope w) : Machine w :=
  {m with
    phase := fun t => if Under w s t ∧ m.phase t = .open then .cancelling else m.phase t
    fiber := fun i => if Under w s (w.owner i) then stop (m.fiber i) else m.fiber i}

def trap (m : Machine w) (i : Nat) (msg : String) :=
  cancel (edit m i (.done (.error (.trapped msg)))) (w.owner i)

def close (m : Machine w) (s : Scope w) : Machine w :=
  {m with phase := put m.phase s .closed}

def updateBuffer (m : Machine w) (c : Channel w) (b : Buffer w c) : Machine w :=
  {m with buffer := put m.buffer c b}

def push (k : Stack w) (v : Cell w) := {k with operands := v :: k.operands}

/- A local instruction changes one allocated live slot. The await witness
binds the target's result type to the delivered cell; errors are control
tags, abstracted away on the operand stack. -/
inductive Local (m : Machine w) (i : Nat) : State w i → State w i → Prop where
  | chanBlockSend (v : Val w (w.element c)) (full : (m.buffer c).queue.length = w.capacity c)
      (opened : (m.buffer c).closed = false) : Local m i (.ready k) (.blocked k (.send c v))
  | chanBlockRecv (empty : (m.buffer c).queue = []) (opened : (m.buffer c).closed = false) :
      Local m i (.ready k) (.blocked k (.recv c))
  | awaitBlock (allocated : j < m.next) (pending : ¬ Terminal (m.fiber j)) :
      Local m i (.ready k) (.blocked k (.await j))
  | awaitDone (allocated : j < m.next) (result : m.fiber j = .done r) :
      Local m i (.ready k) (.ready (match r with
        | .ok v => push k ⟨_, v⟩
        | .error _ => k))
  | wakeAwait (finished : Terminal (m.fiber j)) :
      Local m i (.blocked k (.await j)) (.ready k)
  | fiberFinishOk (v : Val w (w.result i)) : Local m i (.ready k) (.done (.ok v))
  | fiberCancel (live : ¬ Terminal f) : Local m i f (.done (.error .cancelled))
  | wakeClosed (closed : (m.buffer c).closed = true) :
      Local m i (.blocked k (.send c v)) (.ready k)
  | wakeEOF (closed : (m.buffer c).closed = true) (empty : (m.buffer c).queue = []) :
      Local m i (.blocked k (.recv c)) (.ready k)

def Running (m : Machine w) (i : Nat) := i < m.next ∧ ∃ k, m.fiber i = .ready k

inductive Transfer (m : Machine w) : Machine w → Prop where
  | chanSendBuffered (run : Running m i) (v : Val w (w.element c))
      (opened : (m.buffer c).closed = false)
      (space : ((m.buffer c).queue ++ [v]).length ≤ w.capacity c) :
      Transfer m (updateBuffer m c ⟨(m.buffer c).queue ++ [v], space, false⟩)
  | chanRecvBuffered (allocated : i < m.next) (run : m.fiber i = .ready k)
      (head : (m.buffer c).queue = v :: tail) (bound : tail.length ≤ w.capacity c) :
      Transfer m (edit (updateBuffer m c ⟨tail, bound, (m.buffer c).closed⟩)
        i (.ready (push k ⟨_, v⟩)))
  | chanSendRendezvous (run : Running m i) (allocated : j < m.next)
      (waiting : m.fiber j = .blocked k (.recv c)) (opened : (m.buffer c).closed = false)
      (v : Val w (w.element c)) :
      Transfer m (edit m j (.ready (push k ⟨_, v⟩)))
  | takeSender (hi : i < m.next) (run : m.fiber i = .ready k) (hj : j < m.next)
      (waiting : m.fiber j = .blocked other (.send c v)) (opened : (m.buffer c).closed = false)
      (empty : (m.buffer c).queue = []) :
      Transfer m (edit (edit m j (.ready other)) i (.ready (push k ⟨_, v⟩)))

inductive Step (m : Machine w) : Machine w → Prop where
  | fork (opened : m.phase (w.owner m.next) = .open) (normal : w.daemon m.next = false) :
      Step m (spawn m k)
  | forkDaemon (opened : m.phase (w.owner m.next) = .open) (daemon : w.daemon m.next = true) :
      Step m (spawn m k)
  | yield (run : Running m i) : Step m {m with turns := m.turns + 1}
  | fuelPreempt (run : Running m i) : Step m {m with turns := m.turns + 1}
  | instruction (allocated : i < m.next) (op : Local m i (m.fiber i) f) : Step m (edit m i f)
  | transfer (op : Transfer m n) : Step m n
  | selectReady (winner : Transfer m n) : Step m n
  | chanClose (c : Channel w) : Step m (updateBuffer m c {m.buffer c with closed := true})
  | fiberTrapBoundary (run : Running m i) (msg : String) : Step m (trap m i msg)
  | cancelSwitch (s : Scope w) : Step m (cancel m s)
  | onRelease (phase : m.phase s = .open) (h : Hook w) :
      Step m {m with hooks := put m.hooks s (h :: m.hooks s)}
  | runReleaseHook (phase : m.phase s = .cancelling) (pop : m.hooks s = h :: tail)
      (children : ∀ t, Under w s t → s ≠ t → m.phase t = .closed) :
      Step m {m with hooks := put m.hooks s tail}
  | closeSwitch (phase : m.phase s = .cancelling) (empty : m.hooks s = [])
      (children : ∀ t, Under w s t → s ≠ t → m.phase t = .closed) :
      Step m (close m s)

inductive Steps : Machine w → Machine w → Prop where
  | refl : Steps m m
  | next : Step m n → Steps n p → Steps m p

variable {m n : Machine w}

private theorem valid_move {i} {f : State w i} (v : Valid m f)
    (phase : n.phase (w.owner i) = m.phase (w.owner i)) (inc : m.next ≤ n.next) :
    Valid n f := by
  cases f with
  | blocked k t =>
    cases t <;> simp [Valid, phase] at v ⊢
    · exact v
    · exact v
    · exact ⟨v.1, Nat.lt_of_lt_of_le v.2 inc⟩
  | ready _ => exact phase.trans v
  | done _ => trivial

/- Preservation and temporal facts travel together, including across
composite transitions (trap followed by subtree cancellation). -/
structure Safe (m n : Machine w) : Prop where
  wf : MachineWF n
  allocated : m.next ≤ n.next
  monotonePhase : ∀ s, rank (m.phase s) ≤ rank (n.phase s)
  stable : ∀ i, i < m.next → ∀ r, m.fiber i = .done r → n.fiber i = .done r

private theorem Safe.trans {p : Machine w} (a : Safe m n) (b : Safe n p) : Safe m p :=
  ⟨b.wf, Nat.le_trans a.allocated b.allocated,
   fun s => Nat.le_trans (a.monotonePhase s) (b.monotonePhase s),
   fun i hi r h => b.stable i (Nat.lt_of_lt_of_le hi a.allocated) r (a.stable i hi r h)⟩

private theorem unchanged (wf : MachineWF m) (ph : n.phase = m.phase)
    (fs : n.fiber = m.fiber) (ids : n.next = m.next)
    (hooks : ∀ s, m.phase s = .closed → n.hooks s = []) : Safe m n := by
  refine ⟨⟨by rw [ph]; exact wf.ordered, by rw [ph]; exact hooks, ?_⟩,
    by omega, by simp [ph], by simp [fs]⟩
  intro i hi
  rw [fs]
  exact valid_move (wf.valid i (ids ▸ hi)) (by rw [ph]) (by omega)

private theorem edit_safe (wf : MachineWF m) {i} {f : State w i}
    (live : ¬ Terminal (m.fiber i)) (valid : Valid m f) : Safe m (edit m i f) := by
  refine ⟨⟨wf.ordered, wf.drained, ?_⟩, Nat.le_refl _, fun _ => Nat.le_refl _, ?_⟩
  · intro j hj
    apply valid_move (m := m) _ rfl (Nat.le_refl _)
    by_cases e : i = j
    · subst j; simpa [edit, put] using valid
    · simpa [edit, put, e] using wf.valid j hj
  · intro j _ r h
    by_cases e : i = j
    · subst j; exact False.elim (live ⟨_, h⟩)
    · simp [edit, put, e, h]

private theorem spawn_safe (wf : MachineWF m) (opened : m.phase (w.owner m.next) = .open)
    (k : Stack w) : Safe m (spawn m k) := by
  refine ⟨⟨wf.ordered, wf.drained, ?_⟩, Nat.le_succ _, fun _ => Nat.le_refl _, ?_⟩
  · intro j hj
    refine valid_move (m := m) ?_ rfl (Nat.le_succ _)
    change j < m.next + 1 at hj
    by_cases e : m.next = j
    · subst j; simp [spawn, edit, put, Valid, opened]
    · simpa [spawn, edit, put, e] using wf.valid j (by omega)
  · intro j hj r h
    have ne : m.next ≠ j := by omega
    simp [spawn, edit, put, ne, h]

private theorem cancel_safe (wf : MachineWF m) (s : Scope w) : Safe m (cancel m s) := by
  refine ⟨⟨?_, ?_, ?_⟩, Nat.le_refl _, ?_, ?_⟩
  · intro a b ab
    have order := wf.ordered a b ab
    have sub : Under w s a → Under w s b := fun h => List.IsPrefix.trans h ab
    simp only [cancel]
    split <;> split <;> first | exact order | skip
    all_goals cases ha : m.phase a <;> cases hb : m.phase b <;>
      simp_all [rank]
  · intro t h
    apply wf.drained
    simp only [cancel] at h
    split at h <;> simp_all
  · intro i hi
    simp only [cancel]
    split
    · cases m.fiber i <;> simp [stop, Valid]
    · refine valid_move (wf.valid i hi) ?_ (Nat.le_refl _)
      simp_all [cancel]
  · intro t
    simp only [cancel]
    split
    · rename_i h; simp [h.2, rank]
    · exact Nat.le_refl _
  · intro i _ r h
    simp [cancel, h, stop]

private theorem local_safe {i} {a b : State w i} (v : Valid m a) (op : Local m i a b) :
    ¬ Terminal a ∧ Valid m b := by
  cases op <;> simp_all [Terminal, Valid]

private theorem buffer_safe (wf : MachineWF m) (c : Channel w) (b : Buffer w c) :
    Safe m (updateBuffer m c b) :=
  unchanged wf rfl rfl rfl wf.drained

private theorem transfer_safe (wf : MachineWF m) (op : Transfer m n) : Safe m n := by
  cases op with
  | chanSendBuffered => exact buffer_safe wf _ _
  | chanRecvBuffered hi run head bound =>
    have v := wf.valid _ hi
    rw [run] at v
    refine (buffer_safe wf _ _).trans (edit_safe (buffer_safe wf _ _).wf ?_ v)
    simp [updateBuffer, run, Terminal]
  | chanSendRendezvous _ hj waiting _ _ =>
    have v := wf.valid _ hj
    rw [waiting] at v
    exact edit_safe wf (by simp [waiting, Terminal]) v.1
  | @takeSender i k j other c v hi run hj waiting _ _ =>
    have a := wf.valid j hj
    rw [waiting] at a
    have b := edit_safe wf (i := j) (f := .ready other) (by simp [waiting, Terminal]) a.1
    have ne : j ≠ i := by intro e; subst j; simp [run] at waiting
    have valid := wf.valid i hi
    rw [run] at valid
    exact b.trans (edit_safe b.wf (by simp [edit, put, ne, run, Terminal]) valid)

private theorem close_safe (wf : MachineWF m) {s : Scope w}
    (phase : m.phase s = .cancelling) (empty : m.hooks s = [])
    (children : ∀ t, Under w s t → s ≠ t → m.phase t = .closed) :
    Safe m (close m s) := by
  refine ⟨⟨?_, ?_, ?_⟩, Nat.le_refl _, ?_, fun _ _ _ h => h⟩
  · intro a b ab
    by_cases e : s = b
    · subst b
      simp [close, put]
      exact (show ∀ p, rank p ≤ rank .closed by intro p; cases p <;> decide) _
    by_cases d : s = a
    · subst a; simp [close, put, e, children b ab e]
    simpa [close, put, d, e] using wf.ordered a b ab
  · intro t ht
    by_cases e : s = t
    · subst t; exact empty
    exact wf.drained t (by simpa [close, put, e] using ht)
  · intro i hi
    have v := wf.valid i hi
    by_cases e : s = w.owner i
    · rw [e] at phase
      cases h : m.fiber i <;> simp [close, h, Valid, phase] at v ⊢
    · exact valid_move v (by simp [close, put, e]) (Nat.le_refl _)
  · intro t
    by_cases e : s = t
    · subst t; simp [close, put, phase, rank]
    simp [close, put, e]

private theorem step_safe (wf : MachineWF m) (step : Step m n) : Safe m n := by
  cases step with
  | fork opened _ | forkDaemon opened _ => exact spawn_safe wf opened _
  | yield | fuelPreempt => exact unchanged wf rfl rfl rfl wf.drained
  | instruction hi op =>
    have h := local_safe (wf.valid _ hi) op
    exact edit_safe wf h.1 h.2
  | transfer op | selectReady op => exact transfer_safe wf op
  | chanClose => exact buffer_safe wf _ _
  | @fiberTrapBoundary i run msg =>
    obtain ⟨_, k, hk⟩ := run
    have a := edit_safe wf (i := i) (f := .done (.error (.trapped msg)))
      (by simp [Terminal, hk]) (by trivial)
    exact a.trans (cancel_safe a.wf _)
  | cancelSwitch => exact cancel_safe wf _
  | onRelease phase _ | runReleaseHook phase _ _ =>
    refine unchanged wf rfl rfl rfl ?_
    intro t ht
    simp only [put]
    split
    · subst t; simp_all
    · exact wf.drained t ht
  | closeSwitch phase empty children => exact close_safe wf phase empty children

private theorem steps_safe (wf : MachineWF m) (steps : Steps m n) : Safe m n := by
  induction steps with
  | refl => exact unchanged wf rfl rfl rfl wf.drained
  | next h _ ih =>
    have a := step_safe wf h
    exact a.trans (ih a.wf)

theorem step_preserves_wf (wf : MachineWF m) (step : Step m n) : MachineWF n :=
  (step_safe wf step).wf

theorem steps_preserves_wf (wf : MachineWF m) (steps : Steps m n) : MachineWF n :=
  (steps_safe wf steps).wf

theorem allocation_monotone (wf : MachineWF m) (steps : Steps m n) : m.next ≤ n.next :=
  (steps_safe wf steps).allocated

theorem cancel_monotone (wf : MachineWF m) (steps : Steps m n) (s : Scope w) :
    rank (m.phase s) ≤ rank (n.phase s) := (steps_safe wf steps).monotonePhase s

theorem done_fiber_irreversible (wf : MachineWF m) (steps : Steps m n)
    (hi : i < m.next) (done : m.fiber i = .done r) : n.fiber i = .done r :=
  (steps_safe wf steps).stable i hi r done

theorem closed_switch_cannot_fork (wf : MachineWF m) (inactive : m.phase s ≠ .open)
    (d : Bool) (k : Stack w) :
    tryFork m s d k = (false, m) ∧ MachineWF (tryFork m s d k).2 := by
  simp [tryFork, inactive, wf]

theorem open_switch_fork_step (m : Machine w) (opened : m.phase (w.owner m.next) = .open)
    (k : Stack w) :
    tryFork m (w.owner m.next) (w.daemon m.next) k = (true, spawn m k) ∧
    Step m (spawn m k) ∧ (spawn m k).fiber m.next = .ready k := by
  refine ⟨by simp [tryFork, opened], ?_, by simp [spawn, edit, put]⟩
  cases d : w.daemon m.next with
  | false => exact .fork opened d
  | true => exact .forkDaemon opened d

theorem cancel_propagates_to_subtree (m : Machine w) (sub : Under w s t)
    (opened : m.phase t = .open) : (cancel m s).phase t = .cancelling := by
  simp [cancel, sub, opened]

theorem root_cancel_terminates_blocked_waiters (m : Machine w) (sub : Under w s (w.owner i))
    (wait : m.fiber i = .blocked k ticket) :
    (cancel m s).fiber i = .done (.error .cancelled) := by
  simp [cancel, sub, wait, stop]

theorem close_switch_no_orphans (wf : MachineWF m) (closed : m.phase s = .closed) :
    (∀ t, Under w s t → m.phase t = .closed ∧ m.hooks t = []) ∧
    (∀ i, i < m.next → Under w s (w.owner i) → Terminal (m.fiber i)) := by
  have allClosed : ∀ t, Under w s t → m.phase t = .closed := by
    intro t sub
    have h := wf.ordered s t sub
    cases e : m.phase t <;> simp [closed, e, rank] at h ⊢
  refine ⟨fun t h => ⟨allClosed t h, wf.drained t (allClosed t h)⟩, ?_⟩
  intro i hi sub
  have valid := wf.valid i hi
  cases e : m.fiber i <;> simp [Terminal, e, Valid, allClosed _ sub] at valid ⊢

theorem trap_isolated_to_switch (wf : MachineWF m) (run : Running m i) (msg : String) :
    MachineWF (trap m i msg) ∧ (trap m i msg).fiber i = .done (.error (.trapped msg)) ∧
    (trap m i msg).live = m.live ∧ (trap m i msg).buffer = m.buffer ∧
    (∀ j, j ≠ i → (trap m i msg).fiber j =
      if Under w (w.owner i) (w.owner j) then stop (m.fiber j) else m.fiber j) ∧
    (trap m i msg).phase = (cancel m (w.owner i)).phase := by
  refine ⟨step_preserves_wf wf (.fiberTrapBoundary run msg), ?_, rfl, rfl, ?_, rfl⟩
  · simp [trap, cancel, edit, put, stop]
  · intro j ne
    simp [trap, cancel, edit, put, Ne.symm ne]

def Stack.values (k : Stack w) := k.operands ++ k.locals ++ k.frames

def fiberRoots {i} : State w i → List (Cell w)
  | .ready k => k.values
  | .blocked k (.send _ v) => ⟨_, v⟩ :: k.values
  | .blocked k _ => k.values
  | .done (.ok v) => [⟨_, v⟩]
  | .done (.error _) => []

def roots (m : Machine w) : List (Cell w) :=
  m.live ++ ((List.range m.next).flatMap fun i => fiberRoots (m.fiber i)) ++
    ((List.finRange w.channels).flatMap fun c => (m.buffer c).queue.map fun v => ⟨_, v⟩) ++
    ((List.finRange w.scopes).flatMap fun s => (m.hooks s).map fun h => ⟨_, h⟩)

theorem live_fiber_values_reachable (m : Machine w) (hi : i < m.next) (v : Cell w)
    (held : (∃ k, (m.fiber i = .ready k ∨ ∃ t, m.fiber i = .blocked k t) ∧
      (v ∈ k.operands ∨ v ∈ k.locals ∨ v ∈ k.frames)) ∨
      (∃ r, m.fiber i = .done (.ok r) ∧ v = ⟨_, r⟩) ∨
      (∃ k c x, m.fiber i = .blocked k (.send c x) ∧ v = ⟨_, x⟩)) :
    v ∈ roots m := by
  apply List.mem_append_left
  apply List.mem_append_left
  apply List.mem_append_right
  refine List.mem_flatMap.mpr ⟨i, List.mem_range.mpr hi, ?_⟩
  rcases held with ⟨k, h | ⟨t,h⟩, hv⟩ | ⟨r,h,rfl⟩ | ⟨k,c,x,h,rfl⟩
  · simpa [fiberRoots, h, Stack.values, or_assoc] using hv
  · cases t <;> simp [fiberRoots, h, Stack.values, hv]
  · simp [fiberRoots, h]
  · simp [fiberRoots, h]

theorem channel_values_reachable (m : Machine w) (c : Channel w) {v : Val w (w.element c)}
    (hv : v ∈ (m.buffer c).queue) : (⟨_, v⟩ : Cell w) ∈ roots m := by
  apply List.mem_append_left
  apply List.mem_append_right
  exact List.mem_flatMap.mpr ⟨c, by simp, List.mem_map.mpr ⟨v, hv, rfl⟩⟩

theorem hook_values_reachable (m : Machine w) (s : Scope w)
    (hh : h ∈ m.hooks s) : (⟨_, h⟩ : Cell w) ∈ roots m := by
  apply List.mem_append_right
  exact List.mem_flatMap.mpr ⟨s, by simp, List.mem_map.mpr ⟨h, hh, rfl⟩⟩

/- A transfer region is a closed graph, including sharing and cycles.
The semantic payload is the erased Core denotation; edges refer to slots
in the physical representation. Bytes retain their original view. -/
structure Pointer where
  worker : Nat
  slot : Nat

structure Node where
  value : RuntimeValue
  edges : List Pointer
  view : Option BytesView
  consistent : ∀ b, view = some b → value = .bytes ⟨b.viewBytes⟩

structure Heap where
  worker : Nat
  nodes : List Node

def LocalHeap (h : Heap) :=
  ∀ n ∈ h.nodes, ∀ p ∈ n.edges, p.worker = h.worker ∧ p.slot < h.nodes.length

def relocate (dst : Heap) (n : Node) : Node :=
  {n with edges := n.edges.map fun p => ⟨dst.worker, dst.nodes.length + p.slot⟩}

def copyRegion (src dst : Heap) : Heap :=
  {dst with nodes := dst.nodes ++ src.nodes.map (relocate dst)}

theorem relocated_slot (src dst : Heap) (i : Nat) (h : i < src.nodes.length) :
    (copyRegion src dst).nodes[dst.nodes.length + i]? = some (relocate dst src.nodes[i]) := by
  simp [copyRegion, List.getElem?_append_right, h]

inductive Input where
  | pureRegion (h : Heap)
  | localSwitch (owner id : Nat)

def copy (dst : Heap) : Input → Option Heap
  | .pureRegion src => some (copyRegion src dst)
  | .localSwitch .. => none

theorem copy_rejects_local_switch (dst : Heap) (owner id : Nat) :
    copy dst (.localSwitch owner id) = none := rfl

theorem copy_pure_value_preserves_typing_and_disjoint_heap
    (src dst : Heap) (distinct : src.worker ≠ dst.worker)
    (hs : LocalHeap src) (hd : LocalHeap dst) (root : Node) (mem : root ∈ src.nodes)
    (typed : HasTypeVal T G [] root.value ty) :
    let out := copyRegion src dst
    copy dst (.pureRegion src) = some out ∧ LocalHeap out ∧
    (∀ n ∈ out.nodes, ∀ p ∈ n.edges, p.worker ≠ src.worker) ∧
    relocate dst root ∈ out.nodes ∧ HasTypeVal T G [] (relocate dst root).value ty ∧
    (relocate dst root).view = root.view := by
  have isolated : LocalHeap (copyRegion src dst) := by
    intro n hn p hp
    rcases List.mem_append.mp hn with old | new
    · have h := hd n old p hp
      exact ⟨h.1, by simp [copyRegion]; omega⟩
    · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp new
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
      exact ⟨rfl, by simpa [copyRegion] using (hs x hx q hq).2⟩
  exact ⟨rfl, isolated, fun n hn p hp => (isolated n hn p hp).1 ▸ Ne.symm distinct,
    List.mem_append_right _ (List.mem_map.mpr ⟨root, mem, rfl⟩), typed, rfl⟩

end GneissCore.Concurrency
