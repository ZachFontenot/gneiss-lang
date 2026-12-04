import Std

namespace GneissCore.ConcurrencyChannels

/-- Rendezvous offers are retained in the snapshot. A direct handoff completes
    both peers atomically. Scheduling a retry of a blocked buffered operation
    is external to the FIFO machine. -/
structure Channel (α : Type) where
  cap : Nat
  buf : List α := []
  closed : Bool := false
  receivers : List Nat := []
  senders : List (Nat × α) := []

def Bounded (c : Channel α) : Prop := c.buf.length ≤ c.cap

inductive Op (α : Type) where
  | send (value : α)
  | recv
  | close

inductive Reply (α : Type) where
  | sent (accepted : Bool)
  | received (value : Option α)
  | closed

/-- The matching blocked peer to resume, and the value delivered to a receiver.
    A close wakes all parked peers with their closed-channel results. -/
inductive Wake (α : Type) where
  | sender (id : Nat)
  | receiver (id : Nat) (value : α)
  | closeAll (receivers senders : List Nat)

structure Change (α : Type) where
  channel : Channel α
  reply : Reply α
  wake : Option (Wake α) := none

def close (c : Channel α) : Channel α :=
  { c with closed := true, senders := [], receivers := [] }

/-- `none` means that this operation would block. Buffered receives always
    take the head. Rendezvous directly completes both operations without using
    a buffer slot. -/
def poll (c : Channel α) : Op α → Option (Change α)
  | .send value =>
    if c.closed then some ⟨c, .sent false, none⟩
    else if c.buf.length < c.cap then
      some ⟨{ c with buf := c.buf ++ [value] }, .sent true, none⟩
    else match c.cap, c.receivers with
      | 0, peer :: rest =>
        some ⟨{ c with receivers := rest }, .sent true, some (.receiver peer value)⟩
      | _, _ => none
  | .recv =>
    match c.buf with
    | value :: rest => some ⟨{ c with buf := rest }, .received (some value), none⟩
    | [] =>
      if c.closed then some ⟨c, .received none, none⟩
      else match c.cap, c.senders with
        | 0, (peer, value) :: rest =>
          some ⟨{ c with senders := rest }, .received (some value), some (.sender peer)⟩
        | _, _ => none
  | .close => some ⟨close c, .closed, some (.closeAll c.receivers (c.senders.map Prod.fst))⟩

theorem close_idempotent (c : Channel α) : close (close c) = close c := rfl

theorem closed_send (h : c.closed = true) (v : α) :
    poll c (.send v) = some ⟨c, .sent false, none⟩ := by simp [poll, h]

theorem drained_recv (h : c.closed = true) (empty : c.buf = []) :
    poll c .recv = some ⟨c, .received none, none⟩ := by simp [poll, empty, h]

theorem rendezvous_send (openChannel : c.closed = false) (zero : c.cap = 0)
    (waiting : c.receivers = peer :: rest) (v : α) :
    poll c (.send v) =
      some ⟨{ c with receivers := rest }, .sent true, some (.receiver peer v)⟩ := by
  simp [poll, openChannel, zero, waiting]

theorem rendezvous_recv (openChannel : c.closed = false) (zero : c.cap = 0)
    (bound : Bounded c) (waiting : c.senders = (peer, v) :: rest) :
    poll c .recv =
      some ⟨{ c with senders := rest }, .received (some v), some (.sender peer)⟩ := by
  have empty : c.buf = [] := List.length_eq_zero_iff.mp (by simpa [Bounded, zero] using bound)
  simp [poll, openChannel, zero, empty, waiting]

theorem poll_bounded (bound : Bounded c) (step : poll c op = some next) :
    Bounded next.channel := by
  cases op with
  | close => cases step; exact bound
  | send v =>
    simp only [poll] at step
    split at step
    · cases step; exact bound
    · split at step
      · cases step; simp [Bounded]; omega
      · split at step <;> cases step
        exact bound
  | recv =>
    simp only [poll] at step
    split at step
    · rename_i v rest h
      cases step
      simp [Bounded, h] at bound
      exact Nat.le_trans (Nat.le_succ _) bound
    · split at step
      · cases step; exact bound
      · split at step <;> cases step
        exact bound

/-- All values retained in a buffer or in a parked sender's offer satisfy P.
    A send introduces exactly its argument. Receive and close only remove
    retained values. This invariant is independent of the element type. -/
def Channel.ContainsOnly (c : Channel α) (P : α → Prop) : Prop :=
  (∀ v ∈ c.buf, P v) ∧ (∀ entry ∈ c.senders, P entry.2)

theorem poll_containsOnly {α : Type} {c : Channel α} {op : Op α} {change : Change α}
    {P : α → Prop} (prior : c.ContainsOnly P)
    (input : ∀ v, op = .send v → P v) (ok : poll c op = some change) :
    change.channel.ContainsOnly P := by
  obtain ⟨buf, offers⟩ := prior
  cases op with
  | close =>
    cases ok
    exact ⟨buf, by simp [close]⟩
  | send v =>
    simp only [poll] at ok
    split at ok
    · cases ok; exact ⟨buf, offers⟩
    · split at ok
      · cases ok
        refine ⟨fun w hw => ?_, offers⟩
        rcases List.mem_append.mp hw with old | last
        · exact buf w old
        · exact List.mem_singleton.mp last ▸ input v rfl
      · split at ok <;> cases ok
        exact ⟨buf, offers⟩
  | recv =>
    simp only [poll] at ok
    split at ok
    · rename_i head tail items
      cases ok
      exact ⟨fun v hv => buf v (items ▸ List.mem_cons_of_mem head hv), offers⟩
    · split at ok
      · cases ok; exact ⟨buf, offers⟩
      · split at ok <;> cases ok
        rename_i peer v tail _ senders
        exact ⟨buf, fun e he => offers e (senders ▸ List.mem_cons_of_mem (peer, v) he)⟩

/-- Read the successful send and receive values from the initiating operation's
    reply and its peer wakeup. Each rendezvous records both halves. -/
def sent : Op α → Change α → List α
  | .send v, ⟨_, .sent true, _⟩ => [v]
  | .recv, ⟨_, .received (some v), some (.sender _)⟩ => [v]
  | _, _ => []

def delivered : Change α → List α
  | ⟨_, .received (some v), _⟩ => [v]
  | ⟨_, .sent true, some (.receiver _ v)⟩ => [v]
  | _ => []

private theorem poll_fifo (bound : Bounded c) (step : poll c op = some next) :
    c.buf ++ sent op next = delivered next ++ next.channel.buf := by
  cases op with
  | close => cases step; simp [sent, delivered, close]
  | send v =>
    simp only [poll] at step
    split at step
    · cases step; simp [sent, delivered]
    · split at step
      · cases step; rfl
      · split at step <;> cases step
        have empty : c.buf = [] := List.length_eq_zero_iff.mp (by
          unfold Bounded at bound
          omega)
        simp [sent, delivered, empty]
  | recv =>
    simp only [poll] at step
    split at step
    · rename_i v rest h
      cases step; simp [sent, delivered, h]
    · rename_i empty
      split at step
      · cases step; simp [sent, delivered]
      · split at step <;> cases step
        simp [sent, delivered, empty]

/-- Observable histories concatenate the messages accepted and delivered by
    actual steps. A blocked poll records no event and makes no change. -/
inductive Trace : Channel α → List α → List α → Channel α → Prop where
  | idle (c) : Trace c [] [] c
  | step (ok : poll c op = some next) (rest : Trace next.channel sends receives final) :
      Trace c (sent op next ++ sends) (delivered next ++ receives) final

theorem trace_fifo (steps : Trace c sends receives final) (bound : Bounded c) :
    c.buf ++ sends = receives ++ final.buf ∧ Bounded final := by
  induction steps with
  | idle => simp [bound]
  | step ok _ ih =>
    obtain ⟨fifo, bounded⟩ := ih (poll_bounded bound ok)
    exact ⟨by rw [← List.append_assoc, poll_fifo bound ok, List.append_assoc, fifo,
                  List.append_assoc], bounded⟩

/-- The exact sequence of replies to successive nonblocking receives. -/
inductive Reads : Channel α → List (Option α) → Channel α → Prop where
  | done (c) : Reads c [] c
  | next (ok : poll c .recv = some ⟨d, .received value, none⟩) (rest : Reads d vs final) :
      Reads c (value :: vs) final

theorem close_drains_fifo (c : Channel α) :
    Reads (close c) (c.buf.map some ++ [none]) { close c with buf := [] } := by
  cases c with
  | mk cap buf closed receivers senders =>
    induction buf with
    | nil => exact .next rfl (.done _)
    | cons v vs ih => exact .next rfl ih

/-- A channel ID fixes its payload type. Arms on channels of different types
    can compete as long as their handlers produce the same result type. -/
abbrev Store (Elem : Nat → Type) := (i : Nat) → Channel (Elem i)

inductive Arm (Elem : Nat → Type) (Result : Type) where
  | send (i : Nat) (value : Elem i) (handle : Bool → Result)
  | recv (i : Nat) (handle : Option (Elem i) → Result)
  | afterTimer (deadline : Nat) (handle : Unit → Result)

def Arm.target : Arm Elem Result → Option Nat
  | .send i _ _ | .recv i _ => some i
  | .afterTimer _ _ => none

structure Choice (Elem : Nat → Type) (Result : Type) where
  store : Store Elem
  value : Result
  wake : Option ((i : Nat) × Wake (Elem i))

def pollAt (store : Store Elem) (i : Nat) (op : Op (Elem i))
    (handle : Reply (Elem i) → Option Result) : Option (Choice Elem Result) := do
  let next ← poll (store i) op
  let result ← handle next.reply
  return ⟨fun j => if eq : i = j then eq ▸ next.channel else store j, result,
          next.wake.map fun w => ⟨i, w⟩⟩

def pollArm (now : Nat) (store : Store Elem) : Arm Elem Result → Option (Choice Elem Result)
  | .send i v handle => pollAt store i (.send v) fun
    | .sent accepted => some (handle accepted)
    | _ => none
  | .recv i handle => pollAt store i .recv fun
    | .received value => some (handle value)
    | _ => none
  | .afterTimer deadline handle =>
    if deadline ≤ now then some ⟨store, handle (), none⟩ else none

private theorem pollAt_safe (bound : ∀ j, Bounded (store j))
    (ok : pollAt store i op handle = some result) :
    (∀ j, Bounded (result.store j)) ∧ (∀ j, i ≠ j → result.store j = store j) := by
  cases h : poll (store i) op with
  | none => simp [pollAt, h] at ok
  | some next =>
    cases hh : handle next.reply with
    | none => simp [pollAt, h, hh] at ok
    | some r =>
      simp [pollAt, h, hh] at ok
      subst result
      constructor
      · intro j
        by_cases e : i = j
        · subst j; simpa using poll_bounded (bound i) h
        · simp [e, bound j]
      · intro j e; simp [e]

private theorem pollArm_safe (bound : ∀ j, Bounded (store j))
    (ok : pollArm now store arm = some result) :
    (∀ j, Bounded (result.store j)) ∧
      (∀ j, arm.target ≠ some j → result.store j = store j) := by
  cases arm with
  | send i v handle | recv i handle =>
    simp only [pollArm] at ok
    obtain ⟨bounded, untouched⟩ := pollAt_safe bound ok
    exact ⟨bounded, fun j other => untouched j (fun e => other (by simp [e, Arm.target]))⟩
  | afterTimer d handle =>
    simp only [pollArm] at ok
    split at ok <;> cases ok
    exact ⟨bound, fun _ _ => rfl⟩

/-- The scheduler supplies the arms in its tie-breaking order. Probes of
    blocked arms read the same snapshot. The first successful probe returns
    immediately with the winning occurrence and the resulting store. -/
def selectOne (now : Nat) (store : Store Elem) :
    List (Arm Elem Result) → Option (Nat × Choice Elem Result)
  | [] => none
  | arm :: rest =>
    match pollArm now store arm with
    | some result => some (0, result)
    | none => (selectOne now store rest).map fun (i, result) => (i + 1, result)

theorem select_none_iff :
    selectOne now store arms = none ↔ ∀ arm ∈ arms, pollArm now store arm = none := by
  induction arms with
  | nil => simp [selectOne]
  | cons arm rest ih => cases h : pollArm now store arm <;> simp [selectOne, h, ih]

/-- A successful select has the exact result of one ready occurrence polled
    against the original snapshot. Every channel satisfies its invariant,
    even when several unchosen arms alias the selected channel. -/
theorem select_atomic (bound : ∀ j, Bounded (store j))
    (ok : selectOne now store arms = some (index, result)) :
    ∃ arm, arms[index]? = some arm ∧ pollArm now store arm = some result ∧
      (∀ j, Bounded (result.store j)) ∧
      (∀ j, arm.target ≠ some j → result.store j = store j) := by
  induction arms generalizing index with
  | nil => simp [selectOne] at ok
  | cons arm rest ih =>
    cases h : pollArm now store arm with
    | some choice =>
      simp [selectOne, h] at ok
      obtain ⟨rfl, rfl⟩ := ok
      exact ⟨arm, rfl, h, pollArm_safe bound h⟩
    | none =>
      cases tail : selectOne now store rest with
      | none => simp [selectOne, h, tail] at ok
      | some pair =>
        obtain ⟨i, choice⟩ := pair
        simp [selectOne, h, tail] at ok
        obtain ⟨rfl, rfl⟩ := ok
        obtain ⟨a, ha, safe⟩ := ih tail
        exact ⟨a, by simpa using ha, safe⟩

end GneissCore.ConcurrencyChannels
