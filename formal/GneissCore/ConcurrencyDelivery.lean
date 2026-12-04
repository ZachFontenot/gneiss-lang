import GneissCore.ConcurrencyHost

namespace GneissCore.ConcurrencyDelivery

open ConcurrencyChannels ConcurrencyHost

/-- The scheduler stores erased values. Each channel has a fixed Core payload
    type, including messages offered by parked rendezvous senders. -/
structure TypedStore (T : TypeEnv) (G : GlobalEnv) (vs : List Nat)
    (element : Nat → CoreType) (store : Store (fun _ => RuntimeValue)) : Prop where
  bounded : ∀ i, Bounded (store i)
  buffered : ∀ i v, v ∈ (store i).buf → HasTypeVal T G vs v (element i)
  offered : ∀ i entry, entry ∈ (store i).senders → HasTypeVal T G vs entry.2 (element i)

private theorem recv_payload (typed : TypedStore T G vs element store)
    (ok : poll (store i) .recv = some next) :
    ∃ msg : Option RuntimeValue, next.reply = .received msg ∧
      ∀ v, msg = some v → HasTypeVal T G vs v (element i) := by
  simp only [poll] at ok
  split at ok
  · rename_i head tail buf
    cases ok
    refine ⟨some head, rfl, ?_⟩
    rintro v ⟨⟩
    exact typed.buffered i head (by simp [buf])
  · split at ok
    · cases ok; exact ⟨none, rfl, by simp⟩
    · split at ok <;> cases ok
      rename_i peer value rest _ offers
      refine ⟨some value, rfl, ?_⟩
      rintro v ⟨⟩
      exact typed.offered i (peer, value) (by simp [offers])

/-- A ready receive resumes its own parked call. Membership in the actual
    buffer or sender queue proves the type of the transferred message. -/
theorem recv_step
    (p : ParkedCall T g .recv [.chan i] k final)
    (typed : TypedStore T g.schemes p.vars element store) (matching : element i = p.payloadType)
    (ok : poll (store i) .recv = some next) :
    ∃ msg, next.reply = .received msg ∧
      Step T g final (.primitive "chan-recv" [.chan i] k) (.returnValue (optionValue msg) k) := by
  obtain ⟨msg, reply, payload⟩ := recv_payload typed ok
  refine ⟨msg, reply, ?_⟩
  cases msg with
  | none => exact .complete p none trivial trivial
  | some v => exact .complete p (some v) trivial (matching ▸ payload v rfl)

/-- A poll that would block returns outer None. A closed and drained channel
    yields Some None. A message yields Some (Some v). -/
theorem try_recv_step
    (p : ParkedCall T g .tryRecv [.chan i] k final)
    (typed : TypedStore T g.schemes p.vars element store) (matching : element i = p.payloadType) :
    ∃ answer : Option (Option RuntimeValue),
      ((poll (store i) .recv = none ∧ answer = none) ∨
        ∃ next msg, poll (store i) .recv = some next ∧ next.reply = .received msg ∧ answer = some msg) ∧
      Step T g final (.primitive "chan-try-recv" [.chan i] k)
        (.returnValue (optionValue (answer.map optionValue)) k) := by
  cases ok : poll (store i) .recv with
  | none => exact ⟨none, .inl ⟨rfl, rfl⟩, .complete p none trivial trivial⟩
  | some next =>
    obtain ⟨msg, reply, payload⟩ := recv_payload typed ok
    refine ⟨some msg, .inr ⟨next, msg, rfl, reply, rfl⟩, ?_⟩
    cases msg with
    | none => exact .complete p (some none) trivial trivial
    | some v => exact .complete p (some (some v)) trivial (matching ▸ payload v rfl)

/-- Host handlers can return any Gneiss value at their recorded result type.
    A receive handler only has to accept messages of its own channel type. -/
def HandlerTyped (T : TypeEnv) (G : GlobalEnv) (vs : List Nat)
    (element : Nat → CoreType) (result : CoreType) :
    Arm (fun _ => RuntimeValue) RuntimeValue → Prop
  | .send i v handle =>
    HasTypeVal T G vs v (element i) ∧ ∀ accepted, HasTypeVal T G vs (handle accepted) result
  | .recv i handle =>
    ∀ msg, (∀ v, msg = some v → HasTypeVal T G vs v (element i)) →
      HasTypeVal T G vs (handle msg) result
  | .afterTimer _ handle => HasTypeVal T G vs (handle ()) result

private theorem winning_result (typed : TypedStore T G vs element store)
    (handler : HandlerTyped T G vs element ty arm)
    (ready : pollArm now store arm = some choice) : HasTypeVal T G vs choice.value ty := by
  cases arm with
  | afterTimer deadline handle =>
    simp only [pollArm] at ready
    split at ready <;> cases ready
    exact handler
  | send i v handle =>
    cases hp : poll (store i) (.send v) with
    | none => simp [pollArm, pollAt, hp] at ready
    | some next =>
      cases hr : next.reply with
      | sent accepted =>
        simp [pollArm, pollAt, hp, hr] at ready
        subst choice
        exact handler.2 accepted
      | _ => simp [pollArm, pollAt, hp, hr] at ready
  | recv i handle =>
    cases hp : poll (store i) .recv with
    | none => simp [pollArm, pollAt, hp] at ready
    | some next =>
      obtain ⟨msg, reply, payload⟩ := recv_payload typed hp
      simp [pollArm, pollAt, hp, reply] at ready
      subst choice
      exact handler msg payload

/-- Atomic commitment determines the one submitted handler whose result
    crosses the CEK boundary. The typing premise is local to submitted arms. -/
private theorem selection_result (s : Selection) (typed : TypedStore T G vs element s.channels)
    (handlers : ∀ id ∈ s.submitted, HandlerTyped T G vs element ty (s.arm id))
    (selected : s.poll = some (index, choice)) : HasTypeVal T G vs choice.value ty := by
  obtain ⟨arm, indexed, ready, _⟩ := select_atomic typed.bounded selected
  have member := List.mem_of_getElem? indexed
  obtain ⟨id, probe, rfl⟩ := List.mem_map.mp member
  exact winning_result typed (handlers id (s.permutation.mem_iff.mp probe)) ready

theorem select_step (s : Selection) (p : ParkedCall T g .select s.arguments k final)
    (typed : TypedStore T g.schemes p.vars element s.channels)
    (handlers : ∀ id ∈ s.submitted, HandlerTyped T g.schemes p.vars element p.payloadType (s.arm id))
    (selected : s.poll = some (index, choice)) :
    Step T g final (.primitive "select" s.arguments k) (.returnValue choice.value k) :=
  .complete p choice.value ⟨s, rfl, by change s.answer = some choice.value; simp [Selection.answer, selected]⟩
    (selection_result s typed handlers selected)

theorem try_select_step (s : Selection) (p : ParkedCall T g .trySelect s.arguments k final)
    (typed : TypedStore T g.schemes p.vars element s.channels)
    (handlers : ∀ id ∈ s.submitted, HandlerTyped T g.schemes p.vars element p.payloadType (s.arm id)) :
    Step T g final (.primitive "try-select" s.arguments k) (.returnValue (optionValue s.answer) k) := by
  cases selected : s.poll with
  | none =>
    have answer : s.answer = none := by simp [Selection.answer, selected]
    rw [answer]
    exact .complete p none ⟨s, rfl, answer⟩ trivial
  | some pair =>
    obtain ⟨index, choice⟩ := pair
    have answer : s.answer = some choice.value := by simp [Selection.answer, selected]
    rw [answer]
    exact .complete p (some choice.value) ⟨s, rfl, answer⟩ (selection_result s typed handlers selected)

private theorem pollAt_store {i : Nat} {op : Op RuntimeValue}
    (typed : TypedStore T G vs element store)
    (input : ∀ v, op = .send v → HasTypeVal T G vs v (element i))
    (committed : pollAt store i op handle = some choice) :
    TypedStore T G vs element choice.store := by
  cases h : poll (store i) op with
  | none => simp [pollAt, h] at committed
  | some next =>
    cases hh : handle next.reply with
    | none => simp [pollAt, h, hh] at committed
    | some r =>
      simp [pollAt, h, hh] at committed
      subst choice
      have keep := poll_containsOnly (P := fun v => HasTypeVal T G vs v (element i))
        ⟨typed.buffered i, typed.offered i⟩ input h
      constructor
      · intro j
        by_cases eq : i = j
        · subst j; simpa using poll_bounded (typed.bounded i) h
        · simpa [eq] using typed.bounded j
      · intro j
        by_cases eq : i = j
        · subst j; simpa using keep.1
        · simpa [eq] using typed.buffered j
      · intro j
        by_cases eq : i = j
        · subst j; simpa using keep.2
        · simpa [eq] using typed.offered j

/-- Committing a select preserves the payload type of every channel. Only
    the winning send can introduce a new buffered value. -/
theorem select_store (s : Selection) (typed : TypedStore T G vs element s.channels)
    (handlers : ∀ id ∈ s.submitted, HandlerTyped T G vs element ty (s.arm id))
    (selected : s.poll = some (index, choice)) : TypedStore T G vs element choice.store := by
  obtain ⟨arm, indexed, commit, _⟩ := select_atomic typed.bounded selected
  obtain ⟨id, probe, reg⟩ := List.mem_map.mp (List.mem_of_getElem? indexed)
  have handler := handlers id (s.permutation.mem_iff.mp probe)
  rw [reg] at handler
  cases arm with
  | recv i f =>
    simp only [pollArm] at commit
    exact pollAt_store (i := i) (op := .recv) typed (fun _ eq => by cases eq) commit
  | send i v f =>
    simp only [pollArm] at commit
    exact pollAt_store (i := i) (op := .send v) typed (fun _ eq => Op.send.inj eq ▸ handler.1) commit
  | afterTimer deadline f =>
    simp only [pollArm] at commit
    split at commit <;> cases commit
    exact typed

end GneissCore.ConcurrencyDelivery
