import Std

/-! A slab index is stable until its object dies. The marker supplies the live
indices; this model starts at the sweep boundary. Bytes are the additive charge
of an occupied slot (including the object's owned payload). -/
namespace GneissCore.HeapSpec

structure Obj where
  identity : Nat
  objBytes : Nat
  deriving DecidableEq

abbrev Slots := Array (Option Obj)

structure Heap where
  slots : Slots
  free : List Nat
  generations : Array Nat
  liveBytes : Nat
  nextGen : Nat

def slotBytes (slot : Option Obj) := slot.elim 0 Obj.objBytes

def totalLiveBytes (s : Slots) := (s.toList.map slotBytes).sum

structure HeapWF (h : Heap) : Prop where
  sizes : h.slots.size = h.generations.size
  nodup : h.free.Nodup
  holes : ∀ i, i ∈ h.free ↔ i < h.slots.size ∧ h.slots[i]? = some none

def Accounted (h : Heap) := h.liveBytes = totalLiveBytes h.slots

def empty : Heap := ⟨#[], [], #[], 0, 0⟩

def alloc (h : Heap) (o : Obj) : Heap :=
  let g := h.nextGen + 1
  match h.free with
  | [] => ⟨h.slots.push (some o), [], h.generations.push g, h.liveBytes + o.objBytes, g⟩
  | i :: rest => ⟨h.slots.setIfInBounds i (some o), rest, h.generations.setIfInBounds i g,
                  h.liveBytes + o.objBytes, g⟩

theorem empty_wf : HeapWF empty := by constructor <;> simp [empty]
theorem empty_accounted : Accounted empty := rfl

theorem alloc_wf (wf : HeapWF h) (o : Obj) : HeapWF (alloc h o) := by
  cases hf : h.free with
  | nil =>
    constructor
    · simp [alloc, hf, wf.sizes]
    · simp [alloc, hf]
    · intro i
      have := wf.holes i
      simp [hf] at this
      simp [alloc, hf, Array.getElem?_push]
      grind
  | cons j rest =>
    have hn := wf.nodup
    rw [hf, List.nodup_cons] at hn
    have hj := (wf.holes j).mp (by simp [hf])
    constructor
    · simp [alloc, hf, wf.sizes]
    · simpa [alloc, hf] using hn.2
    · intro i
      have := wf.holes i
      simp only [hf, List.mem_cons] at this
      simp only [alloc, hf, Array.size_setIfInBounds, Array.getElem?_setIfInBounds]
      grind

private theorem sum_fill (xs : List (Option Obj)) (i : Nat) (o : Obj)
    (hole : xs[i]? = some none) :
    ((xs.set i (some o)).map slotBytes).sum = (xs.map slotBytes).sum + o.objBytes := by
  induction xs generalizing i with
  | nil => simp at hole
  | cons x xs ih =>
    cases i with
    | zero => simp at hole; simp [hole, slotBytes, Nat.add_comm]
    | succ i => simp at hole; simpa [Nat.add_assoc] using congrArg (slotBytes x + ·) (ih i hole)

theorem alloc_accounted (wf : HeapWF h) (ok : Accounted h) (o : Obj) :
    Accounted (alloc h o) := by
  unfold Accounted at ok
  cases hf : h.free with
  | nil => simp [Accounted, alloc, hf, totalLiveBytes, slotBytes, ok]
  | cons i rest =>
    have hole := ((wf.holes i).mp (by simp [hf])).2
    simpa [Accounted, alloc, hf, totalLiveBytes, ok] using
      (sum_fill h.slots.toList i o (by simpa using hole)).symm

private def holes (s : Slots) : List Nat :=
  (List.range s.size).filter fun i => s[i]? == some none

private def rebuilt (s : Slots) (g : Array Nat) (bytes next : Nat) : Heap :=
  ⟨s, holes s, g, bytes, next⟩

private theorem rebuilt_wf (sz : s.size = g.size) (b n : Nat) :
    HeapWF (rebuilt s g b n) := by
  constructor
  · exact sz
  · exact List.nodup_range.filter _
  · intro i; simp [rebuilt, holes]

def swept (s : Slots) (marked : Nat → Bool) : Slots :=
  Array.ofFn fun i : Fin s.size => if marked i then s[i] else none

def sweep (h : Heap) (marked : Nat → Bool) : Heap :=
  let s := swept h.slots marked
  rebuilt s h.generations (totalLiveBytes s) h.nextGen

-- Both arrays pop in lockstep. The initial fuel is the length of the slab.
private def popHoles : Nat → Slots → Array Nat → Slots × Array Nat
  | 0, s, g => (s, g)
  | fuel + 1, s, g =>
    if s.back? = some none then popHoles fuel s.pop g.pop else (s, g)

def trimTrailing (h : Heap) : Heap :=
  let (s, g) := popHoles h.slots.size h.slots h.generations
  rebuilt s g h.liveBytes h.nextGen

private theorem pop_spec (fuel : Nat) (s : Slots) (g : Array Nat) (sz : s.size = g.size) :
    let p := popHoles fuel s g
    p.1.size = p.2.size ∧ totalLiveBytes p.1 = totalLiveBytes s ∧
      ∀ (i : Nat) (o : Obj), s[i]? = some (some o) → p.1[i]? = s[i]? ∧ p.2[i]? = g[i]? := by
  induction fuel generalizing s g with
  | zero => simp [popHoles, sz]
  | succ n ih =>
    simp only [popHoles]
    split
    next back =>
      obtain ⟨xs, rfl⟩ := Array.back?_eq_some_iff.mp back
      simp only [Array.pop_push] at *
      simp only [Array.size_push] at sz
      obtain ⟨len, bytes, preserved⟩ := ih xs g.pop (by simp; omega)
      refine ⟨len, ?_, ?_⟩
      · simpa [totalLiveBytes, slotBytes] using bytes
      · intro i o alive
        have bound : i < xs.size := by
          obtain ⟨bound, _⟩ := Array.getElem?_eq_some_iff.mp alive
          simp only [Array.size_push] at bound
          rw [Array.getElem?_push] at alive
          split at alive <;> grind
        have sameSlot : (xs.push none)[i]? = xs[i]? := by
          rw [Array.getElem?_push, ite_eq_right (by omega)]
        rw [sameSlot] at alive ⊢
        have eq := preserved i o alive
        rwa [Array.getElem?_pop, ite_eq_left (by omega)] at eq
    next => simp [sz]

theorem trimTrailing_wf (wf : HeapWF h) : HeapWF (trimTrailing h) :=
  rebuilt_wf (pop_spec _ _ _ wf.sizes).1 _ _

theorem trimTrailing_accounted (wf : HeapWF h) (ok : Accounted h) :
    Accounted (trimTrailing h) :=
  ok.trans (pop_spec _ _ _ wf.sizes).2.1.symm

private theorem sweep_wf (wf : HeapWF h) (m : Nat → Bool) : HeapWF (sweep h m) :=
  rebuilt_wf (by simpa [swept] using wf.sizes) _ _

def collect (h : Heap) (marked : Nat → Bool) := trimTrailing (sweep h marked)

theorem collect_wf (wf : HeapWF h) (m : Nat → Bool) : HeapWF (collect h m) :=
  trimTrailing_wf (sweep_wf wf m)

theorem collect_accounted (wf : HeapWF h) (m : Nat → Bool) : Accounted (collect h m) :=
  trimTrailing_accounted (sweep_wf wf m) rfl

theorem collect_preserves_reachable (wf : HeapWF h) (alive : h.slots[i]? = some (some o))
    (marked : m i = true) :
    (collect h m).slots[i]? = h.slots[i]? ∧
    (collect h m).generations[i]? = h.generations[i]? := by
  obtain ⟨hi, val⟩ := Array.getElem?_eq_some_iff.mp alive
  have kept : (swept h.slots m)[i]? = some (some o) := by
    simp [swept, hi, marked, val]
  have same := (pop_spec (swept h.slots m).size (swept h.slots m) h.generations
    (by simpa [swept] using wf.sizes)).2.2 i o kept
  exact ⟨same.1.trans (kept.trans alive.symm), same.2⟩

end GneissCore.HeapSpec
