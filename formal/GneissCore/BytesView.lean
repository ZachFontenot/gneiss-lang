import Std

namespace GneissCore

/-- An immutable byte buffer and its visible half-open interval. -/
structure BytesView where
  backing : Array UInt8
  start : Nat
  len : Nat
  wf : start + len ≤ backing.size
  deriving Repr

namespace BytesView

def ofArray (bytes : Array UInt8) : BytesView :=
  ⟨bytes, 0, bytes.size, by simp⟩

def viewBytes (b : BytesView) : Array UInt8 :=
  b.backing.extract b.start (b.start + b.len)

private theorem size_viewBytes (b : BytesView) : b.viewBytes.size = b.len := by
  simp [viewBytes, Array.size_extract_of_le b.wf]

private theorem viewBytes_ofArray (bytes : Array UInt8) : (ofArray bytes).viewBytes = bytes := by
  simp [viewBytes, ofArray]

def compact (b : BytesView) : BytesView :=
  if b.start = 0 ∧ b.backing.size = b.len then b else ofArray b.viewBytes

theorem compact_wf (b : BytesView) :
    b.compact.start + b.compact.len ≤ b.compact.backing.size := b.compact.wf

theorem compact_viewBytes (b : BytesView) : b.compact.viewBytes = b.viewBytes := by
  unfold compact
  split <;> simp [viewBytes_ofArray]

theorem compact_tight (b : BytesView) : b.compact.backing.size = b.len := by
  unfold compact
  split
  next h => exact h.2
  next => exact size_viewBytes b

/-- Apply the retention limits to a subview; only the copying branch extracts bytes. -/
private def detachSmall (b : BytesView) : BytesView :=
  if b.len = 0 then ofArray #[]
  else if b.len ≤ 256 ∨ (4096 < b.backing.size ∧ b.len * 8 < b.backing.size)
    then ofArray b.viewBytes else b

private theorem detachSmall_viewBytes (b : BytesView) : (detachSmall b).viewBytes = b.viewBytes := by
  unfold detachSmall
  split
  next h =>
    rw [viewBytes_ofArray, viewBytes, h, Nat.add_zero]
    exact (Array.extract_empty_of_stop_le_start (Nat.le_refl _)).symm
  next => split <;> simp [viewBytes_ofArray]

private theorem detachSmall_tight (b : BytesView)
    (small : b.len ≤ 256 ∨ (4096 < b.backing.size ∧ b.len * 8 < b.backing.size)) :
    (detachSmall b).backing.size = b.len := by
  unfold detachSmall
  split
  next h => simp [ofArray, h]
  next => simpa [small, ofArray] using size_viewBytes b

/-- The primitive checks bounds and traps before slicing. The total model uses the
    empty view outside that domain. Offsets are relative to the current view. -/
def slice (b : BytesView) (s e : Nat) : BytesView :=
  if valid : s ≤ e ∧ e ≤ b.len then
    detachSmall ⟨b.backing, b.start + s, e - s, by have := b.wf; omega⟩
  else ofArray #[]

theorem slice_wf (b : BytesView) (s e : Nat) :
    (b.slice s e).start + (b.slice s e).len ≤ (b.slice s e).backing.size := (b.slice s e).wf

theorem slice_viewBytes (b : BytesView) (s e : Nat) (hs : s ≤ e) (he : e ≤ b.len) :
    (b.slice s e).viewBytes = b.viewBytes.extract s e := by
  rw [slice, dite_eq_left ⟨hs, he⟩, detachSmall_viewBytes]
  simp only [viewBytes, Array.extract_extract]
  congr 1
  omega

theorem slice_small_tight (b : BytesView) (s e : Nat) (hs : s ≤ e) (he : e ≤ b.len)
    (small : e - s ≤ 256 ∨ (4096 < b.backing.size ∧ (e - s) * 8 < b.backing.size)) :
    (b.slice s e).backing.size = e - s := by
  rw [slice, dite_eq_left ⟨hs, he⟩]
  exact detachSmall_tight _ small

/-- Outside both retention thresholds the result shares the backing at the adjusted offset. -/
theorem slice_shared (b : BytesView) (s e : Nat) (hs : s ≤ e) (he : e ≤ b.len)
    (large : 256 < e - s) (retain : b.backing.size ≤ 4096 ∨ b.backing.size ≤ (e - s) * 8) :
    b.slice s e = ⟨b.backing, b.start + s, e - s, by have := b.wf; omega⟩ := by
  rw [slice, dite_eq_left ⟨hs, he⟩]
  simp only [detachSmall]
  split <;> try omega
  split <;> first | omega | rfl

end BytesView
end GneissCore
