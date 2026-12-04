import GneissCore.HeapSpec
import GneissCore.BytesView

/-! A reference carries its heap identity and slab index. The graph annotates
the slab objects of `HeapSpec` with outgoing references and owned byte views.
Transfer reserves a fresh block in the receiver for exactly the reachable
objects. Its index map is fixed before copying any edges, including back edges. -/
namespace GneissCore.Concurrency.Transfer

open HeapSpec

structure GcId where
  owner : Nat
  slot : Nat
  deriving DecidableEq

structure Node where
  identity : Nat
  bodyBytes : Nat
  refs : List GcId
  views : List BytesView
  deriving Inhabited

def Node.charge (n : Node) := n.bodyBytes + (n.views.map (·.backing.size)).sum
def Node.summary (n : Node) : Obj := ⟨n.identity, n.charge⟩

structure GraphHeap where
  owner : Nat
  nodes : List (Option Node)
  free : List Nat
  generations : Array Nat
  liveBytes : Nat
  nextGen : Nat

def GraphHeap.heap (g : GraphHeap) : Heap :=
  ⟨(g.nodes.map (Option.map Node.summary)).toArray, g.free, g.generations, g.liveBytes, g.nextGen⟩

def LocalEdges (g : GraphHeap) : Prop :=
  ∀ n, some n ∈ g.nodes → ∀ r ∈ n.refs,
    r.owner = g.owner ∧ ∃ target, g.nodes[r.slot]? = some (some target)

private def appendNodes (g : GraphHeap) (ns : List Node) : GraphHeap :=
  { g with
    nodes := g.nodes ++ ns.map some
    generations := g.generations ++ ((List.range ns.length).map (g.nextGen + 1 + ·)).toArray
    liveBytes := g.liveBytes + (ns.map Node.charge).sum
    nextGen := g.nextGen + ns.length }

private theorem append_wf (wf : HeapWF g.heap) (ns : List Node) :
    HeapWF (appendNodes g ns).heap := by
  constructor
  · have sz := wf.sizes
    simpa [GraphHeap.heap, appendNodes] using congrArg (· + ns.length) sz
  · exact wf.nodup
  · intro i
    have old := wf.holes i
    simp [GraphHeap.heap] at old
    simp only [GraphHeap.heap, appendNodes, List.map_append, List.size_toArray,
      List.length_append, List.length_map, List.getElem?_toArray]
    by_cases hi : i < g.nodes.length
    · rw [List.getElem?_append_left (by simpa using hi)]
      simpa [hi, show i < g.nodes.length + ns.length by omega] using old
    · rw [List.getElem?_append_right (by simpa using Nat.le_of_not_gt hi)]
      simp [hi] at old
      simp [old, List.getElem?_map]

private theorem append_accounted (ok : Accounted g.heap) (ns : List Node) :
    Accounted (appendNodes g ns).heap := by
  simpa [Accounted, GraphHeap.heap, appendNodes, totalLiveBytes, slotBytes,
    List.map_map, Node.summary, Function.comp_def] using
    congrArg (· + (ns.map Node.charge).sum) ok

/-- A walk counts traversed edges, so a cycle of positive length is
distinguishable from the empty walk. -/
inductive Walk (g : GraphHeap) (start : Nat) : Nat → Nat → Prop where
  | nil : Walk g start 0 start
  | snoc : Walk g start steps i → g.nodes[i]? = some (some n) → r ∈ n.refs →
      Walk g start (steps + 1) r.slot

def Reachable (g : GraphHeap) (root i : Nat) : Prop := ∃ steps, Walk g root steps i

private theorem Reachable.step (reach : Reachable g root i) (alive : g.nodes[i]? = some (some n))
    (edge : r ∈ n.refs) : Reachable g root r.slot := by
  obtain ⟨steps, walk⟩ := reach
  exact ⟨steps + 1, .snoc walk alive edge⟩

private theorem Walk.reachableFrom (walk : Walk g i steps j) (reach : Reachable g root i) :
    Reachable g root j := by
  induction walk with
  | nil => exact reach
  | snoc _ alive edge ih => exact ih.step alive edge

/-- The declarative counterpart of a traversal's memo table. Each live,
reachable slot occurs once in ascending order, regardless of cycles. -/
noncomputable def region (g : GraphHeap) (root : Nat) : List Nat := by
  classical
  exact (List.range g.nodes.length).filter fun i =>
    decide (Reachable g root i ∧ ∃ n, g.nodes[i]? = some (some n))

private theorem mem_region :
    i ∈ region g root ↔ Reachable g root i ∧ ∃ n, g.nodes[i]? = some (some n) := by
  classical
  simp only [region, List.mem_filter, List.mem_range, decide_eq_true_eq]
  constructor
  · exact And.right
  · intro h
    obtain ⟨_, alive⟩ := h.2
    exact ⟨(List.getElem?_eq_some_iff.mp alive).1, h⟩

def relocate (dst : GraphHeap) (ids : List Nat) (slot : Nat) : GcId :=
  ⟨dst.owner, dst.nodes.length + ids.idxOf slot⟩

private def copyNode (dst : GraphHeap) (ids : List Nat) (n : Node) : Node :=
  { n with refs := n.refs.map fun r => relocate dst ids r.slot
           views := n.views.map BytesView.compact }

private def copied (src dst : GraphHeap) (ids : List Nat) : List Node :=
  ids.map fun i => copyNode dst ids ((src.nodes[i]?.join).getD default)

noncomputable def transfer (src dst : GraphHeap) (root : Nat) : GraphHeap :=
  appendNodes dst (copied src dst (region src root))

theorem transfer_wf (wf : HeapWF dst.heap) :
    HeapWF (transfer src dst root).heap :=
  append_wf wf _

theorem transfer_accounted (ok : Accounted dst.heap) :
    Accounted (transfer src dst root).heap :=
  append_accounted ok _

/-- The receiver is charged for the visible bytes of each reachable object's
views, plus the object's ordinary charge, exactly once. -/
theorem transfer_liveBytes :
    (transfer src dst root).liveBytes = dst.liveBytes + ((region src root).map fun i =>
      let n := (src.nodes[i]?.join).getD default
      n.bodyBytes + (n.views.map BytesView.len).sum).sum := by
  simp [transfer, appendNodes, copied, Node.charge, copyNode, List.map_map,
    Function.comp_def, BytesView.compact_tight]

theorem region_nodup (src : GraphHeap) (root : Nat) : (region src root).Nodup := by
  unfold region
  exact List.nodup_range.filter _

theorem relocate_injective (hi : i ∈ ids) (hj : j ∈ ids)
    (eq : relocate dst ids i = relocate dst ids j) : i = j := by
  have atSlot := congrArg GcId.slot eq
  simp only [relocate, Nat.add_left_cancel_iff] at atSlot
  have left := List.getElem_idxOf (List.idxOf_lt_length_of_mem hi)
  have right := List.getElem_idxOf (List.idxOf_lt_length_of_mem hj)
  grind

private theorem copied_lookup (hi : i ∈ region src root) (alive : src.nodes[i]? = some (some n)) :
    (transfer src dst root).nodes[(relocate dst (region src root) i).slot]? =
      some (some (copyNode dst (region src root) n)) := by
  have bound := List.idxOf_lt_length_of_mem hi
  simp only [transfer, appendNodes, relocate, List.getElem?_append_right (by omega :
    dst.nodes.length ≤ dst.nodes.length + (region src root).idxOf i), Nat.add_sub_cancel_left]
  have index : (region src root)[(region src root).idxOf i]? = some i := by
    exact List.getElem?_eq_some_iff.mpr ⟨bound, List.getElem_idxOf bound⟩
  simp [copied, List.getElem?_map, index, alive]

private theorem compact_tight_view (b : BytesView) :
    b.compact.start = 0 ∧ b.compact.len = b.compact.backing.size := by
  unfold BytesView.compact
  split <;> simp_all [BytesView.ofArray]

/-- Each source object has one fresh destination slot. Its identity, ordered
edge list (including duplicates), and visible byte contents survive the copy. -/
theorem transfer_node (reach : Reachable src root i) (alive : src.nodes[i]? = some (some n)) :
    let ids := region src root
    let address := relocate dst ids i
    ∃ clone, (transfer src dst root).nodes[address.slot]? = some (some clone) ∧
      dst.nodes.length ≤ address.slot ∧ address.owner = dst.owner ∧
      clone.identity = n.identity ∧ clone.refs = n.refs.map (fun r => relocate dst ids r.slot) ∧
      clone.views = n.views.map BytesView.compact ∧
      (clone.views.map BytesView.viewBytes) = n.views.map BytesView.viewBytes ∧
      (clone.views.map (·.backing.size)) = n.views.map BytesView.len ∧
      ∀ view ∈ clone.views, view.start = 0 ∧ view.len = view.backing.size := by
  refine ⟨_, copied_lookup (mem_region.mpr ⟨reach, n, alive⟩) alive,
    Nat.le_add_right _ _, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
  · simp [copyNode, List.map_map, Function.comp_def, BytesView.compact_viewBytes]
  · simp [copyNode, List.map_map, Function.comp_def, BytesView.compact_tight]
  · intro view present
    obtain ⟨b, _, rfl⟩ := List.mem_map.mp present
    exact compact_tight_view b

/-- Every walk in the transferred component has a walk of the same length
between the corresponding slots. Taking `i = j` gives cycle preservation,
including self-loops and back edges through several distinct vertices. -/
theorem transfer_walk (reach : Reachable src root i) (walk : Walk src i steps j) :
    let address := relocate dst (region src root)
    Walk (transfer src dst root) (address i).slot steps (address j).slot := by
  induction walk with
  | nil => exact .nil
  | @snoc count vertex obj ref path alive edge ih =>
    have marked := mem_region.mpr ⟨path.reachableFrom reach, obj, alive⟩
    apply Walk.snoc ih (copied_lookup marked alive) (r := relocate dst (region src root) ref.slot)
    exact List.mem_map.mpr ⟨ref, edge, rfl⟩

/-- The receiver's original slab prefix is untouched by the transfer. -/
theorem transfer_old_slot (old : i < dst.nodes.length) :
    (transfer src dst root).nodes[i]? = dst.nodes[i]? :=
  List.getElem?_append_left old

theorem transfer_localEdges (source : LocalEdges src) (dest : LocalEdges dst) :
    LocalEdges (transfer src dst root) := by
  intro n present r edge
  simp only [transfer, appendNodes, List.mem_append, List.mem_map, Option.some.injEq] at present
  rcases present with old | ⟨v, hv, rfl⟩
  · obtain ⟨owner, target, lookup⟩ := dest _ old _ edge
    exact ⟨owner, target, (transfer_old_slot (List.getElem?_eq_some_iff.mp lookup).1).trans lookup⟩
  · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hv
    obtain ⟨reach, obj, lookup⟩ := mem_region.mp hi
    simp only [lookup, Option.join_some, Option.getD_some, copyNode, List.mem_map] at edge
    obtain ⟨ref, href, rfl⟩ := edge
    obtain ⟨_, target, alive⟩ := source obj (List.mem_of_getElem? lookup) ref href
    have marked := mem_region.mpr ⟨Reachable.step reach lookup href, target, alive⟩
    exact ⟨rfl, _, copied_lookup marked alive⟩

/-- Even when raw slot indices coincide, no destination object retains an
address owned by the sender. All its targets resolve in the receiver. -/
theorem transfer_disjoint (different : src.owner ≠ dst.owner) (source : LocalEdges src)
    (dest : LocalEdges dst) (present : some n ∈ (transfer src dst root).nodes)
    (edge : r ∈ n.refs) :
    r.owner ≠ src.owner ∧ ∃ target, (transfer src dst root).nodes[r.slot]? = some (some target) := by
  obtain ⟨owner, alive⟩ := transfer_localEdges source dest n present r edge
  exact ⟨by rw [owner]; exact Ne.symm different, alive⟩

end GneissCore.Concurrency.Transfer
