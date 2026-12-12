import GneissCore.Semantics

namespace GneissCore.Perceus

noncomputable section

inductive Loc where
  | slot (i : Nat)
  | static (tag : Nat)
  deriving DecidableEq

inductive RVal where
  | imm (n : Nat)
  | ptr (l : Loc)
  deriving DecidableEq

structure Cell where
  rc : Nat
  immortal : Bool
  tag : Nat
  fields : List RVal

/- Trees are ghost unfoldings of pointers. Copies share a slot, not a fresh
copy of each outgoing edge. Static constants are fieldless and permanent. -/
inductive Tree where
  | imm (n : Nat)
  | static (tag : Nat)
  | node (slot tag : Nat) (fields : List Tree)

def ref : Tree → RVal
  | .imm n => .imm n
  | .static t => .ptr (.static t)
  | .node i .. => .ptr (.slot i)

structure Entry where
  slot : Nat
  tag : Nat
  fields : List RVal
  rank : Nat
  deriving DecidableEq

def nodes : Tree → List Entry
  | .imm _ | .static _ => []
  | x@(.node i t xs) => ⟨i, t, xs.map ref, sizeOf x⟩ :: xs.flatMap nodes

abbrev ReuseToken := Option Nat

structure Env where
  stack : List Tree
  token : Option ReuseToken := none

def Env.live (e : Env) := e.stack.flatMap nodes
def Env.reserved (e : Env) := e.token.join
def Env.layout (e : Env) : List Entry :=
  (e.reserved.toList.map fun i => ⟨i, 0, [], 0⟩) ++ e.live.eraseDups

def refs (heap : List Entry) (e : Env) :=
  e.stack.map ref ++ heap.flatMap Entry.fields ++
    e.reserved.toList.map (fun i => RVal.ptr (.slot i))

structure Store where
  heap : List Entry
  rc : Nat → Nat

def Store.read (s : Store) : Loc → Option Cell
  | .static t => some ⟨0, true, t, []⟩
  | .slot i => (s.heap.find? (·.slot == i)).map fun a => ⟨s.rc i, false, a.tag, a.fields⟩

def Apart (i : Nat) (es : List Entry) := ∀ a ∈ es, a.slot ≠ i
def Coherent (es : List Entry) := ∀ a ∈ es, ∀ b ∈ es, a.slot = b.slot → a = b

structure Valid (e : Env) : Prop where
  shared : Coherent e.live
  linear : ∀ i, e.reserved = some i → Apart i e.live

structure StoreWF (s : Store) (e : Env) : Prop extends Valid e where
  layout : s.heap = e.layout
  counts : ∀ i, s.rc i = (refs s.heap e).count (.ptr (.slot i))

/- Batch the signed Inc/Dec traffic of a transition, including cascading
field drops. Common edges cancel. A slot losing its last owner disappears. -/
def update (s : Store) (e f : Env) : Store :=
  ⟨f.layout, fun i => s.rc i + (refs f.layout f).count (.ptr (.slot i)) -
    (refs s.heap e).count (.ptr (.slot i))⟩

variable {s : Store} {e f : Env}

private theorem updated (wf : StoreWF s e) (v : Valid f) : StoreWF (update s e f) f :=
  ⟨v, rfl, fun i => by simp [update, wf.counts]⟩

def incoming (xs : List Tree) :=
  xs.map ref ++ (xs.flatMap nodes).eraseDups.flatMap Entry.fields

private theorem incoming_live {a : Entry} {xs : List Tree} (h : a ∈ xs.flatMap nodes) :
    RVal.ptr (.slot a.slot) ∈ incoming xs := by
  obtain ⟨x, hx, ha⟩ := List.mem_flatMap.mp h
  suffices ∀ y : Tree, a ∈ nodes y → nodes y ⊆ xs.flatMap nodes →
      ref y = .ptr (.slot a.slot) ∨ ∃ b ∈ xs.flatMap nodes, RVal.ptr (.slot a.slot) ∈ b.fields by
    rcases this x ha (fun _ m => List.mem_flatMap.mpr ⟨x, hx, m⟩) with r | ⟨b, hb, r⟩
    · exact List.mem_append_left _ (List.mem_map.mpr ⟨x, hx, r⟩)
    · exact List.mem_append_right _ (List.mem_flatMap.mpr ⟨b, List.mem_eraseDups.mpr hb, r⟩)
  intro y
  induction y using nodes.induct with
  | case1 | case2 => simp [nodes]
  | case3 i t ys ih =>
    simp only [nodes, List.mem_cons]
    rintro (rfl | h) sub
    · exact .inl rfl
    obtain ⟨z, hz, m⟩ := List.mem_flatMap.mp h
    rcases ih z hz m (fun _ p => sub (.tail _ (List.mem_flatMap.mpr ⟨z, hz, p⟩))) with r | r
    · exact .inr ⟨_, sub (.head _), List.mem_map.mpr ⟨z, hz, r⟩⟩
    · exact .inr r

theorem live_positive (wf : StoreWF s e) (a : Entry) (h : a ∈ s.heap) : 0 < s.rc a.slot := by
  rw [wf.counts, wf.layout]
  rw [wf.layout] at h
  apply List.count_pos_iff.mpr
  rcases List.mem_append.mp h with token | live
  · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp token
    exact List.mem_append_right _ (List.mem_map_of_mem hi)
  · apply List.mem_append_left
    have mem := incoming_live (List.mem_eraseDups.mp live)
    unfold Env.layout
    rw [List.flatMap_append]
    exact (List.mem_append.mp mem).elim (List.mem_append_left _)
      (fun p => List.mem_append_right _ (List.mem_append_right _ p))

def reset (s : Store) : RVal → ReuseToken
  | .ptr (.slot i) => if s.rc i = 1 then some i else none
  | _ => none

theorem reuse_unique_sound (h : s.read l = some c) :
    (reset s (.ptr l)).isSome = true ↔ c.rc = 1 ∧ ¬c.immortal := by
  cases l with
  | static => simp [Store.read] at h; subst c; simp [reset]
  | slot i =>
    obtain ⟨a, _, rfl⟩ := Option.map_eq_some_iff.mp h
    simp [reset]

private theorem reset_valid {x xs} (wf : StoreWF s ⟨x :: xs, none⟩) :
    Valid ⟨xs, some (reset s (ref x))⟩ := by
  refine ⟨fun a ha b hb => wf.shared a (List.mem_append_right _ ha) b
    (List.mem_append_right _ hb), ?_⟩
  intro i hi a ha eq
  cases x <;> simp [Env.reserved, ref, reset] at hi
  obtain ⟨one, rfl⟩ := hi
  have mem := incoming_live ha
  rw [eq] at mem
  rw [wf.counts, wf.layout] at one
  simp [refs, Env.layout, Env.live, Env.reserved, ref] at one
  rcases List.mem_append.mp mem with root | field
  · exact List.count_eq_zero.mp one.1 root
  obtain ⟨b, hb, p⟩ := List.mem_flatMap.mp field
  exact List.count_eq_zero.mp one.2 (List.mem_flatMap.mpr
    ⟨b, List.mem_eraseDups.mpr (List.mem_append_right _ (List.mem_eraseDups.mp hb)), p⟩)

def fresh (es : List Entry) := (0 :: es.map Entry.slot).max (by simp) + 1

private theorem fresh_apart (es : List Entry) : Apart (fresh es) es := by
  intro a h
  have le := List.le_max_of_mem (List.mem_cons_of_mem 0 (List.mem_map_of_mem
    (f := Entry.slot) h))
  unfold fresh
  omega

def reuse (e : Env) (n tag : Nat) : Env :=
  let i := e.reserved.getD (fresh e.live)
  ⟨.node i tag (e.stack.take n) :: e.stack.drop n, none⟩

private theorem reuse_valid (v : Valid e) (n t : Nat) : Valid (reuse e n t) := by
  have free : Apart (e.reserved.getD (fresh e.live)) e.live := by
    cases h : e.reserved with
    | none => exact fresh_apart _
    | some i => exact v.linear i h
  refine ⟨?_, by simp [reuse, Env.reserved]⟩
  unfold Coherent
  simp only [reuse, Env.live, List.flatMap_cons, nodes, List.cons_append,
    ← List.flatMap_append, List.take_append_drop, List.mem_cons]
  rintro a (rfl | ha) b (rfl | hb) eq
  · rfl
  · exact False.elim (free b hb eq.symm)
  · exact False.elim (free a ha eq)
  · exact v.shared a ha b hb eq

private theorem restrict {xs ys : List Tree} {tok} (v : Valid ⟨xs, tok⟩)
    (sub : ys.flatMap nodes ⊆ xs.flatMap nodes) : Valid ⟨ys, tok⟩ :=
  ⟨fun a ha b hb => v.shared a (sub ha) b (sub hb),
   fun i h a ha => v.linear i h a (sub ha)⟩

inductive Value where
  | imm (n : Nat)
  | ctor (tag : Nat) (fields : List Value)

def eraseTree : Tree → Value
  | .imm n => .imm n
  | .static t => .ctor t []
  | .node _ t xs => .ctor t (xs.map eraseTree)

def Value.tag : Value → Nat
  | .imm n | .ctor n _ => n

inductive ParamMode where
  | owned | borrowed

/- Scalar-returning fallible call summaries. Owned operands are the first
k slots, borrows index the surviving suffix. Thus f(x,x) requires two
slots (Inc x), even when the borrowed operand is the last use of x. -/
structure Call where
  k : Nat
  loans : List Nat
  run : List (ParamMode × Value) → Except String Nat
  drops : Nat

def Call.invoke (c : Call) (vs : List Value) :=
  c.run ((c.loans.map fun i => (.borrowed, (vs.drop c.k)[i]?.getD (.imm 0))) ++
    ((vs.take c.k).map fun x => (.owned, x)))

/- Stack ANF. Pack moves fields (including closure captures); its flag
distinguishes Alloc from Reuse, even when Reset produced a null token. -/
inductive Code where
  | ret | trap (msg : String)
  | inc (i : Nat) (next : Code)
  | dec (next : Code)
  | reset (next : Code)
  | pack (recycle : Bool) (n tag : Nat) (next : Code)
  | caseOf (tag : Nat) (yes no : Code)
  | call (c : Call) (next : Code)

/- b pinned caller roots back the borrowed parameters. Only Inc can
promote one to an owner. Both arms must discharge the same incoming token. -/
def borrowCheck (b : Nat) : Code → Nat → Bool → Prop
  | .ret, n, t => n = 1 ∧ t = false
  | .trap _, n, t => n = 0 ∧ t = false
  | .inc i p, n, t => i < n + b ∧ borrowCheck b p (n+1) t
  | .dec p, n, t => 0 < n ∧ borrowCheck b p (n-1) t
  | .reset p, n, t => 0 < n ∧ t = false ∧ borrowCheck b p (n-1) true
  | .pack r k _ p, n, t => k ≤ n ∧ t = r ∧ borrowCheck b p (n-k+1) false
  | .caseOf _ y z, n, t => 0 < n+b ∧ borrowCheck b y n t ∧ borrowCheck b z n t
  | .call c p, n, t => t = false ∧ c.k ≤ n ∧ c.drops = n-c.k ∧
      (∀ i ∈ c.loans, i < n-c.k+b) ∧ borrowCheck b p (n-c.k+1) false

structure State where
  code : Code
  store : Store
  env : Env

def State.move (m : State) (p : Code) (out : Env) : State :=
  ⟨p, update m.store m.env out, out⟩

def trap_landing (xs : List Tree) (drops : Nat) : Env := ⟨xs.drop drops, none⟩

def step (m : State) : State :=
  let xs := m.env.stack
  match m.code with
  | .ret | .trap _ => m
  | .inc i p => m.move p ⟨xs[i]?.getD (.imm 0) :: xs, m.env.token⟩
  | .dec p => m.move p ⟨xs.tail, m.env.token⟩
  | .reset p => m.move p ⟨xs.tail, some (reset m.store (ref (xs.headD (.imm 0))))⟩
  | .pack _ k t p => m.move p (reuse m.env k t)
  | .caseOf t y z =>
    {m with code := if (eraseTree (xs.headD (.imm 0))).tag = t then y else z}
  | .call c p =>
    match c.invoke (xs.map eraseTree) with
    | .ok n => m.move p ⟨.imm n :: xs.drop c.k, none⟩
    | .error msg => m.move (.trap msg) (trap_landing (xs.drop c.k) c.drops)

def Checked (b : Nat) (m : State) :=
  b ≤ m.env.stack.length ∧
    borrowCheck b m.code (m.env.stack.length - b) m.env.token.isSome

variable {b : Nat} {m : State}

private theorem drop_valid {xs : List Tree} {tok} (v : Valid ⟨xs, tok⟩) (k : Nat) :
    Valid ⟨xs.drop k, tok⟩ := by
  apply restrict v
  intro a ha
  obtain ⟨x, hx, h⟩ := List.mem_flatMap.mp ha
  exact List.mem_flatMap.mpr ⟨x, List.drop_subset _ _ hx, h⟩

theorem borrowCheck_sound (ok : Checked b m) (wf : StoreWF m.store m.env) :
    Checked b (step m) ∧ StoreWF (step m).store (step m).env := by
  obtain ⟨p, s, xs, tok⟩ := m
  change StoreWF s ⟨xs, tok⟩ at wf
  cases p <;> simp only [Checked, step, State.move, borrowCheck] at ok ⊢
  case ret | trap => exact ⟨ok, wf⟩
  case inc i p =>
    rw [List.getElem?_eq_getElem (show i < xs.length by omega)]
    refine ⟨⟨by simp; omega, ?_⟩, updated wf (restrict wf.toValid ?_)⟩
    · rw [List.length_cons, show xs.length + 1 - b = xs.length - b + 1 by omega]
      exact ok.2.2
    · simp only [List.flatMap_cons]
      intro a h
      exact (List.mem_append.mp h).elim
        (fun ha => List.mem_flatMap.mpr ⟨_, List.getElem_mem .., ha⟩) id
  case dec =>
    cases xs with
    | nil => simp at ok
    | cons x xs =>
      simp only [List.length_cons, List.tail_cons] at ok ⊢
      exact ⟨⟨by omega, by rw [show xs.length - b = xs.length + 1 - b - 1 by omega]
                           exact ok.2.2⟩, updated wf (drop_valid wf.toValid 1)⟩
  case reset =>
    obtain rfl : tok = none := by simpa using ok.2.2.1
    cases xs with
    | nil => simp at ok
    | cons x xs =>
      simp only [List.length_cons, List.tail_cons] at ok ⊢
      exact ⟨⟨by omega, by rw [show xs.length - b = xs.length + 1 - b - 1 by omega]
                           exact ok.2.2.2⟩, updated wf (reset_valid wf)⟩
  case pack r k t p =>
    refine ⟨?_, updated wf (reuse_valid wf.toValid k t)⟩
    simp only [reuse, List.length_cons, List.length_drop]
    exact ⟨by omega, by rw [show xs.length - k + 1 - b = xs.length - b - k + 1 by omega]
                        exact ok.2.2.2⟩
  case caseOf =>
    split
    · exact ⟨⟨ok.1, ok.2.2.1⟩, wf⟩
    · exact ⟨⟨ok.1, ok.2.2.2⟩, wf⟩
  case call c p =>
    obtain rfl : tok = none := by simpa using ok.2.1
    have v := drop_valid wf.toValid c.k
    split
    · refine ⟨?_, updated wf (restrict v (by simp [nodes]))⟩
      simp only [List.length_cons, List.length_drop]
      rw [show xs.length - c.k + 1 - b = xs.length - b - c.k + 1 by omega]
      exact ⟨by omega, ok.2.2.2.2.2⟩
    · refine ⟨?_, updated wf (drop_valid v c.drops)⟩
      simp [trap_landing, borrowCheck]
      omega

def steps : Nat → State → State
  | 0, m => m
  | n+1, m => steps n (step m)

def pinned (b : Nat) (xs : List Tree) := xs.drop (xs.length - b)

private theorem pinned_pop {xs : List Tree} {k} (h : k + b ≤ xs.length) :
    pinned b (xs.drop k) = pinned b xs := by
  simp only [pinned, List.length_drop, List.drop_drop]
  rw [show k + (xs.length - k - b) = xs.length - b by omega]

private theorem pinned_push {xs : List Tree} (x : Tree) (h : b ≤ xs.length) :
    pinned b (x :: xs) = pinned b xs := by
  simp only [pinned, List.length_cons]
  rw [show xs.length + 1 - b = xs.length - b + 1 by omega, List.drop_succ_cons]

private theorem pinned_step (ok : Checked b m) :
    pinned b (step m).env.stack = pinned b m.env.stack := by
  obtain ⟨p, s, xs, tok⟩ := m
  cases p <;> simp only [Checked, step, borrowCheck, State.move, reuse] at ok ⊢
  case inc => exact pinned_push _ ok.1
  case dec | reset => rw [← List.drop_one]; exact pinned_pop (by omega)
  case pack => rw [pinned_push _ (by simp; omega), pinned_pop (by omega)]
  case call =>
    split
    · rw [pinned_push _ (by simp; omega), pinned_pop (by omega)]
    · simp only [trap_landing, List.drop_drop]
      exact pinned_pop (by omega)

theorem storeWF_preserved (ok : Checked b m) (wf : StoreWF m.store m.env) (n : Nat) :
    Checked b (steps n m) ∧ StoreWF (steps n m).store (steps n m).env ∧
      pinned b (steps n m).env.stack = pinned b m.env.stack := by
  induction n generalizing m with
  | zero => exact ⟨ok, wf, rfl⟩
  | succ _ ih =>
    obtain ⟨next, safe⟩ := borrowCheck_sound ok wf
    obtain ⟨valid, final, kept⟩ := ih next safe
    exact ⟨valid, final, kept.trans (pinned_step ok)⟩

/- Pure constructors allocate values, never addresses. There is no RC,
token, landing block or heap in this evaluator. -/
def eval : Code → List Value → Except String Value
  | .ret, vs => .ok (vs.headD (.imm 0))
  | .trap msg, _ => .error msg
  | .inc i p, vs => eval p (vs[i]?.getD (.imm 0) :: vs)
  | .dec p, vs | .reset p, vs => eval p vs.tail
  | .pack _ k t p, vs => eval p (.ctor t (vs.take k) :: vs.drop k)
  | .caseOf t y z, vs =>
    if (vs.headD (.imm 0)).tag = t then eval y vs else eval z vs
  | .call c p, vs =>
    match c.invoke vs with
    | .ok n => eval p (.imm n :: vs.drop c.k)
    | .error msg => .error msg

def observe (m : State) := eval m.code (m.env.stack.map eraseTree)

private theorem erase_step (m : State) : observe (step m) = observe m := by
  obtain ⟨p, s, xs, tok⟩ := m
  cases p <;> simp [observe, step, State.move, eval, reuse, eraseTree]
  case inc i p => cases xs[i]? <;> simp [eraseTree]
  case caseOf => cases xs <;> simp [eraseTree] <;> split <;> simp_all
  case call => split <;> simp_all [eval, eraseTree]

theorem rc_erasure_equivalence (m : State) (n : Nat) :
    observe (steps n m) = eval m.code (m.env.stack.map eraseTree) := by
  induction n generalizing m with
  | zero => rfl
  | succ _ ih => exact (ih (step m)).trans (erase_step m)

theorem eval_no_leaks (ok : Checked 0 m) (wf : StoreWF m.store m.env) (n : Nat) :
    let out := steps n m
    (out.code = .ret → ∃ x, out.env.stack = [x] ∧ ∀ a ∈ out.store.heap, a ∈ nodes x) ∧
    (∀ msg, out.code = .trap msg → out.env.stack = [] ∧ out.store.heap = []) := by
  obtain ⟨valid, safe, _⟩ := storeWF_preserved ok wf n
  dsimp only
  rw [safe.layout]
  constructor
  · intro h
    simp [Checked, h, borrowCheck] at valid
    obtain ⟨len, ht⟩ := valid
    obtain ⟨x, hx⟩ := List.length_eq_one_iff.mp len
    exact ⟨x, hx, by simp [Env.layout, Env.live, Env.reserved, ht, hx]⟩
  · intro msg h
    simp [Checked, h, borrowCheck] at valid
    simp [Env.layout, Env.live, Env.reserved, valid.1, valid.2]

/- Every physical edge decreases rank, including edges out of SharedEnv.
The group itself lives in code; sibling calls pass the same borrowed slot. -/
def Ranked (es : List Entry) := ∀ a ∈ es, ∀ i, RVal.ptr (.slot i) ∈ a.fields →
  ∃ b ∈ es, b.slot = i ∧ b.rank < a.rank

private theorem ranked_nodes (x : Tree) : Ranked (nodes x) := by
  induction x using nodes.induct with
  | case1 | case2 => simp [Ranked, nodes]
  | case3 i t xs ih =>
    rw [nodes]
    intro a ha j hj
    rcases List.mem_cons.mp ha with rfl | h
    · obtain ⟨y, hy, eq⟩ := List.mem_map.mp hj
      have lt := List.sizeOf_lt_of_mem hy
      cases y <;> simp [ref] at eq
      subst j
      refine ⟨_, .tail _ (List.mem_flatMap.mpr ⟨_, hy, by rw [nodes]; exact .head _⟩), rfl, ?_⟩
      simp +arith at lt ⊢
      omega
    · obtain ⟨y, hy, mem⟩ := List.mem_flatMap.mp h
      obtain ⟨b, hb, eq, lt⟩ := ih y hy a mem j hj
      exact ⟨b, .tail _ (List.mem_flatMap.mpr ⟨y, hy, hb⟩), eq, lt⟩

structure SharedEnv where
  group : List ErasedRecBinding
  external : List (LocalId × Tree)

def SharedEnv.fields (g : SharedEnv) := g.external.map Prod.snd
def SharedEnv.cell (g : SharedEnv) :=
  Tree.node (fresh (g.fields.flatMap nodes)) 0 g.fields

theorem letRec_acyclic (g : SharedEnv) (h : Coherent (g.fields.flatMap nodes)) :
    Coherent (nodes g.cell) ∧ Ranked (nodes g.cell) := by
  refine ⟨?_, ranked_nodes _⟩
  have v : Valid ⟨g.fields, none⟩ := ⟨h, by simp [Env.reserved]⟩
  simpa [Env.live, reuse, Env.reserved, SharedEnv.cell] using
    (reuse_valid v g.fields.length 0).shared

def SharedEnv.captures (g : SharedEnv) (decode : Value → RuntimeValue) : RuntimeEnv :=
  g.external.map fun (id, x) => (id, decode (eraseTree x))

def lifted (g : SharedEnv) (decode : Value → RuntimeValue) : RuntimeEnv :=
  let env := (g.external.map Prod.fst).zip (g.fields.map fun x => decode (eraseTree x))
  (g.group.reverse.map fun (.mk id _) => (id, RuntimeValue.recClosure id g.group env)) ++ env

theorem letRec_preserves_semantics (g : SharedEnv) (decode : Value → RuntimeValue)
    (gen : GenTable) (arg : RuntimeValue) (k : List Frame) {id : LocalId}
    (body : recursiveBody g.group selected = some (.lam id rhs)) :
    MachineStep gen (.apply (.recClosure selected g.group (g.captures decode)) arg k)
      (.eval rhs ((id, arg) :: lifted g decode) k) := by
  have unroll : lifted g decode = recursiveEnv g.group (g.captures decode) := by
    have load : (g.external.map Prod.fst).zip (g.fields.map fun x => decode (eraseTree x)) =
        g.captures decode := by
      simp [SharedEnv.fields, SharedEnv.captures, List.zip_map', Function.comp_def]
    simp only [lifted, load, recursiveEnv]
    generalize g.group = group
    generalize g.captures decode = env
    suffices ∀ (bs : List ErasedRecBinding) (acc : RuntimeEnv),
        (bs.reverse.map fun (.mk i _) => (i, RuntimeValue.recClosure i group env)) ++ acc =
        bs.foldl (fun a (.mk i _) => (i, .recClosure i group env) :: a) acc from this _ _
    intro bs acc
    induction bs generalizing acc with
    | nil => rfl
    | cons b bs ih => cases b; simp [-List.map_reverse]; exact ih _
  rw [unroll]
  exact .applyRecursive body

private def sample : State :=
  ⟨.reset (.pack true 0 8 .ret), ⟨nodes (.node 3 7 []), fun i => if i = 3 then 1 else 0⟩,
    ⟨[.node 3 7 []], none⟩⟩

theorem example_unique_reuse :
    Checked 0 sample ∧ StoreWF sample.store sample.env ∧
    (steps 2 sample).store.read (.slot 3) = some ⟨1, false, 8, []⟩ := by
  refine ⟨by simp [Checked, sample, borrowCheck], ⟨⟨?_, ?_⟩, ?_, ?_⟩, ?_⟩
  · simp [sample, Coherent, Env.live, nodes]
  · simp [sample, Env.reserved]
  · simp [sample, Env.layout, Env.reserved, Env.live, nodes, List.eraseDups_cons]
  · intro i
    simp [sample, refs, Env.reserved, nodes, ref]
    rw [List.count_cons]
    simp only [List.count_nil, Nat.zero_add, beq_iff_eq, RVal.ptr.injEq, Loc.slot.injEq]
    split <;> split <;> omega
  simp [steps, step, sample, State.move, reuse, reset, Env.reserved, ref, Store.read,
    update, refs, Env.layout, Env.live, nodes, List.eraseDups_cons]

theorem example_trap_no_leak :
    let m := {sample with code := .inc 0 (.call ⟨1, [0], fun _ => .error "trap", 1⟩ (.dec .ret))}
    Checked 0 m ∧ (steps 2 m).code = .trap "trap" ∧ (steps 2 m).store.heap = [] := by
  refine ⟨?_, rfl, rfl⟩
  simp [Checked, borrowCheck, sample]

theorem example_shared_immortal_not_reused :
    let s := (step {sample with code := .inc 0 .ret}).store
    s.rc 3 = 2 ∧ reset s (.ptr (.slot 3)) = none ∧ reset s (.ptr (.static 7)) = none := by
  simp [step, sample, State.move, reset, ref, update, refs, Env.layout, Env.live,
    Env.reserved, nodes, List.eraseDups_cons]

end
end GneissCore.Perceus
