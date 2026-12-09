//! The rational operations: union, concatenation, closure, projection,
//! inversion, and reversal.
//!
//! Each operation has a plain form returning the machine and a
//! `_with_provenance` form that also returns a [`Provenance`] relating
//! every output state, arc, and final weight to the operands (the
//! *leaves*, numbered in argument order). The constructions are those of
//! OpenFst, so the machines have the same states and arcs in the same
//! order.
//!
//! | Operation | Relation | Item |
//! | --- | --- | --- |
//! | Union | $`T_1(x, y) \oplus T_2(x, y)`$ | [`union`] |
//! | Concatenation | $`\bigoplus_{x = x_1 x_2, y = y_1 y_2} T_1(x_1, y_1) \otimes T_2(x_2, y_2)`$ | [`concat()`] |
//! | Kleene star | $`\bigoplus_{n \ge 0} T^n`$ | [`closure`] |
//! | Kleene plus | $`\bigoplus_{n \ge 1} T^n`$ | [`closure_plus`] |
//! | Projection | $`T'(x, x) = \bigoplus_y T(x, y)`$ (input) | [`project`] |
//! | Inversion | $`T'(y, x) = T(x, y)`$ | [`invert`] |
//! | Reversal | $`T'(x^R, y^R) = T(x, y)`$ | [`reverse`] |
//!
//! # Examples
//!
//! ```
//! use arcweight::prelude::*;
//! use arcweight::algorithms::rational::union_with_provenance;
//!
//! # fn main() -> arcweight::Result<()> {
//! let mut a = VectorFst::<LogWeight>::new();
//! let s = a.add_state();
//! a.set_start(s);
//! a.set_final(s, LogWeight::one());
//!
//! let (u, prov): (VectorFst<LogWeight>, _) = union_with_provenance(&a, &a)?;
//! // A new start state 0, then the states of each operand.
//! assert_eq!(u.num_states(), 3);
//! assert_eq!(prov.leaf_states(1), &[0, NO_STATE_ID]);
//! assert_eq!(prov.leaf_states(2), &[NO_STATE_ID, 0]);
//! # Ok(())
//! # }
//! ```

use crate::Result;
use crate::algorithms::compose::{ArcRef, Provenance, WeightSource};
use crate::arc::Arc;
use crate::fst::{Fst, Label, MutableFst, NO_STATE_ID, StateId};
use crate::semiring::{Reversible, Semiring};

/// A machine under construction together with its provenance.
struct Draft<W: Semiring> {
    num_leaves: usize,
    start: Option<StateId>,
    states: Vec<DraftState<W>>,
}

struct DraftState<W: Semiring> {
    leaves: Vec<StateId>,
    final_weight: Option<W>,
    final_sources: Vec<(usize, StateId)>,
    arcs: Vec<(Arc<W>, Vec<(usize, WeightSource)>)>,
}

impl<W: Semiring> Draft<W> {
    fn new(num_leaves: usize) -> Self {
        Draft {
            num_leaves,
            start: None,
            states: Vec::new(),
        }
    }

    /// Adds a state standing for `state` of `leaf`, or for no leaf state.
    fn add_state(&mut self, leaf: Option<(usize, StateId)>) -> StateId {
        let mut leaves = vec![NO_STATE_ID; self.num_leaves];
        if let Some((l, s)) = leaf {
            leaves[l] = s;
        }
        self.states.push(DraftState {
            leaves,
            final_weight: None,
            final_sources: Vec::new(),
            arcs: Vec::new(),
        });
        (self.states.len() - 1) as StateId
    }

    fn set_final(&mut self, s: StateId, w: W, sources: Vec<(usize, StateId)>) {
        let st = &mut self.states[s as usize];
        st.final_weight = Some(w);
        st.final_sources = sources;
    }

    fn add_arc(&mut self, s: StateId, arc: Arc<W>, sources: Vec<(usize, WeightSource)>) {
        self.states[s as usize].arcs.push((arc, sources));
    }

    fn finish<M: MutableFst<W> + Default>(self) -> (M, Provenance) {
        let mut out = M::default();
        let mut prov = Provenance::new(self.num_leaves, 0);
        out.reserve_states(self.states.len());
        for _ in 0..self.states.len() {
            out.add_state();
        }
        for (i, mut st) in self.states.into_iter().enumerate() {
            let s = i as StateId;
            if let Some(w) = st.final_weight {
                if !Semiring::is_zero(&w) {
                    out.set_final(s, w);
                } else {
                    st.final_sources.clear();
                }
            }
            prov.push_state(&st.leaves, &[], &mut st.final_sources);
            out.reserve_arcs(s, st.arcs.len());
            for (arc, mut sources) in st.arcs {
                out.add_arc(s, arc);
                prov.push_arc(&mut sources);
            }
        }
        if let Some(s) = self.start {
            out.set_start(s);
        }
        (out, prov)
    }
}

fn arc_source(leaf: usize, state: StateId, position: usize) -> Vec<(usize, WeightSource)> {
    vec![(
        leaf,
        WeightSource::Arc(ArcRef {
            state,
            position: position as u32,
        }),
    )]
}

/// Copies the states and arcs of `fst` into `draft` as leaf `leaf`,
/// relabeling each arc with `relabel`. Returns the output id of state 0;
/// state `q` becomes `base + q`. Final weights are copied when
/// `keep_finals` is set.
fn copy_leaf<W, F>(
    draft: &mut Draft<W>,
    fst: &F,
    leaf: usize,
    keep_finals: bool,
    relabel: impl Fn(Label, Label) -> (Label, Label),
) -> StateId
where
    W: Semiring,
    F: Fst<W>,
{
    let base = draft.states.len() as StateId;
    for q in fst.states() {
        draft.add_state(Some((leaf, q)));
    }
    for q in fst.states() {
        if keep_finals {
            if let Some(w) = fst.final_weight(q) {
                draft.set_final(base + q, w.clone(), vec![(leaf, q)]);
            }
        }
        for (p, arc) in fst.arcs(q).enumerate() {
            let (i, o) = relabel(arc.ilabel, arc.olabel);
            draft.add_arc(
                base + q,
                Arc::new(i, o, arc.weight, base + arc.nextstate),
                arc_source(leaf, q, p),
            );
        }
    }
    base
}

/// Returns the union of two machines with its provenance.
///
/// The result has a new start state 0 with epsilon arcs of weight one to
/// the start states of `left` (whose states follow, from 1) and `right`
/// (whose states follow those of `left`). A missing start state gets no
/// arc. The weight of a pair is the sum of its weights in the operands.
///
/// # Semiring requirements
///
/// None.
///
/// # Complexity
///
/// $`O(V_1 + V_2 + E_1 + E_2)`$ time and space.
///
/// # Errors
///
/// Returns [`Error::IncompatibleSymbols`](crate::Error::IncompatibleSymbols)
/// when the operands' input tables or output tables are incompatible (see
/// [the rules](crate::algorithms#symbol-tables)); the result has, per tape,
/// the first operand's table, or the second's when the first has none.
pub fn union_with_provenance<W, F1, F2, M>(left: &F1, right: &F2) -> Result<(M, Provenance)>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
{
    two_tables("union", left, right)?;
    let mut d = Draft::new(2);
    let start = d.add_state(None);
    d.start = Some(start);
    let b1 = copy_leaf(&mut d, left, 0, true, |i, o| (i, o));
    let b2 = copy_leaf(&mut d, right, 1, true, |i, o| (i, o));
    if let Some(s) = left.start() {
        d.add_arc(start, Arc::epsilon(W::one(), b1 + s), Vec::new());
    }
    if let Some(s) = right.start() {
        d.add_arc(start, Arc::epsilon(W::one(), b2 + s), Vec::new());
    }
    let (mut m, p): (M, Provenance) = d.finish();
    first_tables(left, right, &mut m);
    Ok((m, p))
}

/// Returns the union of two machines. See [`union_with_provenance`].
///
/// # Errors
///
/// Returns [`Error::IncompatibleSymbols`](crate::Error::IncompatibleSymbols)
/// when the operands' input tables or output tables are incompatible (see
/// [the rules](crate::algorithms#symbol-tables)); the result has, per tape,
/// the first operand's table, or the second's when the first has none.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
///
/// # fn main() -> arcweight::Result<()> {
/// let mut a = VectorFst::<ProbabilityWeight>::new();
/// let s = a.add_state();
/// a.set_start(s);
/// a.set_final(s, ProbabilityWeight::new(0.25));
/// let u: VectorFst<ProbabilityWeight> = union(&a, &a)?;
/// // The empty string pair now has weight 0.25 + 0.25 over two paths.
/// assert_eq!(u.num_states(), 3);
/// assert_eq!(u.num_arcs(0), 2);
/// # Ok(())
/// # }
/// ```
pub fn union<W, F1, F2, M>(left: &F1, right: &F2) -> Result<M>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
{
    Ok(union_with_provenance(left, right)?.0)
}

/// Returns the concatenation of two machines with its provenance.
///
/// The states of `left` come first, then those of `right`. Each final
/// state `q` of `left` gets an epsilon arc to the start state of `right`
/// whose weight is `left`'s final weight at `q` (its provenance lists that
/// final weight), and only the final states of `right` are final. When
/// either operand has no start state the result has no start state.
///
/// # Semiring requirements
///
/// None.
///
/// # Complexity
///
/// $`O(V_1 + V_2 + E_1 + E_2)`$ time and space.
///
/// # Errors
///
/// Returns [`Error::IncompatibleSymbols`](crate::Error::IncompatibleSymbols)
/// when the operands' input tables or output tables are incompatible (see
/// [the rules](crate::algorithms#symbol-tables)); the result has, per tape,
/// the first operand's table, or the second's when the first has none.
pub fn concat_with_provenance<W, F1, F2, M>(left: &F1, right: &F2) -> Result<(M, Provenance)>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
{
    two_tables("concat", left, right)?;
    let mut d = Draft::new(2);
    let b1 = copy_leaf(&mut d, left, 0, false, |i, o| (i, o));
    let b2 = copy_leaf(&mut d, right, 1, true, |i, o| (i, o));
    if let (Some(s1), Some(s2)) = (left.start(), right.start()) {
        d.start = Some(b1 + s1);
        for q in left.states() {
            if let Some(w) = left.final_weight(q) {
                d.add_arc(
                    b1 + q,
                    Arc::epsilon(w.clone(), b2 + s2),
                    vec![(0, WeightSource::Final(q))],
                );
            }
        }
    } else {
        // No accepting path: keep the states but drop every final weight.
        for st in &mut d.states {
            st.final_weight = None;
            st.final_sources.clear();
        }
    }
    let (mut m, p): (M, Provenance) = d.finish();
    first_tables(left, right, &mut m);
    Ok((m, p))
}

/// Returns the concatenation of two machines. See
/// [`concat_with_provenance`].
///
/// # Errors
///
/// Returns [`Error::IncompatibleSymbols`](crate::Error::IncompatibleSymbols)
/// when the operands' input tables or output tables are incompatible (see
/// [the rules](crate::algorithms#symbol-tables)); the result has, per tape,
/// the first operand's table, or the second's when the first has none.
pub fn concat<W, F1, F2, M>(left: &F1, right: &F2) -> Result<M>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
{
    Ok(concat_with_provenance(left, right)?.0)
}

fn closure_impl<W, F, M>(fst: &F, star: bool) -> Result<(M, Provenance)>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let mut d = Draft::new(1);
    let Some(s0) = fst.start() else {
        if star {
            // The star of the empty relation is the empty pair with weight one.
            let s = d.add_state(None);
            d.set_final(s, W::one(), Vec::new());
            d.start = Some(s);
        }
        return Ok(d.finish());
    };
    let base = if star {
        let s = d.add_state(None);
        d.set_final(s, W::one(), Vec::new());
        d.start = Some(s);
        1
    } else {
        d.start = Some(s0);
        0
    };
    let b = copy_leaf(&mut d, fst, 0, true, |i, o| (i, o));
    debug_assert_eq!(b, base);
    for q in fst.states() {
        if let Some(w) = fst.final_weight(q) {
            d.add_arc(
                b + q,
                Arc::epsilon(w.clone(), b + s0),
                vec![(0, WeightSource::Final(q))],
            );
        }
    }
    if star {
        d.add_arc(0, Arc::epsilon(W::one(), b + s0), Vec::new());
    }
    Ok(d.finish())
}

/// Returns the Kleene star of a machine with its provenance.
///
/// The result has a new start state 0, final with weight one, with an
/// epsilon arc of weight one to the old start state; the old states follow
/// from 1 and keep their final weights; and each final state `q` gets an
/// epsilon arc back to the old start state whose weight is the final weight
/// at `q`. This is OpenFst's construction.
///
/// When the machine accepts the empty string pair, the result has an
/// epsilon cycle and the star's path sums exist only in semirings where
/// that cycle's closure does (k-closed semirings, or weights below one in
/// the probability semiring).
///
/// # Semiring requirements
///
/// None for the construction.
///
/// # Complexity
///
/// $`O(V + E)`$ time and space.
///
/// # Errors
///
/// None at present.
pub fn closure_with_provenance<W, F, M>(fst: &F) -> Result<(M, Provenance)>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let (mut m, p): (M, Provenance) = closure_impl(fst, true)?;
    crate::utils::copy_symbols(fst, &mut m);
    Ok((m, p))
}

/// Returns the Kleene star of a machine. See [`closure_with_provenance`].
///
/// # Errors
///
/// None at present.
pub fn closure<W, F, M>(fst: &F) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> { Ok(closure_impl(fst, true)?.0) })();
    crate::utils::with_symbols(fst, result)
}

/// Returns the Kleene plus of a machine with its provenance.
///
/// The states are those of the machine, in order, with their final
/// weights; each final state `q` gets an epsilon arc back to the start
/// state whose weight is the final weight at `q`.
///
/// # Semiring requirements
///
/// None for the construction (see [`closure_with_provenance`] on epsilon
/// cycles).
///
/// # Complexity
///
/// $`O(V + E)`$ time and space.
///
/// # Errors
///
/// None at present.
pub fn closure_plus_with_provenance<W, F, M>(fst: &F) -> Result<(M, Provenance)>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let (mut m, p): (M, Provenance) = closure_impl(fst, false)?;
    crate::utils::copy_symbols(fst, &mut m);
    Ok((m, p))
}

/// Returns the Kleene plus of a machine. See
/// [`closure_plus_with_provenance`].
///
/// # Errors
///
/// None at present.
pub fn closure_plus<W, F, M>(fst: &F) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> { Ok(closure_impl(fst, false)?.0) })();
    crate::utils::with_symbols(fst, result)
}

/// The tape a projection keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectTape {
    /// Keep input labels: the result maps `x` to `x` with weight
    /// $`\bigoplus_y T(x, y)`$.
    Input,
    /// Keep output labels.
    Output,
}

/// Returns the projection of a machine onto one tape, with its provenance.
///
/// Every arc keeps its weight, target, and the label of the kept tape on
/// both tapes; states, final weights, and arc order are unchanged.
///
/// # Semiring requirements
///
/// None.
///
/// # Complexity
///
/// $`O(V + E)`$ time and space.
///
/// # Errors
///
/// None at present.
pub fn project_with_provenance<W, F, M>(fst: &F, tape: ProjectTape) -> Result<(M, Provenance)>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let mut d = Draft::new(1);
    let b = match tape {
        ProjectTape::Input => copy_leaf(&mut d, fst, 0, true, |i, _| (i, i)),
        ProjectTape::Output => copy_leaf(&mut d, fst, 0, true, |_, o| (o, o)),
    };
    d.start = fst.start().map(|s| b + s);
    let (mut m, p): (M, Provenance) = d.finish();
    let table = match tape {
        ProjectTape::Input => fst.input_symbols(),
        ProjectTape::Output => fst.output_symbols(),
    };
    m.set_input_symbols(table.cloned());
    m.set_output_symbols(table.cloned());
    Ok((m, p))
}

/// Returns the projection of a machine onto one tape. See
/// [`project_with_provenance`].
///
/// # Errors
///
/// None at present.
pub fn project<W, F, M>(fst: &F, tape: ProjectTape) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    Ok(project_with_provenance(fst, tape)?.0)
}

/// Returns the inversion of a machine (input and output labels swapped),
/// with its provenance. States, weights, and arc order are unchanged.
///
/// # Semiring requirements
///
/// None.
///
/// # Complexity
///
/// $`O(V + E)`$ time and space.
///
/// # Errors
///
/// None at present.
pub fn invert_with_provenance<W, F, M>(fst: &F) -> Result<(M, Provenance)>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let mut d = Draft::new(1);
    let b = copy_leaf(&mut d, fst, 0, true, |i, o| (o, i));
    d.start = fst.start().map(|s| b + s);
    let (mut m, p): (M, Provenance) = d.finish();
    m.set_input_symbols(fst.output_symbols().cloned());
    m.set_output_symbols(fst.input_symbols().cloned());
    Ok((m, p))
}

/// Returns the inversion of a machine. See [`invert_with_provenance`].
///
/// # Errors
///
/// None at present.
pub fn invert<W, F, M>(fst: &F) -> Result<M>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    Ok(invert_with_provenance(fst)?.0)
}

/// Returns the reversal of a machine with its provenance.
///
/// The result is weighted in the reverse semiring `W::Reverse` (see
/// [`Reversible`]): every weight `w` becomes `w.reverse()`, so a path
/// read backwards has weight $`w_n^R \otimes \cdots \otimes w_1^R = (w_1
/// \otimes \cdots \otimes w_n)^R`$. For a commutative semiring the reverse
/// is the semiring itself and the map is the identity.
///
/// The result has a new start state 0, and state `q` of the machine becomes
/// state `q + 1`. Each arc from `p` to `q` becomes an arc from `q + 1` to
/// `p + 1` with the same labels and the reversed weight; state 0 gets an
/// epsilon arc to `q + 1` for every final state `q`, weighted by the
/// reversed final weight at `q`; and the old start state is final with
/// weight one. Arcs of a state appear in the order of the machine's states
/// and arcs that produce them. This is OpenFst's `Reverse`.
///
/// The provenance's weight law holds after mapping each listed leaf weight
/// through [`Reversible::reverse`] and multiplying in the reverse
/// semiring.
///
/// # Semiring requirements
///
/// [`Reversible`].
///
/// # Complexity
///
/// $`O(V + E)`$ time and space.
///
/// # Errors
///
/// None at present.
pub fn reverse_with_provenance<W, F, M>(fst: &F) -> Result<(M, Provenance)>
where
    W: Reversible,
    F: Fst<W>,
    M: MutableFst<W::Reverse> + Default,
{
    let mut d = Draft::<W::Reverse>::new(1);
    let start = d.add_state(None);
    d.start = Some(start);
    for q in fst.states() {
        d.add_state(Some((0, q)));
    }
    for q in fst.states() {
        if let Some(w) = fst.final_weight(q) {
            d.add_arc(
                start,
                Arc::epsilon(w.reverse(), q + 1),
                vec![(0, WeightSource::Final(q))],
            );
        }
    }
    for p in fst.states() {
        for (pos, arc) in fst.arcs(p).enumerate() {
            d.add_arc(
                arc.nextstate + 1,
                Arc::new(arc.ilabel, arc.olabel, arc.weight.reverse(), p + 1),
                arc_source(0, p, pos),
            );
        }
    }
    if let Some(s) = fst.start() {
        d.set_final(s + 1, <W::Reverse as num_traits::One>::one(), Vec::new());
    }
    let (mut m, p): (M, Provenance) = d.finish();
    m.set_input_symbols(fst.input_symbols().cloned());
    m.set_output_symbols(fst.output_symbols().cloned());
    Ok((m, p))
}

/// Returns the reversal of a machine. See [`reverse_with_provenance`].
///
/// # Errors
///
/// None at present.
pub fn reverse<W, F, M>(fst: &F) -> Result<M>
where
    W: Reversible,
    F: Fst<W>,
    M: MutableFst<W::Reverse> + Default,
{
    #[allow(
        clippy::redundant_closure_call,
        reason = "the closure gives the body's early returns one exit, where the result receives its symbol tables"
    )]
    let result = (|| -> Result<M> { Ok(reverse_with_provenance(fst)?.0) })();
    crate::utils::with_symbols(fst, result)
}

/// Refuses operands of a union or concatenation whose tables differ on a
/// tape (OpenFst's rule for `Union` and `Concat`).
fn two_tables<W: Semiring, F1: Fst<W>, F2: Fst<W>>(
    algorithm: &'static str,
    left: &F1,
    right: &F2,
) -> Result<()> {
    crate::utils::check_symbols(
        algorithm,
        "the input symbol tables of the operands differ",
        left.input_symbols(),
        right.input_symbols(),
    )?;
    crate::utils::check_symbols(
        algorithm,
        "the output symbol tables of the operands differ",
        left.output_symbols(),
        right.output_symbols(),
    )
}

/// Gives the result of a union or concatenation, per tape, the first
/// operand's table, or the second's when the first has none.
fn first_tables<W: Semiring, F1: Fst<W>, F2: Fst<W>, M: MutableFst<W>>(
    left: &F1,
    right: &F2,
    m: &mut M,
) {
    m.set_input_symbols(crate::utils::first_symbols(
        left.input_symbols(),
        right.input_symbols(),
    ));
    m.set_output_symbols(crate::utils::first_symbols(
        left.output_symbols(),
        right.output_symbols(),
    ));
}
