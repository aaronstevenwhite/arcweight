//! The product construction shared by eager and on-demand composition.

use super::filter::{ComposeFilter, Move, StateView};
use super::source::{ArcRef, ArcSource};
use super::special::{Lookup, MatchSide, Special, SpecialMatcher, failure_final, special_hits};
use crate::arc::Arc;
use crate::fst::{Label, StateId};
use crate::semiring::Semiring;
use crate::{Error, Result};
use rustc_hash::FxHashMap;
use std::borrow::Cow;

/// How composition finds the right machine's arcs whose input label equals
/// a given label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatcherKind {
    /// Binary search when a state's arcs are sorted by input label;
    /// otherwise a sorted index of the state's arcs, built on the state's
    /// first visit and kept for the rest of the composition.
    #[default]
    Auto,
    /// Binary search only. Every visited state of the right machine must
    /// have its arcs sorted by input label (as after
    /// [`arc_sort`](crate::algorithms::arc_sort) with
    /// [`ArcSortType::ByInput`](crate::algorithms::ArcSortType::ByInput));
    /// composition refuses an unsorted state with
    /// [`Error::Precondition`].
    Sorted,
}

/// How composition matches: the matcher kind and the special label, if
/// any.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Matching {
    pub kind: MatcherKind,
    pub special: Option<Special>,
}

/// Arcs of one operand followed through failure arcs: the operand (0 for
/// left, 1 for right) and its arcs, the failure arcs first.
pub(crate) type Chain = (u8, Box<[ArcRef]>);

/// The arcs and final weight of one expanded composed state, with the
/// position of the arc each operand followed (`None` when it stayed).
#[derive(Debug, Clone)]
pub(crate) struct Expansion<W: Semiring> {
    pub final_weight: Option<W>,
    pub arcs: Vec<Arc<W>>,
    pub sources: Vec<(Option<u32>, Option<u32>)>,
    /// For arcs matched through failure arcs, by arc index (ascending): the
    /// arcs of the matched operand they followed, in place of its position.
    pub chains: Vec<(u32, Chain)>,
    /// When the final weight followed failure arcs: those arcs, and the
    /// final state of the matched operand they reached.
    pub final_chain: Option<(Chain, StateId)>,
}

impl<W: Semiring> Expansion<W> {
    /// Calls `visit(operand, arc)` for every operand arc that arc `i`
    /// followed, left operand first, from composed state `(s1, s2)`.
    pub(crate) fn arc_refs(
        &self,
        i: usize,
        (s1, s2): (StateId, StateId),
        mut visit: impl FnMut(usize, ArcRef) -> Result<()>,
    ) -> Result<()> {
        let chain = self
            .chains
            .binary_search_by_key(&(i as u32), |c| c.0)
            .ok()
            .map(|k| &self.chains[k].1);
        let (p1, p2) = self.sources[i];
        for (op, (p, state)) in [(p1, s1), (p2, s2)].into_iter().enumerate() {
            match chain {
                Some((o, refs)) if *o as usize == op => {
                    for &r in refs.iter() {
                        visit(op, r)?;
                    }
                }
                _ => {
                    if let Some(position) = p {
                        visit(op, ArcRef { state, position })?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns the operand states whose final weights multiply into the
    /// final weight of composed state `(s1, s2)`, and the failure arcs
    /// followed to reach one of them (operand, arcs).
    pub(crate) fn final_states(
        &self,
        (s1, s2): (StateId, StateId),
    ) -> ([StateId; 2], Option<&Chain>) {
        match &self.final_chain {
            Some((c, end)) if c.0 == 0 => ([*end, s2], Some(c)),
            Some((c, end)) => ([s1, *end], Some(c)),
            None => ([s1, s2], None),
        }
    }
}

/// The table of composed states: component states and interned filter
/// states.
#[derive(Debug)]
pub(crate) struct StateTable<FS> {
    pub tuples: Vec<(StateId, StateId, u32)>,
    index: FxHashMap<(StateId, StateId, u32), StateId>,
    pub filter_states: Vec<FS>,
    filter_index: FxHashMap<FS, u32>,
    max_states: Option<usize>,
    /// Moves examined so far, and the budget for them.
    pub work: usize,
    max_work: Option<usize>,
    algorithm: &'static str,
}

impl<FS: Clone + Eq + std::hash::Hash> StateTable<FS> {
    fn new(max_states: Option<usize>, algorithm: &'static str) -> Self {
        StateTable {
            tuples: Vec::new(),
            index: FxHashMap::default(),
            filter_states: Vec::new(),
            filter_index: FxHashMap::default(),
            max_states,
            work: 0,
            max_work: None,
            algorithm,
        }
    }

    /// Charges `n` examined moves against the work budget.
    fn charge(&mut self, n: usize) -> Result<()> {
        self.work += n;
        match self.max_work {
            Some(limit) if self.work > limit => Err(Error::WorkBudgetExceeded {
                algorithm: self.algorithm,
                limit,
            }),
            _ => Ok(()),
        }
    }

    fn intern_filter(&mut self, fs: FS) -> u32 {
        if let Some(&i) = self.filter_index.get(&fs) {
            return i;
        }
        let i = self.filter_states.len() as u32;
        self.filter_states.push(fs.clone());
        self.filter_index.insert(fs, i);
        i
    }

    fn find_or_add(&mut self, s1: StateId, s2: StateId, fs: FS) -> Result<StateId> {
        let fi = self.intern_filter(fs);
        let key = (s1, s2, fi);
        if let Some(&s) = self.index.get(&key) {
            return Ok(s);
        }
        let n = self.tuples.len();
        if let Some(limit) = self.max_states {
            if n >= limit {
                return Err(Error::BudgetExceeded {
                    algorithm: self.algorithm,
                    limit,
                });
            }
        }
        if n >= StateId::MAX as usize {
            return Err(Error::BudgetExceeded {
                algorithm: self.algorithm,
                limit: StateId::MAX as usize,
            });
        }
        let s = n as StateId;
        self.tuples.push(key);
        self.index.insert(key, s);
        Ok(s)
    }
}

/// The product construction over two arc sources and a filter.
#[derive(Debug)]
pub(crate) struct Engine<W: Semiring, A, B, F: ComposeFilter<W>> {
    pub left: A,
    pub right: B,
    filter: F,
    matcher: Matching,
    pub table: StateTable<F::State>,
    /// Sorted-by-input-label permutations of unsorted right states.
    index_cache: FxHashMap<StateId, Box<[u32]>>,
    _weight: std::marker::PhantomData<W>,
}

/// Checks that the semiring is commutative, which composition requires.
pub(crate) fn require_commutative<W: Semiring>(algorithm: &'static str) -> Result<()> {
    if W::properties().commutative {
        Ok(())
    } else {
        Err(Error::SemiringRequirement {
            algorithm,
            requirement: "commutative",
        })
    }
}

impl<W, A, B, F> Engine<W, A, B, F>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    F: ComposeFilter<W>,
{
    /// Prepares the construction and creates the start state, if both
    /// operands have one.
    pub fn new(
        left: A,
        right: B,
        mut filter: F,
        matcher: MatcherKind,
        max_states: Option<usize>,
        algorithm: &'static str,
        check_symbols: bool,
    ) -> Result<Self> {
        require_commutative::<W>(algorithm)?;
        if check_symbols {
            crate::utils::check_symbols(
                algorithm,
                "the output symbol table of the left operand differs from the input symbol \
                 table of the right operand (set ComposeOptions::check_symbols to false to \
                 compose anyway)",
                left.output_symbols(),
                right.input_symbols(),
            )?;
        }
        filter.prepare(&left, &right)?;
        let mut table = StateTable::new(max_states, algorithm);
        if let (Some(s1), Some(s2)) = (left.start()?, right.start()?) {
            let fs = filter.start();
            table.find_or_add(s1, s2, fs)?;
        }
        Ok(Engine {
            left,
            right,
            filter,
            matcher: Matching {
                kind: matcher,
                special: None,
            },
            table,
            index_cache: FxHashMap::default(),
            _weight: std::marker::PhantomData,
        })
    }

    /// Gives `out` the composition's symbol tables: the left operand's input
    /// table and the right operand's output table.
    pub fn set_symbols<M: crate::fst::MutableFst<W>>(&self, out: &mut M) {
        out.set_input_symbols(self.left.input_symbols().cloned());
        out.set_output_symbols(self.right.output_symbols().cloned());
    }

    /// The left operand's input symbol table.
    pub fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.left.input_symbols()
    }

    /// The right operand's output symbol table.
    pub fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.right.output_symbols()
    }

    /// Sets the special label (see
    /// [`ComposeOptions::special`](super::ComposeOptions::special)), checking
    /// it against the operand that carries it and the filter.
    pub fn with_special(mut self, special: Option<SpecialMatcher>) -> Result<Self> {
        let Some(m) = special else {
            return Ok(self);
        };
        let algorithm = self.table.algorithm;
        if !self.filter.admits_special_matching() {
            return Err(Error::Precondition {
                algorithm,
                message: "the filter looks ahead in the operands by label, which a special \
                          (sigma, rho, or phi) label would make unsound; use a sequence, \
                          alternative-sequence, or match filter"
                    .into(),
            });
        }
        let sp = match m.side {
            MatchSide::Right => Special::resolve(&m, &self.right, algorithm)?,
            MatchSide::Left => Special::resolve(&m, &self.left, algorithm)?,
        };
        self.matcher.special = Some(sp);
        Ok(self)
    }

    /// Sets the work budget (see [`ComposeOptions::max_work`](super::ComposeOptions::max_work)).
    pub fn with_max_work(mut self, max_work: Option<usize>) -> Self {
        self.table.max_work = max_work;
        self
    }

    /// Returns the states created and moves examined so far.
    pub fn stats(&self) -> super::ComposeStats {
        super::ComposeStats {
            visited_states: self.table.tuples.len(),
            examined_arcs: self.table.work,
        }
    }

    /// Returns whether the filter rewrites weights.
    pub fn reweights(&self) -> bool {
        self.filter.reweights()
    }

    /// Returns the start state: 0 when both operands have a start state.
    pub fn start(&self) -> Option<StateId> {
        (!self.table.tuples.is_empty()).then_some(0)
    }

    /// Returns the number of composed states discovered so far.
    pub fn num_states(&self) -> usize {
        self.table.tuples.len()
    }

    /// Expands composed state `s`, adding newly reached states to the
    /// table.
    pub fn expand(&mut self, s: StateId) -> Result<Expansion<W>> {
        let (s1, s2, fi) =
            *self.table.tuples.get(s as usize).ok_or_else(|| {
                Error::InvalidOperation(format!("composed state {s} does not exist"))
            })?;
        let fs = self.table.filter_states[fi as usize].clone();
        let moves = compute_moves(
            &self.left,
            &self.right,
            &mut self.filter,
            self.matcher,
            Some(&mut self.index_cache),
            (s1, s2),
            &fs,
        )?;
        self.intern(moves)
    }

    /// Adds the targets of computed moves to the table, in order, and
    /// returns the expansion.
    pub(crate) fn intern(&mut self, moves: Moves<W, F::State>) -> Result<Expansion<W>> {
        self.table.charge(moves.examined)?;
        let mut out = Expansion {
            final_weight: moves.final_weight,
            arcs: Vec::with_capacity(moves.pending.len()),
            sources: Vec::with_capacity(moves.pending.len()),
            chains: Vec::new(),
            final_chain: moves.final_chain,
        };
        for p in moves.pending {
            let ((t1, t2, fs), rest) = p.split();
            let t = self.table.find_or_add(t1, t2, fs)?;
            out.push(rest, t);
        }
        Ok(out)
    }

    /// Like [`Self::intern`], but drops a move whose target would exceed the
    /// state budget instead of failing; returns whether any move was dropped.
    pub(crate) fn intern_truncating(
        &mut self,
        moves: Moves<W, F::State>,
    ) -> Result<(Expansion<W>, bool)> {
        self.table.charge(moves.examined)?;
        let mut out = Expansion {
            final_weight: moves.final_weight,
            arcs: Vec::with_capacity(moves.pending.len()),
            sources: Vec::with_capacity(moves.pending.len()),
            chains: Vec::new(),
            final_chain: moves.final_chain,
        };
        let mut dropped = false;
        for p in moves.pending {
            let ((t1, t2, fs), rest) = p.split();
            match self.table.find_or_add(t1, t2, fs) {
                Ok(t) => out.push(rest, t),
                Err(Error::BudgetExceeded { .. }) => dropped = true,
                Err(e) => return Err(e),
            }
        }
        Ok((out, dropped))
    }

    /// Returns the moves of composed state `s` without numbering targets.
    pub(crate) fn moves(&mut self, s: StateId) -> Result<Moves<W, F::State>> {
        let (s1, s2, fs) = self.tuple(s);
        compute_moves(
            &self.left,
            &self.right,
            &mut self.filter,
            self.matcher,
            Some(&mut self.index_cache),
            (s1, s2),
            &fs,
        )
    }

    /// Returns the component states and filter state of composed state `s`.
    pub(crate) fn tuple(&self, s: StateId) -> (StateId, StateId, F::State) {
        let (s1, s2, fi) = self.table.tuples[s as usize];
        (s1, s2, self.table.filter_states[fi as usize].clone())
    }

    /// Returns the filter, matcher, and operands, for computing moves
    /// outside the engine.
    pub(crate) fn parts(&self) -> (&A, &B, &F, Matching) {
        (&self.left, &self.right, &self.filter, self.matcher)
    }
}

impl<W: Semiring> Expansion<W> {
    /// Appends the arc of an admitted move, `p` without its target, whose
    /// target state is `t`.
    fn push(&mut self, p: Admitted<W>, t: StateId) {
        let Admitted {
            ilabel,
            olabel,
            weight,
            sources,
            chain,
        } = p;
        if let Some(c) = chain {
            self.chains.push((self.arcs.len() as u32, c));
        }
        self.arcs.push(Arc::new(ilabel, olabel, weight, t));
        self.sources.push(sources);
    }
}

/// An admitted move apart from its target.
struct Admitted<W> {
    ilabel: Label,
    olabel: Label,
    weight: W,
    sources: (Option<u32>, Option<u32>),
    chain: Option<Chain>,
}

impl<W, FS> Pending<W, FS> {
    /// Splits the move into its target and the rest.
    fn split(self) -> ((StateId, StateId, FS), Admitted<W>) {
        (
            self.target,
            Admitted {
                ilabel: self.ilabel,
                olabel: self.olabel,
                weight: self.weight,
                sources: self.sources,
                chain: self.chain,
            },
        )
    }
}

/// One admitted move whose target state is not yet numbered.
#[derive(Debug, Clone)]
pub(crate) struct Pending<W, FS> {
    ilabel: Label,
    olabel: Label,
    weight: W,
    target: (StateId, StateId, FS),
    sources: (Option<u32>, Option<u32>),
    chain: Option<Chain>,
}

/// The admitted moves and final weight of one composed state.
#[derive(Debug, Clone)]
pub(crate) struct Moves<W, FS> {
    final_weight: Option<W>,
    final_chain: Option<(Chain, StateId)>,
    pending: Vec<Pending<W, FS>>,
    /// Moves offered to the filter, admitted or not.
    examined: usize,
}

/// Computes the moves of composed state `(s1, s2)` in filter state `fs`.
/// This touches no shared state except the optional matcher index cache, so
/// workers may call it in parallel with their own filter copies.
pub(crate) fn compute_moves<W, A, B, F>(
    left: &A,
    right: &B,
    filter: &mut F,
    matching: Matching,
    index_cache: Option<&mut FxHashMap<StateId, Box<[u32]>>>,
    (s1, s2): (StateId, StateId),
    fs: &F::State,
) -> Result<Moves<W, F::State>>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    F: ComposeFilter<W>,
{
    if let Some(sp) = matching.special {
        return compute_special_moves(left, right, filter, matching.kind, &sp, (s1, s2), fs);
    }
    let matcher = matching.kind;
    let arcs1 = left.arcs(s1)?;
    let arcs2 = right.arcs(s2)?;
    let f1 = left.final_weight(s1)?;
    let f2 = right.final_weight(s2)?;
    let view = StateView {
        left_state: s1,
        right_state: s2,
        left_arcs: &arcs1,
        right_arcs: &arcs2,
        left_final: f1.as_ref(),
        right_final: f2.as_ref(),
    };
    filter.set_state(&view, fs);

    let final_weight = match (&f1, &f2) {
        (Some(w1), Some(w2)) => {
            let mut w = w1.times(w2);
            filter.filter_final(&mut w);
            (!Semiring::is_zero(&w)).then_some(w)
        }
        _ => None,
    };

    // Matcher over the right state's input labels.
    let sorted = arcs2.windows(2).all(|p| p[0].ilabel <= p[1].ilabel);
    if !sorted && matcher == MatcherKind::Sorted {
        return Err(Error::Precondition {
            algorithm: "composition with the sorted matcher",
            message: format!("the arcs of right machine state {s2} are not sorted by input label"),
        });
    }
    let build = || -> Box<[u32]> {
        let mut p: Vec<u32> = (0..arcs2.len() as u32).collect();
        p.sort_by_key(|&i| arcs2[i as usize].ilabel);
        p.into_boxed_slice()
    };
    let local;
    let perm: Option<&[u32]> = if sorted {
        None
    } else if let Some(cache) = index_cache {
        Some(&**cache.entry(s2).or_insert_with(build))
    } else {
        local = build();
        Some(&local)
    };
    let label_at = |k: usize| -> Label {
        match perm {
            None => arcs2[k].ilabel,
            Some(p) => arcs2[p[k] as usize].ilabel,
        }
    };
    let position_at = |k: usize| -> usize {
        match perm {
            None => k,
            Some(p) => p[k] as usize,
        }
    };
    let n2 = arcs2.len();

    let mut pending = Vec::new();
    let mut examined = 0usize;
    // The label this state owes to a label-pushing filter, if any.
    let owed = filter.pending_label();
    for (p1, a1) in arcs1.iter().enumerate() {
        if a1.olabel == 0 {
            examined += 1;
            let mut w = a1.weight.clone();
            if let Some(nfs) = filter.filter_move(&Move::Left(a1), &mut w) {
                pending.push(Pending {
                    ilabel: a1.ilabel,
                    olabel: 0,
                    weight: w,
                    target: (a1.nextstate, s2, nfs),
                    sources: (Some(p1 as u32), None),
                    chain: None,
                });
            }
            // Pushes: the right arcs whose input label the filter pushes for
            // this move.
            if let Some(label) = filter.push_label(a1) {
                let mut k = partition_point(n2, |k| label_at(k) < label);
                while k < n2 && label_at(k) == label {
                    let p2 = position_at(k);
                    let a2 = &arcs2[p2];
                    examined += 1;
                    let mut w = a1.weight.times(&a2.weight);
                    let mv = Move::Push {
                        left: a1,
                        right: a2,
                    };
                    if let Some(nfs) = filter.filter_move(&mv, &mut w) {
                        pending.push(Pending {
                            ilabel: a1.ilabel,
                            olabel: a2.olabel,
                            weight: w,
                            target: (a1.nextstate, a2.nextstate, nfs),
                            sources: (Some(p1 as u32), Some(p2 as u32)),
                            chain: None,
                        });
                    }
                    k += 1;
                }
            }
        } else if owed == Some(a1.olabel) {
            examined += 1;
            let mut w = a1.weight.clone();
            if let Some(nfs) = filter.filter_move(&Move::Release(a1), &mut w) {
                pending.push(Pending {
                    ilabel: a1.ilabel,
                    olabel: 0,
                    weight: w,
                    target: (a1.nextstate, s2, nfs),
                    sources: (Some(p1 as u32), None),
                    chain: None,
                });
            }
        }
        // Matches: the right arcs whose input label equals a1.olabel.
        let mut k = partition_point(n2, |k| label_at(k) < a1.olabel);
        while k < n2 && label_at(k) == a1.olabel {
            let p2 = position_at(k);
            let a2 = &arcs2[p2];
            examined += 1;
            let mut w = a1.weight.times(&a2.weight);
            let mv = Move::Match {
                left: a1,
                right: a2,
            };
            if let Some(nfs) = filter.filter_move(&mv, &mut w) {
                pending.push(Pending {
                    ilabel: a1.ilabel,
                    olabel: a2.olabel,
                    weight: w,
                    target: (a1.nextstate, a2.nextstate, nfs),
                    sources: (Some(p1 as u32), Some(p2 as u32)),
                    chain: None,
                });
            }
            k += 1;
        }
    }
    for (p2, a2) in arcs2.iter().enumerate() {
        if a2.ilabel == 0 {
            examined += 1;
            let mut w = a2.weight.clone();
            if let Some(nfs) = filter.filter_move(&Move::Right(a2), &mut w) {
                pending.push(Pending {
                    ilabel: 0,
                    olabel: a2.olabel,
                    weight: w,
                    target: (s1, a2.nextstate, nfs),
                    sources: (None, Some(p2 as u32)),
                    chain: None,
                });
            }
        }
    }
    Ok(Moves {
        final_weight,
        final_chain: None,
        pending,
        examined,
    })
}

fn partition_point(n: usize, pred: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Offers one move to the filter and keeps it when admitted.
#[allow(clippy::too_many_arguments)]
fn offer<W: Semiring, F: ComposeFilter<W>>(
    filter: &mut F,
    pending: &mut Vec<Pending<W, F::State>>,
    examined: &mut usize,
    mv: Move<'_, W>,
    mut weight: W,
    (ilabel, olabel): (Label, Label),
    (t1, t2): (StateId, StateId),
    sources: (Option<u32>, Option<u32>),
    chain: Option<Chain>,
) {
    *examined += 1;
    if let Some(nfs) = filter.filter_move(&mv, &mut weight) {
        pending.push(Pending {
            ilabel,
            olabel,
            weight,
            target: (t1, t2, nfs),
            sources,
            chain,
        });
    }
}

/// Computes the moves of composed state `(s1, s2)` when one operand carries
/// special arcs (see [`special`](super::special)): the other operand's arcs
/// are looked up in the matched operand by shared-tape label, as OpenFst
/// does with a required matcher.
fn compute_special_moves<W, A, B, F>(
    left: &A,
    right: &B,
    filter: &mut F,
    kind: MatcherKind,
    sp: &Special,
    (s1, s2): (StateId, StateId),
    fs: &F::State,
) -> Result<Moves<W, F::State>>
where
    W: Semiring,
    A: ArcSource<W>,
    B: ArcSource<W>,
    F: ComposeFilter<W>,
{
    let algorithm = "composition with a special label";
    let on_right = sp.side == MatchSide::Right;
    let f1 = left.final_weight(s1)?;
    let f2 = right.final_weight(s2)?;
    let (lookup, other) = match sp.side {
        MatchSide::Right => (Lookup::new(right, s2, sp, kind, algorithm)?, left.arcs(s1)?),
        MatchSide::Left => (Lookup::new(left, s1, sp, kind, algorithm)?, right.arcs(s2)?),
    };
    let matched_final = match sp.side {
        MatchSide::Right => failure_final(right, s2, f2.clone(), sp, kind, algorithm)?,
        MatchSide::Left => failure_final(left, s1, f1.clone(), sp, kind, algorithm)?,
    };
    // The filter sees the moves. Under a phi label of 0 the matched
    // operand's epsilon arcs are failure arcs: not epsilon moves, but arcs
    // that lead to matches that read a label. The view shows them with the
    // label `Label::MAX` on the shared tape, so a filter that counts
    // epsilon moves (the sequencing filters) neither counts them nor takes
    // a state whose only arcs are failure arcs for a dead end.
    let moves: Cow<'_, [Arc<W>]> = if sp.epsilon_fails() {
        Cow::Owned(
            lookup
                .arcs
                .iter()
                .map(|a| {
                    let mut v = a.clone();
                    if sp.key(a) == 0 {
                        match sp.side {
                            MatchSide::Right => v.ilabel = Label::MAX,
                            MatchSide::Left => v.olabel = Label::MAX,
                        }
                    }
                    v
                })
                .collect(),
        )
    } else {
        Cow::Borrowed(&lookup.arcs)
    };
    let (e1, e2, arcs1, arcs2): (Option<W>, Option<W>, &[Arc<W>], &[Arc<W>]) = if on_right {
        (
            f1,
            matched_final.as_ref().map(|m| m.0.clone()),
            &other,
            &moves,
        )
    } else {
        (
            matched_final.as_ref().map(|m| m.0.clone()),
            f2,
            &moves,
            &other,
        )
    };
    let view = StateView {
        left_state: s1,
        right_state: s2,
        left_arcs: arcs1,
        right_arcs: arcs2,
        left_final: e1.as_ref(),
        right_final: e2.as_ref(),
    };
    filter.set_state(&view, fs);
    let (final_weight, final_chain) = match (&e1, &e2) {
        (Some(w1), Some(w2)) => {
            let mut w = w1.times(w2);
            filter.filter_final(&mut w);
            if Semiring::is_zero(&w) {
                (None, None)
            } else {
                let op = if on_right { 1 } else { 0 };
                let chain = matched_final
                    .filter(|m| !m.1.is_empty())
                    .map(|(_, c, end)| ((op, c.into_boxed_slice()), end));
                (Some(w), chain)
            }
        }
        _ => (None, None),
    };

    let mut pending = Vec::new();
    let mut examined = 0usize;
    let op = if on_right { 1u8 } else { 0u8 };
    // The other operand stays: the matched operand's epsilon moves, unless
    // its epsilon arcs are failure arcs.
    if !sp.epsilon_fails() {
        for p in lookup.find(sp, 0) {
            let a = &lookup.arcs[p];
            let (mv, labels, target, sources) = if on_right {
                (
                    Move::Right(a),
                    (0, a.olabel),
                    (s1, a.nextstate),
                    (None, Some(p as u32)),
                )
            } else {
                (
                    Move::Left(a),
                    (a.ilabel, 0),
                    (a.nextstate, s2),
                    (Some(p as u32), None),
                )
            };
            let w = a.weight.clone();
            offer(
                filter,
                &mut pending,
                &mut examined,
                mv,
                w,
                labels,
                target,
                sources,
                None,
            );
        }
    }
    for (po, ao) in other.iter().enumerate() {
        let po = po as u32;
        let l = if on_right { ao.olabel } else { ao.ilabel };
        if l == 0 {
            // The matched operand stays.
            let (mv, labels, target, sources) = if on_right {
                (
                    Move::Left(ao),
                    (ao.ilabel, 0),
                    (ao.nextstate, s2),
                    (Some(po), None),
                )
            } else {
                (
                    Move::Right(ao),
                    (0, ao.olabel),
                    (s1, ao.nextstate),
                    (None, Some(po)),
                )
            };
            let w = ao.weight.clone();
            offer(
                filter,
                &mut pending,
                &mut examined,
                mv,
                w,
                labels,
                target,
                sources,
                None,
            );
            if sp.epsilon_fails() {
                continue;
            }
        } else if l == sp.label {
            let (which, tape, s) = if on_right {
                ("left", "writes", s1)
            } else {
                ("right", "reads", s2)
            };
            return Err(Error::Precondition {
                algorithm,
                message: format!(
                    "arc {po} of {which} machine state {s} {tape} the special label {l}, \
                     which only the matched operand may carry"
                ),
            });
        }
        let mut matched = |am: &Arc<W>, pm: Option<u32>, chain: Option<Box<[ArcRef]>>| {
            let chain = chain.map(|c| (op, c));
            if on_right {
                let mv = Move::Match {
                    left: ao,
                    right: am,
                };
                let w = ao.weight.times(&am.weight);
                let labels = (ao.ilabel, am.olabel);
                let target = (ao.nextstate, am.nextstate);
                offer(
                    filter,
                    &mut pending,
                    &mut examined,
                    mv,
                    w,
                    labels,
                    target,
                    (Some(po), pm),
                    chain,
                );
            } else {
                let mv = Move::Match {
                    left: am,
                    right: ao,
                };
                let w = am.weight.times(&ao.weight);
                let labels = (am.ilabel, ao.olabel);
                let target = (am.nextstate, ao.nextstate);
                offer(
                    filter,
                    &mut pending,
                    &mut examined,
                    mv,
                    w,
                    labels,
                    target,
                    (pm, Some(po)),
                    chain,
                );
            }
        };
        let mut explicit = false;
        for pm in lookup.find(sp, l) {
            explicit = true;
            matched(&lookup.arcs[pm], Some(pm as u32), None);
        }
        if l != 0 {
            let hits = match sp.side {
                MatchSide::Right => {
                    special_hits(right, &lookup, s2, sp, l, explicit, kind, algorithm)?
                }
                MatchSide::Left => {
                    special_hits(left, &lookup, s1, sp, l, explicit, kind, algorithm)?
                }
            };
            for h in hits {
                let chain = (!h.chain.is_empty()).then(|| h.chain.into_boxed_slice());
                matched(&h.arc, h.at, chain);
            }
        }
    }
    Ok(Moves {
        final_weight,
        final_chain,
        pending,
        examined,
    })
}
