//! The product construction shared by eager and on-demand composition.

use super::filter::{ComposeFilter, Move, StateView};
use super::source::ArcSource;
use crate::arc::Arc;
use crate::fst::{Label, StateId};
use crate::semiring::Semiring;
use crate::{Error, Result};
use rustc_hash::FxHashMap;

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

/// The arcs and final weight of one expanded composed state, with the
/// position of the arc each operand followed (`None` when it stayed).
#[derive(Debug, Clone)]
pub(crate) struct Expansion<W: Semiring> {
    pub final_weight: Option<W>,
    pub arcs: Vec<Arc<W>>,
    pub sources: Vec<(Option<u32>, Option<u32>)>,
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
    matcher: MatcherKind,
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
            matcher,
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
        };
        for p in moves.pending {
            let t = self.table.find_or_add(p.target.0, p.target.1, p.target.2)?;
            out.arcs.push(Arc::new(p.ilabel, p.olabel, p.weight, t));
            out.sources.push(p.sources);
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
        };
        let mut dropped = false;
        for p in moves.pending {
            match self.table.find_or_add(p.target.0, p.target.1, p.target.2) {
                Ok(t) => {
                    out.arcs.push(Arc::new(p.ilabel, p.olabel, p.weight, t));
                    out.sources.push(p.sources);
                }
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
    pub(crate) fn parts(&self) -> (&A, &B, &F, MatcherKind) {
        (&self.left, &self.right, &self.filter, self.matcher)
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
}

/// The admitted moves and final weight of one composed state.
#[derive(Debug, Clone)]
pub(crate) struct Moves<W, FS> {
    final_weight: Option<W>,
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
    matcher: MatcherKind,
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
                });
            }
        }
    }
    Ok(Moves {
        final_weight,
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
