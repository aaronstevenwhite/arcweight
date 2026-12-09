//! Random machine generators and the bridge between library weights and
//! oracle weights.
//!
//! A machine is generated once as a [`Spec`] with small integer weight codes,
//! then realized in any library semiring (with [`Bridge::from_code`]) and in
//! the matching oracle semiring (with [`Bridge::oracle_code`]), so the two
//! sides describe the same weighted relation without sharing code.

use crate::oracle::{self, Bool, Count, MinPlus, OArc, OMachine, OSemiring, Real};
use arcweight::prelude::*;
use proptest::prelude::*;

/// A state generator that reads a stored machine's states in batches, for
/// building a [`StreamingLazyFst`](arcweight::fst::StreamingLazyFst) that is
/// the stored machine.
#[derive(Debug)]
pub struct Batches<W: Semiring>(pub VectorFst<W>);

impl<W: Semiring> arcweight::fst::StateGenerator<W> for Batches<W> {
    fn generate_batch(
        &self,
        start: StateId,
        size: usize,
    ) -> Vec<(StateId, arcweight::fst::LazyState<W>)> {
        let end = (start as usize)
            .saturating_add(size)
            .min(self.0.num_states());
        (start as usize..end)
            .map(|q| (q as StateId, lazy_state(&self.0, q as StateId)))
            .collect()
    }

    fn has_more_states(&self, state: StateId) -> bool {
        (state as usize) < self.0.num_states()
    }

    fn estimated_size(&self) -> Option<usize> {
        Some(self.0.num_states())
    }

    fn reset(&self) {}
}

/// State `q` of a stored machine as a lazy machine's state.
pub fn lazy_state<W: Semiring>(f: &VectorFst<W>, q: StateId) -> arcweight::fst::LazyState<W> {
    arcweight::fst::LazyState {
        arcs: f.arcs(q).collect(),
        final_weight: f.final_weight(q).cloned(),
    }
}

/// A machine description with weight codes in `1..=3`.
#[derive(Clone, Debug)]
pub struct Spec {
    pub num_states: usize,
    pub start: usize,
    pub finals: Vec<Option<u8>>,
    /// `(src, ilabel, olabel, code, dst)`.
    pub arcs: Vec<(usize, u32, u32, u8, usize)>,
}

impl Spec {
    /// Builds a spec from a compact arc list, with every listed final state
    /// given weight code 1.
    pub fn new(
        num_states: usize,
        finals: &[(usize, u8)],
        arcs: &[(usize, u32, u32, u8, usize)],
    ) -> Self {
        let mut f = vec![None; num_states];
        for &(s, c) in finals {
            f[s] = Some(c);
        }
        Spec {
            num_states,
            start: 0,
            finals: f,
            arcs: arcs.to_vec(),
        }
    }

    /// The same machine with input and output labels equal (an acceptor),
    /// keeping the input labels.
    pub fn acceptor(&self) -> Spec {
        let mut s = self.clone();
        for a in &mut s.arcs {
            a.2 = a.1;
        }
        s
    }
}

/// A library semiring paired with an oracle semiring.
pub trait Bridge: Semiring {
    type O: OSemiring;
    fn from_code(code: u8) -> Self;
    fn oracle_code(code: u8) -> Self::O;
    fn to_oracle(&self) -> Self::O;
}

impl Bridge for IntegerWeight {
    type O = Count;
    fn from_code(code: u8) -> Self {
        IntegerWeight::new(code as i64)
    }
    fn oracle_code(code: u8) -> Count {
        Count(code as i128)
    }
    fn to_oracle(&self) -> Count {
        Count(*self.value() as i128)
    }
}

impl Bridge for ProbabilityWeight {
    type O = Real;
    fn from_code(code: u8) -> Self {
        ProbabilityWeight::new(code as f64 / 2.0)
    }
    fn oracle_code(code: u8) -> Real {
        Real(code as f64 / 2.0)
    }
    fn to_oracle(&self) -> Real {
        Real(*self.value())
    }
}

impl Bridge for RealWeight {
    type O = Real;
    fn from_code(code: u8) -> Self {
        RealWeight::new(code as f64 / 2.0)
    }
    fn oracle_code(code: u8) -> Real {
        Real(code as f64 / 2.0)
    }
    fn to_oracle(&self) -> Real {
        Real(*self.value())
    }
}

impl Bridge for LogWeight {
    type O = Real;
    fn from_code(code: u8) -> Self {
        LogWeight::new(-(code as f64 / 2.0).ln())
    }
    fn oracle_code(code: u8) -> Real {
        Real(code as f64 / 2.0)
    }
    fn to_oracle(&self) -> Real {
        Real((-*self.value()).exp())
    }
}

impl Bridge for TropicalWeight {
    type O = MinPlus;
    fn from_code(code: u8) -> Self {
        TropicalWeight::new(code as _)
    }
    fn oracle_code(code: u8) -> MinPlus {
        MinPlus(code as f64)
    }
    fn to_oracle(&self) -> MinPlus {
        MinPlus(*self.value() as f64)
    }
}

impl Bridge for Tropical64Weight {
    type O = MinPlus;
    fn from_code(code: u8) -> Self {
        Tropical64Weight::new(code as _)
    }
    fn oracle_code(code: u8) -> MinPlus {
        MinPlus(code as f64)
    }
    fn to_oracle(&self) -> MinPlus {
        MinPlus(*self.value())
    }
}

impl Bridge for BooleanWeight {
    type O = Bool;
    fn from_code(_code: u8) -> Self {
        BooleanWeight::one()
    }
    fn oracle_code(_code: u8) -> Bool {
        Bool(true)
    }
    fn to_oracle(&self) -> Bool {
        Bool(*self.value())
    }
}

/// Realizes a spec as a library machine.
pub fn build<W: Bridge>(spec: &Spec) -> VectorFst<W> {
    let mut f = VectorFst::<W>::new();
    for _ in 0..spec.num_states {
        f.add_state();
    }
    f.set_start(spec.start as StateId);
    for (s, c) in spec.finals.iter().enumerate() {
        if let Some(c) = c {
            f.set_final(s as StateId, W::from_code(*c));
        }
    }
    for &(s, i, o, c, d) in &spec.arcs {
        f.add_arc(s as StateId, Arc::new(i, o, W::from_code(c), d as StateId));
    }
    f
}

/// Realizes a spec as an oracle machine.
pub fn spec_oracle<W: Bridge>(spec: &Spec) -> OMachine<W::O> {
    OMachine {
        num_states: spec.num_states,
        start: Some(spec.start),
        finals: spec.finals.iter().map(|c| c.map(W::oracle_code)).collect(),
        arcs: spec
            .arcs
            .iter()
            .map(|&(s, i, o, c, d)| OArc {
                src: s,
                ilabel: i,
                olabel: o,
                weight: W::oracle_code(c),
                dst: d,
            })
            .collect(),
    }
}

/// Reads any library machine into an oracle machine.
pub fn to_oracle<W: Bridge, F: Fst<W>>(fst: &F) -> OMachine<W::O> {
    let n = fst.num_states();
    let mut arcs = Vec::new();
    let mut finals = Vec::with_capacity(n);
    for s in 0..n as StateId {
        finals.push(fst.final_weight(s).map(|w| w.to_oracle()));
        for a in fst.arcs(s) {
            arcs.push(OArc {
                src: s as usize,
                ilabel: a.ilabel,
                olabel: a.olabel,
                weight: a.weight.to_oracle(),
                dst: a.nextstate as usize,
            });
        }
    }
    OMachine {
        num_states: n,
        start: fst.start().map(|s| s as usize),
        finals,
        arcs,
    }
}

/// The oracle relation of a spec (exhaustive when the spec is acyclic).
pub fn spec_relation<W: Bridge>(spec: &Spec) -> oracle::Relation<W::O> {
    let m = spec_oracle::<W>(spec);
    assert!(!m.is_cyclic(), "spec_relation needs an acyclic spec");
    oracle::relation(&m, spec.num_states)
}

/// The oracle relation of an acyclic library machine.
pub fn fst_relation<W: Bridge, F: Fst<W>>(fst: &F) -> oracle::Relation<W::O> {
    let m = to_oracle::<W, F>(fst);
    assert!(!m.is_cyclic(), "fst_relation needs an acyclic machine");
    oracle::relation(&m, m.num_states.max(1))
}

/// Parameters of the random machine strategies.
#[derive(Clone, Copy, Debug)]
pub struct GenParams {
    pub max_states: usize,
    pub max_arcs: usize,
    /// Labels are drawn from `0..=max_label`, where 0 is epsilon.
    pub max_label: u32,
    /// Percent chance that a label is epsilon.
    pub epsilon_percent: u32,
}

impl Default for GenParams {
    fn default() -> Self {
        GenParams {
            max_states: 5,
            max_arcs: 8,
            max_label: 3,
            epsilon_percent: 35,
        }
    }
}

fn label(p: GenParams) -> impl Strategy<Value = u32> {
    (0u32..100, 1..=p.max_label).prop_map(move |(r, l)| if r < p.epsilon_percent { 0 } else { l })
}

/// Random acyclic machines: every arc goes from a lower to a higher state.
pub fn acyclic_spec(p: GenParams) -> impl Strategy<Value = Spec> {
    (2..=p.max_states)
        .prop_flat_map(move |n| {
            let arc = (0..n - 1)
                .prop_flat_map(move |s| (Just(s), label(p), label(p), 1u8..=3, (s + 1)..n));
            (
                Just(n),
                prop::collection::vec(prop::option::weighted(0.5, 1u8..=3), n),
                prop::collection::vec(arc, 0..=p.max_arcs),
            )
        })
        .prop_map(|(n, finals, arcs)| Spec {
            num_states: n,
            start: 0,
            finals,
            arcs,
        })
}

/// Random machines that may have cycles, including epsilon cycles.
pub fn cyclic_spec(p: GenParams) -> impl Strategy<Value = Spec> {
    (1..=p.max_states)
        .prop_flat_map(move |n| {
            let arc = (0..n, label(p), label(p), 1u8..=3, 0..n);
            (
                Just(n),
                prop::collection::vec(prop::option::weighted(0.5, 1u8..=3), n),
                prop::collection::vec(arc, 0..=p.max_arcs),
            )
        })
        .prop_map(|(n, finals, arcs)| Spec {
            num_states: n,
            start: 0,
            finals,
            arcs,
        })
}

/// Which tape every cycle of a generated cyclic machine must read on.
#[derive(Clone, Copy, Debug)]
pub enum CycleTape {
    Input,
    Output,
}

/// Random cyclic machines in which every cycle reads a symbol on `tape`:
/// every arc that does not go to a higher-numbered state (and so may close
/// a cycle) carries a non-epsilon label there. Epsilons may still appear on
/// either tape of the other arcs and on the other tape of every arc, so the
/// machines have epsilon paths but no cycle that reads nothing on `tape`.
pub fn cyclic_reading_spec(p: GenParams, tape: CycleTape) -> impl Strategy<Value = Spec> {
    cyclic_spec(p).prop_map(move |mut s| {
        for a in &mut s.arcs {
            if a.4 <= a.0 {
                match tape {
                    CycleTape::Input if a.1 == 0 => a.1 = 1,
                    CycleTape::Output if a.2 == 0 => a.2 = 1,
                    _ => {}
                }
            }
        }
        s
    })
}
