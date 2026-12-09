//! Symbol tables through every operation: each result carries the tables
//! its operation's rule gives it (OpenFst's conventions), and operations
//! that identify two tapes refuse incompatible tables.

use crate::machines::{GenParams, acyclic_spec, build, cyclic_spec};
use arcweight::algorithms::compose::{
    ComposeOptions, LazyCompose, Leaf, SequenceFilter, compose_bounded, compose_chain_materialize,
    compose_parallel, compose_with,
};
use arcweight::algorithms::*;
use arcweight::fst::{
    CacheConfig, CompactFst, ConcurrentFst, ConstFst, CsrFst, DefaultCompactor, EvictingCacheFst,
    LazyFstImpl, LazyState, LazyStreamingConfig, StateGenerator, StreamingLazyFst,
};
use arcweight::multitape::{MultiTapeFst, auto_intersect, join, join_with_options};
use arcweight::prelude::*;
use arcweight::utils::{SymbolTable, TapeSymbols, symbols_compatible};
use proptest::prelude::*;
use std::sync::Arc as Shared;

type T = Option<Shared<SymbolTable>>;

/// Table `tag` names labels 1..=8 as `tag1`..`tag8`; tables "a" and "a2"
/// hold the same symbols under different names; "b" holds other symbols.
fn table(tag: &str) -> Shared<SymbolTable> {
    let mut t = SymbolTable::new();
    let stem = if tag == "a2" { "a" } else { tag };
    for k in 1..=8 {
        t.add_symbol(&format!("{stem}{k}"));
    }
    t.set_name(tag);
    Shared::new(t)
}

fn pick(k: u8) -> T {
    match k % 4 {
        0 => None,
        1 => Some(table("a")),
        2 => Some(table("a2")),
        _ => Some(table("b")),
    }
}

fn same(a: Option<&Shared<SymbolTable>>, b: &T) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => **x == **y,
        _ => false,
    }
}

fn tables<F: Fst<TropicalWeight>>(f: &F) -> (T, T) {
    (f.input_symbols().cloned(), f.output_symbols().cloned())
}

fn with_tables(mut f: VectorFst<TropicalWeight>, i: T, o: T) -> VectorFst<TropicalWeight> {
    f.set_input_symbols(i);
    f.set_output_symbols(o);
    f
}

/// A state generator that reads a stored machine's states in batches.
#[derive(Debug)]
struct Batches(VectorFst<TropicalWeight>);

impl StateGenerator<TropicalWeight> for Batches {
    fn generate_batch(
        &self,
        start: StateId,
        size: usize,
    ) -> Vec<(StateId, LazyState<TropicalWeight>)> {
        (start..(start + size as StateId).min(self.0.num_states() as StateId))
            .map(|q| {
                (
                    q,
                    LazyState {
                        arcs: self.0.arcs(q).collect(),
                        final_weight: self.0.final_weight(q).cloned(),
                    },
                )
            })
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

fn compatible(a: &T, b: &T) -> bool {
    symbols_compatible(a.as_deref(), b.as_deref())
}

fn params() -> GenParams {
    GenParams::default()
}

macro_rules! expect {
    ($what:expr, $m:expr, $i:expr, $o:expr) => {{
        let m = $m;
        prop_assert!(same(m.input_symbols(), &$i), "{}: input table", $what);
        prop_assert!(same(m.output_symbols(), &$o), "{}: output table", $what);
    }};
}

/// As `expect!`, for operations that refuse some inputs by a precondition
/// (synchronization of an unbounded delay, divergent epsilon cycles).
macro_rules! expect_unless_refused {
    ($what:expr, $m:expr, $i:expr, $o:expr) => {{
        match $m {
            Ok(m) => expect!($what, m, $i, $o),
            Err(Error::Precondition { .. }) => {}
            Err(e) => prop_assert!(false, "{}: {}", $what, e),
        }
    }};
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

    /// Every operation with one operand carries its tables by the rule of
    /// the operation: copied, swapped (inversion), or the projected tape's on
    /// both tapes (projection).
    #[test]
    fn unary_operations_carry_tables(spec in cyclic_spec(params()), ki in 0u8..4, ko in 0u8..4) {
        let (i, o) = (pick(ki), pick(ko));
        let f = with_tables(build::<TropicalWeight>(&spec), i.clone(), o.clone());
        type V = VectorFst<TropicalWeight>;
        expect!("closure", closure::<_, _, V>(&f).unwrap(), i, o);
        expect!("closure_plus", closure_plus::<_, _, V>(&f).unwrap(), i, o);
        expect!("reverse", reverse::<_, _, V>(&f).unwrap(), i, o);
        expect!("invert", invert::<_, _, V>(&f).unwrap(), o, i);
        expect!("project input", project::<_, _, V>(&f, ProjectTape::Input).unwrap(), i, i);
        expect!("project output", project::<_, _, V>(&f, ProjectTape::Output).unwrap(), o, o);
        expect!("connect", connect::<_, _, V>(&f).unwrap(), i, o);
        expect!("condense", condense(&f).unwrap(), i, o);
        expect!("state_sort", state_sort(&f, StateSortType::BreadthFirst).unwrap(), i, o);
        expect_unless_refused!("rmepsilon", remove_epsilons::<_, _, V>(&f), i, o);
        expect!("push_labels", push_labels::<_, _, V>(&f).unwrap(), i, o);
        expect_unless_refused!("synchronize", synchronize::<_, _, V>(&f), i, o);
        expect!("randgen", randgen::<_, _, V>(&f, RandGenConfig { seed: Some(1), ..Default::default() }).unwrap(), i, o);
        expect!("weight_convert", weight_convert::<_, LogWeight, _, VectorFst<LogWeight>, _>(&f, |w| LogWeight::new(f64::from(*w.value()))).unwrap(), i, o);
        let pos = TropicalWeight::new(0.0);
        let nonneg: V = weight_convert(&f, |_| pos).unwrap();
        expect!("determinize", determinize::<_, _, V>(&nonneg).unwrap(), i, o);
        expect!("minimize_hopcroft", minimize_hopcroft::<_, _, V>(&nonneg).unwrap(), i, o);
        expect!("minimize", minimize::<_, _, V>(&nonneg).unwrap(), i, o);
        expect!("push", push_weights::<_, _, V>(&nonneg).unwrap(), i, o);
        expect!("shortest_path", shortest_path::<_, _, V>(&nonneg, ShortestPathConfig { nshortest: 2, ..Default::default() }).unwrap(), i, o);
        expect!("prune", prune::<_, _, V>(&nonneg, PruneConfig::default()).unwrap(), i, o);
        expect!("most_probable_path", most_probable_path::<_, _, V>(&nonneg, ShortestPathConfig::default()).unwrap(), i, o);
        expect!("determinize_parallel", arcweight::algorithms::parallel::determinize_parallel::<_, _, V>(&nonneg).unwrap(), i, o);
        expect!("minimize_parallel", arcweight::algorithms::parallel::minimize_parallel::<_, _, V>(&nonneg).unwrap(), i, o);
        // the stored types keep tables too, and copying through them keeps them
        expect!("const", ConstFst::from_fst(&f).unwrap(), i, o);
        expect!("compact", CompactFst::<_, DefaultCompactor<_>>::from_fst(&f), i, o);
        expect!("csr", CsrFst::from_fst(&f).unwrap(), i, o);
        expect!("csr, no states", CsrFst::from_fst(&with_tables(V::new(), i.clone(), o.clone())).unwrap(), i, o);
        let c = ConcurrentFst::from_fst(&f).unwrap();
        expect!("concurrent clone", c.clone(), i, o);
        expect!("concurrent", c, i, o);
        expect!("optimized", arcweight::optimization::optimize_for_performance(&f), i, o);
        let mut c = ConcurrentFst::<TropicalWeight>::new();
        c.set_input_symbols(o.clone());
        c.set_output_symbols(i.clone());
        expect!("concurrent, set", c, o, i);
        // the lazy types take theirs from the caller
        let g = f.clone();
        let lazy = LazyFstImpl::new(move |q: StateId| (q < g.num_states() as StateId).then(|| LazyState { arcs: g.arcs(q).collect(), final_weight: g.final_weight(q).cloned() }), f.num_states());
        expect!("lazy", lazy.with_symbols(i.clone(), o.clone()), i, o);
        let streaming = StreamingLazyFst::new(Batches(f.clone()), LazyStreamingConfig::default(), CacheConfig::default());
        expect!("streaming", streaming.with_symbols(i.clone(), o.clone()), i, o);
        expect!("evicting cache", EvictingCacheFst::new(f.clone(), CacheConfig::default()), i, o);
        // encoding drops them (labels become codes) and decoding restores them
        let (e, codes) = encode(&f).unwrap();
        prop_assert!(e.input_symbols().is_none() && e.output_symbols().is_none());
        expect!("decode", decode(&e, &codes).unwrap(), i, o);
        // multi-tape round trip
        let m = MultiTapeFst::from_fst(&f);
        prop_assert!(same(m.tape_symbols(0), &i) && same(m.tape_symbols(1), &o));
        expect!("to_fst", m.to_fst::<V>().unwrap(), i, o);
        // OpenFst files carry the machine's tables
        let mut bytes = Vec::new();
        arcweight::io::write_openfst(&f, &mut bytes).unwrap();
        let back: V = arcweight::io::read_openfst(&mut &bytes[..]).unwrap();
        let (bi, bo) = tables(&back);
        prop_assert!(compatible(&bi, &i) && bi.is_some() == i.is_some());
        prop_assert!(compatible(&bo, &o) && bo.is_some() == o.is_some());
        // arrays: to_arrays_with_symbols and from_arrays
        let arrays = arcweight::interchange::to_arrays_with_symbols(&f);
        let back: V = arcweight::interchange::from_arrays(&arrays).unwrap();
        expect!("arrays", back, i, o);
    }

    /// Topological sorting (acyclic machines only) copies the tables.
    #[test]
    fn topsort_carries_tables(spec in acyclic_spec(params()), ki in 0u8..4, ko in 0u8..4) {
        let (i, o) = (pick(ki), pick(ko));
        let f = with_tables(build::<TropicalWeight>(&spec), i.clone(), o.clone());
        expect!("topsort", topsort::<_, _, VectorFst<TropicalWeight>>(&f).unwrap(), i, o);
    }

    /// Composition in every entry point refuses a left output table that is
    /// incompatible with the right input table, composes anyway with
    /// `check_symbols: false` (the same machine as without tables), and
    /// otherwise gives the left input table and the right output table.
    #[test]
    fn composition_checks_the_shared_tape(
        a in cyclic_spec(params()),
        b in cyclic_spec(params()),
        k in prop::collection::vec(0u8..4, 4),
    ) {
        type V = VectorFst<TropicalWeight>;
        let (li, lo, ri, ro) = (pick(k[0]), pick(k[1]), pick(k[2]), pick(k[3]));
        let left = with_tables(build::<TropicalWeight>(&a), li.clone(), lo.clone());
        let right = with_tables(build::<TropicalWeight>(&b), ri.clone(), ro.clone());
        let plain: V = compose(&build::<TropicalWeight>(&a), &build::<TropicalWeight>(&b)).unwrap();
        let ok = compatible(&lo, &ri);
        let off = ComposeOptions { check_symbols: false, ..Default::default() };
        let on = ComposeOptions::default();
        let results: Vec<(&str, Result<V>)> = vec![
            ("compose", compose(&left, &right)),
            ("compose_with", compose_with(&left, &right, SequenceFilter::default(), &on)),
            ("compose_parallel", compose_parallel(&left, &right, SequenceFilter::default(), &on)),
            ("compose_bounded", compose_bounded(&left, &right, 10_000).map(|(m, _)| m)),
            ("lazy", LazyCompose::new(Leaf(&left), Leaf(&right), SequenceFilter::default(), &on)
                .and_then(|l| l.materialize().map(|(m, _)| m))),
            ("chain", compose_chain_materialize(&[&left, &right], &on).map(|(m, _)| m)),
        ];
        for (name, r) in results {
            if ok {
                let m = r.unwrap();
                expect!(name, &m, li, ro);
            } else {
                let refused = matches!(r, Err(Error::IncompatibleSymbols { .. }));
                prop_assert!(refused, "{} accepted", name);
            }
        }
        // the explicit way to compose anyway
        let forced: V = compose_with(&left, &right, SequenceFilter::default(), &off).unwrap();
        expect!("forced", &forced, li, ro);
        prop_assert_eq!(forced.num_states(), plain.num_states());
        prop_assert_eq!(forced.num_arcs_total(), plain.num_arcs_total());
        let lazy = LazyCompose::new(Leaf(&left), Leaf(&right), SequenceFilter::default(), &off).unwrap();
        expect!("forced lazy", lazy.materialize::<V>().unwrap().0, li, ro);
        // multi-tape join identifies left tape 1 with right tape 0
        let (ml, mr) = (MultiTapeFst::from_fst(&left), MultiTapeFst::from_fst(&right));
        match join(&ml, 1, &mr, 0) {
            Ok(j) => {
                prop_assert!(ok);
                prop_assert!(same(j.tape_symbols(0), &li));
                let shared = if lo.is_some() { lo.clone() } else { ri.clone() };
                prop_assert!(same(j.tape_symbols(1), &shared));
                prop_assert!(same(j.tape_symbols(2), &ro));
            }
            Err(e) => {
                let refused = matches!(e, Error::IncompatibleSymbols { .. });
                prop_assert!(!ok && refused);
            }
        }
        prop_assert!(join_with_options(&ml, 1, &mr, 0, SequenceFilter::default(), &off).is_ok());
    }

    /// Union and concatenation refuse operands whose tables differ on a tape
    /// and give the result, per tape, the first operand's table or else the
    /// second's.
    #[test]
    fn union_and_concat_check_both_tapes(
        a in cyclic_spec(params()),
        b in cyclic_spec(params()),
        k in prop::collection::vec(0u8..4, 4),
    ) {
        type V = VectorFst<TropicalWeight>;
        let (li, lo, ri, ro) = (pick(k[0]), pick(k[1]), pick(k[2]), pick(k[3]));
        let left = with_tables(build::<TropicalWeight>(&a), li.clone(), lo.clone());
        let right = with_tables(build::<TropicalWeight>(&b), ri.clone(), ro.clone());
        let ok = compatible(&li, &ri) && compatible(&lo, &ro);
        let first = |x: &T, y: &T| if x.is_some() { x.clone() } else { y.clone() };
        for (name, r) in [("union", union::<_, _, _, V>(&left, &right)), ("concat", concat::<_, _, _, V>(&left, &right))] {
            if ok {
                expect!(name, r.unwrap(), first(&li, &ri), first(&lo, &ro));
            } else {
                let refused = matches!(r, Err(Error::IncompatibleSymbols { .. }));
                prop_assert!(refused, "{} accepted", name);
            }
        }
    }
}

/// Intersection and difference of acceptors identify the left machine's
/// tape with the right machine's; replacement takes the root rule's tables
/// and refuses a rule with other tables; auto-intersection refuses two
/// tapes with incompatible tables.
#[test]
fn acceptor_operations_replacement_and_auto_intersection() {
    type V = VectorFst<TropicalWeight>;
    let acceptor = |labels: &[u32], t: T| {
        let mut f = V::new();
        let mut q = f.add_state();
        f.set_start(q);
        for &l in labels {
            let r = f.add_state();
            f.add_arc(q, Arc::new(l, l, TropicalWeight::one(), r));
            q = r;
        }
        f.set_final(q, TropicalWeight::one());
        with_tables(f, t.clone(), t)
    };
    let (a, a2, b) = (Some(table("a")), Some(table("a2")), Some(table("b")));
    let x = acceptor(&[1, 2], a.clone());
    let y = acceptor(&[1, 2], a2.clone());
    let z = acceptor(&[1, 2], b.clone());
    let i: V = intersect(&x, &y).unwrap();
    assert!(same(i.input_symbols(), &a) && same(i.output_symbols(), &a2));
    assert_eq!(i.num_arcs_total(), 2);
    assert!(matches!(
        intersect::<_, _, _, V>(&x, &z),
        Err(Error::IncompatibleSymbols { .. })
    ));
    let d: V = difference(&x, &acceptor(&[1], a2.clone())).unwrap();
    assert!(same(d.input_symbols(), &a));
    assert!(matches!(
        difference::<_, _, _, V>(&x, &z),
        Err(Error::IncompatibleSymbols { .. })
    ));
    // replacement
    let mut rules = std::collections::HashMap::new();
    let mut root = acceptor(&[1], a.clone());
    root.add_arc(0, Arc::new(100, 100, TropicalWeight::one(), 1));
    rules.insert(0, root);
    rules.insert(100, acceptor(&[2], a2.clone()));
    let g = ReplaceFst::new(0, rules.clone());
    let r: V = replace(&g).unwrap();
    assert!(same(r.input_symbols(), &a) && same(r.output_symbols(), &a));
    let lazy: V = g.lazy(1000).unwrap().materialize().unwrap();
    assert!(same(lazy.input_symbols(), &a));
    let bounded: V = replace_bounded(&g, 2).unwrap();
    assert!(same(bounded.output_symbols(), &a));
    rules.insert(100, acceptor(&[2], b.clone()));
    let g = ReplaceFst::new(0, rules);
    assert!(matches!(
        replace::<_, V>(&g),
        Err(Error::IncompatibleSymbols { .. })
    ));
    assert!(matches!(
        g.lazy(1000),
        Err(Error::IncompatibleSymbols { .. })
    ));
    // auto-intersection of two tapes
    let mut m = MultiTapeFst::from_fst(&x);
    m.set_tape_symbols(1, b.clone()).unwrap();
    assert!(matches!(
        auto_intersect(&m, 0, 1, 4),
        Err(Error::IncompatibleSymbols { .. })
    ));
    m.set_tape_symbols(1, a2.clone()).unwrap();
    let ai = auto_intersect(&m, 0, 1, 4).unwrap();
    assert!(same(ai.tape_symbols(0), &a) && same(ai.tape_symbols(1), &a2));
    // the error names the remedy
    let e = compose::<_, _, _, V>(&x, &z).unwrap_err().to_string();
    assert!(e.contains("check_symbols"), "{e}");
}
