//! Tests for defects reported against the core crate (KW-n in the progress
//! log), each written from the definition of the operation before the fix,
//! and kept as oracle tests afterwards.

use crate::machines::{self, Bridge, GenParams, Spec, acyclic_spec, cyclic_spec};
use crate::oracle::{self, OArc, OMachine, OSemiring, Rational, Real, Relation, diff_relations};
use arcweight::algorithms::distance::{Direction, ShortestDistanceOptions, shortest_distance_with};
use arcweight::algorithms::synchronize;
use arcweight::prelude::*;
use arcweight::utils::PathIterExt;
use proptest::prelude::*;

type TestResult = std::result::Result<(), String>;

fn same<O: OSemiring>(what: &str, e: &Relation<O>, a: &Relation<O>) -> TestResult {
    diff_relations(e, a).map_or(Ok(()), |d| Err(format!("{what}: {d}")))
}

fn rel<W: Bridge, F: Fst<W>>(f: &F) -> std::result::Result<Relation<W::O>, String> {
    let m = machines::to_oracle::<W, F>(f);
    if m.is_cyclic() {
        return Err("result is cyclic".into());
    }
    Ok(oracle::relation(&m, m.num_states.max(1)))
}

// ---------------------------------------------------------------- KW-8

fn text_round_trip<W>(f: &VectorFst<W>) -> std::result::Result<VectorFst<W>, String>
where
    W: Semiring + std::str::FromStr,
    W::Err: std::error::Error + Send + Sync + 'static,
{
    let mut buf = Vec::new();
    arcweight::io::write_text(f, &mut buf, None, None).map_err(|e| e.to_string())?;
    let mut r = std::io::Cursor::new(buf);
    arcweight::io::read_text(&mut r, None, None).map_err(|e| e.to_string())
}

fn same_machine<W: Semiring>(a: &VectorFst<W>, b: &VectorFst<W>) -> bool {
    a.num_states() == b.num_states()
        && a.start() == b.start()
        && a.states().all(|s| {
            a.final_weight(s) == b.final_weight(s)
                && a.arcs(s).collect::<Vec<_>>() == b.arcs(s).collect::<Vec<_>>()
        })
}

#[test]
fn kw8_text_format_reads_log_min_and_max_weights() {
    // every weight value, including both infinities, survives write then read.
    let mut log = VectorFst::<LogWeight>::new();
    let mut min = VectorFst::<MinWeight>::new();
    let mut max = VectorFst::<MaxWeight>::new();
    for _ in 0..3 {
        log.add_state();
        min.add_state();
        max.add_state();
    }
    log.set_start(0);
    min.set_start(0);
    max.set_start(0);
    log.set_final(2, LogWeight::new(0.25));
    min.set_final(2, MinWeight::new(-1.5));
    max.set_final(2, MaxWeight::new(f32::NEG_INFINITY));
    log.add_arc(
        0,
        Arc::new(1, 2, LogWeight::new(-std::f64::consts::LN_2), 1),
    );
    log.add_arc(1, Arc::new(3, 0, LogWeight::new(1.0e-12), 2));
    min.add_arc(0, Arc::new(1, 2, MinWeight::new(f32::INFINITY), 1));
    min.add_arc(1, Arc::new(3, 0, MinWeight::new(2.5), 2));
    max.add_arc(0, Arc::new(1, 2, MaxWeight::new(7.0), 1));
    max.add_arc(1, Arc::new(3, 0, MaxWeight::new(f32::INFINITY), 2));
    assert!(same_machine(&log, &text_round_trip(&log).unwrap()));
    assert!(same_machine(&min, &text_round_trip(&min).unwrap()));
    assert!(same_machine(&max, &text_round_trip(&max).unwrap()));
    // OpenFst writes infinity as "Infinity".
    assert_eq!("Infinity".parse::<LogWeight>().unwrap(), LogWeight::zero());
    assert_eq!("-Infinity".parse::<MaxWeight>().unwrap(), MaxWeight::zero());
    assert!("x".parse::<LogWeight>().is_err());
}

// ---------------------------------------------------------------- KW-9

/// Whether every accepting path of `f` is synchronized: after the first arc
/// that carries epsilon on some tape, no arc carries labels on both tapes,
/// and labels appear on one tape only from there on.
fn is_synchronized<W: Bridge>(f: &VectorFst<W>) -> bool {
    let m = machines::to_oracle::<W, _>(f);
    // state x phase: 0 = in the synchronized prefix, 1 = only input, 2 = only output
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![(m.start.unwrap_or(0), 0u8)];
    if m.start.is_none() {
        return true;
    }
    while let Some((s, ph)) = stack.pop() {
        if !seen.insert((s, ph)) {
            continue;
        }
        for a in m.arcs.iter().filter(|a| a.src == s) {
            let next = match (ph, a.ilabel != 0, a.olabel != 0) {
                (0, true, true) => 0,
                (0, false, false) => 0,
                (0 | 1, true, false) => 1,
                (0 | 2, false, true) => 2,
                (_, false, false) => ph,
                _ => return false,
            };
            stack.push((a.dst, next));
        }
    }
    true
}

fn check_synchronize<W: Bridge>(spec: &Spec) -> TestResult {
    let f = machines::build::<W>(spec);
    let s: VectorFst<W> = synchronize(&f).map_err(|e| e.to_string())?;
    same::<W::O>(
        "synchronize",
        &machines::spec_relation::<W>(spec),
        &rel::<W, _>(&s)?,
    )?;
    // the definition, on the trimmed result: an epsilon-only arc may occur in
    // the prefix only as the buffering move, so check the label structure
    // after removing those.
    let t: VectorFst<W> = connect(&s).map_err(|e| e.to_string())?;
    if !is_synchronized::<W>(&t) {
        return Err(format!("result is not synchronized: {t:?}"));
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn kw9_synchronize_matches_oracle(spec in acyclic_spec(GenParams::default())) {
        check_synchronize::<IntegerWeight>(&spec).map_err(TestCaseError::fail)?;
        check_synchronize::<LogWeight>(&spec).map_err(TestCaseError::fail)?;
        check_synchronize::<TropicalWeight>(&spec).map_err(TestCaseError::fail)?;
    }
}

#[test]
fn kw9_synchronize_keeps_parallel_epsilon_arcs() {
    // 0 -eps:eps/0-> 1 twice, 1 final 0: relation {("", ""): 0}.
    let mut f = VectorFst::<TropicalWeight>::new();
    f.add_state();
    f.add_state();
    f.set_start(0);
    f.set_final(1, TropicalWeight::new(0.0));
    f.add_arc(0, Arc::new(0, 0, TropicalWeight::new(0.0), 1));
    f.add_arc(0, Arc::new(0, 0, TropicalWeight::new(0.0), 1));
    let s: VectorFst<TropicalWeight> = synchronize(&f).unwrap();
    let r = rel::<TropicalWeight, _>(&s).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[&(vec![], vec![])].0, 0.0);
}

#[test]
fn kw9_synchronize_refuses_unbounded_delay() {
    // a loop reading 1:eps is a cycle with delay +1: no synchronized
    // equivalent exists.
    let mut f = VectorFst::<TropicalWeight>::new();
    f.add_state();
    f.set_start(0);
    f.set_final(0, TropicalWeight::one());
    f.add_arc(0, Arc::new(1, 0, TropicalWeight::one(), 0));
    let r: Result<VectorFst<TropicalWeight>> = synchronize(&f);
    assert!(matches!(r, Err(Error::Precondition { .. })), "{r:?}");
    // a balanced loop (1:eps then eps:2) is accepted and exact.
    let spec = Spec::new(2, &[(0, 1)], &[(0, 1, 0, 1, 1), (1, 0, 2, 2, 0)]);
    let f = machines::build::<IntegerWeight>(&spec);
    let s: VectorFst<IntegerWeight> = synchronize(&f).unwrap();
    let m = machines::to_oracle::<IntegerWeight, _>(&s);
    let e = oracle::relation_bounded(&machines::spec_oracle::<IntegerWeight>(&spec), 3, 3, 64);
    let a = oracle::relation_bounded(&m, 3, 3, 64);
    same::<oracle::Count>("balanced loop", &e, &a).unwrap();
    assert_eq!(e.len(), 4);
}

// ---------------------------------------------------------------- KW-10

#[test]
fn kw10_shortest_path_uses_the_natural_order() {
    // max semiring: 0 (final 0) -1:1/1-> 1 (final one = +inf). Paths: "" with
    // 0, "1" with min(1, +inf) = 1. Plus is max, so the best path is "1".
    let mut f = VectorFst::<MaxWeight>::new();
    f.add_state();
    f.add_state();
    f.set_start(0);
    f.set_final(0, MaxWeight::new(0.0));
    f.set_final(1, MaxWeight::one());
    f.add_arc(0, Arc::new(1, 1, MaxWeight::new(1.0), 1));
    let p: VectorFst<MaxWeight> = shortest_path_single(&f).unwrap();
    let paths: Vec<_> = p.paths_iter().collect();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].input_labels(), vec![1]);
    assert_eq!(*paths[0].weight.value(), 1.0);
}

fn best_by_enumeration<W: NaturallyOrderedSemiring>(f: &VectorFst<W>) -> Option<W> {
    f.paths_iter().map(|p| p.weight).reduce(|a, b| a.plus(&b))
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn kw10_shortest_path_weight_is_the_path_sum(spec in acyclic_spec(GenParams::default())) {
        // in a selective semiring, the single best path has the path sum as
        // its weight: check tropical, max, min.
        let t = machines::build::<TropicalWeight>(&spec);
        let mx: VectorFst<MaxWeight> = {
            let mut g = VectorFst::new();
            for _ in 0..t.num_states() { g.add_state(); }
            g.set_start(0);
            for s in t.states() {
                if let Some(w) = t.final_weight(s) { g.set_final(s, MaxWeight::new(*w.value())); }
                for a in t.arcs(s) {
                    g.add_arc(s, Arc::new(a.ilabel, a.olabel, MaxWeight::new(*a.weight.value()), a.nextstate));
                }
            }
            g
        };
        let pt: VectorFst<TropicalWeight> = shortest_path_single(&t).unwrap();
        let pm: VectorFst<MaxWeight> = shortest_path_single(&mx).unwrap();
        let et = best_by_enumeration(&t);
        let em = best_by_enumeration(&mx);
        let at = best_by_enumeration(&pt);
        let am = best_by_enumeration(&pm);
        prop_assert_eq!(et, at);
        prop_assert_eq!(em, am);
        prop_assert!(pt.paths_iter().count() <= 1 && pm.paths_iter().count() <= 1);
    }
}

// ---------------------------------------------------------------- KW-16

/// Oracle epsilon removal over exact rationals: for each state `p`, the
/// epsilon path sums from `p` solve `x = e_p + x E` (Gauss–Jordan in the
/// oracle), and each non-epsilon arc and final weight is reached through them.
fn oracle_rmeps(m: &OMachine<Rational>) -> OMachine<Rational> {
    let eps = OMachine {
        num_states: m.num_states,
        start: None,
        finals: vec![None; m.num_states],
        arcs: m
            .arcs
            .iter()
            .filter(|a| a.ilabel == 0 && a.olabel == 0)
            .cloned()
            .collect(),
    };
    let mut out = OMachine {
        num_states: m.num_states,
        start: m.start,
        finals: vec![None; m.num_states],
        arcs: Vec::new(),
    };
    for p in 0..m.num_states {
        let mut e = eps.clone();
        e.start = Some(p);
        let d = oracle::real_distances(&e).expect("epsilon system is singular");
        let mut fin = Rational::zero();
        for (q, dq) in d.iter().enumerate() {
            if dq.is_zero() {
                continue;
            }
            for a in m
                .arcs
                .iter()
                .filter(|a| a.src == q && !(a.ilabel == 0 && a.olabel == 0))
            {
                out.arcs.push(OArc {
                    src: p,
                    ilabel: a.ilabel,
                    olabel: a.olabel,
                    weight: dq.times(&a.weight),
                    dst: a.dst,
                });
            }
            if let Some(f) = &m.finals[q] {
                fin = fin.plus(&dq.times(f));
            }
        }
        if !fin.is_zero() {
            out.finals[p] = Some(fin);
        }
    }
    out
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn kw16_remove_epsilons_matches_oracle_on_acyclic_machines(
        spec in acyclic_spec(GenParams::default()),
    ) {
        fn check<W: Bridge>(spec: &Spec) -> TestResult {
            let f = machines::build::<W>(spec);
            let r: VectorFst<W> = remove_epsilons(&f).map_err(|e| e.to_string())?;
            for s in r.states() {
                if r.arcs(s).any(|a| a.ilabel == 0 && a.olabel == 0) {
                    return Err("epsilon arc left".into());
                }
            }
            same::<W::O>("remove_epsilons", &machines::spec_relation::<W>(spec), &rel::<W, _>(&r)?)
        }
        check::<ProbabilityWeight>(&spec).map_err(TestCaseError::fail)?;
        check::<LogWeight>(&spec).map_err(TestCaseError::fail)?;
        check::<TropicalWeight>(&spec).map_err(TestCaseError::fail)?;
        check::<RealWeight>(&spec).map_err(TestCaseError::fail)?;
        check::<IntegerWeight>(&spec).map_err(TestCaseError::fail)?;
        check::<BooleanWeight>(&spec).map_err(TestCaseError::fail)?;
    }

    #[test]
    fn kw16_remove_epsilons_closes_epsilon_cycles_exactly(
        spec in cyclic_spec(GenParams { epsilon_percent: 60, ..GenParams::default() }),
    ) {
        // weights code/32, so every row of the epsilon matrix sums to at most
        // 8 * 3/32 < 1 and every epsilon path sum exists.
        let mut f = VectorFst::<ProbabilityWeight>::new();
        for _ in 0..spec.num_states { f.add_state(); }
        f.set_start(spec.start as StateId);
        let mut m = OMachine {
            num_states: spec.num_states,
            start: Some(spec.start),
            finals: vec![None; spec.num_states],
            arcs: Vec::new(),
        };
        for (s, c) in spec.finals.iter().enumerate() {
            if let Some(c) = c {
                f.set_final(s as StateId, ProbabilityWeight::new(*c as f64 / 32.0));
                m.finals[s] = Some(Rational::new(*c as i128, 32));
            }
        }
        for &(s, i, o, c, d) in &spec.arcs {
            f.add_arc(s as StateId, Arc::new(i, o, ProbabilityWeight::new(c as f64 / 32.0), d as StateId));
            m.arcs.push(OArc { src: s, ilabel: i, olabel: o, weight: Rational::new(c as i128, 32), dst: d });
        }
        let r: VectorFst<ProbabilityWeight> = remove_epsilons(&f).map_err(|e| TestCaseError::fail(e.to_string()))?;
        let expected = oracle_rmeps(&m);
        // both machines are epsilon-free, so every cycle reads a symbol and
        // bounded enumeration is exhaustive for the kept string pairs.
        let e = oracle::relation_bounded(&expected.map(|w| Real(w.to_f64())), 3, 3, 64);
        let a = oracle::relation_bounded(&machines::to_oracle::<ProbabilityWeight, _>(&r), 3, 3, 64);
        same::<Real>("remove_epsilons (cyclic)", &e, &a).map_err(TestCaseError::fail)?;
    }
}

#[test]
fn kw16_remove_epsilons_reproducer() {
    // 0 -eps/0.25-> 1 (final 0.25): relation {"": 0.0625}.
    let mut f = VectorFst::<ProbabilityWeight>::new();
    f.add_state();
    f.add_state();
    f.set_start(0);
    f.set_final(1, ProbabilityWeight::new(0.25));
    f.add_arc(0, Arc::epsilon(ProbabilityWeight::new(0.25), 1));
    let r: VectorFst<ProbabilityWeight> = remove_epsilons(&f).unwrap();
    assert_eq!(*r.final_weight(0).unwrap().value(), 0.0625);
}

#[test]
fn remove_epsilons_refuses_a_divergent_epsilon_cycle() {
    let mut f = VectorFst::<ProbabilityWeight>::new();
    f.add_state();
    f.set_start(0);
    f.set_final(0, ProbabilityWeight::one());
    f.add_arc(0, Arc::epsilon(ProbabilityWeight::new(1.0), 0));
    let r: Result<VectorFst<ProbabilityWeight>> = remove_epsilons(&f);
    assert!(matches!(r, Err(Error::Precondition { .. })), "{r:?}");
}

// ---------------------------------------------------------------- KW-23

#[test]
fn kw23_paths_continue_through_final_states() {
    // 0 (final 1.0) -eps/0-> 1 (final 0): two accepting paths.
    let mut f = VectorFst::<TropicalWeight>::new();
    f.add_state();
    f.add_state();
    f.set_start(0);
    f.set_final(0, TropicalWeight::new(1.0));
    f.set_final(1, TropicalWeight::new(0.0));
    f.add_arc(0, Arc::epsilon(TropicalWeight::new(0.0), 1));
    let mut w: Vec<f32> = f.paths_iter().map(|p| *p.weight.value()).collect();
    w.sort_by(f32::total_cmp);
    assert_eq!(w, vec![0.0, 1.0]);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn kw23_paths_iterator_yields_every_path_of_an_acyclic_machine(
        spec in acyclic_spec(GenParams::default()),
    ) {
        let f = machines::build::<IntegerWeight>(&spec);
        let mut expected: Vec<(Vec<u32>, Vec<u32>, i128)> =
            oracle::paths(&machines::spec_oracle::<IntegerWeight>(&spec), spec.num_states)
                .into_iter()
                .map(|(i, o, w)| (i, o, w.0))
                .collect();
        let strip = |v: Vec<u32>| v.into_iter().filter(|&l| l != 0).collect::<Vec<_>>();
        let mut actual: Vec<(Vec<u32>, Vec<u32>, i128)> = f
            .paths_iter()
            .map(|p| (strip(p.input_labels()), strip(p.output_labels()), *p.weight.value() as i128))
            .collect();
        expected.sort();
        actual.sort();
        prop_assert_eq!(expected, actual);
    }
}

#[test]
fn kw23_threshold_filters_in_the_natural_order() {
    // max semiring: paths of weight 1 and 3; a threshold of 2 keeps the
    // paths at least as good as 2, that is, the one of weight 3.
    let mut f = VectorFst::<MaxWeight>::new();
    f.add_state();
    f.add_state();
    f.set_start(0);
    f.set_final(1, MaxWeight::one());
    f.add_arc(0, Arc::new(1, 1, MaxWeight::new(1.0), 1));
    f.add_arc(0, Arc::new(2, 2, MaxWeight::new(3.0), 1));
    let kept: Vec<_> = f
        .paths_iter()
        .with_weight_threshold(MaxWeight::new(2.0))
        .collect();
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].input_labels(), vec![2]);
}

// ---------------------------------------------------------------- KW-11, KW-12, KW-17

#[test]
fn kw11_minimize_keeps_a_minimal_machine() {
    // one state, start, final 0, no arcs: already minimal.
    let mut f = VectorFst::<TropicalWeight>::new();
    f.add_state();
    f.set_start(0);
    f.set_final(0, TropicalWeight::new(0.0));
    let m: VectorFst<TropicalWeight> = minimize(&f).unwrap();
    assert_eq!(m.num_states(), 1);
    assert_eq!(m.num_arcs_total(), 0);
    assert_eq!(
        m.final_weight(m.start().unwrap()),
        Some(&TropicalWeight::new(0.0))
    );
}

#[test]
fn kw17_determinize_drops_cancelled_subset_entries() {
    // eps/0.5 -> 2 (final -1); eps arcs -1, 0.5, 0.5 into the non-final
    // state 1 (they cancel), which has four 1:1/-1 self-loops and no final
    // weight. The only accepting path is the first: {"": -0.5}.
    let mut f = VectorFst::<RealWeight>::new();
    for _ in 0..3 {
        f.add_state();
    }
    f.set_start(0);
    f.add_arc(0, Arc::epsilon(RealWeight::new(0.5), 2));
    f.add_arc(0, Arc::epsilon(RealWeight::new(-1.0), 1));
    f.add_arc(0, Arc::epsilon(RealWeight::new(0.5), 1));
    f.add_arc(0, Arc::epsilon(RealWeight::new(0.5), 1));
    for _ in 0..4 {
        f.add_arc(1, Arc::new(1, 1, RealWeight::new(-1.0), 1));
    }
    f.set_final(2, RealWeight::new(-1.0));
    let d: VectorFst<RealWeight> = determinize(&f).unwrap();
    let m = machines::to_oracle::<RealWeight, _>(&d);
    let r = oracle::relation_bounded(&m, 4, 4, 32);
    assert_eq!(r.len(), 1, "{r:?}");
    assert!((r[&(vec![], vec![])].0 + 0.5).abs() < 1e-12);
}

#[test]
fn kw12_push_refuses_cancelling_potentials() {
    // 0 -1:1/1-> 1 (final 1), 0 -2:2/-1-> 1: V(0) = 1 - 1 = 0, yet 0 is on
    // accepting paths ({1: 1, 2: -1}); no reweighting by V exists.
    let mut f = VectorFst::<RealWeight>::new();
    f.add_state();
    f.add_state();
    f.set_start(0);
    f.set_final(1, RealWeight::one());
    f.add_arc(0, Arc::new(1, 1, RealWeight::new(1.0), 1));
    f.add_arc(0, Arc::new(2, 2, RealWeight::new(-1.0), 1));
    let p: Result<VectorFst<RealWeight>> = arcweight::algorithms::push_weights(&f);
    assert!(matches!(p, Err(Error::Precondition { .. })), "{p:?}");
}

/// The KW-12 / KW-17 machine over the reals: 0 -eps/0.5-> 3 (final -1),
/// 0 -eps/-1-> 2 twice, 2 final 0.125. Relation {"": 0.5 * -1 + 2 * (-1 * 0.125)} = {"": -0.75}.
fn cancelling_real_machine() -> VectorFst<RealWeight> {
    let mut f = VectorFst::<RealWeight>::new();
    for _ in 0..4 {
        f.add_state();
    }
    f.set_start(0);
    f.set_final(3, RealWeight::new(-1.0));
    f.set_final(2, RealWeight::new(0.125));
    f.add_arc(0, Arc::epsilon(RealWeight::new(0.5), 3));
    f.add_arc(0, Arc::epsilon(RealWeight::new(-1.0), 2));
    f.add_arc(0, Arc::epsilon(RealWeight::new(-1.0), 2));
    f
}

#[test]
fn kw12_kw17_real_weights_with_cancellation() {
    let f = cancelling_real_machine();
    let expected = rel::<RealWeight, _>(&f).unwrap();
    assert_eq!(expected[&(vec![], vec![])].0, -0.75);
    let d: Result<VectorFst<RealWeight>> = determinize(&f);
    match d {
        Ok(d) => {
            same::<Real>("determinize", &expected, &rel::<RealWeight, _>(&d).unwrap()).unwrap()
        }
        Err(e) => assert!(matches!(e, Error::SemiringRequirement { .. }), "{e:?}"),
    }
    let p: Result<VectorFst<RealWeight>> = arcweight::algorithms::push_weights(&f);
    match p {
        Ok(p) => same::<Real>(
            "push_weights",
            &expected,
            &rel::<RealWeight, _>(&p).unwrap(),
        )
        .unwrap(),
        Err(e) => assert!(
            matches!(
                e,
                Error::SemiringRequirement { .. } | Error::Precondition { .. }
            ),
            "{e:?}"
        ),
    }
}

// ---------------------------------------------------------------- weight and label pushing

fn check_push<W>(spec: &Spec) -> TestResult
where
    W: Bridge + DivisibleSemiring,
{
    let f = machines::build::<W>(spec);
    let expected = machines::spec_relation::<W>(spec);
    for to_initial in [true, false] {
        let cfg = arcweight::algorithms::PushConfig {
            push_to_initial: to_initial,
            ..Default::default()
        };
        let p: VectorFst<W> =
            arcweight::algorithms::push(&f, cfg.clone()).map_err(|e| e.to_string())?;
        same::<W::O>(
            &format!("push (to initial: {to_initial})"),
            &expected,
            &rel::<W, _>(&p)?,
        )?;
        // pushing twice changes nothing more (the potentials of a pushed
        // machine are one, except at the start state)
        let pp: VectorFst<W> = arcweight::algorithms::push(&p, cfg).map_err(|e| e.to_string())?;
        same::<W::O>("push twice", &expected, &rel::<W, _>(&pp)?)?;
        if to_initial {
            // stochastic: at every non-start state on an accepting path, the
            // weights leaving it (arcs and final) sum to one
            let d = shortest_distance_with(
                &p,
                &ShortestDistanceOptions {
                    direction: Direction::Reverse,
                    ..Default::default()
                },
            )
            .map_err(|e| e.to_string())?;
            for q in p.states() {
                if Some(q) == p.start() || Semiring::is_zero(&d[q as usize]) {
                    continue;
                }
                if !d[q as usize].approx_eq(&W::one(), 1e-9) {
                    return Err(format!(
                        "state {q} of the pushed machine has potential {}",
                        d[q as usize]
                    ));
                }
            }
        }
    }
    let l: VectorFst<W> = arcweight::algorithms::push_labels(&f).map_err(|e| e.to_string())?;
    same::<W::O>("push_labels", &expected, &rel::<W, _>(&l)?)?;
    // labels pushed: from every state of the input other than the start, the
    // output strings to the final states have no common first symbol (the
    // states added for output chains are in the middle of an emission)
    let m = machines::to_oracle::<W, _>(&l);
    for q in 0..spec.num_states.min(m.num_states) {
        if Some(q) == m.start {
            continue;
        }
        let mut mq = m.clone();
        mq.start = Some(q);
        let outs: Vec<Vec<u32>> = oracle::relation(&mq, m.num_states.max(1))
            .into_keys()
            .map(|(_, o)| o)
            .collect();
        if !outs.is_empty() && outs.iter().all(|o| !o.is_empty() && o[0] == outs[0][0]) {
            return Err(format!(
                "state {q} still has the common output prefix {}",
                outs[0][0]
            ));
        }
    }
    let r: VectorFst<W> =
        arcweight::algorithms::push_labels_to_final(&f).map_err(|e| e.to_string())?;
    same::<W::O>("push_labels_to_final", &expected, &rel::<W, _>(&r)?)?;
    // labels pushed: into every state of the input other than the start, the
    // output strings from the start state have no common last symbol
    let m = machines::to_oracle::<W, _>(&r);
    for q in 0..spec.num_states.min(m.num_states) {
        if Some(q) == m.start {
            continue;
        }
        let mut mq = m.clone();
        mq.finals = vec![None; m.num_states];
        mq.finals[q] = Some(<W::O as oracle::OSemiring>::one());
        let outs: Vec<Vec<u32>> = oracle::relation(&mq, m.num_states.max(1))
            .into_keys()
            .map(|(_, o)| o)
            .collect();
        if !outs.is_empty()
            && outs
                .iter()
                .all(|o| !o.is_empty() && o.last() == outs[0].last())
        {
            return Err(format!(
                "state {q} still has the common output suffix {}",
                outs[0][outs[0].len() - 1]
            ));
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn push_preserves_the_relation(spec in acyclic_spec(GenParams::default())) {
        check_push::<TropicalWeight>(&spec).map_err(TestCaseError::fail)?;
        check_push::<LogWeight>(&spec).map_err(TestCaseError::fail)?;
        check_push::<ProbabilityWeight>(&spec).map_err(TestCaseError::fail)?;
    }

    #[test]
    fn minimize_and_determinize_preserve_the_relation(spec in acyclic_spec(GenParams::default())) {
        // acceptors without epsilons, so determinization is defined and its
        // result has one arc per label at each state
        let mut a = spec.acceptor();
        for arc in &mut a.arcs {
            if arc.1 == 0 { arc.1 = 1; arc.2 = 1; }
        }
        let f = machines::build::<TropicalWeight>(&a);
        let expected = machines::spec_relation::<TropicalWeight>(&a);
        let d: VectorFst<TropicalWeight> = determinize(&f).unwrap();
        same::<oracle::MinPlus>("determinize", &expected, &rel::<TropicalWeight, _>(&d).map_err(TestCaseError::fail)?).map_err(TestCaseError::fail)?;
        for q in d.states() {
            let mut labels: Vec<u32> = d.arcs(q).map(|x| x.ilabel).collect();
            let n = labels.len();
            labels.dedup();
            labels.sort();
            labels.dedup();
            prop_assert_eq!(labels.len(), n, "determinized state {} has two arcs with one label", q);
        }
        let m: VectorFst<TropicalWeight> = minimize(&f).unwrap();
        same::<oracle::MinPlus>("minimize", &expected, &rel::<TropicalWeight, _>(&m).map_err(TestCaseError::fail)?).map_err(TestCaseError::fail)?;
        prop_assert!(m.num_states() <= d.num_states().max(1));
        // KW-18: the probability semiring can be determinized and minimized
        let pf = machines::build::<ProbabilityWeight>(&a);
        let pe = machines::spec_relation::<ProbabilityWeight>(&a);
        let pd: VectorFst<ProbabilityWeight> = determinize(&pf).unwrap();
        same::<Real>("determinize (probability)", &pe, &rel::<ProbabilityWeight, _>(&pd).map_err(TestCaseError::fail)?).map_err(TestCaseError::fail)?;
        let pm: VectorFst<ProbabilityWeight> = minimize(&pf).unwrap();
        same::<Real>("minimize (probability)", &pe, &rel::<ProbabilityWeight, _>(&pm).map_err(TestCaseError::fail)?).map_err(TestCaseError::fail)?;
        let lw = machines::build::<RealWeight>(&a);
        let dr: VectorFst<RealWeight> = determinize(&lw).unwrap();
        same::<Real>("determinize (real)", &machines::spec_relation::<RealWeight>(&a), &rel::<RealWeight, _>(&dr).map_err(TestCaseError::fail)?).map_err(TestCaseError::fail)?;
    }
}

#[test]
fn push_potentials_of_the_dropped_0_3_0_test() {
    // restored from 0.3.0 `test_compute_potentials` (dropped in 8763478):
    // tropical 0 -a/0-> 1 -b/0.5-> 2 (final 0): reverse potentials 0.5, 0.5, 0;
    // pushing to the start leaves 0.5 on the first arc and 0 elsewhere.
    let mut f = VectorFst::<TropicalWeight>::new();
    for _ in 0..3 {
        f.add_state();
    }
    f.set_start(0);
    f.set_final(2, TropicalWeight::new(0.0));
    f.add_arc(0, Arc::new(1, 1, TropicalWeight::new(0.0), 1));
    f.add_arc(1, Arc::new(2, 2, TropicalWeight::new(0.5), 2));
    let p: VectorFst<TropicalWeight> = arcweight::algorithms::push_weights(&f).unwrap();
    assert_eq!(p.arcs(0).next().unwrap().weight, TropicalWeight::new(0.5));
    assert_eq!(p.arcs(1).next().unwrap().weight, TropicalWeight::new(0.0));
    assert_eq!(p.final_weight(2), Some(&TropicalWeight::new(0.0)));
}

#[test]
fn kw18_log_star_is_the_geometric_series() {
    // a = -ln 0.5: a* = -ln(1 / (1 - 0.5)) = -ln 2.
    let a = LogWeight::new(std::f64::consts::LN_2);
    assert!((a.star().value() + std::f64::consts::LN_2).abs() < 1e-12);
    assert_eq!(*LogWeight::new(0.0).star().value(), f64::NEG_INFINITY);
}

// ---------------------------------------------------------------- KW-19

#[cfg(feature = "parallel")]
mod parallel_distances {
    use super::*;
    use arcweight::algorithms::parallel::{
        delta_stepping_shortest_distance, shortest_distance_parallel,
    };

    #[test]
    fn kw19_one_path_counted_once() {
        // log semiring, 0 -1/0-> 1: d(1) = one (0 in -ln form), not -ln 2.
        let mut f = VectorFst::<LogWeight>::new();
        f.add_state();
        f.add_state();
        f.set_start(0);
        f.add_arc(0, Arc::new(1, 1, LogWeight::new(0.0), 1));
        let d = shortest_distance_parallel(&f).unwrap();
        assert_eq!(*d[1].value(), 0.0);
    }

    fn scaled<W: Bridge>(spec: &Spec, f: impl Fn(u8) -> W) -> VectorFst<W> {
        let mut g = VectorFst::<W>::new();
        for _ in 0..spec.num_states {
            g.add_state();
        }
        g.set_start(spec.start as StateId);
        for &(s, i, o, c, d) in &spec.arcs {
            g.add_arc(s as StateId, Arc::new(i, o, f(c), d as StateId));
        }
        g
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

        #[test]
        fn parallel_distances_equal_sequential(
            spec in cyclic_spec(GenParams { max_states: 8, max_arcs: 14, ..GenParams::default() }),
            acyc in acyclic_spec(GenParams { max_states: 8, max_arcs: 14, ..GenParams::default() }),
        ) {
            // probability weights code/64: every row sums below 14 * 3/64 < 1, so every
            // cycle converges
            let p = scaled::<ProbabilityWeight>(&spec, |c| ProbabilityWeight::new(c as f64 / 64.0));
            let a = shortest_distance(&p).unwrap();
            let b = shortest_distance_parallel(&p).unwrap();
            for (x, y) in a.iter().zip(&b) {
                prop_assert!((x.value() - y.value()).abs() <= 1e-9 * x.value().abs().max(1.0), "{x} vs {y}");
            }
            let l = scaled::<LogWeight>(&spec, |c| LogWeight::new(-(c as f64 / 64.0).ln()));
            let a = shortest_distance(&l).unwrap();
            let b = shortest_distance_parallel(&l).unwrap();
            for (x, y) in a.iter().zip(&b) {
                prop_assert!(x.approx_eq(y, 1e-9), "{x} vs {y}");
            }
            let t = scaled::<TropicalWeight>(&spec, |c| TropicalWeight::new(c as f32));
            let a = shortest_distance(&t).unwrap();
            prop_assert_eq!(&a, &shortest_distance_parallel(&t).unwrap());
            prop_assert_eq!(&a, &delta_stepping_shortest_distance(&t, 1.0).unwrap());
            prop_assert_eq!(&a, &delta_stepping_shortest_distance(&t, 2.5).unwrap());
            let i = machines::build::<IntegerWeight>(&acyc);
            prop_assert_eq!(shortest_distance(&i).unwrap(), shortest_distance_parallel(&i).unwrap());
            // a divergent cycle is refused by both
            let big = scaled::<ProbabilityWeight>(&spec, |_| ProbabilityWeight::new(1.0));
            prop_assert_eq!(shortest_distance(&big).is_err(), shortest_distance_parallel(&big).is_err());
        }
    }
}

// ---------------------------------------------------------------- KW-21

#[test]
fn kw21_replace_removes_the_non_terminal_from_both_tapes() {
    // root 0 -1:1-> 1 -200:200-> 2 (final), rule 200: 0 -2:2-> 1 -3:3-> 2
    // (final): the relation is {("1 2 3", "1 2 3")}.
    use arcweight::algorithms::{ReplaceFst, replace};
    let chain = |labels: &[u32]| {
        let mut f = VectorFst::<IntegerWeight>::new();
        let mut q = f.add_state();
        f.set_start(q);
        for &l in labels {
            let n = f.add_state();
            f.add_arc(q, Arc::new(l, l, IntegerWeight::one(), n));
            q = n;
        }
        f.set_final(q, IntegerWeight::one());
        f
    };
    let mut rules = std::collections::HashMap::new();
    rules.insert(100, chain(&[1, 200]));
    rules.insert(200, chain(&[2, 3]));
    let r: VectorFst<IntegerWeight> = replace(&ReplaceFst::new(100, rules)).unwrap();
    let rel = rel::<IntegerWeight, _>(&r).unwrap();
    assert_eq!(rel.len(), 1);
    assert_eq!(rel[&(vec![1, 2, 3], vec![1, 2, 3])].0, 1);
}

/// The relation of a root spec in which arcs with input label `nt` stand
/// for the relation `sub`: by enumeration of the root's paths, substituting
/// every pair of `sub` at each non-terminal arc.
fn substitute(root: &Spec, nt: u32, sub: &Relation<oracle::Count>) -> Relation<oracle::Count> {
    type Partial = (Vec<u32>, Vec<u32>, i128);
    let mut out: Relation<oracle::Count> = Relation::new();
    let mut stack: Vec<(usize, Partial)> = vec![(root.start, (vec![], vec![], 1))];
    while let Some((q, (i, o, w))) = stack.pop() {
        if let Some(c) = root.finals[q] {
            let e = out
                .entry((i.clone(), o.clone()))
                .or_insert(oracle::Count(0));
            e.0 += w * c as i128;
        }
        for &(s, il, ol, c, d) in &root.arcs {
            if s != q {
                continue;
            }
            if il == nt {
                for ((si, so), sw) in sub {
                    let mut ni = i.clone();
                    ni.extend(si);
                    let mut no = o.clone();
                    no.extend(so);
                    stack.push((d, (ni, no, w * c as i128 * sw.0)));
                }
            } else {
                let mut ni = i.clone();
                let mut no = o.clone();
                if il != 0 {
                    ni.push(il);
                }
                if ol != 0 {
                    no.push(ol);
                }
                stack.push((d, (ni, no, w * c as i128)));
            }
        }
    }
    out.retain(|_, w| w.0 != 0);
    out
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn kw21_replace_is_context_free_substitution(
        root in acyclic_spec(GenParams { max_label: 4, ..GenParams::default() }),
        sub in acyclic_spec(GenParams::default()),
    ) {
        use arcweight::algorithms::{ReplaceFst, replace};
        // label 4 on the input tape is the non-terminal
        let mut rules = std::collections::HashMap::new();
        rules.insert(100, machines::build::<IntegerWeight>(&root));
        rules.insert(4, machines::build::<IntegerWeight>(&sub));
        let sub_rel = machines::spec_relation::<IntegerWeight>(&sub);
        let expected = substitute(&root, 4, &sub_rel);
        let r: VectorFst<IntegerWeight> = replace(&ReplaceFst::new(100, rules)).unwrap();
        same::<oracle::Count>("replace", &expected, &rel::<IntegerWeight, _>(&r).map_err(TestCaseError::fail)?)
            .map_err(TestCaseError::fail)?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn replace_bounded_is_substitution_to_the_depth(
        root in acyclic_spec(GenParams { max_label: 4, ..GenParams::default() }),
        sub in acyclic_spec(GenParams { max_label: 4, max_states: 4, max_arcs: 5, ..GenParams::default() }),
        depth in 0usize..4,
    ) {
        use arcweight::algorithms::{ReplaceFst, replace, replace_bounded};
        // label 4 is the non-terminal of the rule `sub`, which may call itself.
        let mut rules = std::collections::HashMap::new();
        rules.insert(100, machines::build::<IntegerWeight>(&root));
        rules.insert(4, machines::build::<IntegerWeight>(&sub));
        // rel(level): the relation of `sub` called at nesting `level`; a call
        // beyond `depth` contributes nothing.
        let mut inner: Relation<oracle::Count> = Relation::new();
        for _level in (1..=depth).rev() {
            inner = substitute(&sub, 4, &inner);
        }
        let expected = substitute(&root, 4, &inner);
        let grammar = ReplaceFst::new(100, rules);
        let r: VectorFst<IntegerWeight> = replace_bounded(&grammar, depth).unwrap();
        same::<oracle::Count>("replace_bounded", &expected, &rel::<IntegerWeight, _>(&r).map_err(TestCaseError::fail)?)
            .map_err(TestCaseError::fail)?;
        // the eager form refuses exactly the recursive grammars, and agrees
        // with the bounded form at depth 1 otherwise.
        let recursive = sub.arcs.iter().any(|a| a.1 == 4);
        let calls = root.arcs.iter().any(|a| a.1 == 4);
        prop_assert_eq!(grammar.cyclic_dependencies().is_some(), recursive && calls);
        // a recursive call is a tail call when its target has no arcs and is
        // final with weight one (code 1); the eager form accepts recursion
        // made of tail calls only (right-linear) and refuses the rest.
        let tail = |a: &(usize, u32, u32, u8, usize)| {
            sub.finals[a.4] == Some(1) && !sub.arcs.iter().any(|b| b.0 == a.4)
        };
        let right_linear = sub.arcs.iter().filter(|a| a.1 == 4).all(tail);
        match replace::<IntegerWeight, VectorFst<_>>(&grammar) {
            Ok(e) if !(recursive && calls) => {
                let b: VectorFst<IntegerWeight> = replace_bounded(&grammar, 1).unwrap();
                same::<oracle::Count>("replace vs bounded", &rel::<IntegerWeight, _>(&b).map_err(TestCaseError::fail)?,
                    &rel::<IntegerWeight, _>(&e).map_err(TestCaseError::fail)?).map_err(TestCaseError::fail)?;
            }
            Ok(_) => {
                // its relation is checked by replace_right_linear_recursion
                prop_assert!(right_linear, "a non-tail recursive call was accepted");
            }
            Err(Error::Precondition { message, .. }) => {
                prop_assert!(recursive && calls && !right_linear);
                prop_assert!(message.contains("[100, 4, 4]") || message.contains("[4, 4]"), "{}", message);
            }
            Err(e) => prop_assert!(false, "unexpected error {e}"),
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn replace_right_linear_recursion(
        root in acyclic_spec(GenParams { max_label: 4, ..GenParams::default() }),
        sub in acyclic_spec(GenParams { max_label: 4, max_states: 4, max_arcs: 5, ..GenParams::default() }),
        extra in prop::collection::vec((0usize..4, 1u8..=3), 1..=2),
    ) {
        use arcweight::algorithms::{ReplaceFst, replace};
        // the rule `sub` (non-terminal 4) is made right-linear: a new state t
        // without arcs, final with weight one, and every call of 4 in `sub`
        // goes to t (a tail call); arcs out of the start read a symbol other
        // than 4, so every level of recursion reads an input symbol and the
        // strings of length at most L come from derivations at most L deep.
        let mut sub = sub;
        let t = sub.num_states;
        sub.num_states += 1;
        sub.finals.push(Some(1));
        for a in &mut sub.arcs {
            if a.0 == sub.start && (a.1 == 0 || a.1 == 4) {
                a.1 = 1;
            }
            if a.1 == 4 {
                a.4 = t;
            }
        }
        for &(s, c) in &extra {
            let s = s % (t.max(1));
            if s != sub.start {
                sub.arcs.push((s, 4, 0, c, t));
            }
        }
        let mut root = root;
        root.arcs.push((root.start, 4, 0, 1, root.num_states - 1));
        let mut rules = std::collections::HashMap::new();
        rules.insert(100, machines::build::<IntegerWeight>(&root));
        rules.insert(4, machines::build::<IntegerWeight>(&sub));
        let grammar = ReplaceFst::new(100, rules);
        let e: VectorFst<IntegerWeight> = replace(&grammar)
            .map_err(|e| TestCaseError::fail(format!("right-linear grammar refused: {e}")))?;
        // the oracle: iterated substitution to depth L + 1, restricted to
        // inputs of length at most L, against the expansion's relation by
        // enumeration bounded on input length (outputs bounded generously).
        const L: usize = 4;
        let mut inner: Relation<oracle::Count> = Relation::new();
        for _ in 0..=L + 1 {
            inner = oracle::restrict(&substitute(&sub, 4, &inner), L, 64);
        }
        let expected = oracle::restrict(&substitute(&root, 4, &inner), L, 64);
        let m = machines::to_oracle::<IntegerWeight, _>(&e);
        let got = oracle::restrict(&oracle::relation_bounded(&m, L, 64, 400), L, 64);
        same::<oracle::Count>("right-linear replace", &expected, &got).map_err(TestCaseError::fail)?;
    }
}

#[test]
fn replace_refuses_recursion_that_is_not_right_linear() {
    use arcweight::algorithms::{ReplaceFst, replace};
    // S -> a S b: the call of S is followed by b, so it is not a tail call.
    let mut s = VectorFst::<BooleanWeight>::new();
    let q: Vec<_> = (0..4).map(|_| s.add_state()).collect();
    s.set_start(q[0]);
    s.set_final(q[0], BooleanWeight::one());
    s.set_final(q[3], BooleanWeight::one());
    s.add_arc(q[0], Arc::new(1, 1, BooleanWeight::one(), q[1]));
    s.add_arc(q[1], Arc::new(100, 100, BooleanWeight::one(), q[2]));
    s.add_arc(q[2], Arc::new(2, 2, BooleanWeight::one(), q[3]));
    let grammar = ReplaceFst::new(100, std::collections::HashMap::from([(100, s)]));
    match replace::<BooleanWeight, VectorFst<_>>(&grammar) {
        Err(Error::Precondition { message, .. }) => {
            assert!(message.contains("not a tail call"), "{message}");
        }
        other => panic!("{other:?}"),
    }
    // S -> a S | (empty): right-linear, the language a*.
    let mut r = VectorFst::<BooleanWeight>::new();
    let q: Vec<_> = (0..3).map(|_| r.add_state()).collect();
    r.set_start(q[0]);
    r.set_final(q[0], BooleanWeight::one());
    r.set_final(q[2], BooleanWeight::one());
    r.add_arc(q[0], Arc::new(1, 1, BooleanWeight::one(), q[1]));
    r.add_arc(q[1], Arc::new(100, 100, BooleanWeight::one(), q[2]));
    let grammar = ReplaceFst::new(100, std::collections::HashMap::from([(100, r)]));
    let e: VectorFst<BooleanWeight> = replace(&grammar).unwrap();
    let m = machines::to_oracle::<BooleanWeight, _>(&e);
    let got = oracle::relation_bounded(&m, 5, 5, 100);
    let want: Vec<Vec<u32>> = (0..=5).map(|n| vec![1; n]).collect();
    let keys: Vec<Vec<u32>> = got.keys().map(|k| k.0.clone()).collect();
    assert_eq!(keys, want);
}

// ---------------------------------------------------------------- KW-22

#[test]
fn kw22_encode_keeps_final_weights() {
    // one state, final weight 2.0: decode(encode(f)) has final weight 2.0, and
    // the encoded acceptor carries it on an arc.
    let mut f = VectorFst::<IntegerWeight>::new();
    f.add_state();
    f.set_start(0);
    f.set_final(0, IntegerWeight::new(2));
    let (e, table) = arcweight::algorithms::encode(&f).unwrap();
    assert_eq!(e.num_arcs_total(), 1);
    let d = arcweight::algorithms::decode(&e, &table).unwrap();
    assert_eq!(d.num_states(), 1);
    assert_eq!(d.final_weight(0), Some(&IntegerWeight::new(2)));
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn kw22_encode_then_decode_is_the_identity(spec in acyclic_spec(GenParams::default())) {
        fn check<W: Bridge + std::hash::Hash + Eq>(spec: &Spec) -> TestResult {
            let f = machines::build::<W>(spec);
            let (e, table) = arcweight::algorithms::encode(&f).map_err(|e| e.to_string())?;
            // the encoded acceptor has one path per input path, with weight one
            let n_in = oracle::path_count(&machines::spec_oracle::<W>(spec), spec.num_states);
            let m = machines::to_oracle::<TropicalWeight, _>(&e);
            if oracle::path_count(&m, m.num_states) != n_in {
                return Err("encoded machine has a different number of paths".into());
            }
            let d = arcweight::algorithms::decode(&e, &table).map_err(|e| e.to_string())?;
            if !same_machine(&f, &d) {
                return Err(format!("decode(encode(f)) differs: {d:?}"));
            }
            Ok(())
        }
        check::<IntegerWeight>(&spec).map_err(TestCaseError::fail)?;
        check::<TropicalWeight>(&spec).map_err(TestCaseError::fail)?;
        check::<LogWeight>(&spec).map_err(TestCaseError::fail)?;
        check::<ProbabilityWeight>(&spec).map_err(TestCaseError::fail)?;
    }
}

// ---------------------------------------------------------------- KW-26

#[test]
fn kw26_difference_of_machines_without_arcs() {
    // a = {"": 1.0}, b = one non-final state: a - b = a.
    let mut a = VectorFst::<TropicalWeight>::new();
    a.add_state();
    a.set_start(0);
    a.set_final(0, TropicalWeight::new(1.0));
    let mut b = VectorFst::<TropicalWeight>::new();
    b.add_state();
    b.set_start(0);
    let d: VectorFst<TropicalWeight> = arcweight::algorithms::difference(&a, &b).unwrap();
    let r = rel::<TropicalWeight, _>(&d).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[&(vec![], vec![])].0, 1.0);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn difference_keeps_exactly_the_strings_not_in_the_second(
        a in acyclic_spec(GenParams::default()),
        b in acyclic_spec(GenParams::default()),
    ) {
        // acceptors with epsilons on both: the difference keeps the weight of
        // `a` on each string that `b` does not accept, in counting and log.
        fn check<W: Bridge + DivisibleSemiring + std::hash::Hash + Ord>(a: &Spec, b: &Spec) -> TestResult {
            let (a, b) = (a.acceptor(), b.acceptor());
            let fa = machines::build::<W>(&a);
            let fb = machines::build::<W>(&b);
            let ra = machines::spec_relation::<W>(&a);
            let rb = machines::spec_relation::<W>(&b);
            let expected: Relation<W::O> = ra.into_iter().filter(|(k, _)| !rb.contains_key(k)).collect();
            let d: VectorFst<W> = arcweight::algorithms::difference(&fa, &fb).map_err(|e| e.to_string())?;
            same::<W::O>("difference", &expected, &rel::<W, _>(&d)?)
        }
        check::<TropicalWeight>(&a, &b).map_err(TestCaseError::fail)?;
        check::<LogWeight>(&a, &b).map_err(TestCaseError::fail)?;
        check::<ProbabilityWeight>(&a, &b).map_err(TestCaseError::fail)?;
    }
}

// ---------------------------------------------------------------- KW-27

mod sampling {
    use super::*;
    use arcweight::algorithms::{RandGenConfig, randgen};
    use std::collections::BTreeMap;

    fn drawn_paths<W: Semiring>(r: &VectorFst<W>) -> Vec<(Vec<u32>, W)> {
        // each chain from the start state is one drawn path
        let Some(s) = r.start() else {
            return Vec::new();
        };
        r.arcs(s)
            .map(|a| {
                let mut labels = vec![a.ilabel];
                let mut w = a.weight.clone();
                let mut q = a.nextstate;
                while let Some(b) = r.arcs(q).next() {
                    labels.push(b.ilabel);
                    w = w.times(&b.weight);
                    q = b.nextstate;
                }
                let labels = labels.into_iter().filter(|&l| l != 0).collect();
                (
                    labels,
                    w.times(r.final_weight(q).expect("chain ends final")),
                )
            })
            .collect()
    }

    #[test]
    fn kw27_walks_end_in_final_states() {
        // 0 -1-> 1, no final state: no accepting path, nothing is drawn.
        let mut f = VectorFst::<TropicalWeight>::new();
        f.add_state();
        f.add_state();
        f.set_start(0);
        f.add_arc(0, Arc::new(1, 1, TropicalWeight::one(), 1));
        let cfg = RandGenConfig {
            npath: 5,
            seed: Some(1),
            ..Default::default()
        };
        let r: VectorFst<TropicalWeight> = randgen(&f, cfg).unwrap();
        assert_eq!(r.num_states(), 0);
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

        #[test]
        fn drawn_paths_are_accepting_paths(spec in acyclic_spec(GenParams::default()), seed in 0u64..1000, weighted in any::<bool>()) {
            let f = machines::build::<IntegerWeight>(&spec);
            let all: std::collections::BTreeSet<(Vec<u32>, i64)> =
                oracle::paths(&machines::spec_oracle::<IntegerWeight>(&spec), spec.num_states)
                    .into_iter().map(|(i, _, w)| (i, w.0 as i64)).collect();
            let cfg = RandGenConfig { npath: 20, max_length: 50, weighted, seed: Some(seed) };
            let r: VectorFst<IntegerWeight> = randgen(&f, cfg.clone()).unwrap();
            let drawn = drawn_paths(&r);
            prop_assert_eq!(drawn.len(), if all.is_empty() { 0 } else { 20 });
            for (labels, w) in &drawn {
                prop_assert!(all.contains(&(labels.clone(), *w.value())), "{:?} is not an accepting path", (labels, w));
            }
            // the same seed gives the same machine
            let again: VectorFst<IntegerWeight> = randgen(&f, cfg).unwrap();
            prop_assert!(same_machine(&r, &again));
        }
    }

    #[test]
    fn weighted_sampling_follows_the_path_distribution() {
        // probability machine with paths a (0.1 * 0.5), b (0.3 * 1), "" (0.2) and
        // a cycle-free branch c d (0.4 * 0.5 * 1): Z = 0.05 + 0.3 + 0.2 + 0.2 = 0.75.
        let mut f = VectorFst::<ProbabilityWeight>::new();
        for _ in 0..4 {
            f.add_state();
        }
        f.set_start(0);
        f.set_final(0, ProbabilityWeight::new(0.2));
        f.set_final(1, ProbabilityWeight::new(0.5));
        f.set_final(2, ProbabilityWeight::new(1.0));
        f.add_arc(0, Arc::new(1, 1, ProbabilityWeight::new(0.1), 1));
        f.add_arc(0, Arc::new(2, 2, ProbabilityWeight::new(0.3), 2));
        f.add_arc(0, Arc::new(3, 3, ProbabilityWeight::new(0.4), 3));
        f.add_arc(3, Arc::new(4, 4, ProbabilityWeight::new(0.5), 2));
        let n = 40_000;
        let cfg = RandGenConfig {
            npath: n,
            max_length: 10,
            weighted: true,
            seed: Some(2024),
        };
        let r: VectorFst<ProbabilityWeight> = randgen(&f, cfg).unwrap();
        let mut counts: BTreeMap<Vec<u32>, usize> = BTreeMap::new();
        for (labels, _) in drawn_paths(&r) {
            *counts.entry(labels).or_default() += 1;
        }
        let expected = [
            (vec![], 0.2),
            (vec![1], 0.05),
            (vec![2], 0.3),
            (vec![3, 4], 0.2),
        ];
        for (labels, m) in expected {
            let p = m / 0.75;
            let got = *counts.get(&labels).unwrap_or(&0) as f64 / n as f64;
            let sd = (p * (1.0 - p) / n as f64).sqrt();
            assert!((got - p).abs() < 5.0 * sd, "{labels:?}: {got} vs {p}");
        }
        assert_eq!(counts.len(), 4);
    }
}

// ---------------------------------------------------------------- KW-24

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn kw24_condense_is_the_weighted_condensation(spec in cyclic_spec(GenParams { max_states: 7, max_arcs: 12, ..GenParams::default() })) {
        let f = machines::build::<IntegerWeight>(&spec);
        let c = arcweight::algorithms::condense(&f).unwrap();
        // brute force: states p, q share a component iff each reaches the other
        let n = spec.num_states;
        let mut reach = vec![vec![false; n]; n];
        for (q, row) in reach.iter_mut().enumerate() { row[q] = true; }
        for _ in 0..n {
            for &(s, _, _, _, d) in &spec.arcs {
                for p in 0..n {
                    if reach[p][s] { reach[p][d] = true; }
                }
            }
        }
        let comp = arcweight::algorithms::structure::components(&f);
        for p in 0..n {
            for q in 0..n {
                prop_assert_eq!(comp.component[p] == comp.component[q], reach[p][q] && reach[q][p]);
            }
        }
        // expected arcs and finals, by summing over the input
        let mut arcs: std::collections::BTreeMap<(u32, u32, u32, u32), i64> = Default::default();
        let mut finals: std::collections::BTreeMap<u32, i64> = Default::default();
        for &(s, i, o, w, d) in &spec.arcs {
            let (cs, cd) = (comp.component[s], comp.component[d]);
            if cs != cd { *arcs.entry((cs, i, o, cd)).or_default() += w as i64; }
        }
        for (q, fw) in spec.finals.iter().enumerate() {
            if let Some(fw) = fw { *finals.entry(comp.component[q]).or_default() += *fw as i64; }
        }
        let mut got_arcs: std::collections::BTreeMap<(u32, u32, u32, u32), i64> = Default::default();
        let mut got_finals: std::collections::BTreeMap<u32, i64> = Default::default();
        for s in c.states() {
            for a in c.arcs(s) { *got_arcs.entry((s, a.ilabel, a.olabel, a.nextstate)).or_default() += *a.weight.value(); }
            if let Some(w) = c.final_weight(s) { got_finals.insert(s, *w.value()); }
        }
        prop_assert_eq!(arcs, got_arcs);
        prop_assert_eq!(finals, got_finals);
        prop_assert_eq!(c.num_states(), comp.num_components);
        prop_assert_eq!(c.start(), Some(comp.component[spec.start]));
    }
}

// ---------------------------------------------------------------- KW-25

proptest! {
    #![proptest_config(ProptestConfig { cases: 48, ..ProptestConfig::default() })]

    #[test]
    fn kw25_borrowed_arrays_build_the_same_machine(spec in cyclic_spec(GenParams::default())) {
        use arcweight::interchange::{MachineArraysRef, from_arrays, from_arrays_ref, to_arrays};
        let f = machines::build::<LogWeight>(&spec);
        let a = to_arrays(&f);
        // separate buffers, as a caller holding its own arrays would have
        let (fw, off, tg, lb, wt) = (a.final_weights.clone(), a.arc_offsets.clone(), a.arc_targets.clone(), a.arc_labels.clone(), a.arc_weights.clone());
        let syms = vec![None, None];
        let view = MachineArraysRef {
            schema_version: a.schema_version, encoding: a.encoding, num_tapes: 2, start: a.start,
            final_weights: &fw, arc_offsets: &off, arc_targets: &tg, arc_labels: &lb, arc_weights: &wt, symbols: &syms,
        };
        let g: VectorFst<LogWeight> = from_arrays_ref(view).unwrap();
        let h: VectorFst<LogWeight> = from_arrays(&a).unwrap();
        prop_assert!(same_machine(&g, &h) && same_machine(&f, &g));
        // a broken view is refused like broken arrays
        let bad = MachineArraysRef { arc_offsets: &off[..off.len() - 1], ..view };
        prop_assert!(from_arrays_ref::<LogWeight, VectorFst<LogWeight>>(bad).is_err());
    }
}

#[test]
fn kw30_expectations_refuse_tropical_machines_even_when_empty() {
    use arcweight::algorithms::expectation::{entropy, total_weight};
    let f = VectorFst::<TropicalWeight>::new();
    assert!(matches!(
        total_weight(&f),
        Err(Error::SemiringRequirement { .. })
    ));
    assert!(matches!(
        entropy(&f),
        Err(Error::SemiringRequirement { .. })
    ));
    let mut g = VectorFst::<TropicalWeight>::new();
    g.add_state();
    g.set_start(0);
    assert!(matches!(
        total_weight(&g),
        Err(Error::SemiringRequirement { .. })
    ));
}

// ---------------------------------------------------------------- D12, D13

#[test]
fn d12_string_zero_is_not_a_string() {
    let ff = StringWeight::from_bytes(vec![0xFF]);
    assert!(!Semiring::is_zero(&ff));
    assert_ne!(ff, StringWeight::zero());
    // [0xFF] behaves as a string: lcp with "\xFF\x01" is itself, products concatenate
    let ff1 = StringWeight::from_bytes(vec![0xFF, 1]);
    assert_eq!(ff.plus(&ff1), ff);
    assert_eq!(ff.times(&ff).as_bytes(), &[0xFF, 0xFF]);
    // zero annihilates and is the identity of the sum
    assert!(Semiring::is_zero(&ff.times(&StringWeight::zero())));
    assert_eq!(StringWeight::zero().plus(&ff), ff);
}

fn string_weight() -> impl Strategy<Value = StringWeight> {
    prop_oneof![
        1 => Just(StringWeight::zero()),
        6 => prop::collection::vec(prop_oneof![Just(0xFFu8), 0u8..3], 0..4).prop_map(StringWeight::from_bytes),
    ]
}

fn union_gallic()
-> impl Strategy<Value = arcweight::semiring::gallic::UnionGallicWeight<IntegerWeight>> {
    prop::collection::vec((prop::collection::vec(1u32..3, 0..3), 0i64..3), 0..4).prop_map(|v| {
        arcweight::semiring::gallic::UnionGallicWeight::from_pairs(
            v.into_iter()
                .map(|(l, w)| (l, IntegerWeight::new(w)))
                .collect(),
        )
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    #[test]
    fn d12_string_semiring_laws(a in string_weight(), b in string_weight(), c in string_weight()) {
        let z = StringWeight::zero();
        let o = StringWeight::one();
        prop_assert_eq!(a.plus(&b).plus(&c), a.plus(&b.plus(&c)));
        prop_assert_eq!(a.plus(&b), b.plus(&a));
        prop_assert_eq!(a.plus(&a), a.clone());
        prop_assert_eq!(a.times(&b).times(&c), a.times(&b.times(&c)));
        prop_assert_eq!(a.plus(&z), a.clone());
        prop_assert_eq!(a.times(&o), a.clone());
        prop_assert_eq!(o.times(&a), a.clone());
        prop_assert!(Semiring::is_zero(&a.times(&z)) && Semiring::is_zero(&z.times(&a)));
        // the left string semiring is left distributive: c(a + b) = ca + cb
        prop_assert_eq!(c.times(&a.plus(&b)), c.times(&a).plus(&c.times(&b)));
    }

    #[test]
    fn d13_union_gallic_semiring_laws(a in union_gallic(), b in union_gallic(), c in union_gallic()) {
        use arcweight::semiring::gallic::UnionGallicWeight as U;
        let z = U::<IntegerWeight>::zero();
        let o = U::<IntegerWeight>::one();
        prop_assert_eq!(a.plus(&b).plus(&c), a.plus(&b.plus(&c)));
        prop_assert_eq!(a.plus(&b), b.plus(&a));
        prop_assert_eq!(a.times(&b).times(&c), a.times(&b.times(&c)));
        prop_assert_eq!(a.times(&b.plus(&c)), a.times(&b).plus(&a.times(&c)));
        prop_assert_eq!(a.plus(&b).times(&c), a.times(&c).plus(&b.times(&c)));
        prop_assert_eq!(a.plus(&z), a.clone());
        prop_assert_eq!(a.times(&o), a.clone());
        prop_assert_eq!(o.times(&a), a.clone());
        prop_assert!(Semiring::is_zero(&a.times(&z)));
        // the definition: the weight of a string in a sum is the sum of its weights
        let s = a.plus(&b);
        for (l, w) in s.pairs() {
            let get = |x: &U<IntegerWeight>| x.pairs().iter().find(|p| &p.0 == l).map_or(0, |p| *p.1.value());
            prop_assert_eq!(*w.value(), get(&a) + get(&b));
        }
        // reversal is an anti-homomorphism and an involution
        use arcweight::semiring::Reversible;
        prop_assert_eq!(a.times(&b).reverse(), b.reverse().times(&a.reverse()));
        prop_assert_eq!(a.reverse().reverse(), a.clone());
    }
}

#[test]
fn string_semiring_is_only_left_distributive() {
    let (a, b, c) = (
        StringWeight::from_string("1"),
        StringWeight::from_string("2"),
        StringWeight::from_string("1"),
    );
    assert_ne!(a.plus(&b).times(&c), a.times(&c).plus(&b.times(&c)));
    assert!(StringWeight::properties().left_semiring && !StringWeight::properties().right_semiring);
}

#[test]
fn d16_gallic_value_does_not_panic() {
    use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
    let w = GallicWeight::<TropicalWeight, LeftGallic>::new(vec![1, 2], TropicalWeight::new(0.5));
    assert_eq!(w.value(), &(vec![1, 2], *TropicalWeight::new(0.5).value()));
    let v = GallicWeight::<TropicalWeight, LeftGallic>::new(vec![1], TropicalWeight::new(1.0));
    assert_eq!(w.times(&v).value().0, vec![1, 2, 1]);
    // in-place operations refresh the cached value
    let mut x = w.clone();
    let _ = x.value();
    x.times_assign(&v);
    assert_eq!(x.value().0, vec![1, 2, 1]);
    x.plus_assign(&v);
    assert_eq!(x.value().0, vec![1]);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    // the parallel partition refinement agrees with the sequential one
    // (state count) and keeps the relation, with and without the feature;
    // without weight pushing both are the coarsest Moore partition of the
    // machine as it stands, and the minimizations, which push first, have
    // as many states as Brzozowski's.
    #[test]
    fn minimize_parallel_equals_partition_refinement(spec in acyclic_spec(GenParams::default())) {
        use arcweight::algorithms::parallel::{merge_equivalent_states_parallel, minimize_parallel};
        let f = machines::build::<TropicalWeight>(&spec.acceptor());
        let d: VectorFst<TropicalWeight> = determinize(&f).unwrap();
        let p: VectorFst<TropicalWeight> = merge_equivalent_states_parallel(&d).unwrap();
        let h: VectorFst<TropicalWeight> = merge_equivalent_states(&d).unwrap();
        // the coarsest partition by Moore refinement over accessible states:
        // states agree on final weight and on the set of (labels, weight,
        // target block) of their arcs.
        let n = d.num_states();
        let mut block: Vec<usize> = (0..n).map(|q| match d.final_weight(q as u32) {
            Some(w) => 1 + (w.value().to_bits() as usize % 1_000_003), None => 0 }).collect();
        loop {
            let sigs: Vec<(usize, Vec<(u32, u32, u32, usize)>)> = (0..n).map(|q| {
                let mut v: Vec<_> = d.arcs(q as u32).map(|a| (a.ilabel, a.olabel, a.weight.value().to_bits(), block[a.nextstate as usize])).collect();
                v.sort(); v.dedup();
                (block[q], v)
            }).collect();
            let mut ids = std::collections::BTreeMap::new();
            let next: Vec<usize> = sigs.iter().map(|sg| { let l = ids.len(); *ids.entry(sg.clone()).or_insert(l) }).collect();
            let stable = ids.len() == block.iter().collect::<std::collections::BTreeSet<_>>().len();
            block = next;
            if stable { break; }
        }
        let coarsest = block.iter().collect::<std::collections::BTreeSet<_>>().len();
        prop_assert_eq!(h.num_states(), coarsest, "merge_equivalent_states");
        prop_assert_eq!(p.num_states(), coarsest, "merge_equivalent_states_parallel");
        same::<oracle::MinPlus>("merge_equivalent_states", &rel::<TropicalWeight, _>(&d).map_err(TestCaseError::fail)?,
            &rel::<TropicalWeight, _>(&h).map_err(|e| TestCaseError::fail(format!("merge: {e}")))?).map_err(TestCaseError::fail)?;
        same::<oracle::MinPlus>("merge_equivalent_states_parallel", &rel::<TropicalWeight, _>(&d).map_err(TestCaseError::fail)?,
            &rel::<TropicalWeight, _>(&p).map_err(|e| TestCaseError::fail(format!("parallel: {e} {d:?} {p:?}")))?).map_err(TestCaseError::fail)?;
        // Brzozowski's construction removes epsilons, which the partition
        // refinement reads as a label: the sizes agree on epsilon-free input
        let epsilon_free = d.states().all(|q| d.arcs(q).all(|a| a.ilabel != 0));
        let brzozowski: VectorFst<TropicalWeight> = minimize(&d).unwrap();
        for (what, m) in [
            ("minimize_hopcroft", minimize_hopcroft::<_, _, VectorFst<TropicalWeight>>(&d).unwrap()),
            ("minimize_parallel", minimize_parallel::<_, _, VectorFst<TropicalWeight>>(&d).unwrap()),
        ] {
            if epsilon_free {
                prop_assert_eq!(m.num_states(), brzozowski.num_states(), "{}", what);
            }
            same::<oracle::MinPlus>(what, &rel::<TropicalWeight, _>(&d).map_err(TestCaseError::fail)?,
                &rel::<TropicalWeight, _>(&m).map_err(|e| TestCaseError::fail(format!("{what}: {e}")))?).map_err(TestCaseError::fail)?;
        }
    }
}

#[test]
fn kw34_hopcroft_keeps_the_relation_with_a_dead_state() {
    // 0 -3-> 3, 0 -1-> 1 (three copies), 0 -2-> 2, 1 -3-> 3; 1 and 2 final
    // (weight 0); 3 dead. Relation {"1": 0, "2": 0}.
    let mut f = VectorFst::<TropicalWeight>::new();
    for _ in 0..4 {
        f.add_state();
    }
    f.set_start(0);
    f.set_final(1, TropicalWeight::one());
    f.set_final(2, TropicalWeight::one());
    f.add_arc(0, Arc::new(3, 3, TropicalWeight::one(), 3));
    for _ in 0..3 {
        f.add_arc(0, Arc::new(1, 1, TropicalWeight::one(), 1));
    }
    f.add_arc(0, Arc::new(2, 2, TropicalWeight::one(), 2));
    f.add_arc(1, Arc::new(3, 3, TropicalWeight::one(), 3));
    let d: VectorFst<TropicalWeight> = determinize(&f).unwrap();
    let expected = rel::<TropicalWeight, _>(&d).unwrap();
    assert_eq!(expected.len(), 2);
    let h: VectorFst<TropicalWeight> = minimize_hopcroft(&d).unwrap();
    assert_eq!(
        rel::<TropicalWeight, _>(&h).unwrap(),
        expected,
        "hopcroft {h:?} from {d:?}"
    );
    let p: VectorFst<TropicalWeight> =
        arcweight::algorithms::parallel::minimize_parallel(&d).unwrap();
    assert_eq!(rel::<TropicalWeight, _>(&p).unwrap(), expected, "parallel");
    let m: VectorFst<TropicalWeight> = minimize(&d).unwrap();
    assert_eq!(
        rel::<TropicalWeight, _>(&m).unwrap(),
        expected,
        "brzozowski"
    );
}

// ---------------------------------------------------------------- D21

#[test]
fn d21_acyclicity_and_topological_sorting_are_separate_properties() {
    use arcweight::properties::PropertyFlags;
    // start 0 -> 1; a self-loop on state 2, which the start does not reach.
    // ACYCLIC covers the whole state graph (false), INITIAL_ACYCLIC the part
    // reachable from the start (true), TOP_SORTED that every arc goes to a
    // higher state (false: the loop).
    let mut f = VectorFst::<TropicalWeight>::new();
    for _ in 0..3 {
        f.add_state();
    }
    f.set_start(0);
    f.set_final(1, TropicalWeight::one());
    f.add_arc(0, Arc::new(1, 1, TropicalWeight::one(), 1));
    f.add_arc(2, Arc::new(1, 1, TropicalWeight::one(), 2));
    let p = f.properties();
    assert!(!p.has_property(PropertyFlags::ACYCLIC));
    assert!(p.has_property(PropertyFlags::CYCLIC));
    assert!(p.has_property(PropertyFlags::INITIAL_ACYCLIC));
    assert!(!p.has_property(PropertyFlags::TOP_SORTED));

    // acyclic but numbered against the arcs: 1 -> 0, start 1.
    let mut g = VectorFst::<TropicalWeight>::new();
    g.add_state();
    g.add_state();
    g.set_start(1);
    g.set_final(0, TropicalWeight::one());
    g.add_arc(1, Arc::new(1, 1, TropicalWeight::one(), 0));
    let p = g.properties();
    assert!(p.has_property(PropertyFlags::ACYCLIC));
    assert!(p.has_property(PropertyFlags::INITIAL_ACYCLIC));
    assert!(!p.has_property(PropertyFlags::TOP_SORTED));

    // a chain of 200,000 states: the search is iterative (no stack overflow)
    // and the chain is acyclic and sorted.
    let mut h = VectorFst::<TropicalWeight>::new();
    for _ in 0..200_000 {
        h.add_state();
    }
    h.set_start(0);
    for q in 0..199_999u32 {
        h.add_arc(q, Arc::new(1, 1, TropicalWeight::one(), q + 1));
    }
    let p = h.properties();
    assert!(p.has_property(PropertyFlags::ACYCLIC));
    assert!(p.has_property(PropertyFlags::TOP_SORTED));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn d21_cycle_properties_match_brute_force(spec in cyclic_spec(GenParams::default())) {
        use arcweight::properties::PropertyFlags;
        let f = machines::build::<TropicalWeight>(&spec);
        let n = spec.num_states;
        // reach[p][q]: a path of at least one arc from p to q (closure of
        // the arc relation by repeated squaring of boolean matrices)
        let mut reach = vec![vec![false; n]; n];
        for &(s, _, _, _, d) in &spec.arcs {
            reach[s][d] = true;
        }
        for k in 0..n {
            for p in 0..n {
                for q in 0..n {
                    if reach[p][k] && reach[k][q] {
                        reach[p][q] = true;
                    }
                }
            }
        }
        let from_start = |q: usize| q == spec.start || reach[spec.start][q];
        let cyclic = (0..n).any(|q| reach[q][q]);
        let initial_cyclic = (0..n).any(|q| from_start(q) && reach[q][q]);
        let sorted = spec.arcs.iter().all(|a| a.4 > a.0);
        let p = f.properties();
        prop_assert_eq!(p.has_property(PropertyFlags::ACYCLIC), !cyclic);
        prop_assert_eq!(p.has_property(PropertyFlags::CYCLIC), cyclic);
        prop_assert_eq!(p.has_property(PropertyFlags::INITIAL_ACYCLIC), !initial_cyclic);
        prop_assert_eq!(p.has_property(PropertyFlags::TOP_SORTED), sorted);
        prop_assert_eq!(
            p.has_property(PropertyFlags::ACCESSIBLE),
            (0..n).all(from_start)
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn d21_functional_is_reported_only_for_functional_machines(spec in acyclic_spec(GenParams::default())) {
        use arcweight::properties::PropertyFlags;
        let f = machines::build::<TropicalWeight>(&spec);
        let p = f.properties();
        if p.has_property(PropertyFlags::FUNCTIONAL) {
            let r = machines::spec_relation::<TropicalWeight>(&spec);
            let inputs: std::collections::BTreeSet<_> = r.keys().map(|k| k.0.clone()).collect();
            prop_assert_eq!(inputs.len(), r.len(), "an input with two outputs: {:?}", r);
        }
    }
}

#[test]
fn d21_an_input_epsilon_arc_is_not_reported_functional() {
    use arcweight::properties::PropertyFlags;
    // 0 (final) -eps:5-> 1 (final): the empty input has outputs "" and "5".
    let mut f = VectorFst::<TropicalWeight>::new();
    f.add_state();
    f.add_state();
    f.set_start(0);
    f.set_final(0, TropicalWeight::one());
    f.set_final(1, TropicalWeight::one());
    f.add_arc(0, Arc::new(0, 5, TropicalWeight::one(), 1));
    assert!(!f.properties().has_property(PropertyFlags::FUNCTIONAL));
}

// ------------------------------------------------- on-demand replacement

/// The relation of an arc source, over paths whose input has at most `l`
/// symbols, by depth-first enumeration (counting weights).
fn source_relation<S: arcweight::algorithms::compose::ArcSource<IntegerWeight>>(
    src: &S,
    l: usize,
) -> std::result::Result<Relation<oracle::Count>, String> {
    let mut out: Relation<oracle::Count> = Relation::new();
    let Some(start) = src.start().map_err(|e| e.to_string())? else {
        return Ok(out);
    };
    let mut stack = vec![(start, vec![], vec![], 1i128, 0usize)];
    while let Some((q, i, o, w, steps)) = stack.pop() {
        if steps > 200 {
            return Err("a path of more than 200 arcs within the input bound".into());
        }
        if let Some(f) = src.final_weight(q).map_err(|e| e.to_string())? {
            out.entry((i.clone(), o.clone()))
                .or_insert(oracle::Count(0))
                .0 += w * *f.value() as i128;
        }
        for a in src.arcs(q).map_err(|e| e.to_string())?.iter() {
            let mut ni: Vec<u32> = i.clone();
            let mut no: Vec<u32> = o.clone();
            if a.ilabel != 0 {
                ni.push(a.ilabel);
            }
            if a.olabel != 0 {
                no.push(a.olabel);
            }
            if ni.len() <= l {
                stack.push((
                    a.nextstate,
                    ni,
                    no,
                    w * *a.weight.value() as i128,
                    steps + 1,
                ));
            }
        }
    }
    out.retain(|_, w| w.0 != 0);
    Ok(out)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    #[test]
    fn lazy_replace_is_context_free_substitution(
        root in acyclic_spec(GenParams { max_label: 4, ..GenParams::default() }),
        sub in acyclic_spec(GenParams { max_label: 4, max_states: 5, max_arcs: 5, ..GenParams::default() }),
        explicit in any::<bool>(),
        extra in prop::collection::vec((0usize..4, 1usize..4, 1u8..=3), 1..=3),
    ) {
        use arcweight::algorithms::{LazyReplace, ReplaceFst, ReturnArcType, replace};
        // the root calls the rule, and the rule calls itself on forward arcs
        // (a recursion that is not right-linear in general)
        let mut root = root;
        root.arcs.push((root.start, 4, 0, 1, root.num_states - 1));
        let mut sub = sub;
        for &(src, step, c) in &extra {
            // a state after the start, and a later state
            let src = 1 + src % (sub.num_states - 1);
            let dst = (src + step).min(sub.num_states - 1);
            if dst > src {
                sub.arcs.push((src, 4, 0, c, dst));
            }
        }
        // the rule `sub` (non-terminal 4) may call itself anywhere; arcs out
        // of its start read a symbol, so every level of recursion reads an
        // input symbol and inputs of length at most L come from derivations
        // at most L deep.
        for a in &mut sub.arcs {
            if a.0 == sub.start && (a.1 == 0 || a.1 == 4) {
                a.1 = 1;
            }
        }
        let mut rules = std::collections::HashMap::new();
        rules.insert(100, machines::build::<IntegerWeight>(&root));
        rules.insert(4, machines::build::<IntegerWeight>(&sub));
        let mut grammar = ReplaceFst::new(100, rules);
        if explicit {
            grammar.config.return_arc_type = ReturnArcType::Explicit;
        }
        let lazy = LazyReplace::new(&grammar, 100_000).unwrap();
        const L: usize = 4;
        let got = source_relation(&lazy, L).map_err(TestCaseError::fail)?;
        if !explicit {
            // the oracle: iterated substitution past depth L, restricted
            let mut inner: Relation<oracle::Count> = Relation::new();
            for _ in 0..=L + 1 {
                inner = oracle::restrict(&substitute(&sub, 4, &inner), L, 64);
            }
            let expected = oracle::restrict(&substitute(&root, 4, &inner), L, 64);
            same::<oracle::Count>("lazy replace", &expected, &oracle::restrict(&got, L, 64))
                .map_err(TestCaseError::fail)?;
        }
        // wherever the eager form expands the grammar, the lazy relation is
        // its relation, for both return types (explicit labels included)
        if let Ok(e) = replace::<IntegerWeight, VectorFst<_>>(&grammar) {
            let eager = oracle::restrict(
                &oracle::relation_bounded(&machines::to_oracle::<IntegerWeight, _>(&e), L, 64, 400),
                L,
                64,
            );
            same::<oracle::Count>("lazy vs eager replace", &eager, &oracle::restrict(&got, L, 64))
                .map_err(TestCaseError::fail)?;
            // a finite expansion materializes, with the same relation
            if grammar.cyclic_dependencies().is_none() {
                let m: VectorFst<IntegerWeight> = lazy.materialize().unwrap();
                same::<oracle::Count>("materialized", &rel::<IntegerWeight, _>(&e).map_err(TestCaseError::fail)?,
                    &rel::<IntegerWeight, _>(&m).map_err(TestCaseError::fail)?).map_err(TestCaseError::fail)?;
            }
        }
    }
}

#[test]
fn lazy_replace_of_a_non_right_linear_grammar_is_read_on_demand() {
    use arcweight::algorithms::compose::{ComposeOptions, LazyCompose, Leaf, SequenceFilter};
    use arcweight::algorithms::{LazyReplace, ReplaceFst};
    // S -> 1 S 2 | (empty): the language 1^n 2^n, refused by replace.
    let mut s = VectorFst::<IntegerWeight>::new();
    let q: Vec<_> = (0..4).map(|_| s.add_state()).collect();
    s.set_start(q[0]);
    s.set_final(q[0], IntegerWeight::one());
    s.set_final(q[3], IntegerWeight::one());
    s.add_arc(q[0], Arc::new(1, 1, IntegerWeight::one(), q[1]));
    s.add_arc(q[1], Arc::new(100, 100, IntegerWeight::one(), q[2]));
    s.add_arc(q[2], Arc::new(2, 2, IntegerWeight::one(), q[3]));
    let grammar = ReplaceFst::new(100, std::collections::HashMap::from([(100, s)]));
    let lazy = LazyReplace::new(&grammar, 10_000).unwrap();
    let acceptor = |w: &[u32]| {
        let mut f = VectorFst::<IntegerWeight>::new();
        let mut q = f.add_state();
        f.set_start(q);
        for &l in w {
            let n = f.add_state();
            f.add_arc(q, Arc::new(l, l, IntegerWeight::one(), n));
            q = n;
        }
        f.set_final(q, IntegerWeight::one());
        f
    };
    // composing with an acceptor reads a finite part: 1^k 2^k is accepted
    // once, 1^k 2^(k+1) not at all.
    for k in 0..4usize {
        for extra in 0..2usize {
            let w: Vec<u32> = std::iter::repeat_n(1, k)
                .chain(std::iter::repeat_n(2, k + extra))
                .collect();
            let a = acceptor(&w);
            let c = LazyCompose::new(
                Leaf(&a),
                &lazy,
                SequenceFilter::default(),
                &ComposeOptions::default(),
            )
            .unwrap();
            let (m, _) = c.materialize::<VectorFst<IntegerWeight>>().unwrap();
            let r = rel::<IntegerWeight, _>(&m).unwrap();
            let count = r.get(&(w.clone(), w.clone())).map_or(0, |c| c.0);
            assert_eq!(count, i128::from(extra == 0), "k {k} extra {extra}");
            assert_eq!(r.len(), usize::from(extra == 0));
        }
    }
    // the start state is the root's start with an empty stack
    let st = lazy.call_stack(0).unwrap();
    assert_eq!(st, (vec![], 100, 0));
    // the whole machine is infinite: materializing it is refused
    assert!(matches!(
        lazy.materialize::<VectorFst<IntegerWeight>>(),
        Err(Error::BudgetExceeded { .. })
    ));
}

#[test]
fn lazy_replace_honours_its_state_budget_at_every_limit() {
    use arcweight::algorithms::{LazyReplace, ReplaceFst, replace};
    // S -> 1 A 2, A -> 3: 5 states in the lazy expansion (S's 4 states and
    // A's 2, minus none shared... counted below from an unlimited run)
    let chain = |labels: &[u32]| {
        let mut f = VectorFst::<IntegerWeight>::new();
        let mut q = f.add_state();
        f.set_start(q);
        for &l in labels {
            let n = f.add_state();
            f.add_arc(q, Arc::new(l, l, IntegerWeight::one(), n));
            q = n;
        }
        f.set_final(q, IntegerWeight::one());
        f
    };
    let grammar = ReplaceFst::new(
        100,
        std::collections::HashMap::from([(100, chain(&[1, 200, 2])), (200, chain(&[3]))]),
    );
    let full: VectorFst<IntegerWeight> = LazyReplace::new(&grammar, usize::MAX)
        .unwrap()
        .materialize()
        .unwrap();
    // S has 4 states, A has 2: 6 states, the same relation as replace
    assert_eq!(full.num_states(), 6);
    let eager: VectorFst<IntegerWeight> = replace(&grammar).unwrap();
    assert_eq!(
        rel::<IntegerWeight, _>(&full).unwrap(),
        rel::<IntegerWeight, _>(&eager).unwrap()
    );
    for limit in 0..6 {
        let r = LazyReplace::new(&grammar, limit)
            .and_then(|l| l.materialize::<VectorFst<IntegerWeight>>());
        assert!(
            matches!(r, Err(Error::BudgetExceeded { limit: l, .. }) if l == limit),
            "limit {limit}"
        );
    }
}

// ---------------------------------------------------------------- D26

#[test]
fn d26_a_cost_of_minus_infinity_is_not_zero() {
    // zero is the cost +inf; -inf is an infinite mass (what the star of a
    // divergent log weight returns), and a machine must keep it.
    assert!(num_traits::Zero::is_zero(&LogWeight::new(f64::INFINITY)));
    assert!(!num_traits::Zero::is_zero(&LogWeight::new(
        f64::NEG_INFINITY
    )));
    assert!(num_traits::Zero::is_zero(&TropicalWeight::new(
        f32::INFINITY
    )));
    assert!(!num_traits::Zero::is_zero(&TropicalWeight::new(
        f32::NEG_INFINITY
    )));
    let divergent = LogWeight::new(-1.0).star();
    assert!(!num_traits::Zero::is_zero(&divergent));
    let mut f = VectorFst::<LogWeight>::new();
    let s = f.add_state();
    f.set_start(s);
    f.set_final(s, divergent);
    assert_eq!(f.final_weight(s), Some(&LogWeight::new(f64::NEG_INFINITY)));
    let mut t = VectorFst::<TropicalWeight>::new();
    let s = t.add_state();
    t.set_start(s);
    t.set_final(s, TropicalWeight::new(f32::NEG_INFINITY));
    assert!(t.final_weight(s).is_some());
}

// G1 to G3: found while writing the Gallic law tests (see the log, session 7).

#[test]
fn g1_gallic_operators_keep_zero_the_identity() {
    use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
    type G = GallicWeight<TropicalWeight, LeftGallic>;
    // 0.3.0's `+` called the variant's sum directly: lcp([1, 2], []) = [], so
    // a + 0 lost a's string, while `plus` special-cased zero
    let a = G::from_labels(&[1, 2], TropicalWeight::new(1.0));
    assert_eq!(a.clone() + G::zero(), a);
    assert_eq!(G::zero() + a.clone(), a);
}

#[test]
fn g2_a_zero_gallic_product_is_the_zero() {
    use arcweight::semiring::gallic::{GallicWeight, LeftGallic};
    type G = GallicWeight<TropicalWeight, LeftGallic>;
    // ([1], 1) times zero kept the string [1] with weight zero, which
    // compared unequal to zero ((), zero): the annihilation law failed
    let a = G::from_labels(&[1], TropicalWeight::new(1.0));
    assert_eq!(a.times(&G::zero()), G::zero());
    assert_eq!(G::zero().times(&a), G::zero());
    assert_eq!(a.clone() * G::zero(), G::zero());
}

#[test]
fn g3_min_gallic_picks_the_better_weight_whatever_the_operand_order() {
    use arcweight::semiring::gallic::{GallicWeight, MinGallic};
    // max weights: better is larger; 0.3.0 compared values by `Ord` and kept 2.0
    type M = GallicWeight<MaxWeight, MinGallic>;
    let (a, b) = (
        M::from_labels(&[1], MaxWeight::new(2.0)),
        M::from_labels(&[2], MaxWeight::new(7.0)),
    );
    assert_eq!(a.plus(&b), b);
    // ties: 0.3.0 kept the first operand, so a + b != b + a; the military
    // order of strings decides: [9] (length 1) before [1, 2]
    type T = GallicWeight<TropicalWeight, MinGallic>;
    let (c, d) = (
        T::from_labels(&[1, 2], TropicalWeight::new(3.0)),
        T::from_labels(&[9], TropicalWeight::new(3.0)),
    );
    assert_eq!(c.plus(&d), d);
    assert_eq!(d.plus(&c), d);
}

// ---------------------------------------------------------------- KW-41

/// Whether the live part of `spec` (states reachable from the start that
/// reach a final state) has a cycle that reads different numbers of input
/// and output symbols, by search over (state, input length minus output
/// length) from every live state back to itself: independent of the
/// library's component-potential check.
fn unbounded_delay(spec: &Spec) -> bool {
    let n = spec.num_states;
    let reach = |from: Vec<usize>, forward: bool| {
        let mut seen = vec![false; n];
        let mut stack = from;
        while let Some(q) = stack.pop() {
            if std::mem::replace(&mut seen[q], true) {
                continue;
            }
            for &(s, _, _, _, d) in &spec.arcs {
                let (a, b) = if forward { (s, d) } else { (d, s) };
                if a == q {
                    stack.push(b);
                }
            }
        }
        seen
    };
    let acc = reach(vec![spec.start], true);
    let finals: Vec<usize> = (0..n).filter(|&q| spec.finals[q].is_some()).collect();
    let coacc = reach(finals, false);
    let live = |q: usize| acc[q] && coacc[q];
    let limit = 2 * n as i64 + 1;
    (0..n).filter(|&q| live(q)).any(|q| {
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![(q, 0i64)];
        while let Some((s, d)) = stack.pop() {
            if !seen.insert((s, d)) {
                continue;
            }
            for &(src, i, o, _, dst) in &spec.arcs {
                if src != s || !live(dst) {
                    continue;
                }
                let e = d + i64::from(i != 0) - i64::from(o != 0);
                if dst == q && e != 0 {
                    return true;
                }
                if e.abs() <= limit {
                    stack.push((dst, e));
                }
            }
        }
        false
    })
}

/// A cyclic transducer of `n` states whose labels are drawn independently
/// on the two tapes, each epsilon with probability 1/10 (the benchmark input
/// of KW-41: its delay is unbounded).
fn independent_tapes(n: usize) -> VectorFst<TropicalWeight> {
    let mut seed = 37u64;
    let mut next = move |m: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % m
    };
    let mut f = VectorFst::<TropicalWeight>::new();
    for _ in 0..n {
        f.add_state();
    }
    f.set_start(0);
    for q in 0..n as StateId {
        if next(10) == 0 {
            f.set_final(q, TropicalWeight::one());
        }
        for _ in 0..4 {
            let i = if next(10) == 0 {
                0
            } else {
                1 + next(20) as u32
            };
            let o = if next(10) == 0 {
                0
            } else {
                1 + next(20) as u32
            };
            let t = next(n as u64) as StateId;
            f.add_arc(q, Arc::new(i, o, TropicalWeight::new(next(100) as f32), t));
        }
    }
    f
}

#[test]
fn kw41_synchronize_refuses_unbounded_delay_before_building() {
    // 0 -1:eps-> 1 -eps:eps-> 0, 1 final: every turn reads one more input
    // symbol than output symbols
    let mut f = VectorFst::<TropicalWeight>::new();
    f.add_state();
    f.add_state();
    f.set_start(0);
    f.set_final(1, TropicalWeight::one());
    f.add_arc(0, Arc::new(1, 0, TropicalWeight::one(), 1));
    f.add_arc(1, Arc::new(0, 0, TropicalWeight::one(), 0));
    let r: Result<VectorFst<TropicalWeight>> = synchronize(&f);
    assert!(matches!(r, Err(Error::Precondition { .. })), "{r:?}");
    // the benchmark's 5,000-state input: refused in linear time; the
    // construction it replaces explored (state, buffer) pairs until a buffer
    // reached 5,000 symbols, past 12 GB
    let f = independent_tapes(5000);
    let t = std::time::Instant::now();
    let r: Result<VectorFst<TropicalWeight>> = synchronize(&f);
    assert!(matches!(r, Err(Error::Precondition { .. })), "{r:?}");
    assert!(
        t.elapsed() < std::time::Duration::from_secs(30),
        "{:?}",
        t.elapsed()
    );
}

fn check_synchronize_cyclic<W: Bridge>(spec: &Spec) -> TestResult {
    let f = machines::build::<W>(spec);
    let r: Result<VectorFst<W>> = synchronize(&f);
    match (unbounded_delay(spec), r) {
        (true, Err(Error::Precondition { .. })) => Ok(()),
        (true, r) => Err(format!("unbounded delay accepted: {r:?}")),
        (false, Err(e)) => Err(format!("bounded delay refused: {e}")),
        (false, Ok(s)) => {
            let t: VectorFst<W> = connect(&s).map_err(|e| e.to_string())?;
            if !is_synchronized::<W>(&t) {
                return Err(format!("result is not synchronized: {t:?}"));
            }
            // without eps:eps arcs every cycle reads a symbol, so the
            // relation restricted to short strings is finite on both sides
            if spec.arcs.iter().all(|&(_, i, o, _, _)| i != 0 || o != 0) {
                let bound = 4;
                let e =
                    oracle::relation_bounded(&machines::spec_oracle::<W>(spec), bound, bound, 64);
                let a =
                    oracle::relation_bounded(&machines::to_oracle::<W, _>(&s), bound, bound, 64);
                same::<W::O>("synchronize (cyclic)", &e, &a)?;
            }
            Ok(())
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// On cyclic transducers, `synchronize` refuses exactly those whose live
    /// part has unbounded delay, and otherwise gives a synchronized machine
    /// with the same relation (on strings of at most four symbols a tape).
    #[test]
    fn kw41_synchronize_refuses_exactly_unbounded_delay(spec in cyclic_spec(GenParams::default())) {
        check_synchronize_cyclic::<IntegerWeight>(&spec).map_err(TestCaseError::fail)?;
        check_synchronize_cyclic::<TropicalWeight>(&spec).map_err(TestCaseError::fail)?;
    }
}

// ---------------------------------------------------------------- KW-40

/// Every public type that a public signature exposes, and every public
/// function, has a path outside the crate: this compiles only if each is
/// nameable.
#[test]
fn kw40_exposed_items_are_nameable() {
    use arcweight::algorithms::{from_string_rules, validate_grammar};
    use arcweight::fst::{
        BoxedArcIterator, CacheArcIterator, CacheFst, CachePerformanceStats, ConcurrentArcIterator,
        ConcurrentFst, ConstArcIterator, ConstFst, CsrArcIterator, CsrFst,
        EvictingCacheArcIterator, EvictingCacheFst, FailureArcIterator, FailureFst,
        FailureMatchingArcIterator, LazyArcIterator, VectorArcIterator,
    };
    type T = TropicalWeight;
    let f = {
        let mut f = VectorFst::<T>::new();
        let s = f.add_state();
        f.set_start(s);
        f.set_final(s, T::one());
        f.add_arc(s, Arc::new(1, 1, T::one(), s));
        f
    };
    // each machine's arc iterator is its named type
    let _: VectorArcIterator<'_, T> = f.arcs(0);
    let c = ConstFst::from_fst(&f).unwrap();
    let _: ConstArcIterator<'_, T> = c.arcs(0);
    let r = CsrFst::from_fst(&f).unwrap();
    let _: CsrArcIterator<'_, T> = r.arcs(0);
    let k = CacheFst::new(f.clone());
    let _: CacheArcIterator<T> = k.arcs(0);
    let x = ConcurrentFst::from_fst(&f).unwrap();
    let _: ConcurrentArcIterator<T> = x.arcs(0);
    let e = EvictingCacheFst::new(f.clone(), arcweight::fst::CacheConfig::default());
    let _: EvictingCacheArcIterator<T> = e.arcs(0);
    let _: CachePerformanceStats = e.performance_stats();
    let fl = FailureFst::new(f.clone());
    let _: FailureArcIterator<'_, T, VectorFst<T>> = fl.arcs(0);
    let _: FailureMatchingArcIterator<'_, T, VectorFst<T>> = fl.arcs_matching(0, 1);
    let l = arcweight::fst::convert_to_lazy(&f).unwrap();
    let _: LazyArcIterator<T> = l.arcs(0);
    let v = arcweight::fst::ConvertedFst::Vector(f.clone());
    let _: BoxedArcIterator<'_, T> = v.arcs(0);
    // the grammar helpers
    let g = from_string_rules::<T>(
        1000,
        std::collections::HashMap::from([(1000, "ab".to_string())]),
    )
    .unwrap();
    assert!(validate_grammar(&g.rules).is_ok());
}

/// D32: `Display` wrote the tropical and log cost `-inf` (the star of a
/// negative cost, a divergent closure) as `∞`, the semiring zero, so a text
/// round trip of a weight, or of a machine through the text format, turned
/// a divergent weight into the absence of a path. `-inf` is written `-∞`.
#[test]
fn d32_negative_infinite_costs_survive_text() {
    fn round_trip<W>(w: W)
    where
        W: Semiring + std::fmt::Display + std::str::FromStr,
        <W as std::str::FromStr>::Err: std::error::Error + Send + Sync + 'static,
    {
        let text = w.to_string();
        assert_eq!(text, "-∞", "{w:?}");
        assert_eq!(text.parse::<W>().unwrap(), w);
        let mut f = VectorFst::<W>::new();
        let s = f.add_state();
        f.set_start(s);
        f.set_final(s, w.clone());
        f.add_arc(s, Arc::new(1, 1, w.clone(), s));
        let mut bytes = Vec::new();
        arcweight::io::write_text(&f, &mut bytes, None, None).unwrap();
        let g: VectorFst<W> =
            arcweight::io::read_text::<W, _, _>(&mut bytes.as_slice(), None, None).unwrap();
        assert_eq!(g.final_weight(s), Some(&w));
        assert_eq!(g.arcs(s).next().unwrap().weight, w);
    }
    round_trip(TropicalWeight::new(-1.0).star());
    round_trip(Tropical64Weight::new(-1.0).star());
    round_trip(LogWeight::new(f64::NEG_INFINITY));
    // the positive infinity, the zero, keeps its spelling
    assert_eq!(TropicalWeight::zero().to_string(), "∞");
    assert_eq!(LogWeight::zero().to_string(), "∞");
}

/// D33 and D34: `SimdOps`. D33: without x86_64 SIMD (on arm64, for
/// instance), `simd_max` of an empty slice was `-inf`, not the zero the
/// trait documents (and x86_64 returns), for the tropical and log weights.
/// D34: on x86_64 the tropical `simd_times` added the lanes without the
/// zero's annihilation, so `+inf` times `-inf` was NaN where the semiring
/// gives `+inf`. Lengths 1 to 40 put the pair in every lane of every level.
#[test]
fn d33_d34_simd_reductions_and_products_follow_the_semiring() {
    use arcweight::optimization::SimdOps;
    assert_eq!(TropicalWeight::simd_max(&[]), TropicalWeight::zero());
    assert_eq!(LogWeight::simd_max(&[]), LogWeight::zero());
    for n in 1..=40 {
        for k in 0..n {
            let mut l = vec![TropicalWeight::new(1.0); n];
            let mut r = vec![TropicalWeight::new(2.0); n];
            l[k] = TropicalWeight::zero();
            r[k] = TropicalWeight::new(f32::NEG_INFINITY);
            let mut out = vec![TropicalWeight::one(); n];
            TropicalWeight::simd_times(&l, &r, &mut out);
            for (j, w) in out.iter().enumerate() {
                let want = if j == k {
                    TropicalWeight::zero()
                } else {
                    TropicalWeight::new(3.0)
                };
                assert_eq!(*w, want, "n {n}, lane {j}");
            }
            // the same with the operands swapped
            TropicalWeight::simd_times(&r, &l, &mut out);
            assert_eq!(out[k], TropicalWeight::zero(), "n {n}, lane {k}, swapped");
        }
    }
}
