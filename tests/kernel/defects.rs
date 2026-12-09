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
