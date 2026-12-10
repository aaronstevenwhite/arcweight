//! Composition with sigma, rho, and phi (failure) labels.
//!
//! The oracle expands the special arcs of the matched machine into plain
//! arcs over the alphabet the other machine can write (a sigma arc becomes
//! one arc per label; a rho arc one arc per label its state does not read;
//! a phi arc, for each such label, the arcs found by following failure arcs,
//! with their weights multiplied in, and a final weight for a state that is
//! not final). The expansion shares no code with the library, and composing
//! the expanded machine plainly must give the relation of composing with the
//! special label. Every special kind, both operands, every rewrite mode, and
//! the three exact filters are drawn at random, in the counting, log, and
//! tropical semirings, with provenance checked on the eager, on-demand, and
//! nested constructions.

use crate::machines::{self, Bridge, GenParams, Spec, acyclic_spec};
use crate::oracle::{self, OArc, OMachine, OSemiring, Relation, diff_relations};
use crate::provenance::check_laws;
use arcweight::algorithms::compose::{
    AltSequenceFilter, ArcRef, ComposeFilter, ComposeOptions, LazyCompose, Leaf, LookaheadFilter,
    MatchFilter, MatchSide, MatcherKind, PushLabelsFilter, RewriteMode, SequenceFilter,
    SpecialKind, SpecialMatcher, compose_parallel, compose_with, compose_with_provenance,
};
use arcweight::prelude::*;
use proptest::prelude::*;

type TestResult = std::result::Result<(), String>;

/// The special label of the random cases (phi also uses 0).
const SPECIAL: u32 = 4;
/// The labels the other machine writes on the shared tape.
const ALPHABET: [u32; 3] = [1, 2, 3];

fn invert<W: Clone>(m: &OMachine<W>) -> OMachine<W> {
    let mut r = m.clone();
    for a in &mut r.arcs {
        std::mem::swap(&mut a.ilabel, &mut a.olabel);
    }
    r
}

/// Expands the special arcs of `m` (reading the shared tape on its input
/// for the right operand, on its output for the left one).
fn expand<W: OSemiring>(m: &OMachine<W>, sp: &SpecialMatcher) -> OMachine<W> {
    let left = sp.side == MatchSide::Left;
    let m = if left { invert(m) } else { m.clone() };
    let rewrite_both = match sp.rewrite {
        RewriteMode::Always => true,
        RewriteMode::Never => false,
        // an acceptor: every arc, reachable or not, as OpenFst decides it
        RewriteMode::Auto => m.arcs.iter().all(|a| a.ilabel == a.olabel),
    };
    let rw = |o: u32, l: u32| if rewrite_both && o == sp.label { l } else { o };
    let special = |a: &OArc<W>| a.ilabel == sp.label;
    let at = |q: usize| m.arcs.iter().filter(move |a| a.src == q);
    let explicit = |q: usize, l: u32| at(q).filter(move |a| a.ilabel == l);
    let mut out = OMachine {
        num_states: m.num_states,
        start: m.start,
        finals: m.finals.clone(),
        arcs: m.arcs.iter().filter(|a| !special(a)).cloned().collect(),
    };
    let mut push = |src: usize, ilabel: u32, olabel: u32, weight: W, dst: usize| {
        out.arcs.push(OArc {
            src,
            ilabel,
            olabel,
            weight,
            dst,
        })
    };
    for q in 0..m.num_states {
        for &l in &ALPHABET {
            let read = explicit(q, l).next().is_some();
            match sp.kind {
                SpecialKind::Sigma => {
                    for a in at(q).filter(|a| special(a)) {
                        push(q, l, rw(a.olabel, l), a.weight.clone(), a.dst);
                    }
                }
                SpecialKind::Rho if !read => {
                    for a in at(q).filter(|a| special(a)) {
                        push(q, l, rw(a.olabel, l), a.weight.clone(), a.dst);
                    }
                }
                SpecialKind::Phi { self_loops } if !read => {
                    let (mut t, mut w) = (q, W::one());
                    while let Some(a) = at(t).find(|a| special(a)) {
                        if a.dst == t {
                            assert!(self_loops, "generated a failure self-loop");
                            push(q, l, rw(a.olabel, l), w.times(&a.weight), t);
                            break;
                        }
                        w = w.times(&a.weight);
                        t = a.dst;
                        if explicit(t, l).next().is_some() {
                            for e in explicit(t, l) {
                                push(q, l, e.olabel, w.times(&e.weight), e.dst);
                            }
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if let SpecialKind::Phi { .. } = sp.kind {
        for q in 0..m.num_states {
            if m.finals[q].is_some() {
                continue;
            }
            let (mut t, mut w) = (q, W::one());
            while let Some(a) = at(t).find(|a| special(a)) {
                if a.dst == t {
                    break;
                }
                w = w.times(&a.weight);
                t = a.dst;
                if let Some(f) = &m.finals[t] {
                    out.finals[q] = Some(w.times(f));
                    break;
                }
            }
        }
    }
    if left { invert(&out) } else { out }
}

/// The relation of composing `t1` with `t2` with the special label, by
/// expansion.
fn expected<W: Bridge>(t1: &Spec, t2: &Spec, sp: &SpecialMatcher) -> Relation<W::O> {
    expected_of(
        &machines::spec_oracle::<W>(t1),
        &machines::spec_oracle::<W>(t2),
        sp,
    )
}

/// The relation of composing `m1` with `m2` with the special label, by
/// expansion; both machines are acyclic apart from special self-loops.
fn expected_of<W: OSemiring>(
    m1: &OMachine<W>,
    m2: &OMachine<W>,
    sp: &SpecialMatcher,
) -> Relation<W> {
    // The expanded machine's only cycles are self-loops that read a label of
    // the shared tape, whose length the other machine bounds.
    match sp.side {
        MatchSide::Right => {
            let r1 = oracle::relation(m1, m1.num_states);
            let bound = r1.keys().map(|(_, y)| y.len()).max().unwrap_or(0);
            let e = expand(m2, sp);
            let r2 = oracle::relation_bounded(
                &e,
                bound,
                usize::MAX,
                4 * (bound + 1) * (m2.num_states + 1),
            );
            oracle::compose_relations(&r1, &r2)
        }
        MatchSide::Left => {
            let r2 = oracle::relation(m2, m2.num_states);
            let bound = r2.keys().map(|(y, _)| y.len()).max().unwrap_or(0);
            let e = expand(m1, sp);
            let r1 = oracle::relation_bounded(
                &e,
                usize::MAX,
                bound,
                4 * (bound + 1) * (m1.num_states + 1),
            );
            oracle::compose_relations(&r1, &r2)
        }
    }
}

fn relation_of<W: Bridge, F: Fst<W>>(c: &F) -> Relation<W::O> {
    let m = machines::to_oracle::<W, F>(c);
    assert!(
        !m.is_cyclic(),
        "composition with an acyclic other machine is cyclic"
    );
    oracle::relation(&m, m.num_states.max(1))
}

fn options(sp: SpecialMatcher) -> ComposeOptions {
    ComposeOptions {
        special: Some(sp),
        ..ComposeOptions::default()
    }
}

/// Composes with `filter` and compares with the expansion oracle, then
/// checks the provenance laws of the eager and on-demand constructions and
/// that the parallel construction gives the same machine.
fn check<W: Bridge, F: ComposeFilter<W> + Clone + Send + Sync>(
    t1: &Spec,
    t2: &Spec,
    sp: SpecialMatcher,
    filter: F,
    name: &str,
) -> TestResult
where
    F::State: Send + Sync,
{
    let (a, b) = (machines::build::<W>(t1), machines::build::<W>(t2));
    let o = options(sp);
    let (c, prov): (VectorFst<W>, _) =
        compose_with_provenance(&a, &b, filter.clone(), &o).map_err(|e| format!("{name}: {e}"))?;
    let want = expected::<W>(t1, t2, &sp);
    let got = relation_of::<W, _>(&c);
    if let Some(d) = diff_relations(&want, &got) {
        return Err(format!("{name} {sp:?}: {d}\nleft {t1:?}\nright {t2:?}"));
    }
    check_laws::<W, _, _>(&[&a, &b], &c, &prov).map_err(|e| format!("{name} eager: {e}"))?;
    let lazy =
        LazyCompose::new(Leaf(&a), Leaf(&b), filter.clone(), &o).map_err(|e| e.to_string())?;
    let (m, p): (VectorFst<W>, _) = lazy.materialize().map_err(|e| e.to_string())?;
    check_laws::<W, _, _>(&[&a, &b], &m, &p).map_err(|e| format!("{name} lazy: {e}"))?;
    if m.num_states() != c.num_states() || m.num_arcs_total() != c.num_arcs_total() {
        return Err(format!("{name}: lazy and eager differ"));
    }
    let par: VectorFst<W> = compose_parallel(&a, &b, filter, &o).map_err(|e| e.to_string())?;
    if par.num_states() != c.num_states() || par.num_arcs_total() != c.num_arcs_total() {
        return Err(format!("{name}: parallel and eager differ"));
    }
    Ok(())
}

fn check_all<W: Bridge>(t1: &Spec, t2: &Spec, sp: SpecialMatcher) -> TestResult {
    check::<W, _>(t1, t2, sp, SequenceFilter::default(), "sequence")?;
    check::<W, _>(t1, t2, sp, AltSequenceFilter::default(), "alt-sequence")?;
    check::<W, _>(t1, t2, sp, MatchFilter::default(), "match")
}

/// Machines with special arcs, reading the shared tape on the input: a
/// random acyclic machine plus special arcs forward or to their own state,
/// at most one per state for phi (epsilon arcs too when the phi label is
/// 0), optionally an acceptor.
pub(crate) fn matched_spec(kind: SpecialKind, label: u32) -> impl Strategy<Value = Spec> {
    let p = GenParams {
        max_states: 5,
        max_arcs: 7,
        max_label: 3,
        epsilon_percent: 25,
    };
    (
        acyclic_spec(p),
        prop::collection::vec(
            (0usize..5, 0u32..=4, 1u8..=3, any::<bool>(), 0usize..5),
            1..=6,
        ),
        prop::bool::weighted(0.25),
    )
        .prop_map(move |(mut s, specials, acceptor)| {
            let n = s.num_states;
            let phi = matches!(kind, SpecialKind::Phi { .. });
            let loops = !matches!(kind, SpecialKind::Phi { self_loops: false });
            let mut has = vec![false; n];
            if phi && label == 0 {
                s.arcs.retain(|a| {
                    if a.1 != 0 {
                        return true;
                    }
                    !std::mem::replace(&mut has[a.0], true)
                });
            }
            for (q, o, c, self_loop, d) in specials {
                let q = q % n;
                let dst = if (self_loop && loops) || q + 1 >= n {
                    if !loops {
                        continue;
                    }
                    q
                } else {
                    q + 1 + d % (n - q - 1)
                };
                if phi && std::mem::replace(&mut has[q], true) {
                    continue;
                }
                let o = if o == 4 { label } else { o };
                s.arcs.push((q, label, o, c, dst));
            }
            if acceptor { s.acceptor() } else { s }
        })
}

pub(crate) fn swap(s: &Spec) -> Spec {
    let mut r = s.clone();
    for a in &mut r.arcs {
        std::mem::swap(&mut a.1, &mut a.2);
    }
    r
}

pub(crate) fn kind_strategy() -> impl Strategy<Value = (SpecialKind, u32)> {
    prop_oneof![
        Just((SpecialKind::Sigma, SPECIAL)),
        Just((SpecialKind::Rho, SPECIAL)),
        Just((SpecialKind::Phi { self_loops: true }, SPECIAL)),
        Just((SpecialKind::Phi { self_loops: false }, SPECIAL)),
        Just((SpecialKind::Phi { self_loops: true }, 0)),
    ]
}

/// A random case: the other machine, the matched machine (shared tape on
/// the input), and the matcher.
fn case() -> impl Strategy<Value = (Spec, Spec, SpecialMatcher)> {
    (
        kind_strategy(),
        prop_oneof![Just(MatchSide::Right), Just(MatchSide::Left)],
        prop_oneof![
            Just(RewriteMode::Auto),
            Just(RewriteMode::Always),
            Just(RewriteMode::Never)
        ],
    )
        .prop_flat_map(|((kind, label), side, rewrite)| {
            let other = acyclic_spec(GenParams {
                max_states: 5,
                max_arcs: 7,
                max_label: 3,
                epsilon_percent: 30,
            });
            let sp = SpecialMatcher {
                kind,
                label,
                side,
                rewrite,
            };
            (other, matched_spec(kind, label), Just(sp))
        })
}

/// Orders a case as (left, right).
fn operands(other: &Spec, matched: &Spec, sp: &SpecialMatcher) -> (Spec, Spec) {
    match sp.side {
        MatchSide::Right => (other.clone(), matched.clone()),
        MatchSide::Left => (swap(matched), swap(other)),
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 1024, ..ProptestConfig::default() })]

    /// Every special kind, operand, rewrite mode, and exact filter agrees
    /// with the expansion oracle, in the counting semiring (every extra or
    /// missing path shows) and the log and tropical semirings.
    #[test]
    fn special_labels_match_the_expansion_oracle((other, matched, sp) in case()) {
        let (t1, t2) = operands(&other, &matched, &sp);
        check_all::<IntegerWeight>(&t1, &t2, sp).map_err(TestCaseError::fail)?;
        check_all::<LogWeight>(&t1, &t2, sp).map_err(TestCaseError::fail)?;
        check_all::<TropicalWeight>(&t1, &t2, sp).map_err(TestCaseError::fail)?;
    }

    /// A composition whose matched operand is itself a composition, on
    /// either side: the failure arcs are arcs of the inner composition, and
    /// the provenance of the outer one reaches through them to the three
    /// leaves. In the log semiring the law holds exactly only if the engine
    /// multiplies the leaf factors in the order the law reads them.
    #[test]
    fn special_labels_compose_through_a_nested_operand((other, matched, sp) in case()) {
        for side in [MatchSide::Left, MatchSide::Right] {
            let sp = SpecialMatcher { side, ..sp };
            nested_case::<IntegerWeight>(&other, &matched, sp).map_err(TestCaseError::fail)?;
            nested_case::<LogWeight>(&other, &matched, sp).map_err(TestCaseError::fail)?;
        }
    }
}

/// Composes `other` with `matched` copied through an identity by an inner
/// composition, with `matched` on side `sp.side`, and checks the
/// provenance law over the three leaves and the relation against the
/// expansion oracle.
fn nested_case<W: Bridge>(other: &Spec, matched: &Spec, sp: SpecialMatcher) -> TestResult {
    // the identity over every label, with weights one in every semiring
    let mut b = VectorFst::<W>::new();
    let q = b.add_state();
    b.set_start(q);
    b.set_final(q, W::one());
    for l in 1..=4 {
        b.add_arc(q, Arc::new(l, l, W::one(), q));
    }
    let plain = ComposeOptions::default();
    let (a, c, want) = match sp.side {
        // matched (shared tape on its output) through the identity
        MatchSide::Left => (
            machines::build::<W>(&swap(matched)),
            machines::build::<W>(&swap(other)),
            expected::<W>(&swap(matched), &swap(other), &sp),
        ),
        // the identity, then matched (shared tape on its input)
        MatchSide::Right => (
            machines::build::<W>(other),
            machines::build::<W>(matched),
            expected::<W>(other, matched, &sp),
        ),
    };
    let run = || -> arcweight::Result<(VectorFst<W>, _)> {
        match sp.side {
            MatchSide::Left => {
                let inner =
                    LazyCompose::new(Leaf(&a), Leaf(&b), SequenceFilter::default(), &plain)?;
                LazyCompose::new(&inner, Leaf(&c), SequenceFilter::default(), &options(sp))?
                    .materialize()
            }
            MatchSide::Right => {
                let inner =
                    LazyCompose::new(Leaf(&b), Leaf(&c), SequenceFilter::default(), &plain)?;
                LazyCompose::new(Leaf(&a), &inner, SequenceFilter::default(), &options(sp))?
                    .materialize()
            }
        }
    };
    let (m, p) = match run() {
        Ok(r) => r,
        // The inner composition is an acceptor only when `matched` is, and
        // otherwise its acceptance is unknown without expansion, so the
        // automatic rewrite mode is undetermined: composition refuses where
        // it matches an arc with the special label on both tapes, and the
        // two stated choices compose.
        Err(arcweight::Error::Precondition { message, .. })
            if sp.rewrite == RewriteMode::Auto && message.contains("automatic rewrite mode") =>
        {
            if !matched
                .arcs
                .iter()
                .any(|x| x.1 == sp.label && x.2 == sp.label)
            {
                return Err(format!(
                    "nested {sp:?}: refused with no arc carrying the special label on both tapes"
                ));
            }
            for rewrite in [RewriteMode::Always, RewriteMode::Never] {
                nested_case::<W>(other, matched, sp.with_rewrite(rewrite))?;
            }
            return Ok(());
        }
        Err(e) => return Err(format!("nested {sp:?}: {e}")),
    };
    check_laws::<W, _, _>(&[&a, &b, &c], &m, &p).map_err(|e| format!("nested {sp:?}: {e}"))?;
    if let Some(d) = diff_relations(&want, &relation_of::<W, _>(&m)) {
        return Err(format!("nested {sp:?}: {d}"));
    }
    Ok(())
}

/// The random cases exercise what they are for: over 300 fixed-seed cases
/// (88 and 21 of which did when this test was written), at least 60 have a
/// composed arc that followed a special arc, and at least 12 take a final
/// weight through a failure arc.
#[test]
fn random_cases_reach_special_arcs() {
    use proptest::strategy::ValueTree;
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let (mut special, mut finals) = (0, 0);
    for _ in 0..300 {
        let (other, matched, sp) = case().new_tree(&mut runner).unwrap().current();
        let (t1, t2) = operands(&other, &matched, &sp);
        let (a, b) = (
            machines::build::<IntegerWeight>(&t1),
            machines::build::<IntegerWeight>(&t2),
        );
        let (c, prov): (VectorFst<IntegerWeight>, _) =
            compose_with_provenance(&a, &b, SequenceFilter::default(), &options(sp)).unwrap();
        let (leaf, m) = match sp.side {
            MatchSide::Right => (1, &b),
            MatchSide::Left => (0, &a),
        };
        // A composed arc reached a special arc when one of the matched
        // operand's arcs it followed carries the special label on the shared
        // tape (under a phi label of 0 an epsilon arc is never a move).
        let reached = (0..c.num_arcs_total()).any(|i| {
            prov.arc_sources(i, leaf).iter().any(|src| match src {
                arcweight::algorithms::compose::WeightSource::Arc(r) => {
                    let arc = &m.arcs_slice(r.state)[r.position as usize];
                    let key = if leaf == 1 { arc.ilabel } else { arc.olabel };
                    key == sp.label
                }
                _ => false,
            })
        });
        if reached {
            special += 1;
        }
        if (0..c.num_states() as StateId).any(|s| !prov.final_arc_sources(s, leaf).is_empty()) {
            finals += 1;
        }
    }
    assert!(
        special >= 60,
        "only {special} of 300 cases reach a special arc"
    );
    assert!(
        finals >= 12,
        "only {finals} of 300 cases follow a failure arc to a final weight"
    );
}

/// A backoff model in the tropical semiring: state 1 reads `a` and falls
/// back to state 0 (weight 0.5), which reads `a` and `b` and is final.
/// State 1 is not final, so its final weight comes through the failure arc.
fn backoff() -> VectorFst<TropicalWeight> {
    let mut lm = VectorFst::<TropicalWeight>::new();
    let (s0, s1) = (lm.add_state(), lm.add_state());
    lm.set_start(s0);
    lm.set_final(s0, TropicalWeight::new(0.25));
    lm.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
    lm.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s0));
    lm.add_arc(s1, Arc::new(1, 1, TropicalWeight::new(3.0), s1));
    lm.add_arc(s1, Arc::new(SPECIAL, 0, TropicalWeight::new(0.5), s0));
    lm
}

fn word(labels: &[u32]) -> VectorFst<TropicalWeight> {
    let mut w = VectorFst::<TropicalWeight>::new();
    let mut s = w.add_state();
    w.set_start(s);
    for &l in labels {
        let t = w.add_state();
        w.add_arc(s, Arc::new(l, l, TropicalWeight::one(), t));
        s = t;
    }
    w.set_final(s, TropicalWeight::one());
    w
}

/// The string weights of a backoff model are those of the model written
/// out by hand, and the provenance of the final weight is the failure arc
/// and the final state it reaches.
#[test]
fn phi_backoff_weights_and_final_provenance() {
    let lm = backoff();
    let o = options(SpecialMatcher::phi(SPECIAL));
    for (input, cost) in [
        (vec![1], 1.0 + 0.5 + 0.25),
        (vec![1, 1], 1.0 + 3.0 + 0.5 + 0.25),
        (vec![1, 2], 1.0 + 0.5 + 2.0 + 0.25),
        (vec![2, 1, 2], 2.0 + 1.0 + 0.5 + 2.0 + 0.25),
    ] {
        let (c, prov): (VectorFst<TropicalWeight>, _) =
            compose_with_provenance(&word(&input), &lm, SequenceFilter::default(), &o).unwrap();
        let rel = relation_of::<TropicalWeight, _>(&c);
        assert_eq!(rel.len(), 1, "{input:?}: {rel:?}");
        let got = rel[&(input.clone(), input.clone())].0;
        assert!((got - cost).abs() < 1e-6, "{input:?}: {got} vs {cost}");
        check_laws::<TropicalWeight, _, _>(&[&word(&input), &lm], &c, &prov).unwrap();
    }
    // `a` ends in model state 1, whose final weight is 0.5 (failure arc
    // 1 of state 1) times 0.25 (state 0's final weight).
    let (c, prov): (VectorFst<TropicalWeight>, _) =
        compose_with_provenance(&word(&[1]), &lm, SequenceFilter::default(), &o).unwrap();
    let end = c.states().find(|&s| c.final_weight(s).is_some()).unwrap();
    assert_eq!(*c.final_weight(end).unwrap().value(), 0.75);
    assert_eq!(
        prov.final_arc_sources(end, 1),
        &[ArcRef {
            state: 1,
            position: 1
        }]
    );
    assert_eq!(prov.final_sources(end, 1), &[0]);
    let arrays = prov.to_arrays(&[&[0, 1, 1], &[0, 2, 4]]).unwrap();
    assert_eq!(arrays.final_arc_indices, vec![3]);
}

/// A phi self-loop (`self_loops`) matches every label its state does not
/// read, like a rho arc, with the weight of the failure arcs before it.
#[test]
fn phi_self_loop_matches_like_rho() {
    let mut m = VectorFst::<TropicalWeight>::new();
    let (s0, s1) = (m.add_state(), m.add_state());
    m.set_start(s1);
    m.set_final(s0, TropicalWeight::one());
    m.add_arc(s1, Arc::new(SPECIAL, 0, TropicalWeight::new(0.5), s0));
    m.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s0));
    m.add_arc(s0, Arc::new(SPECIAL, SPECIAL, TropicalWeight::new(2.0), s0));
    let o = options(SpecialMatcher::phi(SPECIAL).with_rewrite(RewriteMode::Always));
    let c: VectorFst<TropicalWeight> =
        compose_with(&word(&[3]), &m, SequenceFilter::default(), &o).unwrap();
    let arcs: Vec<_> = c.arcs(c.start().unwrap()).collect();
    assert_eq!(arcs.len(), 1);
    // Rewritten on both labels; weight 0.5 (failure arc) + 2.0 (loop).
    assert_eq!((arcs[0].ilabel, arcs[0].olabel), (3, 3));
    assert_eq!(*arcs[0].weight.value(), 2.5);
    // Without self-loops the loop is a failure cycle.
    let o = options(SpecialMatcher {
        kind: SpecialKind::Phi { self_loops: false },
        ..SpecialMatcher::phi(SPECIAL)
    });
    let r: arcweight::Result<VectorFst<TropicalWeight>> =
        compose_with(&word(&[3]), &m, SequenceFilter::default(), &o);
    assert!(
        matches!(r, Err(arcweight::Error::Precondition { .. })),
        "{r:?}"
    );
}

/// A phi label of 0 makes epsilon arcs failure arcs: they are not epsilon
/// moves, and they are followed only for a label the state does not read.
#[test]
fn phi_on_epsilon_makes_epsilon_arcs_failure_arcs() {
    let mut m = VectorFst::<TropicalWeight>::new();
    let (s0, s1) = (m.add_state(), m.add_state());
    m.set_start(s1);
    m.set_final(s0, TropicalWeight::one());
    m.add_arc(s1, Arc::new(0, 0, TropicalWeight::new(0.5), s0));
    m.add_arc(s1, Arc::new(1, 1, TropicalWeight::new(1.0), s0));
    m.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(7.0), s0));
    m.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s0));
    let o = options(SpecialMatcher::phi(0));
    let c: VectorFst<TropicalWeight> =
        compose_with(&word(&[1]), &m, SequenceFilter::default(), &o).unwrap();
    // `1` is read at state 1, so the epsilon arc is not taken: one path,
    // weight 1.0, final through the failure arc (0.5).
    let rel = relation_of::<TropicalWeight, _>(&c);
    assert_eq!(rel.len(), 1);
    assert!((rel[&(vec![1], vec![1])].0 - 1.0).abs() < 1e-9, "{rel:?}");
    let c: VectorFst<TropicalWeight> =
        compose_with(&word(&[2]), &m, SequenceFilter::default(), &o).unwrap();
    let rel = relation_of::<TropicalWeight, _>(&c);
    assert!((rel[&(vec![2], vec![2])].0 - 2.5).abs() < 1e-9, "{rel:?}");
}

/// Sigma matches alongside the explicit arcs; rho only without them.
#[test]
fn sigma_adds_to_explicit_arcs_and_rho_replaces_them() {
    let mut m = VectorFst::<TropicalWeight>::new();
    let (s0, s1) = (m.add_state(), m.add_state());
    m.set_start(s0);
    m.set_final(s1, TropicalWeight::one());
    m.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
    m.add_arc(s0, Arc::new(SPECIAL, SPECIAL, TropicalWeight::new(2.0), s1));
    for (sp, label, arcs) in [
        (SpecialMatcher::sigma(SPECIAL), 1, 2),
        (SpecialMatcher::sigma(SPECIAL), 2, 1),
        (SpecialMatcher::rho(SPECIAL), 1, 1),
        (SpecialMatcher::rho(SPECIAL), 2, 1),
    ] {
        let c: VectorFst<TropicalWeight> =
            compose_with(&word(&[label]), &m, SequenceFilter::default(), &options(sp)).unwrap();
        let got: Vec<_> = c.arcs(c.start().unwrap()).collect();
        assert_eq!(got.len(), arcs, "{sp:?} on {label}");
        // `m` is an acceptor, so the automatic rewrite mode rewrites both
        // labels of a matched special arc.
        assert!(got.iter().all(|a| a.olabel == label), "{sp:?}: {got:?}");
    }
    let o = options(SpecialMatcher::rho(SPECIAL).with_rewrite(RewriteMode::Never));
    let c: VectorFst<TropicalWeight> =
        compose_with(&word(&[2]), &m, SequenceFilter::default(), &o).unwrap();
    assert_eq!(c.arcs(c.start().unwrap()).next().unwrap().olabel, SPECIAL);
}

/// What composition with a special label refuses, each with
/// [`arcweight::Error::Precondition`].
#[test]
fn special_labels_refuse_what_they_cannot_compose() {
    let refused = |r: arcweight::Result<VectorFst<TropicalWeight>>| {
        assert!(
            matches!(r, Err(arcweight::Error::Precondition { .. })),
            "{r:?}"
        );
    };
    let lm = backoff();
    let phi = options(SpecialMatcher::phi(SPECIAL));
    // Filters that look ahead by label.
    refused(compose_with(
        &word(&[1]),
        &lm,
        LookaheadFilter::new(SequenceFilter::default()),
        &phi,
    ));
    refused(compose_with(
        &word(&[1]),
        &lm,
        PushLabelsFilter::<TropicalWeight, _>::new(SequenceFilter::default()),
        &phi,
    ));
    // Sigma and rho on epsilon.
    refused(compose_with(
        &word(&[1]),
        &lm,
        SequenceFilter::default(),
        &options(SpecialMatcher::sigma(0)),
    ));
    refused(compose_with(
        &word(&[1]),
        &lm,
        SequenceFilter::default(),
        &options(SpecialMatcher::rho(0)),
    ));
    // The other machine writing the special label.
    refused(compose_with(
        &word(&[SPECIAL]),
        &lm,
        SequenceFilter::default(),
        &phi,
    ));
    // Two failure arcs at a state.
    let mut two = lm.clone();
    two.add_arc(1, Arc::new(SPECIAL, 0, TropicalWeight::one(), 0));
    refused(compose_with(
        &word(&[1, 3]),
        &two,
        SequenceFilter::default(),
        &phi,
    ));
    // A cycle of failure arcs.
    let mut cycle = lm.clone();
    cycle.add_arc(0, Arc::new(SPECIAL, 0, TropicalWeight::one(), 1));
    refused(compose_with(
        &word(&[3]),
        &cycle,
        SequenceFilter::default(),
        &phi,
    ));
    // An unsorted state under the sorted matcher.
    let mut unsorted = VectorFst::<TropicalWeight>::new();
    let s = unsorted.add_state();
    unsorted.set_start(s);
    unsorted.add_arc(s, Arc::new(2, 2, TropicalWeight::one(), s));
    unsorted.add_arc(s, Arc::new(1, 1, TropicalWeight::one(), s));
    let o = ComposeOptions {
        matcher: MatcherKind::Sorted,
        ..phi
    };
    refused(compose_with(
        &word(&[1]),
        &unsorted,
        SequenceFilter::default(),
        &o,
    ));
}

/// The left operand can carry the special arcs on its output labels.
#[test]
fn special_arcs_on_the_left_operand() {
    let lm: VectorFst<TropicalWeight> = arcweight::algorithms::invert(&backoff()).unwrap();
    let o = options(SpecialMatcher::phi(SPECIAL).on(MatchSide::Left));
    let c: VectorFst<TropicalWeight> =
        compose_with(&lm, &word(&[1, 2]), SequenceFilter::default(), &o).unwrap();
    let rel = relation_of::<TropicalWeight, _>(&c);
    assert_eq!(rel.len(), 1);
    assert!(
        (rel[&(vec![1, 2], vec![1, 2])].0 - 3.75).abs() < 1e-9,
        "{rel:?}"
    );
}

/// One case of `tests/golden/openfst_special.txt`.
#[derive(Debug, Default)]
struct GoldenCase {
    id: usize,
    special: Option<SpecialMatcher>,
    machines: Vec<VectorFst<LogWeight>>,
    states: usize,
    error: bool,
    result: Option<OMachine<oracle::Real>>,
}

const GOLDEN: &str = include_str!("../golden/openfst_special.txt");

fn parse_golden() -> Vec<GoldenCase> {
    let mut cases = Vec::new();
    let mut cur = GoldenCase::default();
    for line in GOLDEN.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let n = |i: usize| f[i].parse::<usize>().unwrap();
        let w = |i: usize| f[i].parse::<f64>().unwrap();
        match f[0] {
            "case" => {
                let kind = match (f[2], f[6]) {
                    ("sigma", _) => SpecialKind::Sigma,
                    ("rho", _) => SpecialKind::Rho,
                    ("phi", loops) => SpecialKind::Phi {
                        self_loops: loops == "1",
                    },
                    (other, _) => panic!("unknown kind {other}"),
                };
                let side = if f[4] == "right" {
                    MatchSide::Right
                } else {
                    MatchSide::Left
                };
                let rewrite = match f[5] {
                    "auto" => RewriteMode::Auto,
                    "always" => RewriteMode::Always,
                    _ => RewriteMode::Never,
                };
                cur.id = n(1);
                cur.special = Some(SpecialMatcher {
                    kind,
                    label: n(3) as u32,
                    side,
                    rewrite,
                });
            }
            "machine" => {
                let mut m = VectorFst::<LogWeight>::new();
                for _ in 0..n(2) {
                    m.add_state();
                }
                m.set_start(n(3) as StateId);
                cur.machines.push(m);
            }
            "final" => {
                let m = cur.machines.last_mut().unwrap();
                m.set_final(n(1) as StateId, LogWeight::new(w(2)));
            }
            "arc" => {
                let m = cur.machines.last_mut().unwrap();
                m.add_arc(
                    n(1) as StateId,
                    Arc::new(
                        n(2) as u32,
                        n(3) as u32,
                        LogWeight::new(w(4)),
                        n(5) as StateId,
                    ),
                );
            }
            "result" => {
                cur.states = n(1);
                cur.error = f[3] == "1";
                let start: i64 = f[2].parse().unwrap();
                cur.result = Some(OMachine {
                    num_states: n(1),
                    start: (start >= 0).then_some(start as usize),
                    finals: vec![None; n(1)],
                    arcs: Vec::new(),
                });
            }
            "rfinal" => {
                let r = cur.result.as_mut().unwrap();
                r.finals[n(1)] = Some(oracle::Real((-w(2)).exp()));
            }
            "rarc" => {
                let r = cur.result.as_mut().unwrap();
                r.arcs.push(OArc {
                    src: n(1),
                    ilabel: n(2) as u32,
                    olabel: n(3) as u32,
                    weight: oracle::Real((-w(4)).exp()),
                    dst: n(5),
                });
            }
            "end" => cases.push(std::mem::take(&mut cur)),
            other => panic!("unknown golden record {other}"),
        }
    }
    cases
}

/// Composition with every special kind, on both operands, in every rewrite
/// mode, gives OpenFst's machine on the 1000 cases of the golden file: the
/// same number of states and arcs and the same weighted relation, final
/// weights through failure arcs included, and the provenance product equals
/// every composed weight. The exception is a phi label of 0 on the left
/// operand, where OpenFst's sequence filter counts failure arcs as epsilon
/// moves: there the expansion oracle decides, OpenFst's relation must lie
/// within it, and the number of cases where OpenFst loses paths is
/// recorded (none of these 100 cases; the hand-built case in
/// `failure_arcs_on_epsilon_are_not_epsilon_moves_to_the_filter` is one).
/// Coverage: at least 300 cases have a nonempty relation and at least 36
/// take a final weight through a failure arc (410 and 48 when the file was
/// generated).
#[test]
fn special_labels_match_openfst() {
    let cases = parse_golden();
    assert_eq!(cases.len(), 1000);
    let (mut nonempty, mut failure_finals) = (0, 0);
    let (mut phi_epsilon_left, mut openfst_lost) = (0, 0);
    for case in &cases {
        let sp = case.special.unwrap();
        assert!(!case.error, "case {}: OpenFst reported an error", case.id);
        let (a, b) = (&case.machines[0], &case.machines[1]);
        let (c, prov): (VectorFst<LogWeight>, _) =
            compose_with_provenance(a, b, SequenceFilter::default(), &options(sp))
                .unwrap_or_else(|e| panic!("case {}: {e}", case.id));
        let theirs = case.result.as_ref().unwrap();
        let ours = machines::to_oracle::<LogWeight, _>(&c);
        let (r1, r2) = (
            oracle::relation(&ours, ours.num_states.max(1)),
            oracle::relation(theirs, theirs.num_states.max(1)),
        );
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-4 * a.abs().max(b.abs()).max(1.0);
        if sp.label == 0 && sp.side == MatchSide::Left {
            // OpenFst's sequence filter counts the left machine's failure
            // arcs as epsilon moves (it reads the machine, not the
            // matcher), so it may lose the paths on which the right
            // machine's epsilon move comes before a failure (see
            // `failure_arcs_on_epsilon_are_not_epsilon_moves_to_the_filter`)
            // and numbers filter states differently. Here the expansion
            // oracle decides, and OpenFst's relation must be part of it.
            let m1 = machines::to_oracle::<LogWeight, _>(a);
            let m2 = machines::to_oracle::<LogWeight, _>(b);
            let want = expected_of(&m1, &m2, &sp);
            if let Some(d) = diff_relations(&want, &r1) {
                panic!("case {} {sp:?}: {d}", case.id);
            }
            for (k, v) in &r2 {
                let w = r1.get(k).map_or(0.0, |w| w.0);
                assert!(
                    v.0 <= w + 1e-4 * w.max(1.0),
                    "case {} {sp:?}: {k:?}: OpenFst {} exceeds {w}",
                    case.id,
                    v.0
                );
            }
            if r1.len() != r2.len() || r1.iter().any(|(k, w)| !close(w.0, r2[k].0)) {
                openfst_lost += 1;
            }
            phi_epsilon_left += 1;
            continue;
        }
        let arcs = theirs.arcs.len();
        assert_eq!(
            (c.num_states(), c.num_arcs_total()),
            (case.states, arcs),
            "case {} {sp:?}: sizes differ from OpenFst",
            case.id
        );
        assert_eq!(
            r1.keys().collect::<Vec<_>>(),
            r2.keys().collect::<Vec<_>>(),
            "case {} {sp:?}: relation supports differ",
            case.id
        );
        for (k, w) in &r1 {
            let v = r2[k].0;
            assert!(
                close(w.0, v),
                "case {} {sp:?}: {k:?}: {} vs OpenFst {v}",
                case.id,
                w.0
            );
        }
        if !r1.is_empty() {
            nonempty += 1;
        }
        check_laws::<LogWeight, _, _>(&[a, b], &c, &prov)
            .unwrap_or_else(|e| panic!("case {}: {e}", case.id));
        let leaf = if sp.side == MatchSide::Right { 1 } else { 0 };
        if (0..c.num_states() as StateId).any(|s| !prov.final_arc_sources(s, leaf).is_empty()) {
            failure_finals += 1;
        }
    }
    assert_eq!((phi_epsilon_left, openfst_lost), (100, 0));
    assert!(
        nonempty >= 300,
        "only {nonempty} cases have a nonempty relation"
    );
    assert!(
        failure_finals >= 36,
        "only {failure_finals} cases follow a failure arc to a final weight"
    );
}

/// Under a phi label of 0 the matched operand's epsilon arcs are failure
/// arcs, not epsilon moves, so a filter must not count them as epsilon
/// moves: a left state whose only arc is a failure arc still lets the right
/// machine's epsilon move come first (sequence filter), and mirrored for the
/// right operand (alternative sequence filter). Relation: `a` to `x a`.
/// OpenFst's `PhiMatcher` with the sequence filter returns the empty
/// machine on the first case (checked with `tests/golden/openfst_special.cc`),
/// because its filter reads the left machine's epsilon count, failure arcs
/// included.
#[test]
fn failure_arcs_on_epsilon_are_not_epsilon_moves_to_the_filter() {
    let tropical = |v: f32| TropicalWeight::new(v);
    let mut failing = VectorFst::<TropicalWeight>::new();
    for _ in 0..3 {
        failing.add_state();
    }
    failing.set_start(0);
    failing.set_final(2, TropicalWeight::one());
    failing.add_arc(0, Arc::new(0, 0, tropical(0.5), 1));
    failing.add_arc(1, Arc::new(1, 1, tropical(1.0), 2));
    let mut epsilon_first = VectorFst::<TropicalWeight>::new();
    for _ in 0..3 {
        epsilon_first.add_state();
    }
    epsilon_first.set_start(0);
    epsilon_first.set_final(2, TropicalWeight::one());
    epsilon_first.add_arc(0, Arc::new(0, 5, tropical(2.0), 1));
    epsilon_first.add_arc(1, Arc::new(1, 1, tropical(4.0), 2));
    let left = options(SpecialMatcher::phi(0).on(MatchSide::Left));
    let c: VectorFst<TropicalWeight> =
        compose_with(&failing, &epsilon_first, SequenceFilter::default(), &left).unwrap();
    let rel = relation_of::<TropicalWeight, _>(&c);
    assert_eq!(rel.keys().collect::<Vec<_>>(), vec![&(vec![1], vec![5, 1])]);
    assert!(
        (rel[&(vec![1], vec![5, 1])].0 - 7.5).abs() < 1e-9,
        "{rel:?}"
    );
    // The mirror image: the failure arc on the right machine's input, the
    // epsilon move on the left machine's output, alternative sequencing.
    let mirror_left: VectorFst<TropicalWeight> =
        arcweight::algorithms::invert(&epsilon_first).unwrap();
    let mirror_right: VectorFst<TropicalWeight> = arcweight::algorithms::invert(&failing).unwrap();
    let right = options(SpecialMatcher::phi(0));
    let c: VectorFst<TropicalWeight> = compose_with(
        &mirror_left,
        &mirror_right,
        AltSequenceFilter::default(),
        &right,
    )
    .unwrap();
    let rel = relation_of::<TropicalWeight, _>(&c);
    assert_eq!(rel.keys().collect::<Vec<_>>(), vec![&(vec![5, 1], vec![1])]);
}

/// A phi chain of two failure arcs on the right operand, in the log
/// semiring: the composed final weight and arc weight are the products of
/// their factors from left to right along the path (the other operand's
/// weight, then the failure arcs, then the matched arc or final weight), as
/// the provenance law multiplies them. Grouping the matched operand's part
/// first gives a different last bit on these weights (checked below), so
/// the test fails if the engine groups that way.
#[test]
fn phi_chain_weights_multiply_in_provenance_order() {
    let half = LogWeight::new(-(0.5f64).ln());
    let three_halves = LogWeight::new(-(1.5f64).ln());
    // the other operand: a final state of weight 1/2, and an arc 5:5 of
    // weight 1/2 to a final state
    let mut other = VectorFst::<LogWeight>::new();
    let (o0, o1) = (other.add_state(), other.add_state());
    other.set_start(o0);
    other.set_final(o0, half);
    other.set_final(o1, LogWeight::one());
    other.add_arc(o0, Arc::new(5, 5, half, o1));
    // the matched operand: failure arcs 0 -> 1 -> 2 of weight 1/2 each, and
    // state 2 final with weight 3/2 and an arc 5:5 of weight 3/2
    let mut matched = VectorFst::<LogWeight>::new();
    let (m0, m1, m2, m3) = (
        matched.add_state(),
        matched.add_state(),
        matched.add_state(),
        matched.add_state(),
    );
    matched.set_start(m0);
    matched.set_final(m2, three_halves);
    matched.set_final(m3, LogWeight::one());
    matched.add_arc(m0, Arc::new(SPECIAL, 0, half, m1));
    matched.add_arc(m1, Arc::new(SPECIAL, 0, half, m2));
    matched.add_arc(m2, Arc::new(5, 5, three_halves, m3));
    let o = options(SpecialMatcher {
        kind: SpecialKind::Phi { self_loops: false },
        rewrite: RewriteMode::Never,
        ..SpecialMatcher::phi(SPECIAL)
    });
    let in_order = half.times(&half).times(&half).times(&three_halves);
    let grouped = half.times(&half.times(&half).times(&three_halves));
    assert_ne!(
        in_order, grouped,
        "the case does not tell the groupings apart"
    );
    let (c, prov): (VectorFst<LogWeight>, _) =
        compose_with_provenance(&other, &matched, SequenceFilter::default(), &o).unwrap();
    let lazy =
        LazyCompose::new(Leaf(&other), Leaf(&matched), SequenceFilter::default(), &o).unwrap();
    let (m, p): (VectorFst<LogWeight>, _) = lazy.materialize().unwrap();
    let par: VectorFst<LogWeight> =
        compose_parallel(&other, &matched, SequenceFilter::default(), &o).unwrap();
    for (name, f) in [("eager", &c), ("lazy", &m), ("parallel", &par)] {
        let s = f.start().unwrap();
        assert_eq!(f.final_weight(s), Some(&in_order), "{name}: final weight");
        let arcs: Vec<_> = f.arcs(s).collect();
        assert_eq!(arcs.len(), 1, "{name}");
        assert_eq!(arcs[0].weight, in_order, "{name}: arc weight");
    }
    check_laws::<LogWeight, _, _>(&[&other, &matched], &c, &prov).unwrap();
    check_laws::<LogWeight, _, _>(&[&other, &matched], &m, &p).unwrap();
}

/// The grammar S -> 1 S 2 | x, where x is a rho arc carrying the special
/// label on both tapes, and, for a transducer, also S -> 6:7. Its on-demand
/// expansion is infinite (one call frame per 1 read).
fn rho_grammar(transducer: bool) -> arcweight::algorithms::ReplaceFst<TropicalWeight> {
    let mut s = VectorFst::<TropicalWeight>::new();
    let q: Vec<_> = (0..4).map(|_| s.add_state()).collect();
    s.set_start(q[0]);
    s.set_final(q[3], TropicalWeight::one());
    s.add_arc(q[0], Arc::new(1, 1, TropicalWeight::one(), q[1]));
    s.add_arc(q[1], Arc::new(100, 100, TropicalWeight::one(), q[2]));
    s.add_arc(q[2], Arc::new(2, 2, TropicalWeight::one(), q[3]));
    s.add_arc(
        q[0],
        Arc::new(SPECIAL, SPECIAL, TropicalWeight::one(), q[3]),
    );
    if transducer {
        s.add_arc(q[0], Arc::new(6, 7, TropicalWeight::one(), q[3]));
    }
    arcweight::algorithms::ReplaceFst::new(100, std::collections::HashMap::from([(100, s)]))
}

/// Composes `word` with the on-demand expansion of `grammar` under a rho
/// matcher in mode `rewrite`, and returns the relation's pairs and the
/// number of grammar states expanded, or the error.
fn compose_with_grammar(
    word_labels: &[u32],
    grammar: &arcweight::algorithms::ReplaceFst<TropicalWeight>,
    rewrite: RewriteMode,
) -> arcweight::Result<(Vec<(Vec<u32>, Vec<u32>)>, usize)> {
    let lazy = arcweight::algorithms::LazyReplace::new(grammar, 1_000_000)?;
    let o = options(SpecialMatcher::rho(SPECIAL).with_rewrite(rewrite));
    let w = word(word_labels);
    let c = LazyCompose::new(Leaf(&w), &lazy, SequenceFilter::default(), &o)?;
    let (m, _): (VectorFst<TropicalWeight>, _) = c.materialize()?;
    let pairs = relation_of::<TropicalWeight, _>(&m).into_keys().collect();
    Ok((pairs, lazy.num_expanded()))
}

/// The automatic rewrite mode reads nothing of an on-demand operand: an
/// infinite grammar is expanded only as far as composition reads it. Its
/// acceptance comes from its rules. For an acceptor grammar Auto rewrites
/// both labels. For a transducer grammar it is undetermined, so
/// composition refuses where a rho arc with the special label on both tapes
/// is matched, and only there, while `Always` and `Never` compose the same
/// input.
#[test]
fn automatic_rewrite_keeps_an_infinite_operand_on_demand() {
    let input = [1, 1, 5, 2, 2];
    // an acceptor grammar: both labels rewritten
    let (pairs, expanded) =
        compose_with_grammar(&input, &rho_grammar(false), RewriteMode::Auto).unwrap();
    assert_eq!(pairs, vec![(input.to_vec(), input.to_vec())]);
    assert!(expanded < 50, "{expanded} grammar states expanded");
    // a transducer grammar: no rho match, no refusal
    let (pairs, expanded) =
        compose_with_grammar(&[1, 6, 2], &rho_grammar(true), RewriteMode::Auto).unwrap();
    assert_eq!(pairs, vec![(vec![1, 6, 2], vec![1, 7, 2])]);
    assert!(expanded < 50, "{expanded} grammar states expanded");
    // a rho match with the special label on both tapes: undetermined
    let r = compose_with_grammar(&input, &rho_grammar(true), RewriteMode::Auto);
    match r {
        Err(arcweight::Error::Precondition { message, .. }) => {
            assert!(
                message.contains("Always") && message.contains("Never"),
                "{message}"
            );
            assert!(message.contains("acceptor"), "{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    // the same composition with the choice stated
    let (pairs, expanded) =
        compose_with_grammar(&input, &rho_grammar(true), RewriteMode::Always).unwrap();
    assert_eq!(pairs, vec![(input.to_vec(), input.to_vec())]);
    assert!(expanded < 50, "{expanded} grammar states expanded");
    let (pairs, _) = compose_with_grammar(&input, &rho_grammar(true), RewriteMode::Never).unwrap();
    assert_eq!(pairs, vec![(input.to_vec(), vec![1, 1, SPECIAL, 2, 2])]);
}

/// What each source knows of its acceptance without expansion.
#[test]
fn sources_know_their_acceptance_without_expansion() {
    use arcweight::algorithms::compose::ArcSource;
    let acceptor = word(&[1, 2]);
    let mut transducer = word(&[1]);
    transducer.add_arc(0, Arc::new(3, 4, TropicalWeight::one(), 1));
    assert_eq!(Leaf(&acceptor).known_acceptor().unwrap(), Some(true));
    assert_eq!(Leaf(&transducer).known_acceptor().unwrap(), Some(false));
    let o = ComposeOptions::default();
    let both = LazyCompose::new(
        Leaf(&acceptor),
        Leaf(&acceptor),
        SequenceFilter::default(),
        &o,
    )
    .unwrap();
    assert_eq!(both.known_acceptor().unwrap(), Some(true));
    let mixed = LazyCompose::new(
        Leaf(&transducer),
        Leaf(&acceptor),
        SequenceFilter::default(),
        &o,
    )
    .unwrap();
    assert_eq!(mixed.known_acceptor().unwrap(), None);
    let g = rho_grammar(false);
    let lazy = arcweight::algorithms::LazyReplace::new(&g, 1000).unwrap();
    assert_eq!(lazy.known_acceptor().unwrap(), Some(true));
    let g = rho_grammar(true);
    let lazy = arcweight::algorithms::LazyReplace::new(&g, 1000).unwrap();
    assert_eq!(lazy.known_acceptor().unwrap(), None);
}
