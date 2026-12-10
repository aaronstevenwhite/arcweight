//! Division with a side, and weighted determinization's residual: the
//! subset's sum in a zero-sum-free semiring, the least non-zero weight in
//! a signed one, and an error, never a dropped transition, when the
//! residual does not divide.

use crate::machines::{GenParams, Spec, acyclic_spec};
use arcweight::Error;
use arcweight::fst::Label;
use arcweight::prelude::*;
use arcweight::semiring::gallic::{
    GallicVariant, GallicWeight, LeftGallic, MinGallic, RightGallic,
};
use proptest::prelude::*;
use std::collections::BTreeSet;

type Gallic<V> = GallicWeight<TropicalWeight, V>;

fn g<V: GallicVariant>(labels: &[Label], w: f32) -> Gallic<V> {
    Gallic::<V>::from_labels(labels, TropicalWeight::new(w))
}

/// The weight `m` gives the input string `x`: the sum over its paths
/// reading `x` (every arc reads a label) of the product along the path, in
/// path order.
fn weight<W: Semiring>(m: &VectorFst<W>, x: &[Label]) -> W {
    let mut total = W::zero();
    let Some(s) = m.start() else { return total };
    let mut stack = vec![(s, 0usize, W::one())];
    while let Some((q, read, w)) = stack.pop() {
        if read == x.len() {
            if let Some(f) = m.final_weight(q) {
                total = total.plus(&w.times(f));
            }
            continue;
        }
        for a in m.arcs(q) {
            if a.ilabel == x[read] {
                stack.push((a.nextstate, read + 1, w.times(&a.weight)));
            }
        }
    }
    total
}

/// Every input string of length at most `n` over the labels `1..=3`.
fn strings(n: usize) -> Vec<Vec<Label>> {
    let mut out = vec![Vec::new()];
    let mut layer = vec![Vec::new()];
    for _ in 0..n {
        layer = layer
            .iter()
            .flat_map(|x: &Vec<Label>| {
                (1..=3).map(move |l| {
                    let mut y = x.clone();
                    y.push(l);
                    y
                })
            })
            .collect();
        out.extend(layer.iter().cloned());
    }
    out
}

/// Requires `b` to give every input string of length at most `n` the weight
/// `a` gives it.
fn same_relation<W: Semiring>(
    a: &VectorFst<W>,
    b: &VectorFst<W>,
    n: usize,
) -> std::result::Result<(), String> {
    for x in strings(n) {
        let (u, v) = (weight(a, &x), weight(b, &x));
        if u != v {
            return Err(format!("{x:?}: {u:?} against {v:?}"));
        }
    }
    Ok(())
}

fn is_determinize_refusal(e: &Error) -> bool {
    matches!(
        e,
        Error::Precondition {
            algorithm: "determinize",
            ..
        }
    )
}

/// The functional acceptor of `spec` with Gallic weights, as the union of
/// two machines with the same relation: in the first, each arc reads its
/// input label (epsilon read as label 1), outputs the string of that label
/// (shifted to 7..=9) and costs its code; the second outputs each label one
/// arc late (a state remembers the label not yet output, which its next arc
/// or its final weight outputs). Every path reading an input outputs the
/// same string, but after a prefix the two copies have output different
/// prefixes of it, so the subsets hold different strings and their
/// residual, the longest common prefix, divides on the left.
///
/// Functional machines are the domain of Gallic determinization, as in
/// OpenFst: the left Gallic semiring distributes only on the left (its sum,
/// the longest common prefix, does not distribute over a product on the
/// right), and the subset construction multiplies sums of prefixes by
/// suffixes, which keeps the relation exactly when the strings of the
/// paths reading an input agree.
fn gallic_acceptor<V: GallicVariant>(spec: &Spec) -> VectorFst<Gallic<V>> {
    let n = spec.num_states;
    // states: the first copy 0..n, then the late copy, (q, pending) at
    // n + 4 q + pending, pending 0 for none and 1..=3 for a label
    let late = |q: usize, pending: Label| (n + 4 * q + pending as usize) as StateId;
    let mut f = VectorFst::new();
    for _ in 0..5 * n {
        f.add_state();
    }
    let start = spec.start as StateId;
    f.set_start(start);
    let out = |l: Label| -> Vec<Label> { if l == 0 { vec![] } else { vec![l + 6] } };
    for (q, c) in spec.finals.iter().enumerate() {
        if let Some(c) = c {
            f.set_final(q as StateId, g::<V>(&[], f32::from(*c)));
            for pending in 0..=3 {
                f.set_final(late(q, pending), g::<V>(&out(pending), f32::from(*c)));
            }
        }
    }
    for &(s, i, _, c, d) in &spec.arcs {
        let i = i.max(1);
        let w = f32::from(c);
        f.add_arc(
            s as StateId,
            Arc::new(i, i, g::<V>(&out(i), w), d as StateId),
        );
        for pending in 0..=3 {
            f.add_arc(
                late(s, pending),
                Arc::new(i, i, g::<V>(&out(pending), w), late(d, i)),
            );
        }
    }
    // the late copy starts with the first: the start state's arcs into it
    let into_late: Vec<_> = f.arcs(late(spec.start, 0)).collect();
    for a in into_late {
        f.add_arc(start, a);
    }
    f
}

/// A subset whose residual does not left-divide one of its weights: in
/// Gallic weights over min, the sum of `[7]/1` and `[8]/2` is `[7]/1`, which
/// is no prefix of `[8]`. Determinization refuses with an error naming it.
#[test]
fn a_failed_division_in_determinization_is_an_error() {
    let mut f = VectorFst::<Gallic<MinGallic>>::new();
    let (s, p, q) = (f.add_state(), f.add_state(), f.add_state());
    f.set_start(s);
    f.set_final(p, Gallic::one());
    f.set_final(q, Gallic::one());
    f.add_arc(s, Arc::new(1, 1, g(&[7], 1.0), p));
    f.add_arc(s, Arc::new(1, 1, g(&[8], 2.0), q));
    let r: arcweight::Result<VectorFst<_>> = determinize(&f);
    match r {
        Err(e) => assert!(is_determinize_refusal(&e), "{e:?}"),
        Ok(d) => panic!("determinized without the division: {d:?}"),
    }
    // minimize determinizes the reversal first, whose subsets divide here:
    // it keeps the relation or refuses in the same way
    match minimize::<_, _, VectorFst<_>>(&f) {
        Ok(m) => same_relation(&f, &m, 3).unwrap(),
        Err(e) => assert!(is_determinize_refusal(&e), "{e:?}"),
    }
}

/// The same subset over left Gallic weights: its sum, the longest common
/// prefix (empty) at the least weight, left-divides both weights, where its
/// least weight `[7]/1` would divide neither `[8]`. Determinization keeps
/// the relation and puts the sum on the arc.
#[test]
fn a_left_gallic_subset_is_normalized_by_its_sum() {
    let mut f = VectorFst::<Gallic<LeftGallic>>::new();
    let (s, p, q) = (f.add_state(), f.add_state(), f.add_state());
    f.set_start(s);
    f.set_final(p, Gallic::one());
    f.set_final(q, Gallic::one());
    f.add_arc(s, Arc::new(1, 1, g(&[7], 1.0), p));
    f.add_arc(s, Arc::new(1, 1, g(&[8], 2.0), q));
    let d: VectorFst<_> = determinize(&f).unwrap();
    same_relation(&f, &d, 2).unwrap();
    let arcs: Vec<_> = d.arcs(d.start().unwrap()).collect();
    assert_eq!(arcs.len(), 1);
    assert_eq!(arcs[0].weight, g::<LeftGallic>(&[], 1.0));
}

/// In the probability and log semirings, which are zero-sum-free, a subset
/// is normalized by the sum of its weights, not its least or best one: the
/// arc into `{p, q}` carries the whole mass of the two paths.
#[test]
fn probability_and_log_subsets_are_normalized_by_their_sum() {
    fn two_paths<W: DivisibleSemiring + Ord + std::hash::Hash + Eq>(x: W, y: W) -> W {
        let mut f = VectorFst::<W>::new();
        let (s, p, q) = (f.add_state(), f.add_state(), f.add_state());
        f.set_start(s);
        f.set_final(p, W::one());
        f.set_final(q, W::one());
        f.add_arc(s, Arc::new(1, 1, x, p));
        f.add_arc(s, Arc::new(1, 1, y, q));
        let d: VectorFst<W> = determinize(&f).unwrap();
        let arcs: Vec<_> = d.arcs(d.start().unwrap()).collect();
        assert_eq!(arcs.len(), 1);
        let q = arcs[0].nextstate;
        let fw = d.final_weight(q).expect("the subset is final");
        assert!(
            fw.approx_eq(&W::one(), 1e-12),
            "the subset's weights sum to one: {fw:?}"
        );
        arcs[0].weight.clone()
    }
    let (x, y) = (ProbabilityWeight::new(0.25), ProbabilityWeight::new(0.5));
    assert_eq!(two_paths(x, y), ProbabilityWeight::new(0.75));
    let (x, y) = (LogWeight::new(1.0), LogWeight::new(2.0));
    assert_eq!(two_paths(x, y), x.plus(&y));
}

/// The machine on which a right division dropped every arc labelled 2:
/// `minimize` now keeps the relation, with left division by the subset's
/// sum, for every string of up to five labels.
#[test]
fn minimize_keeps_the_arcs_a_right_division_dropped() {
    let (x, y, z) = (7, 8, 9);
    let mut f = VectorFst::<Gallic<MinGallic>>::new();
    let p = f.add_state();
    let q = f.add_state();
    f.set_start(p);
    f.set_final(p, g(&[z], 5.0));
    f.set_final(q, g(&[], 0.0));
    f.add_arc(p, Arc::new(1, 1, g(&[x], 3.0), q));
    f.add_arc(q, Arc::new(1, 1, g(&[], 0.0), q));
    f.add_arc(p, Arc::new(2, 2, g(&[y], 0.0), p));
    let m: VectorFst<_> = minimize(&f).unwrap();
    assert!(
        m.states().any(|s| m.arcs(s).any(|a| a.ilabel == 2)),
        "{m:?}"
    );
    same_relation(&f, &m, 5).unwrap();
}

/// Weight pushing and Hopcroft minimization state a division side, but
/// refuse a semiring that is not commutative, where the sides would differ:
/// over left Gallic weights both refuse with the requirement named, in
/// either direction of pushing, so the side they state is that of a
/// commutative semiring, where every side divides alike.
#[test]
fn pushing_refuses_a_noncommutative_semiring() {
    assert!(!Gallic::<LeftGallic>::properties().commutative);
    let mut f = VectorFst::<Gallic<LeftGallic>>::new();
    let (s, p) = (f.add_state(), f.add_state());
    f.set_start(s);
    f.add_arc(s, Arc::new(1, 1, g(&[7], 1.0), p));
    f.set_final(p, g(&[8], 0.0));
    let refused = |e: &Error| {
        matches!(
            e,
            Error::SemiringRequirement {
                requirement: "commutative",
                ..
            }
        )
    };
    for push_to_initial in [true, false] {
        let config = arcweight::algorithms::PushConfig {
            push_to_initial,
            ..Default::default()
        };
        let r: arcweight::Result<VectorFst<_>> = arcweight::algorithms::push(&f, config);
        assert!(r.as_ref().is_err_and(refused), "{r:?}");
    }
    let r: arcweight::Result<VectorFst<_>> = minimize_hopcroft(&f);
    assert!(r.as_ref().is_err_and(refused), "{r:?}");
}

/// In the real semiring a subset of non-zero weights can sum to zero: after
/// the label 1, the subset `{p: 1, q: -1}`. Its residual is the least
/// weight, -1, not the sum, and the relation is kept.
#[test]
fn a_signed_subset_summing_to_zero_keeps_the_relation() {
    assert!(!RealWeight::properties().zero_sum_free);
    let w = RealWeight::new;
    let mut f = VectorFst::<RealWeight>::new();
    let (s, p, q, t) = (f.add_state(), f.add_state(), f.add_state(), f.add_state());
    f.set_start(s);
    f.add_arc(s, Arc::new(1, 1, w(1.0), p));
    f.add_arc(s, Arc::new(1, 1, w(-1.0), q));
    f.set_final(p, w(1.0));
    f.set_final(q, w(1.0));
    f.add_arc(p, Arc::new(2, 2, w(1.0), t));
    f.add_arc(q, Arc::new(2, 2, w(2.0), t));
    f.set_final(t, w(1.0));
    let d: VectorFst<RealWeight> = determinize(&f).unwrap();
    same_relation(&f, &d, 3).unwrap();
    assert_eq!(weight(&d, &[1]), RealWeight::zero());
    assert_eq!(weight(&d, &[1, 2]), w(-1.0));
    // one state per subset: the start, {p, q} and {t}
    assert_eq!(d.num_states(), 3);
    let after = d.arcs(d.start().unwrap()).next().unwrap();
    assert_eq!(after.weight, w(-1.0), "the residual is the least weight");
}

fn small() -> GenParams {
    GenParams {
        max_states: 5,
        max_arcs: 7,
        ..GenParams::default()
    }
}

/// The input strings of the paths of the acyclic machine `m`.
fn path_strings<W: Semiring>(m: &VectorFst<W>) -> BTreeSet<Vec<Label>> {
    let mut out = BTreeSet::new();
    let Some(s) = m.start() else { return out };
    let mut stack = vec![(s, Vec::new())];
    while let Some((q, x)) = stack.pop() {
        if m.final_weight(q).is_some() {
            out.insert(x.clone());
        }
        for a in m.arcs(q) {
            let mut y = x.clone();
            y.push(a.ilabel);
            stack.push((a.nextstate, y));
        }
    }
    out
}

fn same_on_paths<W: Semiring>(
    a: &VectorFst<W>,
    b: &VectorFst<W>,
) -> std::result::Result<(), TestCaseError> {
    for x in path_strings(a).union(&path_strings(b)) {
        prop_assert_eq!(weight(a, x), weight(b, x), "input {:?}", x);
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// Determinization of random functional acyclic Gallic acceptors keeps
    /// the relation: always over the left Gallic semiring, whose sum (the
    /// longest common prefix) left-divides every summand; over the min and
    /// right Gallic semirings it keeps the relation or refuses with an
    /// error naming determinize, never returns another relation. So does
    /// `minimize` over the min Gallic semiring, whose reverse is itself.
    #[test]
    fn gallic_determinization_keeps_the_relation_or_refuses(spec in acyclic_spec(small())) {
        let left = gallic_acceptor::<LeftGallic>(&spec);
        let d: VectorFst<_> = determinize(&left).map_err(|e| TestCaseError::fail(format!("left: {e:?}")))?;
        same_on_paths(&left, &d)?;

        let min = gallic_acceptor::<MinGallic>(&spec);
        match determinize::<_, _, VectorFst<_>>(&min) {
            Ok(d) => same_on_paths(&min, &d)?,
            Err(e) => prop_assert!(is_determinize_refusal(&e), "{:?}", e),
        }
        match minimize::<_, _, VectorFst<_>>(&min) {
            Ok(m) => same_on_paths(&min, &m)?,
            Err(e) => prop_assert!(is_determinize_refusal(&e), "{:?}", e),
        }

        let right = gallic_acceptor::<RightGallic>(&spec);
        match determinize::<_, _, VectorFst<_>>(&right) {
            Ok(d) => same_on_paths(&right, &d)?,
            Err(e) => prop_assert!(is_determinize_refusal(&e), "{:?}", e),
        }
    }
}
