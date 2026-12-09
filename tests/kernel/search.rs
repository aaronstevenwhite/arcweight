//! Best-path search: the n best paths, the most probable paths of a
//! probability-weighted machine, and the lexicographic search over product
//! weights, each against path enumeration.

use crate::machines::{self, GenParams, acyclic_spec, to_oracle};
use crate::oracle::{self, Real};
use arcweight::prelude::*;
use proptest::prelude::*;

type Labels = (Vec<u32>, Vec<u32>);

/// Every accepting path of an acyclic machine as (labels, path weight in
/// f64 mass), by the oracle.
fn mass_paths<W: machines::Bridge<O = Real>>(f: &VectorFst<W>) -> Vec<(Labels, f64)> {
    let m = to_oracle::<W, _>(f);
    oracle::paths(&m, m.num_states.max(1))
        .into_iter()
        .filter(|p| p.2.0 != 0.0)
        .map(|(i, o, w)| ((i, o), w.0))
        .collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1e-30)
}

/// Halves every weight of a probability-like machine so that every mass is
/// at most 3/4.
fn halved<W: Semiring<Value = f64>>(f: &VectorFst<W>, half: impl Fn(f64) -> f64) -> VectorFst<W> {
    weight_convert(f, |w: &W| W::new(half(*w.value()))).unwrap()
}

/// Checks that `found` holds exactly `min(k, #paths)` accepting paths, each
/// an accepting path of `all` with the same weight, and that their masses
/// are the `k` greatest masses.
fn check_most_probable(
    all: &[(Labels, f64)],
    found: &[(Labels, f64)],
    k: usize,
) -> std::result::Result<(), TestCaseError> {
    prop_assert_eq!(found.len(), k.min(all.len()));
    let mut pool: Vec<(Labels, f64)> = all.to_vec();
    for p in found {
        let i = pool.iter().position(|q| q.0 == p.0 && q.1 == p.1);
        prop_assert!(
            i.is_some(),
            "path {:?} is not an accepting path of the input",
            p
        );
        pool.swap_remove(i.unwrap());
    }
    let mut want: Vec<f64> = all.iter().map(|p| p.1).collect();
    want.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let mut got: Vec<f64> = found.iter().map(|p| p.1).collect();
    got.sort_by(|a, b| b.partial_cmp(a).unwrap());
    for (g, w) in got.iter().zip(&want) {
        prop_assert!(
            close(*g, *w),
            "masses {:?} are not the best {:?}",
            got,
            want
        );
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    // regression: the n-best result merged paths by input state, so two
    // found paths through a common state produced extra paths and a shared
    // arc was added twice.
    #[test]
    fn nbest_tropical_paths_are_the_k_best_paths(
        spec in acyclic_spec(GenParams::default()), k in 1usize..6
    ) {
        let f = machines::build::<TropicalWeight>(&spec);
        let all: Vec<(Labels, f64)> = oracle::paths(&to_oracle::<TropicalWeight, _>(&f), spec.num_states)
            .into_iter().filter(|p| p.2.0.is_finite()).map(|(i, o, w)| ((i, o), w.0)).collect();
        let best: VectorFst<TropicalWeight> =
            shortest_path(&f, ShortestPathConfig { nshortest: k, unique: false }).unwrap();
        let found: Vec<(Labels, f64)> = oracle::paths(&to_oracle::<TropicalWeight, _>(&best), best.num_states().max(1))
            .into_iter().map(|(i, o, w)| ((i, o), w.0)).collect();
        // tropical: best means least, so negate to reuse the mass check.
        let neg = |v: &[(Labels, f64)]| v.iter().map(|(l, w)| (l.clone(), -w)).collect::<Vec<_>>();
        check_most_probable(&neg(&all), &neg(&found), k)?;

        // unique: distinct strings, each with its best weight.
        let mut best_per: std::collections::BTreeMap<Labels, f64> = Default::default();
        for (l, w) in &all {
            let e = best_per.entry(l.clone()).or_insert(f64::INFINITY);
            if *w < *e { *e = *w; }
        }
        let per_string: Vec<(Labels, f64)> = best_per.into_iter().collect();
        let ub: VectorFst<TropicalWeight> =
            shortest_path(&f, ShortestPathConfig { nshortest: k, unique: true }).unwrap();
        let ufound: Vec<(Labels, f64)> = oracle::paths(&to_oracle::<TropicalWeight, _>(&ub), ub.num_states().max(1))
            .into_iter().map(|(i, o, w)| ((i, o), w.0)).collect();
        let mut seen = std::collections::BTreeSet::new();
        for (l, _) in &ufound {
            prop_assert!(seen.insert(l.clone()), "strings {:?} returned twice", l);
        }
        check_most_probable(&neg(&per_string), &neg(&ufound), k)?;
    }

    #[test]
    fn most_probable_paths_match_enumeration(
        spec in acyclic_spec(GenParams::default()), k in 1usize..6
    ) {
        // codes 1..=3 become masses 1/4, 1/2, 3/4.
        let p = halved(&machines::build::<ProbabilityWeight>(&spec), |v| v / 2.0);
        let r = halved(&machines::build::<RealWeight>(&spec), |v| v / 2.0);
        let l = halved(&machines::build::<LogWeight>(&spec), |v| v + std::f64::consts::LN_2);
        let config = ShortestPathConfig { nshortest: k, unique: false };
        let bp: VectorFst<ProbabilityWeight> = most_probable_path(&p, config.clone()).unwrap();
        let br: VectorFst<RealWeight> = most_probable_path(&r, config.clone()).unwrap();
        let bl: VectorFst<LogWeight> = most_probable_path(&l, config).unwrap();
        check_most_probable(&mass_paths(&p), &mass_paths(&bp), k)?;
        check_most_probable(&mass_paths(&r), &mass_paths(&br), k)?;
        check_most_probable(&mass_paths(&l), &mass_paths(&bl), k)?;
    }

    #[test]
    fn most_probable_unique_paths_are_the_best_strings(
        spec in acyclic_spec(GenParams { max_label: 2, ..GenParams::default() }), k in 1usize..5
    ) {
        let p = halved(&machines::build::<ProbabilityWeight>(&spec), |v| v / 2.0);
        let all = mass_paths(&p);
        // best mass per label sequence.
        let mut best: std::collections::BTreeMap<Labels, f64> = Default::default();
        for (l, w) in &all {
            let e = best.entry(l.clone()).or_insert(0.0);
            if *w > *e { *e = *w; }
        }
        let per_string: Vec<(Labels, f64)> = best.into_iter().collect();
        let b: VectorFst<ProbabilityWeight> =
            most_probable_path(&p, ShortestPathConfig { nshortest: k, unique: true }).unwrap();
        let found = mass_paths(&b);
        let mut seen = std::collections::BTreeSet::new();
        for (l, _) in &found {
            prop_assert!(seen.insert(l.clone()), "label sequence {:?} returned twice", l);
        }
        check_most_probable(&per_string, &found, k)?;
    }
}

#[test]
fn most_probable_path_refuses_weights_without_a_mass() {
    let mut f = VectorFst::<RealWeight>::new();
    let (s0, s1) = (f.add_state(), f.add_state());
    f.set_start(s0);
    f.set_final(s1, RealWeight::one());
    f.add_arc(s0, Arc::new(1, 1, RealWeight::new(-0.5), s1));
    let r: Result<VectorFst<RealWeight>> = most_probable_path(&f, ShortestPathConfig::default());
    // KW-35: the message reads as a sentence.
    match r {
        Err(e @ Error::Precondition { .. }) => assert_eq!(
            e.to_string(),
            "most_probable_path: precondition violated: weight -0.5 is not a probability (it has no probability mass)"
        ),
        other => panic!("{other:?}"),
    }
    let mut m = VectorFst::<MinWeight>::new();
    m.add_state();
    m.set_start(0);
    m.set_final(0, MinWeight::one());
    let r: Result<VectorFst<MinWeight>> = most_probable_path(&m, ShortestPathConfig::default());
    match r {
        Err(e @ Error::SemiringRequirement { .. }) => assert_eq!(
            e.to_string(),
            "most_probable_path requires a probability-valued semiring"
        ),
        other => panic!("{other:?}"),
    }

    let mut g = VectorFst::<ProbabilityWeight>::new();
    let (s0, s1) = (g.add_state(), g.add_state());
    g.set_start(s0);
    g.set_final(s1, ProbabilityWeight::one());
    g.add_arc(s0, Arc::new(1, 1, ProbabilityWeight::new(1.5), s1));
    let r: Result<VectorFst<ProbabilityWeight>> =
        most_probable_path(&g, ShortestPathConfig::default());
    assert!(matches!(r, Err(Error::Precondition { .. })), "{r:?}");
}

#[test]
fn most_probable_path_of_a_machine_without_paths_is_empty() {
    let f = VectorFst::<ProbabilityWeight>::new();
    let r: VectorFst<ProbabilityWeight> =
        most_probable_path(&f, ShortestPathConfig::default()).unwrap();
    assert_eq!(r.num_states(), 0);
    let mut g = VectorFst::<ProbabilityWeight>::new();
    g.add_state();
    g.set_start(0);
    let r: VectorFst<ProbabilityWeight> =
        most_probable_path(&g, ShortestPathConfig::default()).unwrap();
    assert_eq!(r.paths_iter().count(), 0);
}

// ------------------------------------------------------- lexicographic

type Pair = ProductWeight<TropicalWeight, TropicalWeight>;
type Lex = LexicographicWeight<TropicalWeight, TropicalWeight>;

fn pair(a: f32, b: f32) -> Pair {
    Pair::new(TropicalWeight::new(a), TropicalWeight::new(b))
}

fn lex(a: f32, b: f32) -> Lex {
    Lex::new(TropicalWeight::new(a), TropicalWeight::new(b))
}

/// Paths of an acyclic product-weighted machine with their (first, second)
/// sums, by depth-first enumeration.
fn pair_paths(f: &VectorFst<Pair>) -> Vec<(Labels, (f32, f32))> {
    let mut out = Vec::new();
    let Some(s) = f.start() else { return out };
    let mut stack = vec![(s, Vec::new(), Vec::new(), 0.0f32, 0.0f32)];
    while let Some((q, i, o, a, b)) = stack.pop() {
        if let Some(w) = f.final_weight(q) {
            out.push(((i.clone(), o.clone()), (a + w.w1.value(), b + w.w2.value())));
        }
        for arc in f.arcs(q) {
            let (mut i2, mut o2) = (i.clone(), o.clone());
            if arc.ilabel != 0 {
                i2.push(arc.ilabel);
            }
            if arc.olabel != 0 {
                o2.push(arc.olabel);
            }
            stack.push((
                arc.nextstate,
                i2,
                o2,
                a + arc.weight.w1.value(),
                b + arc.weight.w2.value(),
            ));
        }
    }
    out
}

fn lex_key(w: (f32, f32)) -> (i64, i64) {
    (w.0 as i64, w.1 as i64)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn lexicographic_paths_are_the_k_lexicographically_least(
        spec in acyclic_spec(GenParams::default()), k in 1usize..5
    ) {
        // the first component takes codes 1..=3 (many ties), the second a
        // permutation of them, so ties in the first are broken by the second.
        let base = machines::build::<TropicalWeight>(&spec);
        let f: VectorFst<Pair> = weight_convert(&base, |w: &TropicalWeight| {
            let c = *w.value();
            pair(c, ((c as i64 * 2) % 3) as f32)
        }).unwrap();
        let all = pair_paths(&f);
        let best: VectorFst<Pair> =
            lexicographic_shortest_path(&f, ShortestPathConfig { nshortest: k, unique: false }).unwrap();
        let found = pair_paths(&best);
        prop_assert_eq!(found.len(), k.min(all.len()));
        let mut pool = all.clone();
        for p in &found {
            let i = pool.iter().position(|q| q == p);
            prop_assert!(i.is_some(), "path {:?} is not a path of the input", p);
            pool.swap_remove(i.unwrap());
        }
        let mut want: Vec<_> = all.iter().map(|p| lex_key(p.1)).collect();
        want.sort();
        let mut got: Vec<_> = found.iter().map(|p| lex_key(p.1)).collect();
        got.sort();
        prop_assert_eq!(&got[..], &want[..got.len()]);
    }

    #[test]
    fn lexicographic_semiring_laws(
        v in prop::collection::vec((0i32..6, 0i32..6), 3)
    ) {
        // finite components: the laws hold exactly on small integers.
        let [a, b, c] = [0, 1, 2].map(|i| lex(v[i].0 as f32, v[i].1 as f32));
        let (z, o) = (Lex::zero(), Lex::one());
        prop_assert_eq!(a.plus(&b).plus(&c), a.plus(&b.plus(&c)));
        prop_assert_eq!(a.times(&b).times(&c), a.times(&b.times(&c)));
        prop_assert_eq!(a.plus(&b), b.plus(&a));
        prop_assert_eq!(a.times(&b.plus(&c)), a.times(&b).plus(&a.times(&c)));
        prop_assert_eq!(b.plus(&c).times(&a), b.times(&a).plus(&c.times(&a)));
        prop_assert_eq!(a.plus(&z), a.clone());
        prop_assert_eq!(a.times(&o), a.clone());
        prop_assert!(Semiring::is_zero(&a.times(&z)) && Semiring::is_zero(&z.times(&a)));
        prop_assert_eq!(a.plus(&a), a.clone());
        // natural order law: a <= b iff a + b = a; selective.
        prop_assert_eq!(a.natural_cmp(&b) != std::cmp::Ordering::Greater, a.plus(&b) == a);
        prop_assert!(a.plus(&b) == a || a.plus(&b) == b);
        prop_assert_eq!(z.natural_cmp(&a) != std::cmp::Ordering::Less, true);
        // conversion to and from the product weight is lossless.
        let p: Pair = a.clone().into();
        prop_assert_eq!(Lex::from(p), a);
    }
}
