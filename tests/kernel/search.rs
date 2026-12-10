//! Best-path search: the n best paths, the most probable paths of a
//! probability-weighted machine, and the lexicographic search over product
//! weights, each against path enumeration.

use crate::machines::{self, GenParams, acyclic_spec, cyclic_spec, to_oracle};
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

/// The n-best and unique n-best paths of `spec`'s machine in a min-plus
/// weight are the k best paths and the k best strings of the enumeration.
fn check_nbest<W>(spec: &machines::Spec, k: usize) -> std::result::Result<(), TestCaseError>
where
    W: machines::Bridge<O = oracle::MinPlus> + NaturallyOrderedSemiring,
{
    let f = machines::build::<W>(spec);
    let all: Vec<(Labels, f64)> = oracle::paths(&to_oracle::<W, _>(&f), spec.num_states)
        .into_iter()
        .filter(|p| p.2.0.is_finite())
        .map(|(i, o, w)| ((i, o), w.0))
        .collect();
    let best: VectorFst<W> = shortest_path(
        &f,
        ShortestPathConfig {
            nshortest: k,
            unique: false,
            ..ShortestPathConfig::default()
        },
    )
    .unwrap();
    let found: Vec<(Labels, f64)> =
        oracle::paths(&to_oracle::<W, _>(&best), best.num_states().max(1))
            .into_iter()
            .map(|(i, o, w)| ((i, o), w.0))
            .collect();
    // tropical: best means least, so negate to reuse the mass check.
    let neg = |v: &[(Labels, f64)]| v.iter().map(|(l, w)| (l.clone(), -w)).collect::<Vec<_>>();
    check_most_probable(&neg(&all), &neg(&found), k)?;

    // unique: distinct strings, each with its best weight.
    let mut best_per: std::collections::BTreeMap<Labels, f64> = Default::default();
    for (l, w) in &all {
        let e = best_per.entry(l.clone()).or_insert(f64::INFINITY);
        if *w < *e {
            *e = *w;
        }
    }
    let per_string: Vec<(Labels, f64)> = best_per.into_iter().collect();
    let ub: VectorFst<W> = shortest_path(
        &f,
        ShortestPathConfig {
            nshortest: k,
            unique: true,
            ..ShortestPathConfig::default()
        },
    )
    .unwrap();
    let ufound: Vec<(Labels, f64)> = oracle::paths(&to_oracle::<W, _>(&ub), ub.num_states().max(1))
        .into_iter()
        .map(|(i, o, w)| ((i, o), w.0))
        .collect();
    let mut seen = std::collections::BTreeSet::new();
    for (l, _) in &ufound {
        prop_assert!(seen.insert(l.clone()), "strings {:?} returned twice", l);
    }
    check_most_probable(&neg(&per_string), &neg(&ufound), k)?;
    Ok(())
}

/// The accepting paths of a tropical machine as (strings, cost): with
/// `simple`, those that visit no state twice; otherwise every path of cost
/// at most `bound`, which is all of them up to that cost since every arc
/// costs at least 1.
fn tropical_paths(f: &VectorFst<TropicalWeight>, simple: bool, bound: f64) -> Vec<(Labels, f64)> {
    let mut out = Vec::new();
    let Some(start) = f.start() else {
        return out;
    };
    let mut stack = vec![(start, Vec::new(), Vec::new(), 0.0f64, vec![start])];
    while let Some((s, i, o, w, visited)) = stack.pop() {
        if let Some(rho) = f.final_weight(s) {
            let total = w + f64::from(*rho.value());
            if total <= bound {
                out.push(((i.clone(), o.clone()), total));
            }
        }
        for a in f.arcs(s) {
            let cost = w + f64::from(*a.weight.value());
            if cost > bound || (simple && visited.contains(&a.nextstate)) {
                continue;
            }
            let (mut i2, mut o2, mut v2) = (i.clone(), o.clone(), visited.clone());
            if a.ilabel != 0 {
                i2.push(a.ilabel);
            }
            if a.olabel != 0 {
                o2.push(a.olabel);
            }
            v2.push(a.nextstate);
            stack.push((a.nextstate, i2, o2, cost, v2));
        }
    }
    out
}

/// The paths of the tree `shortest_path` returns, as (strings, cost).
fn found_paths(best: &VectorFst<TropicalWeight>) -> Vec<(Labels, f64)> {
    tropical_paths(best, false, f64::INFINITY)
}

/// The n best paths of cyclic machines, in both path sets, against
/// enumeration. `Simple` (Yen's algorithm) gives the n best of the paths
/// that visit no state twice; `All` the n best of every path, enumerated up
/// to the cost of the worst path found (every arc costs at least 1, so the
/// enumeration is finite and holds every path that cheap). Each path found
/// is a path of the set with its cost, and the costs are the n least.
fn check_path_sets(spec: &machines::Spec, k: usize) -> std::result::Result<(), TestCaseError> {
    let f = machines::build::<TropicalWeight>(spec);
    let neg = |v: &[(Labels, f64)]| v.iter().map(|(l, w)| (l.clone(), -w)).collect::<Vec<_>>();
    for set in [PathSet::Simple, PathSet::All] {
        let config = ShortestPathConfig {
            nshortest: k,
            unique: false,
            paths: set,
        };
        let found = found_paths(&shortest_path(&f, config).unwrap());
        let bound = match set {
            PathSet::Simple => f64::INFINITY,
            // a machine with fewer than k paths has no useful cycle, so
            // its paths have fewer arcs than states
            PathSet::All if found.len() < k => 3.0 * spec.num_states as f64,
            PathSet::All => found.iter().map(|p| p.1).fold(0.0, f64::max),
        };
        let all = tropical_paths(&f, set == PathSet::Simple, bound);
        check_most_probable(&neg(&all), &neg(&found), k)?;
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn nbest_paths_of_cyclic_machines_match_enumeration(
        spec in cyclic_spec(GenParams::default()), k in 1usize..6
    ) {
        check_path_sets(&spec, k)?;
    }

    // regression: the n-best result merged paths by input state, so two
    // found paths through a common state produced extra paths and a shared
    // arc was added twice.
    #[test]
    fn nbest_tropical_paths_are_the_k_best_paths(
        spec in acyclic_spec(GenParams::default()), k in 1usize..6
    ) {
        check_nbest::<TropicalWeight>(&spec, k)?;
        check_nbest::<Tropical64Weight>(&spec, k)?;
    }

    #[test]
    fn most_probable_paths_match_enumeration(
        spec in acyclic_spec(GenParams::default()), k in 1usize..6
    ) {
        // codes 1..=3 become masses 1/4, 1/2, 3/4.
        let p = halved(&machines::build::<ProbabilityWeight>(&spec), |v| v / 2.0);
        let r = halved(&machines::build::<RealWeight>(&spec), |v| v / 2.0);
        let l = halved(&machines::build::<LogWeight>(&spec), |v| v + std::f64::consts::LN_2);
        let config = ShortestPathConfig { nshortest: k, unique: false, ..ShortestPathConfig::default() };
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
            most_probable_path(&p, ShortestPathConfig { nshortest: k, unique: true, ..ShortestPathConfig::default() }).unwrap();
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
            lexicographic_shortest_path(&f, ShortestPathConfig { nshortest: k, unique: false, ..ShortestPathConfig::default() }).unwrap();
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

// ------------------------------------------------ single best path, cyclic

/// A machine given by `(src, ilabel, olabel, value, dst)` arcs and final
/// values, as plain numbers independent of the library.
struct Costs {
    n: usize,
    finals: Vec<Option<f64>>,
    arcs: Vec<(usize, u32, u32, f64, usize)>,
}

/// A selective semiring over plain numbers: `times`, its identity, and
/// `better(a, b)` (the sum, which picks one of its arguments).
#[derive(Clone, Copy)]
struct Sel {
    times: fn(f64, f64) -> f64,
    one: f64,
    better: fn(f64, f64) -> f64,
}

/// (min, +): the tropical semiring.
const MIN_PLUS: Sel = Sel {
    times: |a, b| a + b,
    one: 0.0,
    better: f64::min,
};

/// (max, min): the bottleneck semiring of `MaxWeight`.
const MAX_MIN: Sel = Sel {
    times: f64::min,
    one: f64::INFINITY,
    better: f64::max,
};

fn pick(k: Sel, a: Option<f64>, b: f64) -> Option<f64> {
    Some(a.map_or(b, |a| (k.better)(a, b)))
}

/// The best weight of the walks from state 0 with at most `max_len` arcs
/// that end at a final state (with the final weight), or `None` when there
/// is none: dynamic programming over walk length, which is the enumeration
/// of every walk up to that length with the best taken.
fn best_bounded(c: &Costs, k: Sel, max_len: usize) -> Option<f64> {
    let mut cur: Vec<Option<f64>> = vec![None; c.n];
    cur[0] = Some(k.one);
    let mut best: Option<f64> = None;
    for len in 0..=max_len {
        for q in 0..c.n {
            if let (Some(d), Some(f)) = (cur[q], c.finals[q]) {
                best = pick(k, best, (k.times)(d, f));
            }
        }
        if len == max_len {
            break;
        }
        let mut next: Vec<Option<f64>> = vec![None; c.n];
        for &(s, _, _, v, d) in &c.arcs {
            if let Some(x) = cur[s] {
                next[d] = pick(k, next[d], (k.times)(x, v));
            }
        }
        cur = next;
    }
    best
}

/// Whether a cycle of negative cost passes through a state that is both
/// reachable from state 0 and able to reach a final state (Bellman–Ford in
/// (min, +) restricted to those states).
fn negative_useful_cycle(c: &Costs) -> bool {
    let reach = |from: &[usize], fwd: bool| -> Vec<bool> {
        let mut seen = vec![false; c.n];
        let mut stack: Vec<usize> = from.to_vec();
        for &q in from {
            seen[q] = true;
        }
        while let Some(q) = stack.pop() {
            for &(s, _, _, _, d) in &c.arcs {
                let (a, b) = if fwd { (s, d) } else { (d, s) };
                if a == q && !seen[b] {
                    seen[b] = true;
                    stack.push(b);
                }
            }
        }
        seen
    };
    let acc = reach(&[0], true);
    let finals: Vec<usize> = (0..c.n).filter(|&q| c.finals[q].is_some()).collect();
    let coacc = reach(&finals, false);
    let useful: Vec<bool> = (0..c.n).map(|q| acc[q] && coacc[q]).collect();
    let mut d = vec![0.0f64; c.n];
    for _ in 0..=c.n {
        let mut changed = false;
        for &(s, _, _, v, t) in &c.arcs {
            if useful[s] && useful[t] && d[s] + v < d[t] {
                d[t] = d[s] + v;
                changed = true;
            }
        }
        if !changed {
            return false;
        }
    }
    true
}

/// The best weight of the walks of `c` whose arcs read exactly the label
/// pairs of `labels`, ending at a final state.
fn best_with_labels(c: &Costs, k: Sel, labels: &[(u32, u32)]) -> Option<f64> {
    let mut cur: Vec<Option<f64>> = vec![None; c.n];
    cur[0] = Some(k.one);
    for &(i, o) in labels {
        let mut next: Vec<Option<f64>> = vec![None; c.n];
        for &(s, ai, ao, v, d) in &c.arcs {
            if (ai, ao) == (i, o) {
                if let Some(x) = cur[s] {
                    next[d] = pick(k, next[d], (k.times)(x, v));
                }
            }
        }
        cur = next;
    }
    let mut best = None;
    for q in 0..c.n {
        if let (Some(x), Some(f)) = (cur[q], c.finals[q]) {
            best = pick(k, best, (k.times)(x, f));
        }
    }
    best
}

/// Reads a linear result machine (one path) into its label pairs and its
/// path weight.
fn linear_path<W>(f: &VectorFst<W>, k: Sel) -> Option<(Vec<(u32, u32)>, f64)>
where
    W: Semiring,
    W::Value: Copy + Into<f64>,
{
    let mut q = f.start()?;
    let mut labels = Vec::new();
    let mut total = k.one;
    loop {
        let arcs: Vec<_> = f.arcs(q).collect();
        match arcs.as_slice() {
            [] => {
                return Some((
                    labels,
                    (k.times)(total, (*f.final_weight(q)?.value()).into()),
                ));
            }
            [a] => {
                assert!(f.final_weight(q).is_none(), "a single best path is linear");
                labels.push((a.ilabel, a.olabel));
                total = (k.times)(total, (*a.weight.value()).into());
                q = a.nextstate;
            }
            _ => panic!("a single best path has one arc per state"),
        }
    }
}

fn signed_costs(spec: &machines::Spec) -> Costs {
    // codes 1..=3 become values -1, 0, 1
    Costs {
        n: spec.num_states,
        finals: spec
            .finals
            .iter()
            .map(|c| c.map(|c| c as f64 - 2.0))
            .collect(),
        arcs: spec
            .arcs
            .iter()
            .map(|&(s, i, o, c, d)| (s, i, o, c as f64 - 2.0, d))
            .collect(),
    }
}

fn build_costs<W>(c: &Costs) -> VectorFst<W>
where
    W: Semiring,
    W::Value: num_traits::FromPrimitive,
{
    let mut f = VectorFst::<W>::new();
    for _ in 0..c.n {
        f.add_state();
    }
    f.set_start(0);
    for (q, v) in c.finals.iter().enumerate() {
        if let Some(v) = v {
            f.set_final(
                q as u32,
                W::new(num_traits::FromPrimitive::from_f64(*v).unwrap()),
            );
        }
    }
    for &(s, i, o, v, d) in &c.arcs {
        f.add_arc(
            s as u32,
            Arc::new(
                i,
                o,
                W::new(num_traits::FromPrimitive::from_f64(v).unwrap()),
                d as u32,
            ),
        );
    }
    f
}

fn check_single_best<W>(
    c: &Costs,
    k: Sel,
    improving_cycle: bool,
) -> std::result::Result<(), TestCaseError>
where
    W: NaturallyOrderedSemiring,
    W::Value: num_traits::FromPrimitive + Copy + Into<f64>,
{
    let f = build_costs::<W>(c);
    let got = shortest_path::<W, _, VectorFst<W>>(&f, ShortestPathConfig::default());
    if improving_cycle {
        match got {
            Err(Error::Precondition { algorithm, .. }) => {
                prop_assert_eq!(algorithm, "shortest_path");
            }
            other => {
                return Err(TestCaseError::fail(format!(
                    "an improving cycle must be refused, got {other:?}"
                )));
            }
        }
        return Ok(());
    }
    let got = got.map_err(|e| TestCaseError::fail(e.to_string()))?;
    // without an improving cycle on a useful state some best walk is simple,
    // so walks of at most n - 1 arcs contain one; 2n + 2 checks that nothing
    // longer is better.
    let expected = best_bounded(c, k, c.n.saturating_sub(1));
    prop_assert_eq!(expected, best_bounded(c, k, 2 * c.n + 2));
    match expected {
        None => prop_assert_eq!(got.num_states(), 0, "no accepting path: {:?}", got),
        Some(best) => {
            let (labels, total) = linear_path(&got, k)
                .ok_or_else(|| TestCaseError::fail(format!("no path in {got:?}")))?;
            prop_assert_eq!(total, best, "weight of the path found");
            prop_assert_eq!(
                best_with_labels(c, k, &labels),
                Some(best),
                "the path found is a best walk of the input"
            );
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn single_best_path_with_negative_weights_matches_enumeration(
        spec in machines::cyclic_spec(GenParams { max_states: 5, max_arcs: 8, max_label: 3, epsilon_percent: 20 })
    ) {
        let c = signed_costs(&spec);
        check_single_best::<TropicalWeight>(&c, MIN_PLUS, negative_useful_cycle(&c))?;
        check_single_best::<Tropical64Weight>(&c, MIN_PLUS, negative_useful_cycle(&c))?;
        // the bottleneck semiring has no improving cycle: min is idempotent.
        check_single_best::<MaxWeight>(&c, MAX_MIN, false)?;
        check_single_best::<Max64Weight>(&c, MAX_MIN, false)?;
    }
}

#[test]
fn single_best_path_takes_a_negative_arc_after_a_cycle() {
    // 0 -1/1-> 1, 0 -2/2-> 2, 2 -3/-5-> 1, 1 -4/4-> 0; 1 final 0. The
    // cycles 0 1 0 (cost 5) and 0 2 1 0 (cost 1) do not improve. Paths to
    // 1: "1" (1) and "2 3" (-3). Dijkstra settles 1 at cost 1 before it
    // pops 2 and never revisits it.
    let c = Costs {
        n: 3,
        finals: vec![None, Some(0.0), None],
        arcs: vec![
            (0, 1, 1, 1.0, 1),
            (0, 2, 2, 2.0, 2),
            (2, 3, 3, -5.0, 1),
            (1, 4, 4, 4.0, 0),
        ],
    };
    let f = build_costs::<TropicalWeight>(&c);
    let p: VectorFst<TropicalWeight> = shortest_path(&f, ShortestPathConfig::default()).unwrap();
    assert_eq!(
        linear_path(&p, MIN_PLUS),
        Some((vec![(2, 2), (3, 3)], -3.0))
    );
}

#[test]
fn single_best_path_refuses_an_improving_cycle() {
    // 0 -1/1-> 1 -2/-2-> 0, 1 final: the cycle 0 1 0 costs -1.
    let c = Costs {
        n: 2,
        finals: vec![None, Some(0.0)],
        arcs: vec![(0, 1, 1, 1.0, 1), (1, 2, 2, -2.0, 0)],
    };
    let f = build_costs::<TropicalWeight>(&c);
    let r = shortest_path::<_, _, VectorFst<TropicalWeight>>(&f, ShortestPathConfig::default());
    assert!(
        matches!(
            r,
            Err(Error::Precondition {
                algorithm: "shortest_path",
                ..
            })
        ),
        "{r:?}"
    );
}

#[test]
fn single_best_path_ignores_an_improving_cycle_off_every_accepting_path() {
    // 0 -1/1-> 1 (final 0); 0 -2/0-> 2 -3/-1-> 2: the negative loop at 2
    // cannot reach a final state, so the best path is "1" with cost 1.
    let c = Costs {
        n: 3,
        finals: vec![None, Some(0.0), None],
        arcs: vec![(0, 1, 1, 1.0, 1), (0, 2, 2, 0.0, 2), (2, 3, 3, -1.0, 2)],
    };
    let f = build_costs::<TropicalWeight>(&c);
    let p: VectorFst<TropicalWeight> = shortest_path(&f, ShortestPathConfig::default()).unwrap();
    assert_eq!(linear_path(&p, MIN_PLUS), Some((vec![(1, 1)], 1.0)));
}

/// `most_probable_path` ranks paths by costs in 64 bits: two arcs whose
/// probabilities differ in the tenth significant digit (`-ln p` equal in
/// `f32`, distinct in `f64`) are ordered by probability whichever is added
/// first, and the 2-best list holds both in that order.
#[test]
fn most_probable_path_ranks_in_64_bits() {
    let (lo, hi): (f64, f64) = (0.3, 0.3 * (1.0 + 1e-9));
    assert_eq!(-lo.ln() as f32, -hi.ln() as f32);
    for order in [[lo, hi], [hi, lo]] {
        let mut f = VectorFst::<ProbabilityWeight>::new();
        let (s, t) = (f.add_state(), f.add_state());
        f.set_start(s);
        f.set_final(t, ProbabilityWeight::one());
        for (k, p) in order.iter().enumerate() {
            f.add_arc(
                s,
                Arc::new(k as u32 + 1, k as u32 + 1, ProbabilityWeight::new(*p), t),
            );
        }
        let best: VectorFst<ProbabilityWeight> =
            most_probable_path(&f, ShortestPathConfig::default()).unwrap();
        let arcs: Vec<_> = best.arcs(best.start().unwrap()).collect();
        assert_eq!(arcs.len(), 1);
        assert_eq!(*arcs[0].weight.value(), hi, "{order:?}");
        let two: VectorFst<ProbabilityWeight> = most_probable_path(
            &f,
            ShortestPathConfig {
                nshortest: 2,
                unique: false,
                ..ShortestPathConfig::default()
            },
        )
        .unwrap();
        let masses: Vec<f64> = mass_paths(&two).into_iter().map(|(_, m)| m).collect();
        assert_eq!(masses.len(), 2);
        assert!(masses.contains(&hi) && masses.contains(&lo));
    }
}

/// A chain of 200,000 states: the single-best search orders the states by
/// a depth-first search, which once recursed per state and exhausted the
/// stack of a test thread (2 MiB) on a chain this long; it keeps an
/// explicit stack now.
#[test]
fn the_best_path_of_a_long_chain_is_found() {
    let n = 200_000;
    let mut f = VectorFst::<TropicalWeight>::new();
    for _ in 0..n {
        f.add_state();
    }
    f.set_start(0);
    for q in 0..n - 1 {
        f.add_arc(
            q as StateId,
            Arc::new(1, 1, TropicalWeight::new(1.0), q as StateId + 1),
        );
    }
    f.set_final((n - 1) as StateId, TropicalWeight::one());
    let p: VectorFst<TropicalWeight> = shortest_path_single(&f).unwrap();
    assert_eq!(p.num_states(), n);
    let d = shortest_distance(&p).unwrap();
    assert_eq!(d[n - 1], TropicalWeight::new((n - 1) as f32));
}
