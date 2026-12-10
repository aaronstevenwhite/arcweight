//! The n best strings against enumeration.

use crate::machines::{self, Bridge, GenParams, Spec, acyclic_spec, cyclic_spec};
use crate::oracle::{MinPlus, OSemiring, Real};
use arcweight::algorithms::structure::components;
use arcweight::algorithms::{
    NBestOptions, ProjectTape, ShortestDistanceOptions, n_best_strings, project, remove_epsilons,
    shortest_distance_with,
};
use arcweight::prelude::*;
use proptest::prelude::*;
use std::collections::BTreeMap;

type TestResult = std::result::Result<(), String>;

/// An oracle value's rank key: smaller is better.
trait Key: OSemiring {
    fn key(&self) -> f64;
}

impl Key for Real {
    fn key(&self) -> f64 {
        -self.0
    }
}

impl Key for MinPlus {
    fn key(&self) -> f64 {
        self.0
    }
}

/// Checks a ranked list against every string's weight: the list holds
/// distinct strings with their weights, in rank order, as many as asked for
/// (or all), and no string left out is better than the last one returned.
fn check_ranked<O: Key>(
    got: &[(Vec<u32>, O)],
    all: &BTreeMap<Vec<u32>, O>,
    n: usize,
) -> TestResult {
    let tol = |a: f64| 1e-9 * a.abs().max(1.0);
    if got.len() != n.min(all.len()) {
        return Err(format!(
            "{} strings for n = {n} of {}",
            got.len(),
            all.len()
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    for (i, (x, w)) in got.iter().enumerate() {
        if !seen.insert(x.clone()) {
            return Err(format!("{x:?} returned twice"));
        }
        let Some(want) = all.get(x) else {
            return Err(format!("{x:?} has no weight"));
        };
        if !want.close(w) {
            return Err(format!("{x:?}: weight {w:?}, want {want:?}"));
        }
        if i > 0 && got[i - 1].1.key() > w.key() + tol(w.key()) {
            return Err(format!("{x:?} at {i} is better than its predecessor"));
        }
    }
    if let Some((_, last)) = got.last() {
        for (x, w) in all {
            if !seen.contains(x) && w.key() + tol(w.key()) < last.key() {
                return Err(format!("{x:?} ({w:?}) left out, better than {last:?}"));
            }
        }
    }
    Ok(())
}

fn ranked<W: Bridge + RankedSemiring + DivisibleSemiring + std::hash::Hash + Eq + Ord>(
    fst: &VectorFst<W>,
    n: usize,
    tape: ProjectTape,
) -> std::result::Result<Vec<(Vec<u32>, W::O)>, String> {
    let options = NBestOptions {
        n,
        tape,
        ..NBestOptions::default()
    };
    Ok(n_best_strings(fst, &options)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|(x, w)| (x, w.to_oracle()))
        .collect())
}

/// Every string of one tape of an acyclic spec with its weight, by
/// enumerating the spec's paths.
fn tape_weights<W: Bridge>(spec: &Spec, tape: ProjectTape) -> BTreeMap<Vec<u32>, W::O> {
    let mut out: BTreeMap<Vec<u32>, W::O> = BTreeMap::new();
    for ((i, o), w) in machines::spec_relation::<W>(spec) {
        let x = if tape == ProjectTape::Input { i } else { o };
        let e = out.entry(x).or_insert_with(W::O::zero);
        *e = e.plus(&w);
    }
    out.retain(|_, w| !w.is_zero());
    out
}

fn check_acyclic<W>(spec: &Spec) -> TestResult
where
    W: Bridge + RankedSemiring + DivisibleSemiring + std::hash::Hash + Eq + Ord,
    W::O: Key,
{
    let fst = machines::build::<W>(spec);
    for tape in [ProjectTape::Input, ProjectTape::Output] {
        let all = tape_weights::<W>(spec, tape);
        for n in [1, 2, 3, 7, 50] {
            let got = ranked(&fst, n, tape)?;
            check_ranked(&got, &all, n).map_err(|e| format!("{tape:?}, n = {n}: {e}"))?;
        }
    }
    Ok(())
}

/// A cyclic machine whose total weight is finite: the arcs inside a
/// strongly connected component all weigh `cycle`, and other arcs and final
/// weights keep the spec's codes.
fn cyclic_machine<W: Bridge>(spec: &Spec, cycle: W) -> VectorFst<W> {
    let mut f = machines::build::<W>(spec);
    let c = components(&f);
    for q in 0..f.num_states() as StateId {
        let arcs: Vec<_> = f
            .arcs(q)
            .map(|a| {
                let w = if c.component[q as usize] == c.component[a.nextstate as usize] {
                    cycle.clone()
                } else {
                    a.weight.clone()
                };
                Arc::new(a.ilabel, a.olabel, w, a.nextstate)
            })
            .collect();
        f.delete_arcs(q);
        for a in arcs {
            f.add_arc(q, a);
        }
    }
    f
}

/// Checks the n best strings of a cyclic machine against an enumeration of
/// its determinized tape. The determinization is enumerated without
/// normalization, prefix by prefix (each prefix of the epsilon-free tape
/// automaton with the weights of every state it reaches), up to a length
/// `l` grown until the sum of the weights of all longer strings is worse
/// than the `n`-th string returned, so that no longer string can be among
/// the best. (A full determinization need not terminate here: epsilon
/// removal can break the twins property the machine had.)
fn check_cyclic<W>(fst: &VectorFst<W>, n: usize) -> TestResult
where
    W: Bridge + RankedSemiring + DivisibleSemiring + std::hash::Hash + Eq + Ord,
    W::O: Key,
{
    let e = |e: Error| e.to_string();
    let got = ranked(fst, n, ProjectTape::Input)?;
    let longest_returned = got.iter().map(|(word, _)| word.len()).max().unwrap_or(0);
    let p: VectorFst<W> = project(fst, ProjectTape::Input).map_err(e)?;
    let a: VectorFst<W> = remove_epsilons(&p).map_err(e)?;
    let Some(start) = a.start() else {
        return if got.is_empty() {
            Ok(())
        } else {
            Err("strings from no start".into())
        };
    };
    let exact = NBestOptions::default().distance;
    let reverse = shortest_distance_with(
        &a,
        &ShortestDistanceOptions {
            direction: arcweight::algorithms::distance::Direction::Reverse,
            ..exact
        },
    )
    .map_err(e)?;
    // layer k: the prefixes of length k, each with the weight of every
    // state it reaches
    let mut layer: Vec<(Vec<u32>, BTreeMap<StateId, W>)> =
        vec![(Vec::new(), BTreeMap::from([(start, W::one())]))];
    let mut all: BTreeMap<Vec<u32>, W::O> = BTreeMap::new();
    for length in 0..60 {
        for (x, reach) in &layer {
            let mut v = W::zero();
            for (q, w) in reach {
                if let Some(f) = a.final_weight(*q) {
                    v.plus_assign(&w.times(f));
                }
            }
            if !Semiring::is_zero(&v) {
                all.insert(x.clone(), v.to_oracle());
            }
        }
        let mut next: BTreeMap<Vec<u32>, BTreeMap<StateId, W>> = BTreeMap::new();
        for (x, reach) in &layer {
            for (q, w) in reach {
                for arc in a.arcs(*q) {
                    let mut y = x.clone();
                    y.push(arc.ilabel);
                    let e = next
                        .entry(y)
                        .or_default()
                        .entry(arc.nextstate)
                        .or_insert_with(W::zero);
                    e.plus_assign(&w.times(&arc.weight));
                }
            }
        }
        layer = next.into_iter().collect();
        // the sum of every string longer than the enumerated ones
        let mut rest = W::zero();
        for (_, reach) in &layer {
            for (q, w) in reach {
                rest.plus_assign(&w.times(&reverse[*q as usize]));
            }
        }
        // The bound certifies the rank after we have enumerated every length
        // the search reported. Independent sums of a tied weight can round
        // to either side of a strict comparison.
        let exhausted = Semiring::is_zero(&rest);
        let bounded = match got.last() {
            Some((_, last)) if got.len() == n && length >= longest_returned => {
                exhausted || rest.to_oracle().key() > last.key()
            }
            _ => exhausted,
        };
        if bounded {
            return check_ranked(&got, &all, n);
        }
        if layer.len() > 100_000 {
            break;
        }
    }
    Err(format!("enumeration did not certify the {n} best strings"))
}

fn cyclic_params() -> GenParams {
    GenParams {
        epsilon_percent: 20,
        ..GenParams::default()
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    /// Acyclic machines, both tapes, against every string of the
    /// enumerated relation: tropical (best path) and log (total mass).
    #[test]
    fn n_best_strings_of_acyclic_machines_match_enumeration(
        spec in acyclic_spec(GenParams::default()),
    ) {
        check_acyclic::<TropicalWeight>(&spec).map_err(TestCaseError::fail)?;
        check_acyclic::<LogWeight>(&spec).map_err(TestCaseError::fail)?;
    }

    /// Cyclic machines (with epsilons) against the enumerated determinized
    /// machine up to the length the `n`-th string needs.
    #[test]
    fn n_best_strings_of_cyclic_machines_match_enumeration(
        spec in cyclic_spec(cyclic_params()),
        n in 1usize..12,
    ) {
        let t = cyclic_machine::<TropicalWeight>(&spec, TropicalWeight::new(1.0));
        check_cyclic(&t, n).map_err(TestCaseError::fail)?;
        let l = cyclic_machine::<LogWeight>(&spec, LogWeight::new(-(0.02f64.ln())));
        check_cyclic(&l, n).map_err(TestCaseError::fail)?;
    }
}

#[test]
fn suffix_bound_waits_for_reported_words() {
    let spec = Spec::new(
        5,
        &[(2, 1), (4, 2)],
        &[(3, 1, 0, 1, 2), (0, 2, 0, 2, 3), (0, 2, 0, 1, 4)],
    );
    check_cyclic(&machines::build::<LogWeight>(&spec), 2).unwrap();
}

fn line<W: Semiring>(paths: &[(&[u32], W)]) -> VectorFst<W> {
    let mut f = VectorFst::new();
    let s = f.add_state();
    f.set_start(s);
    for (x, w) in paths {
        let mut q = s;
        for (i, &l) in x.iter().enumerate() {
            let n = f.add_state();
            let aw = if i == 0 { w.clone() } else { W::one() };
            f.add_arc(q, Arc::new(l, l, aw, n));
            q = n;
        }
        f.set_final(q, W::one());
    }
    f
}

/// The string `1 2` has two paths of mass 0.3 and the string `3` one path of
/// mass 0.4: by total mass `1 2` (0.6) comes first, by best path `3`.
#[test]
fn total_mass_and_best_path_rank_differently() {
    let m = |p: f64| -p.ln();
    let paths_log: [(&[u32], LogWeight); 3] = [
        (&[1, 2], LogWeight::new(m(0.3))),
        (&[1, 2], LogWeight::new(m(0.3))),
        (&[3], LogWeight::new(m(0.4))),
    ];
    let log = n_best_strings(
        &line(&paths_log),
        &NBestOptions {
            n: 2,
            ..NBestOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        log.iter().map(|(x, _)| x.clone()).collect::<Vec<_>>(),
        vec![vec![1, 2], vec![3]]
    );
    assert!((log[0].1.to_oracle().0 - 0.6).abs() < 1e-12);
    let paths_tropical: [(&[u32], TropicalWeight); 3] = [
        (&[1, 2], TropicalWeight::new(m(0.3) as f32)),
        (&[1, 2], TropicalWeight::new(m(0.3) as f32)),
        (&[3], TropicalWeight::new(m(0.4) as f32)),
    ];
    let tropical = n_best_strings(
        &line(&paths_tropical),
        &NBestOptions {
            n: 2,
            ..NBestOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        tropical.iter().map(|(x, _)| x.clone()).collect::<Vec<_>>(),
        vec![vec![3], vec![1, 2]]
    );
    let probability: [(&[u32], ProbabilityWeight); 3] = [
        (&[1, 2], ProbabilityWeight::new(0.3)),
        (&[1, 2], ProbabilityWeight::new(0.3)),
        (&[3], ProbabilityWeight::new(0.4)),
    ];
    let p = n_best_strings(
        &line(&probability),
        &NBestOptions {
            n: 2,
            ..NBestOptions::default()
        },
    )
    .unwrap();
    assert_eq!(p[0].0, vec![1, 2]);
    assert!((p[0].1.value() - 0.6).abs() < 1e-12);
}

/// The insertion-loop case of a channel model: a word read with any number
/// of inserted symbols, each insertion with probability 0.1, on the output
/// tape. The best outputs are the word itself, then each single insertion.
#[test]
fn n_best_outputs_of_an_insertion_loop() {
    let m = |p: f64| LogWeight::new(-p.ln());
    let mut t = VectorFst::<LogWeight>::new();
    let q: Vec<_> = (0..3).map(|_| t.add_state()).collect();
    t.set_start(q[0]);
    t.set_final(q[2], m(0.9));
    t.add_arc(q[0], Arc::new(1, 1, LogWeight::one(), q[1]));
    t.add_arc(q[1], Arc::new(2, 2, LogWeight::one(), q[2]));
    for s in [q[0], q[1], q[2]] {
        t.add_arc(s, Arc::new(0, 7, m(0.1), s));
    }
    let best = n_best_strings(
        &t,
        &NBestOptions {
            n: 4,
            tape: ProjectTape::Output,
            ..NBestOptions::default()
        },
    )
    .unwrap();
    assert_eq!(best[0].0, vec![1, 2]);
    assert!((best[0].1.to_oracle().0 - 0.9).abs() < 1e-12);
    let singles: std::collections::BTreeSet<Vec<u32>> =
        best[1..].iter().map(|(x, _)| x.clone()).collect();
    assert_eq!(
        singles,
        [vec![7, 1, 2], vec![1, 7, 2], vec![1, 2, 7]]
            .into_iter()
            .collect()
    );
    for (_, w) in &best[1..] {
        assert!((w.to_oracle().0 - 0.09).abs() < 1e-12);
    }
    // the input tape has one string
    let input = n_best_strings(
        &t,
        &NBestOptions {
            n: 4,
            ..NBestOptions::default()
        },
    )
    .unwrap();
    assert_eq!(input.len(), 1);
    assert_eq!(input[0].0, vec![1, 2]);
}

#[test]
fn n_best_strings_refuse_what_has_no_answer() {
    // a cycle that improves without bound
    let mut t = VectorFst::<TropicalWeight>::new();
    let s = t.add_state();
    t.set_start(s);
    t.set_final(s, TropicalWeight::one());
    t.add_arc(s, Arc::new(1, 1, TropicalWeight::new(-1.0), s));
    let r = n_best_strings(&t, &NBestOptions::default());
    assert!(matches!(r, Err(Error::Precondition { .. })), "{r:?}");
    // a cycle whose mass diverges
    let mut l = VectorFst::<LogWeight>::new();
    let s = l.add_state();
    l.set_start(s);
    l.set_final(s, LogWeight::one());
    l.add_arc(s, Arc::new(1, 1, LogWeight::one(), s));
    l.add_arc(s, Arc::new(2, 2, LogWeight::one(), s));
    let r = n_best_strings(&l, &NBestOptions::default());
    assert!(r.is_err(), "{r:?}");
    // the work budget
    let mut l = VectorFst::<LogWeight>::new();
    let s = l.add_state();
    l.set_start(s);
    l.set_final(s, LogWeight::new(-(0.5f64.ln())));
    for x in 1..=4 {
        l.add_arc(s, Arc::new(x, x, LogWeight::new(-(0.12f64.ln())), s));
    }
    let r = n_best_strings(
        &l,
        &NBestOptions {
            n: 50,
            max_work: Some(10),
            ..NBestOptions::default()
        },
    );
    assert!(
        matches!(r, Err(Error::WorkBudgetExceeded { limit: 10, .. })),
        "{r:?}"
    );
    // n = 0 and the empty machine
    assert!(
        n_best_strings(
            &l,
            &NBestOptions {
                n: 0,
                ..NBestOptions::default()
            }
        )
        .unwrap()
        .is_empty()
    );
    let empty = VectorFst::<LogWeight>::new();
    assert!(
        n_best_strings(&empty, &NBestOptions::default())
            .unwrap()
            .is_empty()
    );
}

/// An epsilon cycle: `1` followed by any number of epsilons of mass 0.5,
/// then `2`. The epsilons multiply the string's mass by 2.
#[test]
fn n_best_strings_close_epsilon_cycles() {
    let half = LogWeight::new(2f64.ln());
    let mut t = VectorFst::<LogWeight>::new();
    let q: Vec<_> = (0..3).map(|_| t.add_state()).collect();
    t.set_start(q[0]);
    t.set_final(q[2], LogWeight::one());
    t.add_arc(q[0], Arc::new(1, 1, half, q[1]));
    t.add_arc(q[1], Arc::new(0, 0, half, q[1]));
    t.add_arc(q[1], Arc::new(2, 2, LogWeight::one(), q[2]));
    let best = n_best_strings(
        &t,
        &NBestOptions {
            n: 3,
            ..NBestOptions::default()
        },
    )
    .unwrap();
    assert_eq!(best.len(), 1);
    assert_eq!(best[0].0, vec![1, 2]);
    assert!((best[0].1.to_oracle().0 - 1.0).abs() < 1e-12);
}

proptest! {
    /// The laws of the ranking order: a sum is at least as good as each
    /// summand, and zero is the worst weight.
    #[test]
    fn ranking_orders_make_sums_extensive(a in 0.0f64..30.0, b in 0.0f64..30.0) {
        use std::cmp::Ordering::Greater;
        let (x, y) = (LogWeight::new(a), LogWeight::new(b));
        prop_assert!(x.plus(&y).rank_cmp(&x) != Greater && x.plus(&y).rank_cmp(&y) != Greater);
        prop_assert!(LogWeight::zero().rank_cmp(&x) == Greater);
        let (x, y) = (TropicalWeight::new(a as f32), TropicalWeight::new(b as f32));
        prop_assert!(x.plus(&y).rank_cmp(&x) != Greater && x.plus(&y).rank_cmp(&y) != Greater);
        prop_assert!(TropicalWeight::zero().rank_cmp(&x) == Greater);
        let (x, y) = (ProbabilityWeight::new(a / 30.0), ProbabilityWeight::new(b / 30.0));
        prop_assert!(x.plus(&y).rank_cmp(&x) != Greater && x.plus(&y).rank_cmp(&y) != Greater);
        if a > 0.0 {
            prop_assert!(ProbabilityWeight::zero().rank_cmp(&x) == Greater);
        }
    }
}
