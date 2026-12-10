//! Every `*_parallel` function in `algorithms::parallel` against its
//! sequential counterpart and against the enumeration oracle.
//!
//! The parallel forms are equal to their sequential definitions: same
//! relation (by enumeration), and for the deterministic constructions the
//! same machine for any thread count.

use crate::machines::{self, Bridge, GenParams, acyclic_spec, cyclic_spec};
use crate::oracle::{self, OSemiring, Relation, diff_relations};
use arcweight::algorithms::parallel::{
    collect_arcs_parallel, determinize_parallel, map_weights_parallel, minimize_parallel,
    parallel_state_map,
};
use arcweight::prelude::*;
use proptest::prelude::*;

fn rel<W: Bridge, F: Fst<W>>(f: &F) -> std::result::Result<Relation<W::O>, String> {
    let m = machines::to_oracle::<W, F>(f);
    if m.is_cyclic() {
        return Err("result is cyclic".into());
    }
    Ok(oracle::relation(&m, m.num_states.max(1)))
}

fn same<O: OSemiring>(
    what: &str,
    e: &Relation<O>,
    a: &Relation<O>,
) -> std::result::Result<(), TestCaseError> {
    match diff_relations(e, a) {
        None => Ok(()),
        Some(d) => Err(TestCaseError::fail(format!("{what}: {d}"))),
    }
}

fn is_deterministic_on_pairs<W: Semiring, F: Fst<W>>(f: &F) -> bool {
    f.states().all(|s| {
        let mut seen = std::collections::HashSet::new();
        f.arcs(s).all(|a| seen.insert((a.ilabel, a.olabel)))
    })
}

#[test]
fn determinize_parallel_keeps_output_labels() {
    // a transducer with one path 1:2 (weight 0) into a final state; its
    // relation is {([1], [2]): 0}, and determinization must keep it.
    let mut f = VectorFst::<TropicalWeight>::new();
    f.add_state();
    f.add_state();
    f.set_start(0);
    f.set_final(1, TropicalWeight::one());
    f.add_arc(0, Arc::new(1, 2, TropicalWeight::one(), 1));
    let p: VectorFst<TropicalWeight> = determinize_parallel(&f).unwrap();
    let expected = rel::<TropicalWeight, _>(&f).unwrap();
    assert_eq!(rel::<TropicalWeight, _>(&p).unwrap(), expected, "{p:?}");
}

fn check_determinize<W>(spec: &machines::Spec) -> std::result::Result<(), TestCaseError>
where
    W: Bridge + DivisibleSemiring + std::hash::Hash + Eq + Ord + Send + Sync,
{
    let f = machines::build::<W>(spec);
    let expected = rel::<W, _>(&f).map_err(TestCaseError::fail)?;
    let s: VectorFst<W> = determinize(&f).map_err(|e| TestCaseError::fail(e.to_string()))?;
    let p: VectorFst<W> =
        determinize_parallel(&f).map_err(|e| TestCaseError::fail(e.to_string()))?;
    same(
        "determinize",
        &expected,
        &rel::<W, _>(&s).map_err(TestCaseError::fail)?,
    )?;
    same(
        "determinize_parallel",
        &expected,
        &rel::<W, _>(&p).map_err(TestCaseError::fail)?,
    )?;
    prop_assert!(is_deterministic_on_pairs(&p), "not deterministic: {p:?}");
    // the subsets reached do not depend on the order of expansion, and the
    // states are numbered as the sequential construction numbers them
    prop_assert_eq!(p.num_states(), s.num_states());
    prop_assert_eq!(p.num_arcs_total(), s.num_arcs_total());
    if let Some(d) = first_difference(&s, &p) {
        return Err(TestCaseError::fail(format!(
            "determinize_parallel differs: {d}"
        )));
    }
    // the result is the same machine for every run (state numbering is
    // fixed, not decided by thread timing)
    let q: VectorFst<W> = determinize_parallel(&f).unwrap();
    prop_assert_eq!(format!("{p:?}"), format!("{q:?}"));
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn determinize_parallel_equals_determinize_on_transducers(
        spec in acyclic_spec(GenParams::default())
    ) {
        check_determinize::<TropicalWeight>(&spec)?;
        check_determinize::<LogWeight>(&spec)?;
        check_determinize::<ProbabilityWeight>(&spec)?;
    }

    #[test]
    fn map_weights_parallel_maps_every_weight(spec in cyclic_spec(GenParams::default())) {
        // the definition: same states, start, labels and targets, with every
        // arc and final weight replaced by its image.
        let f = machines::build::<ProbabilityWeight>(&spec);
        let g = |w: &ProbabilityWeight| ProbabilityWeight::new(*w.value() * 3.0 + 1.0);
        let m: VectorFst<ProbabilityWeight> = map_weights_parallel(&f, g).unwrap();
        prop_assert_eq!(m.num_states(), f.num_states());
        prop_assert_eq!(m.start(), f.start());
        for s in f.states() {
            prop_assert_eq!(m.final_weight(s).cloned(), f.final_weight(s).map(g));
            let want: Vec<_> = f.arcs(s).map(|a| Arc::new(a.ilabel, a.olabel, g(&a.weight), a.nextstate)).collect();
            let got: Vec<_> = m.arcs(s).collect();
            prop_assert_eq!(got, want);
        }
    }

    #[test]
    fn state_map_and_arc_collection_follow_state_order(spec in cyclic_spec(GenParams::default())) {
        let f = machines::build::<TropicalWeight>(&spec);
        let degrees = parallel_state_map(&f, |s, f: &VectorFst<TropicalWeight>| (s, f.num_arcs(s)));
        let want: Vec<_> = f.states().map(|s| (s, f.num_arcs(s))).collect();
        prop_assert_eq!(degrees, want);
        let arcs = collect_arcs_parallel(&f);
        let want: Vec<_> = f.states().map(|s| (s, f.arcs(s).collect::<Vec<_>>())).collect();
        prop_assert_eq!(arcs, want);
    }
}

mod relax {
    use super::*;
    use arcweight::algorithms::parallel::parallel_relax_arcs;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn parallel_relax_arcs_is_one_relaxation_step(
            spec in cyclic_spec(GenParams::default()),
            d in prop::collection::vec(0u8..4, 5)
        ) {
            // definition: d'[t] = d[t] + sum over arcs s -> t of d[s] * w, in
            // the counting semiring (exact, so the order of sums is immaterial).
            let f = machines::build::<IntegerWeight>(&spec);
            let n = f.num_states();
            let dist: Vec<IntegerWeight> = (0..n).map(|q| IntegerWeight::new(d[q % d.len()] as i64)).collect();
            let arcs = collect_arcs_parallel(&f);
            let got = parallel_relax_arcs(&dist, &arcs);
            let mut want = dist.clone();
            for s in f.states() {
                for a in f.arcs(s) {
                    let c = dist[s as usize].times(&a.weight);
                    want[a.nextstate as usize] = want[a.nextstate as usize].plus(&c);
                }
            }
            prop_assert_eq!(got, want);
        }
    }
}

/// Returns where two machines first differ: start, final weights, or arcs
/// (labels, weights, targets), compared exactly and in order.
fn first_difference<W: Semiring>(a: &VectorFst<W>, b: &VectorFst<W>) -> Option<String> {
    if a.num_states() != b.num_states() || a.start() != b.start() {
        return Some(format!(
            "{} states from {:?} vs {} from {:?}",
            a.num_states(),
            a.start(),
            b.num_states(),
            b.start()
        ));
    }
    for q in a.states() {
        if a.final_weight(q) != b.final_weight(q) {
            return Some(format!("state {q}: final weights differ"));
        }
        let (x, y): (Vec<_>, Vec<_>) = (a.arcs(q).collect(), b.arcs(q).collect());
        if x != y {
            return Some(format!("state {q}: arcs {x:?} vs {y:?}"));
        }
    }
    None
}

fn check_minimize_with<W>(spec: &machines::Spec) -> std::result::Result<(), TestCaseError>
where
    W: Bridge
        + DivisibleSemiring
        + std::hash::Hash
        + Eq
        + Ord
        + arcweight::semiring::Reversible<Reverse = W>
        + Send
        + Sync,
{
    use arcweight::algorithms::{MinimizeOptions, minimize_with};
    let f = machines::build::<W>(spec);
    let sequential: VectorFst<W> = minimize(&f).map_err(|e| TestCaseError::fail(e.to_string()))?;
    let parallel: VectorFst<W> = minimize_with(&f, &MinimizeOptions { parallel: true })
        .map_err(|e| TestCaseError::fail(e.to_string()))?;
    if let Some(d) = first_difference(&sequential, &parallel) {
        return Err(TestCaseError::fail(format!(
            "parallel minimize differs: {d}"
        )));
    }
    let off: VectorFst<W> = minimize_with(&f, &MinimizeOptions::default())
        .map_err(|e| TestCaseError::fail(e.to_string()))?;
    if let Some(d) = first_difference(&sequential, &off) {
        return Err(TestCaseError::fail(format!(
            "minimize_with without parallel differs: {d}"
        )));
    }
    same(
        "minimize",
        &rel::<W, _>(&f).map_err(TestCaseError::fail)?,
        &rel::<W, _>(&parallel).map_err(TestCaseError::fail)?,
    )
}

/// Whether every two states of the deterministic Boolean machine `m` are
/// told apart by some string: the pairs that one string leads to a final
/// and a non-final state (a missing arc leads to a dead state), closed
/// backward under the arcs, are all the pairs.
fn all_states_distinguishable(m: &VectorFst<BooleanWeight>) -> bool {
    let n = m.num_states();
    let dead = n;
    let next = |q: usize, l: u32| -> usize {
        if q == dead {
            return dead;
        }
        m.arcs(q as StateId)
            .find(|a| a.ilabel == l)
            .map_or(dead, |a| a.nextstate as usize)
    };
    let fin = |q: usize| q != dead && m.final_weight(q as StateId).is_some();
    let labels: std::collections::BTreeSet<u32> = m
        .states()
        .flat_map(|q| m.arcs(q).map(|a| a.ilabel))
        .collect();
    let mut apart = vec![vec![false; n + 1]; n + 1];
    for p in 0..=n {
        for q in 0..=n {
            apart[p][q] = fin(p) != fin(q);
        }
    }
    loop {
        let mut changed = false;
        for p in 0..=n {
            for q in 0..=n {
                if !apart[p][q] && labels.iter().any(|&l| apart[next(p, l)][next(q, l)]) {
                    apart[p][q] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (0..n).all(|p| (0..n).all(|q| p == q || apart[p][q]))
}

/// Minimizes the determinized epsilon-free acceptor of `spec` with Hopcroft's
/// refinement, sequential and parallel, and requires the same weighted
/// relation and no more states than Brzozowski's [`minimize`]: as many on
/// acyclic machines, and at most one fewer on cyclic ones, where the
/// minimal machine re-enters its start state and Brzozowski's construction,
/// which starts its second determinization from a new state, keeps the
/// start state apart. Without `exact` (log weights, whose sums round), only
/// no more states: Brzozowski's construction compares weights exactly and
/// keeps apart states whose weights differ in the last bits, which the
/// quantized comparison merges. With `boolean`, every two states of the
/// result must also be told apart by some string, which certifies it
/// minimal.
fn check_hopcroft_is_minimal<W>(
    spec: &machines::Spec,
    exact: bool,
    boolean: Option<fn(&VectorFst<W>) -> bool>,
) -> std::result::Result<(), TestCaseError>
where
    W: Bridge
        + DivisibleSemiring
        + std::hash::Hash
        + Eq
        + Ord
        + arcweight::semiring::Reversible<Reverse = W>
        + StarSemiring
        + Send
        + Sync,
{
    let e = |e: arcweight::Error| TestCaseError::fail(e.to_string());
    let f = machines::build::<W>(&spec.acceptor());
    // Brzozowski's construction removes epsilons, where the partition
    // refinement reads them as a label: compare on epsilon-free machines
    let f: VectorFst<W> = remove_epsilons(&f).map_err(e)?;
    let d: VectorFst<W> = determinize(&f).map_err(e)?;
    let brzozowski: VectorFst<W> = minimize(&d).map_err(e)?;
    // the strings of up to 6 labels: on deterministic epsilon-free machines
    // these are the paths of up to 6 arcs, also on cyclic ones
    let strings = |m: &VectorFst<W>| oracle::relation(&machines::to_oracle::<W, _>(m), 6);
    let expected = strings(&d);
    for (what, m) in [
        (
            "minimize_hopcroft",
            minimize_hopcroft::<_, _, VectorFst<W>>(&d).map_err(e)?,
        ),
        (
            "minimize_parallel",
            minimize_parallel::<_, _, VectorFst<W>>(&d).map_err(e)?,
        ),
    ] {
        let start_entered = |f: &VectorFst<W>| {
            f.start()
                .is_some_and(|s| f.states().any(|q| f.arcs(q).any(|a| a.nextstate == s)))
        };
        let (h, b) = (m.num_states(), brzozowski.num_states());
        prop_assert!(
            h == b
                || (h + 1 == b && start_entered(&m) && !start_entered(&brzozowski))
                || (!exact && h < b),
            "{}: {:?} against {:?}",
            what,
            m,
            brzozowski
        );
        if exact && !start_entered(&m) {
            prop_assert_eq!(h, b, "{}", what);
        }
        if let Some(distinguishable) = boolean {
            prop_assert!(distinguishable(&m), "{}: not minimal: {:?}", what, m);
        }
        same(what, &expected, &strings(&m))?;
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    /// Hopcroft's minimization has as many states as Brzozowski's on
    /// determinized weighted acceptors, acyclic in the tropical semiring and
    /// acyclic or cyclic in the Boolean semiring (up to the start state
    /// Brzozowski's construction keeps apart), and no more in the log
    /// semiring; every two of its states are told apart in the Boolean
    /// semiring, and it keeps the relation.
    #[test]
    fn hopcroft_minimization_has_as_many_states_as_brzozowski(
        acyclic in acyclic_spec(GenParams { max_states: 7, max_arcs: 14, ..GenParams::default() }),
        cyclic in cyclic_spec(GenParams { max_states: 6, max_arcs: 12, ..GenParams::default() }),
    ) {
        check_hopcroft_is_minimal::<TropicalWeight>(&acyclic, true, None)?;
        check_hopcroft_is_minimal::<LogWeight>(&acyclic, false, None)?;
        let certify = Some(all_states_distinguishable as fn(&VectorFst<BooleanWeight>) -> bool);
        check_hopcroft_is_minimal::<BooleanWeight>(&acyclic, true, certify)?;
        check_hopcroft_is_minimal::<BooleanWeight>(&cyclic, true, certify)?;
    }

    /// The parallel minimization is the sequential one, state for state and
    /// weight for weight, on random weighted acyclic machines (epsilons and
    /// transducers included) in the tropical and log semirings, and keeps
    /// the relation.
    #[test]
    fn parallel_minimize_equals_minimize(spec in acyclic_spec(GenParams { max_states: 7, max_arcs: 14, ..GenParams::default() })) {
        check_minimize_with::<TropicalWeight>(&spec)?;
        check_minimize_with::<LogWeight>(&spec)?;
    }
}

/// A machine large enough that each breadth-first level of the
/// determinizations holds many subsets, without the exponential growth a
/// random machine's reversal can cause: a weighted lexicon of 300 random
/// words of 3 to 8 letters over 6 letters, built as a trie with integer
/// tropical weights on its arcs and final states (so suffixes merge only
/// where their weights agree).
fn wide_machine(seed: u64) -> VectorFst<TropicalWeight> {
    let mut x = seed;
    let mut next = move |n: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) % n
    };
    let mut f = VectorFst::<TropicalWeight>::new();
    let root = f.add_state();
    f.set_start(root);
    let mut children: std::collections::HashMap<(StateId, u32), StateId> =
        std::collections::HashMap::new();
    for _ in 0..300 {
        let len = 3 + next(6);
        let mut q = root;
        for _ in 0..len {
            let l = 1 + next(6) as u32;
            q = match children.get(&(q, l)) {
                Some(&t) => t,
                None => {
                    let t = f.add_state();
                    let w = TropicalWeight::new(next(2) as f32);
                    f.add_arc(q, Arc::new(l, l, w, t));
                    children.insert((q, l), t);
                    t
                }
            };
        }
        f.set_final(q, TropicalWeight::new(next(3) as f32));
    }
    f
}

/// The parallel minimization gives the same machine for 1, 2, 4 and 8
/// threads, and the machine the sequential minimization gives.
#[cfg(feature = "parallel")]
#[test]
fn parallel_minimize_is_the_same_for_every_thread_count() {
    use arcweight::algorithms::{MinimizeOptions, minimize_with};
    for seed in [1u64, 2, 3] {
        let f = wide_machine(seed);
        let sequential: VectorFst<TropicalWeight> = minimize(&f).unwrap();
        assert!(
            sequential.num_states() > 20,
            "seed {seed}: too small to test"
        );
        for threads in [1, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let m: VectorFst<TropicalWeight> = pool
                .install(|| minimize_with(&f, &MinimizeOptions { parallel: true }))
                .unwrap();
            if let Some(d) = first_difference(&sequential, &m) {
                panic!("seed {seed}, {threads} threads: {d}");
            }
        }
    }
}

const MINIMIZE_GOLDEN: &str = include_str!("../golden/openfst_minimize.txt");

/// The parallel minimization against OpenFst: on the 300 tropical acceptors
/// of `tests/golden/openfst_minimize.txt` (integer weights, so every sum is
/// exact), the same number of states and arcs as OpenFst's `determinize`,
/// `minimize`, `connect`, and the same weighted relation. Both are minimal
/// deterministic machines, unique up to where the weights sit along paths.
#[test]
fn parallel_minimize_matches_openfst() {
    use arcweight::algorithms::{MinimizeOptions, minimize_with};
    let mut cases = 0;
    let mut nonempty = 0;
    let mut f = VectorFst::<TropicalWeight>::new();
    let mut theirs = oracle::OMachine::<oracle::MinPlus> {
        num_states: 0,
        start: None,
        finals: Vec::new(),
        arcs: Vec::new(),
    };
    let mut id = 0;
    for line in MINIMIZE_GOLDEN.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        let n = |i: usize| t[i].parse::<usize>().unwrap();
        let w = |i: usize| t[i].parse::<f64>().unwrap();
        match t[0] {
            "case" => id = n(1),
            "machine" => {
                f = VectorFst::new();
                for _ in 0..n(1) {
                    f.add_state();
                }
                f.set_start(n(2) as StateId);
            }
            "final" => f.set_final(n(1) as StateId, TropicalWeight::new(w(2) as f32)),
            "arc" => f.add_arc(
                n(1) as StateId,
                Arc::new(
                    n(2) as u32,
                    n(2) as u32,
                    TropicalWeight::new(w(3) as f32),
                    n(4) as StateId,
                ),
            ),
            "result" => {
                let start: i64 = t[2].parse().unwrap();
                theirs = oracle::OMachine {
                    num_states: n(1),
                    start: (start >= 0).then_some(start as usize),
                    finals: vec![None; n(1)],
                    arcs: Vec::new(),
                };
            }
            "rfinal" => theirs.finals[n(1)] = Some(oracle::MinPlus(w(2))),
            "rarc" => theirs.arcs.push(oracle::OArc {
                src: n(1),
                ilabel: n(2) as u32,
                olabel: n(3) as u32,
                weight: oracle::MinPlus(w(4)),
                dst: n(5),
            }),
            "end" => {
                // Hopcroft's minimization of the determinized machine has
                // OpenFst's size as well
                let d: VectorFst<TropicalWeight> = determinize(&f).unwrap();
                for (what, m) in [
                    (
                        "minimize_hopcroft",
                        minimize_hopcroft::<_, _, VectorFst<_>>(&d).unwrap(),
                    ),
                    (
                        "minimize_parallel",
                        minimize_parallel::<_, _, VectorFst<_>>(&d).unwrap(),
                    ),
                ] {
                    assert_eq!(
                        (m.num_states(), m.num_arcs_total()),
                        (theirs.num_states, theirs.arcs.len()),
                        "case {id}: {what} sizes differ from OpenFst"
                    );
                    let other = oracle::relation(&theirs, theirs.num_states.max(1));
                    if let Some(d) = diff_relations(&other, &rel::<TropicalWeight, _>(&m).unwrap())
                    {
                        panic!("case {id}: {what}: {d}");
                    }
                }
                let ours: VectorFst<TropicalWeight> =
                    minimize_with(&f, &MinimizeOptions { parallel: true }).unwrap();
                assert_eq!(
                    (ours.num_states(), ours.num_arcs_total()),
                    (theirs.num_states, theirs.arcs.len()),
                    "case {id}: sizes differ from OpenFst"
                );
                let mine = rel::<TropicalWeight, _>(&ours).unwrap();
                let other = oracle::relation(&theirs, theirs.num_states.max(1));
                if let Some(d) = diff_relations(&other, &mine) {
                    panic!("case {id}: {d}");
                }
                cases += 1;
                if !mine.is_empty() {
                    nonempty += 1;
                }
            }
            other => panic!("unknown golden record {other}"),
        }
    }
    assert_eq!(cases, 300);
    assert!(
        nonempty >= 200,
        "only {nonempty} cases have a nonempty relation"
    );
}
