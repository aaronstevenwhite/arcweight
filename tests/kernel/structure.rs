//! Oracle tests for the rational operations and structure passes: union,
//! concatenation, closure, projection, inversion, reversal, trimming,
//! topological sorting, and state sorting. Each is checked against its
//! definition on explicit relations.

use crate::machines::{self, Bridge, GenParams, Spec, acyclic_spec, cyclic_spec};
use crate::oracle::{self, Relation, diff_relations};
use crate::provenance::check_laws;
use arcweight::algorithms::rational::{
    closure_plus_with_provenance, closure_with_provenance, concat_with_provenance,
    invert_with_provenance, project_with_provenance, reverse_with_provenance,
    union_with_provenance,
};
use arcweight::algorithms::structure::{
    EpsilonTapes, StateMap, accessible, coaccessible, components, connect_with_provenance,
    epsilon_components, topological_order, topsort_with_provenance,
};
use arcweight::prelude::*;
use arcweight::semiring::{Reversible, RightStringWeight};
use proptest::prelude::*;

type TestResult = std::result::Result<(), String>;

fn rel<W: Bridge, F: Fst<W>>(f: &F) -> std::result::Result<Relation<W::O>, String> {
    let m = machines::to_oracle::<W, F>(f);
    if m.is_cyclic() {
        return Err("result is cyclic".into());
    }
    Ok(oracle::relation(&m, m.num_states.max(1)))
}

fn same<W: Bridge>(what: &str, e: &Relation<W::O>, a: &Relation<W::O>) -> TestResult {
    diff_relations(e, a).map_or(Ok(()), |d| Err(format!("{what}: {d}")))
}

fn check_rational<W: Bridge + Reversible<Reverse = W>>(s1: &Spec, s2: &Spec) -> TestResult {
    let f1 = machines::build::<W>(s1);
    let f2 = machines::build::<W>(s2);
    let r1 = machines::spec_relation::<W>(s1);
    let r2 = machines::spec_relation::<W>(s2);

    let u: VectorFst<W> = union(&f1, &f2).map_err(|e| e.to_string())?;
    same::<W>(
        "union",
        &oracle::union_relations(&r1, &r2),
        &rel::<W, _>(&u)?,
    )?;

    let c: VectorFst<W> = concat(&f1, &f2).map_err(|e| e.to_string())?;
    same::<W>(
        "concat",
        &oracle::concat_relations(&r1, &r2),
        &rel::<W, _>(&c)?,
    )?;

    let pi: VectorFst<W> = project(&f1, ProjectTape::Input).map_err(|e| e.to_string())?;
    same::<W>(
        "project_input",
        &oracle::project_relation(&r1, true),
        &rel::<W, _>(&pi)?,
    )?;
    let po: VectorFst<W> = project(&f1, ProjectTape::Output).map_err(|e| e.to_string())?;
    same::<W>(
        "project_output",
        &oracle::project_relation(&r1, false),
        &rel::<W, _>(&po)?,
    )?;

    let rv: VectorFst<W> = reverse(&f1).map_err(|e| e.to_string())?;
    same::<W>(
        "reverse",
        &oracle::reverse_relation(&r1),
        &rel::<W, _>(&rv)?,
    )?;

    let cn: VectorFst<W> = connect(&f1).map_err(|e| e.to_string())?;
    same::<W>("connect", &r1, &rel::<W, _>(&cn)?)?;
    // Trimmed: every state accessible and coaccessible.
    let m = machines::to_oracle::<W, _>(&cn);
    if m.num_states > 0 && r1.is_empty() {
        return Err(format!(
            "connect kept {} states of an empty relation",
            m.num_states
        ));
    }

    let ts: VectorFst<W> = topsort(&f1).map_err(|e| e.to_string())?;
    same::<W>("topsort", &r1, &rel::<W, _>(&ts)?)?;
    for s in ts.states() {
        for a in ts.arcs(s) {
            if a.nextstate <= s {
                return Err(format!(
                    "topsort: arc {s} -> {} goes backwards",
                    a.nextstate
                ));
            }
        }
    }
    for kind in [StateSortType::BreadthFirst, StateSortType::DepthFirst] {
        let ss = state_sort(&f1, kind).map_err(|e| e.to_string())?;
        same::<W>("state_sort", &r1, &rel::<W, _>(&ss)?)?;
    }
    Ok(())
}

/// Closure on acyclic input is cyclic, so compare relations restricted to
/// at most `k` input symbols on machines whose arcs all read input.
fn check_closure<W: Bridge>(s: &Spec) -> TestResult {
    let mut s = s.clone();
    for a in &mut s.arcs {
        if a.1 == 0 {
            a.1 = 1;
        }
    }
    const K: usize = 4;
    let f = machines::build::<W>(&s);
    let r = machines::spec_relation::<W>(&s);
    // Star by definition: sum over n of r^n, restricted to |x| <= K. The
    // empty pair only arises from n = 0 (every arc reads input), unless r
    // contains a pair with empty input (final start), in which case the
    // star does not converge in the counting semiring; skip those.
    if r.keys().any(|(x, _)| x.is_empty()) {
        return Ok(());
    }
    let mut one: Relation<W::O> = Relation::new();
    one.insert((vec![], vec![]), <W::O as oracle::OSemiring>::one());
    let mut star = one.clone();
    let mut power = one;
    for _ in 0..K {
        power = oracle::restrict(&oracle::concat_relations(&power, &r), K, usize::MAX);
        star = oracle::union_relations(&star, &power);
    }
    let c: VectorFst<W> = closure(&f).map_err(|e| e.to_string())?;
    let m = machines::to_oracle::<W, _>(&c);
    let got = oracle::relation_bounded(&m, K, usize::MAX, 8 * (K + 1) * (m.num_states + 1));
    same::<W>("closure", &star, &got)?;
    // Plus: the star without the empty pair's n = 0 term.
    let mut plus = star.clone();
    plus.remove(&(vec![], vec![]));
    let c: VectorFst<W> = closure_plus(&f).map_err(|e| e.to_string())?;
    let m = machines::to_oracle::<W, _>(&c);
    let got = oracle::relation_bounded(&m, K, usize::MAX, 8 * (K + 1) * (m.num_states + 1));
    same::<W>("closure_plus", &plus, &got)
}

macro_rules! audit {
    ($($name:ident: $w:ty;)*) => {
        proptest! {
            #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]
            $(
                #[test]
                fn $name(
                    s1 in acyclic_spec(GenParams::default()),
                    s2 in acyclic_spec(GenParams::default()),
                    c1 in cyclic_spec(GenParams::default()),
                ) {
                    check_rational::<$w>(&s1, &s2).map_err(TestCaseError::fail)?;
                    check_closure::<$w>(&s1).map_err(TestCaseError::fail)?;
                    check_provenance_laws::<$w>(&s1, &s2).map_err(TestCaseError::fail)?;
                    check_cyclic_structure::<$w>(&c1).map_err(TestCaseError::fail)?;
                }
            )*
        }
    };
}

audit! {
    rational_ops_counting: IntegerWeight;
    rational_ops_log: LogWeight;
    rational_ops_tropical: TropicalWeight;
    rational_ops_probability: ProbabilityWeight;
    rational_ops_real: RealWeight;
    rational_ops_boolean: BooleanWeight;
}

fn check_provenance_laws<W: Bridge + Reversible<Reverse = W>>(s1: &Spec, s2: &Spec) -> TestResult {
    let f1 = machines::build::<W>(s1);
    let f2 = machines::build::<W>(s2);
    let e = |x: Error| x.to_string();
    let (m, p): (VectorFst<W>, _) = union_with_provenance(&f1, &f2).map_err(e)?;
    check_laws::<W, _, _>(&[&f1, &f2], &m, &p).map_err(|x| format!("union: {x}"))?;
    let (m, p): (VectorFst<W>, _) = concat_with_provenance(&f1, &f2).map_err(e)?;
    check_laws::<W, _, _>(&[&f1, &f2], &m, &p).map_err(|x| format!("concat: {x}"))?;
    let (m, p): (VectorFst<W>, _) = closure_with_provenance(&f1).map_err(e)?;
    check_laws::<W, _, _>(&[&f1], &m, &p).map_err(|x| format!("closure: {x}"))?;
    let (m, p): (VectorFst<W>, _) = closure_plus_with_provenance(&f1).map_err(e)?;
    check_laws::<W, _, _>(&[&f1], &m, &p).map_err(|x| format!("closure_plus: {x}"))?;
    for tape in [ProjectTape::Input, ProjectTape::Output] {
        let (m, p): (VectorFst<W>, _) = project_with_provenance(&f1, tape).map_err(e)?;
        check_laws::<W, _, _>(&[&f1], &m, &p).map_err(|x| format!("project: {x}"))?;
    }
    let (m, p): (VectorFst<W>, _) = invert_with_provenance(&f1).map_err(e)?;
    check_laws::<W, _, _>(&[&f1], &m, &p).map_err(|x| format!("invert: {x}"))?;
    same::<W>(
        "invert",
        &oracle::invert_relation(&machines::spec_relation::<W>(s1)),
        &rel::<W, _>(&m)?,
    )?;
    let (m, p): (VectorFst<W>, _) = reverse_with_provenance(&f1).map_err(e)?;
    check_laws::<W, _, _>(&[&f1], &m, &p).map_err(|x| format!("reverse: {x}"))?;
    let (m, p): (VectorFst<W>, _) = connect_with_provenance(&f1).map_err(e)?;
    check_laws::<W, _, _>(&[&f1], &m, &p).map_err(|x| format!("connect: {x}"))?;
    let (m, p): (VectorFst<W>, _) = topsort_with_provenance(&f1).map_err(e)?;
    check_laws::<W, _, _>(&[&f1], &m, &p).map_err(|x| format!("topsort: {x}"))?;
    Ok(())
}

/// Reachability by brute force over the oracle machine.
fn reach<O: oracle::OSemiring>(m: &oracle::OMachine<O>, from: usize) -> Vec<bool> {
    let mut seen = vec![false; m.num_states];
    let mut stack = vec![from];
    seen[from] = true;
    while let Some(q) = stack.pop() {
        for a in m.arcs.iter().filter(|a| a.src == q) {
            if !seen[a.dst] {
                seen[a.dst] = true;
                stack.push(a.dst);
            }
        }
    }
    seen
}

/// Structure passes on cyclic machines, against brute-force reachability.
fn check_cyclic_structure<W: Bridge>(s: &Spec) -> TestResult {
    let f = machines::build::<W>(s);
    let m = machines::spec_oracle::<W>(s);
    let n = m.num_states;
    let r: Vec<Vec<bool>> = (0..n).map(|q| reach(&m, q)).collect();
    let acc = accessible(&f);
    let coacc = coaccessible(&f);
    for q in 0..n {
        if acc[q] != r[s.start][q] {
            return Err(format!("accessible[{q}] = {}", acc[q]));
        }
        let co = (0..n).any(|t| r[q][t] && m.finals[t].is_some());
        if coacc[q] != co {
            return Err(format!("coaccessible[{q}] = {}", coacc[q]));
        }
    }
    // Same component iff mutually reachable; arcs never go to a smaller
    // component.
    let c = components(&f);
    for p in 0..n {
        for q in 0..n {
            if (c.component[p] == c.component[q]) != (r[p][q] && r[q][p]) {
                return Err(format!("components of {p} and {q} wrong"));
            }
        }
    }
    if m.arcs
        .iter()
        .any(|a| c.component[a.src] > c.component[a.dst])
    {
        return Err("component order is not topological".into());
    }
    if c.condensation(&f).iter().any(|&(x, y)| x >= y) {
        return Err("condensation arc goes backwards".into());
    }
    // Epsilon components on the input tape, by brute force over
    // input-epsilon arcs.
    let (ec, cyc) = epsilon_components(&f, EpsilonTapes::Input);
    let mut em = m.clone();
    em.arcs.retain(|a| a.ilabel == 0);
    let er: Vec<Vec<bool>> = (0..n).map(|q| reach(&em, q)).collect();
    for p in 0..n {
        for q in 0..n {
            if (ec.component[p] == ec.component[q]) != (er[p][q] && er[q][p]) {
                return Err(format!("epsilon components of {p} and {q} wrong"));
            }
        }
        let on_cycle = em.arcs.iter().any(|a| a.src == p && er[a.dst][p]);
        if on_cycle != cyc[ec.component[p] as usize] {
            return Err(format!("state {p}: epsilon-cycle flag wrong"));
        }
    }
    // Topological order refuses cyclic machines and orders acyclic ones.
    match (topological_order(&f), m.is_cyclic()) {
        (Ok(_), true) => return Err("topological_order accepted a cyclic machine".into()),
        (Err(Error::Precondition { .. }), true) => {}
        (Err(e), _) => return Err(format!("topological_order: {e}")),
        (Ok(order), false) => {
            let mut pos = vec![0; n];
            for (i, &q) in order.iter().enumerate() {
                pos[q as usize] = i;
            }
            if m.arcs.iter().any(|a| pos[a.src] >= pos[a.dst]) {
                return Err("topological_order violated by an arc".into());
            }
        }
    }
    // connect keeps exactly the useful states, in order, and the maps agree.
    let (t, p): (VectorFst<W>, _) = connect_with_provenance(&f).map_err(|e| e.to_string())?;
    let map = StateMap::from_provenance(&p, n);
    let useful: Vec<usize> = (0..n).filter(|&q| acc[q] && coacc[q]).collect();
    let kept: Vec<usize> = map.new_to_old.iter().map(|&q| q as usize).collect();
    if kept != useful || t.num_states() != useful.len() {
        return Err(format!("connect kept {kept:?}, useful {useful:?}"));
    }
    for (old, &new) in map.old_to_new.iter().enumerate() {
        if (new >= 0) != useful.contains(&old) {
            return Err(format!("old_to_new[{old}] = {new}"));
        }
    }
    check_laws::<W, _, _>(&[&f], &t, &p).map_err(|x| format!("connect (cyclic): {x}"))
}

/// The minimal case proptest found against 0.3.0: a two-state machine with
/// one arc 1:eps into a final state. Its Kleene plus must accept ([1], []);
/// 0.3.0 accepted nothing, because the original final states were not
/// final in the result.
#[test]
fn closure_plus_of_one_arc_accepts_it() {
    let s = Spec::new(2, &[(1, 1)], &[(0, 1, 0, 1, 1)]);
    let f = machines::build::<BooleanWeight>(&s);
    let p: VectorFst<BooleanWeight> = closure_plus(&f).unwrap();
    let m = machines::to_oracle::<BooleanWeight, _>(&p);
    let r = oracle::relation_bounded(&m, 3, 3, 50);
    assert!(r.contains_key(&(vec![1], vec![])), "{r:?}");
}

/// Path weights of a string-weighted machine, by enumeration: each
/// accepting path's labels and the concatenation of its weights' strings.
fn string_paths<W: Semiring>(
    f: &VectorFst<W>,
    bytes: impl Fn(&W) -> Option<Vec<u8>>,
) -> Vec<(Vec<u32>, Option<Vec<u8>>)> {
    let mut out = Vec::new();
    let mut stack = vec![(f.start().unwrap(), Vec::new(), Some(Vec::new()), 0)];
    while let Some((q, labels, w, depth)) = stack.pop() {
        assert!(depth <= f.num_states() + 1);
        let cat = |a: &Option<Vec<u8>>, b: Option<Vec<u8>>| match (a, b) {
            (Some(x), Some(y)) => Some([x.clone(), y].concat()),
            _ => None,
        };
        if let Some(fw) = f.final_weight(q) {
            out.push((labels.clone(), cat(&w, bytes(fw))));
        }
        for a in f.arcs(q) {
            let mut l = labels.clone();
            if a.ilabel != 0 {
                l.push(a.ilabel);
            }
            stack.push((a.nextstate, l, cat(&w, bytes(&a.weight)), depth + 1));
        }
    }
    out.sort();
    out
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    /// Reversal over the left string semiring: every path of the reverse
    /// reads the original labels backwards with the reversed string of the
    /// original path weight (in the right string semiring).
    #[test]
    fn reverse_string_weights(s in acyclic_spec(GenParams::default())) {
        let mut f = VectorFst::<StringWeight>::new();
        for _ in 0..s.num_states { f.add_state(); }
        f.set_start(0);
        let w = |c: u8| StringWeight::from_bytes(vec![b'a' + c; c as usize - 1]);
        for (q, c) in s.finals.iter().enumerate() {
            if let Some(c) = c { f.set_final(q as StateId, w(*c)); }
        }
        for &(p, i, o, c, q) in &s.arcs {
            f.add_arc(p as StateId, Arc::new(i, o, StringWeight::from_bytes(vec![b'a' + i as u8 + c]), q as StateId));
        }
        let r: VectorFst<RightStringWeight> = reverse(&f).unwrap();
        let fwd = string_paths(&f, |x| Some(x.as_bytes().to_vec()));
        let mut expected: Vec<_> = fwd
            .into_iter()
            .map(|(mut l, b)| { l.reverse(); (l, b.map(|mut v| { v.reverse(); v })) })
            .collect();
        expected.sort();
        let got = string_paths(&r, |x| x.as_bytes().map(<[u8]>::to_vec));
        prop_assert_eq!(got, expected);
    }

    /// The laws of `Reversible` for the string semirings.
    #[test]
    fn reversible_laws_for_strings(
        a in prop::collection::vec(0u8..4, 0..5),
        b in prop::collection::vec(0u8..4, 0..5),
    ) {
        let (a, b) = (StringWeight::from_bytes(a), StringWeight::from_bytes(b));
        prop_assert_eq!(a.plus(&b).reverse(), a.reverse().plus(&b.reverse()));
        prop_assert_eq!(a.times(&b).reverse(), b.reverse().times(&a.reverse()));
        prop_assert_eq!(a.reverse().reverse(), a.clone());
        prop_assert_eq!(StringWeight::one().reverse(), RightStringWeight::one());
        prop_assert!(Semiring::is_zero(&StringWeight::zero().reverse()));
    }
}
