//! Multi-tape machines against an n-ary enumeration oracle.

use crate::machines::{self, Bridge, GenParams, Spec, acyclic_spec};
use crate::oracle::{self, OSemiring};
use arcweight::multitape::{MultiTapeFst, auto_intersect, join, join_on, join_with_provenance};
use arcweight::prelude::*;
use proptest::prelude::*;
use std::collections::BTreeMap;

type Tuple = Vec<Vec<u32>>;
type NRel<O> = BTreeMap<Tuple, O>;

/// A random acyclic multi-tape machine: an acyclic spec whose arcs get one
/// label per tape from a deterministic expansion of the spec's labels.
fn mt_spec(tapes: usize) -> impl Strategy<Value = (Spec, Vec<Vec<u32>>)> {
    acyclic_spec(GenParams::default()).prop_flat_map(move |s| {
        let n = s.arcs.len();
        let labels = prop::collection::vec(
            prop::collection::vec(prop_oneof![2 => Just(0u32), 3 => 1u32..=3], tapes),
            n,
        );
        (Just(s), labels)
    })
}

fn build_mt<W: Bridge>(s: &Spec, labels: &[Vec<u32>], tapes: usize) -> MultiTapeFst<W> {
    let mut m = MultiTapeFst::<W>::new(tapes);
    for _ in 0..s.num_states {
        m.add_state();
    }
    m.set_start(s.start as StateId);
    for (q, c) in s.finals.iter().enumerate() {
        if let Some(c) = c {
            m.set_final(q as StateId, W::from_code(*c));
        }
    }
    for (k, &(src, _, _, c, dst)) in s.arcs.iter().enumerate() {
        m.add_arc(src as StateId, &labels[k], W::from_code(c), dst as StateId)
            .unwrap();
    }
    m
}

/// The n-ary relation of an acyclic multi-tape machine, by enumeration.
fn nrel<W: Bridge>(m: &MultiTapeFst<W>) -> NRel<W::O> {
    let mut rel: NRel<W::O> = BTreeMap::new();
    let Some(s) = m.start() else { return rel };
    let n = m.num_tapes();
    let mut stack = vec![(s, vec![Vec::new(); n], W::O::one(), 0usize)];
    while let Some((q, t, w, depth)) = stack.pop() {
        assert!(depth <= m.num_states() + 1, "nrel needs an acyclic machine");
        if let Some(f) = m.final_weight(q) {
            let e = rel.entry(t.clone()).or_insert_with(W::O::zero);
            *e = e.plus(&w.times(&f.to_oracle()));
        }
        for a in m.arcs(q) {
            let mut t2 = t.clone();
            for (k, &l) in a.labels.iter().enumerate() {
                if l != 0 {
                    t2[k].push(l);
                }
            }
            stack.push((a.nextstate, t2, w.times(&a.weight.to_oracle()), depth + 1));
        }
    }
    rel.retain(|_, w| !w.is_zero());
    rel
}

fn diff<O: OSemiring>(e: &NRel<O>, a: &NRel<O>) -> Option<String> {
    let z = O::zero();
    for (k, we) in e {
        if !we.close(a.get(k).unwrap_or(&z)) {
            return Some(format!("{k:?}: expected {we:?}, got {:?}", a.get(k)));
        }
    }
    a.keys()
        .find(|k| !e.contains_key(*k))
        .map(|k| format!("{k:?}: unexpected"))
}

fn join_oracle<O: OSemiring>(l: &NRel<O>, lt: usize, r: &NRel<O>, rt: usize) -> NRel<O> {
    let mut out: NRel<O> = BTreeMap::new();
    for (x, wx) in l {
        for (y, wy) in r {
            if x[lt] == y[rt] {
                let mut t = x.clone();
                t.extend(
                    y.iter()
                        .enumerate()
                        .filter(|&(k, _)| k != rt)
                        .map(|(_, s)| s.clone()),
                );
                let e = out.entry(t).or_insert_with(O::zero);
                *e = e.plus(&wx.times(wy));
            }
        }
    }
    out.retain(|_, w| !w.is_zero());
    out
}

fn check_join<W: Bridge>(
    l: &(Spec, Vec<Vec<u32>>),
    r: &(Spec, Vec<Vec<u32>>),
) -> std::result::Result<(), String> {
    let (nl, nr) = (
        l.1.first().map_or(2, Vec::len),
        r.1.first().map_or(2, Vec::len),
    );
    let ml = build_mt::<W>(&l.0, &l.1, nl);
    let mr = build_mt::<W>(&r.0, &r.1, nr);
    let (rl, rr) = (nrel(&ml), nrel(&mr));
    for lt in 0..nl {
        for rt in 0..nr {
            let (j, prov) = join_with_provenance(&ml, lt, &mr, rt).map_err(|e| e.to_string())?;
            if let Some(d) = diff(&join_oracle(&rl, lt, &rr, rt), &nrel(&j)) {
                return Err(format!("join on ({lt}, {rt}): {d}"));
            }
            if prov.num_arcs() != j.num_arcs_total() {
                return Err("join provenance size".into());
            }
        }
    }
    // Auto-intersection on every tape pair of the left machine (acyclic:
    // the delay is at most the number of states).
    for a in 0..nl {
        for b in (a + 1)..nl {
            let ai = auto_intersect(&ml, a, b, ml.num_states() + 1).map_err(|e| e.to_string())?;
            let mut exp = rl.clone();
            exp.retain(|t, _| t[a] == t[b]);
            if let Some(d) = diff(&exp, &nrel(&ai)) {
                return Err(format!("auto_intersect({a}, {b}): {d}"));
            }
        }
    }
    // Two-pair join equals single join plus the second equality.
    if nl >= 2 && nr >= 2 {
        let j2 = join_on(
            &ml,
            &mr,
            &[(0, 0), (1, 1)],
            ml.num_states() + mr.num_states() + 2,
        )
        .map_err(|e| e.to_string())?;
        let mut exp = join_oracle(&rl, 0, &rr, 0);
        // In the single join, right tape 1 sits at position nl.
        exp.retain(|t, _| t[1] == t[nl]);
        let exp: NRel<W::O> = exp
            .into_iter()
            .map(|(mut t, w)| {
                t.remove(nl);
                (t, w)
            })
            .fold(BTreeMap::new(), |mut acc, (t, w)| {
                let e = acc.entry(t).or_insert_with(W::O::zero);
                *e = e.plus(&w);
                acc
            });
        if let Some(d) = diff(&exp, &nrel(&j2)) {
            return Err(format!("join_on two pairs: {d}"));
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    #[test]
    fn join_and_auto_intersection_match_oracle(
        l in (1usize..=3).prop_flat_map(mt_spec),
        r in (1usize..=3).prop_flat_map(mt_spec),
    ) {
        check_join::<IntegerWeight>(&l, &r).map_err(TestCaseError::fail)?;
        check_join::<LogWeight>(&l, &r).map_err(TestCaseError::fail)?;
        check_join::<TropicalWeight>(&l, &r).map_err(TestCaseError::fail)?;
    }

    /// Two-tape machines convert to and from multi-tape machines without
    /// change, and two-tape join on (1, 0) is composition followed by
    /// keeping all three tapes.
    #[test]
    fn two_tape_conversion_and_composition(
        a in acyclic_spec(GenParams::default()),
        b in acyclic_spec(GenParams::default()),
    ) {
        let fa = machines::build::<LogWeight>(&a);
        let fb = machines::build::<LogWeight>(&b);
        let ma = MultiTapeFst::from_fst(&fa);
        let back: VectorFst<LogWeight> = ma.to_fst().unwrap();
        prop_assert_eq!(back.num_states(), fa.num_states());
        for s in fa.states() {
            prop_assert_eq!(fa.arcs(s).collect::<Vec<_>>(), back.arcs(s).collect::<Vec<_>>());
        }
        let mb = MultiTapeFst::from_fst(&fb);
        let j = join(&ma, 1, &mb, 0).unwrap();
        let outer: VectorFst<LogWeight> = j.select_tapes(&[0, 2]).unwrap().to_fst().unwrap();
        let c: VectorFst<LogWeight> = compose(&fa, &fb).unwrap();
        let e = machines::fst_relation::<LogWeight, _>(&c);
        let g = machines::fst_relation::<LogWeight, _>(&outer);
        prop_assert!(oracle::diff_relations(&e, &g).is_none());
        prop_assert_eq!(c.num_states(), j.num_states());
    }
}

#[test]
fn unbounded_delay_is_refused() {
    // One state, loop a:eps, and a final eps:... the tapes never agree in
    // length: tape 0 reads a^n, tape 1 nothing, so the delay grows without
    // bound and the construction must refuse rather than truncate.
    let mut m = MultiTapeFst::<LogWeight>::new(2);
    let s = m.add_state();
    m.set_start(s);
    m.set_final(s, LogWeight::one());
    m.add_arc(s, &[1, 0], LogWeight::one(), s).unwrap();
    let r = auto_intersect(&m, 0, 1, 8);
    assert!(matches!(r, Err(Error::Precondition { .. })), "{r:?}");
    // A loop that keeps the tapes in step is fine: (a, a)*.
    let mut m = MultiTapeFst::<LogWeight>::new(2);
    let s = m.add_state();
    m.set_start(s);
    m.set_final(s, LogWeight::one());
    m.add_arc(s, &[1, 1], LogWeight::one(), s).unwrap();
    let r = auto_intersect(&m, 0, 1, 0).unwrap();
    assert_eq!(r.num_states(), 1);
}

#[test]
fn bad_arguments_are_refused() {
    let mut m = MultiTapeFst::<LogWeight>::new(2);
    let s = m.add_state();
    assert!(m.add_arc(s, &[1], LogWeight::one(), s).is_err());
    assert!(m.add_arc(s, &[1, 1], LogWeight::one(), 5).is_err());
    assert!(m.select_tapes(&[0, 0]).is_err());
    assert!(m.select_tapes(&[2]).is_err());
    assert!(join(&m, 2, &m, 0).is_err());
    assert!(auto_intersect(&m, 0, 0, 4).is_err());
    assert!(join_on(&m, &m, &[], 4).is_err());
    let three = MultiTapeFst::<LogWeight>::new(3);
    assert!(three.to_fst::<VectorFst<LogWeight>>().is_err());
}
