//! Structural plans against an n-ary enumeration oracle: for random leaves
//! and random recipes, the plan's relation, with every arc and final weight
//! recomputed as the product of the leaf weights its provenance lists,
//! equals the relation computed by the definitions of the operations.

use crate::machines::{Bridge, GenParams, Spec, acyclic_spec, cyclic_spec};
use crate::oracle::{OSemiring, Real};
use arcweight::fst::Label;
use arcweight::multitape::MultiTapeFst;
use arcweight::plan::{Plan, PlanFilter, PlanOptions, Recipe, compile_plan};
use arcweight::prelude::*;
use proptest::prelude::*;
use std::collections::BTreeMap;

type Tuple = Vec<Vec<u32>>;
type NRel = BTreeMap<Tuple, Real>;

pub fn leaf<W: Bridge>(s: &Spec) -> MultiTapeFst<W> {
    let mut m = MultiTapeFst::<W>::new(2);
    for _ in 0..s.num_states {
        m.add_state();
    }
    m.set_start(s.start as StateId);
    for (q, c) in s.finals.iter().enumerate() {
        if let Some(c) = c {
            m.set_final(q as StateId, W::from_code(*c));
        }
    }
    for &(src, i, o, c, dst) in &s.arcs {
        m.add_arc(src as StateId, &[i, o], W::from_code(c), dst as StateId)
            .unwrap();
    }
    m
}

/// Relation of a leaf by enumeration with every tape at most `bound` long
/// (exhaustive when every cycle reads on every tape).
fn leaf_rel(s: &Spec, bound: [usize; 2]) -> NRel {
    let mut rel = NRel::new();
    let mut stack = vec![(s.start, vec![Vec::new(), Vec::new()], 1.0f64, 0usize)];
    while let Some((q, t, w, depth)) = stack.pop() {
        assert!(depth < 200, "enumeration did not end");
        if let Some(c) = s.finals[q] {
            *rel.entry(t.clone()).or_insert(Real(0.0)) =
                Real(rel.get(&t).map_or(0.0, |r| r.0) + w * c as f64 / 2.0);
        }
        for &(src, i, o, c, dst) in &s.arcs {
            if src != q {
                continue;
            }
            let mut t2 = t.clone();
            if i != 0 {
                t2[0].push(i);
            }
            if o != 0 {
                t2[1].push(o);
            }
            if t2[0].len() > bound[0] || t2[1].len() > bound[1] {
                continue;
            }
            stack.push((dst, t2, w * c as f64 / 2.0, depth + 1));
        }
    }
    rel.retain(|_, w| w.0 != 0.0);
    rel
}

fn add(rel: &mut NRel, k: Tuple, w: f64) {
    let e = rel.entry(k).or_insert(Real(0.0));
    e.0 += w;
}

fn o_join(l: &NRel, lt: usize, r: &NRel, rt: usize, keep: bool) -> NRel {
    let mut out = NRel::new();
    for (x, wx) in l {
        for (y, wy) in r {
            if x[lt] != y[rt] {
                continue;
            }
            let mut t: Tuple = x.clone();
            t.extend(
                y.iter()
                    .enumerate()
                    .filter(|(k, _)| *k != rt)
                    .map(|(_, v)| v.clone()),
            );
            if !keep {
                t.remove(lt);
            }
            add(&mut out, t, wx.0 * wy.0);
        }
    }
    out
}

fn o_select(r: &NRel, tapes: &[usize]) -> NRel {
    let mut out = NRel::new();
    for (x, w) in r {
        add(&mut out, tapes.iter().map(|&t| x[t].clone()).collect(), w.0);
    }
    out
}

fn o_union(a: &NRel, b: &NRel) -> NRel {
    let mut out = a.clone();
    for (k, w) in b {
        add(&mut out, k.clone(), w.0);
    }
    out
}

fn o_concat(a: &NRel, b: &NRel) -> NRel {
    let mut out = NRel::new();
    for (x, wx) in a {
        for (y, wy) in b {
            let t: Tuple = x
                .iter()
                .zip(y)
                .map(|(p, q)| [p.clone(), q.clone()].concat())
                .collect();
            add(&mut out, t, wx.0 * wy.0);
        }
    }
    out
}

fn o_intersect(a: &NRel, b: &NRel) -> NRel {
    let mut out = NRel::new();
    for (x, wx) in a {
        if let Some(wy) = b.get(x) {
            add(&mut out, x.clone(), wx.0 * wy.0);
        }
    }
    out
}

/// A recipe producing `tapes` tapes, with its oracle evaluation deferred.
pub fn recipe(tapes: usize, depth: u32, leaves: usize) -> BoxedStrategy<Recipe> {
    let leaf = (0..leaves).prop_map(Recipe::Leaf).boxed();
    let word = prop::collection::vec(1u32..=3, 0..=2);
    match tapes {
        1 => {
            let base = (recipe(2, depth.saturating_sub(1), leaves), 0usize..2)
                .prop_map(|(c, t)| Recipe::Project {
                    child: Box::new(c),
                    tapes: vec![t],
                })
                .boxed();
            if depth == 0 {
                return base;
            }
            let sub = || recipe(1, depth - 1, leaves);
            prop_oneof![
                3 => base,
                1 => (sub(), sub()).prop_map(|(a, b)| Recipe::Union(vec![a, b])),
                1 => (sub(), sub()).prop_map(|(a, b)| Recipe::Concat(vec![a, b])),
                1 => (sub(), sub()).prop_map(|(a, b)| Recipe::Intersect(vec![a, b])),
                1 => (sub(), word).prop_map(|(a, w)| Recipe::Condition { child: Box::new(a), tape: 0, word: w, drop_tape: false }),
            ]
            .boxed()
        }
        3 => (
            recipe(2, depth.saturating_sub(1), leaves),
            recipe(2, depth.saturating_sub(1), leaves),
            0usize..2,
            0usize..2,
        )
            .prop_map(|(a, b, lt, rt)| Recipe::Join {
                left: Box::new(a),
                right: Box::new(b),
                left_tape: lt,
                right_tape: rt,
                keep_shared: true,
            })
            .boxed(),
        _ => {
            if depth == 0 {
                return leaf;
            }
            let sub = || recipe(2, depth - 1, leaves);
            prop_oneof![
                3 => leaf,
                2 => (sub(), sub()).prop_map(|(a, b)| Recipe::Compose(vec![a, b])),
                1 => (sub(), sub(), sub()).prop_map(|(a, b, c)| Recipe::Compose(vec![a, b, c])),
                1 => (sub(), sub()).prop_map(|(a, b)| Recipe::Union(vec![a, b])),
                1 => (sub(), sub()).prop_map(|(a, b)| Recipe::Concat(vec![a, b])),
                1 => sub().prop_map(|a| Recipe::Invert(Box::new(a))),
                1 => sub().prop_map(|a| Recipe::Trim(Box::new(a))),
                1 => (sub(), sub()).prop_map(|(a, b)| Recipe::Intersect(vec![a, b])),
                1 => (sub(), 0usize..2, word.clone()).prop_map(|(a, t, w)| Recipe::Condition { child: Box::new(a), tape: t, word: w, drop_tape: false }),
                1 => sub().prop_map(|a| Recipe::AutoIntersect { child: Box::new(a), tape_a: 0, tape_b: 1, max_delay: 16 }),
                1 => (recipe(3, depth - 1, leaves), 0usize..3, word.clone()).prop_map(|(a, t, w)| Recipe::Condition {
                    child: Box::new(a), tape: t, word: w, drop_tape: true,
                }),
                1 => (recipe(3, depth - 1, leaves), 0usize..3, 0usize..3).prop_filter("distinct tapes", |(_, a, b)| a != b)
                    .prop_map(|(a, x, y)| Recipe::Project { child: Box::new(a), tapes: vec![x, y] }),
                1 => (sub(), sub(), 0usize..2, 0usize..2).prop_map(|(a, b, lt, rt)| Recipe::Join {
                    left: Box::new(a), right: Box::new(b), left_tape: lt, right_tape: rt, keep_shared: false,
                }),
            ]
            .boxed()
        }
    }
}

fn eval(r: &Recipe, leaves: &[NRel]) -> NRel {
    match r {
        Recipe::Leaf(i) => leaves[*i].clone(),
        Recipe::Compose(cs) => {
            let mut acc = eval(&cs[0], leaves);
            for c in &cs[1..] {
                acc = o_join(&acc, 1, &eval(c, leaves), 0, false);
            }
            acc
        }
        Recipe::Intersect(cs) => {
            let mut acc = eval(&cs[0], leaves);
            for c in &cs[1..] {
                acc = o_intersect(&acc, &eval(c, leaves));
            }
            acc
        }
        Recipe::Join {
            left,
            right,
            left_tape,
            right_tape,
            keep_shared,
        } => o_join(
            &eval(left, leaves),
            *left_tape,
            &eval(right, leaves),
            *right_tape,
            *keep_shared,
        ),
        Recipe::Union(cs) => cs
            .iter()
            .skip(1)
            .fold(eval(&cs[0], leaves), |a, c| o_union(&a, &eval(c, leaves))),
        Recipe::Concat(cs) => cs
            .iter()
            .skip(1)
            .fold(eval(&cs[0], leaves), |a, c| o_concat(&a, &eval(c, leaves))),
        Recipe::Closure(_) => unreachable!("closure is tested separately"),
        Recipe::Project { child, tapes } => o_select(&eval(child, leaves), tapes),
        Recipe::Invert(c) => {
            let r = eval(c, leaves);
            let n = r.keys().next().map_or(2, Vec::len);
            o_select(&r, &(0..n).rev().collect::<Vec<_>>())
        }
        Recipe::Condition {
            child,
            tape,
            word,
            drop_tape,
        } => {
            let mut r = eval(child, leaves);
            r.retain(|k, _| k[*tape] == *word);
            if *drop_tape {
                // every kept tuple reads `word` on the tape: no two collide
                r = r
                    .into_iter()
                    .map(|(mut k, w)| {
                        k.remove(*tape);
                        (k, w)
                    })
                    .collect();
            }
            r
        }
        Recipe::Trim(c) => eval(c, leaves),
        Recipe::AutoIntersect {
            child,
            tape_a,
            tape_b,
            ..
        } => {
            let mut r = eval(child, leaves);
            r.retain(|k, _| k[*tape_a] == k[*tape_b]);
            r
        }
    }
}

/// The plan's relation with every weight recomputed from its provenance,
/// as probabilities (weights read through `p`). Also checks that the
/// recomputed weights equal the plan's own.
fn plan_rel<W: Bridge>(
    plan: &Plan<W>,
    inputs: &[MultiTapeFst<W>],
    p: impl Fn(&W) -> f64,
) -> std::result::Result<NRel, String> {
    let prov = &plan.provenance;
    let m = &plan.machine;
    let n_in = inputs.len();
    let leaf_arc = |l: usize, r: &arcweight::algorithms::compose::ArcRef| -> f64 {
        let i = plan.leaf_inputs[l];
        if i >= n_in {
            1.0
        } else {
            p(&inputs[i].arcs(r.state)[r.position as usize].weight)
        }
    };
    let leaf_final = |l: usize, q: StateId| -> f64 {
        let i = plan.leaf_inputs[l];
        if i >= n_in {
            1.0
        } else {
            p(inputs[i].final_weight(q).expect("final source is final"))
        }
    };
    let mut arc_w = Vec::new();
    let mut a = 0usize;
    for q in 0..m.num_states() as StateId {
        for arc in m.arcs(q) {
            let mut w = 1.0;
            for l in 0..prov.num_leaves() {
                for src in prov.arc_sources(a, l) {
                    w *= match src {
                        arcweight::algorithms::compose::WeightSource::Arc(r) => leaf_arc(l, r),
                        arcweight::algorithms::compose::WeightSource::Final(s) => leaf_final(l, *s),
                    };
                }
            }
            if (w - p(&arc.weight)).abs() > 1e-9 * w.abs().max(1.0) {
                return Err(format!(
                    "arc {a}: provenance gives {w}, the machine {}",
                    p(&arc.weight)
                ));
            }
            arc_w.push(w);
            a += 1;
        }
    }
    if a != prov.num_arcs() || m.num_states() != prov.num_states() {
        return Err("provenance does not describe the machine".into());
    }
    let mut fin = vec![None; m.num_states()];
    for q in 0..m.num_states() as StateId {
        if let Some(fw) = m.final_weight(q) {
            let mut w = 1.0;
            for l in 0..prov.num_leaves() {
                for r in prov.final_arc_sources(q, l) {
                    w *= leaf_arc(l, r);
                }
                for &s in prov.final_sources(q, l) {
                    w *= leaf_final(l, s);
                }
            }
            if (w - p(fw)).abs() > 1e-9 * w.abs().max(1.0) {
                return Err(format!(
                    "final {q}: provenance gives {w}, the machine {}",
                    p(fw)
                ));
            }
            fin[q as usize] = Some(w);
        }
    }
    // enumerate (the machine is acyclic or fully observed: bounded)
    let mut rel = NRel::new();
    let mut offs = vec![0usize];
    for q in 0..m.num_states() as StateId {
        offs.push(offs[q as usize] + m.arcs(q).len());
    }
    let Some(s) = m.start() else { return Ok(rel) };
    let mut stack = vec![(s, vec![Vec::new(); m.num_tapes()], 1.0f64, 0usize)];
    while let Some((q, t, w, depth)) = stack.pop() {
        if depth > 400 {
            return Err("plan enumeration did not end".into());
        }
        if let Some(f) = fin[q as usize] {
            add(&mut rel, t.clone(), w * f);
        }
        for (k, arc) in m.arcs(q).iter().enumerate() {
            let mut t2 = t.clone();
            for (j, &l) in arc.labels.iter().enumerate() {
                if l != 0 {
                    t2[j].push(l);
                }
            }
            stack.push((
                arc.nextstate,
                t2,
                w * arc_w[offs[q as usize] + k],
                depth + 1,
            ));
        }
    }
    rel.retain(|_, w| w.0 != 0.0);
    Ok(rel)
}

fn same(e: &NRel, a: &NRel) -> std::result::Result<(), String> {
    for (k, w) in e {
        let got = a.get(k).map_or(0.0, |x| x.0);
        if !w.close(&Real(got)) {
            return Err(format!("{k:?}: expected {}, plan gives {got}", w.0));
        }
    }
    for (k, w) in a {
        if !e.contains_key(k) && w.0.abs() > 1e-12 {
            return Err(format!("{k:?}: not in the relation, plan gives {}", w.0));
        }
    }
    Ok(())
}

fn check<W: Bridge>(
    specs: &[Spec],
    r: &Recipe,
    observation: &[Option<Vec<Label>>],
    p: impl Fn(&W) -> f64 + Copy,
    filter: PlanFilter,
    bounds: &[[usize; 2]],
) -> std::result::Result<(), String> {
    let inputs: Vec<MultiTapeFst<W>> = specs.iter().map(leaf::<W>).collect();
    let options = PlanOptions {
        filter,
        ..PlanOptions::default()
    };
    let plan = compile_plan(&inputs, r, observation, &options).map_err(|e| e.to_string())?;
    let rels: Vec<NRel> = specs
        .iter()
        .zip(bounds)
        .map(|(s, b)| leaf_rel(s, *b))
        .collect();
    let mut expected = eval(r, &rels);
    for (t, w) in observation.iter().enumerate() {
        if let Some(w) = w {
            expected.retain(|k, _| k[t] == *w);
        }
    }
    expected.retain(|_, w| w.0 != 0.0);
    let actual = plan_rel(&plan, &inputs, p)?;
    same(&expected, &actual)?;
    canonical_fold(&plan, &inputs)?;
    // trimmed, components topological, cyclic flags consistent
    let m = &plan.machine;
    for q in 0..m.num_states() as StateId {
        for a in m.arcs(q) {
            if plan.components[q as usize] > plan.components[a.nextstate as usize] {
                return Err("components are not in topological order".into());
            }
            if a.nextstate == q && !plan.component_cyclic[plan.components[q as usize] as usize] {
                return Err("a self-loop's component is not marked cyclic".into());
            }
        }
    }
    if plan.component_cyclic.len() != plan.num_components {
        return Err("one cyclic flag per component".into());
    }
    let arrays = plan.provenance_arrays(&inputs).map_err(|e| e.to_string())?;
    if arrays.num_arcs as usize != m.num_arcs_total() || arrays.reweighted {
        return Err("provenance arrays disagree with the machine".into());
    }
    Ok(())
}

/// Requires every arc and final weight of `plan` to equal, bit for bit, the
/// canonical left fold of the leaf weights its provenance lists: leaf by
/// leaf in order, within a leaf its sources in list order (for a final
/// weight, its final arcs, then its final weights), each factor times the
/// product of those before it. Acceptor leaves have weight one.
fn canonical_fold<W: Semiring + std::fmt::Debug>(
    plan: &Plan<W>,
    inputs: &[MultiTapeFst<W>],
) -> std::result::Result<(), String> {
    use arcweight::algorithms::compose::WeightSource;
    let prov = &plan.provenance;
    if prov.is_reweighted() {
        return Err("a plan is not reweighted".into());
    }
    let m = &plan.machine;
    let leaf_arc = |l: usize, r: &arcweight::algorithms::compose::ArcRef| match inputs
        .get(plan.leaf_inputs[l])
    {
        Some(x) => x.arcs(r.state)[r.position as usize].weight.clone(),
        None => W::one(),
    };
    let leaf_final = |l: usize, q: StateId| match inputs.get(plan.leaf_inputs[l]) {
        Some(x) => x.final_weight(q).expect("a final source is final").clone(),
        None => W::one(),
    };
    let fold = |acc: Option<W>, w: W| Some(acc.map_or(w.clone(), |a| a.times(&w)));
    let mut a = 0usize;
    for q in 0..m.num_states() as StateId {
        for arc in m.arcs(q) {
            let mut acc = None;
            for l in 0..prov.num_leaves() {
                for src in prov.arc_sources(a, l) {
                    acc = fold(
                        acc,
                        match src {
                            WeightSource::Arc(r) => leaf_arc(l, r),
                            WeightSource::Final(s) => leaf_final(l, *s),
                        },
                    );
                }
            }
            let w = acc.unwrap_or_else(W::one);
            if w != arc.weight {
                return Err(format!(
                    "arc {a}: the left fold of its provenance is {w:?}, the plan has {:?}",
                    arc.weight
                ));
            }
            a += 1;
        }
        if let Some(fw) = m.final_weight(q) {
            let mut acc = None;
            for l in 0..prov.num_leaves() {
                for r in prov.final_arc_sources(q, l) {
                    acc = fold(acc, leaf_arc(l, r));
                }
                for &s in prov.final_sources(q, l) {
                    acc = fold(acc, leaf_final(l, s));
                }
            }
            let w = acc.unwrap_or_else(W::one);
            if w != *fw {
                return Err(format!(
                    "final {q}: the left fold of its provenance is {w:?}, the plan has {fw:?}"
                ));
            }
        }
    }
    Ok(())
}

/// The two-tape machine of `spec` with full-mantissa weights: its `k`-th
/// arc or final weight (arcs first) is `0.1 k + 0.0123 + 0.37 salt`, so
/// that products grouped differently differ in their last bits.
fn spread_leaf<W: Semiring>(s: &Spec, salt: usize, weight: fn(f64) -> W) -> MultiTapeFst<W> {
    let mut k = 0u32;
    let mut next = || {
        k += 1;
        weight(0.1 * f64::from(k) + 0.0123 + 0.37 * salt as f64)
    };
    let mut m = MultiTapeFst::<W>::new(2);
    for _ in 0..s.num_states {
        m.add_state();
    }
    m.set_start(s.start as StateId);
    for &(src, i, o, _, dst) in &s.arcs {
        m.add_arc(src as StateId, &[i, o], next(), dst as StateId)
            .unwrap();
    }
    for (q, c) in s.finals.iter().enumerate() {
        if c.is_some() {
            m.set_final(q as StateId, next());
        }
    }
    m
}

/// Compositions of the leaves 0..4 nested every way up to depth 3.
fn nested_compositions() -> Vec<Recipe> {
    let l = Recipe::Leaf;
    let c = Recipe::Compose;
    vec![
        c(vec![l(0), l(1), l(2)]),
        c(vec![c(vec![l(0), l(1)]), l(2)]),
        c(vec![l(0), c(vec![l(1), l(2)])]),
        c(vec![l(0), l(1), l(2), l(3)]),
        c(vec![c(vec![c(vec![l(0), l(1)]), l(2)]), l(3)]),
        c(vec![l(0), c(vec![l(1), c(vec![l(2), l(3)])])]),
        c(vec![c(vec![l(0), l(1)]), c(vec![l(2), l(3)])]),
        c(vec![l(0), c(vec![c(vec![l(1), l(2)]), l(3)])]),
        c(vec![c(vec![l(0), c(vec![l(1), l(2)])]), l(3)]),
        c(vec![l(0), c(vec![l(1), l(2), l(3)])]),
        Recipe::Intersect(vec![l(0), c(vec![l(1), l(2)])]),
        Recipe::Join {
            left: Box::new(l(0)),
            right: Box::new(c(vec![l(1), c(vec![l(2), l(3)])])),
            left_tape: 1,
            right_tape: 0,
            keep_shared: true,
        },
    ]
}

fn real(w: &RealWeight) -> f64 {
    *w.value()
}

fn log(w: &LogWeight) -> f64 {
    (-*w.value()).exp()
}

fn small() -> GenParams {
    GenParams {
        max_states: 4,
        max_arcs: 5,
        ..GenParams::default()
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn plans_equal_the_relation_of_their_recipe(
        l0 in acyclic_spec(small()),
        l1 in acyclic_spec(small()),
        l2 in acyclic_spec(small()),
        r in recipe(2, 2, 3),
        obs in prop::option::of(prop::collection::vec(1u32..=3, 0..=2)),
        filter in prop_oneof![Just(PlanFilter::Sequence), Just(PlanFilter::AltSequence), Just(PlanFilter::Match)],
    ) {
        let specs = [l0, l1, l2];
        let observation = vec![obs, None];
        let b = [[64, 64]; 3];
        check::<RealWeight>(&specs, &r, &observation, real, filter, &b).map_err(TestCaseError::fail)?;
        check::<LogWeight>(&specs, &r, &observation, log, filter, &b).map_err(TestCaseError::fail)?;
    }

    /// Every arc and final weight of a plan is the canonical left fold of
    /// its provenance, bit for bit, with full-mantissa log and real weights:
    /// on compositions nested every way up to depth 3 under every filter,
    /// and on random recipes.
    #[test]
    fn plan_weights_are_the_canonical_fold_of_their_provenance(
        l0 in acyclic_spec(small()),
        l1 in acyclic_spec(small()),
        l2 in acyclic_spec(small()),
        l3 in acyclic_spec(small()),
        random in recipe(2, 3, 4),
        filter in prop_oneof![Just(PlanFilter::Sequence), Just(PlanFilter::AltSequence), Just(PlanFilter::Match)],
    ) {
        let specs = [l0, l1, l2, l3];
        let logs: Vec<MultiTapeFst<LogWeight>> =
            specs.iter().enumerate().map(|(i, s)| spread_leaf(s, i, LogWeight::new)).collect();
        let reals: Vec<MultiTapeFst<RealWeight>> =
            specs.iter().enumerate().map(|(i, s)| spread_leaf(s, i, RealWeight::new)).collect();
        let options = PlanOptions { filter, ..PlanOptions::default() };
        for r in nested_compositions() {
            let plan = compile_plan(&logs, &r, &[], &options).map_err(|e| TestCaseError::fail(e.to_string()))?;
            canonical_fold(&plan, &logs).map_err(|e| TestCaseError::fail(format!("{r:?}: {e}")))?;
            let plan = compile_plan(&reals, &r, &[], &options).map_err(|e| TestCaseError::fail(e.to_string()))?;
            canonical_fold(&plan, &reals).map_err(|e| TestCaseError::fail(format!("{r:?}: {e}")))?;
        }
        // a random recipe may be refused (an unbounded auto-intersection);
        // the relation tests check those refusals
        if let Ok(plan) = compile_plan(&logs, &random, &[], &options) {
            canonical_fold(&plan, &logs).map_err(|e| TestCaseError::fail(format!("{random:?}: {e}")))?;
        }
        if let Ok(plan) = compile_plan(&reals, &random, &[], &options) {
            canonical_fold(&plan, &reals).map_err(|e| TestCaseError::fail(format!("{random:?}: {e}")))?;
        }
    }

    #[test]
    fn plans_over_cyclic_leaves_with_observed_tapes(
        l0 in cyclic_spec(small()),
        l1 in cyclic_spec(small()),
        x in prop::collection::vec(1u32..=3, 0..=3),
        z in prop::collection::vec(1u32..=3, 0..=3),
    ) {
        // every cycle reads on both tapes, so a fully observed plan is finite
        let reading = |mut s: Spec| {
            for a in &mut s.arcs {
                if a.4 <= a.0 {
                    if a.1 == 0 { a.1 = 1; }
                    if a.2 == 0 { a.2 = 1; }
                }
            }
            s
        };
        let specs = [reading(l0), reading(l1)];
        let r = Recipe::Compose(vec![Recipe::Leaf(0), Recipe::Leaf(1)]);
        let observation = vec![Some(x.clone()), Some(z.clone())];
        // real weights at code/2 can make cycles heavy, but every observed
        // tuple is reached by finitely many paths, so the relation is finite
        // leaf 0 is bounded by x on its input tape, leaf 1 by z on its output
        // tape: every cycle reads both, so the other tape is bounded too and
        // the enumeration with the generous bound 40 is exhaustive
        let b = [[x.len(), 40], [40, z.len()]];
        check::<RealWeight>(&specs, &r, &observation, real, PlanFilter::Sequence, &b).map_err(TestCaseError::fail)?;
        check::<LogWeight>(&specs, &r, &observation, log, PlanFilter::Match, &b).map_err(TestCaseError::fail)?;
        let u = Recipe::Union(vec![Recipe::Leaf(0), Recipe::Invert(Box::new(Recipe::Leaf(1)))]);
        let b = [[x.len(), z.len()], [z.len(), x.len()]];
        check::<RealWeight>(&specs, &u, &observation, real, PlanFilter::Sequence, &b).map_err(TestCaseError::fail)?;
    }

    #[test]
    fn closure_in_a_plan_is_the_kleene_star(
        l0 in acyclic_spec(small()),
        x in prop::collection::vec(1u32..=3, 0..=3),
        z in prop::collection::vec(1u32..=3, 0..=3),
    ) {
        // without the empty tuple in the operand, a fully observed closure is
        // finite: each factor reads a symbol
        let rel0 = leaf_rel(&l0, [64, 64]);
        prop_assume!(!rel0.contains_key(&vec![vec![], vec![]]));
        let inputs = vec![leaf::<RealWeight>(&l0)];
        let r = Recipe::Closure(Box::new(Recipe::Leaf(0)));
        let observation = vec![Some(x.clone()), Some(z.clone())];
        let plan = compile_plan(&inputs, &r, &observation, &PlanOptions::default()).unwrap();
        let actual = plan_rel(&plan, &inputs, real).map_err(TestCaseError::fail)?;
        // star restricted to the observed tuple: sum over k of R^k
        let mut power: NRel = BTreeMap::from([(vec![vec![], vec![]], Real(1.0))]);
        let mut star = power.clone();
        for _ in 0..(x.len() + z.len()) {
            power = o_concat(&power, &rel0);
            power.retain(|k, _| x.starts_with(&k[0]) && z.starts_with(&k[1]));
            star = o_union(&star, &power);
        }
        star.retain(|k, _| k[0] == x && k[1] == z);
        same(&star, &actual).map_err(TestCaseError::fail)?;
    }
}

#[test]
fn budgets_name_the_limit() {
    let spec = Spec::new(
        2,
        &[(1, 1)],
        &[(0, 1, 1, 1, 1), (0, 2, 1, 1, 1), (1, 1, 1, 1, 1)],
    );
    let inputs = vec![leaf::<RealWeight>(&spec), leaf::<RealWeight>(&spec)];
    let r = Recipe::Compose(vec![Recipe::Leaf(0), Recipe::Leaf(1)]);
    let states = PlanOptions {
        max_states: Some(1),
        ..PlanOptions::default()
    };
    assert!(matches!(
        compile_plan(&inputs, &r, &[], &states),
        Err(Error::BudgetExceeded { .. })
    ));
    let work = PlanOptions {
        max_work: Some(2),
        ..PlanOptions::default()
    };
    assert!(matches!(
        compile_plan(&inputs, &r, &[], &work),
        Err(Error::WorkBudgetExceeded { .. })
    ));
    let plan = compile_plan(&inputs, &r, &[], &PlanOptions::default()).unwrap();
    assert!(plan.stats.visited_states >= 2 && plan.stats.examined_arcs >= 2);
    let ok = PlanOptions {
        max_states: Some(plan.stats.visited_states),
        max_work: Some(plan.stats.examined_arcs),
        ..PlanOptions::default()
    };
    assert!(compile_plan(&inputs, &r, &[], &ok).is_ok());
}

#[test]
fn plans_refuse_malformed_requests() {
    let spec = Spec::new(2, &[(1, 1)], &[(0, 1, 1, 1, 1)]);
    let inputs = vec![leaf::<RealWeight>(&spec)];
    let bad_leaf = compile_plan(&inputs, &Recipe::Leaf(3), &[], &PlanOptions::default());
    assert!(matches!(bad_leaf, Err(Error::InvalidOperation(_))));
    let three = Recipe::Join {
        left: Box::new(Recipe::Leaf(0)),
        right: Box::new(Recipe::Leaf(0)),
        left_tape: 1,
        right_tape: 0,
        keep_shared: true,
    };
    let bad_compose = compile_plan(
        &inputs,
        &Recipe::Compose(vec![three.clone(), Recipe::Leaf(0)]),
        &[],
        &PlanOptions::default(),
    );
    assert!(matches!(bad_compose, Err(Error::InvalidOperation(_))));
    let bad_obs = compile_plan(&inputs, &Recipe::Leaf(0), &[None], &PlanOptions::default());
    assert!(matches!(bad_obs, Err(Error::InvalidOperation(_))));
    let eps_word = compile_plan(
        &inputs,
        &Recipe::Leaf(0),
        &[Some(vec![0]), None],
        &PlanOptions::default(),
    );
    assert!(matches!(eps_word, Err(Error::InvalidOperation(_))));
    // a reused leaf gets two provenance leaves, both mapped to input 0
    let plan = compile_plan(&inputs, &three, &[], &PlanOptions::default()).unwrap();
    assert_eq!(plan.leaf_inputs, vec![0, 0]);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

    #[test]
    fn join_on_with_matches_join_on(a in acyclic_spec(small()), b in acyclic_spec(small())) {
        use arcweight::algorithms::compose::ComposeOptions;
        use arcweight::multitape::{join_on, join_on_with};
        let (l, r) = (leaf::<RealWeight>(&a), leaf::<RealWeight>(&b));
        let pairs = [(0, 0), (1, 1)];
        let plain = join_on(&l, &r, &pairs, 16).unwrap();
        let (m, p, s) = join_on_with(&l, &r, &pairs, 16, &ComposeOptions::default()).unwrap();
        prop_assert_eq!(m.num_states(), plain.num_states());
        prop_assert_eq!(p.num_arcs(), m.num_arcs_total());
        prop_assert!(s.visited_states >= m.num_states());
        // each arc's weight is the product of its sources in the two leaves
        let mut k = 0;
        for q in 0..m.num_states() as StateId {
            for arc in m.arcs(q) {
                let mut w = 1.0;
                for (leaf, machine) in [(0, &l), (1, &r)] {
                    for r in p.arc_arcs(k, leaf) {
                        w *= machine.arcs(r.state)[r.position as usize].weight.value();
                    }
                }
                prop_assert!((w - arc.weight.value()).abs() < 1e-12);
                k += 1;
            }
        }
        let tight = ComposeOptions { max_work: Some(s.examined_arcs.saturating_sub(1)), ..ComposeOptions::default() };
        if s.examined_arcs > 0 {
            let refused = matches!(join_on_with(&l, &r, &pairs, 16, &tight), Err(Error::WorkBudgetExceeded { .. }));
            prop_assert!(refused, "a work budget below the work done is refused");
        }
    }
}

#[test]
fn chains_count_and_bound_their_work() {
    use arcweight::algorithms::compose::{ArcSource, ComposeOptions, compose_chain};
    let spec = Spec::new(
        3,
        &[(2, 1)],
        &[
            (0, 1, 1, 1, 1),
            (0, 0, 1, 1, 1),
            (1, 1, 1, 1, 2),
            (1, 1, 0, 1, 2),
        ],
    );
    let f = crate::machines::build::<RealWeight>(&spec);
    let chain = compose_chain(&[&f, &f, &f], &ComposeOptions::default()).unwrap();
    let (m, _): (VectorFst<RealWeight>, _) =
        arcweight::algorithms::compose::compose_chain_materialize(
            &[&f, &f, &f],
            &ComposeOptions::default(),
        )
        .unwrap();
    // expand the lazy chain fully, then read its stats
    let mut stack = vec![chain.start().unwrap().unwrap()];
    let mut seen = std::collections::HashSet::new();
    while let Some(q) = stack.pop() {
        if seen.insert(q) {
            for a in chain.arcs(q).unwrap().iter() {
                stack.push(a.nextstate);
            }
        }
    }
    let st = chain.stats();
    assert_eq!(seen.len(), m.num_states());
    assert!(st.visited_states >= m.num_states() && st.examined_arcs > 0);
    let tight = ComposeOptions {
        max_work: Some(1),
        ..ComposeOptions::default()
    };
    let r = arcweight::algorithms::compose::compose_chain_materialize::<
        RealWeight,
        _,
        VectorFst<RealWeight>,
    >(&[&f, &f, &f], &tight);
    assert!(matches!(r, Err(Error::WorkBudgetExceeded { .. })), "{r:?}");
}

/// Two one-state two-tape machines that read any word over {1, 2} on either
/// tape at any relative speed (arcs 1:eps, 2:eps, eps:1, eps:2, all final).
/// Intersecting them on both tapes is an auto-intersection whose delay
/// buffers take every word over {1, 2}: 2^k states at delay k, so the
/// expansion grows exponentially long before a delay of 64 is reached.
fn free_speed_leaf() -> MultiTapeFst<RealWeight> {
    let mut m = MultiTapeFst::<RealWeight>::new(2);
    m.add_state();
    m.set_start(0);
    m.set_final(0, RealWeight::one());
    for l in [[1, 0], [2, 0], [0, 1], [0, 2]] {
        m.add_arc(0, &l, RealWeight::new(0.5), 0).unwrap();
    }
    m
}

#[test]
fn default_budgets_stop_an_exponential_intersection() {
    // with the default options the compilation must end with a budget
    // error, not exhaust memory; `None` budgets mean the defaults too.
    let inputs = vec![free_speed_leaf(), free_speed_leaf()];
    let r = Recipe::Intersect(vec![Recipe::Leaf(0), Recipe::Leaf(1)]);
    // (one run, with `None`; the default options hold the same budgets, as
    // asserted below. the refusal takes about 24 s in a debug build.)
    let options = PlanOptions {
        max_states: None,
        max_work: None,
        ..PlanOptions::default()
    };
    let got = compile_plan(&inputs, &r, &[], &options);
    assert!(
        matches!(
            got,
            Err(Error::BudgetExceeded { .. } | Error::WorkBudgetExceeded { .. })
        ),
        "{:?}",
        got.map(|p| p.machine.num_states())
    );
    let d = PlanOptions::default();
    assert_eq!(d.max_states, Some(arcweight::plan::DEFAULT_MAX_STATES));
    assert_eq!(d.max_work, Some(arcweight::plan::DEFAULT_MAX_WORK));
}

#[test]
fn a_larger_budget_is_honoured() {
    // the budgets are limits, not fixed sizes: a plan within an explicitly
    // raised budget compiles exactly as with the default.
    let spec = Spec::new(2, &[(1, 1)], &[(0, 1, 1, 1, 1), (1, 2, 2, 1, 1)]);
    let inputs = vec![leaf::<RealWeight>(&spec), leaf::<RealWeight>(&spec)];
    let r = Recipe::Compose(vec![Recipe::Leaf(0), Recipe::Leaf(1)]);
    let a = compile_plan(&inputs, &r, &[], &PlanOptions::default()).unwrap();
    let big = PlanOptions {
        max_states: Some(usize::MAX),
        max_work: Some(usize::MAX),
        ..PlanOptions::default()
    };
    let b = compile_plan(&inputs, &r, &[], &big).unwrap();
    assert_eq!(a.machine.num_states(), b.machine.num_states());
    assert_eq!(a.stats.visited_states, b.stats.visited_states);
}
