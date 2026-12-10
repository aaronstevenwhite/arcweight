//! The provenance laws, checked generically: every output arc weight and
//! final weight is the product of the leaf weights its provenance lists.

use crate::machines::Bridge;
use arcweight::algorithms::compose::{Provenance, WeightSource};
use arcweight::prelude::*;

type TestResult = std::result::Result<(), String>;

/// Checks the weight laws of `prov` for `out` built from `leaves`.
pub fn check_laws<W: Bridge, F: ExpandedFst<W>, M: Fst<W>>(
    leaves: &[&F],
    out: &M,
    prov: &Provenance,
) -> TestResult {
    if prov.num_leaves() != leaves.len() {
        return Err(format!(
            "{} leaves recorded, {} given",
            prov.num_leaves(),
            leaves.len()
        ));
    }
    if prov.num_states() != out.num_states() || prov.num_arcs() != out.num_arcs_total() {
        return Err("provenance size differs from the machine".into());
    }
    let factor = |leaf: usize, src: &WeightSource| -> std::result::Result<W, String> {
        let f = leaves[leaf];
        match src {
            WeightSource::Arc(r) => f
                .arcs_slice(r.state)
                .get(r.position as usize)
                .map(|a| a.weight.clone())
                .ok_or_else(|| format!("leaf {leaf} has no arc {r:?}")),
            WeightSource::Final(q) => f
                .final_weight(*q)
                .cloned()
                .ok_or_else(|| format!("leaf {leaf} state {q} is not final")),
        }
    };
    let mut a = 0usize;
    for s in out.states() {
        for (l, &q) in prov.leaf_states(s).iter().enumerate() {
            if q != NO_STATE_ID && q as usize >= leaves[l].num_states() {
                return Err(format!("state {s}: leaf {l} state {q} out of range"));
            }
        }
        let mut fw = W::one();
        let mut any_final = false;
        for l in 0..leaves.len() {
            for &r in prov.final_arc_sources(s, l) {
                any_final = true;
                fw = fw.times(&factor(l, &WeightSource::Arc(r))?);
            }
            for &q in prov.final_sources(s, l) {
                any_final = true;
                fw = fw.times(&factor(l, &WeightSource::Final(q))?);
            }
        }
        match out.final_weight(s) {
            Some(w) if !prov.is_reweighted() && (any_final || *w != W::one()) && *w != fw => {
                return Err(format!("state {s}: final weight {w} but sources give {fw}"));
            }
            None if any_final => {
                return Err(format!("state {s}: not final but lists final sources"));
            }
            _ => {}
        }
        for arc in out.arcs(s) {
            let mut w = W::one();
            for l in 0..leaves.len() {
                for src in prov.arc_sources(a, l) {
                    w = w.times(&factor(l, src)?);
                }
            }
            if !prov.is_reweighted() && w != arc.weight {
                return Err(format!(
                    "arc {a} of state {s}: weight {} but sources give {w}",
                    arc.weight
                ));
            }
            a += 1;
        }
    }
    Ok(())
}
