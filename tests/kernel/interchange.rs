//! Round trips through the array schema, and refusal of malformed arrays.

use crate::machines::{self, Bridge, GenParams, acyclic_spec, cyclic_spec};
use arcweight::algorithms::compose::{ComposeOptions, SequenceFilter, compose_with_provenance};
use arcweight::interchange::{
    ArrayWeight, MachineArrays, SCHEMA_VERSION, arc_offsets, from_arrays, to_arrays,
};
use arcweight::prelude::*;
use proptest::prelude::*;

fn same_machine<W: Semiring, A: Fst<W>, B: Fst<W>>(a: &A, b: &B) -> bool {
    a.num_states() == b.num_states()
        && a.start() == b.start()
        && a.states().all(|s| {
            a.final_weight(s) == b.final_weight(s)
                && a.arcs(s).collect::<Vec<_>>() == b.arcs(s).collect::<Vec<_>>()
        })
}

fn round_trip<W: Bridge + ArrayWeight>(spec: &machines::Spec) -> std::result::Result<(), String> {
    let f = machines::build::<W>(spec);
    let arrays = to_arrays(&f);
    arrays.validate().map_err(|e| e.to_string())?;
    let back: VectorFst<W> = from_arrays(&arrays).map_err(|e| e.to_string())?;
    if !same_machine(&f, &back) {
        return Err("round trip changed the machine".into());
    }
    if to_arrays(&back) != arrays {
        return Err("arrays differ after a round trip".into());
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn arrays_round_trip_every_semiring(s in cyclic_spec(GenParams::default())) {
        round_trip::<LogWeight>(&s).map_err(TestCaseError::fail)?;
        round_trip::<TropicalWeight>(&s).map_err(TestCaseError::fail)?;
        round_trip::<ProbabilityWeight>(&s).map_err(TestCaseError::fail)?;
        round_trip::<RealWeight>(&s).map_err(TestCaseError::fail)?;
        round_trip::<BooleanWeight>(&s).map_err(TestCaseError::fail)?;
        round_trip::<IntegerWeight>(&s).map_err(TestCaseError::fail)?;
    }

    /// Provenance arrays recompute every composed arc weight from the leaf
    /// weight arrays, the way a caller holding weights elsewhere would.
    #[test]
    fn provenance_arrays_recompute_weights(
        a in acyclic_spec(GenParams::default()),
        b in acyclic_spec(GenParams::default()),
    ) {
        let fa = machines::build::<RealWeight>(&a);
        let fb = machines::build::<RealWeight>(&b);
        let (c, prov): (VectorFst<RealWeight>, _) =
            compose_with_provenance(&fa, &fb, SequenceFilter::default(), &ComposeOptions::default())
                .unwrap();
        let (aa, ab, ac) = (to_arrays(&fa), to_arrays(&fb), to_arrays(&c));
        let (oa, ob) = (arc_offsets(&fa), arc_offsets(&fb));
        prop_assert_eq!(&oa, &aa.arc_offsets);
        let p = prov.to_arrays(&[&oa, &ob]).unwrap();
        prop_assert_eq!(p.num_arcs as usize, ac.num_arcs());
        let leaves = [&aa, &ab];
        for arc in 0..ac.num_arcs() {
            let mut w = 1.0;
            for leaf in 0..2 {
                let row = arc * 2 + leaf;
                for k in p.arc_source_offsets[row] as usize..p.arc_source_offsets[row + 1] as usize {
                    prop_assert_eq!(p.arc_source_kinds[k], 0);
                    w *= leaves[leaf].arc_weights[p.arc_source_indices[k] as usize];
                }
            }
            prop_assert_eq!(w, ac.arc_weights[arc]);
        }
        // The single-id form agrees with the CSR form.
        let ids = prov.single_arc_ids(0, &oa).unwrap();
        for (arc, &id) in ids.iter().enumerate() {
            let row = arc * 2;
            let (lo, hi) = (p.arc_source_offsets[row] as usize, p.arc_source_offsets[row + 1] as usize);
            prop_assert_eq!(id, if lo == hi { -1 } else { p.arc_source_indices[lo] });
        }
    }
}

fn sample() -> MachineArrays {
    let mut f = VectorFst::<LogWeight>::new();
    let s0 = f.add_state();
    let s1 = f.add_state();
    f.set_start(s0);
    f.set_final(s1, LogWeight::new(0.25));
    f.add_arc(s0, Arc::new(1, 2, LogWeight::new(0.5), s1));
    to_arrays(&f)
}

#[test]
fn malformed_arrays_are_refused() {
    let ok = sample();
    assert_eq!(ok.schema_version, SCHEMA_VERSION);
    let cases: Vec<(&str, Box<dyn Fn(&mut MachineArrays)>)> = vec![
        ("version", Box::new(|a| a.schema_version = 99)),
        (
            "offsets length",
            Box::new(|a| a.arc_offsets.pop().map(|_| ()).unwrap()),
        ),
        ("offsets start", Box::new(|a| a.arc_offsets[0] = 1)),
        ("target", Box::new(|a| a.arc_targets[0] = 7)),
        ("negative target", Box::new(|a| a.arc_targets[0] = -1)),
        ("start", Box::new(|a| a.start = 5)),
        ("label", Box::new(|a| a.arc_labels[0] = -3)),
        ("label width", Box::new(|a| a.arc_labels[0] = 1 << 40)),
        ("weights length", Box::new(|a| a.arc_weights.push(0.0))),
        (
            "symbols length",
            Box::new(|a| a.symbols.pop().map(|_| ()).unwrap()),
        ),
        (
            "symbol missing",
            Box::new(|a| a.symbols[0] = Some(SymbolTable::new())),
        ),
    ];
    for (what, mutate) in cases {
        let mut a = ok.clone();
        mutate(&mut a);
        let r: Result<VectorFst<LogWeight>> = from_arrays(&a);
        assert!(r.is_err(), "{what} was accepted");
    }
    // Encoding mismatch: log arrays into the probability semiring.
    let r: Result<VectorFst<ProbabilityWeight>> = from_arrays(&ok);
    assert!(r.is_err());
    // Values outside the domain.
    let mut a = ok.clone();
    a.arc_weights[0] = f64::NAN;
    assert!(from_arrays::<LogWeight, VectorFst<LogWeight>>(&a).is_err());
    assert!(
        TropicalWeight::from_f64(0.1).is_err(),
        "0.1 is not exact in f32"
    );
    assert!(TropicalWeight::from_f64(0.5).is_ok());
    assert!(ProbabilityWeight::from_f64(-1.0).is_err());
    assert!(BooleanWeight::from_f64(0.5).is_err());
    assert!(IntegerWeight::from_f64(1.5).is_err());
    assert!(IntegerWeight::from_f64(1e17).is_err());
}

#[test]
fn zero_and_one_encode_as_documented() {
    assert_eq!(LogWeight::zero().to_f64(), f64::INFINITY);
    assert_eq!(LogWeight::one().to_f64(), 0.0);
    assert_eq!(TropicalWeight::zero().to_f64(), f64::INFINITY);
    assert_eq!(TropicalWeight::one().to_f64(), 0.0);
    assert_eq!(ProbabilityWeight::zero().to_f64(), 0.0);
    assert_eq!(RealWeight::one().to_f64(), 1.0);
    assert_eq!(MinWeight::zero().to_f64(), f64::INFINITY);
    assert_eq!(MinWeight::one().to_f64(), f64::NEG_INFINITY);
    assert_eq!(MaxWeight::zero().to_f64(), f64::NEG_INFINITY);
    assert_eq!(MaxWeight::one().to_f64(), f64::INFINITY);
}

#[test]
fn symbol_tables_travel_with_machines() {
    use arcweight::interchange::{from_arrays_with_symbols, to_arrays_with_symbols};
    use arcweight::multitape::MultiTapeFst;
    use arcweight::utils::TapeSymbols;
    use std::sync::Arc as Shared;

    let mut isyms = SymbolTable::new();
    let cat = isyms.add_symbol("cat");
    let mut osyms = SymbolTable::new();
    let katze = osyms.add_symbol("Katze");
    let mut f = VectorFst::<LogWeight>::new();
    let s0 = f.add_state();
    let s1 = f.add_state();
    f.set_start(s0);
    f.set_final(s1, LogWeight::one());
    f.add_arc(s0, Arc::new(cat, katze, LogWeight::new(0.5), s1));
    f.set_tape_symbols(0, Some(Shared::new(isyms.clone())))
        .unwrap();
    f.set_tape_symbols(1, Some(Shared::new(osyms.clone())))
        .unwrap();
    assert!(f.set_tape_symbols(2, None).is_err());

    let a = to_arrays_with_symbols(&f);
    assert_eq!(a.symbols[0].as_ref().unwrap().find(cat), Some("cat"));
    let back: VectorFst<LogWeight> = from_arrays_with_symbols(&a).unwrap();
    assert_eq!(back.tape_symbols(1).unwrap().find(katze), Some("Katze"));
    assert_eq!(to_arrays_with_symbols(&back), a);

    // Three tapes with multi-character symbols, through arrays and back.
    let mut m = MultiTapeFst::<TropicalWeight>::new(3);
    let p = m.add_state();
    let q = m.add_state();
    m.set_start(p);
    m.set_final(q, TropicalWeight::new(1.5));
    let mut t2 = SymbolTable::new();
    let ph = t2.add_symbol("[+plural]");
    m.add_arc(p, &[cat, 0, ph], TropicalWeight::new(0.25), q)
        .unwrap();
    m.set_tape_symbols(0, Some(Shared::new(isyms))).unwrap();
    m.set_tape_symbols(2, Some(Shared::new(t2))).unwrap();
    let a = m.to_arrays();
    assert_eq!(a.num_tapes, 3);
    assert_eq!(a.tape_labels(2), &[ph as i64]);
    let back = MultiTapeFst::<TropicalWeight>::from_arrays(&a).unwrap();
    assert_eq!(back, m);
    assert_eq!(back.tape_symbols(2).unwrap().find(ph), Some("[+plural]"));
    // Selecting tapes carries their tables.
    let sel = m.select_tapes(&[2, 0]).unwrap();
    assert!(sel.tape_symbols(0).is_some() && sel.tape_symbols(1).is_some());
    // A label missing from its tape's table is refused.
    let mut bad = a.clone();
    bad.arc_labels[2] = 99;
    assert!(MultiTapeFst::<TropicalWeight>::from_arrays(&bad).is_err());
}
