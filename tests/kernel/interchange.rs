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
        round_trip::<Tropical64Weight>(&s).map_err(TestCaseError::fail)?;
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

// ------------------------------------------- semiring conversions (item 4)

/// The relation of `f` as masses, by enumeration of an acyclic machine.
fn masses<W: Bridge<O = crate::oracle::Real>>(
    f: &VectorFst<W>,
) -> Vec<((Vec<u32>, Vec<u32>), f64)> {
    let m = machines::to_oracle::<W, _>(f);
    crate::oracle::relation(&m, m.num_states.max(1))
        .into_iter()
        .map(|(k, w)| (k, w.0))
        .filter(|(_, w)| *w != 0.0)
        .collect()
}

fn same_masses(
    what: &str,
    a: &[((Vec<u32>, Vec<u32>), f64)],
    b: &[((Vec<u32>, Vec<u32>), f64)],
) -> std::result::Result<(), TestCaseError> {
    prop_assert_eq!(a.len(), b.len(), "{}: supports differ", what);
    for ((ka, wa), (kb, wb)) in a.iter().zip(b) {
        prop_assert_eq!(ka, kb, "{}", what);
        prop_assert!(
            (wa - wb).abs() <= 1e-12 * wa.abs().max(wb.abs()),
            "{}: {} vs {}",
            what,
            wa,
            wb
        );
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn semiring_conversions_preserve_path_sums(spec in acyclic_spec(GenParams::default())) {
        use arcweight::algorithms::convert_semiring;
        let log = machines::build::<LogWeight>(&spec);
        let prob = machines::build::<ProbabilityWeight>(&spec);
        let real = machines::build::<RealWeight>(&spec);
        let want = masses(&log);
        let lp: VectorFst<ProbabilityWeight> = convert_semiring(&log).unwrap();
        same_masses("log -> probability", &want, &masses(&lp))?;
        let lr: VectorFst<RealWeight> = convert_semiring(&log).unwrap();
        same_masses("log -> real", &want, &masses(&lr))?;
        let pl: VectorFst<LogWeight> = convert_semiring(&prob).unwrap();
        same_masses("probability -> log", &masses(&prob), &masses(&pl))?;
        let pr: VectorFst<RealWeight> = convert_semiring(&prob).unwrap();
        same_masses("probability -> real", &masses(&prob), &masses(&pr))?;
        let rp: VectorFst<ProbabilityWeight> = convert_semiring(&real).unwrap();
        same_masses("real -> probability", &masses(&real), &masses(&rp))?;
        let rl: VectorFst<LogWeight> = convert_semiring(&real).unwrap();
        same_masses("real -> log", &masses(&real), &masses(&rl))?;
        // log -> probability -> log returns the costs within rounding
        let back: VectorFst<LogWeight> = convert_semiring(&lp).unwrap();
        for q in 0..log.num_states() as StateId {
            for (a, b) in log.arcs(q).zip(back.arcs(q)) {
                prop_assert!((a.weight.value() - b.weight.value()).abs() <= 1e-12 * a.weight.value().abs().max(1.0));
            }
        }
        // integer -> real is exact on counts
        let int = machines::build::<IntegerWeight>(&spec);
        let ir: VectorFst<RealWeight> = convert_semiring(&int).unwrap();
        let m = machines::to_oracle::<IntegerWeight, _>(&int);
        let counts: Vec<_> = crate::oracle::relation(&m, m.num_states.max(1))
            .into_iter()
            .map(|(k, w)| (k, w.0 as f64))
            .filter(|(_, w)| *w != 0.0)
            .collect();
        same_masses("integer -> real", &counts, &masses(&ir))?;
        let back: VectorFst<IntegerWeight> = convert_semiring(&ir).unwrap();
        prop_assert!(same_machine(&int, &back));
        // tropical <-> log keep every path's cost exactly (products only)
        let trop = machines::build::<TropicalWeight>(&spec);
        let tl: VectorFst<LogWeight> = convert_semiring(&trop).unwrap();
        let lt: VectorFst<TropicalWeight> = convert_semiring(&tl).unwrap();
        prop_assert!(same_machine(&trop, &lt));
        // tropical -> tropical64 -> tropical is the identity, and so is
        // tropical64 -> log -> tropical64 (both hold f64 costs)
        let wide: VectorFst<Tropical64Weight> = convert_semiring(&trop).unwrap();
        prop_assert!(same_machine(&machines::build::<Tropical64Weight>(&spec), &wide));
        let narrow: VectorFst<TropicalWeight> = convert_semiring(&wide).unwrap();
        prop_assert!(same_machine(&trop, &narrow));
        let wl: VectorFst<LogWeight> = convert_semiring(&wide).unwrap();
        let lw: VectorFst<Tropical64Weight> = convert_semiring(&wl).unwrap();
        prop_assert!(same_machine(&wide, &lw));
        // into Boolean: the support (no sum cancels in these semirings)
        let b: VectorFst<BooleanWeight> = convert_semiring(&prob).unwrap();
        let mb = machines::to_oracle::<BooleanWeight, _>(&b);
        let support: Vec<_> = crate::oracle::relation(&mb, mb.num_states.max(1)).into_keys().collect();
        let want_support: Vec<_> = masses(&prob).into_iter().map(|(k, _)| k).collect();
        prop_assert_eq!(support, want_support);
    }
}

#[test]
fn semiring_conversions_refuse_what_the_target_cannot_hold() {
    use arcweight::algorithms::convert_semiring;
    // one state, final weight `w`, preceded by an arc with an ordinary weight
    fn one<W: Semiring>(arc: W, w: W) -> VectorFst<W> {
        let mut f = VectorFst::new();
        let (s, t) = (f.add_state(), f.add_state());
        f.set_start(s);
        f.add_arc(s, Arc::new(1, 1, arc, t));
        f.set_final(t, w);
        f
    }
    let refused = |r: Result<()>| matches!(r, Err(Error::InvalidOperation(_)));
    let ok = RealWeight::new(0.5);
    for v in [-0.5, f64::NAN] {
        assert!(refused(
            convert_semiring::<_, ProbabilityWeight, _, VectorFst<_>>(&one(ok, RealWeight::new(v)))
                .map(|_| ())
        ));
    }
    for v in [-0.5, f64::NAN, f64::INFINITY] {
        assert!(refused(
            convert_semiring::<_, LogWeight, _, VectorFst<_>>(&one(ok, RealWeight::new(v)))
                .map(|_| ())
        ));
    }
    for v in [0.5, 1e300, f64::NAN] {
        assert!(refused(
            convert_semiring::<_, IntegerWeight, _, VectorFst<_>>(&one(ok, RealWeight::new(v)))
                .map(|_| ())
        ));
    }
    // a cost of -inf is an infinite mass
    let lok = LogWeight::new(1.0);
    assert!(refused(
        convert_semiring::<_, ProbabilityWeight, _, VectorFst<_>>(&one(
            lok,
            LogWeight::new(f64::NEG_INFINITY)
        ))
        .map(|_| ())
    ));
    // a cost of +inf is the zero mass: a state with it is not final, before
    // and after
    let z: VectorFst<ProbabilityWeight> =
        convert_semiring(&one(lok, LogWeight::new(f64::INFINITY))).unwrap();
    assert!(z.final_weight(1).is_none());
    let a: VectorFst<ProbabilityWeight> =
        convert_semiring(&one(LogWeight::new(f64::INFINITY), lok)).unwrap();
    assert_eq!(*a.arcs(0).next().unwrap().weight.value(), 0.0);
    let iok = IntegerWeight::new(2);
    assert!(refused(
        convert_semiring::<_, ProbabilityWeight, _, VectorFst<_>>(&one(
            iok,
            IntegerWeight::new(-1)
        ))
        .map(|_| ())
    ));
    assert!(refused(
        convert_semiring::<_, RealWeight, _, VectorFst<_>>(&one(iok, IntegerWeight::new(1 << 54)))
            .map(|_| ())
    ));
    assert!(refused(
        convert_semiring::<_, RealWeight, _, VectorFst<_>>(&one(iok, IntegerWeight::new(i64::MIN)))
            .map(|_| ())
    ));
    // the neighbouring ordinary weights convert
    let r: VectorFst<IntegerWeight> =
        convert_semiring(&one(RealWeight::new(3.0), RealWeight::new(-4.0))).unwrap();
    assert_eq!(*r.final_weight(1).unwrap().value(), -4);
}

/// The 64-bit tropical, min and max weights take every value of their
/// encoding unchanged, where the 32-bit types refuse a value `f32` cannot
/// hold; both widths refuse NaN, and the tropical ones refuse `-inf` (a
/// divergent cost, not a value of the semiring's domain).
#[test]
fn the_64_bit_weights_take_values_f32_cannot_hold() {
    let fine = 1e3 + 1e-9;
    assert_eq!(*Tropical64Weight::from_f64(fine).unwrap().value(), fine);
    assert_eq!(*Min64Weight::from_f64(fine).unwrap().value(), fine);
    assert_eq!(*Max64Weight::from_f64(fine).unwrap().value(), fine);
    assert!(TropicalWeight::from_f64(fine).is_err());
    assert!(MinWeight::from_f64(fine).is_err());
    assert!(MaxWeight::from_f64(fine).is_err());
    assert!(Tropical64Weight::from_f64(f64::NAN).is_err());
    assert!(Min64Weight::from_f64(f64::NAN).is_err());
    assert!(Max64Weight::from_f64(f64::NAN).is_err());
    assert!(Tropical64Weight::from_f64(f64::NEG_INFINITY).is_err());
    assert!(TropicalWeight::from_f64(f64::NEG_INFINITY).is_err());
    for v in [
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        f64::MIN_POSITIVE / 2.0,
        f64::MAX,
    ] {
        assert_eq!(
            Min64Weight::from_f64(v).unwrap().to_f64().to_bits(),
            v.to_bits()
        );
        assert_eq!(
            Max64Weight::from_f64(v).unwrap().to_f64().to_bits(),
            v.to_bits()
        );
    }
    assert_eq!(Tropical64Weight::ENCODING, TropicalWeight::ENCODING);
    assert_eq!(Min64Weight::ENCODING, MinWeight::ENCODING);
    assert_eq!(Max64Weight::ENCODING, MaxWeight::ENCODING);
    assert_eq!(Tropical64Weight::zero().to_f64(), f64::INFINITY);
    assert_eq!(Tropical64Weight::one().to_f64(), 0.0);
    assert_eq!(Min64Weight::one().to_f64(), f64::NEG_INFINITY);
    assert_eq!(Max64Weight::zero().to_f64(), f64::NEG_INFINITY);
    // a machine with such a cost travels through the arrays unchanged, and
    // the 32-bit importer refuses those arrays rather than round them
    let mut f = VectorFst::<Tropical64Weight>::new();
    let (s, t) = (f.add_state(), f.add_state());
    f.set_start(s);
    f.set_final(t, Tropical64Weight::new(fine));
    f.add_arc(s, Arc::new(1, 2, Tropical64Weight::new(-fine), t));
    let arrays = to_arrays(&f);
    let back: VectorFst<Tropical64Weight> = from_arrays(&arrays).unwrap();
    assert!(same_machine(&f, &back));
    assert!(from_arrays::<TropicalWeight, VectorFst<TropicalWeight>>(&arrays).is_err());
    let mut m = VectorFst::<Min64Weight>::new();
    let q = m.add_state();
    m.set_start(q);
    m.set_final(q, Min64Weight::new(fine));
    let back: VectorFst<Min64Weight> = from_arrays(&to_arrays(&m)).unwrap();
    assert!(same_machine(&m, &back));
    assert!(from_arrays::<MinWeight, VectorFst<MinWeight>>(&to_arrays(&m)).is_err());
}
