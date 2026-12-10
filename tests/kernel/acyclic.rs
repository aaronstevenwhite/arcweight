//! The minimal acyclic builder (Daciuk et al. 2000) against determinization
//! and minimization of the union of the same words.

use std::collections::{BTreeMap, VecDeque};

use arcweight::algorithms::{
    MinimalAcyclicBuilder, connect, determinize, minimal_acyclic_acceptor, minimize,
};
use arcweight::prelude::*;
use proptest::prelude::*;

type W = TropicalWeight;

/// A deterministic machine renumbered by a breadth-first search from the
/// start state taking arcs in label order: its final states and its arcs
/// `(source, label, target)`. Two deterministic machines are isomorphic
/// exactly when these are equal.
fn canonical(m: &VectorFst<W>) -> (Vec<u32>, Vec<(u32, u32, u32)>) {
    let Some(start) = m.start() else {
        return (Vec::new(), Vec::new());
    };
    let mut number = BTreeMap::from([(start, 0u32)]);
    let mut queue = VecDeque::from([start]);
    let (mut finals, mut arcs) = (Vec::new(), Vec::new());
    while let Some(q) = queue.pop_front() {
        let s = number[&q];
        if let Some(w) = m.final_weight(q) {
            assert_eq!(*w, W::one(), "an unweighted acceptor");
            finals.push(s);
        }
        let mut out: Vec<_> = m.arcs(q).collect();
        out.sort_by_key(|a| a.ilabel);
        for a in out {
            assert_eq!(
                (a.ilabel, a.weight),
                (a.olabel, W::one()),
                "an unweighted acceptor"
            );
            let next = number.len() as u32;
            let t = *number.entry(a.nextstate).or_insert_with(|| {
                queue.push_back(a.nextstate);
                next
            });
            arcs.push((s, a.ilabel, t));
        }
    }
    finals.sort_unstable();
    (finals, arcs)
}

/// The union of `words` as one chain each from a shared start state,
/// determinized, minimized and trimmed.
fn by_minimization(words: &[Vec<u32>]) -> VectorFst<W> {
    let mut chains = VectorFst::<W>::new();
    let start = chains.add_state();
    chains.set_start(start);
    for word in words {
        let mut q = start;
        for &label in word {
            let next = chains.add_state();
            chains.add_arc(q, Arc::new(label, label, W::one(), next));
            q = next;
        }
        chains.set_final(q, W::one());
    }
    let d: VectorFst<W> = determinize(&chains).unwrap();
    let m: VectorFst<W> = minimize(&d).unwrap();
    connect(&m).unwrap()
}

fn words() -> impl Strategy<Value = Vec<Vec<u32>>> {
    prop::collection::vec(prop::collection::vec(1u32..=3, 0..6), 0..14).prop_map(|mut w| {
        w.sort();
        w.dedup();
        w
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

    /// The builder's acceptor is the minimal deterministic acceptor of the
    /// words: the machine `determinize` then `minimize` give, up to the
    /// numbering of its states. Words repeated in the input add nothing.
    #[test]
    fn the_builder_gives_the_minimal_acceptor(words in words(), repeat in any::<prop::sample::Index>()) {
        let built: VectorFst<W> = minimal_acyclic_acceptor(&words).unwrap();
        let expected = by_minimization(&words);
        prop_assert_eq!(built.num_states(), expected.num_states());
        prop_assert_eq!(canonical(&built), canonical(&expected));
        if !words.is_empty() {
            let mut doubled = words.clone();
            let i = repeat.index(words.len());
            doubled.insert(i, words[i].clone());
            let again: VectorFst<W> = minimal_acyclic_acceptor(&doubled).unwrap();
            prop_assert_eq!(canonical(&again), canonical(&expected));
        }
    }

    /// A word out of order is refused, with an error naming both words, and
    /// leaves the builder as it was: the words added after it give the
    /// acceptor of the words in order.
    #[test]
    fn a_word_out_of_order_is_refused_and_changes_nothing(words in words()) {
        prop_assume!(words.len() >= 2);
        let mut builder = MinimalAcyclicBuilder::new();
        builder.add(&words[1]).unwrap();
        let err = builder.add(&words[0]).unwrap_err();
        let refused = matches!(err, Error::Precondition { .. });
        prop_assert!(refused, "{:?}", err);
        prop_assert!(err.to_string().contains("lexicographic order"), "{}", err);
        for w in &words[2..] {
            builder.add(w).unwrap();
        }
        let built: VectorFst<W> = builder.finish();
        prop_assert_eq!(canonical(&built), canonical(&by_minimization(&words[1..])));
    }
}

#[test]
fn epsilon_in_a_word_is_refused() {
    let err = minimal_acyclic_acceptor::<W, VectorFst<W>, _, _>([vec![1, 0, 2]]).unwrap_err();
    assert!(matches!(err, Error::Precondition { .. }));
    assert!(err.to_string().contains("epsilon"), "{err}");
}

#[test]
fn a_prefix_comes_before_its_extensions() {
    let refused = minimal_acyclic_acceptor::<W, VectorFst<W>, _, _>([vec![1, 2], vec![1]]);
    assert!(refused.is_err());
    let built: VectorFst<W> = minimal_acyclic_acceptor([vec![], vec![1], vec![1, 2]]).unwrap();
    assert_eq!(
        canonical(&built),
        (vec![0, 1, 2], vec![(0, 1, 1), (1, 2, 2)])
    );
}

#[test]
fn no_words_give_the_machine_without_states() {
    let built: VectorFst<W> = minimal_acyclic_acceptor(Vec::<Vec<u32>>::new()).unwrap();
    assert_eq!(built.num_states(), 0);
    assert_eq!(built.start(), None);
}
