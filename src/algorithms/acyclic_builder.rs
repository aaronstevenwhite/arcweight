//! Incremental construction of the minimal acyclic acceptor of a sorted
//! list of words.
//!
//! [`MinimalAcyclicBuilder`] takes words in lexicographic order and keeps the
//! acceptor minimal as it grows (Daciuk, Mihov, Watson, and Watson 2000,
//! algorithm 1): only the path of the last word added can still change, so
//! when a word arrives, the part of the previous word's path below their
//! common prefix is final, and each of its states is replaced by an
//! equivalent state already built (one with the same finality and the same
//! arcs to the same states) or registered as new. Each state is compared
//! once, by a hash of its finality and arcs, so building takes time linear in
//! the total length of the words (times the cost of hashing a state's arcs)
//! and never holds more than the minimal acceptor plus the last word's path.
//!
//! [`minimal_acyclic_acceptor`] builds from a list at once. The result is the
//! machine [`determinize`](crate::algorithms::determinize()) then
//! [`minimize`](crate::algorithms::minimize()) give for the union of the
//! words, up to the numbering of its states.
//!
//! # References
//!
//! \[1\] Jan Daciuk, Stoyan Mihov, Bruce W. Watson, and Richard E. Watson.
//!     2000. Incremental construction of minimal acyclic finite-state
//!     automata. *Computational Linguistics* 26, 1 (2000), 3-16.
//!     <https://doi.org/10.1162/089120100561601>

use crate::arc::Arc;
use crate::fst::{Label, MutableFst, StateId};
use crate::semiring::Semiring;
use crate::{Error, Result};
use rustc_hash::FxHashMap;

/// A state under construction: whether it is final, and its arcs as
/// `(label, target)` in increasing label order.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct Node {
    is_final: bool,
    arcs: Vec<(Label, usize)>,
}

/// Builds the minimal acyclic acceptor of words added in lexicographic
/// order (Daciuk et al. 2000).
///
/// Words are sequences of labels, compared lexicographically (a proper
/// prefix before its extensions). Each word must be no less than the one
/// before it; a word equal to the one before it adds nothing. Label 0 is
/// epsilon, which no word may contain.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::algorithms::MinimalAcyclicBuilder;
///
/// let mut builder = MinimalAcyclicBuilder::new();
/// for word in [&[1, 2][..], &[1, 2, 3], &[2, 2], &[2, 2, 3]] {
///     builder.add(word)?;
/// }
/// // 1 and 2 lead to one state, which reads 2 to a final state that reads 3
/// // to another
/// let fst: VectorFst<TropicalWeight> = builder.finish();
/// assert_eq!(fst.num_states(), 4);
///
/// let mut out_of_order = MinimalAcyclicBuilder::new();
/// out_of_order.add(&[2])?;
/// assert!(out_of_order.add(&[1]).is_err());
/// # Ok::<(), arcweight::Error>(())
/// ```
#[derive(Debug)]
pub struct MinimalAcyclicBuilder {
    /// Every state built; those replaced by an equivalent state are left
    /// unreferenced and dropped by [`finish`](Self::finish).
    nodes: Vec<Node>,
    /// The registered states by their contents.
    register: FxHashMap<Node, usize>,
    /// The states of the last word's path, the start state first.
    path: Vec<usize>,
    /// The last word added.
    last: Option<Vec<Label>>,
}

impl Default for MinimalAcyclicBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl MinimalAcyclicBuilder {
    /// A builder holding no word.
    pub fn new() -> Self {
        MinimalAcyclicBuilder {
            nodes: vec![Node::default()],
            register: FxHashMap::default(),
            path: vec![0],
            last: None,
        }
    }

    /// Adds `word`, which must be no less than the word added before it.
    ///
    /// # Errors
    ///
    /// [`Error::Precondition`] when `word` comes before the last word added
    /// in lexicographic order, or contains label 0 (epsilon); the builder is
    /// unchanged.
    pub fn add(&mut self, word: &[Label]) -> Result<()> {
        if word.contains(&0) {
            return Err(Error::Precondition {
                algorithm: "MinimalAcyclicBuilder::add",
                message: format!("the word {word:?} contains label 0, which is epsilon"),
            });
        }
        let common = match &self.last {
            Some(last) => {
                if word < last.as_slice() {
                    return Err(Error::Precondition {
                        algorithm: "MinimalAcyclicBuilder::add",
                        message: format!(
                            "words must be added in lexicographic order: {word:?} comes \
                             before {last:?}, the word added before it"
                        ),
                    });
                }
                if word == last.as_slice() {
                    return Ok(());
                }
                last.iter().zip(word).take_while(|(a, b)| a == b).count()
            }
            None => 0,
        };
        // the previous word's path below the common prefix can no longer
        // change: replace or register it, deepest state first
        self.settle(common);
        let mut state = self.path[common];
        for &label in &word[common..] {
            let next = self.nodes.len();
            self.nodes.push(Node::default());
            self.nodes[state].arcs.push((label, next));
            self.path.push(next);
            state = next;
        }
        self.nodes[state].is_final = true;
        self.last = Some(word.to_vec());
        Ok(())
    }

    /// Replaces or registers the states of the last word's path below
    /// position `depth`, deepest first, and shortens the path to `depth + 1`
    /// states.
    fn settle(&mut self, depth: usize) {
        while self.path.len() > depth + 1 {
            let child = self.path.pop().expect("the path is longer than depth + 1");
            let parent = *self.path.last().expect("the start state stays on the path");
            let node = self.nodes[child].clone();
            match self.register.get(&node) {
                Some(&same) => {
                    let arc = self.nodes[parent]
                        .arcs
                        .last_mut()
                        .expect("a parent on the path has an arc to its child");
                    arc.1 = same;
                }
                None => {
                    self.register.insert(node, child);
                }
            }
        }
    }

    /// The minimal acceptor of the words added: arcs and final weights of
    /// weight one, states numbered in the order of a depth-first search from
    /// the start state taking arcs in increasing label order (the start
    /// state 0), each state's arcs in increasing label order. With no word
    /// added, the machine without states.
    pub fn finish<W, M>(mut self) -> M
    where
        W: Semiring,
        M: MutableFst<W> + Default,
    {
        let mut out = M::default();
        if self.last.is_none() {
            return out;
        }
        self.settle(0);
        let mut number: Vec<Option<StateId>> = vec![None; self.nodes.len()];
        let mut order = Vec::new();
        let mut stack = vec![0usize];
        while let Some(q) = stack.pop() {
            if number[q].is_some() {
                continue;
            }
            number[q] = Some(out.add_state());
            order.push(q);
            for &(_, t) in self.nodes[q].arcs.iter().rev() {
                if number[t].is_none() {
                    stack.push(t);
                }
            }
        }
        out.set_start(0);
        for &q in &order {
            let s = number[q].expect("numbered above");
            if self.nodes[q].is_final {
                out.set_final(s, W::one());
            }
            for &(label, t) in &self.nodes[q].arcs {
                let t = number[t].expect("every target is numbered");
                out.add_arc(s, Arc::new(label, label, W::one(), t));
            }
        }
        out
    }
}

/// Returns the minimal acyclic acceptor of `words`, given in lexicographic
/// order, with weights one (see [`MinimalAcyclicBuilder`]).
///
/// # Errors
///
/// [`Error::Precondition`] at the first word that comes before the one
/// before it, or that contains label 0.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::algorithms::minimal_acyclic_acceptor;
///
/// let words: [&[u32]; 3] = [&[1, 2], &[1, 3], &[2, 3]];
/// let fst: VectorFst<TropicalWeight> = minimal_acyclic_acceptor(words)?;
/// // 1 reads 2 or 3 and 2 reads 3 to one final state
/// assert_eq!(fst.num_states(), 4);
/// assert!(minimal_acyclic_acceptor::<TropicalWeight, VectorFst<_>, _, _>([&[2u32][..], &[1]]).is_err());
/// # Ok::<(), arcweight::Error>(())
/// ```
pub fn minimal_acyclic_acceptor<W, M, I, S>(words: I) -> Result<M>
where
    W: Semiring,
    M: MutableFst<W> + Default,
    I: IntoIterator<Item = S>,
    S: AsRef<[Label]>,
{
    let mut builder = MinimalAcyclicBuilder::new();
    for word in words {
        builder.add(word.as_ref())?;
    }
    Ok(builder.finish())
}
