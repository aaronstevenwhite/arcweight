//! Composition of three or more machines without intermediate machines.

use super::ComposeOptions;
use super::filter::SequenceFilter;
use super::lazy::LazyCompose;
use super::provenance::Provenance;
use super::source::{ArcSource, Leaf};
use crate::fst::{Fst, MutableFst};
use crate::semiring::Semiring;
use crate::{Error, Result};

/// The on-demand composition of a sequence of machines, as one
/// [`ArcSource`].
pub type ComposeChain<'a, W> = Box<dyn ArcSource<W> + 'a>;

/// Returns the on-demand composition $`T_1 \circ T_2 \circ \cdots \circ
/// T_n`$ of `machines`, associated to the left, under the
/// epsilon-sequencing filter at every node.
///
/// No intermediate machine is built: a state of the result is a tuple of
/// one state per machine (and one filter state per node), expanded when it
/// is read, and each node expands only the states of its left operand that
/// the node above it reaches. Every node keeps the expansions it computes
/// for the life of the chain, as [`LazyCompose`] does, and evicts none.
/// [`ComposeOptions::max_states`] bounds the number of states of every
/// node separately, and [`ComposeOptions::max_work`] the moves each node
/// examines. Provenance refers to the
/// machines as leaves `0..n` and is available through the
/// [`ArcSource`] methods or, for the whole reachable result, through
/// [`compose_chain_materialize`].
///
/// This is composition by nested on-demand expansion: each node may form
/// arcs and states of its left operand that the next machine cannot read.
/// [`ThreeWayCompose`](super::ThreeWayCompose) composes three machines into
/// the same machine without forming them, by matching the outer machines'
/// arcs together against the middle one.
///
/// # Semiring requirements
///
/// Commutative.
///
/// # Preconditions
///
/// At least one machine. Checked; refused.
///
/// # Complexity
///
/// Each expanded state of each node costs as in
/// [`compose`](super::compose); the number of states expanded at a node is
/// at most the number of its states reachable from the start state.
///
/// # Errors
///
/// Returns [`Error::InvalidOperation`] for an empty list,
/// [`Error::SemiringRequirement`] for a non-commutative semiring, and,
/// while expanding, [`Error::BudgetExceeded`] or
/// [`Error::WorkBudgetExceeded`] when a node exceeds its state or work
/// budget.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::compose::{compose_chain, ArcSource, ComposeOptions};
///
/// # fn main() -> arcweight::Result<()> {
/// let mut t = VectorFst::<LogWeight>::new();
/// let s0 = t.add_state();
/// let s1 = t.add_state();
/// t.set_start(s0);
/// t.set_final(s1, LogWeight::one());
/// t.add_arc(s0, Arc::new(1, 1, LogWeight::new(0.5), s1));
///
/// let chain = compose_chain(&[&t, &t, &t], &ComposeOptions::default())?;
/// assert_eq!(chain.num_leaves(), 3);
/// let start = chain.start()?.expect("every machine has a start state");
/// let arcs = chain.arcs(start)?;
/// assert_eq!(arcs.len(), 1);
/// assert_eq!(arcs[0].weight, LogWeight::new(1.5));
/// # Ok(())
/// # }
/// ```
pub fn compose_chain<'a, W, F>(
    machines: &[&'a F],
    options: &ComposeOptions,
) -> Result<ComposeChain<'a, W>>
where
    W: Semiring,
    F: Fst<W>,
{
    let (first, rest) = machines.split_first().ok_or_else(|| {
        Error::InvalidOperation("composition of an empty list of machines".into())
    })?;
    let mut acc: ComposeChain<'a, W> = Box::new(Leaf(*first));
    for m in rest {
        acc = Box::new(LazyCompose::new(
            acc,
            Leaf(*m),
            SequenceFilter::default(),
            options,
        )?);
    }
    Ok(acc)
}

/// Expands every reachable state of [`compose_chain`]`(machines, options)`
/// and returns the composed machine with its provenance over `n` leaves and
/// `n - 1` composition nodes.
///
/// # Errors
///
/// As for [`compose_chain`].
pub fn compose_chain_materialize<W, F, M>(
    machines: &[&F],
    options: &ComposeOptions,
) -> Result<(M, Provenance)>
where
    W: Semiring,
    F: Fst<W>,
    M: MutableFst<W> + Default,
{
    let (first, rest) = machines.split_first().ok_or_else(|| {
        Error::InvalidOperation("composition of an empty list of machines".into())
    })?;
    let Some((last, middle)) = rest.split_last() else {
        // One machine: the identity derivation.
        let chain: ComposeChain<'_, W> = Box::new(Leaf(*first));
        return super::lazy::materialize_source(&*chain);
    };
    let mut acc: ComposeChain<'_, W> = Box::new(Leaf(*first));
    for m in middle {
        acc = Box::new(LazyCompose::new(
            acc,
            Leaf(*m),
            SequenceFilter::default(),
            options,
        )?);
    }
    LazyCompose::new(acc, Leaf(*last), SequenceFilter::default(), options)?.materialize()
}
