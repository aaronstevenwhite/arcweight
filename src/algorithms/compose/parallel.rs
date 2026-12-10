//! Frontier-parallel composition.

use super::ComposeOptions;
use super::engine::{Engine, Moves, compute_moves};
use super::filter::ComposeFilter;
use super::source::Leaf;
use crate::Result;
use crate::fst::{Fst, MutableFst, StateId};
use crate::semiring::Semiring;

/// Returns the composition of `left` with `right` under `filter` and
/// `options`, expanding each breadth-first frontier of composed states in
/// parallel.
///
/// The result is identical to [`compose_with`](super::compose_with) with
/// the same arguments: the same states with the same numbers, the same arcs
/// in the same order. Workers compute the admitted moves of the states of a
/// frontier concurrently, each with its own copy of the filter; the targets
/// are then numbered sequentially in state and arc order, which is the
/// serial numbering.
///
/// Without the `parallel` feature, and below the size threshold of
/// [`ParallelFunction::Compose`](crate::algorithms::parallel::ParallelFunction::Compose)
/// (the sum of the operands' numbers of states), this function runs the
/// same expansion on the calling thread.
///
/// # Semiring requirements
///
/// As for [`compose_with`](super::compose_with).
///
/// # Preconditions
///
/// As for [`compose_with`](super::compose_with).
///
/// # Complexity
///
/// The work of [`compose_with`](super::compose_with), plus one filter copy
/// per worker thread and frontier; an unsorted right state is indexed on
/// every visit instead of once ($`O(d_2 \log d_2)`$ each). The span is
/// the number of frontiers times the largest per-state expansion.
///
/// # Errors
///
/// As for [`compose_with`](super::compose_with).
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::compose::{compose_parallel, ComposeOptions, SequenceFilter};
///
/// # fn main() -> arcweight::Result<()> {
/// let mut t = VectorFst::<LogWeight>::new();
/// let s0 = t.add_state();
/// let s1 = t.add_state();
/// t.set_start(s0);
/// t.set_final(s1, LogWeight::one());
/// t.add_arc(s0, Arc::new(1, 1, LogWeight::new(0.5), s1));
///
/// let p: VectorFst<LogWeight> =
///     compose_parallel(&t, &t, SequenceFilter::default(), &ComposeOptions::default())?;
/// let s: VectorFst<LogWeight> = compose(&t, &t)?;
/// assert_eq!(p.num_states(), s.num_states());
/// assert_eq!(p.arcs(0).collect::<Vec<_>>(), s.arcs(0).collect::<Vec<_>>());
/// # Ok(())
/// # }
/// ```
pub fn compose_parallel<W, F1, F2, M, F>(
    left: &F1,
    right: &F2,
    filter: F,
    options: &ComposeOptions,
) -> Result<M>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    M: MutableFst<W> + Default,
    F: ComposeFilter<W> + Clone + Send + Sync,
    F::State: Send + Sync,
{
    let mut engine = Engine::new(
        Leaf(left),
        Leaf(right),
        filter,
        options.matcher,
        options.max_states,
        "parallel composition",
        options.check_symbols,
    )?
    .with_max_work(options.max_work)
    .with_special(options.special)?;
    let mut out = M::default();
    engine.set_symbols(&mut out);
    let Some(start) = engine.start() else {
        return Ok(out);
    };
    let parallel = crate::algorithms::parallel::ParallelFunction::Compose
        .runs_in_parallel(left.num_states() + right.num_states());
    let mut next = 0usize;
    while next < engine.num_states() {
        let end = engine.num_states();
        let tuples: Vec<(StateId, StateId, F::State)> =
            (next..end).map(|s| engine.tuple(s as StateId)).collect();
        let results = frontier_moves(&engine, &tuples, parallel);
        for (i, moves) in results.into_iter().enumerate() {
            let s = (next + i) as StateId;
            let e = engine.intern(moves?)?;
            while out.num_states() < engine.num_states() {
                out.add_state();
            }
            if let Some(w) = e.final_weight {
                out.set_final(s, w);
            }
            out.reserve_arcs(s, e.arcs.len());
            for arc in e.arcs {
                out.add_arc(s, arc);
            }
        }
        next = end;
    }
    out.set_start(start);
    Ok(out)
}

type FrontierMoves<W, FS> = Vec<Result<Moves<W, FS>>>;

/// The admitted moves of each composed state of a frontier, in order: on
/// the rayon pool (each worker with its own copy of the filter) when
/// `parallel`, otherwise on the calling thread with one copy. The moves are
/// the same either way.
fn frontier_moves<W, F1, F2, F>(
    engine: &Engine<W, Leaf<'_, F1>, Leaf<'_, F2>, F>,
    tuples: &[(StateId, StateId, F::State)],
    parallel: bool,
) -> FrontierMoves<W, F::State>
where
    W: Semiring,
    F1: Fst<W>,
    F2: Fst<W>,
    F: ComposeFilter<W> + Clone + Send + Sync,
    F::State: Send + Sync,
{
    let (l, r, f, mk) = engine.parts();
    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        return tuples
            .par_iter()
            .map_init(
                || f.clone(),
                |filter, (s1, s2, fs)| compute_moves(l, r, filter, mk, None, (*s1, *s2), fs),
            )
            .collect();
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    let mut filter = f.clone();
    tuples
        .iter()
        .map(|(s1, s2, fs)| compute_moves(l, r, &mut filter, mk, None, (*s1, *s2), fs))
        .collect()
}
