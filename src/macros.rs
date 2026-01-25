//! Convenience macros for FST construction
//!
//! This module provides macros that make it easier to construct FSTs
//! programmatically, similar to rustfst's macros.

/// Create a VectorFst from a series of arc definitions
///
/// # Syntax
///
/// ```rust,ignore
/// fst!(
///     start: 0,
///     finals: [1, 2],
///     arcs: [
///         (0, 1, 1, 1, 0.5),  // (from, to, ilabel, olabel, weight)
///         (0, 2, 2, 2, 0.3),
///     ]
/// )
/// ```
///
/// # Examples
///
/// ```rust
/// use arcweight::fst;
/// use arcweight::prelude::*;
///
/// let fst = fst!(
///     start: 0,
///     finals: [1],
///     arcs: [
///         (0, 1, 1, 1, 1.0),
///     ]
/// );
/// assert_eq!(fst.num_states(), 2);
/// assert_eq!(fst.start(), Some(0));
/// ```
#[macro_export]
macro_rules! fst {
    (
        start: $start:expr,
        finals: [$($final:expr),* $(,)?],
        arcs: [$(
            ($from:expr, $to:expr, $ilabel:expr, $olabel:expr, $weight:expr)
        ),* $(,)?]
    ) => {{
        let mut fst = $crate::fst::VectorFst::<$crate::semiring::TropicalWeight>::new();

        // Find max state ID
        let mut max_state = $start;
        $(
            if $final > max_state {
                max_state = $final;
            }
        )*
        $(
            if $from > max_state {
                max_state = $from;
            }
            if $to > max_state {
                max_state = $to;
            }
        )*

        // Add states
        for _ in 0..=max_state {
            fst.add_state();
        }

        // Set start
        fst.set_start($start);

        // Set finals
        $(
            fst.set_final($final, $crate::semiring::TropicalWeight::one());
        )*

        // Add arcs
        $(
            fst.add_arc($from, $crate::arc::Arc::new(
                $ilabel,
                $olabel,
                $crate::semiring::TropicalWeight::new($weight),
                $to
            ));
        )*

        fst
    }};
}

/// Create a SymbolTable from a list of symbols
///
/// # Examples
///
/// ```rust
/// use arcweight::symt;
///
/// let symbols = symt!["hello", "world", "test"];
/// assert_eq!(symbols.find_id("hello"), Some(1));
/// ```
#[macro_export]
macro_rules! symt {
    [$($symbol:expr),* $(,)?] => {{
        let mut table = $crate::utils::SymbolTable::new();
        $(
            table.add_symbol($symbol);
        )*
        table
    }};
}

/// Create an FstPath from arc definitions
///
/// # Examples
///
/// ```rust
/// use arcweight::fst_path;
///
/// let path = fst_path!(
///     states: [0, 1, 2],
///     arcs: [
///         (1, 1, 1.0),
///         (2, 2, 0.5),
///     ],
///     weight: 1.5
/// );
/// ```
#[macro_export]
macro_rules! fst_path {
    (
        states: [$($state:expr),* $(,)?],
        arcs: [$(
            ($ilabel:expr, $olabel:expr, $weight:expr)
        ),* $(,)?],
        weight: $total_weight:expr
    ) => {{
        {
            let states_vec = vec![$($state),*];
            let mut arcs_vec = Vec::new();
            let states_slice = &states_vec[..];
            let mut arc_idx = 0;
            $(
                if arc_idx + 1 < states_slice.len() {
                    arcs_vec.push($crate::arc::Arc::new(
                        $ilabel,
                        $olabel,
                        $crate::semiring::TropicalWeight::new($weight),
                        states_slice[arc_idx + 1]
                    ));
                }
                arc_idx += 1;
            )*
            let final_state = *states_vec.last().unwrap_or(&0);
            $crate::utils::FstPath {
                states: states_vec,
                arcs: arcs_vec,
                weight: $crate::semiring::TropicalWeight::new($total_weight),
                final_state,
            }
        }
    }};
}
