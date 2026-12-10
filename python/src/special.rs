//! Matching in composition: the matcher kind, and special labels (sigma, rho and phi
//! arcs).

use arcweight::algorithms::compose::{
    MatchSide, MatcherKind, RewriteMode, SpecialKind, SpecialMatcher,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// A special label for composition: one operand's arcs with this label on the shared tape
/// stand for a set of labels (``arcweight::algorithms::compose::SpecialMatcher``, set in
/// ``ComposeOptions.special``).
///
/// For a label ``l > 0`` read from the other operand at a composed state:
///
/// - sigma arcs match ``l`` alongside the state's arcs labelled ``l``;
/// - rho arcs match ``l`` when no arc of the state reads it;
/// - a phi (failure) arc is followed, without consuming ``l``, when no arc of the state
///   reads ``l``, and matching continues at its target. The weights of the failure arcs
///   followed multiply into the matched arc's weight, and a state that is not final takes
///   the final weight found by following failure arcs to a final state. With
///   ``self_loops``, a failure arc back to its own state matches like a rho arc.
///
/// Epsilon is never matched by a special arc. A matched special arc has its shared-tape
/// label rewritten to ``l``, and its other label too when that is the special label and
/// the rewrite mode says so. A phi label of 0 makes the matched operand's epsilon arcs on
/// the shared tape failure arcs. The semantics are those of OpenFst's ``SigmaMatcher``,
/// ``RhoMatcher`` and ``PhiMatcher`` (with ``phi_loop``) in composition.
///
/// Composition refuses, with :class:`InvalidMachineError`: a cycle of failure arcs
/// (including a failure self-loop without ``self_loops``), two failure arcs at a visited
/// state, the other operand writing the special label, a sigma or rho label of 0, and the
/// label-lookahead filter (``method="lookahead"``), which reads labels ahead of the
/// matcher.
///
/// Instances are built by :meth:`sigma`, :meth:`rho` and :meth:`phi` and changed by
/// :meth:`on` and :meth:`with_rewrite`, each of which returns a new matcher.
///
/// Attributes
/// ----------
/// kind : {"sigma", "rho", "phi"}
///     What a special arc stands for.
/// label : int
///     The special label.
/// self_loops : bool or None
///     For phi, whether a failure arc back to its own state matches like a rho arc;
///     ``None`` for sigma and rho.
/// side : {"right", "left"}
///     The operand with the special arcs: the right one on its input labels (the
///     default) or the left one on its output labels.
/// rewrite : {"auto", "always", "never"}
///     Which labels of a matched special arc are rewritten to the matched label:
///     ``"always"`` both (each one that is the special label), ``"never"`` the shared-tape
///     label only, and ``"auto"`` (the default) both when the operand with the special
///     arcs is an acceptor (every arc has equal labels, OpenFst's
///     ``Properties(kAcceptor)``), otherwise the shared-tape label only. ``"auto"``
///     decides from what the operand knows without expansion, which a
///     :class:`LazyReplace` operand with a transducer rule does not (see
///     :class:`LazyComposition`).
///
/// Examples
/// --------
/// A backoff model: state 1 reads no arc for label 2 and falls back, with weight 0.5, to
/// state 0, which reads it.
///
/// >>> import arcweight as aw
/// >>> lm = aw.Fst(); _ = lm.add_states(2); lm.start = 1; lm.set_final(0)
/// >>> lm.add_arc(1, 1, 1, 1.0, 1); lm.add_arc(1, 9, 0, 0.5, 0)
/// >>> lm.add_arc(0, 2, 2, 2.0, 0)
/// >>> word = aw.Fst(); _ = word.add_states(2); word.start = 0; word.set_final(1)
/// >>> word.add_arc(0, 2, 2, 0.0, 1)
/// >>> out = aw.compose(word, lm, special=aw.SpecialMatcher.phi(9))
/// >>> out.arcs(out.start)
/// [Arc(ilabel=2, olabel=2, weight=2.5, nextstate=1)]
#[pyclass(module = "arcweight", name = "SpecialMatcher", frozen, eq)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PySpecialMatcher {
    pub matcher: SpecialMatcher,
}

/// The matcher kind named by the ``matcher`` keyword of the composition functions:
/// ``"auto"`` (binary search on a state whose arcs are sorted by input label, otherwise a
/// sorted index built on the state's first visit) or ``"sorted"`` (binary search only;
/// composition refuses a visited right state whose arcs are not sorted by input label).
pub fn matcher_kind(name: &str) -> PyResult<MatcherKind> {
    match name {
        "auto" => Ok(MatcherKind::Auto),
        "sorted" => Ok(MatcherKind::Sorted),
        other => Err(PyValueError::new_err(format!(
            "unknown matcher {other:?}; expected \"auto\" or \"sorted\""
        ))),
    }
}

/// The core matcher of an optional Python one.
pub fn core(special: Option<&PySpecialMatcher>) -> Option<SpecialMatcher> {
    special.map(|m| m.matcher)
}

fn side_name(side: MatchSide) -> &'static str {
    match side {
        MatchSide::Left => "left",
        MatchSide::Right => "right",
    }
}

fn rewrite_name(rewrite: RewriteMode) -> &'static str {
    match rewrite {
        RewriteMode::Auto => "auto",
        RewriteMode::Always => "always",
        RewriteMode::Never => "never",
    }
}

#[pymethods]
impl PySpecialMatcher {
    /// Sigma arcs: every non-epsilon label, alongside the state's other arcs.
    ///
    /// Parameters
    /// ----------
    /// label : int
    ///     The special label (not 0: composition refuses sigma on epsilon).
    ///
    /// Returns
    /// -------
    /// SpecialMatcher
    ///     A sigma matcher on the right operand with the automatic rewrite mode.
    #[staticmethod]
    fn sigma(label: u32) -> Self {
        PySpecialMatcher {
            matcher: SpecialMatcher::sigma(label),
        }
    }

    /// Rho arcs: every non-epsilon label that no other arc of the state reads.
    ///
    /// Parameters
    /// ----------
    /// label : int
    ///     The special label (not 0: composition refuses rho on epsilon).
    ///
    /// Returns
    /// -------
    /// SpecialMatcher
    ///     A rho matcher on the right operand with the automatic rewrite mode.
    #[staticmethod]
    fn rho(label: u32) -> Self {
        PySpecialMatcher {
            matcher: SpecialMatcher::rho(label),
        }
    }

    /// Phi (failure) arcs: followed, without consuming a label, for every non-epsilon
    /// label that no other arc of the state reads.
    ///
    /// Parameters
    /// ----------
    /// label : int
    ///     The special label; 0 makes the matched operand's epsilon arcs on the shared
    ///     tape failure arcs.
    /// self_loops : bool, default True
    ///     Whether a failure arc back to its own state matches like a rho arc (OpenFst's
    ///     ``phi_loop``). Without it such an arc is a cycle of failure arcs, which
    ///     composition refuses.
    ///
    /// Returns
    /// -------
    /// SpecialMatcher
    ///     A phi matcher on the right operand with the automatic rewrite mode.
    #[staticmethod]
    #[pyo3(signature = (label, *, self_loops = true))]
    fn phi(label: u32, self_loops: bool) -> Self {
        PySpecialMatcher {
            matcher: SpecialMatcher {
                kind: SpecialKind::Phi { self_loops },
                ..SpecialMatcher::phi(label)
            },
        }
    }

    /// The same matcher with the special arcs on another operand.
    ///
    /// Parameters
    /// ----------
    /// side : {"right", "left"}
    ///     ``"right"``: the right operand, on its input labels; ``"left"``: the left
    ///     operand, on its output labels.
    ///
    /// Returns
    /// -------
    /// SpecialMatcher
    ///     A new matcher.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``side`` is neither ``"right"`` nor ``"left"``.
    fn on(&self, side: &str) -> PyResult<Self> {
        let side = match side {
            "left" => MatchSide::Left,
            "right" => MatchSide::Right,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown side {other:?}; expected \"right\" or \"left\""
                )));
            }
        };
        Ok(PySpecialMatcher {
            matcher: self.matcher.on(side),
        })
    }

    /// The same matcher with another rewrite mode.
    ///
    /// Parameters
    /// ----------
    /// rewrite : {"auto", "always", "never"}
    ///     Which labels of a matched special arc are rewritten (see the class
    ///     documentation).
    ///
    /// Returns
    /// -------
    /// SpecialMatcher
    ///     A new matcher.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``rewrite`` is not one of the three modes.
    fn with_rewrite(&self, rewrite: &str) -> PyResult<Self> {
        let rewrite = match rewrite {
            "auto" => RewriteMode::Auto,
            "always" => RewriteMode::Always,
            "never" => RewriteMode::Never,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown rewrite mode {other:?}; expected \"auto\", \"always\" or \"never\""
                )));
            }
        };
        Ok(PySpecialMatcher {
            matcher: self.matcher.with_rewrite(rewrite),
        })
    }

    /// What a special arc stands for: ``"sigma"``, ``"rho"`` or ``"phi"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.matcher.kind {
            SpecialKind::Sigma => "sigma",
            SpecialKind::Rho => "rho",
            SpecialKind::Phi { .. } => "phi",
        }
    }

    /// The special label.
    #[getter]
    fn label(&self) -> u32 {
        self.matcher.label
    }

    /// For phi, whether a failure self-loop matches like a rho arc; ``None`` otherwise.
    #[getter]
    fn self_loops(&self) -> Option<bool> {
        match self.matcher.kind {
            SpecialKind::Phi { self_loops } => Some(self_loops),
            SpecialKind::Sigma | SpecialKind::Rho => None,
        }
    }

    /// The operand with the special arcs: ``"right"`` or ``"left"``.
    #[getter]
    fn side(&self) -> &'static str {
        side_name(self.matcher.side)
    }

    /// The rewrite mode: ``"auto"``, ``"always"`` or ``"never"``.
    #[getter]
    fn rewrite(&self) -> &'static str {
        rewrite_name(self.matcher.rewrite)
    }

    fn __repr__(&self) -> String {
        let label = self.matcher.label;
        let base = match self.matcher.kind {
            SpecialKind::Sigma => format!("SpecialMatcher.sigma({label})"),
            SpecialKind::Rho => format!("SpecialMatcher.rho({label})"),
            SpecialKind::Phi { self_loops: true } => format!("SpecialMatcher.phi({label})"),
            SpecialKind::Phi { self_loops: false } => {
                format!("SpecialMatcher.phi({label}, self_loops=False)")
            }
        };
        format!(
            "{base}.on({:?}).with_rewrite({:?})",
            side_name(self.matcher.side),
            rewrite_name(self.matcher.rewrite)
        )
    }
}
