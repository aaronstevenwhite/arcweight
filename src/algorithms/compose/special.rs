//! Special-label matching in composition: sigma (any label), rho (any other
//! label), and phi (failure) arcs.
//!
//! One operand of a composition may carry arcs whose label on the shared
//! tape is a designated special label. Such an arc is not matched against
//! the special label itself (the other operand may not write it); it stands
//! for a set of labels, decided per composed state:
//!
//! | Kind | A label `l > 0` read from the other operand matches |
//! | --- | --- |
//! | [`SpecialKind::Sigma`] | the arcs labelled `l`, and every special arc |
//! | [`SpecialKind::Rho`] | the arcs labelled `l` if there are any, otherwise every special arc |
//! | [`SpecialKind::Phi`] | the arcs labelled `l` if there are any, otherwise the arcs found by following the state's single special (failure) arc and trying again |
//!
//! Epsilon is never matched by a special arc. A special arc matched for
//! `l` has its shared-tape label rewritten to `l`; its other label is
//! rewritten too when it is also the special label and the
//! [`RewriteMode`] says so. A failure arc consumes nothing: the weights of
//! the failure arcs followed multiply into the matched arc's weight, their
//! other labels are dropped, and a state that is not final takes the final
//! weight found by following failure arcs to a final state. With
//! `self_loops`, a failure arc that leads back to its own state matches
//! like a rho arc, which is what an Aho-Corasick machine needs.
//!
//! The semantics are those of OpenFst's `SigmaMatcher`, `RhoMatcher`, and
//! `PhiMatcher` (with `phi_loop`) in composition, including a phi label of
//! zero, which turns the matched operand's epsilon arcs into failure arcs.
//! Where OpenFst would loop forever (a cycle of failure arcs) or reports an
//! error (two failure arcs at one state, the other operand writing the
//! special label), composition returns [`Error::Precondition`]. One result
//! differs: with a phi label of 0, the composition filter sees failure arcs
//! as arcs that lead to a label, not as epsilon moves, so the other
//! operand's epsilon moves are kept at a state whose only arcs are failure
//! arcs; OpenFst's sequence filter counts them as epsilon moves of the left
//! operand and can lose those paths. For instance, with phi label 0 on the
//! left operand, the left machine `0 -0:0/0.5-> 1 -1:1/1-> 2` (state 2
//! final) composed with the right machine `0 -0:5/2-> 1 -1:1/4-> 2` (state
//! 2 final), in the tropical semiring, relates `1` to `5 1` with weight
//! 7.5 here, while OpenFst's `PhiMatcher` under the sequence filter returns
//! the empty machine (the case of the kernel test
//! `special::failure_arcs_on_epsilon_are_not_epsilon_moves_to_the_filter`,
//! run through OpenFst with `tests/golden/openfst_special.cc`).
//!
//! # References
//!
//! \[1\] Allauzen, C., Riley, M., Schalkwyk, J., Skut, W., and Mohri, M.
//!     2007. OpenFst: a general and efficient weighted finite-state
//!     transducer library. In *Implementation and Application of Automata
//!     (CIAA 2007)*, LNCS 4783. Springer, 11–23.
//!     <https://doi.org/10.1007/978-3-540-76336-9_3>

use super::engine::MatcherKind;
use super::source::{ArcRef, ArcSource};
use crate::arc::Arc;
use crate::fst::{Label, StateId};
use crate::semiring::Semiring;
use crate::{Error, Result};
use std::borrow::Cow;

/// What a special arc stands for; see the [module documentation](self).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialKind {
    /// Every non-epsilon label, alongside the state's other arcs.
    Sigma,
    /// Every non-epsilon label that no other arc of the state reads.
    Rho,
    /// A failure transition: taken, without consuming a label, for every
    /// non-epsilon label that no other arc of the state reads.
    Phi {
        /// Whether a failure arc back to its own state matches like a rho
        /// arc (OpenFst's `phi_loop`). Without it such an arc is a cycle of
        /// failure arcs, which is refused.
        self_loops: bool,
    },
}

/// Which label of a matched special arc is rewritten to the label it
/// matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RewriteMode {
    /// Both labels when the operand with the special arcs is an acceptor
    /// (every arc has equal labels), otherwise the shared-tape label only,
    /// as OpenFst decides it. Whether the operand is an acceptor is read
    /// from what it knows without expanding on-demand states
    /// ([`ArcSource::known_acceptor`]):
    /// a stored machine's properties, and for an on-demand composition or
    /// grammar what its parts declare.
    ///
    /// When that is unknown, the choice is undetermined. It matters only
    /// for a matched special arc whose other label is also the special
    /// label, which an acceptor reads as "read x, write x" and a transducer
    /// as "read x, write the special label". Composition then refuses at
    /// the first such match with [`Error::Precondition`], and proceeds
    /// everywhere else; [`Always`](Self::Always) or [`Never`](Self::Never)
    /// states the choice.
    #[default]
    Auto,
    /// Both labels (each one that is the special label).
    Always,
    /// The shared-tape label only.
    Never,
}

/// Which operand carries the special arcs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatchSide {
    /// The left operand, on its output labels.
    Left,
    /// The right operand, on its input labels.
    #[default]
    Right,
}

/// A special label for composition, set in
/// [`ComposeOptions::special`](super::ComposeOptions::special).
///
/// # Examples
///
/// A backoff model: state 1 has no arc for label 2 and falls back, with
/// weight 0.5, to state 0, which reads it.
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::compose::{compose_with, ComposeOptions, SequenceFilter, SpecialMatcher};
///
/// # fn main() -> arcweight::Result<()> {
/// let phi = 9;
/// let mut lm = VectorFst::<TropicalWeight>::new();
/// let (s0, s1) = (lm.add_state(), lm.add_state());
/// lm.set_start(s1);
/// lm.set_final(s0, TropicalWeight::one());
/// lm.add_arc(s1, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
/// lm.add_arc(s1, Arc::new(phi, 0, TropicalWeight::new(0.5), s0));
/// lm.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s0));
///
/// let mut words = VectorFst::<TropicalWeight>::new();
/// let (w0, w1) = (words.add_state(), words.add_state());
/// words.set_start(w0);
/// words.set_final(w1, TropicalWeight::one());
/// words.add_arc(w0, Arc::new(2, 2, TropicalWeight::one(), w1));
///
/// let options = ComposeOptions { special: Some(SpecialMatcher::phi(phi)), ..ComposeOptions::default() };
/// let c: VectorFst<TropicalWeight> = compose_with(&words, &lm, SequenceFilter::default(), &options)?;
/// let arc = c.arcs(c.start().unwrap()).next().unwrap();
/// // The failure arc's weight multiplies into the matched arc's.
/// assert_eq!((arc.ilabel, arc.olabel, *arc.weight.value()), (2, 2, 2.5));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecialMatcher {
    /// What the special arcs stand for.
    pub kind: SpecialKind,
    /// The special label. Sigma and rho need a nonzero label; a phi label
    /// of zero makes the matched operand's epsilon arcs its failure arcs.
    pub label: Label,
    /// The operand with the special arcs.
    pub side: MatchSide,
    /// Which labels of a matched special arc are rewritten.
    pub rewrite: RewriteMode,
}

impl SpecialMatcher {
    /// Returns sigma matching of `label` on the right operand.
    pub fn sigma(label: Label) -> Self {
        Self::new(SpecialKind::Sigma, label)
    }

    /// Returns rho matching of `label` on the right operand.
    pub fn rho(label: Label) -> Self {
        Self::new(SpecialKind::Rho, label)
    }

    /// Returns phi (failure) matching of `label` on the right operand, with
    /// failure self-loops matching like rho arcs.
    pub fn phi(label: Label) -> Self {
        Self::new(SpecialKind::Phi { self_loops: true }, label)
    }

    /// Returns this matcher on operand `side`.
    pub fn on(self, side: MatchSide) -> Self {
        SpecialMatcher { side, ..self }
    }

    /// Returns this matcher with rewrite mode `rewrite`.
    pub fn with_rewrite(self, rewrite: RewriteMode) -> Self {
        SpecialMatcher { rewrite, ..self }
    }

    fn new(kind: SpecialKind, label: Label) -> Self {
        SpecialMatcher {
            kind,
            label,
            side: MatchSide::Right,
            rewrite: RewriteMode::Auto,
        }
    }
}

/// Which labels of a matched special arc a checked matcher rewrites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rewrite {
    /// Both labels (each one that is the special label).
    Both,
    /// The shared-tape label only.
    Shared,
    /// Undetermined: [`RewriteMode::Auto`] on an operand whose acceptance
    /// is not known without expansion.
    Undetermined,
}

/// A checked special matcher, with the rewrite mode decided.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Special {
    pub kind: SpecialKind,
    pub label: Label,
    pub side: MatchSide,
    pub rewrite: Rewrite,
}

impl Special {
    /// Checks `m` against the operand that carries the special arcs.
    pub(crate) fn resolve<W: Semiring, S: ArcSource<W> + ?Sized>(
        m: &SpecialMatcher,
        matched: &S,
        algorithm: &'static str,
    ) -> Result<Self> {
        Self::resolve_known(m, || matched.known_acceptor(), algorithm)
    }

    /// Checks `m`, with `known` saying whether the operand that carries the
    /// special arcs is known to be an acceptor (read only under
    /// [`RewriteMode::Auto`]).
    pub(crate) fn resolve_known(
        m: &SpecialMatcher,
        known: impl FnOnce() -> Result<Option<bool>>,
        algorithm: &'static str,
    ) -> Result<Self> {
        if m.label == 0 && !matches!(m.kind, SpecialKind::Phi { .. }) {
            return Err(Error::Precondition {
                algorithm,
                message: "a sigma or rho label cannot be epsilon (0)".into(),
            });
        }
        let rewrite = match m.rewrite {
            RewriteMode::Always => Rewrite::Both,
            RewriteMode::Never => Rewrite::Shared,
            RewriteMode::Auto => match known()? {
                Some(true) => Rewrite::Both,
                Some(false) => Rewrite::Shared,
                None => Rewrite::Undetermined,
            },
        };
        Ok(Special {
            kind: m.kind,
            label: m.label,
            side: m.side,
            rewrite,
        })
    }

    /// Returns the shared-tape label of an arc of the matched operand.
    pub(crate) fn key<W: Semiring>(&self, a: &Arc<W>) -> Label {
        match self.side {
            MatchSide::Right => a.ilabel,
            MatchSide::Left => a.olabel,
        }
    }

    /// Returns `a` with its special labels rewritten to `label`.
    ///
    /// # Errors
    ///
    /// [`Error::Precondition`] when the rewrite is undetermined and the
    /// other label of `a` is the special label, the one case where the
    /// choice changes the result.
    pub(crate) fn rewrite<W: Semiring>(
        &self,
        a: &Arc<W>,
        label: Label,
        algorithm: &'static str,
    ) -> Result<Arc<W>> {
        let mut r = a.clone();
        let other = match self.side {
            MatchSide::Right => {
                r.ilabel = label;
                &mut r.olabel
            }
            MatchSide::Left => {
                r.olabel = label;
                &mut r.ilabel
            }
        };
        if *other == self.label {
            match self.rewrite {
                Rewrite::Both => *other = label,
                Rewrite::Shared => {}
                Rewrite::Undetermined => {
                    let s = self.label;
                    return Err(Error::Precondition {
                        algorithm,
                        message: format!(
                            "the automatic rewrite mode matched an arc with the special label \
                             {s} on both tapes to label {label}, but whether the operand with \
                             the special arcs is an acceptor is not known without expanding \
                             it: as an acceptor's arc it reads {label} and writes {label}, as \
                             a transducer's it reads {label} and writes {s}. Choose \
                             RewriteMode::Always (write {label}) or RewriteMode::Never \
                             (write {s})"
                        ),
                    });
                }
            }
        }
        Ok(r)
    }

    /// Returns whether epsilon arcs of the matched operand are failure
    /// arcs rather than epsilon moves.
    pub(crate) fn epsilon_fails(&self) -> bool {
        self.label == 0
    }
}

/// The arcs of one state of the matched operand, searchable by shared-tape
/// label.
pub(crate) struct Lookup<'a, W: Semiring> {
    pub arcs: Cow<'a, [Arc<W>]>,
    perm: Option<Vec<u32>>,
}

impl<'a, W: Semiring> Lookup<'a, W> {
    pub(crate) fn new<S: ArcSource<W> + ?Sized>(
        matched: &'a S,
        state: StateId,
        sp: &Special,
        kind: MatcherKind,
        algorithm: &'static str,
    ) -> Result<Self> {
        let arcs = matched.arcs(state)?;
        let sorted = arcs.windows(2).all(|p| sp.key(&p[0]) <= sp.key(&p[1]));
        let perm = if sorted {
            None
        } else if kind == MatcherKind::Sorted {
            let tape = match sp.side {
                MatchSide::Right => "right machine state {} by input",
                MatchSide::Left => "left machine state {} by output",
            };
            return Err(Error::Precondition {
                algorithm,
                message: format!(
                    "the arcs of {} label are not sorted",
                    tape.replace("{}", &state.to_string())
                ),
            });
        } else {
            let mut p: Vec<u32> = (0..arcs.len() as u32).collect();
            p.sort_by_key(|&i| sp.key(&arcs[i as usize]));
            Some(p)
        };
        Ok(Lookup { arcs, perm })
    }

    /// Returns the positions of the arcs whose shared-tape label is
    /// `label`, in label-sorted order.
    pub(crate) fn find(&self, sp: &Special, label: Label) -> impl Iterator<Item = usize> + '_ {
        let n = self.arcs.len();
        let at = |k: usize| match &self.perm {
            None => k,
            Some(p) => p[k] as usize,
        };
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if sp.key(&self.arcs[at(mid)]) < label {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let sp = *sp;
        (lo..n)
            .map(at)
            .take_while(move |&p| sp.key(&self.arcs[p]) == label)
    }
}

/// An arc of the matched operand reached for a label through a special
/// arc: rewritten, reweighted by the failure arcs followed, and the arcs
/// it came from.
pub(crate) struct Hit<W: Semiring> {
    pub arc: Arc<W>,
    /// The position at the matched state when the hit is there.
    pub at: Option<u32>,
    /// Otherwise the failure arcs followed and then the matched arc.
    pub chain: Vec<ArcRef>,
}

/// Returns the hits for `label > 0` at state `state` of the matched
/// operand that come from special arcs, given `explicit`, whether the
/// state has an arc for `label` itself.
pub(crate) fn special_hits<W: Semiring, S: ArcSource<W> + ?Sized>(
    matched: &S,
    here: &Lookup<'_, W>,
    state: StateId,
    sp: &Special,
    label: Label,
    explicit: bool,
    kind: MatcherKind,
    algorithm: &'static str,
) -> Result<Vec<Hit<W>>> {
    let mut hits = Vec::new();
    match sp.kind {
        SpecialKind::Sigma | SpecialKind::Rho => {
            if sp.kind == SpecialKind::Rho && explicit {
                return Ok(hits);
            }
            for p in here.find(sp, sp.label) {
                hits.push(Hit {
                    arc: sp.rewrite(&here.arcs[p], label, algorithm)?,
                    at: Some(p as u32),
                    chain: Vec::new(),
                });
            }
        }
        SpecialKind::Phi { self_loops } => {
            if explicit {
                return Ok(hits);
            }
            let mut chain: Vec<ArcRef> = Vec::new();
            let mut visited = vec![state];
            let mut weight = W::one();
            let mut t = state;
            let mut owned: Option<Lookup<'_, W>> = None;
            loop {
                let cur = owned.as_ref().unwrap_or(here);
                let p = single_failure_arc(cur, t, sp, algorithm)?;
                let Some(p) = p else {
                    return Ok(hits);
                };
                let phi = &cur.arcs[p];
                let r = ArcRef {
                    state: t,
                    position: p as u32,
                };
                if self_loops && phi.nextstate == t {
                    let mut arc = sp.rewrite(phi, label, algorithm)?;
                    arc.weight = weight.times(&phi.weight);
                    if chain.is_empty() {
                        hits.push(Hit {
                            arc,
                            at: Some(p as u32),
                            chain,
                        });
                    } else {
                        chain.push(r);
                        hits.push(Hit {
                            arc,
                            at: None,
                            chain,
                        });
                    }
                    return Ok(hits);
                }
                weight = weight.times(&phi.weight);
                chain.push(r);
                t = phi.nextstate;
                if visited.contains(&t) {
                    return Err(failure_cycle(t, algorithm));
                }
                visited.push(t);
                let next = Lookup::new(matched, t, sp, kind, algorithm)?;
                let found: Vec<usize> = next.find(sp, label).collect();
                if !found.is_empty() {
                    for p in found {
                        let mut arc = next.arcs[p].clone();
                        arc.weight = weight.times(&arc.weight);
                        let mut c = chain.clone();
                        c.push(ArcRef {
                            state: t,
                            position: p as u32,
                        });
                        hits.push(Hit {
                            arc,
                            at: None,
                            chain: c,
                        });
                    }
                    return Ok(hits);
                }
                owned = Some(next);
            }
        }
    }
    Ok(hits)
}

/// Returns the position of the single failure arc of a state, refusing two.
fn single_failure_arc<W: Semiring>(
    l: &Lookup<'_, W>,
    state: StateId,
    sp: &Special,
    algorithm: &'static str,
) -> Result<Option<usize>> {
    let mut it = l.find(sp, sp.label);
    let first = it.next();
    if first.is_some() && it.next().is_some() {
        return Err(Error::Precondition {
            algorithm,
            message: format!(
                "state {state} has more than one failure (phi) arc; a failure transition \
                 must be deterministic"
            ),
        });
    }
    Ok(first)
}

fn failure_cycle(state: StateId, algorithm: &'static str) -> Error {
    Error::Precondition {
        algorithm,
        message: format!(
            "the failure (phi) arcs return to state {state}: failure arcs must not form a \
             cycle (a failure self-loop is allowed with `self_loops`)"
        ),
    }
}

/// The final weight of a matched-operand state under phi matching: its own
/// when it is final, otherwise the product of the failure arcs to the first
/// final state and that state's final weight (none on reaching a failure
/// self-loop or a state without a failure arc). Returns the weight, the
/// failure arcs followed, and the final state reached.
pub(crate) fn failure_final<W: Semiring, S: ArcSource<W> + ?Sized>(
    matched: &S,
    state: StateId,
    own: Option<W>,
    sp: &Special,
    kind: MatcherKind,
    algorithm: &'static str,
) -> Result<Option<(W, Vec<ArcRef>, StateId)>> {
    if let Some(w) = own.filter(|w| !Semiring::is_zero(w)) {
        return Ok(Some((w, Vec::new(), state)));
    }
    if !matches!(sp.kind, SpecialKind::Phi { .. }) {
        return Ok(None);
    }
    let mut chain = Vec::new();
    let mut visited = vec![state];
    let mut weight = W::one();
    let mut t = state;
    loop {
        let l = Lookup::new(matched, t, sp, kind, algorithm)?;
        let Some(p) = single_failure_arc(&l, t, sp, algorithm)? else {
            return Ok(None);
        };
        let phi = &l.arcs[p];
        if phi.nextstate == t {
            return Ok(None);
        }
        weight = weight.times(&phi.weight);
        chain.push(ArcRef {
            state: t,
            position: p as u32,
        });
        t = phi.nextstate;
        if visited.contains(&t) {
            return Err(failure_cycle(t, algorithm));
        }
        visited.push(t);
        if let Some(w) = matched.final_weight(t)?.filter(|w| !Semiring::is_zero(w)) {
            return Ok(Some((weight.times(&w), chain, t)));
        }
    }
}
