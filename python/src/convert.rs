//! Conversion of a machine to another semiring keeping each weight's value
//! (`arcweight::algorithms::convert_semiring`).

use arcweight::algorithms::convert_semiring as core_convert;
use arcweight::prelude::*;
use pyo3::prelude::*;

use crate::errors::{SemiringError, to_py_err};
use crate::fst::PyFst;
use crate::machine::Machine;
use crate::weights::{SemiringKind, semiring_arg};

// a python docstring: the brackets of its doctests are python lists, not rustdoc links
#[allow(rustdoc::broken_intra_doc_links)]
/// Returns ``fst`` over the semiring ``semiring``, every weight converted to the weight of
/// the same value under each semiring's convention
/// (``arcweight::algorithms::convert_semiring``).
///
/// Log and tropical weights hold costs ``c`` whose mass is ``exp(-c)``; probability, real
/// and integer weights hold the mass. Conversions between log, probability and real
/// weights (and from integer weights) are semiring embeddings: every path sum is kept up
/// to rounding. Tropical and log weights convert into each other cost for cost (products
/// are kept, sums are not: the tropical semiring is the Viterbi approximation of the log
/// semiring; log to tropical rounds to ``float32``). Boolean weights convert to and from
/// the others by support (zero to zero, every other weight to one). A conversion to the
/// machine's own semiring returns a copy. The structure, symbol tables, start state and
/// final states are kept.
///
/// Parameters
/// ----------
/// fst : Fst
/// semiring : Semiring or str
///     The target semiring.
///
/// Returns
/// -------
/// Fst
///
/// Raises
/// ------
/// SemiringError
///     If the library defines no value-preserving conversion between the two semirings
///     (``min``, ``max``, and pairs such as tropical to probability).
/// InvalidMachineError
///     If a weight has no value in the target semiring: a negative or undefined mass into
///     probability or log weights, a log cost of ``-inf`` (an infinite mass) out of log,
///     an infinite mass into log, a value that is not an integer of magnitude at most
///     2^53 into integer weights. The message names the weight.
///
/// Examples
/// --------
/// >>> import arcweight as aw
/// >>> p = aw.Fst("probability"); s, t = p.add_states(2); p.start = s
/// >>> p.add_arc(s, 1, 1, 0.25, t); p.set_final(t, 1.0)
/// >>> log = aw.convert_semiring(p, "log")
/// >>> log.semiring, round(log.arcs(s)[0].weight, 6), log.final_weight(t) == 0.0
/// ('log', 1.386294, True)
/// >>> r = aw.Fst("real"); _ = r.add_states(1); r.start = 0; r.set_final(0, -1.0)
/// >>> aw.convert_semiring(r, "probability")
/// Traceback (most recent call last):
///     ...
/// arcweight.errors.InvalidMachineError: cannot convert the real weight -1 to probability: a negative or undefined mass
#[pyfunction]
pub fn convert_semiring(
    py: Python<'_>,
    fst: &PyFst,
    semiring: &Bound<'_, PyAny>,
) -> PyResult<PyFst> {
    use Machine as M;
    use SemiringKind as K;
    let target = semiring_arg(semiring)?;
    if fst.machine.kind() == target {
        return Ok(PyFst::wrap(fst.machine.clone()));
    }
    macro_rules! conv {
        ($f:expr, $to:ident, $w:ty) => {
            py.detach(|| core_convert::<_, $w, _, VectorFst<$w>>($f))
                .map(Machine::$to)
                .map_err(to_py_err)?
        };
    }
    let out = match (&fst.machine, target) {
        (M::Log(f), K::Probability) => conv!(f, Probability, ProbabilityWeight),
        (M::Log(f), K::Real) => conv!(f, Real, RealWeight),
        (M::Log(f), K::Tropical) => conv!(f, Tropical, TropicalWeight),
        (M::Log(f), K::Boolean) => conv!(f, Boolean, BooleanWeight),
        (M::Probability(f), K::Log) => conv!(f, Log, LogWeight),
        (M::Probability(f), K::Real) => conv!(f, Real, RealWeight),
        (M::Probability(f), K::Integer) => conv!(f, Integer, IntegerWeight),
        (M::Probability(f), K::Boolean) => conv!(f, Boolean, BooleanWeight),
        (M::Real(f), K::Probability) => conv!(f, Probability, ProbabilityWeight),
        (M::Real(f), K::Log) => conv!(f, Log, LogWeight),
        (M::Real(f), K::Integer) => conv!(f, Integer, IntegerWeight),
        (M::Real(f), K::Boolean) => conv!(f, Boolean, BooleanWeight),
        (M::Integer(f), K::Real) => conv!(f, Real, RealWeight),
        (M::Integer(f), K::Probability) => conv!(f, Probability, ProbabilityWeight),
        (M::Integer(f), K::Log) => conv!(f, Log, LogWeight),
        (M::Integer(f), K::Boolean) => conv!(f, Boolean, BooleanWeight),
        (M::Tropical(f), K::Log) => conv!(f, Log, LogWeight),
        (M::Tropical(f), K::Boolean) => conv!(f, Boolean, BooleanWeight),
        (M::Boolean(f), K::Integer) => conv!(f, Integer, IntegerWeight),
        (M::Boolean(f), K::Real) => conv!(f, Real, RealWeight),
        (M::Boolean(f), K::Probability) => conv!(f, Probability, ProbabilityWeight),
        (M::Boolean(f), K::Log) => conv!(f, Log, LogWeight),
        (M::Boolean(f), K::Tropical) => conv!(f, Tropical, TropicalWeight),
        (m, t) => {
            return Err(SemiringError::new_err(format!(
                "convert_semiring defines no value-preserving conversion from the {} \
                 semiring to the {} semiring",
                m.kind().name(),
                t.name()
            )));
        }
    };
    Ok(PyFst::wrap(out))
}
