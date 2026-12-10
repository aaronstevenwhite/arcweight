//! The semiring-tagged machine stored inside every Python `Fst`.
//!
//! [`Machine`] holds a [`VectorFst`] over one of the weight types of [`SemiringKind`].
//! Python code never sees the variants: every method dispatches on the tag with the macros
//! below, and an algorithm that is not defined for a semiring is refused with
//! `SemiringError` naming the requirement.

use arcweight::prelude::*;

use crate::weights::SemiringKind;

/// A mutable machine over one of the selectable semirings.
#[derive(Clone, Debug)]
pub enum Machine {
    /// Tropical semiring.
    Tropical(VectorFst<TropicalWeight>),
    /// Log semiring.
    Log(VectorFst<LogWeight>),
    /// Probability semiring.
    Probability(VectorFst<ProbabilityWeight>),
    /// Real semiring.
    Real(VectorFst<RealWeight>),
    /// Boolean semiring.
    Boolean(VectorFst<BooleanWeight>),
    /// Integer semiring.
    Integer(VectorFst<IntegerWeight>),
    /// Min semiring.
    Min(VectorFst<MinWeight>),
    /// Max semiring.
    Max(VectorFst<MaxWeight>),
}

impl Machine {
    /// Returns an empty machine over `kind`.
    pub fn new(kind: SemiringKind) -> Self {
        match kind {
            SemiringKind::Tropical => Machine::Tropical(VectorFst::new()),
            SemiringKind::Log => Machine::Log(VectorFst::new()),
            SemiringKind::Probability => Machine::Probability(VectorFst::new()),
            SemiringKind::Real => Machine::Real(VectorFst::new()),
            SemiringKind::Boolean => Machine::Boolean(VectorFst::new()),
            SemiringKind::Integer => Machine::Integer(VectorFst::new()),
            SemiringKind::Min => Machine::Min(VectorFst::new()),
            SemiringKind::Max => Machine::Max(VectorFst::new()),
        }
    }

    /// Returns the semiring of the machine.
    pub fn kind(&self) -> SemiringKind {
        match self {
            Machine::Tropical(_) => SemiringKind::Tropical,
            Machine::Log(_) => SemiringKind::Log,
            Machine::Probability(_) => SemiringKind::Probability,
            Machine::Real(_) => SemiringKind::Real,
            Machine::Boolean(_) => SemiringKind::Boolean,
            Machine::Integer(_) => SemiringKind::Integer,
            Machine::Min(_) => SemiringKind::Min,
            Machine::Max(_) => SemiringKind::Max,
        }
    }
}

/// Runs `$body` with `$f` bound to the inner `VectorFst` of any variant; the body must
/// evaluate to the same type for every weight type.
#[macro_export]
macro_rules! with_machine {
    ($m:expr, $f:ident => $body:expr) => {
        match $m {
            $crate::machine::Machine::Tropical($f) => $body,
            $crate::machine::Machine::Log($f) => $body,
            $crate::machine::Machine::Probability($f) => $body,
            $crate::machine::Machine::Real($f) => $body,
            $crate::machine::Machine::Boolean($f) => $body,
            $crate::machine::Machine::Integer($f) => $body,
            $crate::machine::Machine::Min($f) => $body,
            $crate::machine::Machine::Max($f) => $body,
        }
    };
}

/// Maps a machine to a machine of the same semiring for the listed variants and refuses
/// the others with `SemiringError`: `map_machine!(m, f => expr_returning_Result<VectorFst<_>>,
/// [Tropical, Log], "operation", "requirement")`.
#[macro_export]
macro_rules! map_machine {
    ($m:expr, $f:ident => $body:expr, [$($v:ident),+ $(,)?], $op:expr, $req:expr) => {
        match $m {
            $( $crate::machine::Machine::$v($f) => {
                $body.map($crate::machine::Machine::$v).map_err($crate::errors::to_py_err)
            } )+
            #[allow(unreachable_patterns)]
            other => Err($crate::errors::SemiringError::new_err(format!(
                "{} is not defined for the {} semiring: it requires {}",
                $op,
                other.kind().name(),
                $req
            ))),
        }
    };
}

/// Like [`map_machine!`] for two operands, which must share a semiring.
#[macro_export]
macro_rules! map_machine2 {
    ($a:expr, $b:expr, $f:ident, $g:ident => $body:expr, [$($v:ident),+ $(,)?], $op:expr, $req:expr) => {
        match ($a, $b) {
            $( ($crate::machine::Machine::$v($f), $crate::machine::Machine::$v($g)) => {
                $body.map($crate::machine::Machine::$v).map_err($crate::errors::to_py_err)
            } )+
            #[allow(unreachable_patterns)]
            (x, y) if x.kind() != y.kind() => Err($crate::errors::SemiringError::new_err(format!(
                "{} needs operands over one semiring, got {} and {}",
                $op,
                x.kind().name(),
                y.kind().name()
            ))),
            #[allow(unreachable_patterns)]
            (x, _) => Err($crate::errors::SemiringError::new_err(format!(
                "{} is not defined for the {} semiring: it requires {}",
                $op,
                x.kind().name(),
                $req
            ))),
        }
    };
}

/// Defines an enum with one variant per selectable semiring, each holding `$wrap<W>`, and
/// a `kind` method. Used for the semiring-generic Python classes other than `Fst`.
#[macro_export]
macro_rules! tagged_enum {
    ($(#[$meta:meta])* $name:ident, $wrap:ident) => {
        $(#[$meta])*
        #[derive(Debug)]
        #[allow(missing_docs)]
        pub enum $name {
            Tropical($wrap<arcweight::semiring::TropicalWeight>),
            Log($wrap<arcweight::semiring::LogWeight>),
            Probability($wrap<arcweight::semiring::ProbabilityWeight>),
            Real($wrap<arcweight::semiring::RealWeight>),
            Boolean($wrap<arcweight::semiring::BooleanWeight>),
            Integer($wrap<arcweight::semiring::IntegerWeight>),
            Min($wrap<arcweight::semiring::MinWeight>),
            Max($wrap<arcweight::semiring::MaxWeight>),
        }

        impl $name {
            /// Returns the semiring of the value.
            #[allow(dead_code)]
            pub fn kind(&self) -> $crate::weights::SemiringKind {
                use $crate::weights::SemiringKind as K;
                match self {
                    $name::Tropical(_) => K::Tropical,
                    $name::Log(_) => K::Log,
                    $name::Probability(_) => K::Probability,
                    $name::Real(_) => K::Real,
                    $name::Boolean(_) => K::Boolean,
                    $name::Integer(_) => K::Integer,
                    $name::Min(_) => K::Min,
                    $name::Max(_) => K::Max,
                }
            }
        }
    };
}

/// Runs `$body` with `$f` bound to the inner value of any variant of a [`tagged_enum!`].
#[macro_export]
macro_rules! with_tagged {
    ($e:expr, $name:ident, $f:ident => $body:expr) => {
        match $e {
            $name::Tropical($f) => $body,
            $name::Log($f) => $body,
            $name::Probability($f) => $body,
            $name::Real($f) => $body,
            $name::Boolean($f) => $body,
            $name::Integer($f) => $body,
            $name::Min($f) => $body,
            $name::Max($f) => $body,
        }
    };
}

/// Maps every variant of one tagged enum to the same variant of another:
/// `convert_tagged!(value, From, To, f => expr)`.
#[macro_export]
macro_rules! convert_tagged {
    ($e:expr, $from:ident, $to:ident, $f:ident => $body:expr) => {
        match $e {
            $from::Tropical($f) => $to::Tropical($body),
            $from::Log($f) => $to::Log($body),
            $from::Probability($f) => $to::Probability($body),
            $from::Real($f) => $to::Real($body),
            $from::Boolean($f) => $to::Boolean($body),
            $from::Integer($f) => $to::Integer($body),
            $from::Min($f) => $to::Min($body),
            $from::Max($f) => $to::Max($body),
        }
    };
}
