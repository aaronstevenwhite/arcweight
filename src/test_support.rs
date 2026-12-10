//! Shared configuration of the unit tests.

use proptest::test_runner::Config as ProptestConfig;

/// Returns the configuration of a property test that runs `cases` cases
/// natively.
///
/// Under Miri, which interprets every instruction, the test runs 16 cases,
/// and failing cases are not saved to a file: Miri's isolation forbids the
/// working-directory and file access that saving needs, and it stays on.
pub(crate) fn proptest_config(cases: u32) -> ProptestConfig {
    if cfg!(miri) {
        ProptestConfig {
            cases: 16,
            failure_persistence: None,
            ..ProptestConfig::default()
        }
    } else {
        ProptestConfig {
            cases,
            ..ProptestConfig::default()
        }
    }
}
