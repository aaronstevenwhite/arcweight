## What this changes

<!-- What the library does after this change that it did not do before, or did differently. -->

## How it is tested

<!-- The tests that check the change against an independent expectation: an oracle
comparison, a hand-derived value (with its derivation in the test), or a property. -->

## Checklist

- [ ] `just ci` passes locally (or the CI jobs it mirrors).
- [ ] New behaviour is tested against an independent expectation; no test was weakened,
      ignored or skipped (a disabled test carries a linked reason).
- [ ] Public items are documented (summary line, `# Errors`, `# Panics`, examples that
      run as doctests); the Python API has docstrings with examples and type stubs.
- [ ] No capability of an earlier release is removed (the rows of
      `docs/capability-map/` are updated for any renamed or merged entry point, and
      `just migration-guide` regenerates the guide).
- [ ] A change made for speed cites the CodSpeed comparison on this pull request, or
      before and after numbers from `just bench <filter>` with the machine named.
- [ ] `CHANGELOG.md` has an entry under `[Unreleased]`; breaking changes are marked.
