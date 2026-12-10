# Publishing a release

A release publishes one version of the `arcweight` crate to crates.io and of the
`arcweight` Python package (fourteen wheels and an sdist) to PyPI. Push a version tag
such as `vX.Y.Z` on a commit in `main` to start `.github/workflows/release.yml`. The
workflow verifies the tagged commit and tests the artifacts before it publishes.
Both registries authenticate the workflow through OpenID Connect (trusted publishing).

## One-time configuration

### crates.io

1. Sign in at <https://crates.io> as an owner of `arcweight`.
2. Open the crate's **Settings**, **Trusted Publishing**, and add a GitHub publisher:
   repository owner `aaronstevenwhite`, repository `arcweight`, workflow filename
   `release.yml`, environment `crates-io`.
3. Delete the old `CRATES_IO_TOKEN` API token on crates.io (Account Settings, API
   Tokens) once the first trusted release has succeeded.

### PyPI

1. Sign in at <https://pypi.org> as an owner of `arcweight`.
2. Open **Manage project**, **Publishing**, and add a trusted publisher of type GitHub:
   owner `aaronstevenwhite`, repository `arcweight`, workflow `release.yml`, environment
   `pypi`.
3. Revoke the old `PYPI_API_TOKEN` token after the first trusted release.

### GitHub

1. **Settings, Environments**: create `crates-io` and `pypi`. For each, under
   *Deployment branches and tags*, allow only tags matching `v*`; optionally add the
   owner as a required reviewer, so that a release waits for a click before publishing.
2. After the first trusted release succeeds, remove the legacy `CRATES_IO_TOKEN`
   and `PYPI_API_TOKEN` secrets under **Settings, Secrets and variables, Actions**.
3. **Settings, Actions, General**: *Workflow permissions* "Read repository contents";
   the workflows request any further permission per job.
4. **Settings, Branches** (or a ruleset) for `main`: require the status check
   **CI passed** (the `ci-ok` job) and, to gate on performance, **CodSpeed Performance
   Analysis**.
5. **Settings, Code security**: enable Dependabot alerts and security updates, and
   private vulnerability reporting (used by `SECURITY.md`).
6. Install the CodSpeed GitHub app on the repository (benchmarks) and the Codecov app
   (coverage upload; both authenticate by OIDC, no token).

## Procedure

Tools: `git-cliff` 2.14 and `cargo-release` 1.1 (or `just`, which wraps them).

1. On an up-to-date `main` with CI green, draft the changelog section from the history:
   `git cliff --unreleased --tag vX.Y.Z --output changelog-draft.md`
   (or `just release-prepare X.Y.Z`). The draft lists every commit since the last tag,
   grouped by its leading verb; it is not written into `CHANGELOG.md`, whose
   `## [Unreleased]` section is kept by hand.
2. Check the `[Unreleased]` section of `CHANGELOG.md` against the draft (every user-visible
   change present, breaking changes marked with their migration), rename it to
   `## [X.Y.Z] - date` under a new empty `## [Unreleased]`, delete the draft, and commit:
   "Updates the changelog for X.Y.Z."
3. `cargo release X.Y.Z` (dry run) then `cargo release X.Y.Z --execute`. This bumps the
   workspace version (the only place a version is written; the Python package and its
   `__version__` derive from it), commits "Releases X.Y.Z.", and creates the tag
   `vX.Y.Z` locally. It refuses if `CHANGELOG.md` has no `## [X.Y.Z] - date` section.
4. Push the release commit to `main` and wait for its CI to pass, then push the
   tag with `git push origin vX.Y.Z`. The tag must point to the release commit on
   `main`. If a merge rewrites the commit, create the local tag at the merged
   release commit before pushing it.
5. The release workflow then runs, in order, and stops at the first failure:
   - `verify` checks that the tagged commit is in `main`, the tag names the workspace
     version, and the changelog has a section for that version. It runs
     `cargo semver-checks` against the newest crates.io release, the full test suite
     and doctests, and `cargo package` to build the crate from its packaged sources.
   - `wheels` (fourteen jobs) and `sdist`: per platform, an abi3 wheel for CPython 3.11 and
     later (3.14 included) and a `cp314t` wheel for free-threaded CPython 3.14, on Linux
     manylinux 2.28 and musllinux 1.2 (x86_64, aarch64), macOS (arm64, x86_64), Windows
     (x86_64). The workflow installs each wheel in a fresh environment and smoke-tests
     it with `ci/smoke_test_wheel.py`. The non-musllinux abi3 wheels run on CPython 3.11
     and 3.14, with the full Python suite on 3.14. The musllinux wheels run in an Alpine
     container. The workflow also installs and smoke-tests the sdist.
   - `verify-distributions` checks that all fourteen wheels and the sdist are present
     before either registry can publish.
   - `publish-crate` (environment `crates-io`): `cargo publish`. A failure fails the
     release; PyPI is not touched.
   - `publish-pypi` (environment `pypi`), only after the crate is published: uploads the
     fourteen wheels and the sdist, with PEP 740 attestations.
   - `github-release`: creates the GitHub release with the changelog section as notes and
     every artifact attached.
6. Order with dependants: the crate is published first, then the wheels for every
   platform and Python version (the workflow enforces both steps in that order); Quivers,
   which requires ArcWeight 0.4 (Python 3.14 or later on Linux x86_64 and aarch64, macOS
   arm64 and x86_64, Windows x86_64, all covered by the wheels above), is released only
   after the PyPI upload has finished.
7. Check <https://crates.io/crates/arcweight>, <https://pypi.org/project/arcweight/> and
   <https://docs.rs/arcweight>.

Once the release commit is on `main`, rehearse without publishing through **Actions,
Release, Run workflow** on `main`. Check that the run uses the release commit and that
`verify`, `wheels`, `sdist` and `verify-distributions` all pass.
Pull requests that change the release workflow also run these checks.

## When a step fails

- `verify` or a build job: fix on `main`, delete the tag locally and remotely
  (`git tag -d vX.Y.Z`, `git push origin :refs/tags/vX.Y.Z`), and start again at step 3.
  Nothing was published.
- `publish-crate`: nothing was published. Fix the cause (usually the trusted publisher
  configuration) and re-run the failed job.
- `publish-pypi` after the crate was published: the crate version is permanent. Fix the
  cause and re-run the failed job; the workflow's artifacts are reused.
- A published release with a defect: publish a patch release. crates.io versions can be
  yanked (`cargo yank --version X.Y.Z`); PyPI releases can be yanked from the project page.

## What only a real release verifies

The workflows are linted with `actionlint`. A rehearsal verifies the builds and the
distribution set. Proof of the trusted-publisher exchanges, deployment tag policies,
and registry uploads comes from the release run.
