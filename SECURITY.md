# Security policy

## Supported versions

Security fixes are made in the newest minor release (for example 0.4.x while 0.4 is the
newest) of the `arcweight` crate and the `arcweight` Python package.

## Reporting a vulnerability

Report a vulnerability privately through GitHub: on the repository page, **Security**,
**Report a vulnerability**. Do not open a public issue. A report receives a reply within
seven days; a confirmed vulnerability is fixed in a patch release, announced in the
release notes and, for the Rust crate, through a RustSec advisory.

Relevant areas: the readers of untrusted files (`io::read_openfst`, `io::read_binary`,
`io::read_text`, FAR archives, rkyv archives and memory-mapped loading), the array import
(`interchange::from_arrays`, `MachineArrays.from_numpy`), and the `unsafe` code
(`optimization::simd_ops`, `fst::csr_fst`, `fst::concurrent_fst`, `io::rkyv_format`).

## Dependencies

`cargo deny check` runs on every pull request and daily against the RustSec advisory
database; an advisory fails CI until the dependency is updated or the advisory is
listed, with a reason, in `deny.toml`.
