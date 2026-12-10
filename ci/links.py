"""Checks every link in the documentation, the Rust sources and the Python package with lychee.

Usage: ``python3 ci/links.py [--cache] [--summary FILE]`` from the repository root, with
lychee installed and the crate documentation built (``cargo doc -p arcweight
--all-features --no-deps``) into ``target/doc``, or into ``$CARGO_TARGET_DIR/doc``.

Three kinds of link are rewritten before they are checked:

- ``https://doi.org/<doi>`` is checked through doi.org's handle API
  (``https://doi.org/api/handles/<doi>``), which answers 200 for a registered DOI and 404
  for an unknown one, without following the DOI to a publisher that refuses automated
  clients.
- ``https://docs.rs/arcweight/latest/arcweight/...`` is checked against the documentation
  built from this checkout, since docs.rs shows only the last release.
- ``https://github.com/aaronstevenwhite/arcweight/(tree|blob)/main/...`` is checked against
  the files of this checkout, the tree that becomes ``main`` when it merges.

Before the check, the same rewriting is applied to a file of made-up links, one of each
kind, and every one of them must be reported broken, so a rewrite that hides broken links
fails this script. Exit status 1 when a link is broken or a made-up link passes.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ["**/*.md", "src/**/*.rs", "python/**/*.py", "python/**/*.pyi"]
# links that must be reported broken: an unregistered DOI, a page the built documentation
# lacks and a file the checkout lacks
MADE_UP = [
    "https://doi.org/10.1137/arcweight-not-a-registered-doi",
    "https://docs.rs/arcweight/latest/arcweight/no_such_module/",
    "https://github.com/aaronstevenwhite/arcweight/blob/main/no/such/file.rs",
]


def target_dir() -> Path:
    """Returns cargo's target directory.

    Returns
    -------
    Path
        ``CARGO_TARGET_DIR`` when it is set, else ``target`` in the repository.
    """
    return Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve()


def docs_dir() -> Path:
    """Returns the built crate documentation's directory.

    Returns
    -------
    Path
        ``doc`` under :func:`target_dir`.

    Raises
    ------
    SystemExit
        When the documentation has not been built there.
    """
    doc = target_dir() / "doc"
    if not (doc / "arcweight" / "index.html").is_file():
        raise SystemExit(f"no crate documentation in {doc}: run `cargo doc -p arcweight --all-features --no-deps` first")
    return doc


def remaps(doc: Path) -> list[str]:
    """Returns lychee's ``--remap`` arguments for the three rewritten kinds of link.

    Parameters
    ----------
    doc : Path
        The built crate documentation's directory.

    Returns
    -------
    list[str]
        The arguments, each ``--remap`` followed by its pattern and replacement.
    """
    rules = [
        r"^https://doi\.org/(.+)$ https://doi.org/api/handles/$1",
        rf"^https://docs\.rs/arcweight/latest/arcweight/(.*)$ {(doc / 'arcweight').as_uri()}/$1",
        rf"^https://github\.com/aaronstevenwhite/arcweight/(?:tree|blob)/main/(.*)$ {ROOT.as_uri()}/$1",
    ]
    return [arg for rule in rules for arg in ("--remap", rule)]


def excluded() -> list[str]:
    """Returns lychee's ``--exclude-path`` arguments for cargo's target directory.

    Build output (rustdoc's bundled font licences, dependency sources) is not this
    repository's text, and the input globs would reach it when the target directory lies
    inside the repository.

    Returns
    -------
    list[str]
        ``--exclude-path`` with the target directory's path, relative and absolute, as
        regular expressions; nothing when it lies outside the repository.
    """
    target = target_dir()
    if not target.is_relative_to(ROOT):
        return []
    relative = target.relative_to(ROOT).as_posix()
    return ["--exclude-path", f"^(\\./)?{re.escape(relative)}/", "--exclude-path", f"^{re.escape(target.as_posix())}/"]


def lychee(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Runs lychee from the repository root.

    Parameters
    ----------
    args : list[str]
        lychee's arguments.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The finished run, with standard output and error combined in ``stdout``.
    """
    command = ["lychee", "--no-progress", *args]
    print("$", " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def main() -> int:
    if __doc__ is None:
        raise SystemExit("links.py needs its docstring (run without -OO)")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", action="store_true", help="reuse lychee's results of the last day")
    parser.add_argument("--summary", type=Path, help="append the Markdown report to this file")
    args = parser.parse_args()
    rewrite = remaps(docs_dir())

    with tempfile.TemporaryDirectory() as scratch:
        made_up = Path(scratch) / "made-up-links.md"
        made_up.write_text("".join(f"- <{url}>\n" for url in MADE_UP), encoding="utf-8")
        control = lychee([*rewrite, "--format", "json", str(made_up)])
    # lychee exits 2 when links are broken; any other status is a failed run
    if control.returncode != 2:
        print(control.stdout)
        raise SystemExit(f"the made-up links: lychee exited {control.returncode}, not 2 (broken links)")
    passed = [url for url in MADE_UP if url not in control.stdout]
    if passed:
        print(control.stdout)
        raise SystemExit(f"made-up links that the rewriting let pass: {passed}")
    print(f"each of the {len(MADE_UP)} made-up links is reported broken", flush=True)

    cache = ["--cache", "--max-cache-age", "1d"] if args.cache else []
    run = lychee([*cache, *excluded(), *rewrite, "--format", "markdown", *INPUTS])
    print(run.stdout)
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as summary:
            summary.write(run.stdout)
    return 0 if run.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
