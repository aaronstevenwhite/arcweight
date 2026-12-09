"""Checks the capability maps and the migration guide generated from them.

Usage: ``python3 ci/check_capability_map.py [--docs target/doc]`` from the repository root.

Fails when

- a 0.3.0 item of the baselines (``ci/capability-baseline-rust.txt``,
  ``ci/capability-baseline-python.txt``) has no row in ``docs/capability-map/*.tsv``, or a
  row says the item was removed;
- ``docs/migration-0.4.md`` differs from what ``ci/migration_guide.py`` generates;
- a row's 0.4.0 form does not exist: a Python name in the type stubs or the package's
  ``__all__``, a Cargo feature in ``Cargo.toml``, a benchmark group in ``benches/suite``, an
  example file in ``examples/``, and, with ``--docs``, a Rust name among the items and
  members of the built documentation (``cargo doc --all-features --no-deps``), except the
  items ``ci/capability-unnameable.txt`` lists (``pub`` in a private module in 0.3.0 and
  0.4.0, so never part of the documented API);
- with ``--docs``, a row that says its item is crate private (``pub`` in a private module
  in 0.3.0, ``pub(crate)`` or ``pub(super)`` now) names an item that the built
  documentation does contain.
"""

from __future__ import annotations

import csv
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAPS = ROOT / "docs" / "capability-map"
STATUSES = {"unchanged", "changed", "replaced", "restored"}


def read(kind: str) -> list[dict[str, str]]:
    with open(MAPS / f"{kind}.tsv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def baseline(name: str) -> list[str]:
    lines = (ROOT / "ci" / name).read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line and not line.startswith("#")]


def rust_doc_names(docs: Path) -> set[str]:
    names = set()
    item = re.compile(r"^(?:struct|enum|trait|fn|type|constant|macro|static|union|derive|attr)\.(.+)\.html$")
    member = re.compile(r'id="(?:method|tymethod|variant|structfield|associatedconstant|associatedtype)\.([A-Za-z0-9_]+)"')
    for path in (docs / "arcweight").rglob("*"):
        if path.is_dir():
            names.add(path.name)
            continue
        m = item.match(path.name)
        if m:
            names.add(m.group(1))
        if path.suffix == ".html":
            names.update(member.findall(path.read_text(encoding="utf-8", errors="replace")))
    return names


def python_names() -> set[str]:
    stubs = (ROOT / "python" / "arcweight" / "_arcweight.pyi").read_text(encoding="utf-8")
    init = (ROOT / "python" / "arcweight" / "__init__.py").read_text(encoding="utf-8")
    names = set(re.findall(r"^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", stubs, re.M))
    names |= set(re.findall(r'^\s+"([A-Za-z_][A-Za-z0-9_]*)",$', init, re.M))
    names |= set(re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[:=]", stubs, re.M))
    return names


def main(argv: list[str]) -> int:
    docs = Path(argv[argv.index("--docs") + 1]) if "--docs" in argv else None
    problems: list[str] = []
    rust, python = read("rust"), read("python")
    for kind, rows in (("rust", rust), ("python", python)):
        for row in rows:
            if row["status"] not in STATUSES:
                problems.append(f"{kind}: {row['item']}: unknown status {row['status']!r}")
            if re.search(r"\bremoved\b", row["note"], re.I) and row["status"] != "changed":
                problems.append(f"{kind}: {row['item']}: closed as removed")
    mapped = {(r["section"], r["item"]) for r in rust}
    for line in baseline("capability-baseline-rust.txt"):
        section, item = line.split("\t")
        if (section, item) not in mapped:
            problems.append(f"rust: {section} {item}: no row")
    py_mapped = {r["item"] for r in python}
    for line in baseline("capability-baseline-python.txt"):
        item = line.split(" ", 1)[1]
        if item not in py_mapped:
            problems.append(f"python: {item}: no row")

    sys.path.insert(0, str(ROOT / "ci"))
    import migration_guide

    guide = (ROOT / "docs" / "migration-0.4.md").read_text(encoding="utf-8")
    if guide != migration_guide.render():
        problems.append("docs/migration-0.4.md is stale: run `just migration-guide`")

    names = python_names()
    features = set(tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["features"])
    suite = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "benches" / "suite").glob("*.rs"))
    for row in python:
        form = row["form"]
        if row["section"].startswith("Cargo features"):
            ok = form in features
        elif row["section"].startswith("Benchmarks") and form.endswith(".rs"):
            ok = (ROOT / form).exists()
        elif row["section"].startswith("Benchmarks"):
            group = form.removesuffix("/*").split("/")[0]
            ok = f'"{group}' in suite or f'"{form}' in suite
        else:
            ok = form in names
        if not ok:
            problems.append(f"python: {row['item']}: 0.4.0 form {form!r} not found")
    doc_names = rust_doc_names(docs) if docs else None
    unnameable = {tuple(line.split("\t")) for line in baseline("capability-unnameable.txt")}
    for row in rust:
        form = row["form"]
        if row["section"].startswith("Examples"):
            ok = (ROOT / form.strip("`")).exists()
        elif doc_names is None:
            continue
        elif row["note"].lower().startswith("crate private"):
            if form in doc_names:
                problems.append(f"rust: {row['section']} {row['item']}: said to be crate private, but {form!r} is documented")
            continue
        else:
            ok = form in doc_names or (row["section"], row["item"]) in unnameable
        if not ok:
            problems.append(f"rust: {row['section']} {row['item']}: 0.4.0 form {form!r} not found")

    for problem in problems:
        print(problem)
    total = len(rust) + len(python)
    if problems:
        print(f"\n{len(problems)} problem(s) in {total} capability rows.")
        return 1
    checked = "" if doc_names is not None else " (Rust forms not checked: pass --docs)"
    print(f"All {total} capability rows are mapped, their forms exist{checked}, and the migration guide is current.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
