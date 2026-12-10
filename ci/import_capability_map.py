"""Imports a capability map kept as a Markdown list into the repository's data files.

Usage: ``python3 ci/import_capability_map.py rust MAP.md`` writes
``docs/capability-map/rust.tsv``; ``python3 ci/import_capability_map.py python MAP.md``
writes ``docs/capability-map/python.tsv``. A Markdown row reads
``- [x] `<0.3.0 item>`: <0.4.0 form and notes>`` under ``###`` (Rust: the source file)
or ``##`` (Python: the part of the API) headings. Only the rows of 0.3.0 items are
imported (Rust public items and examples from the Rust map; Python API, Cargo features
and benchmarks from the Python map), and each note is reduced to what a migrating user
needs: references to tests, defect numbers, commits and the work process are dropped.

Each TSV row is: section, item, status, form, note.

- ``status`` is ``unchanged`` (same name and behaviour), ``changed`` (same name, the note
  says what changed), ``replaced`` (provided by ``form``), or ``restored``.
- ``form`` is the 0.4.0 name a reader looks up: the item's own name, or the first name
  the note gives for its replacement.
"""

from __future__ import annotations

from collections.abc import Iterator
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "capability-map"
ROW = re.compile(r"^- \[x\] (?P<item>`[^`]+`(?: \([^)]*\))?): (?P<text>.*)$")
KINDS = r"(?:fn|struct|enum|trait|type|const|static|mod|macro|union|function|class|method)"

DROP = [
    r"\s*\(audit pending, plan A1c\)",
    r",? unchanged in this branch",
    r" in this branch",
    r";?\s*covered by its existing tests",
    r"\s*\((?:KW|D)-?\d+[^)]*\)",
    r"\b(?:KW-\d+|D\d{2})\b,?",
    r"\(\s*\)",
    r"\b[0-9a-f]{7,40}\b",
    r",?\s*(?:on|by) the kernel branch",
    r";?\s*audit pending(?: \([^)]*\))?",
    r"\s*\(session \d+[^)]*\)",
    r",?\s*\bsession \d+\b",
    r"\s*\(see (?:the )?kernel log\)",
    r";\s*see (?:the )?kernel log(?=\))",
    r";?\s*owner decision recorded[^;]*",
    r"\s*\(owner's decision[^)]*\)",
    r",?\s*owner's decision",
    r"\bG\d+: ",
]


def is_test_ref(segment: str) -> bool:
    s = segment.strip()
    if not s:
        return True
    if re.search(r"\btests?\b|\bdoctests?\b|tests/|\.py\b|::test_|cargo (?:bench|clippy|test)|CI `", s):
        return True
    if re.search(r"`(?:defects|search|formats|observed|symbols|golden|interchange|compose|plan)::[a-z0-9_*]+`|`kw\d+_[a-z0-9_*]*`|`d\d+_[a-z0-9_*]*`", s):
        return True
    ticks = re.findall(r"`([^`]*)`", s)
    rest = re.sub(r"`[^`]*`|[,\s]|and", "", s)
    return bool(ticks) and not rest and all(re.fullmatch(r"[a-z0-9_:*]+", t) and ("::" in t or "*" in t) for t in ticks)


def clean(text: str) -> str:
    text = re.split(r"\.? Tests?: ", text)[0]
    for pattern in DROP:
        text = re.sub(pattern, "", text)
    parts = [p for p in text.split(";") if not is_test_ref(p)]
    text = ";".join(parts).strip().rstrip(".;, ")
    text = re.sub(r"\s{2,}", " ", text).replace(" ,", ",").replace("( ", "(").replace(" )", ")")
    return text.replace("\t", " ")


def name_of(item: str) -> str:
    m = re.match(r"`([^`]+)`", item)
    if m is None:
        raise SystemExit(f"a capability item is not a code span: {item!r}")
    inner = m.group(1)
    inner = re.sub(rf"^{KINDS}\s+", "", inner)
    return inner


def first_name(text: str) -> str | None:
    for token in re.findall(r"`([^`]+)`", text):
        token = re.split(r"[(<\s=]", token.strip())[0]
        token = token.split("::")[-1] if "::" in token and not token.endswith("::") else token
        token = token.strip(".,{}")
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", token):
            return token.split(".")[-1]
    return None


def classify(item: str, text: str) -> tuple[str, str]:
    name = name_of(item)
    low = text.lower()
    if low.startswith("redundant with") or low.startswith("absorbed") or low.startswith("merged"):
        return "replaced", first_name(text) or name
    if low.startswith("restored"):
        return "restored", first_name(text) or name
    if low.startswith("crate private"):
        # the item keeps its name; the text names its visibility, not a form
        return "changed", name
    if re.match(r"(same name|present)\b", low):
        unchanged = re.fullmatch(
            r"(same name|present)( \([^)]*\))?(, builds under .*)?(,? unchanged( \([^)]*\))?)?",
            low.strip(),
        )
        return ("unchanged" if unchanged else "changed"), name
    return "changed", first_name(text) or name


def rows(path: Path, kind: str) -> Iterator[tuple[str, str, str, str, str]]:
    section: str | None = None
    top: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            top = line[3:].strip()
            section = top
            continue
        if line.startswith("### "):
            section = line[4:].strip().strip("`")
            continue
        m = ROW.match(line)
        if not m:
            continue
        if top is None or section is None:
            raise SystemExit(f"a capability row before the first `## ` heading: {line!r}")
        if kind == "rust" and not (top.startswith("Rust public items") or top.startswith("Examples")):
            continue
        if kind == "python" and not any(top.startswith(t) for t in ("Python API", "Cargo features", "Benchmarks")):
            continue
        status, form = classify(m["item"], clean(m["text"]))
        note = clean(m["text"])
        if top.startswith("Examples") or top.startswith("Benchmarks"):
            if top.startswith("Benchmarks"):
                group = re.search(r"group `([^`]+)`", note)
                form = group.group(1) if group else re.findall(r"`([^`]+)`", note)[0]
            else:
                form = name_of(m["item"])
            if top.startswith("Examples"):
                status = "unchanged"
        if kind == "python" and top.startswith("Python API"):
            form = first_name(m["text"]) or name_of(m["item"])
            status = "changed" if form == name_of(m["item"]) else "replaced"
        if kind == "python" and top.startswith("Cargo features"):
            form = name_of(m["item"])
        yield section, m["item"], status, form, note


def main() -> int:
    kind, source = sys.argv[1], Path(sys.argv[2])
    out = OUT / f"{kind}.tsv"
    lines = ["section\titem\tstatus\tform\tnote"]
    for row in rows(source, kind):
        lines.append("\t".join(row))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{out.relative_to(ROOT)}: {len(lines) - 1} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
