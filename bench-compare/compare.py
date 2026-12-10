"""Drives the interleaved comparison, the before/after comparison and the crossover.

    python bench-compare/compare.py compare --worker NAME=COMMAND ... --out DIR [--rounds N]
    python bench-compare/compare.py crossover --binary PATH --out DIR [--rounds N]
    python bench-compare/compare.py build --arcweight-src DIR --work DIR --out PATH

``compare`` starts one worker process per library (or per ArcWeight commit) and keeps it
running: ``NAME=COMMAND`` names it and gives its command line, for instance
``arcweight=target/release/arcweight-bench-compare --worker arcweight`` or
``openfst=python -I bench-compare/openfst_bench.py --worker`` (the protocol is in
``src/main.rs``, "Worker"). For each task, every worker first runs it once and writes its
result, and the results are checked against each other (below); then each worker's
number of calls per sample is set so that a sample lasts at least 10 ms; then come
``N`` rounds (at least 7), and in each round every task is timed once per worker, the
workers taking turns (A B C A B C ..., never all of A's runs before B's). A row reports
each worker's median time per call and its spread over the rounds (minimum, maximum and
the median absolute deviation as a share of the median).

Checks, by the task's kind: ``machine`` (same number of states and arcs, and the same
weighted relation), ``relation`` (the same weighted relation; sizes are reported),
``best`` (the same best cost), ``distances`` (the same distance for every state). The
weighted relation is compared through the 25 cheapest (input, output) string pairs with
their costs, enumerated best first by this script from each worker's result, so the
weights are checked as well as the structure; pairs that tie with the 25th cost are
compared by cost only, since which of them a library's machine lists first is arbitrary.
A failed check is reported in the table and makes the command exit with status 1 after
writing every output, because a faster wrong answer is not a result.

``crossover`` runs the binary ``arcweight-bench-crossover``
(``src/bin/arcweight-bench-crossover.rs``) and reports, for each parallel entry point, the
median times at each size of the entry point run in parallel, the same entry point run on
one thread, and the library's sequential form, their ratios, and the crossover: the
smallest size (in the entry point's size measure) from which the parallel run's median is
below the one-thread run's at every larger size measured. Parallel and one-thread results
that are not identical, a sequential form whose result differs, or an input a call
refuses, are reported and make the command exit with status 1.

``build`` builds the harness of this checkout against the ArcWeight source in another
directory (another commit, for the before/after comparison) and copies the binary to
``PATH``.

Every command writes ``results.json`` (the machine, the commands, every sample) and
``results.md`` (the tables, also suitable for a GitHub job summary) into ``DIR``.
"""

from __future__ import annotations

import argparse
import ctypes
import heapq
import json
import math
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# terminal colour codes, which cargo writes when CARGO_TERM_COLOR is `always`
ANSI = re.compile(r"\x1b\[[0-9;]*m")
ROOT = HERE.parent
K_BEST = 25
MAX_POPS = 2_000_000
SAMPLE_SECONDS = 0.010
TOLERANCE = 1e-3


# --- the machine ----------------------------------------------------------------------


def _run(command: list[str]) -> str | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _windows_memory() -> int | None:
    class Status(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            ("total_physical", ctypes.c_ulonglong),
            ("available_physical", ctypes.c_ulonglong),
            ("total_page_file", ctypes.c_ulonglong),
            ("available_page_file", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("available_virtual", ctypes.c_ulonglong),
            ("available_extended_virtual", ctypes.c_ulonglong),
        ]

    status = Status()
    status.length = ctypes.sizeof(Status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
        return int(status.total_physical)
    return None


def machine() -> dict[str, str | int | float | list[float] | None]:
    """Describes the machine the measurements run on.

    Returns
    -------
    dict
        CPU model, logical and physical cores, memory in bytes, operating system and, on
        a GitHub runner, its image and version, the Rust compiler, Python, and the load
        average where the system reports one.
    """
    system = platform.system()
    cpu = None
    physical = None
    memory = None
    if system == "Linux":
        info = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        cpu = next((line.split(":", 1)[1].strip() for line in info.splitlines() if line.startswith("model name")), None)
        # a physical core is a distinct (physical id, core id) pair among the processors
        core_ids: set[tuple[str, str]] = set()
        for block in info.split("\n\n"):
            fields = dict(
                (key.strip(), value.strip())
                for key, _, value in (line.partition(":") for line in block.splitlines())
            )
            if "physical id" in fields and "core id" in fields:
                core_ids.add((fields["physical id"], fields["core id"]))
        physical = len(core_ids) or None
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        kib = next(int(line.split()[1]) for line in meminfo.splitlines() if line.startswith("MemTotal"))
        memory = kib * 1024
    elif system == "Darwin":
        cpu = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        physical = int(_run(["sysctl", "-n", "hw.physicalcpu"]) or 0) or None
        memory = int(_run(["sysctl", "-n", "hw.memsize"]) or 0) or None
    elif system == "Windows":
        cpu = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
        cores = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).NumberOfCores"])
        physical = int(cores) if cores and cores.isdigit() else None
        memory = _windows_memory()
    load = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    return {
        "cpu": cpu or platform.processor() or None,
        "logical_cores": os.cpu_count(),
        "physical_cores": physical,
        "memory_bytes": memory,
        "os": platform.platform(),
        "runner_os": os.environ.get("RUNNER_OS"),
        "runner_arch": os.environ.get("RUNNER_ARCH"),
        "image": os.environ.get("ImageOS"),
        "image_version": os.environ.get("ImageVersion"),
        "rustc": _run(["rustc", "-Vv"]),
        "python": sys.version.split()[0],
        "load_average": load,
    }


def machine_markdown(m: dict) -> str:
    memory = f"{m['memory_bytes'] / 2**30:.1f} GiB" if m.get("memory_bytes") else "unknown"
    image = f"{m['image']} {m['image_version']}" if m.get("image") else "not a GitHub runner"
    rustc = (m.get("rustc") or "unknown").splitlines()[0]
    load = ", ".join(f"{x:.2f}" for x in m["load_average"]) if m.get("load_average") else "not reported"
    return "\n".join(
        [
            f"- CPU: {m.get('cpu') or 'unknown'}; {m.get('logical_cores')} logical cores"
            + (f", {m['physical_cores']} physical" if m.get("physical_cores") else ""),
            f"- Memory: {memory}",
            f"- OS: {m.get('os')}; runner image: {image}",
            f"- Rust: {rustc}; Python {m.get('python')}",
            f"- Load average at start: {load}",
        ]
    )


# --- workers --------------------------------------------------------------------------


class Worker:
    """A running worker process and the protocol of ``src/main.rs``, "Worker"."""

    def __init__(self, name: str, command: list[str]) -> None:
        self.name = name
        self.command = command
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )

    def ask(self, line: str) -> list[str]:
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()
        answer = []
        for reply in self.process.stdout:
            reply = reply.rstrip("\n")
            if reply == "end":
                return answer
            answer.append(reply)
        raise SystemExit(f"worker {self.name} stopped while answering {line!r} (exit {self.process.wait()})")

    def time(self, task: str, calls: int) -> float:
        (answer,) = self.ask(f"time {task} {calls}")
        return float(answer.split()[1]) / calls

    def close(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write("quit\n")
        self.process.stdin.close()
        self.process.wait(timeout=60)


def calls_per_sample(worker: Worker, task: str) -> int:
    calls = 1
    while True:
        (answer,) = worker.ask(f"time {task} {calls}")
        if float(answer.split()[1]) >= SAMPLE_SECONDS or calls >= 1 << 20:
            return calls
        calls *= 2


# --- checks ---------------------------------------------------------------------------


def parse(lines: list[str]) -> dict:
    """Reads a worker's dump into a machine or a list of distances."""
    start, finals, arcs, distances = None, {}, {}, []
    for line in lines:
        kind, *rest = line.split()
        if kind == "start":
            start = int(rest[0])
        elif kind == "final":
            finals[int(rest[0])] = float(rest[1])
        elif kind == "arc":
            s, t, i, o = (int(x) for x in rest[:4])
            arcs.setdefault(s, []).append((t, i, o, float(rest[4])))
        elif kind == "dist":
            distances.append(float(rest[0]))
        else:
            raise SystemExit(f"unknown dump line {line!r}")
    states = set(finals) | set(arcs) | {t for out in arcs.values() for t, *_ in out}
    if start is not None:
        states.add(start)
    return {
        "start": start,
        "finals": finals,
        "arcs": arcs,
        "distances": distances,
        "size": (len(states), sum(len(out) for out in arcs.values())),
    }


def cheapest_pairs(m: dict) -> tuple[list[tuple[float, tuple, tuple]], str | None]:
    """The ``K_BEST`` cheapest (input, output) string pairs of a tropical machine.

    Returns
    -------
    tuple
        The pairs as ``(cost, input labels, output labels)`` in order of cost, each pair
        once with its least cost, and ``None``, or an empty list and the reason the
        enumeration is not possible (a negative weight, or more than ``MAX_POPS`` steps).
    """
    if m["start"] is None:
        return [], None
    weights = [w for out in m["arcs"].values() for *_, w in out] + list(m["finals"].values())
    if any(w < 0 for w in weights):
        return [], "a negative weight (best-first enumeration needs nonnegative costs)"
    heap: list = [(0.0, 0, False, m["start"], (), ())]
    counter = 1
    settled: set = set()
    found: dict = {}
    pops = 0
    while heap and len(found) < K_BEST:
        cost, _, done, state, ilabels, olabels = heapq.heappop(heap)
        pops += 1
        if pops > MAX_POPS:
            return [], f"more than {MAX_POPS} steps"
        if done:
            found.setdefault((ilabels, olabels), cost)
            continue
        key = (state, ilabels, olabels)
        if key in settled:
            continue
        settled.add(key)
        if state in m["finals"] and not math.isinf(m["finals"][state]):
            heapq.heappush(heap, (cost + m["finals"][state], counter, True, state, ilabels, olabels))
            counter += 1
        for t, i, o, w in m["arcs"].get(state, []):
            if math.isinf(w):
                continue
            heapq.heappush(
                heap,
                (cost + w, counter, False, t, ilabels + ((i,) if i else ()), olabels + ((o,) if o else ())),
            )
            counter += 1
    return sorted((c, i, o) for (i, o), c in found.items()), None


def close(a: float, b: float) -> bool:
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))


def same_relation(a: list, b: list) -> str | None:
    """Compares two cheapest-pair lists; returns ``None`` or what differs."""
    if len(a) < K_BEST or len(b) < K_BEST:
        if len(a) != len(b):
            return f"{len(a)} against {len(b)} string pairs"
        boundary = math.inf
    else:
        boundary = a[-1][0]
        if not close(a[-1][0], b[-1][0]):
            return f"the {K_BEST}th cost is {a[-1][0]} against {b[-1][0]}"

    def below(pairs: list) -> dict:
        return {(i, o): c for c, i, o in pairs if math.isinf(boundary) or c < boundary - TOLERANCE * max(1.0, abs(boundary))}

    ta, tb = below(a), below(b)
    if ta.keys() != tb.keys():
        missing = sorted(ta.keys() ^ tb.keys())[:1]
        return f"the string pairs differ (for instance {missing[0]})"
    for pair, cost in ta.items():
        if not close(cost, tb[pair]):
            return f"the cost of {pair} is {cost} against {tb[pair]}"
    return None


def check(kind: str, results: dict[str, dict]) -> tuple[str, list[str]]:
    """Checks every worker's result against the first's.

    Returns
    -------
    tuple
        ``"ok"``, ``"FAILED"`` or ``"unchecked"``, and the notes that explain it.
    """
    names = list(results)
    reference = results[names[0]]
    notes: list[str] = []
    verdict = "ok"
    if kind == "distances":
        for name in names[1:]:
            d = results[name]["distances"]
            if len(d) != len(reference["distances"]) or not all(map(close, d, reference["distances"])):
                notes.append(f"{name}: distances differ from {names[0]}'s")
                verdict = "FAILED"
        return verdict, notes
    pairs = {}
    for name in names:
        pairs[name], reason = cheapest_pairs(results[name])
        if reason is not None:
            notes.append(f"{name}: relation not checked: {reason}")
            verdict = "unchecked"
    for name in names[1:]:
        if kind == "machine" and results[name]["size"] != reference["size"]:
            notes.append(f"{name}: size {results[name]['size']} against {reference['size']}")
            verdict = "FAILED"
        if verdict == "unchecked":
            continue
        if kind == "best":
            a, b = pairs[names[0]], pairs[name]
            if not a or not b or not close(a[0][0], b[0][0]):
                notes.append(f"{name}: best cost {b[0][0] if b else None} against {a[0][0] if a else None}")
                verdict = "FAILED"
            continue
        difference = same_relation(pairs[names[0]], pairs[name])
        if difference is not None:
            notes.append(f"{name}: {difference}")
            verdict = "FAILED"
    return verdict, notes


# --- statistics and tables ------------------------------------------------------------


def spread(samples: list[float]) -> dict[str, float]:
    median = statistics.median(samples)
    mad = statistics.median(abs(x - median) for x in samples)
    return {"median": median, "min": min(samples), "max": max(samples), "mad_share": mad / median if median else 0.0}


def duration(seconds: float) -> str:
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6)):
        if seconds >= scale:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds / 1e-9:.3g} ns"


def compare(args: argparse.Namespace) -> int:
    if args.rounds < 7:
        raise SystemExit("at least 7 rounds")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = machine()
    workers = []
    for spec in args.worker:
        name, _, command = spec.partition("=")
        workers.append(Worker(name, shlex.split(command, posix=os.name != "nt")))
    tasks: list[tuple[str, str]] = []
    for worker in workers:
        listed = [tuple(line.split("\t")[1:3]) for line in worker.ask("tasks")]
        if listed:
            tasks = listed
            break
    if not tasks:
        raise SystemExit("no worker lists the tasks")
    if args.tasks:
        tasks = [t for t in tasks if any(t[0].startswith(p) for p in args.tasks)]
    rows = {}
    failed = False
    for task, kind in tasks:
        results = {w.name: parse(w.ask(f"dump {task}")) for w in workers}
        verdict, notes = check(kind, results)
        failed |= verdict == "FAILED"
        calls = {w.name: calls_per_sample(w, task) for w in workers}
        rows[task] = {
            "kind": kind,
            "check": verdict,
            "notes": notes,
            "sizes": {name: r["size"] if kind != "distances" else len(r["distances"]) for name, r in results.items()},
            "calls_per_sample": calls,
            "samples": {w.name: [] for w in workers},
        }
        print(f"{task}: {verdict} {'; '.join(notes)}", file=sys.stderr, flush=True)
    for rnd in range(args.rounds):
        for task, _ in tasks:
            for worker in workers:
                rows[task]["samples"][worker.name].append(worker.time(task, rows[task]["calls_per_sample"][worker.name]))
        print(f"round {rnd + 1} of {args.rounds} done", file=sys.stderr, flush=True)
    for worker in workers:
        worker.close()
    for row in rows.values():
        row["stats"] = {name: spread(s) for name, s in row["samples"].items()}
    finished_load = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    names = [w.name for w in workers]
    result = {
        "machine": started,
        "load_average_at_end": finished_load,
        "meta": dict(item.partition("=")[::2] for item in args.meta),
        "rounds": args.rounds,
        "order": "interleaved: in each round every task is timed once per worker, the workers in turn",
        "workers": {w.name: w.command for w in workers},
        "tasks": rows,
    }
    (out / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    lines = [
        f"### {args.title}",
        "",
        machine_markdown(started),
        *(f"- {k}: {v}" for k, v in result["meta"].items()),
        "",
        f"Median time per call over {args.rounds} interleaved rounds; in parentheses the fastest and"
        " slowest round and the median absolute deviation as a share of the median. Times are"
        " comparable within a row (same runner, same run), not across runners.",
        "",
        "| Task | Result size | Check | " + " | ".join(names) + " | " + " | ".join(f"{n} / {names[0]}" for n in names[1:]) + " |",
        "|---|---|---|" + "---:|" * len(names) + "---:|" * (len(names) - 1),
    ]
    for task, row in rows.items():
        sizes = {str(s) for s in row["sizes"].values()}
        size = sizes.pop() if len(sizes) == 1 else ", ".join(f"{n} {s}" for n, s in row["sizes"].items())
        cells = []
        for name in names:
            st = row["stats"][name]
            cells.append(f"{duration(st['median'])} ({duration(st['min'])} to {duration(st['max'])}, ±{st['mad_share']:.0%})")
        base = row["stats"][names[0]]["median"]
        ratios = [f"{row['stats'][n]['median'] / base:.2f}" for n in names[1:]]
        lines.append(f"| `{task}` | {size} | {row['check']} | " + " | ".join(cells) + " | " + " | ".join(ratios) + " |")
    notes = [f"- `{task}`: {note}" for task, row in rows.items() for note in row["notes"]]
    if notes:
        lines += ["", "Check notes:", "", *notes]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if failed else 0


def crossover(args: argparse.Namespace) -> int:
    if args.rounds < 7:
        raise SystemExit("at least 7 rounds")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = machine()
    run = subprocess.run([args.binary, str(args.rounds)], capture_output=True, text=True, check=True)
    records = [json.loads(line) for line in run.stdout.splitlines() if line.strip()]
    ladders: dict[str, dict] = {}
    for r in records:
        if "ladder" in r:
            ladders[r["ladder"]] = {
                "against": r["sequential_form"],
                "size_measure": r["size_measure"],
                "default_threshold": r["default_threshold"],
                "sizes": {},
                "refused": None,
            }
            continue
        if "refused" in r:
            ladders[r["function"]]["refused"] = {"n": r["n"], "error": r["refused"]}
            continue
        size = ladders[r["function"]]["sizes"].setdefault(
            r["n"],
            {
                "size": r["size"],
                "sequential": [],
                "one_thread": [],
                "parallel": [],
                "agree": r["agree"],
                "agree_sequential": r["agree_sequential"],
            },
        )
        for form in ("sequential", "one_thread", "parallel"):
            size[form].append(r[form])
    lines = [
        "### Parallel crossover",
        "",
        machine_markdown(started),
        f"- Rayon threads: {os.environ.get('RAYON_NUM_THREADS') or 'the default (one per logical core)'}",
        "",
        (f"Median time per call over {args.rounds} rounds (the order of the three calls rotating) of"
        " each entry point run in parallel (threshold 0), the same entry point run on one thread"
        " (threshold `usize::MAX`, what it runs below its threshold), and the library's"
        " sequential form of the operation. The crossover is the smallest size, in the entry"
        " point's size measure, from which the parallel run's median is below the one-thread"
        " run's at every larger size measured on this runner; it is the threshold this runner's"
        " measurement supports."),
        "",
    ]
    failed = False
    for function, ladder in ladders.items():
        ns = sorted(ladder["sizes"])
        if not ns:
            lines += [f"#### `{function}`", "", f"Refused at the first size: {ladder['refused']}", ""]
            failed = True
            continue
        rows = ladder["sizes"]
        faster = {n: statistics.median(rows[n]["parallel"]) < statistics.median(rows[n]["one_thread"]) for n in ns}
        point = next((rows[n]["size"] for i, n in enumerate(ns) if all(faster[m] for m in ns[i:])), None)
        ladder["crossover"] = point
        largest = rows[ns[-1]]["size"]
        lines += [
            f"#### `{function}`",
            "",
            f"Against {ladder['against']}. Size: {ladder['size_measure']}. Default threshold:"
            f" {ladder['default_threshold']}. Crossover: "
            + (f"size {point}." if point is not None else f"none up to size {largest}."),
            "",
            (
                "| n | size | sequential form | one thread | parallel | parallel / one thread |"
                " parallel / sequential form | same result | sequential form agrees |"
            ),
            "|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for n in ns:
            row = rows[n]
            s, o, p = (spread(row[form]) for form in ("sequential", "one_thread", "parallel"))
            failed |= not row["agree"] or not row["agree_sequential"]
            lines.append(
                f"| {n} | {row['size']} | {duration(s['median'])} (±{s['mad_share']:.0%})"
                f" | {duration(o['median'])} (±{o['mad_share']:.0%}) | {duration(p['median'])} (±{p['mad_share']:.0%})"
                f" | {p['median'] / o['median']:.2f} | {p['median'] / s['median']:.2f}"
                f" | {'yes' if row['agree'] else 'NO'} | {'yes' if row['agree_sequential'] else 'NO'} |"
            )
        if ladder["refused"] is not None:
            failed = True
            lines.append(f"\nREFUSED at n = {ladder['refused']['n']}: {ladder['refused']['error']}")
        lines.append("")
    result = {"machine": started, "rounds": args.rounds, "ladders": ladders, "records": records}
    (out / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if failed else 0


def build(args: argparse.Namespace) -> int:
    """Builds this checkout's harness against the ArcWeight source in ``--arcweight-src``."""
    source = Path(args.arcweight_src).resolve()
    work = Path(args.work).resolve()
    harness = work / "bench-compare"
    if work.exists():
        shutil.rmtree(work)
    (harness / "src").mkdir(parents=True)
    (work / "benches" / "suite").mkdir(parents=True)
    shutil.copy2(ROOT / "benches" / "suite" / "inputs.rs", work / "benches" / "suite" / "inputs.rs")
    shutil.copy2(HERE / "src" / "main.rs", harness / "src" / "main.rs")
    shutil.copy2(HERE / "Cargo.lock", harness / "Cargo.lock")
    manifest = (HERE / "Cargo.toml").read_text(encoding="utf-8")
    old = 'arcweight = { path = ".."'
    if manifest.count(old) != 1:
        raise SystemExit("bench-compare/Cargo.toml no longer names arcweight by `path = \"..\"`")
    (harness / "Cargo.toml").write_text(manifest.replace(old, f'arcweight = {{ path = "{source.as_posix()}"'), encoding="utf-8")
    env = dict(os.environ, CARGO_TARGET_DIR=str(work / "target"))
    run = subprocess.run(
        ["cargo", "build", "--release"], cwd=harness, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    print(run.stdout, flush=True)
    if run.returncode != 0:
        # the harness is this commit's; the library is the given commit's, so a compile
        # error is a change in the public API the harness calls
        plain = ANSI.sub("", run.stdout)
        errors = sorted({line.strip() for line in plain.splitlines() if line.startswith("error[")})
        raise SystemExit(
            f"the harness does not compile against the ArcWeight at {args.arcweight_src}: "
            "the public API it calls differs there:\n  " + "\n  ".join(errors or ["(no error[...] line; see the log above)"])
        )
    binary = work / "target" / "release" / ("arcweight-bench-compare" + (".exe" if os.name == "nt" else ""))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(binary, args.out)
    return 0


def main() -> int:
    if __doc__ is None:
        raise SystemExit("compare.py needs its docstring (run without -OO)")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("compare", help="interleaved timing of several workers")
    p.add_argument("--worker", action="append", required=True, help="NAME=COMMAND")
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--tasks", nargs="*", help="only the tasks whose names start with one of these")
    p.add_argument("--meta", action="append", default=[], help="KEY=VALUE recorded with the results")
    p.add_argument("--title", default="Comparison")
    p.add_argument("--out", required=True)
    p.set_defaults(run=compare)
    p = sub.add_parser("crossover", help="the parallel crossover")
    p.add_argument("--binary", required=True)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--out", required=True)
    p.set_defaults(run=crossover)
    p = sub.add_parser("build", help="build the harness against another ArcWeight source")
    p.add_argument("--arcweight-src", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(run=build)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
