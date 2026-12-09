"""Prints the names of the library's examples that build with the given features.

An example whose `required-features` are not all enabled is skipped by `cargo build
--examples` and refused by `cargo run --example`; `just examples` and the CI `test` job run
the examples this script names, so an example behind a feature (`gpu_report`) is run only
by the job that enables the feature.

    cargo metadata --no-deps --format-version 1 | python ci/examples.py [FEATURE ...]

With no features, the default features of the package are the enabled set.
"""

import io
import json
import sys


def main() -> None:
    # one name per line, `\n` on every platform, for a shell loop to split
    if not isinstance(sys.stdout, io.TextIOWrapper):
        raise SystemExit("standard output is not a text stream")
    sys.stdout.reconfigure(newline="\n")
    metadata = json.load(sys.stdin)
    (package,) = [p for p in metadata["packages"] if p["name"] == "arcweight"]
    enabled = set(sys.argv[1:]) or set(package["features"].get("default", []))
    examples = [t for t in package["targets"] if "example" in t["kind"]]
    if not examples:
        raise SystemExit("the arcweight package has no examples")
    for target in sorted(examples, key=lambda t: t["name"]):
        if set(target.get("required-features", [])) <= enabled:
            print(target["name"])


if __name__ == "__main__":
    main()
