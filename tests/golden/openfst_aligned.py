"""Writes aligned OpenFst files with pynini for the format tests.

OpenFst aligns a `const` file's sections to 16-byte boundaries of the
stream when its global flag `--fst_align` is set (the file is then of
version 1). pywrapfst has no option for it, so this script sets the flag
`FST_FLAGS_fst_align` in the OpenFst library pynini loads, through ctypes.
For every vector file `case_N.fst` that `openfst_files.py` wrote:

- `aligned_N.fst`: the machine converted to `const`, written aligned;
- `alignedvec_N.fst`: the vector machine written with the flag set (OpenFst
  marks the header aligned and writes the same layout).

Then, per arc type, one `sttable` and one `stlist` archive of the aligned
`const` machines, `far_<arc type>_<far type>_aligned.far`, whose entries are
aligned in the position of the archive. Run with the pynini virtual
environment:

    python tests/golden/openfst_aligned.py tests/golden/openfst

The flag is set in the OpenFst library the process loaded with pywrapfst,
found among the process's loaded images, so the script works with every
pynini build: the PyPI wheels for Linux (`pynini.libs/libfst-<hash>.so.N`)
and conda-forge on Linux and macOS (`<prefix>/lib/libfst.so.N`,
`<prefix>/lib/libfst.N.dylib`).
"""

import ctypes
import ctypes.util
import os
import re
import subprocess
import sys

import pywrapfst

# the core OpenFst library: libfst-<hash>.so.N (auditwheel), libfst.so.N,
# libfst.N.dylib or libfst.dylib, and not libfstfar, libfstscript and the rest
LIBFST = re.compile(r"^libfst(-[0-9a-f]+)?(\.\d+)*\.(so|dylib)(\.\d+)*$")


def loaded_images():
    """Returns the paths of the shared libraries loaded in this process.

    Returns
    -------
    list of str
        One path per loaded image, read from ``/proc/self/maps`` on Linux and
        from dyld's image list on macOS.

    Raises
    ------
    RuntimeError
        On a platform that is neither Linux nor macOS.
    """
    if sys.platform.startswith("linux"):
        with open("/proc/self/maps", encoding="utf-8") as maps:
            return sorted({line.split()[-1] for line in maps if "/" in line})

    if sys.platform == "darwin":
        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        libc._dyld_image_count.restype = ctypes.c_uint32
        libc._dyld_get_image_name.restype = ctypes.c_char_p
        libc._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        return [libc._dyld_get_image_name(i).decode() for i in range(libc._dyld_image_count())]

    raise RuntimeError(f"no way to list the loaded libraries on {sys.platform}")


def openfst_library():
    """Returns the OpenFst library that pywrapfst loaded.

    Returns
    -------
    ctypes.CDLL
        A handle on the loaded image (opening a loaded path returns it).

    Raises
    ------
    RuntimeError
        If no loaded image is the core OpenFst library or none exports the flag.
    """
    candidates = [p for p in loaded_images() if LIBFST.match(os.path.basename(p))]
    for path in candidates:
        lib = ctypes.CDLL(path)
        if hasattr(lib, "FST_FLAGS_fst_align"):
            return lib

    raise RuntimeError(f"no loaded OpenFst library exports FST_FLAGS_fst_align (candidates: {candidates})")


def set_align(on):
    ctypes.c_bool.in_dll(openfst_library(), "FST_FLAGS_fst_align").value = on


def one(src, out, name):
    set_align(True)
    f = pywrapfst.Fst.read(src)
    f.write(f"{out}/{name.replace('case_', 'alignedvec_')}")
    c = pywrapfst.convert(f, "const")
    assert c.fst_type() == "const", c.fst_type()
    c.write(f"{out}/{name.replace('case_', 'aligned_')}")


def archives(out):
    set_align(True)
    names = sorted(n[:-4] for n in os.listdir(out) if n.startswith("aligned_") and n.endswith(".fst"))
    by_type = {}
    for name in names:
        f = pywrapfst.Fst.read(f"{out}/{name}.fst")
        by_type.setdefault(f.arc_type(), []).append((name.replace("aligned_", "case_"), f))
    for arc_type, entries in sorted(by_type.items()):
        for far_type in ("sttable", "stlist"):
            path = f"{out}/far_{arc_type}_{far_type}_aligned.far"
            w = pywrapfst.FarWriter.create(path, arc_type=arc_type, far_type=far_type)
            for key, f in entries:
                w[key] = f
            del w


def main(out):
    # pywrapfst 2.1.6 crashes converting a machine without a start state, so
    # each conversion runs in its own process and those machines are skipped.
    for name in sorted(os.listdir(out)):
        if name.startswith("case_") and name.endswith(".fst"):
            r = subprocess.run([sys.executable, __file__, "--one", f"{out}/{name}", out, name])
            if r.returncode != 0:
                print(f"skipped {name}: conversion failed ({r.returncode})", file=sys.stderr)
                for prefix in ("aligned_", "alignedvec_"):
                    p = f"{out}/{name.replace('case_', prefix)}"
                    if os.path.exists(p):
                        os.remove(p)
    subprocess.run([sys.executable, __file__, "--archives", out], check=True)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        one(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "--archives":
        archives(sys.argv[2])
    else:
        main(sys.argv[1])
