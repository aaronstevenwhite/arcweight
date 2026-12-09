"""
ArcWeight: A high-performance Python library for weighted finite-state transducers.

This package provides Python bindings to the ArcWeight Rust library,
enabling efficient construction, manipulation, and optimization of
weighted finite-state transducers (WFSTs).
"""

from . import _arcweight
from ._arcweight import *

# Create aliases for cleaner API (remove Py prefix)
VectorFst = PyVectorFst
ConstFst = PyConstFst
FailureFst = PyFailureFst
Arc = PyArc
SymbolTable = PySymbolTable
FstPath = PyFstPath
TropicalWeight = PyTropicalWeight
BooleanWeight = PyBooleanWeight
LogWeight = PyLogWeight
ProbabilityWeight = PyProbabilityWeight
RealWeight = PyRealWeight
IntegerWeight = PyIntegerWeight
StringWeight = PyStringWeight
MinWeight = PyMinWeight
MaxWeight = PyMaxWeight
FstProperties = PyFstProperties
DrawingConfig = PyDrawingConfig
FarReader = PyFarReader
FarWriter = PyFarWriter

# Create aliases for functions (remove _py suffix)
draw_fst_default = draw_fst_default_py
draw_fst = draw_fst_py
create_far = create_far_py
open_far = open_far_py
read_text = read_text_py
write_text = write_text_py
read_openfst = read_openfst_py
write_openfst = write_openfst_py

__version__ = _arcweight.__version__
