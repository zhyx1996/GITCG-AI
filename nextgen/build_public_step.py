"""Build the optional native projection with the current Python and torch headers."""
from pathlib import Path
import sys
from setuptools import setup, Extension
import torch

setup(name="public-step", packages=["nextgen"], ext_modules=[Extension(
    "nextgen._public_step", ["nextgen/_public_step.cpp"],
    include_dirs=[str(Path(torch.__file__).parent / "include")],
    extra_compile_args=["/std:c++17", "/utf-8"] if sys.platform == "win32" else ["-std=c++17"],
)])
