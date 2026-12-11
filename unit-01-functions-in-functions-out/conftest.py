"""Test setup for Unit 1.

Turns on 64-bit floats, since JAX defaults to 32-bit and the analytic checks
need the precision, and puts `exercises/` on the import path.
"""

import pathlib
import sys

import jax

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(pathlib.Path(__file__).parent / "exercises"))
