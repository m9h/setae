"""Test configuration for setae.

Enables float64 for JAX -- contact mechanics involves nanoscale
quantities (nN forces, nm radii) that lose precision in float32.
"""

import jax

jax.config.update("jax_enable_x64", True)
