"""Numerical utilities for setae.

Safe math functions that handle edge cases (zero division, negative
sqrt arguments) gracefully under jax.grad.
"""

import jax.numpy as jnp


def safe_sqrt(x: jnp.ndarray, eps: float = 1e-30) -> jnp.ndarray:
    """sqrt(max(x, eps)) -- safe under jax.grad at x=0."""
    return jnp.sqrt(jnp.maximum(x, eps))


def safe_log(x: jnp.ndarray, eps: float = 1e-30) -> jnp.ndarray:
    """log(max(x, eps)) -- safe under jax.grad at x=0."""
    return jnp.log(jnp.maximum(x, eps))


def safe_divide(a: jnp.ndarray, b: jnp.ndarray,
                eps: float = 1e-30) -> jnp.ndarray:
    """a / max(|b|, eps) * sign(b) -- safe division."""
    return a / jnp.where(jnp.abs(b) > eps, b, eps * jnp.sign(b + eps))


def effective_modulus(E1: float, nu1: float,
                     E2: float, nu2: float) -> jnp.ndarray:
    """Combined elastic modulus for two contacting bodies.

    E* = [(1 - nu1^2)/E1 + (1 - nu2^2)/E2]^{-1}

    This is the standard "reduced modulus" used in Hertz, JKR, and DMT
    contact theories.

    Args:
        E1, nu1: Young's modulus and Poisson's ratio of body 1.
        E2, nu2: Young's modulus and Poisson's ratio of body 2.

    Returns:
        Effective modulus E* (Pa).
    """
    return 1.0 / ((1.0 - nu1**2) / E1 + (1.0 - nu2**2) / E2)


def effective_radius(R1: float, R2: float) -> jnp.ndarray:
    """Combined radius for two contacting spheres.

    R* = (1/R1 + 1/R2)^{-1}

    For sphere-on-flat, set R2 = inf (or use R1 directly).

    Args:
        R1: Radius of sphere 1 (m).
        R2: Radius of sphere 2 (m).  Use jnp.inf for a flat surface.

    Returns:
        Effective radius R* (m).
    """
    return 1.0 / (1.0 / R1 + 1.0 / R2)


def work_of_adhesion(gamma1: float, gamma2: float) -> jnp.ndarray:
    """Work of adhesion between two materials.

    W = 2 * sqrt(gamma1 * gamma2)

    Uses the geometric mean combining rule (Berthelot hypothesis).

    Args:
        gamma1: Surface energy of material 1 (J/m^2).
        gamma2: Surface energy of material 2 (J/m^2).

    Returns:
        Work of adhesion W (J/m^2).
    """
    return 2.0 * safe_sqrt(gamma1 * gamma2)
