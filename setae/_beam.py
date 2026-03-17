"""Euler-Bernoulli beam mechanics for biological hairs and setae.

Gecko setae are cantilever beams: ~110 um long, ~5 um diameter,
anchored at one end and contacting the surface at the other.
Their bending stiffness determines how well they conform to rough
surfaces and how load is distributed across the pad.

This module provides:
- Cantilever deflection under point load and distributed load
- Second moment of area for circular and elliptical cross-sections
- Effective compliance of arrays of beams

All functions are pure JAX and differentiable.

References:
    Autumn et al. (2006). J. Exp. Biol. 209.
    Persson (2003). J. Chem. Phys. 118.
"""

import jax.numpy as jnp

from setae._types import BeamState


def second_moment_circular(radius: float) -> jnp.ndarray:
    """Second moment of area for a solid circular cross-section.

    I = pi * r^4 / 4

    Args:
        radius: Beam radius (m).

    Returns:
        Second moment of area I (m^4).
    """
    return jnp.pi * radius**4 / 4.0


def second_moment_elliptical(a: float, b: float) -> jnp.ndarray:
    """Second moment of area for an elliptical cross-section.

    I = pi * a * b^3 / 4  (bending about the major axis)

    Args:
        a: Semi-major axis (m).
        b: Semi-minor axis (m).

    Returns:
        Second moment of area I (m^4).
    """
    return jnp.pi * a * b**3 / 4.0


def cantilever_point_load(
    E: float,
    I: float,
    L: float,
    F: float,
    n_points: int = 50,
) -> BeamState:
    """Deflection of a cantilever beam under a point load at the tip.

    Euler-Bernoulli solution:
        w(x) = F/(6EI) * (3Lx^2 - x^3)
        theta(x) = F/(2EI) * (2Lx - x^2)
        M(x) = F * (L - x)
        V(x) = F  (constant)

    Args:
        E: Young's modulus (Pa).
        I: Second moment of area (m^4).
        L: Beam length (m).
        F: Point load at tip (N).  Positive = downward.
        n_points: Number of points along beam.

    Returns:
        BeamState with deflection, angle, moment, shear along beam.
    """
    x = jnp.linspace(0.0, L, n_points)
    EI = E * I

    w = F / (6.0 * EI) * (3.0 * L * x**2 - x**3)
    theta = F / (2.0 * EI) * (2.0 * L * x - x**2)
    moment = F * (L - x)
    shear = jnp.full_like(x, F)

    return BeamState(x=x, w=w, theta=theta, moment=moment, shear=shear)


def cantilever_tip_deflection(
    E: float,
    I: float,
    L: float,
    F: float,
) -> jnp.ndarray:
    """Maximum deflection of a cantilever under tip point load.

    w_max = F * L^3 / (3 * E * I)

    Args:
        E: Young's modulus (Pa).
        I: Second moment of area (m^4).
        L: Beam length (m).
        F: Point load at tip (N).

    Returns:
        Tip deflection (m).
    """
    return F * L**3 / (3.0 * E * I)


def cantilever_stiffness(
    E: float,
    I: float,
    L: float,
) -> jnp.ndarray:
    """Lateral stiffness of a cantilever beam.

    k = 3 * E * I / L^3

    Args:
        E: Young's modulus (Pa).
        I: Second moment of area (m^4).
        L: Beam length (m).

    Returns:
        Stiffness k (N/m).
    """
    return 3.0 * E * I / L**3


def array_compliance(
    n_beams: int,
    E: float,
    I: float,
    L: float,
) -> jnp.ndarray:
    """Effective compliance of an array of identical cantilever beams.

    Beams in parallel: k_total = n * k_single
    Compliance = 1 / k_total

    Args:
        n_beams: Number of parallel beams.
        E: Young's modulus (Pa).
        I: Second moment of area (m^4).
        L: Beam length (m).

    Returns:
        Compliance (m/N).
    """
    k_single = cantilever_stiffness(E, I, L)
    return 1.0 / (n_beams * k_single)
