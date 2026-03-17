"""Core data types for setae.

All simulation state is stored in NamedTuples, which are JAX-compatible
pytrees.  Pure functions operate on these types.

Units: SI throughout (meters, newtons, pascals, joules).
"""

from typing import NamedTuple

import jax.numpy as jnp


class Material(NamedTuple):
    """Elastic material properties.

    Args:
        E: Young's modulus (Pa).
        nu: Poisson's ratio (dimensionless, 0-0.5).
        gamma: Surface energy (J/m^2).  Work of adhesion between this
            material and itself.  For cross-material adhesion, use
            the geometric mean: gamma_12 = sqrt(gamma_1 * gamma_2).
    """
    E: float
    nu: float
    gamma: float


class Contact(NamedTuple):
    """Result of a single-asperity contact calculation.

    Args:
        a: Contact radius (m).
        F: Applied normal force (N).  Negative = adhesion (pull-off).
        delta: Indentation depth (m).
        U_elastic: Elastic strain energy (J).
        U_surface: Surface energy released by contact (J).
        pull_off_force: Critical pull-off force (N).  Always negative.
        a_pulloff: Contact radius at pull-off (m).
    """
    a: jnp.ndarray       # contact radius
    F: jnp.ndarray       # applied force
    delta: jnp.ndarray   # indentation
    U_elastic: jnp.ndarray
    U_surface: jnp.ndarray
    pull_off_force: jnp.ndarray
    a_pulloff: jnp.ndarray


class BeamState(NamedTuple):
    """State of a cantilever beam (single seta or spatula).

    Args:
        x: Positions along beam axis (m), shape (N,).
        w: Transverse deflections (m), shape (N,).
        theta: Rotation angles (rad), shape (N,).
        moment: Bending moments (N*m), shape (N,).
        shear: Shear forces (N), shape (N,).
    """
    x: jnp.ndarray
    w: jnp.ndarray
    theta: jnp.ndarray
    moment: jnp.ndarray
    shear: jnp.ndarray


class HierarchicalLevel(NamedTuple):
    """One level of a hierarchical structure.

    Args:
        count: Number of elements at this level.
        length: Element length (m).
        radius: Element tip radius (m).
        angle: Tilt angle from surface normal (rad).
        E: Young's modulus (Pa).
        gamma: Surface energy (J/m^2).
    """
    count: int
    length: float
    radius: float
    angle: float
    E: float
    gamma: float


class HierarchicalPad(NamedTuple):
    """Complete hierarchical adhesive pad (e.g., gecko toe pad).

    Args:
        levels: Tuple of HierarchicalLevel from coarsest to finest.
        total_area: Macroscopic pad area (m^2).
        body_mass: Body mass supported (kg).
    """
    levels: tuple
    total_area: float
    body_mass: float
