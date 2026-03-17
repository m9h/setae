"""Hierarchical structure assembly and scaling.

Biological adhesive systems achieve their remarkable performance through
**hierarchical structure**: the gecko pad has lamellae -> setae -> spatulae,
each level multiplying contact density and reducing individual element size.

This module provides:
- Hierarchical adhesion force calculation (composing JKR across levels)
- Contact splitting advantage (Arzt et al. 2003)
- Effective stiffness of hierarchical beam arrays
- Safety factor calculation (adhesion / body weight)

The key insight from Arzt et al. (2003): splitting one contact of radius R
into n smaller contacts of radius R/sqrt(n) increases pull-off force by
sqrt(n).  This is why heavier animals (geckos > spiders > insects) have
finer terminal contact elements.

References:
    Arzt et al. (2003). PNAS 100.  Contact splitting.
    Gao et al. (2005). Mech. Mater. 37.  Shape insensitive adhesion.
    Autumn et al. (2006). J. Exp. Biol. 209.  Gecko adhesion measurements.
"""

import jax.numpy as jnp

from setae._types import HierarchicalLevel, HierarchicalPad, Material
from setae._contact import jkr_contact
from setae._beam import second_moment_circular, cantilever_stiffness


def contact_splitting_advantage(n_contacts: int) -> jnp.ndarray:
    """Adhesion enhancement from contact splitting (Arzt et al. 2003).

    Splitting one contact into n equal sub-contacts increases total
    pull-off force by a factor of sqrt(n), because pull-off force
    scales as R (JKR) while area scales as R^2.

    Args:
        n_contacts: Number of sub-contacts.

    Returns:
        Adhesion enhancement factor (dimensionless).
    """
    return jnp.sqrt(jnp.asarray(n_contacts, dtype=jnp.float64))


def single_level_adhesion(
    level: HierarchicalLevel,
    substrate: Material,
) -> jnp.ndarray:
    """Total pull-off force from one hierarchical level.

    Each element contributes one JKR contact at its tip.
    Total force = n * |F_pulloff_single| * cos(angle).

    Args:
        level: Hierarchical level specification.
        substrate: Substrate material properties.

    Returns:
        Total adhesion force from this level (N).
    """
    tip_material = Material(E=level.E, nu=0.3, gamma=level.gamma)
    contact = jkr_contact(tip_material, substrate, R=level.radius)

    # Project adhesion force along surface normal
    cos_angle = jnp.cos(jnp.asarray(level.angle, dtype=jnp.float64))

    return level.count * jnp.abs(contact.pull_off_force) * cos_angle


def hierarchical_adhesion(
    pad: HierarchicalPad,
    substrate: Material,
) -> jnp.ndarray:
    """Total adhesion force from a hierarchical pad.

    The finest level (last in levels tuple) makes direct contact.
    Its total count = product of counts at all levels.
    Adhesion = n_total * |F_pulloff_single_finest|.

    Args:
        pad: Complete hierarchical pad specification.
        substrate: Substrate material.

    Returns:
        Total adhesion force (N).
    """
    finest = pad.levels[-1]

    # Total number of finest-level contacts
    n_total = 1
    for level in pad.levels:
        n_total *= level.count

    tip_material = Material(E=finest.E, nu=0.3, gamma=finest.gamma)
    contact = jkr_contact(tip_material, substrate, R=finest.radius)

    return n_total * jnp.abs(contact.pull_off_force)


def safety_factor(
    pad: HierarchicalPad,
    substrate: Material,
    g: float = 9.81,
) -> jnp.ndarray:
    """Safety factor = adhesion force / body weight.

    Geckos typically achieve safety factors of 8-15, meaning they
    can support 8-15 times their body weight from a single toe pad.

    Args:
        pad: Complete hierarchical pad specification.
        substrate: Substrate material.
        g: Gravitational acceleration (m/s^2).

    Returns:
        Safety factor (dimensionless).
    """
    F_adhesion = hierarchical_adhesion(pad, substrate)
    weight = pad.body_mass * g
    return F_adhesion / weight


def effective_stiffness(level: HierarchicalLevel) -> jnp.ndarray:
    """Effective lateral stiffness of a level of parallel cantilever beams.

    Models each element as a circular-cross-section cantilever.

    Args:
        level: Hierarchical level specification.

    Returns:
        Effective stiffness (N/m).
    """
    I = second_moment_circular(level.radius)
    k_single = cantilever_stiffness(level.E, I, level.length)
    return level.count * k_single
