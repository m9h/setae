"""Gecko adhesion model.

The tokay gecko (Gekko gecko) is the canonical example of hierarchical
dry adhesion.  Its toe pad has three structural levels:

    Lamellae -> Setae -> Spatulae

    - ~20 lamellae per toe, ~14 toes per gecko
    - ~14,000 setae per mm^2 of pad area
    - ~100-1000 spatulae per seta
    - Spatula tip radius ~ 100-250 nm

Total system can support ~20 N (a 40g gecko sticks with a safety factor
of ~50 using all four feet, ~8-15 per single toe).

The adhesion mechanism is van der Waals forces at the spatula tips,
amplified by hierarchical contact splitting (Arzt et al. 2003) and
enabled by the compliance of the seta array, which allows conformity
to rough surfaces.

Key numbers (Autumn et al. 2000, 2002, 2006):
    - Single seta pull-off: ~40 uN (at optimal angle ~30 deg)
    - Single spatula pull-off: ~10 nN
    - Full toe pad: ~8-15 N
    - Pad area per toe: ~110 mm^2 (two front toes combined)

References:
    Autumn et al. (2000). Nature 405.
    Autumn et al. (2002). PNAS 99.
    Autumn et al. (2006). J. Exp. Biol. 209.
    Arzt et al. (2003). PNAS 100.
    Gao et al. (2005). Mech. Mater. 37.
"""

import jax.numpy as jnp

from setae._types import HierarchicalLevel, HierarchicalPad, Material
from setae._contact import jkr_contact, tabor_parameter
from setae._hierarchical import hierarchical_adhesion, safety_factor
from setae._materials import beta_keratin, glass


def gecko_spatula(
    radius: float = 200e-9,
    length: float = 2e-6,
    angle: float = 0.0,
) -> HierarchicalLevel:
    """Single gecko spatula (finest level).

    Args:
        radius: Spatula tip radius (m).  Default 200 nm.
        length: Spatula length (m).  Default 2 um.
        angle: Tilt from surface normal (rad).

    Returns:
        HierarchicalLevel for spatulae.
    """
    mat = beta_keratin()
    return HierarchicalLevel(
        count=500,  # spatulae per seta
        length=length,
        radius=radius,
        angle=angle,
        E=mat.E,
        gamma=mat.gamma,
    )


def gecko_seta(
    radius: float = 2.5e-6,
    length: float = 110e-6,
    angle: float = 0.52,  # ~30 degrees
) -> HierarchicalLevel:
    """Single gecko seta.

    Args:
        radius: Seta shaft radius (m).  Default 2.5 um.
        length: Seta length (m).  Default 110 um.
        angle: Tilt angle from surface normal (rad).  Default ~30 deg.

    Returns:
        HierarchicalLevel for setae.
    """
    mat = beta_keratin()
    return HierarchicalLevel(
        count=14_000,  # setae per mm^2 (multiplied by pad area later)
        length=length,
        radius=radius,
        angle=angle,
        E=mat.E,
        gamma=mat.gamma,
    )


def gecko_pad(
    n_setae: int = 500_000,
    spatulae_per_seta: int = 500,
    seta_length: float = 110e-6,
    seta_radius: float = 2.5e-6,
    spatula_radius: float = 200e-9,
    seta_angle: float = 0.52,
    pad_area: float = 110e-6,  # m^2 (110 mm^2)
    body_mass: float = 0.040,  # kg (40g tokay gecko)
) -> HierarchicalPad:
    """Complete gecko toe pad model.

    Default parameters match the tokay gecko (Gekko gecko).

    Args:
        n_setae: Total number of setae on pad.
        spatulae_per_seta: Number of spatulae per seta.
        seta_length: Seta shaft length (m).
        seta_radius: Seta shaft radius (m).
        spatula_radius: Spatula tip radius (m).
        seta_angle: Seta tilt from normal (rad).
        pad_area: Total pad area (m^2).
        body_mass: Animal body mass (kg).

    Returns:
        HierarchicalPad with two levels (setae, spatulae).
    """
    mat = beta_keratin()

    setae_level = HierarchicalLevel(
        count=n_setae,
        length=seta_length,
        radius=seta_radius,
        angle=seta_angle,
        E=mat.E,
        gamma=mat.gamma,
    )

    spatulae_level = HierarchicalLevel(
        count=spatulae_per_seta,
        length=2e-6,
        radius=spatula_radius,
        angle=0.0,
        E=mat.E,
        gamma=mat.gamma,
    )

    return HierarchicalPad(
        levels=(setae_level, spatulae_level),
        total_area=pad_area,
        body_mass=body_mass,
    )


def single_seta_adhesion(
    substrate: Material | None = None,
    spatula_radius: float = 200e-9,
    n_spatulae: int = 500,
) -> jnp.ndarray:
    """Adhesion force from a single seta (sum of spatula contacts).

    Args:
        substrate: Substrate material.  Default: glass.
        spatula_radius: Spatula tip radius (m).
        n_spatulae: Number of spatulae per seta.

    Returns:
        Pull-off force for one seta (N).
    """
    if substrate is None:
        substrate = glass()

    mat = beta_keratin()
    contact = jkr_contact(mat, substrate, R=spatula_radius)
    return n_spatulae * jnp.abs(contact.pull_off_force)


def gecko_adhesion_force(
    substrate: Material | None = None,
    **pad_kwargs,
) -> jnp.ndarray:
    """Total adhesion force for a gecko toe pad.

    Args:
        substrate: Substrate material.  Default: glass.
        **pad_kwargs: Passed to gecko_pad().

    Returns:
        Total adhesion force (N).
    """
    if substrate is None:
        substrate = glass()
    pad = gecko_pad(**pad_kwargs)
    return hierarchical_adhesion(pad, substrate)


def gecko_safety_factor(
    substrate: Material | None = None,
    **pad_kwargs,
) -> jnp.ndarray:
    """Safety factor for a gecko (adhesion / body weight).

    Typical values: 8-15 for a single toe pad, ~50 for all four feet.

    Args:
        substrate: Substrate material.  Default: glass.
        **pad_kwargs: Passed to gecko_pad().

    Returns:
        Safety factor (dimensionless).
    """
    if substrate is None:
        substrate = glass()
    pad = gecko_pad(**pad_kwargs)
    return safety_factor(pad, substrate)


def report(substrate: Material | None = None) -> dict:
    """Print a summary of gecko adhesion model predictions.

    Returns:
        Dict with key adhesion metrics.
    """
    if substrate is None:
        substrate = glass()

    mat = beta_keratin()

    # Single spatula
    spatula_contact = jkr_contact(mat, substrate, R=200e-9)

    # Single seta
    seta_force = single_seta_adhesion(substrate)

    # Full pad
    pad = gecko_pad()
    total = hierarchical_adhesion(pad, substrate)
    sf = safety_factor(pad, substrate)

    # Tabor parameter (should be >> 5 for JKR)
    mu_T = tabor_parameter(mat, substrate, R=200e-9)

    return dict(
        spatula_pulloff_nN=float(jnp.abs(spatula_contact.pull_off_force)) * 1e9,
        seta_pulloff_uN=float(seta_force) * 1e6,
        total_adhesion_N=float(total),
        safety_factor=float(sf),
        tabor_parameter=float(mu_T),
    )
