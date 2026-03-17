"""Contact mechanics: JKR, DMT, and Hertz models.

These are the fundamental building blocks for all adhesion calculations.
Each function is pure JAX and fully differentiable via jax.grad.

The three models differ in how they treat adhesion:
    - **Hertz**: No adhesion (elastic contact only).
    - **DMT** (Derjaguin-Muller-Toporov, 1975): Adhesion acts outside the
      contact zone.  Good for stiff materials, small tips.
    - **JKR** (Johnson-Kendall-Roberts, 1971): Adhesion acts inside the
      contact zone.  Good for soft materials, large tips (biological).

The Tabor parameter mu_T = (R W^2 / E*^2 z_0^3)^{1/3} determines which
model applies: mu_T < 0.1 -> DMT, mu_T > 5 -> JKR, between -> Maugis.

For biological adhesion (gecko setae, insect pads), JKR is almost always
appropriate because the materials are soft (E ~ 1-10 GPa keratin) and
the adhesion is strong relative to stiffness.

References:
    Johnson, Kendall & Roberts (1971). Proc. R. Soc. Lond. A 324.
    Derjaguin, Muller & Toporov (1975). J. Colloid Interface Sci.
    Maugis (1992). J. Colloid Interface Sci. 150.
"""

import jax.numpy as jnp

from setae._types import Contact, Material
from setae._utils import effective_modulus, effective_radius, safe_sqrt, work_of_adhesion


# ---------------------------------------------------------------------------
# Hertz contact (no adhesion)
# ---------------------------------------------------------------------------

def hertz_contact(
    mat1: Material,
    mat2: Material,
    R: float,
    F: float,
) -> Contact:
    """Hertzian contact between a sphere and a flat surface.

    No adhesion.  The contact radius is:
        a = (3FR* / 4E*)^{1/3}

    Args:
        mat1: Sphere material.
        mat2: Substrate material.
        R: Sphere radius (m).
        F: Applied normal force (N).  Must be >= 0.

    Returns:
        Contact result.
    """
    E_star = effective_modulus(mat1.E, mat1.nu, mat2.E, mat2.nu)
    R_star = R  # sphere on flat

    F = jnp.maximum(F, 0.0)

    a = jnp.cbrt(3.0 * F * R_star / (4.0 * E_star))
    delta = a**2 / R_star
    U_elastic = (2.0 / 5.0) * F * delta

    return Contact(
        a=a,
        F=jnp.asarray(F),
        delta=delta,
        U_elastic=U_elastic,
        U_surface=jnp.zeros_like(a),
        pull_off_force=jnp.zeros_like(a),
        a_pulloff=jnp.zeros_like(a),
    )


# ---------------------------------------------------------------------------
# JKR contact (adhesion inside contact zone)
# ---------------------------------------------------------------------------

def jkr_contact(
    mat1: Material,
    mat2: Material,
    R: float,
    F: float = 0.0,
) -> Contact:
    """JKR adhesive contact between a sphere and a flat surface.

    The JKR model gives the contact radius as:

        a^3 = (R*/E*) * [F + 3*pi*W*R* + sqrt(6*pi*W*R*F + (3*pi*W*R*)^2)]

    where W = 2*sqrt(gamma1*gamma2) is the work of adhesion.

    The pull-off force is:
        F_pulloff = -(3/2) * pi * W * R*

    Args:
        mat1: Sphere material.
        mat2: Substrate material.
        R: Sphere radius (m).
        F: Applied normal force (N).  Can be negative (tensile) down
            to pull_off_force.

    Returns:
        Contact result with adhesion.
    """
    E_star = effective_modulus(mat1.E, mat1.nu, mat2.E, mat2.nu)
    R_star = jnp.asarray(R, dtype=jnp.float64)
    F = jnp.asarray(F, dtype=jnp.float64)
    W = work_of_adhesion(mat1.gamma, mat2.gamma)

    # Pull-off force (always negative)
    F_pulloff = -1.5 * jnp.pi * W * R_star

    # Contact radius from JKR equation
    term1 = 3.0 * jnp.pi * W * R_star
    inner = safe_sqrt(6.0 * jnp.pi * W * R_star * jnp.maximum(F - F_pulloff, 0.0)
                      + term1**2)
    a_cubed = (R_star / E_star) * (F + term1 + inner)
    a = jnp.cbrt(jnp.maximum(a_cubed, 0.0))

    # Contact radius at pull-off
    a_pulloff = jnp.cbrt(6.0 * jnp.pi * W * R_star**2 / E_star) * (0.25)**( 1.0/3.0)

    # Indentation depth
    delta = a**2 / R_star - safe_sqrt(2.0 * jnp.pi * W * a / E_star)

    # Energies
    U_elastic = (2.0 / 5.0) * a**5 * E_star / R_star**2
    U_surface = -jnp.pi * a**2 * W

    return Contact(
        a=a,
        F=F,
        delta=delta,
        U_elastic=U_elastic,
        U_surface=U_surface,
        pull_off_force=F_pulloff,
        a_pulloff=a_pulloff,
    )


# ---------------------------------------------------------------------------
# DMT contact (adhesion outside contact zone)
# ---------------------------------------------------------------------------

def dmt_contact(
    mat1: Material,
    mat2: Material,
    R: float,
    F: float = 0.0,
) -> Contact:
    """DMT adhesive contact between a sphere and a flat surface.

    The DMT model modifies Hertz contact by adding an adhesive force
    outside the contact zone:

        a^3 = R* / E* * (F + 2*pi*W*R*)

    The pull-off force is:
        F_pulloff = -2 * pi * W * R*

    Appropriate for stiff materials with weak adhesion (Tabor mu < 0.1).

    Args:
        mat1: Sphere material.
        mat2: Substrate material.
        R: Sphere radius (m).
        F: Applied normal force (N).

    Returns:
        Contact result.
    """
    E_star = effective_modulus(mat1.E, mat1.nu, mat2.E, mat2.nu)
    R_star = jnp.asarray(R, dtype=jnp.float64)
    F = jnp.asarray(F, dtype=jnp.float64)
    W = work_of_adhesion(mat1.gamma, mat2.gamma)

    F_pulloff = -2.0 * jnp.pi * W * R_star

    # Effective load includes adhesion
    F_eff = jnp.maximum(F - F_pulloff, 0.0)

    a = jnp.cbrt(3.0 * R_star * F_eff / (4.0 * E_star))
    delta = a**2 / R_star
    U_elastic = (2.0 / 5.0) * F_eff * delta
    U_surface = -2.0 * jnp.pi * a**2 * W

    return Contact(
        a=a,
        F=F,
        delta=delta,
        U_elastic=U_elastic,
        U_surface=U_surface,
        pull_off_force=F_pulloff,
        a_pulloff=jnp.zeros_like(a),
    )


# ---------------------------------------------------------------------------
# Tabor parameter (model selection)
# ---------------------------------------------------------------------------

def tabor_parameter(
    mat1: Material,
    mat2: Material,
    R: float,
    z0: float = 0.4e-9,
) -> jnp.ndarray:
    """Tabor parameter for model selection.

    mu_T = (R W^2 / E*^2 z_0^3)^{1/3}

    mu_T < 0.1  -> DMT
    mu_T > 5    -> JKR
    0.1-5       -> Maugis (intermediate)

    Args:
        mat1, mat2: Contacting materials.
        R: Sphere radius (m).
        z0: Equilibrium separation (m).  Default 0.4 nm (typical atomic).

    Returns:
        Tabor parameter (dimensionless).
    """
    E_star = effective_modulus(mat1.E, mat1.nu, mat2.E, mat2.nu)
    W = work_of_adhesion(mat1.gamma, mat2.gamma)
    return jnp.cbrt(R * W**2 / (E_star**2 * z0**3))


# ---------------------------------------------------------------------------
# Kendall peel model
# ---------------------------------------------------------------------------

def kendall_peel_force(
    width: float,
    gamma: float,
    E: float,
    t: float,
    theta: float,
) -> jnp.ndarray:
    """Kendall peel force for a thin elastic tape.

    F/w = [sqrt(Delta^2 + 2*Delta) - Delta + 1] / (1 - cos(theta) + Delta)

    where Delta = E*t*gamma*(1-cos(theta)) / (E*t) (simplified for
    the inextensible limit, which gives):

    F = w * gamma / (1 - cos(theta))

    For the extensible case (Kendall 1975):
    F/w = sqrt(2*gamma*E*t + (gamma/(1-cos(theta)))^2) - gamma/(1-cos(theta)) + gamma

    Simplified here to the common inextensible form.

    Args:
        width: Tape width (m).
        gamma: Adhesion energy per unit area (J/m^2).
        E: Tape modulus (Pa).  Used only for extensible correction.
        t: Tape thickness (m).
        theta: Peel angle (rad).

    Returns:
        Peel force (N).
    """
    theta = jnp.asarray(theta, dtype=jnp.float64)
    cos_theta = jnp.cos(theta)
    one_minus_cos = jnp.maximum(1.0 - cos_theta, 1e-10)

    # Extensible Kendall model
    Delta = gamma / (E * t * one_minus_cos)
    F_per_w = E * t * (safe_sqrt(Delta**2 + 2.0 * Delta) - Delta + Delta)
    # Simplification: for thin bio films, inextensible limit dominates
    F_inextensible = gamma / one_minus_cos

    return width * F_inextensible
