"""Material property database for biological and engineering surfaces.

Provides pre-built Material instances for commonly referenced materials
in the bio-adhesion literature.  All values from published measurements.

References:
    Autumn et al. (2006). J. Exp. Biol. 209.
    Peattie et al. (2007). J. R. Soc. Interface.
    Barthelat et al. (2007). J. Mech. Phys. Solids.
"""

from setae._types import Material


# ---------------------------------------------------------------------------
# Biological materials
# ---------------------------------------------------------------------------

def beta_keratin() -> Material:
    """Beta-keratin (gecko setae, bird feathers).

    E ~ 1-4 GPa, commonly 2 GPa for gecko setae.
    Surface energy ~ 25-40 mJ/m^2 (low, hydrophobic).
    """
    return Material(E=2.0e9, nu=0.3, gamma=0.030)


def chitin() -> Material:
    """Chitin (insect cuticle, arthropod exoskeleton).

    E ~ 1-20 GPa depending on hydration. 10 GPa typical for dry cuticle.
    Surface energy ~ 30-40 mJ/m^2.
    """
    return Material(E=10.0e9, nu=0.3, gamma=0.035)


def nacre_aragonite() -> Material:
    """Aragonite tablets in nacre (abalone shell).

    E ~ 70-100 GPa.
    Surface energy ~ 0.5-1.0 J/m^2 (including organic interlayer).
    """
    return Material(E=80.0e9, nu=0.2, gamma=0.8)


def nacre_organic() -> Material:
    """Organic interlayer in nacre.

    E ~ 1-10 GPa (viscoelastic, strain-rate dependent).
    Fracture energy ~ 1-5 J/m^2.
    """
    return Material(E=4.0e9, nu=0.4, gamma=2.0)


def spider_silk() -> Material:
    """Dragline spider silk (major ampullate).

    E ~ 10 GPa, but highly nonlinear.
    Surface energy estimated from attachment disc adhesion.
    """
    return Material(E=10.0e9, nu=0.3, gamma=0.050)


def soft_tissue() -> Material:
    """Generic soft biological tissue (tree frog toe pad, octopus sucker).

    E ~ 1-100 kPa.
    """
    return Material(E=50.0e3, nu=0.49, gamma=0.040)


# ---------------------------------------------------------------------------
# Engineering / substrate materials
# ---------------------------------------------------------------------------

def glass() -> Material:
    """Borosilicate glass (common substrate in adhesion experiments)."""
    return Material(E=70.0e9, nu=0.2, gamma=0.025)


def teflon() -> Material:
    """PTFE / Teflon (low surface energy)."""
    return Material(E=0.5e9, nu=0.46, gamma=0.018)


def steel() -> Material:
    """Stainless steel."""
    return Material(E=200.0e9, nu=0.3, gamma=0.040)


def pdms() -> Material:
    """PDMS elastomer (Sylgard 184, 10:1 ratio).

    E ~ 0.5-3 MPa depending on crosslink density.
    Common substrate for bio-inspired adhesive testing.
    """
    return Material(E=1.8e6, nu=0.49, gamma=0.022)
