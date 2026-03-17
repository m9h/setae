"""setae -- Bio-inspired surface mechanics in JAX.

Differentiable simulation of how organisms use micro/nanoscale surface
contacts -- gecko adhesion, wet adhesion, drag reduction, self-cleaning --
from first-principles contact mechanics to evolutionary design optimization.

Layer 0: Contact/surface primitives (JKR, DMT, Hertz, surface energy)
Layer 1: Structural mechanics (beams, shells, hyperelastic, hierarchical)
Layer 2: Fluid-surface interaction (capillary, wetting, drag)
Layer 3: Bio-system models (gecko, frog, octopus, shark, lotus, snake)
Layer 4: Optimization (differentiable design, evolutionary search)

Built on JAX. Fully differentiable via jax.grad.
"""

# Layer 0: Contact mechanics
from setae._contact import hertz_contact
from setae._contact import jkr_contact
from setae._contact import dmt_contact
from setae._contact import tabor_parameter
from setae._contact import kendall_peel_force

# Layer 0: Utilities
from setae._utils import effective_modulus
from setae._utils import effective_radius
from setae._utils import work_of_adhesion

# Layer 0: Types
from setae._types import Material
from setae._types import Contact
from setae._types import BeamState
from setae._types import HierarchicalLevel
from setae._types import HierarchicalPad

# Layer 1: Beam mechanics
from setae._beam import second_moment_circular
from setae._beam import second_moment_elliptical
from setae._beam import cantilever_point_load
from setae._beam import cantilever_tip_deflection
from setae._beam import cantilever_stiffness
from setae._beam import array_compliance

# Layer 1: Hierarchical structures
from setae._hierarchical import contact_splitting_advantage
from setae._hierarchical import single_level_adhesion
from setae._hierarchical import hierarchical_adhesion
from setae._hierarchical import safety_factor
from setae._hierarchical import effective_stiffness

# Layer 1: Material database
from setae._materials import beta_keratin
from setae._materials import chitin
from setae._materials import nacre_aragonite
from setae._materials import nacre_organic
from setae._materials import spider_silk
from setae._materials import soft_tissue
from setae._materials import glass
from setae._materials import teflon
from setae._materials import steel
from setae._materials import pdms

# Layer 3: Gecko model
from setae._gecko import gecko_pad
from setae._gecko import gecko_spatula
from setae._gecko import gecko_seta
from setae._gecko import single_seta_adhesion
from setae._gecko import gecko_adhesion_force
from setae._gecko import gecko_safety_factor

__version__ = "0.1.0"

__all__ = [
    # Contact mechanics
    "hertz_contact", "jkr_contact", "dmt_contact",
    "tabor_parameter", "kendall_peel_force",
    # Utilities
    "effective_modulus", "effective_radius", "work_of_adhesion",
    # Types
    "Material", "Contact", "BeamState",
    "HierarchicalLevel", "HierarchicalPad",
    # Beam mechanics
    "second_moment_circular", "second_moment_elliptical",
    "cantilever_point_load", "cantilever_tip_deflection",
    "cantilever_stiffness", "array_compliance",
    # Hierarchical
    "contact_splitting_advantage", "single_level_adhesion",
    "hierarchical_adhesion", "safety_factor", "effective_stiffness",
    # Materials
    "beta_keratin", "chitin", "nacre_aragonite", "nacre_organic",
    "spider_silk", "soft_tissue", "glass", "teflon", "steel", "pdms",
    # Gecko
    "gecko_pad", "gecko_spatula", "gecko_seta",
    "single_seta_adhesion", "gecko_adhesion_force", "gecko_safety_factor",
]
