"""Tests for contact mechanics (JKR, DMT, Hertz).

Validates against analytical results and published experimental data.
"""

import jax
import jax.numpy as jnp
import pytest

import setae
from setae._contact import hertz_contact, jkr_contact, dmt_contact, tabor_parameter
from setae._utils import effective_modulus, work_of_adhesion


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rubber_on_glass():
    """Soft rubber sphere on glass -- classic JKR experiment."""
    rubber = setae.Material(E=1e6, nu=0.49, gamma=0.030)
    glass = setae.glass()
    return rubber, glass


@pytest.fixture
def steel_on_steel():
    """Stiff contacts -- DMT regime."""
    s1 = setae.steel()
    s2 = setae.steel()
    return s1, s2


@pytest.fixture
def keratin_on_glass():
    """Gecko spatula on glass -- biological adhesion."""
    keratin = setae.beta_keratin()
    glass = setae.glass()
    return keratin, glass


# ---------------------------------------------------------------------------
# Hertz contact tests
# ---------------------------------------------------------------------------

class TestHertz:

    def test_zero_force_zero_contact(self, rubber_on_glass):
        mat1, mat2 = rubber_on_glass
        c = hertz_contact(mat1, mat2, R=0.01, F=0.0)
        assert float(c.a) == pytest.approx(0.0, abs=1e-15)
        assert float(c.delta) == pytest.approx(0.0, abs=1e-15)

    def test_contact_radius_scales_with_force(self, rubber_on_glass):
        mat1, mat2 = rubber_on_glass
        c1 = hertz_contact(mat1, mat2, R=0.01, F=0.001)
        c2 = hertz_contact(mat1, mat2, R=0.01, F=0.008)
        # a ~ F^{1/3}, so doubling F multiplies a by 2^{1/3}
        ratio = float(c2.a / c1.a)
        expected = (8.0) ** (1.0 / 3.0)
        assert ratio == pytest.approx(expected, rel=1e-6)

    def test_no_adhesion(self, rubber_on_glass):
        mat1, mat2 = rubber_on_glass
        c = hertz_contact(mat1, mat2, R=0.01, F=0.01)
        assert float(c.pull_off_force) == pytest.approx(0.0)
        assert float(c.U_surface) == pytest.approx(0.0)

    def test_differentiable(self, rubber_on_glass):
        mat1, mat2 = rubber_on_glass

        def contact_radius(F):
            return hertz_contact(mat1, mat2, R=0.01, F=F).a

        grad = jax.grad(contact_radius)(0.01)
        assert jnp.isfinite(grad)
        assert float(grad) > 0  # more force -> bigger contact


# ---------------------------------------------------------------------------
# JKR contact tests
# ---------------------------------------------------------------------------

class TestJKR:

    def test_pull_off_force_formula(self, keratin_on_glass):
        """JKR pull-off: F = -(3/2) * pi * W * R."""
        mat1, mat2 = keratin_on_glass
        R = 200e-9  # spatula radius
        W = float(work_of_adhesion(mat1.gamma, mat2.gamma))

        c = jkr_contact(mat1, mat2, R=R)
        expected = -1.5 * jnp.pi * W * R

        assert float(c.pull_off_force) == pytest.approx(expected, rel=1e-6)

    def test_pull_off_is_negative(self, keratin_on_glass):
        mat1, mat2 = keratin_on_glass
        c = jkr_contact(mat1, mat2, R=200e-9)
        assert float(c.pull_off_force) < 0

    def test_positive_force_increases_contact(self, keratin_on_glass):
        mat1, mat2 = keratin_on_glass
        c0 = jkr_contact(mat1, mat2, R=200e-9, F=0.0)
        c1 = jkr_contact(mat1, mat2, R=200e-9, F=1e-6)
        assert float(c1.a) > float(c0.a)

    def test_surface_energy_negative(self, keratin_on_glass):
        """Surface energy should be negative (energy released by contact)."""
        mat1, mat2 = keratin_on_glass
        c = jkr_contact(mat1, mat2, R=200e-9)
        assert float(c.U_surface) < 0

    def test_finite_at_zero_force(self, keratin_on_glass):
        mat1, mat2 = keratin_on_glass
        c = jkr_contact(mat1, mat2, R=200e-9, F=0.0)
        assert jnp.isfinite(c.a)
        assert jnp.isfinite(c.F)
        assert jnp.isfinite(c.delta)

    def test_differentiable_wrt_force(self, keratin_on_glass):
        mat1, mat2 = keratin_on_glass

        def contact_area(F):
            return jkr_contact(mat1, mat2, R=200e-9, F=F).a

        grad = jax.grad(contact_area)(jnp.float64(0.0))
        assert jnp.isfinite(grad)

    def test_differentiable_wrt_radius(self, keratin_on_glass):
        """Key for optimization: differentiate adhesion w.r.t. geometry."""
        mat1, mat2 = keratin_on_glass

        def pulloff(R):
            return jkr_contact(mat1, mat2, R=R).pull_off_force

        grad = jax.grad(pulloff)(jnp.float64(200e-9))
        assert jnp.isfinite(grad)
        assert float(grad) < 0  # larger R -> stronger adhesion (more negative)

    def test_spatula_pulloff_order_of_magnitude(self, keratin_on_glass):
        """Single spatula should pull off at ~10-50 nN (Autumn 2002)."""
        mat1, mat2 = keratin_on_glass
        c = jkr_contact(mat1, mat2, R=200e-9)
        pulloff_nN = float(jnp.abs(c.pull_off_force)) * 1e9
        assert 1.0 < pulloff_nN < 200.0, f"Spatula pull-off {pulloff_nN:.1f} nN out of range"


# ---------------------------------------------------------------------------
# DMT contact tests
# ---------------------------------------------------------------------------

class TestDMT:

    def test_pull_off_force_formula(self, steel_on_steel):
        """DMT pull-off: F = -2 * pi * W * R."""
        mat1, mat2 = steel_on_steel
        R = 1e-6
        W = float(work_of_adhesion(mat1.gamma, mat2.gamma))

        c = dmt_contact(mat1, mat2, R=R)
        expected = -2.0 * jnp.pi * W * R

        assert float(c.pull_off_force) == pytest.approx(expected, rel=1e-6)

    def test_dmt_stronger_than_jkr_pulloff(self, steel_on_steel):
        """DMT pull-off > JKR pull-off (DMT = 2piWR vs JKR = 1.5piWR)."""
        mat1, mat2 = steel_on_steel
        R = 1e-6
        c_jkr = jkr_contact(mat1, mat2, R=R)
        c_dmt = dmt_contact(mat1, mat2, R=R)
        assert float(jnp.abs(c_dmt.pull_off_force)) > float(jnp.abs(c_jkr.pull_off_force))


# ---------------------------------------------------------------------------
# Tabor parameter tests
# ---------------------------------------------------------------------------

class TestTaborParameter:

    def test_soft_materials_high_tabor(self, rubber_on_glass):
        """Soft materials should give high Tabor (JKR regime)."""
        mat1, mat2 = rubber_on_glass
        mu = tabor_parameter(mat1, mat2, R=0.01)
        assert float(mu) > 5.0

    def test_stiff_materials_low_tabor(self, steel_on_steel):
        """Stiff materials should give low Tabor (DMT regime)."""
        mat1, mat2 = steel_on_steel
        mu = tabor_parameter(mat1, mat2, R=100e-9)
        assert float(mu) < 1.0

    def test_bio_adhesion_jkr_regime(self, keratin_on_glass):
        """Gecko spatula on glass should be in JKR regime."""
        mat1, mat2 = keratin_on_glass
        mu = tabor_parameter(mat1, mat2, R=200e-9)
        # Keratin is moderately stiff but spatulae are small
        # Should be in intermediate-to-JKR range
        assert float(mu) > 0.5


# ---------------------------------------------------------------------------
# Effective modulus tests
# ---------------------------------------------------------------------------

class TestEffectiveModulus:

    def test_identical_materials(self):
        """E* = E / (2*(1-nu^2)) for identical materials."""
        E, nu = 200e9, 0.3
        E_star = effective_modulus(E, nu, E, nu)
        expected = E / (2.0 * (1.0 - nu**2))
        assert float(E_star) == pytest.approx(expected, rel=1e-10)

    def test_one_rigid(self):
        """When one material is rigid (E->inf), E* = E1/(1-nu1^2)."""
        E1, nu1 = 2e9, 0.3
        E_star = effective_modulus(E1, nu1, 1e18, 0.3)
        expected = E1 / (1.0 - nu1**2)
        assert float(E_star) == pytest.approx(expected, rel=1e-3)
