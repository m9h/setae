"""Tests for gecko adhesion model.

Validates against published experimental data from Autumn et al. (2000, 2002, 2006).
"""

import jax
import jax.numpy as jnp
import pytest

import setae
from setae._gecko import (
    gecko_pad,
    gecko_adhesion_force,
    gecko_safety_factor,
    single_seta_adhesion,
    report,
)
from setae._hierarchical import contact_splitting_advantage


class TestGeckoPad:

    def test_default_pad_structure(self):
        """Default gecko pad has two hierarchical levels."""
        pad = gecko_pad()
        assert len(pad.levels) == 2
        assert pad.levels[0].count == 500_000  # setae
        assert pad.levels[1].count == 500      # spatulae per seta

    def test_body_mass(self):
        pad = gecko_pad()
        assert pad.body_mass == pytest.approx(0.040, rel=0.01)


class TestSingleSeta:

    def test_seta_pulloff_order_of_magnitude(self):
        """Single seta pull-off should be ~5-200 uN (Autumn 2002: ~40 uN)."""
        F = single_seta_adhesion()
        F_uN = float(F) * 1e6
        assert 1.0 < F_uN < 500.0, f"Seta pull-off {F_uN:.1f} uN out of range"

    def test_more_spatulae_more_force(self):
        """More spatulae per seta should increase adhesion."""
        F100 = single_seta_adhesion(n_spatulae=100)
        F1000 = single_seta_adhesion(n_spatulae=1000)
        assert float(F1000) > float(F100)

    def test_force_scales_linearly_with_spatulae(self):
        """Force should scale linearly with number of contacts."""
        F1 = single_seta_adhesion(n_spatulae=100)
        F2 = single_seta_adhesion(n_spatulae=200)
        ratio = float(F2 / F1)
        assert ratio == pytest.approx(2.0, rel=0.01)


class TestGeckoAdhesion:

    def test_total_adhesion_order_of_magnitude(self):
        """Full toe pad should support ~1-50 N.

        Autumn et al. (2000): gecko can support 20.1 N total.
        Single toe: ~5-15 N.
        Our model with default params should be in this range.
        """
        F = gecko_adhesion_force()
        assert 0.1 < float(F) < 100.0, f"Total adhesion {float(F):.2f} N out of range"

    def test_safety_factor_reasonable(self):
        """Safety factor should be > 1 (can support body weight).

        Real geckos: ~8-15 per toe, ~50 total.
        """
        sf = gecko_safety_factor()
        assert float(sf) > 1.0, f"Safety factor {float(sf):.1f} < 1"

    def test_larger_spatulae_more_adhesion(self):
        """Larger spatula radius should increase individual contact force."""
        F_small = gecko_adhesion_force(spatula_radius=100e-9)
        F_large = gecko_adhesion_force(spatula_radius=300e-9)
        assert float(F_large) > float(F_small)


class TestContactSplitting:

    def test_splitting_advantage_sqrt(self):
        """Splitting n contacts should give sqrt(n) advantage."""
        adv = contact_splitting_advantage(100)
        assert float(adv) == pytest.approx(10.0, rel=1e-6)

    def test_single_contact_no_advantage(self):
        adv = contact_splitting_advantage(1)
        assert float(adv) == pytest.approx(1.0, rel=1e-6)


class TestDifferentiability:

    def test_grad_wrt_spatula_radius(self):
        """Can optimize spatula radius via gradient descent."""
        substrate = setae.glass()

        def adhesion_fn(R):
            pad = gecko_pad(spatula_radius=R)
            return setae.hierarchical_adhesion(pad, substrate)

        grad = jax.grad(adhesion_fn)(jnp.float64(200e-9))
        assert jnp.isfinite(grad)
        assert float(grad) > 0  # bigger spatulae -> more adhesion

    def test_grad_wrt_body_mass(self):
        """Safety factor is differentiable w.r.t. body mass."""
        substrate = setae.glass()

        def sf_fn(mass):
            pad = gecko_pad(body_mass=mass)
            return setae.safety_factor(pad, substrate)

        grad = jax.grad(sf_fn)(jnp.float64(0.040))
        assert jnp.isfinite(grad)
        assert float(grad) < 0  # heavier animal -> lower safety factor


class TestReport:

    def test_report_keys(self):
        r = report()
        assert 'spatula_pulloff_nN' in r
        assert 'seta_pulloff_uN' in r
        assert 'total_adhesion_N' in r
        assert 'safety_factor' in r
        assert 'tabor_parameter' in r

    def test_report_values_finite(self):
        r = report()
        for k, v in r.items():
            assert jnp.isfinite(v), f"{k} is not finite: {v}"
