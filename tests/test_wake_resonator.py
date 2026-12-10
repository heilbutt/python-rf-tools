from dataclasses import FrozenInstanceError
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from rf_tools.beam import GaussianBunch
from rf_tools.io import get_resonators_from_iddefix
from rf_tools.utils import AccuracyWarning
from rf_tools.wake import (
    LongitudinalResonator,
    TransverseResonator,
    convolve_wake,
    get_impedance_from_wake,
    get_longitudinal_impedance_from_resonators,
    get_longitudinal_wake_from_resonators,
    get_transverse_impedance_from_resonators,
    get_transverse_wake_from_resonators,
)

F_R = 1e9 # Hz
R_SHUNT = 1e3 # Ohm
DT = 1e-12 # s
# overdamped, critically damped and underdamped
QUALITY_FACTORS = [0.3, 0.5, 0.6, 1, 5, 50]


def wake_time_axis(resonator, start: float = 0.0, dt: float = DT) -> np.ndarray:
    """Time axis long enough for the resonator wake to decay below ~1e-8."""
    decay_time = 1 / resonator.decay_rate
    return np.arange(start, 20 * decay_time, dt)


# --- resonator properties ---

@pytest.mark.parametrize('cls', [LongitudinalResonator, TransverseResonator])
def test_resonator_properties(cls):
    r = cls(F_R, R_SHUNT, 10)
    assert r.f_r == F_R
    assert r.omega_r == pytest.approx(2 * pi * F_R)
    assert r.R == R_SHUNT
    assert r.Q == 10
    assert r.R_over_Q == pytest.approx(100)
    assert r.alpha == pytest.approx(2 * pi * F_R / 20)
    assert r.Q_reduced == pytest.approx(sqrt(100 - 0.25))
    assert r.decay_rate == r.alpha
    with pytest.raises(FrozenInstanceError):
        r.Q = 3 # type: ignore[misc]


def test_resonators_of_different_type_are_not_equal():
    assert LongitudinalResonator(F_R, R_SHUNT, 10) == LongitudinalResonator(F_R, R_SHUNT, 10)
    assert LongitudinalResonator(F_R, R_SHUNT, 10) != TransverseResonator(F_R, R_SHUNT, 10)


@pytest.mark.parametrize('cls', [LongitudinalResonator, TransverseResonator])
@pytest.mark.parametrize('Q', [0, -1, float('nan')])
def test_resonator_rejects_non_positive_quality_factor(cls, Q):
    with pytest.raises(ValueError):
        cls(F_R, R_SHUNT, Q)


@pytest.mark.parametrize('cls', [LongitudinalResonator, TransverseResonator])
@pytest.mark.parametrize('Q', [1e-3, 0.3, 0.5])
def test_resonator_accepts_overdamped_and_critically_damped(cls, Q):
    assert cls(F_R, R_SHUNT, Q).Q == Q


@pytest.mark.parametrize('Q', [0.5, 0.6, 1, 5, 50])
def test_resonator_reduced_omega(Q):
    # oscillation frequency of the damped oscillator
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    assert r.omega_reduced == pytest.approx(sqrt(r.omega_r**2 - r.alpha**2))
    assert r.Q_reduced == pytest.approx(sqrt(Q**2 - 0.25))


def test_resonator_reduced_omega_is_zero_when_critically_damped():
    r = LongitudinalResonator(F_R, R_SHUNT, 0.5)
    assert r.omega_reduced == 0
    assert r.Q_reduced == 0


@pytest.mark.parametrize('name', ['omega_reduced', 'Q_reduced'])
def test_resonator_reduced_omega_rejects_overdamped(name):
    with pytest.raises(ValueError, match='overdamped'):
        getattr(LongitudinalResonator(F_R, R_SHUNT, 0.3), name)


@pytest.mark.parametrize('Q', [0.5, 0.6, 5])
def test_decay_rate_is_alpha_when_not_overdamped(Q):
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    assert r.decay_rate == r.alpha


@pytest.mark.parametrize('Q', [1e-3, 0.1, 0.3, 0.499])
def test_decay_rate_overdamped(Q):
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    d = sqrt(r.alpha**2 - r.omega_r**2)
    fast = r.alpha + d
    # slow and fast rate are the roots of s^2 - 2 alpha s + omega_r^2
    assert r.decay_rate * fast == pytest.approx(r.omega_r**2)
    assert r.decay_rate == pytest.approx(r.alpha - d, rel=1e-6)
    assert r.decay_rate < r.alpha


@pytest.mark.parametrize('cls', [LongitudinalResonator, TransverseResonator])
@pytest.mark.parametrize('Q', [0.05, 0.3])
def test_overdamped_wake_decays_with_decay_rate(cls, Q):
    # once the fast exponential has died out, the wake decays with the slow rate only
    r = cls(F_R, R_SHUNT, Q)
    t = np.array([10, 15]) / r.decay_rate
    w = r.get_wake_function(t)
    assert w[1] / w[0] == pytest.approx(np.exp(-r.decay_rate * (t[1] - t[0])), rel=1e-9)


# --- longitudinal resonator ---

def test_longitudinal_impedance_special_points():
    r = LongitudinalResonator(F_R, R_SHUNT, 10)
    z = r.get_impedance(np.array([0, F_R / 2, F_R, 2 * F_R]))
    assert z[0] == 0
    assert z[2] == pytest.approx(R_SHUNT)
    # inductive below, capacitive above resonance
    assert z[1].imag > 0
    assert z[3].imag < 0
    assert z[1].real == pytest.approx(z[3].real)


@pytest.mark.parametrize('wake_length', [None, 1e-9])
def test_longitudinal_impedance_rejects_negative_frequencies(wake_length):
    with pytest.raises(NotImplementedError):
        LongitudinalResonator(F_R, R_SHUNT, 10).get_impedance(np.array([-1.0, 0.0]), wake_length=wake_length)


@pytest.mark.parametrize('cls', [LongitudinalResonator, TransverseResonator])
@pytest.mark.parametrize('wake_length', [-1e-9, -float('inf'), float('nan')])
def test_impedance_rejects_negative_wake_length(cls, wake_length):
    with pytest.raises(ValueError, match='Wake length'):
        cls(F_R, R_SHUNT, 10).get_impedance(np.array([0.0, F_R]), wake_length=wake_length)


@pytest.mark.parametrize('cls', [LongitudinalResonator, TransverseResonator])
def test_impedance_accepts_zero_wake_length(cls):
    # nothing of the wake is integrated
    z = cls(F_R, R_SHUNT, 10).get_impedance(np.array([0.0, F_R]), wake_length=0)
    np.testing.assert_allclose(z, 0, atol=1e-9 * R_SHUNT)


def test_longitudinal_impedance_finite_wake_length_converges():
    r = LongitudinalResonator(F_R, R_SHUNT, 1000)
    f = np.linspace(0.99 * F_R, 1.01 * F_R, 201)
    z_full = r.get_impedance(f)
    z_long = r.get_impedance(f, wake_length=100 / r.alpha)
    np.testing.assert_allclose(z_long, z_full, atol=1e-3 * R_SHUNT)

    # a short wake has not yet built up the full resonance
    z_short = r.get_impedance(np.array([F_R]), wake_length=0.1 / r.alpha)
    assert z_short[0].real < 0.2 * R_SHUNT


@pytest.mark.parametrize('Q', [0.3, 0.5, 1, 5, 50])
def test_longitudinal_impedance_finite_wake_length_is_transform_of_truncated_wake(Q):
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    t = np.arange(0, 1 / r.decay_rate + DT / 2, DT)
    w = r.get_wake_function(t)
    w[-1] /= 2 # trapezoidal rule at the truncation
    f, z = get_impedance_from_wake(t, w, oversampling=4)
    band = f < 5 * F_R # including DC
    expected = r.get_impedance(f[band], wake_length=t[-1])
    np.testing.assert_allclose(z[band], expected, atol=1e-4 * R_SHUNT)


@pytest.mark.parametrize('Q', [0.05, 0.3, 0.5, 1, 5])
def test_longitudinal_impedance_finite_wake_length_dc(Q):
    # truncated wake has a real, non-zero DC impedance: the integral of the wake up to `wake_length`
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    wake_length = 0.5 / r.decay_rate
    expected = quad(
        lambda x: r.get_wake_function(np.array([x / r.omega_r]))[0] / r.omega_r,
        0, r.omega_r * wake_length, limit=200, epsabs=0, epsrel=1e-12
    )[0]
    z = r.get_impedance(np.array([0.0]), wake_length=wake_length)
    assert z[0].imag == 0
    assert z[0].real == pytest.approx(expected, rel=1e-7)
    assert z[0].real != 0


@pytest.mark.parametrize('Q', QUALITY_FACTORS)
def test_longitudinal_impedance_finite_wake_length_converges_for_all_q(Q):
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    f = np.linspace(0, 5 * F_R, 501)
    z_full = r.get_impedance(f)
    z_long = r.get_impedance(f, wake_length=40 / r.decay_rate)
    np.testing.assert_allclose(z_long, z_full, atol=1e-12 * R_SHUNT)


@pytest.mark.parametrize('cls', [LongitudinalResonator, TransverseResonator])
def test_wake_function_is_zero_at_negative_tolerance(cls):
    r = cls(F_R, R_SHUNT, 10)
    w = r.get_wake_function(np.array([-1e-15, -1e-16]), zero_time_tolerance=1e-15)
    assert w[0] == 0
    if cls is LongitudinalResonator:
        assert w[1] == pytest.approx(r.omega_r * r.R_over_Q / 2, rel=1e-6)


def test_longitudinal_wake_function_causal_and_halved_at_zero():
    r = LongitudinalResonator(F_R, R_SHUNT, 10)
    t = np.array([-1e-9, 0.0, 2e-12])
    w = r.get_wake_function(t)
    assert w[0] == 0
    assert w[1] == pytest.approx(r.omega_r * r.R_over_Q / 2)
    assert w[2] == pytest.approx(r.omega_r * r.R_over_Q, rel=2e-3)


@pytest.mark.parametrize('Q', QUALITY_FACTORS)
def test_longitudinal_wake_and_impedance_are_fourier_pair(Q):
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    t = wake_time_axis(r)
    w = r.get_wake_function(t)
    f, z = get_impedance_from_wake(t, w)
    expected = r.get_impedance(f)
    band = (f > 0.1 * F_R) & (f < 5 * F_R)
    np.testing.assert_allclose(z[band], expected[band], atol=1e-4 * R_SHUNT)


def test_strongly_overdamped_longitudinal_wake_and_impedance_are_fourier_pair():
    # fast decay rate ~ omega_r / Q needs a finer time step
    r = LongitudinalResonator(F_R, R_SHUNT, 0.05)
    t = wake_time_axis(r, dt=DT / 10)
    f, z = get_impedance_from_wake(t, r.get_wake_function(t))
    expected = r.get_impedance(f)
    band = (f > 0.1 * F_R) & (f < 5 * F_R)
    np.testing.assert_allclose(z[band], expected[band], atol=1e-4 * R_SHUNT)


@pytest.mark.parametrize('Q', [0.05, *QUALITY_FACTORS])
def test_longitudinal_wake_integral_vanishes(Q):
    # Z(0) = int W dt = 0 for the fully decayed wake
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    t = wake_time_axis(r, dt=DT / 10 if Q < 0.1 else DT)
    _, z = get_impedance_from_wake(t, r.get_wake_function(t))
    assert abs(z[0]) < 1e-4 * R_SHUNT


def test_critically_damped_longitudinal_wake_closed_form():
    r = LongitudinalResonator(F_R, R_SHUNT, 0.5)
    t = np.linspace(1e-12, 10e-9, 1001)
    x = r.omega_r * t
    expected = 2 * r.omega_r * R_SHUNT * np.exp(-x) * (1 - x)
    np.testing.assert_allclose(r.get_wake_function(t), expected, rtol=1e-12, atol=1e-12 * r.omega_r * R_SHUNT)


def test_overdamped_longitudinal_wake_closed_form():
    r = LongitudinalResonator(F_R, R_SHUNT, 0.3)
    d = sqrt(r.alpha**2 - r.omega_r**2)
    t = np.linspace(1e-12, 5e-9, 1001) # moderate times, where the naive form is accurate
    expected = r.omega_r * r.R_over_Q * np.exp(-r.alpha * t) * (
        np.cosh(d * t) - r.alpha / d * np.sinh(d * t)
    )
    np.testing.assert_allclose(r.get_wake_function(t), expected, rtol=1e-9, atol=1e-12 * r.omega_r * r.R_over_Q)


@pytest.mark.parametrize('Q', [1e-3, 0.05, 0.3, 0.5])
def test_longitudinal_wake_has_single_zero_crossing_when_not_underdamped(Q):
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    if Q < 0.5:
        d = sqrt(r.alpha**2 - r.omega_r**2)
        t_zero = np.arctanh(d / r.alpha) / d
    else:
        t_zero = 1 / r.omega_r
    t = np.linspace(0, 20 / r.decay_rate, 100_001)
    w = r.get_wake_function(t)
    assert np.count_nonzero(np.diff(np.sign(w))) == 1
    w_around = r.get_wake_function(t_zero * np.array([1 - 1e-6, 1 + 1e-6]))
    assert w_around[0] > 0 > w_around[1]


def test_longitudinal_loss_factor_point_charge():
    r = LongitudinalResonator(F_R, R_SHUNT, 10)
    assert r.get_loss_factor() == pytest.approx(r.omega_r * r.R_over_Q / 2)


def test_longitudinal_loss_factor_warns_for_long_bunches():
    r = LongitudinalResonator(F_R, R_SHUNT, 10)
    with pytest.warns(AccuracyWarning, match='short bunches'):
        r.get_loss_factor(sigma=1 / r.omega_r)


def test_longitudinal_loss_factor_warns_for_overdamped():
    # omega_r * sigma is small, but omega_r * sigma / Q is not
    r = LongitudinalResonator(F_R, R_SHUNT, 0.1)
    with pytest.warns(AccuracyWarning, match='short bunches'):
        r.get_loss_factor(sigma=0.05 / r.omega_r)


@pytest.mark.parametrize('Q', [0.1, 0.3, 0.5, 1, 50])
def test_longitudinal_loss_factor_short_bunch(Q):
    # k = int_0^inf W(tau) g(tau) dtau, g: autocorrelation of the Gaussian bunch (variance 2 sigma^2)
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    sigma = 0.01 / (r.omega_r * max(1, 1 / Q)) # s
    k_exact = quad(
        lambda x: r.get_wake_function(np.array([x * sigma]))[0]
        * np.exp(-x**2 / 4) / (2 * sqrt(pi)),
        0, 40
    )[0]
    assert r.get_loss_factor(sigma) == pytest.approx(k_exact, rel=1e-3)


def _gaussian_loss_factor_from_impedance(r: LongitudinalResonator, sigma: float) -> float:
    # k = 1/pi * int_0^inf Re Z(w) exp(-(w sigma)^2) dw for a Gaussian bunch
    # Re Z is broadband for low Q, so integrate far beyond the bunch spectrum
    return quad(
        lambda omega: np.real(r.get_impedance(np.array([omega / 2 / pi]))[0])
        * np.exp(-(omega * sigma)**2),
        0, 2 * pi * 100 * F_R, points=[r.omega_r], limit=500
    )[0] / pi


# time-domain error scales with (alpha * dt)^2, the steep low-Q wake needs a finer step
@pytest.mark.parametrize(('Q', 'dt'), [(0.3, DT / 16), (50, DT)])
def test_gaussian_loss_factor_time_and_frequency_domain_agree(Q, dt):
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    sigma = 20e-12 # s
    k_frequency = _gaussian_loss_factor_from_impedance(r, sigma)

    t = wake_time_axis(r, dt=dt)
    w = r.get_wake_function(t)
    t_potential, w_potential = convolve_wake(t, w, target_sigma=sigma)
    k_time = GaussianBunch(1, sigma).get_loss_factor(t_potential, w_potential)

    assert k_time == pytest.approx(k_frequency, rel=1e-6)


def test_gaussian_loss_factor_short_bunch_approximation_slightly_beyond_validity():
    r = LongitudinalResonator(F_R, R_SHUNT, 50)
    sigma = 20e-12 # s
    k_frequency = _gaussian_loss_factor_from_impedance(r, sigma)
    # short-bunch approximation is still close, slightly beyond its validity (omega_r * sigma = 0.13)
    with pytest.warns(AccuracyWarning, match='short bunches'):
        assert r.get_loss_factor(sigma) == pytest.approx(k_frequency, rel=0.05)


# --- transverse resonator ---

def test_transverse_impedance_special_points():
    r = TransverseResonator(F_R, R_SHUNT, 10)
    z = r.get_impedance(np.array([0, F_R]))
    assert z[0] == pytest.approx(1j * r.R_over_Q)
    assert z[1] == pytest.approx(R_SHUNT)


@pytest.mark.parametrize('wake_length', [None, 1e-9])
def test_transverse_impedance_rejects_negative_frequencies(wake_length):
    with pytest.raises(NotImplementedError):
        TransverseResonator(F_R, R_SHUNT, 10).get_impedance(np.array([-1.0, 0.0]), wake_length=wake_length)


@pytest.mark.parametrize('Q', [0.3, 0.5, 1, 5, 50])
def test_transverse_impedance_finite_wake_length_is_transform_of_truncated_wake(Q):
    # transverse convention: Z(w) = j * int_0^T W(t) exp(-j w t) dt
    r = TransverseResonator(F_R, R_SHUNT, Q)
    t = np.arange(0, 1 / r.decay_rate + DT / 2, DT)
    w = r.get_wake_function(t)
    w[-1] /= 2 # trapezoidal rule at the truncation
    f, z = get_impedance_from_wake(t, w, oversampling=4)
    band = f < 5 * F_R # including DC
    expected = r.get_impedance(f[band], wake_length=t[-1])
    np.testing.assert_allclose(1j * z[band], expected, atol=1e-4 * R_SHUNT)


@pytest.mark.parametrize('Q', [0.05, 0.3, 0.5, 1, 5])
def test_transverse_impedance_finite_wake_length_dc(Q):
    # DC impedance is j times the integral of the wake up to `wake_length`, purely imaginary
    r = TransverseResonator(F_R, R_SHUNT, Q)
    wake_length = 0.5 / r.decay_rate
    integral = quad(
        lambda x: r.get_wake_function(np.array([x / r.omega_r]))[0] / r.omega_r,
        0, r.omega_r * wake_length, limit=200, epsabs=0, epsrel=1e-12
    )[0]
    z = r.get_impedance(np.array([0.0]), wake_length=wake_length)
    assert z[0].real == 0
    assert z[0].imag == pytest.approx(integral, rel=1e-7)
    # closed form j R/Q (1 - c(T) - alpha s(T)), below the fully decayed j R/Q
    c, s = r._get_damped_terms(np.array([wake_length]))
    assert z[0].imag == pytest.approx(r.R_over_Q * (1 - c[0] - r.alpha * s[0]), rel=1e-12)
    assert 0 < z[0].imag < r.R_over_Q


@pytest.mark.parametrize('Q', QUALITY_FACTORS)
def test_transverse_impedance_finite_wake_length_converges(Q):
    r = TransverseResonator(F_R, R_SHUNT, Q)
    f = np.linspace(0, 5 * F_R, 501) # including DC, where both are j R/Q
    z_full = r.get_impedance(f)
    z_long = r.get_impedance(f, wake_length=40 / r.decay_rate)
    np.testing.assert_allclose(z_long, z_full, atol=1e-12 * R_SHUNT)


def test_transverse_impedance_short_wake_length_has_not_built_up():
    r = TransverseResonator(F_R, R_SHUNT, 1000)
    z = r.get_impedance(np.array([F_R]), wake_length=0.1 / r.alpha)
    assert abs(z[0]) < 0.2 * R_SHUNT


def test_transverse_wake_function_causal_and_zero_at_origin():
    w = TransverseResonator(F_R, R_SHUNT, 10).get_wake_function(np.array([-1e-9, 0.0]))
    np.testing.assert_array_equal(w, [0, 0])


@pytest.mark.parametrize('Q', QUALITY_FACTORS)
def test_transverse_wake_and_impedance_are_fourier_pair(Q):
    # transverse convention: Z(w) = j * int W(t) exp(-j w t) dt
    r = TransverseResonator(F_R, R_SHUNT, Q)
    t = wake_time_axis(r)
    w = r.get_wake_function(t)
    f, z = get_impedance_from_wake(t, w)
    expected = r.get_impedance(f)
    band = (f > 0.1 * F_R) & (f < 5 * F_R)
    np.testing.assert_allclose(1j * z[band], expected[band], atol=1e-4 * R_SHUNT)


def test_strongly_overdamped_transverse_wake_and_impedance_are_fourier_pair():
    # fast decay rate ~ omega_r / Q needs a finer time step
    r = TransverseResonator(F_R, R_SHUNT, 0.05)
    t = wake_time_axis(r, dt=DT / 10)
    f, z = get_impedance_from_wake(t, r.get_wake_function(t))
    expected = r.get_impedance(f)
    band = (f > 0.1 * F_R) & (f < 5 * F_R)
    np.testing.assert_allclose(1j * z[band], expected[band], atol=1e-4 * R_SHUNT)


@pytest.mark.parametrize('Q', [0.05, *QUALITY_FACTORS])
def test_transverse_wake_integral_is_r_over_q(Q):
    # Z(0) = j int W dt = j R/Q
    r = TransverseResonator(F_R, R_SHUNT, Q)
    t = wake_time_axis(r, dt=DT / 10 if Q < 0.1 else DT)
    _, z = get_impedance_from_wake(t, r.get_wake_function(t))
    assert z[0] == pytest.approx(r.R_over_Q, rel=1e-4)
    assert 1j * z[0] == pytest.approx(r.get_impedance(np.array([0.0]))[0], rel=1e-4)


def test_critically_damped_transverse_wake_closed_form():
    r = TransverseResonator(F_R, R_SHUNT, 0.5)
    t = np.linspace(0, 10e-9, 1001)
    expected = 2 * r.omega_r**2 * R_SHUNT * t * np.exp(-r.omega_r * t)
    np.testing.assert_allclose(r.get_wake_function(t), expected, rtol=1e-12, atol=0)


def test_overdamped_transverse_wake_closed_form():
    r = TransverseResonator(F_R, R_SHUNT, 0.3)
    d = sqrt(r.alpha**2 - r.omega_r**2)
    t = np.linspace(0, 5e-9, 1001) # moderate times, where the naive form is accurate
    expected = r.omega_r**2 * r.R_over_Q * np.exp(-r.alpha * t) * np.sinh(d * t) / d
    np.testing.assert_allclose(r.get_wake_function(t), expected, rtol=1e-9, atol=0)


# --- all damping regimes ---

@pytest.mark.parametrize('cls', [LongitudinalResonator, TransverseResonator])
def test_wake_function_is_continuous_at_critical_damping(cls):
    t = np.linspace(0, 10e-9, 10_001)
    w_critical = cls(F_R, R_SHUNT, 0.5).get_wake_function(t)
    scale = np.max(np.abs(w_critical))
    for Q in [0.5 * (1 - 1e-9), 0.5 * (1 + 1e-9)]:
        w = cls(F_R, R_SHUNT, Q).get_wake_function(t)
        np.testing.assert_allclose(w, w_critical, rtol=1e-6, atol=1e-6 * scale)


@pytest.mark.parametrize('cls', [LongitudinalResonator, TransverseResonator])
@pytest.mark.parametrize('wake_length', [0.1e-9, 1e-9, 10e-9])
def test_impedance_finite_wake_length_is_continuous_at_critical_damping(cls, wake_length):
    f = np.linspace(0, 5 * F_R, 501)
    z_critical = cls(F_R, R_SHUNT, 0.5).get_impedance(f, wake_length=wake_length)
    for Q in [0.5 * (1 - 1e-9), 0.5 * (1 + 1e-9)]:
        z = cls(F_R, R_SHUNT, Q).get_impedance(f, wake_length=wake_length)
        np.testing.assert_allclose(z, z_critical, rtol=1e-6, atol=1e-6 * R_SHUNT)


@pytest.mark.parametrize('cls', [LongitudinalResonator, TransverseResonator])
@pytest.mark.parametrize('Q', [1e-3, 0.05, 0.3, 0.5, 0.6, 5, 1e4])
def test_wake_function_finite_for_extreme_times(cls, Q):
    # an overflow would emit a RuntimeWarning, which fails the test
    r = cls(F_R, R_SHUNT, Q)
    t = np.array([-1.0, -1e-9, 0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1.0])
    w = r.get_wake_function(t)
    assert np.all(np.isfinite(w))
    np.testing.assert_array_equal(w[:2], 0)
    # value at t = 0: half the jump for longitudinal, zero for transverse
    expected_at_zero = r.omega_r * r.R / (2 * Q) if cls is LongitudinalResonator else 0
    assert w[2] == pytest.approx(expected_at_zero)


@pytest.mark.parametrize('cls', [LongitudinalResonator, TransverseResonator])
@pytest.mark.parametrize('Q', [1e-3, 0.05, 0.3, 0.5, 0.6, 5, 1e4])
def test_impedance_finite_wake_length_finite_for_extreme_lengths(cls, Q):
    r = cls(F_R, R_SHUNT, Q)
    f = np.array([0, 1e6, F_R, 1e12])
    for wake_length in [0.0, 1e-12, 1e-6, 1.0]:
        assert np.all(np.isfinite(r.get_impedance(f, wake_length=wake_length)))


# --- sums of resonators ---

# overdamped, critically damped and underdamped, at different frequencies: (f_r, R, Q)
SUM_PARAMETERS = [(F_R, R_SHUNT, 0.3), (1.5 * F_R, 500.0, 0.5), (0.7 * F_R, 300.0, 5)]
F_AXIS = np.linspace(0, 5 * F_R, 501) # Hz
T_AXIS = np.arange(-100, 1001) * 1e-11 # s, including t = 0 exactly
OTHER_PLANE = {LongitudinalResonator: TransverseResonator, TransverseResonator: LongitudinalResonator}

HELPERS = [
    pytest.param(get_longitudinal_impedance_from_resonators, LongitudinalResonator, 'get_impedance', F_AXIS, id='longitudinal-impedance'),
    pytest.param(get_transverse_impedance_from_resonators, TransverseResonator, 'get_impedance', F_AXIS, id='transverse-impedance'),
    pytest.param(get_longitudinal_wake_from_resonators, LongitudinalResonator, 'get_wake_function', T_AXIS, id='longitudinal-wake'),
    pytest.param(get_transverse_wake_from_resonators, TransverseResonator, 'get_wake_function', T_AXIS, id='transverse-wake'),
]
CONTAINERS = [
    pytest.param(list, id='list'),
    pytest.param(tuple, id='tuple'),
    pytest.param(lambda resonators: (r for r in resonators), id='generator'),
]

# IDDEFIX resonator files, see `test_io_iddefix.py`
DATA = Path(__file__).parent / 'data'
IDDEFIX_FILES = {
    'longitudinal': DATA / 'iddefix_resonators_longitudinal.txt',
    'transverse': DATA / 'iddefix_resonators_transverse.txt',
}


def resonators_of(cls) -> list:
    return [cls(*p) for p in SUM_PARAMETERS]


@pytest.mark.parametrize(('helper', 'cls', 'method', 'x'), HELPERS)
@pytest.mark.parametrize('Q', QUALITY_FACTORS)
def test_resonator_sum_of_single_resonator_is_method(helper, cls, method, x, Q):
    r = cls(F_R, R_SHUNT, Q)
    np.testing.assert_array_equal(helper(r, x), getattr(r, method)(x))


@pytest.mark.parametrize(('helper', 'cls', 'method', 'x'), HELPERS)
@pytest.mark.parametrize('container', CONTAINERS)
def test_resonator_sum_of_iterable_is_sum_of_methods(helper, cls, method, x, container):
    r1, r2, r3 = resonators_of(cls)
    expected = getattr(r1, method)(x) + getattr(r2, method)(x) + getattr(r3, method)(x)
    # a generator is consumed only once, a second pass would miss all resonators
    result = helper(container([r1, r2, r3]), x)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected)))
    # every resonator contributes
    for r in (r1, r2, r3):
        assert np.max(np.abs(result - getattr(r, method)(x))) > 1e-3 * np.max(np.abs(expected))


@pytest.mark.parametrize(('helper', 'cls', 'method', 'x'), HELPERS)
@pytest.mark.parametrize('container', CONTAINERS)
def test_resonator_sum_of_one_element_is_single_resonator(helper, cls, method, x, container):
    r = cls(F_R, R_SHUNT, 5)
    np.testing.assert_array_equal(helper(container([r]), x), getattr(r, method)(x))
    np.testing.assert_array_equal(helper(container([r]), x), helper(r, x))


@pytest.mark.parametrize(('helper', 'cls', 'method', 'x'), HELPERS)
@pytest.mark.parametrize('container', CONTAINERS)
def test_resonator_sum_of_no_resonators_is_zero(helper, cls, method, x, container):
    result = helper(container([]), x)
    assert result.shape == x.shape
    assert result.dtype == (np.complex128 if method == 'get_impedance' else np.float64)
    np.testing.assert_array_equal(result, 0)


@pytest.mark.parametrize(('helper', 'cls', 'method', 'x'), HELPERS)
def test_resonator_sum_does_not_alias_input(helper, cls, method, x):
    x_copy = x.copy()
    for resonators in (cls(F_R, R_SHUNT, 5), resonators_of(cls), []):
        result = helper(resonators, x)
        np.testing.assert_array_equal(x, x_copy)
        assert not np.shares_memory(result, x)


@pytest.mark.parametrize(('helper', 'cls'), [
    pytest.param(get_longitudinal_impedance_from_resonators, LongitudinalResonator, id='longitudinal'),
    pytest.param(get_transverse_impedance_from_resonators, TransverseResonator, id='transverse'),
])
def test_resonator_impedance_sum_passes_wake_length(helper, cls):
    resonators = resonators_of(cls)
    wake_length = 0.5e-9 # s, not yet decayed
    expected = sum(r.get_impedance(F_AXIS, wake_length=wake_length) for r in resonators)
    z = helper(resonators, F_AXIS, wake_length=wake_length)
    np.testing.assert_allclose(z, expected, rtol=1e-12, atol=1e-12 * R_SHUNT)
    assert np.max(np.abs(z - helper(resonators, F_AXIS))) > 0.1 * R_SHUNT
    np.testing.assert_array_equal(
        helper(resonators[0], F_AXIS, wake_length=wake_length),
        resonators[0].get_impedance(F_AXIS, wake_length=wake_length)
    )
    # nothing of the wakes is integrated
    np.testing.assert_allclose(helper(resonators, F_AXIS, wake_length=0), 0, atol=1e-9 * R_SHUNT)


def test_longitudinal_wake_sum_passes_zero_time_tolerance():
    resonators = resonators_of(LongitudinalResonator)
    t = np.array([-1e-13, 0.0, 1e-13]) # s
    # half the jump omega_r R/Q of every resonator
    half_jump = sum(r.omega_r * r.R_over_Q / 2 for r in resonators)
    w_default = get_longitudinal_wake_from_resonators(resonators, t)
    assert w_default[0] == 0
    assert w_default[1] == pytest.approx(half_jump, rel=1e-12)
    assert w_default[2] == pytest.approx(2 * half_jump, rel=1e-2)
    # within the larger tolerance on both sides of t = 0, the wake is halved
    w = get_longitudinal_wake_from_resonators(resonators, t, zero_time_tolerance=1e-12)
    assert w[0] == pytest.approx(half_jump, rel=1e-12)
    assert w[1] == pytest.approx(half_jump, rel=1e-12)
    assert w[2] == pytest.approx(w_default[2] / 2, rel=1e-12)


@pytest.mark.parametrize(('helper', 'cls'), [
    pytest.param(get_longitudinal_wake_from_resonators, LongitudinalResonator, id='longitudinal'),
    pytest.param(get_transverse_wake_from_resonators, TransverseResonator, id='transverse'),
])
def test_resonator_wake_sum_passes_zero_time_tolerance_to_every_resonator(monkeypatch, helper, cls):
    # the transverse wake is continuous at t = 0, so the tolerance does not change its values
    tolerances = []
    get_wake_function = cls.get_wake_function

    def spy(self, t, zero_time_tolerance=1e-15):
        tolerances.append(zero_time_tolerance)
        return get_wake_function(self, t, zero_time_tolerance=zero_time_tolerance)

    monkeypatch.setattr(cls, 'get_wake_function', spy)
    helper(resonators_of(cls), T_AXIS, zero_time_tolerance=1e-12)
    assert tolerances == [1e-12] * len(SUM_PARAMETERS)
    helper(cls(F_R, R_SHUNT, 5), T_AXIS, zero_time_tolerance=1e-13)
    helper(resonators_of(cls), T_AXIS)
    assert tolerances[len(SUM_PARAMETERS):] == [1e-13] + [1e-15] * len(SUM_PARAMETERS)


@pytest.mark.parametrize(('helper', 'cls', 'method', 'x'), HELPERS)
@pytest.mark.parametrize('wrap', [
    pytest.param(lambda r, other: other, id='single'),
    pytest.param(lambda r, other: [r, other], id='list'),
    pytest.param(lambda r, other: (s for s in (r, other)), id='generator'),
])
def test_resonator_sum_rejects_other_plane(helper, cls, method, x, wrap):
    other = OTHER_PLANE[cls](F_R, R_SHUNT, 5)
    with pytest.raises(TypeError, match=type(other).__name__):
        helper(wrap(cls(F_R, R_SHUNT, 5), other), x)


@pytest.mark.parametrize(('helper', 'cls', 'method', 'x'), HELPERS)
@pytest.mark.parametrize('make', [
    pytest.param(lambda cls: None, id='none'),
    pytest.param(lambda cls: 1.0, id='float'),
    pytest.param(lambda cls: 'resonator', id='str'),
    pytest.param(lambda cls: np.ones(3), id='array'),
    pytest.param(lambda cls: [cls(F_R, R_SHUNT, 5), (F_R, R_SHUNT, 5)], id='tuple-in-list'),
])
def test_resonator_sum_rejects_non_resonators(helper, cls, method, x, make):
    with pytest.raises(TypeError, match=cls.__name__):
        helper(make(cls), x)


@pytest.mark.parametrize(('cls', 'impedance_helper', 'wake_helper', 'phase'), [
    pytest.param(LongitudinalResonator, get_longitudinal_impedance_from_resonators, get_longitudinal_wake_from_resonators, 1, id='longitudinal'),
    # transverse convention: Z(w) = j * int W(t) exp(-j w t) dt
    pytest.param(TransverseResonator, get_transverse_impedance_from_resonators, get_transverse_wake_from_resonators, 1j, id='transverse'),
])
def test_resonator_sum_wake_and_impedance_are_fourier_pair(cls, impedance_helper, wake_helper, phase):
    resonators = resonators_of(cls)
    t = np.arange(0, max(20 / r.decay_rate for r in resonators), DT)
    f, z = get_impedance_from_wake(t, wake_helper(resonators, t))
    expected = impedance_helper(resonators, f)
    band = (f > 0.1 * F_R) & (f < 5 * F_R)
    np.testing.assert_allclose(phase * z[band], expected[band], atol=1e-4 * R_SHUNT)


def _iddefix_longitudinal_impedance(f, Rs, Q, fr):
    # IDDEFIX convention, re-implemented from its documented formula (as in `test_io_iddefix.py`)
    z = Rs * f * fr / (f * fr + 1j * Q * (f**2 - fr**2))
    return np.where(f > 0, z, 0)


def _iddefix_transverse_impedance(f, Rs, Q, fr):
    # IDDEFIX convention, re-implemented from its documented formula (as in `test_io_iddefix.py`)
    return Rs * fr**2 / (f * fr + 1j * Q * (f**2 - fr**2))


@pytest.mark.parametrize(('plane', 'impedance_helper', 'wake_helper', 'iddefix_impedance'), [
    ('longitudinal', get_longitudinal_impedance_from_resonators, get_longitudinal_wake_from_resonators, _iddefix_longitudinal_impedance),
    ('transverse', get_transverse_impedance_from_resonators, get_transverse_wake_from_resonators, _iddefix_transverse_impedance),
])
def test_resonator_sum_of_iddefix_resonators(plane, impedance_helper, wake_helper, iddefix_impedance):
    resonators = get_resonators_from_iddefix(IDDEFIX_FILES[plane], plane)
    assert len(resonators) == 3

    z = impedance_helper(resonators, F_AXIS)
    # (Rs, Q, fr) as in the files
    expected = sum(iddefix_impedance(F_AXIS, r.R, r.Q, r.f_r) for r in resonators)
    np.testing.assert_allclose(z, expected, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected)))

    w = wake_helper(resonators, T_AXIS)
    expected = sum(r.get_wake_function(T_AXIS) for r in resonators)
    np.testing.assert_allclose(w, expected, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected)))


@pytest.mark.parametrize(('plane', 'helper'), [
    ('longitudinal', get_transverse_impedance_from_resonators),
    ('longitudinal', get_transverse_wake_from_resonators),
    ('transverse', get_longitudinal_impedance_from_resonators),
    ('transverse', get_longitudinal_wake_from_resonators),
])
def test_resonator_sum_rejects_iddefix_resonators_of_other_plane(plane, helper):
    resonators = get_resonators_from_iddefix(IDDEFIX_FILES[plane], plane)
    with pytest.raises(TypeError):
        helper(resonators, F_AXIS)
