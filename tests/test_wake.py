from dataclasses import FrozenInstanceError
from math import pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erf

from rf_tools.beam import GaussianBunch
from rf_tools.utils import AccuracyWarning
from rf_tools.wake import (
    LongitudinalResonator, TransverseResonator, convolve_wake,
    get_impedance_from_wake, get_wake_from_impedance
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


# --- wake <-> impedance transforms ---

def test_impedance_from_wake_rejects_non_equidistant_time():
    t = np.array([0.0, 1.0, 3.0]) * DT
    with pytest.raises(ValueError):
        get_impedance_from_wake(t, np.ones(3))


def test_impedance_from_wake_is_independent_of_start_time():
    r = LongitudinalResonator(F_R, R_SHUNT, 50)
    t = wake_time_axis(r)
    w = r.get_wake_function(t)
    w_shifted = r.get_wake_function(t - 1e-9)
    _, z = get_impedance_from_wake(t, w)
    _, z_shifted = get_impedance_from_wake(t - 1e-9, w_shifted)
    np.testing.assert_allclose(z_shifted, z, atol=1e-6 * R_SHUNT)


def test_impedance_from_wake_oversampling_refines_frequency_axis():
    r = LongitudinalResonator(F_R, R_SHUNT, 50)
    t = wake_time_axis(r)
    w = r.get_wake_function(t)
    f1, _ = get_impedance_from_wake(t, w)
    f4, z = get_impedance_from_wake(t, w, oversampling=4)
    assert f4[1] == pytest.approx(f1[1] / 4)
    expected = r.get_impedance(f4)
    band = (f4 > 0.1 * F_R) & (f4 < 5 * F_R)
    np.testing.assert_allclose(z[band], expected[band], atol=1e-4 * R_SHUNT)


def test_impedance_from_wake_potential_normalized_by_bunch_spectrum():
    r = LongitudinalResonator(F_R, R_SHUNT, 50)
    sigma = 50e-12 # s
    t = wake_time_axis(r)
    w = r.get_wake_function(t)
    t_potential, w_potential = convolve_wake(t, w, target_sigma=sigma)
    # cutoff removes frequencies where the bunch spectrum vanishes
    f, z = get_impedance_from_wake(
        t_potential, w_potential, sigma=sigma, cutoff_sigma=4
    )
    expected = r.get_impedance(f)
    band = (f > 0.1 * F_R) & (f < 5 * F_R)
    np.testing.assert_allclose(z[band], expected[band], atol=1e-3 * R_SHUNT)


def test_impedance_from_wake_cutoff_requires_bunch_sigma():
    t = np.arange(10) * DT
    with pytest.raises(ValueError):
        get_impedance_from_wake(t, np.ones(10), cutoff_sigma=3)


@pytest.mark.parametrize('cutoff', [2, 4])
def test_impedance_from_wake_cutoff_by_bunch_sigma(cutoff):
    # cutoff where omega * sigma = cutoff, i.e. the bunch spectrum has dropped to exp(-cutoff^2 / 2)
    r = LongitudinalResonator(F_R, R_SHUNT, 50)
    sigma = 50e-12 # s
    t = wake_time_axis(r)
    t_potential, w_potential = convolve_wake(t, r.get_wake_function(t), target_sigma=sigma)
    f, z = get_impedance_from_wake(
        t_potential, w_potential, sigma=sigma, cutoff_sigma=cutoff
    )
    f_cutoff = cutoff / (2 * pi * sigma)
    assert f[-1] <= f_cutoff < f[-1] + (f[1] - f[0])
    assert np.all(np.isfinite(z))


@pytest.mark.parametrize('num_samples', [1000, 1001])
@pytest.mark.parametrize('t_start', [0.0, -0.3e-9, 0.2e-9])
def test_wake_impedance_roundtrip(num_samples, t_start):
    rng = np.random.default_rng(42)
    t = t_start + DT * np.arange(num_samples)
    w = rng.normal(size=num_samples)
    f, z = get_impedance_from_wake(t, w)
    t_back, w_back = get_wake_from_impedance(f, z, t_start=t_start)
    # an odd number of samples is padded with one zero
    np.testing.assert_allclose(t_back[:num_samples], t, rtol=0, atol=1e-6 * DT)
    np.testing.assert_allclose(w_back[:num_samples], w, atol=1e-12)
    np.testing.assert_allclose(w_back[num_samples:], 0, atol=1e-12)


def test_impedance_wake_roundtrip():
    rng = np.random.default_rng(42)
    f = np.arange(501) * 1e6
    z = rng.normal(size=501) + 1j * rng.normal(size=501)
    # DC and Nyquist bins of a real signal are real
    z[[0, -1]] = z[[0, -1]].real
    t, w = get_wake_from_impedance(f, z)
    f_back, z_back = get_impedance_from_wake(t, w)
    np.testing.assert_allclose(f_back, f)
    np.testing.assert_allclose(z_back, z, atol=1e-12)


def test_wake_from_impedance_oversampling_refines_time_axis():
    f = np.arange(501) * 1e6
    z = LongitudinalResonator(100e6, R_SHUNT, 5).get_impedance(f)
    t1, _ = get_wake_from_impedance(f, z)
    t4, _ = get_wake_from_impedance(f, z, oversampling=4)
    assert len(t4) == 4 * len(t1)
    assert t4[1] == pytest.approx(t1[1] / 4)


@pytest.mark.parametrize('Q', [0.3, 0.5, 5])
def test_wake_from_impedance_matches_resonator_wake(Q):
    r = LongitudinalResonator(F_R, R_SHUNT, Q)
    f = np.arange(0, 200 * F_R, 1e6)
    z = r.get_impedance(f)
    t, w = get_wake_from_impedance(f, z)
    assert t[0] == 0
    assert t[1] - t[0] == pytest.approx(1 / (2 * f[-1]))
    expected = r.get_wake_function(t)
    # away from the discontinuity at t = 0
    window = (t > 0.1e-9) & (t < 10e-9)
    np.testing.assert_allclose(w[window], expected[window], atol=1e-2 * r.omega_r * r.R_over_Q)


@pytest.mark.parametrize('f', [
    np.array([1.0, 2.0, 3.0]),
    np.array([0.0, 1.0, 3.0]),
], ids=['not-starting-at-zero', 'non-equidistant'])
def test_wake_from_impedance_rejects_invalid_frequency_axis(f):
    with pytest.raises(ValueError):
        get_wake_from_impedance(f, np.ones(3, dtype=complex))


# --- convolve_wake ---

STEP_SIGMA = 10e-12 # s


def step_wake() -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(-50 * STEP_SIGMA, 50 * STEP_SIGMA, STEP_SIGMA / 20)
    return t, (t >= 0).astype(float)


def gaussian_step_response(t: np.ndarray, sigma: float) -> np.ndarray:
    return 0.5 * (1 + erf(t / (sqrt(2) * sigma)))


def test_convolve_wake_step_gives_error_function():
    t, w = step_wake()
    t_conv, w_conv = convolve_wake(t, w, target_sigma=3 * STEP_SIGMA)
    assert len(t_conv) == len(w_conv)
    np.testing.assert_allclose(np.diff(t_conv), t[1] - t[0])
    # only compare where the convolution is not affected by the finite input window
    window = np.abs(t_conv) < 20 * STEP_SIGMA
    np.testing.assert_allclose(
        w_conv[window], gaussian_step_response(t_conv[window], 3 * STEP_SIGMA), atol=5e-3
    )


def test_convolve_wake_from_finite_bunch_length():
    t, w = step_wake()
    t1, w1 = convolve_wake(t, w, target_sigma=3 * STEP_SIGMA)
    t2, w2 = convolve_wake(t1, w1, target_sigma=5 * STEP_SIGMA, wake_sigma=3 * STEP_SIGMA)
    window = np.abs(t2) < 20 * STEP_SIGMA
    np.testing.assert_allclose(
        w2[window], gaussian_step_response(t2[window], 5 * STEP_SIGMA), atol=5e-3
    )


def test_convolve_wake_warns_on_coarse_sampling():
    t, w = step_wake()
    with pytest.warns(AccuracyWarning, match='too coarse'):
        convolve_wake(t[::40], w[::40], target_sigma=2 * STEP_SIGMA)


def test_convolve_wake_rejects_invalid_input():
    t, w = step_wake()
    with pytest.raises(ValueError):
        convolve_wake(t, w, target_sigma=STEP_SIGMA, wake_sigma=STEP_SIGMA)
    with pytest.raises(ValueError):
        convolve_wake(np.array([0.0, 1.0, 3.0]) * DT, np.ones(3), target_sigma=STEP_SIGMA)
