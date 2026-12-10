from math import pi, sqrt

import numpy as np
import pytest
from scipy.special import erf, erfcx

from rf_tools.utils import AccuracyWarning
from rf_tools.wake import (
    LongitudinalResonator,
    convolve_wake,
    get_impedance_from_wake,
    get_loss_factor_from_wake,
    get_wake_from_impedance,
)

F_R = 1e9 # Hz
R_SHUNT = 1e3 # Ohm
DT = 1e-12 # s


def wake_time_axis(resonator, start: float = 0.0, dt: float = DT) -> np.ndarray:
    """Time axis long enough for the resonator wake to decay below ~1e-8."""
    decay_time = 1 / resonator.decay_rate
    return np.arange(start, 20 * decay_time, dt)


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


# --- get_loss_factor_from_wake ---

DECAY_RATE = 1 / (3 * STEP_SIGMA) # 1/s


def decaying_wake() -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(0, 40 / DECAY_RATE, STEP_SIGMA / 20)
    w = np.exp(-DECAY_RATE * t)
    w[0] /= 2 # fundamental beam-loading theorem
    return t, w


def decaying_wake_loss_factor(sigma: float) -> float:
    # k = int_0^inf W(tau) g(tau) dtau, g: autocorrelation of the Gaussian bunch (variance 2 sigma^2)
    return erfcx(DECAY_RATE * sigma) / 2


@pytest.mark.parametrize('sigma', [STEP_SIGMA, 3 * STEP_SIGMA, 10 * STEP_SIGMA])
def test_loss_factor_from_wake_function(sigma):
    t, w = decaying_wake()
    k = get_loss_factor_from_wake(t, w, target_sigma=sigma)
    assert k == pytest.approx(decaying_wake_loss_factor(sigma), rel=1e-4)


def test_loss_factor_from_wake_potential_of_shorter_bunch():
    t, w = decaying_wake()
    t1, w1 = convolve_wake(t, w, target_sigma=2 * STEP_SIGMA)
    k = get_loss_factor_from_wake(t1, w1, target_sigma=5 * STEP_SIGMA, wake_sigma=2 * STEP_SIGMA)
    assert k == pytest.approx(decaying_wake_loss_factor(5 * STEP_SIGMA), rel=1e-4)


def test_loss_factor_from_wake_potential_at_target_bunch_length():
    # no convolution required
    t, w = decaying_wake()
    t1, w1 = convolve_wake(t, w, target_sigma=2 * STEP_SIGMA)
    k = get_loss_factor_from_wake(t1, w1, target_sigma=2 * STEP_SIGMA, wake_sigma=2 * STEP_SIGMA)
    assert k == pytest.approx(decaying_wake_loss_factor(2 * STEP_SIGMA), rel=1e-4)


def test_loss_factor_from_wake_rejects_shorter_target_bunch_length():
    t, w = decaying_wake()
    with pytest.raises(ValueError):
        get_loss_factor_from_wake(t, w, target_sigma=STEP_SIGMA, wake_sigma=2 * STEP_SIGMA)
