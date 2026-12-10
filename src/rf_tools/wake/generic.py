import logging
from math import ceil, pi, sqrt

import numpy as np
from scipy.constants import c
from scipy.signal import fftconvolve

from ..beam import GaussianBunch
from ..utils import Complex1dArray, Real1dArray, _get_uniform_step

logger = logging.getLogger(__name__) # rf_tools.wake.generic

__all__ = [
    'convolve_wake',
    'get_impedance_from_wake',
    'get_loss_factor_from_wake',
    'get_wake_from_impedance'
]


def get_impedance_from_wake(
    t: Real1dArray, # s
    w: Real1dArray, # V/C/m^n, n=(2p) for longitudinal, n=(2p-1) for transverse
    oversampling: float = 1,
    sigma: float | None = None, # s
    cutoff_sigma: float | None = None,
) -> tuple[Real1dArray, Complex1dArray]:

    dt = _get_uniform_step(t)

    # even number of samples, so that `get_wake_from_impedance` is the exact inverse
    num_samples = 2 * ceil(len(t) * oversampling / 2)
    f = np.fft.rfftfreq(num_samples, d=dt) # Hz

    # convention: positive wake is decelerating <-> positive impedance
    z = np.fft.rfft(w, n=num_samples) * dt # Ohm/m^n

    # correct for non-zero start time
    z *= np.exp(-2j * pi * f * t[0])

    # cutoff before normalization, avoids division by the vanishing bunch spectrum
    if cutoff_sigma is not None:
        if sigma is None:
            raise ValueError('Cannot cutoff by bunch sigma if `sigma` is not provided')

        # in angular frequency, the gaussian bunch spectrum has rms width 1/sigma
        f_cutoff = cutoff_sigma / (2 * pi * sigma) # Hz
        mask = f <= f_cutoff
        f = f[mask]
        z = z[mask]

    # normalize by bunch spectrum if bunch length is provided
    if sigma is not None:
        z /= GaussianBunch(charge=1, sigma=sigma).get_form_factor(f) # Ohm/m^n

    return (
        f, # Hz
        z # Ohm/m^n, n=(2p) for longitudinal, n=(2p-1) for transverse
    )


def get_wake_from_impedance(
    f: Real1dArray, # Hz
    z: Complex1dArray, # Ohm/m^n
    oversampling: float = 1,
    t_start: float = 0, # s
) -> tuple[Real1dArray, Real1dArray]:

    if not f[0] == 0:
        raise ValueError('Frequency axis must start at 0 Hz and contain positive frequencies only')

    df = _get_uniform_step(f)

    # inverse of `get_impedance_from_wake`, which uses an even number of time samples
    num_samples = 2 * ceil((len(f) - 1) * oversampling)
    dt = 1 / (num_samples * df) # s
    t = t_start + dt * np.arange(num_samples) # s

    # convention: positive wake is decelerating <-> positive impedance
    # undo start time correction of `get_impedance_from_wake`
    w = np.fft.irfft(
        z * np.exp(2j * pi * f * t_start), n=num_samples
    ) / dt # V/C/m^n

    return (
        t, # s
        w # V/C/m^n, n=(2p) for longitudinal, n=(2p-1) for transverse
    )


def convolve_wake(
    t: Real1dArray, # s
    w: Real1dArray, # V/C (typically)
    target_sigma: float, # s
    wake_sigma: float = 0 # s
) -> tuple[Real1dArray, Real1dArray]:

    dt = _get_uniform_step(t)

    if not target_sigma > wake_sigma:
        raise ValueError('Can only increase wake bunch length through convolution')

    bunch = GaussianBunch(
        charge=1,
        sigma=sqrt(target_sigma**2 - wake_sigma**2)
    )
    bunch._check_sampling(dt=dt)
    t_bunch = bunch._get_internal_time_array(dt=dt)
    bunch_profile = bunch.get_profile(t_bunch)

    logger.info(f'Convolving wake: input sigma = {wake_sigma*1e9:.2f} ns ({wake_sigma*c*1e3:.2f} mm), output sigma = {target_sigma*1e9:.2f} ns ({target_sigma*c*1e3:.2f} mm)')

    w_convolved = fftconvolve(w, bunch_profile, mode='full') * dt
    t_convolved = t[0] + t_bunch[0] + np.arange(len(w_convolved)) * dt

    return (
        t_convolved, # s
        w_convolved # V/C (same unit as wake array)
    )


def get_loss_factor_from_wake(
    t: Real1dArray, # s
    w: Real1dArray, # V/C (typically)
    target_sigma: float, # s
    wake_sigma: float = 0 # s
) -> float:

    # wake potential of a Gaussian bunch with `target_sigma`
    if target_sigma == wake_sigma: # already at the target bunch length
        t_potential, w_potential = t, w
    else:
        t_potential, w_potential = convolve_wake(
            t, w, target_sigma=target_sigma, wake_sigma=wake_sigma
        )

    # convention: positive wake is decelerating <-> positive loss factor
    k = GaussianBunch(charge=1, sigma=target_sigma).get_loss_factor(t_potential, w_potential)

    return k # V/C (same unit as wake array)
