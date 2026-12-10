import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import pi, sqrt

import numpy as np

from ..utils import AccuracyWarning, Complex1dArray, Real1dArray

__all__ = [
    'LongitudinalResonator',
    'TransverseResonator',
    'get_longitudinal_impedance_from_resonators',
    'get_longitudinal_wake_from_resonators',
    'get_transverse_impedance_from_resonators',
    'get_transverse_wake_from_resonators'
]

# threshold for `AccuracyWarning`: validity of the short-bunch loss factor approximation
_MAX_OMEGA_SIGMA_SHORT_BUNCH = 0.1


@dataclass(frozen=True)
class _Resonator:

    f_r: float # Hz
    R: float # Ohm, Ohm/m, ...
    Q: float # dimensionless

    def __post_init__(self) -> None:
        # Q < 0.5 is overdamped, Q = 0.5 critically damped
        if not self.Q > 0: # also rejects NaN
            raise ValueError(f'For valid resonator model, quality factor must be positive, but instead got {self.Q}')

    @property
    def omega_r(self) -> float:
        return 2 * pi * self.f_r # rad/s

    @property
    def R_over_Q(self) -> float:
        return self.R / self.Q # same unit as shunt impedance

    @property
    def alpha(self) -> float:
        return self.omega_r / 2 / self.Q # 1/s

    @property
    def Q_reduced(self) -> float:
        self._check_not_overdamped('Q_reduced')
        return sqrt(self.Q**2 - 0.25) # dimensionless

    @property
    def omega_reduced(self) -> float:
        self._check_not_overdamped('omega_reduced')
        return self.omega_r * sqrt(1 - 0.25 / self.Q**2) # rad/s

    @property
    def decay_rate(self) -> float:
        # slowest exponential decay rate of the wake function
        if self.Q >= 0.5:
            return self.alpha # 1/s
        # overdamped: alpha - sqrt(alpha^2 - omega_r^2), written without cancellation
        return self.omega_r**2 / (self.alpha + sqrt(self.alpha**2 - self.omega_r**2)) # 1/s

    def _check_not_overdamped(self, name: str) -> None:
        if self.Q < 0.5:
            raise ValueError(f'`{name}` is imaginary for an overdamped (Q < 0.5) resonator, which has no oscillation frequency, but got Q = {self.Q}')

    @staticmethod
    def _check_wake_length(wake_length: float) -> None:
        if not wake_length >= 0: # also rejects NaN
            raise ValueError(f'Wake length must not be negative, but instead got {wake_length}')

    def _get_damped_terms(
        self,
        t: Real1dArray # s
    ) -> tuple[Real1dArray, Real1dArray]:
        """Damped oscillator terms valid for all Q > 0.

        Returns c(t) = exp(-alpha t) cos(omega_reduced t) and
        s(t) = exp(-alpha t) sin(omega_reduced t) / omega_reduced, continued analytically
        to the critically damped (Q = 0.5) and overdamped (Q < 0.5) case.
        Both are evaluated at max(t, 0).
        """

        t = np.maximum(t, 0) # avoids overflow of the exponentials at negative times

        if self.Q >= 0.5: # underdamped, critically damped via sin(omega t) / omega -> t
            omega = self.omega_r * sqrt(1 - 0.25 / self.Q**2) # rad/s
            envelope = np.exp(-self.alpha * t)
            return (
                envelope * np.cos(omega * t),
                envelope * t * np.sinc(omega * t / pi) # s
            )

        # overdamped: cos -> cosh, sin(omega t) / omega -> sinh(d t) / d
        d = self.omega_r * sqrt(0.25 / self.Q**2 - 1) # 1/s
        slow = np.exp(-self.decay_rate * t) # exp(-(alpha - d) t)
        m = -np.expm1(-2 * d * t) # 1 - exp(-2 d t)
        return (
            slow * (1 - m / 2),
            slow * m / (2 * d) # s
        )


class LongitudinalResonator(_Resonator):

    def get_loss_factor(
        self,
        sigma: float = 0 # s
    ) -> float:

        # short-bunch expansion with W(0+) = omega_r R/Q and W'(0+) = -2 alpha W(0+), valid for all Q
        # coefficient 2/sqrt(pi) from the Gaussian autocorrelation (variance 2 sigma^2), previously 2/pi
        # next order scales with (omega_r sigma)^2 for Q >> 1 and (omega_r sigma / Q)^2 for Q << 1
        omega_sigma = self.omega_r * sigma * max(1, 1 / self.Q)
        if omega_sigma > _MAX_OMEGA_SIGMA_SHORT_BUNCH:
            warnings.warn(
                f'Loss factor calculation valid for short bunches with omega_r * sigma * max(1, 1/Q) << 1, but got {omega_sigma:.2f}',
                AccuracyWarning, stacklevel=2
            )

        return self.omega_r / 2 * self.R_over_Q * (
            1 - 2 / sqrt(pi) * self.omega_r * sigma / self.Q
        ) # V/C

    def get_impedance(
        self,
        f: Real1dArray,
        wake_length: float | None = None # s
    ) -> Complex1dArray:

        if any(f < 0):
            raise NotImplementedError('Impedance calculation implemented for positive frequencies only')

        omega = 2 * pi * f # rad/s

        if wake_length is None: # fully decayed wake
            mask = omega > 0 # mask out DC part
            z = np.zeros_like(omega, dtype=complex)
            z[mask] = self.R / (
                1 + 1j * self.Q * (
                    omega[mask] / self.omega_r - self.omega_r / omega[mask]
                )
            )

        else: # finite wake length, partially decayed: exact transform of the wake truncated at `wake_length`
            self._check_wake_length(wake_length)
            c_T, s_T = self._get_damped_terms(np.array([wake_length]))
            exp_term = np.exp(-1j * omega * wake_length)
            # non-zero and real at DC: omega_r R/Q s(T)
            z = self.omega_r * self.R_over_Q * (
                1j * omega * (1 - exp_term * c_T)
                + (self.omega_r**2 + 1j * self.alpha * omega) * exp_term * s_T
            ) / (self.omega_r**2 - omega**2 + 2j * self.alpha * omega)

        return z # Ohm (or whatever unit of shunt impedance was)

    def get_wake_function(
        self,
        t: Real1dArray,
        zero_time_tolerance: float = 1e-15 # s
    ) -> Real1dArray:

        c, s = self._get_damped_terms(t)
        w = self.omega_r * self.R_over_Q * (c - self.alpha * s)

        # causal wake function
        w[t <= -zero_time_tolerance] = 0
        # fundamental beam-loading theorem
        w[np.abs(t) < zero_time_tolerance] /= 2

        return w # V/C (or whatever unit of shunt impedance was)


class TransverseResonator(_Resonator):

    def get_impedance(
        self,
        f: Real1dArray,
        wake_length: float | None = None # s
    ) -> Complex1dArray:

        if any(f < 0):
            raise NotImplementedError('Impedance calculation implemented for positive frequencies only')

        if wake_length is not None: # finite wake length, partially decayed: exact transform of the wake truncated at `wake_length`
            omega = 2 * pi * f # rad/s
            self._check_wake_length(wake_length)
            c_T, s_T = self._get_damped_terms(np.array([wake_length]))
            exp_term = np.exp(-1j * omega * wake_length)
            # at DC: j R/Q (1 - c(T) - alpha s(T))
            return 1j * self.omega_r**2 * self.R_over_Q * (
                1 - exp_term * (c_T + (self.alpha + 1j * omega) * s_T)
            ) / (self.omega_r**2 - omega**2 + 2j * self.alpha * omega) # Ohm (or whatever unit of shunt impedance was)

        # fully decayed wake
        z = np.zeros_like(f, dtype=complex)
        mask = f > 0 # mask out DC part
        z[mask] = self.f_r / f[mask] * self.R / (
            1 + 1j * self.Q * (
                f[mask] / self.f_r
                - self.f_r / f[mask]
            )
        )
        z[~mask] = 1j * self.R_over_Q

        return z # Ohm (or whatever unit of shunt impedance was)

    def get_wake_function(
        self,
        t: Real1dArray,
        zero_time_tolerance: float = 1e-15 # s
    ) -> Real1dArray:

        _, s = self._get_damped_terms(t)
        w = self.omega_r**2 * self.R_over_Q * s

        # causal wake function
        w[t <= -zero_time_tolerance] = 0

        return w # V/C/m (or whatever unit of shunt impedance was)


def _sum_over_resonators[T: (LongitudinalResonator, TransverseResonator)](
    cls: type[T],
    resonators: T | Iterable[T],
    evaluate: Callable[[T], np.ndarray],
    x: Real1dArray, # Hz or s, axis of the result
    dtype: type[float] | type[complex],
) -> np.ndarray:

    # both planes share an interface, so a wrong plane would otherwise silently give wrong units
    if isinstance(resonators, cls):
        return evaluate(resonators)
    if not isinstance(resonators, Iterable): # including a resonator of the other plane
        raise TypeError(f'Expected a `{cls.__name__}` or an iterable of them, but got `{type(resonators).__name__}`')

    # check all before evaluating any, consumes a generator only once
    resonators = list(resonators)
    for number, r in enumerate(resonators):
        if not isinstance(r, cls):
            raise TypeError(f'Expected only `{cls.__name__}` resonators, but element {number} is `{type(r).__name__}`')

    # linear superposition, zero for no resonators
    total = np.zeros(np.shape(x), dtype=dtype)
    for r in resonators:
        total += evaluate(r)

    return total


def get_longitudinal_impedance_from_resonators(
    resonators: LongitudinalResonator | Iterable[LongitudinalResonator],
    f: Real1dArray, # Hz
    wake_length: float | None = None # s
) -> Complex1dArray:

    return _sum_over_resonators(
        LongitudinalResonator, resonators,
        lambda r: r.get_impedance(f, wake_length=wake_length),
        f, complex
    ) # Ohm (or whatever unit of shunt impedance was)


def get_transverse_impedance_from_resonators(
    resonators: TransverseResonator | Iterable[TransverseResonator],
    f: Real1dArray, # Hz
    wake_length: float | None = None # s
) -> Complex1dArray:

    return _sum_over_resonators(
        TransverseResonator, resonators,
        lambda r: r.get_impedance(f, wake_length=wake_length),
        f, complex
    ) # Ohm/m (or whatever unit of shunt impedance was)


def get_longitudinal_wake_from_resonators(
    resonators: LongitudinalResonator | Iterable[LongitudinalResonator],
    t: Real1dArray, # s
    zero_time_tolerance: float = 1e-15 # s
) -> Real1dArray:

    return _sum_over_resonators(
        LongitudinalResonator, resonators,
        lambda r: r.get_wake_function(t, zero_time_tolerance=zero_time_tolerance),
        t, float
    ) # V/C (or whatever unit of shunt impedance was)


def get_transverse_wake_from_resonators(
    resonators: TransverseResonator | Iterable[TransverseResonator],
    t: Real1dArray, # s
    zero_time_tolerance: float = 1e-15 # s
) -> Real1dArray:

    return _sum_over_resonators(
        TransverseResonator, resonators,
        lambda r: r.get_wake_function(t, zero_time_tolerance=zero_time_tolerance),
        t, float
    ) # V/C/m (or whatever unit of shunt impedance was)
