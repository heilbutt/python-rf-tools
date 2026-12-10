import logging
import re
from pathlib import Path
from typing import Literal, overload

from ..wake import LongitudinalResonator, TransverseResonator

logger = logging.getLogger(__name__) # rf_tools.io.iddefix

__all__ = [
    'IddefixParseError',
    'get_resonators_from_iddefix'
]

# unit of the shunt impedance column in the header written by IDDEFIX `save_resonator_parameters`
_SHUNT_IMPEDANCE_UNITS = {
    'longitudinal': 'Ohm',
    'transverse': 'Ohm/m',
}

_NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
# value, optionally followed by its standard deviation, e.g. `1.2e+03 ± 1.0e+01`
_PARAMETER_CELL = re.compile(rf'({_NUMBER})(?:\s*±\s*{_NUMBER})?')


class IddefixParseError(Exception):
    """Exception raised for errors parsing IDDEFIX resonator parameter files."""


def _get_resonator_parameters_from_iddefix(
    filename: Path | str,
    plane: Literal['longitudinal', 'transverse'],
) -> list[tuple[float, float, float]]:

    rows: list[tuple[float, float, float]] = []

    # IDDEFIX writes UTF-8 (uncertainties are separated by `±`)
    with open(filename, 'r', encoding='utf-8') as fp:
        for line_number, line in enumerate(fp, start=1):
            # dropping empty cells also handles the outer pipes of markdown tables
            cells = [cell.strip() for cell in line.split('|')]
            cells = [cell for cell in cells if cell]

            # blank or separator line
            if all(set(cell) <= set('-:') for cell in cells):
                continue

            # header, e.g. `Resonator | Rs [Ohm] | Q | fr [Hz]`
            if cells[0] == 'Resonator':
                match = re.search(r'Rs\s*\[([^\]]*)\]', line)
                unit = match.group(1).strip() if match else None
                if unit in _SHUNT_IMPEDANCE_UNITS.values() and unit != _SHUNT_IMPEDANCE_UNITS[plane]:
                    file_plane = next(k for k, v in _SHUNT_IMPEDANCE_UNITS.items() if v == unit)
                    raise IddefixParseError(f'Requested {plane} resonators, but `{filename}` appears to hold {file_plane} resonators (shunt impedance in {unit})')
                continue

            # data row, e.g. `1 | Rs | Q | fr`
            if not (len(cells) == 4 and cells[0].isdigit()):
                raise IddefixParseError(f'Could not parse line {line_number} of `{filename}`: `{line.rstrip()}`')
            if int(cells[0]) != len(rows) + 1:
                raise IddefixParseError(f'Expected resonator {len(rows) + 1} in line {line_number} of `{filename}`, but got resonator {cells[0]}')

            values: list[float] = []
            for cell in cells[1:]:
                match = _PARAMETER_CELL.fullmatch(cell)
                if match is None:
                    raise IddefixParseError(f'Could not parse value `{cell}` in line {line_number} of `{filename}`')
                values.append(float(match.group(1))) # uncertainty is discarded
            Rs, Q, fr = values
            rows.append((Rs, Q, fr))

    if not rows:
        raise IddefixParseError(f'No resonator parameters found in `{filename}`')

    logger.debug(f'Found {len(rows)} {plane} resonators in `{filename}`')

    return rows # (Rs, Q, fr) in (Ohm or Ohm/m, dimensionless, Hz)


def _get_resonator[T: (LongitudinalResonator, TransverseResonator)](
    cls: type[T],
    row: tuple[float, float, float], # (Rs, Q, fr)
    number: int, # 1-based, as in the file
    filename: Path | str,
) -> T:

    # IDDEFIX and `rf_tools` share the resonator conventions (impedance, wake, units),
    # only the parameter order differs: IDDEFIX (Rs, Q, fr) <-> rf_tools (f_r, R, Q)
    Rs, Q, fr = row
    try:
        return cls(f_r=fr, R=Rs, Q=Q)
    except ValueError as e: # e.g. Q <= 0
        raise IddefixParseError(f'Invalid parameters of resonator {number} in `{filename}`: {e}') from e


@overload
def get_resonators_from_iddefix(
    filename: Path | str,
    plane: Literal['longitudinal'],
) -> list[LongitudinalResonator]:
    ...

@overload
def get_resonators_from_iddefix(
    filename: Path | str,
    plane: Literal['transverse'],
) -> list[TransverseResonator]:
    ...

def get_resonators_from_iddefix(
    filename: Path | str,
    plane: Literal['longitudinal', 'transverse'],
) -> list[LongitudinalResonator] | list[TransverseResonator]:

    if plane not in _SHUNT_IMPEDANCE_UNITS:
        raise ValueError(f'Plane must be `longitudinal` or `transverse`, but got `{plane}`')

    rows = _get_resonator_parameters_from_iddefix(filename, plane)

    if plane == 'longitudinal':
        return [_get_resonator(LongitudinalResonator, row, n, filename) for n, row in enumerate(rows, start=1)]
    return [_get_resonator(TransverseResonator, row, n, filename) for n, row in enumerate(rows, start=1)]
