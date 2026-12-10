from pathlib import Path

import numpy as np
import pytest

from rf_tools.io.iddefix import IddefixParseError, get_resonators_from_iddefix
from rf_tools.wake import LongitudinalResonator, TransverseResonator

# written in the format of IDDEFIX `save_resonator_parameters` (0.4.0)
DATA = Path(__file__).parent / 'data'
LONGITUDINAL_FILE = DATA / 'iddefix_resonators_longitudinal.txt'
TRANSVERSE_FILE = DATA / 'iddefix_resonators_transverse.txt' # with uncertainties

# (Rs, Q, fr) as in the files
PARAMETERS = [(1234.5, 0.3, 1.2e9), (500.0, 0.5, 2.5e9), (87.65, 42.0, 3.1e8)]

ROWS = [
    '1 | 1.2345000000000000e+03 | 2.9999999999999999e-01 | 1.2000000000000000e+09',
    '2 | 5.0000000000000000e+02 | 5.0000000000000000e-01 | 2.5000000000000000e+09',
]
SEPARATOR = '----------|-------------|---|--------'
CLASSES = {'longitudinal': LongitudinalResonator, 'transverse': TransverseResonator}


def write(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / 'resonators.txt'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


@pytest.mark.parametrize(('filename', 'plane'), [
    (LONGITUDINAL_FILE, 'longitudinal'),
    (TRANSVERSE_FILE, 'transverse'),
])
def test_iddefix_file(filename, plane):
    resonators = get_resonators_from_iddefix(filename, plane)
    assert len(resonators) == len(PARAMETERS)
    for r, (Rs, Q, fr) in zip(resonators, PARAMETERS):
        assert type(r) is CLASSES[plane]
        # full precision round trip
        assert r.R == Rs
        assert r.Q == Q
        assert r.f_r == fr


@pytest.mark.parametrize(('filename', 'plane'), [
    (LONGITUDINAL_FILE, 'transverse'),
    (TRANSVERSE_FILE, 'longitudinal'),
])
def test_iddefix_plane_mismatch(filename, plane):
    with pytest.raises(IddefixParseError, match='appears to hold'):
        get_resonators_from_iddefix(filename, plane)


def test_iddefix_accepts_str_filename():
    resonators = get_resonators_from_iddefix(str(LONGITUDINAL_FILE), 'longitudinal')
    assert resonators == get_resonators_from_iddefix(LONGITUDINAL_FILE, 'longitudinal')


@pytest.mark.parametrize('plane', ['longitudinal', 'transverse'])
def test_iddefix_without_header(tmp_path, plane):
    resonators = get_resonators_from_iddefix(write(tmp_path, *ROWS), plane)
    assert [(r.R, r.Q, r.f_r) for r in resonators] == PARAMETERS[:2]


@pytest.mark.parametrize('plane', ['longitudinal', 'transverse'])
def test_iddefix_markdown_display_table(tmp_path, plane):
    # format of IDDEFIX `display_resonator_parameters(to_markdown=True)`, which does not state the plane
    path = write(
        tmp_path,
        '',
        '| Resonator | Rs [Ohm/m or Ohm] | Q | fr [Hz] |',
        '|-----------|-------------------|---|---------|',
        '| 1 | 1234.50 | 0.30 | 1.20e+09 |',
        '| 2 | 500.00 | 0.50 | 2.50e+09 |',
    )
    resonators = get_resonators_from_iddefix(path, plane)
    assert [(r.R, r.Q, r.f_r) for r in resonators] == PARAMETERS[:2]


@pytest.mark.parametrize('plane', ['longitudinal', 'transverse'])
def test_iddefix_console_display_table(tmp_path, plane):
    # layout of IDDEFIX `display_resonator_parameters()`: centered cells, dash-only separator lines
    path = write(
        tmp_path,
        '-' * 60,
        ' Resonator|   Rs [Ohm/m or Ohm]    |        Q         |         fr [Hz]',
        '-' * 60,
        '    1     |        1234.50         |       0.30       |        1.20e+09',
        '    2     |         500.00         |       0.50       |        2.50e+09',
        '-' * 60,
    )
    resonators = get_resonators_from_iddefix(path, plane)
    assert [(r.R, r.Q, r.f_r) for r in resonators] == PARAMETERS[:2]


@pytest.mark.parametrize('header', [
    pytest.param('Resonator | Shunt impedance | Q | fr', id='no-unit'),
    pytest.param('| Resonator | Rs [Ohm] | Q | fr [Hz] |', id='markdown-with-unit'),
])
@pytest.mark.parametrize('separator', [SEPARATOR, '|:---|---:|:---:|---|'])
def test_iddefix_header_variants(tmp_path, header, separator):
    resonators = get_resonators_from_iddefix(write(tmp_path, header, separator, *ROWS), 'longitudinal')
    assert [(r.R, r.Q, r.f_r) for r in resonators] == PARAMETERS[:2]


@pytest.mark.parametrize('plane', ['longitudinal', 'transverse'])
def test_iddefix_crlf_line_endings(tmp_path, plane):
    path = tmp_path / 'resonators.txt'
    text = LONGITUDINAL_FILE.read_text(encoding='utf-8').replace('Rs [Ohm]', f'Rs [{"Ohm" if plane == "longitudinal" else "Ohm/m"}]')
    path.write_bytes(text.replace('\n', '\r\n').encode('utf-8'))
    resonators = get_resonators_from_iddefix(path, plane)
    assert [(r.R, r.Q, r.f_r) for r in resonators] == PARAMETERS


def test_iddefix_negative_shunt_impedance(tmp_path):
    path = write(tmp_path, '1 | -1.0000000000000000e+01 | 2.0000000000000000e+00 | 1.0000000000000000e+09')
    (r,) = get_resonators_from_iddefix(path, 'longitudinal')
    assert r.R == -10


@pytest.mark.parametrize('lines', [
    pytest.param(ROWS[::-1], id='non-consecutive-numbering'),
    pytest.param([ROWS[0], '3 | 1.0 | 2.0 | 3.0'], id='skipped-number'),
    pytest.param(['1 | 1.0 | 2.0'], id='too-few-cells'),
    pytest.param(['1 | 1.0 | 2.0 | 3.0 | 4.0'], id='too-many-cells'),
    pytest.param([ROWS[0], 'garbage'], id='garbage-line'),
    pytest.param(['1 | 1.0 | abc | 3.0'], id='invalid-value'),
    pytest.param(['1 | 1.0 ± | 2.0 | 3.0'], id='invalid-uncertainty'),
    pytest.param([], id='empty'),
    pytest.param(['Resonator | Rs [Ohm] | Q | fr [Hz]', SEPARATOR], id='header-only'),
    pytest.param(['1 | 1.0 | 0.0 | 1.0e+09'], id='zero-q'),
    pytest.param(['1 | 1.0 | -2.0 | 1.0e+09'], id='negative-q'),
])
def test_iddefix_parse_errors(tmp_path, lines):
    with pytest.raises(IddefixParseError):
        get_resonators_from_iddefix(write(tmp_path, *lines), 'longitudinal')


def test_iddefix_parse_error_names_resonator(tmp_path):
    with pytest.raises(IddefixParseError, match='resonator 2'):
        get_resonators_from_iddefix(write(tmp_path, ROWS[0], '2 | 1.0 | 0.0 | 1.0e+09'), 'longitudinal')


def test_iddefix_rejects_unknown_plane():
    with pytest.raises(ValueError):
        get_resonators_from_iddefix(LONGITUDINAL_FILE, 'vertical') # type: ignore[call-overload]


def _iddefix_longitudinal_impedance(f, Rs, Q, fr):
    # IDDEFIX convention, re-implemented from its documented formula
    z = Rs * f * fr / (f * fr + 1j * Q * (f**2 - fr**2))
    return np.where(f > 0, z, 0)


def _iddefix_transverse_impedance(f, Rs, Q, fr):
    # IDDEFIX convention, re-implemented from its documented formula
    return Rs * fr**2 / (f * fr + 1j * Q * (f**2 - fr**2))


@pytest.mark.parametrize(('filename', 'plane', 'impedance'), [
    (LONGITUDINAL_FILE, 'longitudinal', _iddefix_longitudinal_impedance),
    (TRANSVERSE_FILE, 'transverse', _iddefix_transverse_impedance),
])
def test_iddefix_impedance_convention(filename, plane, impedance):
    # no conversion of the parameters is needed: impedances agree, including transverse DC (j Rs/Q)
    f = np.linspace(0, 5e9, 1001)
    resonators = get_resonators_from_iddefix(filename, plane)
    z = sum(r.get_impedance(f) for r in resonators)
    expected = sum(impedance(f, *p) for p in PARAMETERS)
    np.testing.assert_allclose(z, expected, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected)))
