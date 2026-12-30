import math

import pytest

from aftershock.ingest.finite_fault import COLUMNS, download_fsp, parse_fsp

SINGLE = """\
% Mech : STRK = 293  DIP = 7  RAKE = 108  Htop = 4.33 km
% Invs : Nx = 2  Nz = 1  Fmin = 0.002 Hz  Fmax = 1 Hz
% Invs : Dx = 8.4 km  Dz = 7 km
% LAT LON X==EW Y==NS Z SLIP RAKE TRUP RISE SF_MOMENT
%-----------------
 26.9372   85.6590   98.6876 -135.4359   4.7630  0.0703  109.8932  73.8000  1.0000  1.37e+17
 26.9667   85.5800   90.8302 -132.2166   4.7630  0.0964  118.3574  72.4000  4.0000  1.87e+17
"""

MULTI = """\
% Mech : STRK = 28 DIP = 85.0 RAKE = -1  Htop = 1.88 km
% Invs : Dx = 5 km  Dz = 5 km
% SEGMENT # 1: STRIKE = 28 deg DIP = 85.0 deg
% LAT LON X==EW Y==NS Z SLIP RAKE TRUP RISE SF_MOMENT
  37.4479   37.2030   17.1619   21.0489   38.9049   0.0078  348.9904  12.8388   25.5000  1.03e+16
% SEGMENT # 2: STRIKE = 60 deg DIP = 85 deg
% LAT LON X==EW Y==NS Z SLIP RAKE TRUP RISE SF_MOMENT
  38.1000   38.6000   1.0   2.0   10.0   11.2122  5.0  1.0   2.0  1.0e+19
"""


def test_single_segment_takes_mech_line():
    df = parse_fsp(SINGLE)
    assert list(df.columns) == COLUMNS
    assert len(df) == 2
    row = df.iloc[0]
    assert (row.strike, row.dip, row.length, row.width) == (293.0, 7.0, 8.4, 7.0)
    assert (row.lat, row.lon, row.depth, row.slip) == (26.9372, 85.659, 4.763, 0.0703)
    assert row.rake == pytest.approx(109.8932)


def test_segment_headers_override_strike_and_dip():
    df = parse_fsp(MULTI)
    assert df.segment.tolist() == [1, 2]
    assert df.strike.tolist() == [28.0, 60.0]
    assert df.dip.tolist() == [85.0, 85.0]
    assert df.slip.iloc[1] == 11.2122


def test_missing_patch_size_is_an_error():
    with pytest.raises(ValueError):
        parse_fsp(SINGLE.replace("% Invs : Dx = 8.4 km  Dz = 7 km\n", ""))


@pytest.mark.network
@pytest.mark.parametrize(
    ("event_id", "n_patches", "mw"),
    [("us20002926", 552, 7.8), ("us6000jllz", 648, 7.8)],  # Nepal 2015, Türkiye 2023
)
def test_real_slip_models_parse_and_carry_the_right_moment(event_id, n_patches, mw, tmp_path):
    df = parse_fsp(download_fsp(event_id, cache_dir=tmp_path).read_text())
    assert len(df) == n_patches
    # Moment from slip x area with a crustal rigidity of 30 GPa must land near the event Mw.
    m0 = (3.0e10 * df.slip * df.length * df.width * 1e6).sum()
    assert (2 / 3) * (math.log10(m0) - 9.1) == pytest.approx(mw, abs=0.15)
