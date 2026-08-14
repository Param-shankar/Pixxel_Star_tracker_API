import csv
from pathlib import Path

from skyfield.api import EarthSatellite, load
import numpy as np



def propagate_tle(line1, line2, duration_s=86400.0, step_s=10.0):
    """
    Propagate a TLE over a time grid and return GCRS state vectors.

    Parameters
    ----------
    line1, line2 : str
        The two TLE lines.
    duration_s : float
        Total propagation duration in seconds. Default: 86400 (1 day).
    step_s : float
        Time step between samples in seconds. Default: 60.

    Returns
    -------
    t : skyfield Time array
        Time objects for each sample.
    p : numpy.ndarray, shape (n, 3)
        Position vectors [x, y, z] in km.
    v : numpy.ndarray, shape (n, 3)
        Velocity vectors [vx, vy, vz] in km/s.
    tsec : numpy.ndarray, shape (n,)
        Elapsed time in seconds since the first sample.

    Frame Note
    ----------
    Output is in GCRS (Geocentric Celestial Reference System), effectively
    the ECI J2000 inertial frame. Skyfield internally rotates SGP4's native
    TEME output into GCRS.
    """
    ts = load.timescale()

    # A malformed TLE (bad checksum, wrong column layout, junk strings) makes
    # EarthSatellite raise. Convert it into a clear ValueError so the API
    # boundary can turn it into a 4xx instead of leaking a raw traceback.
    try:
        sat = EarthSatellite(line1, line2, ts=ts)
    except Exception as e:
        raise ValueError(f"Malformed TLE: {e}")

    # Build uniform time grid in TT (avoids leap-second jumps)
    n = int(round(duration_s / step_s)) + 1
    tsec = np.arange(n, dtype=float) * step_s
    t = ts.tt_jd(sat.epoch.tt + tsec / 86400.0)

    # Propagate
    geo = sat.at(t)

    p = geo.xyz.km.T         # (n, 3)
    # p = geo.position.km         # (n, 3)
    v = geo.velocity.km_per_s.T    # (n, 3)

    # SGP4 does NOT raise on an unpropagatable-but-well-formed TLE (e.g. a decayed
    # orbit or absurd mean motion) — it silently returns NaN/Inf. Catch that here
    # so downstream attitude/geometry math doesn't propagate garbage.
    if not np.isfinite(p).all() or not np.isfinite(v).all():
        raise ValueError("Propagation produced NaN/Inf — check TLE epoch and mean motion")

    return t, p, v, tsec

    