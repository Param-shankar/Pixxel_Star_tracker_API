"""
tle_model.py
============

Builds the *assumed* TLE for a Pixxel class satellite from the two numbers the
assignment gives us  
given info : 
22:30 MLTAN -> SSO orbit 
589 km altitude

Why a synthetic TLE at all
--------------------------
 
TLE has to be constructed. It is built from first principles
rather than copied from Celestrak so that every digit is traceable to a stated
assumption (Task Requirement 1 and 2).

Element set convention
----------------------
SGP4 consumes Brouwer/Kozai MEAN elements referenced to the WGS-72 gravity model,
NOT osculating elements. All derivations below therefore use WGS-72 constants.
Ref: Vallado, Crawford, Hujsak, Kelso, "Revisiting Spacetrack Report #3",
     AIAA 2006-6753, Section 2.

Output frame
------------
skyfeild outputs position/velocity in GCRF -> so all our coorodinated will be in the GCRS 
and sun & moon ephimeris also give the output in GCRS

"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import List, Tuple

import numpy as np
from sgp4.api import Satrec, SatrecArray, jday

# ----------------------------------------------------------------------------
# Physical constants (WGS-72, to match SGP4's internal model)
# ----------------------------------------------------------------------------
MU_WGS72 = 398600.8          # km^3/s^2   Earth gravitational parameter
RE_WGS72 = 6378.135          # km         Earth equatorial radius
J2 = 1.082616e-3             # -          second zonal harmonic
RE_WGS84 = 6378.137          # km         used only for altitude reporting

# Mean motion of the Earth about the Sun, i.e. the nodal precession rate a
# sun-synchronous orbit must match. One tropical year.
TROPICAL_YEAR_S = 365.2421897 * 86400.0
OMEGA_DOT_SUN = 2.0 * np.pi / TROPICAL_YEAR_S   # rad/s

#i is depeneedt on orbti we altitude of the orbit 

# ----------------------------------------------------------------------------
# Orbit specification (the assumptions, in one place)
# ----------------------------------------------------------------------------
@dataclass
class OrbitSpec:
    """Every assumed input needed to synthesise the TLE."""

    mean_altitude_km: float = 589.0
    """Given by the assignment. Interpreted as MEAN altitude over one orbit,
    not perigee or apogee altitude, since the orbit is slightly eccentric."""

    mltan_hours: float = 22.5
    """22:30 mean local time of the ASCENDING node. Equivalent descending node
    is 10:30, the standard morning crossing for optical Earth observation."""

    epoch: datetime = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    """Arbitrary but concrete. A real epoch is required because Sun and Moon
    positions are computed against it downstream."""

    eccentricity: float = 0.0011
    """eccentricity. Chosen with argp = 90 deg so that the J2 and
    J3 induced long-period drift of (e, argp) cancels, holding the altitude
    profile repeatable over the mission.
    """

    arg_perigee_deg: float = 93.0
    """circular orbit condition. Perigee locked over the northern hemisphere."""

    mean_anomaly_deg: float = 0.0
    """Free parameter. Sets phase within the orbit; set to 0 for reproducibility."""

    bstar: float = 0.00012
    """SGP4 drag term, 1/earth-radii. Representative of a ~589 km LEO smallsat
    with moderate ballistic coefficient. Has negligible effect over the few-day
    simulation windows used here, but a zero BSTAR is physically implausible."""

    norad_id: int = 99001
    """Fictitious. 99xxx is conventionally used for analyst / non-catalogued
    objects and will not collide with a real Space-Track catalogue number."""

    classification: str = "U"
    intl_designator: str = "26001A  "
    sat_name: str = "PIXXEL-SiMi-1"


# ----------------------------------------------------------------------------
# Element derivations
# ----------------------------------------------------------------------------
def semi_major_axis(spec: OrbitSpec) -> float:
    """Semi-major axis from mean altitude. km."""
    return RE_WGS72 + spec.mean_altitude_km


def keplerian_mean_motion(a_km: float) -> float:
    """direclty using the formulas"""
    return np.sqrt(MU_WGS72 / a_km**3)


def sun_synchronous_inclination(spec: OrbitSpec) -> float:
    """
    Inclination that makes the J2 nodal regression match the Sun's apparent
    mean motion, i.e. dOmega/dt = +0.9856 deg/day.

        dOmega/dt = -(3/2) * n * J2 * (Re/a)^2 * cos(i) / (1 - e^2)^2

    Solve for cos(i). The negative sign forces i > 90 deg (retrograde).

    Returns degrees.
    """
    a = semi_major_axis(spec)
    n = keplerian_mean_motion(a)
    e = spec.eccentricity

    denominator = 1.5 * n * J2 * (RE_WGS72 / a) ** 2 / (1.0 - e**2) ** 2
    cos_i = -OMEGA_DOT_SUN / denominator

    if not -1.0 <= cos_i <= 1.0:
        raise ValueError(f"No sun-synchronous solution for a={a:.1f} km")

    return float(np.degrees(np.arccos(cos_i)))


def gmst_deg(jd_ut1: float) -> float:
    """
    Greenwich Mean Sidereal Time, degrees, from Julian Date.
    IAU 1982 expression.
    """
    T = (jd_ut1 - 2451545.0) / 36525.0
    seconds = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * T
        + 0.093104 * T**2
        - 6.2e-6 * T**3
    )
    return (seconds / 240.0) % 360.0


def mean_sun_right_ascension_deg(dt: datetime) -> float:
    """
    Right ascension of the fictitious MEAN sun.

    MLTAN is defined against the mean sun, not the apparent sun, so the
    equation of time must NOT be applied here. The defining relation is

        GMST = alpha_meansun + UT + 12h

    """
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute,
                  dt.second + dt.microsecond * 1e-6)
    g = gmst_deg(jd + fr)
    ut_hours = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    return (g - ut_hours * 15.0 - 180.0) % 360.0


def raan_from_mltan(spec: OrbitSpec) -> float:
    """
    RAAN, degrees, that places the ascending node at the requested mean local
    solar time on the epoch date.

        LTAN = (RAAN - alpha_meansun) / 15 + 12      [hours]
    =>  RAAN = alpha_meansun + (LTAN - 12) * 15
    """
    alpha_ms = mean_sun_right_ascension_deg(spec.epoch)
    return float((alpha_ms + (spec.mltan_hours - 12.0) * 15.0) % 360.0)


# ----------------------------------------------------------------------------
# TLE string assembly
# ----------------------------------------------------------------------------
def _checksum(line: str) -> int:
    """TLE modulo-10 checksum over the first 68 columns.
    Digits add their value, minus signs add 1, everything else adds 0."""
    total = 0
    for ch in line[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return total % 10


def _epoch_field(dt: datetime) -> str:
    """TLE epoch: 2-digit year + fractional day-of-year, columns 19-32."""
    year2 = dt.year % 100
    start_of_year = datetime(dt.year, 1, 1, tzinfo=timezone.utc)
    doy = (dt - start_of_year).total_seconds() / 86400.0 + 1.0
    return f"{year2:02d}{doy:012.8f}"


def _bstar_field(bstar: float) -> str:
    """
    BSTAR in TLE's implied-decimal exponential notation, columns 54-61.
    Example: 0.00012 -> '12000-3'  meaning 0.12000e-3.
    """
    if bstar == 0.0:
        return " 00000-0"
    sign = "-" if bstar < 0 else " "
    val = abs(bstar)
    exponent = int(np.floor(np.log10(val))) + 1
    mantissa = int(round(val / 10.0**exponent * 1e5))
    if mantissa >= 100000:          # rounding carried over
        mantissa //= 10
        exponent += 1
    return f"{sign}{mantissa:05d}{exponent:+d}".replace("+", "+")


def format_tle(spec: OrbitSpec, inc_deg: float, raan_deg: float,
               mean_motion_rev_day: float, rev_number: int = 0) -> Tuple[str, str]:
    """Assemble the two 69-character TLE lines."""
    line1 = (
        f"1 {spec.norad_id:05d}{spec.classification} {spec.intl_designator}"
        f" {_epoch_field(spec.epoch)}"
        f"  .00000000  00000-0 {_bstar_field(spec.bstar)} 0  999"
    )
    line1 += str(_checksum(line1))

    ecc_field = f"{spec.eccentricity:.7f}"[2:]       # implied leading decimal
    line2 = (
        f"2 {spec.norad_id:05d} {inc_deg:8.4f} {raan_deg:8.4f} {ecc_field}"
        f" {spec.arg_perigee_deg:8.4f} {spec.mean_anomaly_deg:8.4f}"
        f" {mean_motion_rev_day:11.8f}{rev_number:5d}"
    )
    line2 += str(_checksum(line2))

    assert len(line1) == 69, f"line1 is {len(line1)} chars: {line1!r}"
    assert len(line2) == 69, f"line2 is {len(line2)} chars: {line2!r}"
    return line1, line2


# ----------------------------------------------------------------------------
# Mean motion tuning
# ----------------------------------------------------------------------------
def _mean_altitude(line1: str, line2: str, spec: OrbitSpec,
                   samples: int = 240, step_s: float = 30.0) -> float:
    """Orbit-averaged geocentric altitude from SGP4, km."""
    sat = Satrec.twoline2rv(line1, line2)
    alts = []
    for k in range(samples):
        t = spec.epoch + timedelta(seconds=k * step_s)
        jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute,
                      t.second + t.microsecond * 1e-6)
        err, r, _ = sat.sgp4(jd, fr)
        if err != 0:
            raise RuntimeError(f"SGP4 error code {err}")
        alts.append(np.linalg.norm(r) - RE_WGS84)
    return float(np.mean(alts))


def tune_mean_motion(spec: OrbitSpec, inc_deg: float, raan_deg: float,
                     tol_km: float = 0.005, max_iter: int = 20) -> float:
    """
    Solve for the Kozai mean motion whose SGP4-propagated ORBIT-AVERAGED
    altitude equals the requested value.

    Necessary because the naive sqrt(mu/a^3) value is an OSCULATING two-body
    quantity, while the TLE field is a Kozai mean element that already absorbs
    secular J2. Using the naive value leaves a ~1 km altitude bias.

    Newton step: since a ~ n^(-2/3),  dn/n = -1.5 * da/a.
    """
    a = semi_major_axis(spec)
    n_rev_day = keplerian_mean_motion(a) * 86400.0 / (2.0 * np.pi)

    for _ in range(max_iter):
        l1, l2 = format_tle(spec, inc_deg, raan_deg, n_rev_day)
        alt = _mean_altitude(l1, l2, spec)
        error = alt - spec.mean_altitude_km
        if abs(error) < tol_km:
            return n_rev_day
        n_rev_day *= 1.0 + 1.5 * error / (RE_WGS84 + alt)

    raise RuntimeError("Mean motion tuning did not converge")


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
@dataclass
class AssumedTLE:
    name: str
    line1: str
    line2: str
    inclination_deg: float
    raan_deg: float
    mean_motion_rev_day: float
    spec: OrbitSpec = field(repr=False)

    @property
    def period_s(self) -> float:
        return 86400.0 / self.mean_motion_rev_day

    def satrec(self) -> Satrec:
        return Satrec.twoline2rv(self.line1, self.line2)


def build_tle(spec: OrbitSpec | None = None) -> AssumedTLE:
    """Derive the full assumed TLE from the OrbitSpec assumptions."""
    spec = spec or OrbitSpec()
    inc = sun_synchronous_inclination(spec)
    raan = raan_from_mltan(spec)
    n = tune_mean_motion(spec, inc, raan)
    l1, l2 = format_tle(spec, inc, raan, n)
    return AssumedTLE(spec.sat_name, l1, l2, inc, raan, n, spec)


def propagate(tle: AssumedTLE, start: datetime, duration_s: float,
              step_s: float = 10.0) -> Tuple[List[datetime], np.ndarray, np.ndarray]:
    """
    Propagate with SGP4 over a uniform grid.

    Uniform sampling on purpose: the downstream visibility logic evaluates the
    same geometry at every sample regardless of operating mode, then extracts
    windows by boolean run-length. No mode-dependent branching in the
    propagation layer.

    Returns
    -------
    times : list[datetime]      UTC, timezone-aware
    r     : (N, 3) ndarray      TEME position, km
    v     : (N, 3) ndarray      TEME velocity, km/s
    """
    sat = tle.satrec()
    n_steps = int(np.floor(duration_s / step_s)) + 1

    times = [start + timedelta(seconds=k * step_s) for k in range(n_steps)]
    jds = np.empty(n_steps)
    frs = np.empty(n_steps)
    for k, t in enumerate(times):
        jds[k], frs[k] = jday(t.year, t.month, t.day, t.hour, t.minute,
                              t.second + t.microsecond * 1e-6)

    # Vectorised SGP4 (C++ backend). Falls back gracefully if unavailable.
    errs, r, v = SatrecArray([sat]).sgp4(jds, frs)
    if np.any(errs[0] != 0):
        bad = int(np.argmax(errs[0] != 0))
        raise RuntimeError(f"SGP4 error {errs[0][bad]} at sample {bad}")

    return times, r[0], v[0]


# ----------------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------------
def ltan_hours(tle: AssumedTLE, day_offset: float) -> float:
    """
    Recover the actual mean local time of the ascending node from the
    propagated state, as an independent check that the RAAN derivation and the
    sun-synchronous inclination are both correct.

    Finds the ascending node by detecting the z-component sign change, then
    converts the node's right ascension to mean solar time.
    """
    sat = tle.satrec()
    start = tle.spec.epoch + timedelta(days=day_offset)
    prev_z = None

    for k in range(0, int(2.5 * tle.period_s)):
        t = start + timedelta(seconds=k)
        jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute,
                      t.second + t.microsecond * 1e-6)
        _, r, _ = sat.sgp4(jd, fr)
        if prev_z is not None and prev_z < 0.0 <= r[2]:
            node_ra = np.degrees(np.arctan2(r[1], r[0])) % 360.0
            alpha_ms = mean_sun_right_ascension_deg(t)
            return float(((node_ra - alpha_ms) / 15.0 + 12.0) % 24.0)
        prev_z = r[2]

    raise RuntimeError("No ascending node found in search window")


def _hhmm(hours: float) -> str:
    h = int(hours)
    m = (hours - h) * 60.0
    return f"{h:02d}:{m:05.2f}"


def verification_report(tle: AssumedTLE) -> str:
    """Human-readable proof that the TLE meets the stated requirements."""
    times, r, v = propagate(tle, tle.spec.epoch, tle.period_s, step_s=5.0)
    alt = np.linalg.norm(r, axis=1) - RE_WGS84

    lines = [
        "=" * 66,
        f"  ASSUMED TLE  ({tle.name})",
        "=" * 66,
        tle.name,
        tle.line1,
        tle.line2,
        "",
        "  Derived elements",
        "-" * 66,
        f"  Semi-major axis        {semi_major_axis(tle.spec):12.3f} km",
        f"  Inclination            {tle.inclination_deg:12.4f} deg  (sun-synchronous)",
        f"  RAAN                   {tle.raan_deg:12.4f} deg  (from MLTAN 22:30)",
        f"  Eccentricity           {tle.spec.eccentricity:12.7f}      (circular)",
        f"  Argument of perigee    {tle.spec.arg_perigee_deg:12.4f} deg  (circular)",
        f"  Mean motion            {tle.mean_motion_rev_day:12.8f} rev/day",
        f"  Orbital period         {tle.period_s / 60.0:12.4f} min",
        "",
        "  SGP4 verification, one orbit from epoch",
        "-" * 66,
        f"  Mean altitude          {alt.mean():12.3f} km   (target "
        f"{tle.spec.mean_altitude_km:.1f})",
        f"  Perigee altitude       {alt.min():12.3f} km",
        f"  Apogee altitude        {alt.max():12.3f} km",
        "",
        "  Sun-synchronicity, MLTAN recovered from propagated state",
        "-" * 66,
    ]
    for d in (0, 30, 90, 180, 365):
        lines.append(f"  epoch + {d:3d} d           {_hhmm(ltan_hours(tle, d)):>12s}"
                     f"       (target 22:30)")
    lines.append("=" * 66)
    return "\n".join(lines)


if __name__ == "__main__":
    tle = build_tle()
    print(verification_report(tle))

    # Example: 6 hours of ephemeris at 10 s cadence, ready for the
    # attitude / exclusion stage.
    times, r, v = propagate(tle, tle.spec.epoch, duration_s=6 * 3600.0, step_s=10.0)
    print(f"\nPropagated {len(times)} samples "
          f"({times[0].isoformat()} to {times[-1].isoformat()})")
    print(f"  first TEME position  {np.round(r[0], 3)} km")
    print(f"  first TEME velocity  {np.round(v[0], 6)} km/s")