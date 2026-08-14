"""
Star tracker availability. Attitude supplied directly in GCRS.
so no nadir-pointing assumption anywhere.

Quaternion convention: SCALAR-FIRST [q0, q1, q2, q3].

using the HYDRA STAR TRACKER datasheet as a reference for the exclusion cone angles.
https://api.sodern.com/uploads/HYDRA_LINE_UP_aeb87a574e.pdf

the exclusion cone angles are as follows for teh moon is assumed to be of 12° operational keepout is enforced per mission requirements, consistent with conservative small-sat operations

"""

import numpy as np
from dataclasses import dataclass, field

R_EARTH_EQ = 6378.137
H_ATM      = 100.0
R_MOON_APP = 0.26
R_SUN_APP  = 0.27

##


@dataclass
class TrackerConfig:
    sun_exclusion:   float = 26.0
    earth_exclusion: float = 18.5    # measured FROM THE LIMB
    moon_exclusion:  float = 12.0    # ASSUMED

    q_tracker_to_body: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    include_apparent_radii: bool = True

def _unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _sep_deg(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0)))

#boresight should be passsed normalized
#here b is the boresight of the star tracker in the GCRS frame
def evaluate(R_gcrs, r_sun_gcrs, r_moon_gcrs, b, SpaceCraft_Quat_GCRS, cfg=TrackerConfig()):
    """All inputs geocentric GCRS in km, shape (N,3). boresight is (N,3) unit."""
    
    R = np.atleast_2d(np.asarray(R_gcrs, float))
    n = len(R)


    #converting the sun and moon position to unit vectors in the satellite frame GCRS 
    u_sun   = _unit(np.atleast_2d(r_sun_gcrs)  - R)   # satellite-centric
    u_moon  = _unit(np.atleast_2d(r_moon_gcrs) - R)   # parallax matters here
    u_nadir = -_unit(R)

    #checking the separation angles between the boresight and the sun, moon and nadir
    sep_sun   = _sep_deg(b, u_sun)
    sep_moon  = _sep_deg(b, u_moon)
    sep_earth = _sep_deg(b, u_nadir)

    alpha = np.degrees(np.arcsin((R_EARTH_EQ + H_ATM) / np.linalg.norm(R, axis=1)))

    pad_s = R_SUN_APP  if cfg.include_apparent_radii else 0.0
    pad_m = R_MOON_APP if cfg.include_apparent_radii else 0.0

    th_sun   = np.full(n, cfg.sun_exclusion  + pad_s)
    th_moon  = np.full(n, cfg.moon_exclusion + pad_m)
    th_earth = alpha + cfg.earth_exclusion

    blind_sun   = sep_sun   < th_sun
    blind_moon  = sep_moon  < th_moon
    blind_earth = sep_earth < th_earth
    on = ~(blind_sun | blind_moon | blind_earth)

    margins = np.stack([sep_sun - th_sun, sep_moon - th_moon, sep_earth - th_earth], axis=1)

    driver = np.full(n, 'NONE', dtype='<U5')

    names = np.array(['SUN', 'MOON', 'EARTH'])
    if (~on).any():
        driver[~on] = names[np.argmin(margins[~on], axis=1)]

    print("checking that are moon sun earth in FOV.. ")
    return dict( 
        on=on, 
        driver=driver,
        boresight_quat_GCRS = b,
        spacecraft_attitude_quat_GCRS = SpaceCraft_Quat_GCRS
    )


