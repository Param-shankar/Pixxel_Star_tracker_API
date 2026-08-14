import numpy as np
from skyfield.api import load

from app.utils.exclusionCone import TrackerConfig, evaluate


def _interval(blind, drv, s, e, times , iso , q_b2g, R ):
    mid = s + (e - s) // 2

    def _sample(i):
        return {
            "timestamp":                  iso[i],
            "attitude_quat_body_to_gcrs": q_b2g[i].tolist(),
            "position_gcrs_km":           R[i].tolist(),
    }

    return {
        "Safe_to_turn_on":  not blind,
        "start_timestamp": times[s],
        "end_timestamp":   times[e],
        "duration_s":      (times[e] - times[s]).total_seconds(),
        "Position_Attitude_Body": {
            "start": _sample(s),
            "mid":   _sample(mid),
            "end":   _sample(e),
        },
    }


def tracker_schedule_from_arrays(t, R_gcrs, b_gcrs, SpaceCraft_Quat_GCRS, cfg=TrackerConfig(), ephemeris='de440.bsp'):
    """
    Parameters
    ----------
    t : skyfield.timelib.Time
        Skyfield Time array of length N.
    R_gcrs : ndarray, shape (N, 3)
        Satellite geocentric GCRS position [km].
    b_gcrs : ndarray, shape (N, 3)
        Boresight unit vectors in GCRS frame.
    cfg : TrackerConfig
        Your existing configuration object.
    ephemeris : str
        Skyfield ephemeris file to load (default 'de440.bsp').
    
    Returns
    -------
    list[dict]
        [
            {
                "BLIND": bool,
                "start_timestamp": datetime.datetime (UTC),
                "end_timestamp": datetime.datetime (UTC),
                "duration_s": float,
                "due_to": "SUN" | "MOON" | "EARTH" | "NONE",
                "info": [   # mid start and end of window
                    {
                        "timestamp": str,                        # ISO-8601 'Z'
                        "attitude_quat_body_to_gcrs": [w,x,y,z],
                        "position_gcrs_km": [x, y, z]
                    },
                    ...
                ]
            },
            ...
        ]
    """
    # ── 1. Sun & Moon geocentric GCRS [km] via Skyfield ───────
    try:
        eph = load(ephemeris)
    except:
        return {"error in loding the ephemeris file form skyfeild"}
    #sun is in the solar system frame 

    sun_geo = (eph['sun'] - eph['earth']).at(t)
    r_sun_gcrs = np.asarray(sun_geo.position.km).T   # geocentric, GCRS axes

    #same goes for the moon as well
    moon_geo = (eph['moon'] - eph['earth']).at(t)
    r_moon_gcrs = np.asarray(moon_geo.position.km).T

    
    # ── 2. Run your existing evaluator ────────────────────────
    out = evaluate(R_gcrs, r_sun_gcrs, r_moon_gcrs, b_gcrs,SpaceCraft_Quat_GCRS, cfg=cfg)


    print ("out", out)

    on      = out['on']      # bool  (N,)
    driver  = out['driver']  # str   (N,)
    times   = t.utc_datetime()  # list[datetime]  length N
    iso     = t.utc_iso()       # list[str] ISO-8601 'Z', length N

    # ── 3. Collapse into contiguous intervals ────────────────
    if len(on) == 0:
        return []

    R = np.asarray(R_gcrs, float)
    # Attitude already arrives BODY -> GCRS from the mode functions
    # (dcm_to_quat_scalar_first is fed DCM_body_to_gcrs), which is exactly what
    # the payload key promises.
    q_b2g = np.asarray(SpaceCraft_Quat_GCRS, float)
    q_b2g = q_b2g / np.linalg.norm(q_b2g, axis=-1, keepdims=True)

    intervals = []
    start_idx = 0
    #ON/OFF -> SAFE(VISIBLE(true)) /UNSAFE (BLIND(false))
    cur_blind = not on[0]
    cur_drv   = driver[0]
    

    for i in range(1, len(on)):
        blind = not on[i]
        drv   = driver[i]
        # Split when state changes OR when blind cause changes
        if (blind != cur_blind) or (drv != cur_drv):
            #req #4 
            #find the timestamps for which it is safe to switch on the star tracker uni
            #push to inteerval only when star tracker is on !!!
            if(cur_blind == False):
                intervals.append(_interval(cur_blind, cur_drv, start_idx, i - 1, times , iso , q_b2g,R))
                
            start_idx = i
            cur_blind = blind
            cur_drv   = drv

    #last value flush as it would be go unchecked 
    #if all of the are true this would determine the position
    if (cur_blind == False):
        intervals.append(_interval(cur_blind, cur_drv, start_idx, len(on)-1, times , iso , q_b2g,R))
    

    print("sent for  the paylaod bulding ... ")
    return intervals