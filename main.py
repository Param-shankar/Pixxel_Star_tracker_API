import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from numpy import load
import numpy as np
from app.mode.charging import boresight_gcrs_charging_mode
from app.utils.FovCheck import tracker_schedule_from_arrays
from app.utils.exclusionCone import TrackerConfig
from app.utils.exclusionCone import TrackerConfig
from skyfield.api import load

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from app.mode.imaging import boresight_gcrs_imaging_mode
from app.orbit.propogator import propagate_tle
from app.utils.payload import build_payload

"""
   # Placeholder for simulation logic
    TLE = (
        "1 99001U 26001A   26001.00000000  .00000000  00000-0  12000-3 0  9993",
        "2 99001  97.7446  78.1609 0011000  90.0000   0.0000 14.92720527    09"
    )
"""

#spin up the fastapi server
api = FastAPI()

@api.get("/")
def read_root():
    return {"message": "Hello from FastAPI inside Docker!"}

#end point to check the health of the api
@api.get("/health")
def index():
    return {"message": "no error detected  API health is okay"};


#by deafult the quat is [1,0,0,0] which means the star tracker is aligned with the body frame
#by defaault we are propogating the orbit for 24 hours with a timestep of 10 seconds

@api.post("/visibility/{mode}")
def simulate(line1 : str , line2 :str , mode: str , quat : list[float] = [1.0, 0.0, 0.0, 0.0], propogation_duration: float = 86400.0, propagation_timestep: float = 10.0):


    #stripping the whitespace and converting the mode to lower case for consistency
    mode = mode.lower().strip()

    # --- input validation: fail fast with a clear 400 BEFORE doing any work ---
    if mode not in ("charging", "imaging"):
        raise HTTPException(status_code=400, detail="mode must be 'charging' or 'imaging'")

    #safety check
    q = np.asarray(quat, dtype=float)
    if q.shape != (4,) or np.linalg.norm(q) < 1e-9:
        raise HTTPException(status_code=400, detail="quat must be a non-zero length-4 quaternion [w, x, y, z]")

    # --- single safety net around all propagation / attitude / geometry math ---
    #   propagate_tle raises ValueError on a malformed TLE or NaN propagation;
    #   the mode functions raise ValueError on singular attitude geometry.
    #   Everything funnels here so nothing escapes as a raw 500 traceback.
    try:
        #by default the propogation is 24 hours and timestep is 10 sec
        TIME, POS_GCRS, VEL_GCRS, _ = propagate_tle(line1, line2, propogation_duration, propagation_timestep)

        if mode == "charging":
            print("Running in charging mode...")

            #launch the skyfield ephemeris (fail clearly if the kernel is missing/corrupt)
            try:
                eph = load('de440.bsp')
            except Exception as e:
                raise HTTPException(status_code=503, detail=f"ephemeris de440.bsp unavailable: {e}")

            #sun is in the solar system frame converting it to GCRS frame
            sun_geo = (eph['sun'] - eph['earth']).at(TIME)
            r_sun_gcrs = np.asarray(sun_geo.position.km).T   # geocentric, GCRS axes

            #getting the ATTITUDE OF THE BODY AND STAR TRACKER IN THE GCRS FRAME
            Quat_Body_GCRS, ST_boresight_GCRS = boresight_gcrs_charging_mode(POS_GCRS, r_sun_gcrs, quat)

            #getting the safe interval
            safe_interval = tracker_schedule_from_arrays(TIME, POS_GCRS, ST_boresight_GCRS, Quat_Body_GCRS, cfg=TrackerConfig())
            return build_payload(mode, TIME, propogation_duration, propagation_timestep, safe_interval)
        else:
            print("Running in imaging mode...")

            #get the quat of the star tracker in the GCRS frame
            boresight, Quat_Body_GCRS = boresight_gcrs_imaging_mode(POS_GCRS, VEL_GCRS, quat)

            #for every boresight we check the exclusion cone and return the result to the user
            safe_interval = tracker_schedule_from_arrays(TIME, POS_GCRS, boresight, Quat_Body_GCRS, cfg=TrackerConfig())
            return build_payload(mode, TIME, propogation_duration, propagation_timestep, safe_interval)

    except HTTPException:
        #already a clean HTTP error (e.g. missing ephemeris 503) — don't re-wrap as 500
        raise
    except ValueError as e:
        #bad TLE, NaN propagation, or singular attitude geometry → client-fixable
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        #anything unexpected → surface a clean message instead of a raw traceback
        raise HTTPException(status_code=500, detail=f"simulation failed: {e}")




@api.get("/assunption")
def assumption():
    # Placeholder for assumption logic
    return {
        "assunption for orbit": {
            "e": "0.00018",
            "RESAON" : "opreating in near to circular orbit for this got nearby values form pixxel actual tle"
        }, 
        "THE POSITION OF THE ST ":"it is assumed to be +Y as the solar panel are facing the -Y axis to not get sun FOV is assuemd this ",
        "assunption of the MOON exclusion angle":"12deg ",
        "STAR TRACKER earth limb (TM2)":"Earth as extended body. Angular radius rho = arcsin(R/|r|) = 66.2 deg hard limb at 589 km, 68.4 deg including 100 km atmospheric glow. Threshold rho + FOV_half.",
        "assuming the pointer error to be zero" : "so that corss produt would work for me to find the attitude of the spacecraft in GCRS frame ",
        "how does the satellite Mode work ":"Two attitude modes, mutually exclusive, no transition slews modeled. Instantaneous mode switching.",
        # "assuming the MOON parallax ": "1.04 deg" 

    }
