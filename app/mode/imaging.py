"""
Star Tracker Boresight in GCRS — IMAGING MODE (VECTORIZED)
==========================================================

Handles both single vectors (3,) AND batched arrays (N, 3).

QUATERNION CONVENTION: SCALAR-FIRST  [q0, q1, q2, q3] == [w, x, y, z]
  If your data is SCALAR-LAST [x, y, z, w], re-order to [w, x, y, z].

DCM CONVENTION: columns are the body axes expressed in GCRS, so
  v_gcrs = DCM_body_to_gcrs @ v_body.

SPACECRAFT BODY GEOMETRY (as specified for this bus)
----------------------------------------------------
    +X  : velocity vector          (nominal, imaging mode)
    +Z  : nadir                    (nominal, imaging mode)
    +Y  : STAR TRACKER boresight   (tracker sits on the +Y face)
    -Y  : SOLAR PANEL normal       (panel sits on the -Y face)

IMAGING-MODE ATTITUDE LAW
-------------------------
  PRIMARY   (hard constraint) : +Z_body  ->  nadir. The payload must stare at
                                the ground, so nadir owns two of the three
                                rotational degrees of freedom outright.
  SECONDARY (constrained)     : +X_body  ->  velocity, as close as the primary
                                constraint allows (Gram-Schmidt projection).
                                On a slightly eccentric orbit V is not exactly
                                perpendicular to R, so the component of V along
                                nadir is projected out; the residual flight-path
                                angle is a few hundredths of a degree at e=0.0011.
  +Y_body then falls out of the right-handed triad, Y = Z x X, and lands on the
  NEGATIVE orbit normal. That is the standard LVLH / roll-pitch-yaw frame.

CONSEQUENCE FOR THE TRACKER
---------------------------
The boresight rides on -h (anti orbit-normal), i.e. it holds a nearly fixed
inertial direction that only drifts with nodal precession, instead of sweeping
once per orbit. It is 90 deg off nadir by construction, so the Earth limb — not
the Earth centre — is what actually blinds it, and the Sun/Moon keep-outs
depend on where the orbit plane sits relative to the ecliptic.
"""

import numpy as np
from numpy.linalg import norm

from app.utils.conversion import quat_to_dcm_scalar_first, dcm_to_quat_scalar_first


# --- Body-frame geometry ----------------------------------------------------
# Star tracker boresight, expressed in the TRACKER frame. With an identity
# mounting quaternion the tracker frame coincides with the body frame, so this
# is also the boresight in BODY: +Y, the face the tracker is bolted to.
# NOTE: must match app/mode/charging.py — the tracker does not move between
# modes, only the body attitude does.
BORESIGHT_TRACKER = np.array([0.0, 1.0, 0.0])

EPS_DIVIDE = 1e-15
EPS_SINGULAR = 1e-9


def boresight_gcrs_imaging_mode(R_gcrs, V_gcrs, q_tracker_in_body=np.array([1.0, 0.0, 0.0, 0.0])):
    """
    Imaging-mode attitude and star tracker boresight in GCRS.

    Vectorized: works for R_gcrs/V_gcrs of shape (3,) or (N, 3).

    Parameters
    ----------
    R_gcrs : array (3,) or (N, 3) [km]
        Satellite geocentric position in GCRS (from the TLE propagation).
    V_gcrs : array (3,) or (N, 3) [km/s]
        Satellite velocity in GCRS, same frame and same epochs as R_gcrs.
    q_tracker_in_body : array (4,) or (N, 4), default [1,0,0,0]
        Mounting quaternion TRACKER -> BODY, SCALAR-FIRST [q0,q1,q2,q3].
        Identity means the tracker is perfectly aligned with the body frame,
        i.e. boresight exactly along body +Y. A non-identity value models
        mounting misalignment or a canted tracker.

    Returns
    -------
    boresight_gcrs : ndarray (3,) or (N, 3)
        Star tracker boresight UNIT vector in GCRS, mounting included.
    q_body_to_gcrs : ndarray (4,) or (N, 4)
        Spacecraft BODY attitude, scalar-first [w, x, y, z], rotating BODY
        vectors into GCRS. Same rotation as the internal DCM. This is the body
        attitude, not the tracker's — the mounting quaternion is not folded in.

    Raises
    ------
    ValueError
        If the velocity is parallel to nadir at any time step, the secondary
        (velocity) constraint is undefined and the attitude is singular. This
        cannot happen on a closed orbit; it flags corrupt input.
    """

    R = np.asarray(R_gcrs, dtype=float)
    V = np.asarray(V_gcrs, dtype=float)

    single = (R.ndim == 1)

    if single:
        R = R[np.newaxis, :]   # (1, 3)
        V = V[np.newaxis, :]   # (1, 3)

    if R.shape != V.shape:
        raise ValueError(f"R_gcrs {R.shape} and V_gcrs {V.shape} must have the same shape")

    # --- Build BODY axes in GCRS (vectorized) ---
    # PRIMARY: +Z body onto nadir (satellite -> Earth centre)
    Z_gcrs = -R / (norm(R, axis=1, keepdims=True) + EPS_DIVIDE)   # (N, 3) [GCRS]

    # SECONDARY: +X body onto velocity, Gram-Schmidt'd into the plane
    # perpendicular to Z. Row-wise dot product: sum(V * Z, axis=1)
    V_dot_Z = np.sum(V * Z_gcrs, axis=1, keepdims=True)           # (N, 1)
    V_perp = V - V_dot_Z * Z_gcrs                                 # (N, 3)

    V_perp_norm = norm(V_perp, axis=1, keepdims=True)     # (N, 1) no eps yet

    if np.any(V_perp_norm < EPS_SINGULAR):
        bad = int(np.count_nonzero(V_perp_norm < EPS_SINGULAR))
        raise ValueError(
            f"Velocity parallel to nadir — singular attitude at {bad} time step(s)"
        )

    #remove the velcotiy along Z and nomralize
    X_gcrs = V_perp / V_perp_norm                                 # (N, 3) [GCRS]

    # Right-handed triad: Y = Z x X, so that X x Y = Z holds.
    # With Z = nadir and X = along-track this puts Y on the NEGATIVE orbit
    # normal (-h), which is where the tracker face points.

    Y_gcrs = np.cross(Z_gcrs, X_gcrs)                             # (N, 3)
    Y_gcrs = Y_gcrs / (norm(Y_gcrs, axis=1, keepdims=True) + EPS_DIVIDE)

    X_gcrs = np.cross(Y_gcrs, Z_gcrs)                             # re-orthonormalize

    #DCM = [XCGRS , YCGRS, ZCGRA]
    # DCM: BODY -> GCRS, columns are the body axes in GCRS  (N, 3, 3)
    DCM_body_to_gcrs = np.stack([X_gcrs, Y_gcrs, Z_gcrs], axis=2)



    # --- Tracker mounting: TRACKER -> BODY, scalar-first ---
    q = np.asarray(q_tracker_in_body, dtype=float)
    if q.shape[-1] != 4:
        raise ValueError(f"q_tracker_in_body must have last dimension 4 (scalar-first), got {q.shape}")

    # Single mounting quaternion — broadcast to all N
    DCM_tracker_to_body = quat_to_dcm_scalar_first(q)     # (3, 3)
    # (N, 3, 3) @ (3, 3) -> (N, 3, 3)
    DCM_full = DCM_body_to_gcrs @ DCM_tracker_to_body


    # Boresight: +Y of the tracker frame -> GCRS. With identity mounting this
    # is body +Y, the star tracker face, which sits on -h by construction.
    boresight_gcrs = DCM_full @ BORESIGHT_TRACKER                 # (N, 3)
    boresight_gcrs = boresight_gcrs / (norm(boresight_gcrs, axis=1, keepdims=True) + EPS_DIVIDE)

    # Spacecraft body attitude as a scalar-first quaternion, (N, 4)
    q_body_to_gcrs = dcm_to_quat_scalar_first(DCM_body_to_gcrs)

    if single:
        return boresight_gcrs[0], q_body_to_gcrs[0]
    return boresight_gcrs, q_body_to_gcrs
