"""
Star Tracker Boresight in GCRS — BATTERY CHARGING MODE (VECTORIZED)
===================================================================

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

The tracker and the panel are back-to-back on the same axis, so pointing the
panel at the Sun automatically points the tracker anti-Sun. That is the whole
reason charging mode is a good time to run the tracker.

CHARGING-MODE ATTITUDE LAW
--------------------------
  PRIMARY   (hard constraint) : -Y_body  ->  Sun direction
                                i.e.  +Y_body = -sun_dir, panel normal on Sun.
  SECONDARY (best effort)     : +Z_body  ->  nadir, as close as the primary
                                constraint allows (Gram-Schmidt projection).
  +X_body then falls out of the right-handed triad, X = Y x Z, and is NOT the
  velocity vector in this mode — the Sun constraint has consumed that freedom.

The secondary axis choice is an ASSUMPTION: nadir is kept because it keeps the
payload/antenna deck as close to its nominal imaging orientation as the Sun
lock permits, which minimises the slew back into imaging mode. (Velocity is
the other defensible pick; it is not used here, and the function is
deliberately not given V_gcrs so the choice stays explicit.)
"""

import numpy as np
from numpy.linalg import norm

from app.utils.conversion import quat_to_dcm_scalar_first, dcm_to_quat_scalar_first


# --- Body-frame geometry ----------------------------------------------------
# Star tracker boresight, expressed in the TRACKER frame. With an identity
# mounting quaternion the tracker frame coincides with the body frame, so this
# is also the boresight in BODY: +Y, the face the tracker is bolted to.
BORESIGHT_TRACKER = np.array([0.0, 1.0, 0.0])

# Solar panel outward normal in BODY. This is the axis driven onto the Sun.
PANEL_NORMAL_BODY = np.array([0.0, -1.0, 0.0])

EPS_DIVIDE = 1e-15
EPS_SINGULAR = 1e-9


def boresight_gcrs_charging_mode(R_gcrs, S_gcrs, q_tracker_in_body=np.array([1.0, 0.0, 0.0, 0.0])):
    """
    Charging-mode attitude and star tracker boresight in GCRS.

    Vectorized: works for R_gcrs/S_gcrs of shape (3,) or (N, 3).

    Parameters
    ----------
    R_gcrs : array (3,) or (N, 3) [km]
        Satellite geocentric position in GCRS (from the TLE propagation).
    S_gcrs : array (3,) or (N, 3) [km]
        Sun geocentric position in GCRS. Converted to a satellite-centric
        direction internally, so the ~1 AU parallax is handled here.
    q_tracker_in_body : array (4,) or (N, 4), default [1,0,0,0]
        Mounting quaternion TRACKER -> BODY, SCALAR-FIRST [q0,q1,q2,q3].
        Identity means the tracker is perfectly aligned with the body frame,
        i.e. boresight exactly along body +Y. A non-identity value models
        mounting misalignment or a canted tracker.

    Returns
    -------
    q_body_to_gcrs : ndarray (4,) or (N, 4)
        Spacecraft BODY attitude, scalar-first [w, x, y, z], rotating BODY
        vectors into GCRS. Same rotation as the internal DCM. This is the body
        attitude, not the tracker's — the mounting quaternion is not folded in.
    boresight_gcrs : ndarray (3,) or (N, 3)
        Star tracker boresight UNIT vector in GCRS, mounting included.

    Raises
    ------
    ValueError
        If the Sun direction is parallel to nadir at any time step, the
        secondary (nadir) constraint is undefined and the attitude is singular.
    """

    R = np.asarray(R_gcrs, dtype=float)
    S = np.asarray(S_gcrs, dtype=float)

    single = (R.ndim == 1)

    if single:
        R = R[np.newaxis, :]   # (1, 3)
        S = S[np.newaxis, :]   # (1, 3)

    if R.shape != S.shape:
        raise ValueError(f"R_gcrs {R.shape} and S_gcrs {S.shape} must have the same shape")

    # --- Build BODY axes in GCRS (vectorized) ---
    nadir = -R / (norm(R, axis=1, keepdims=True) + EPS_DIVIDE)    # (N, 3) [GCRS]

    D = S - R                                                     # sat -> Sun
    sun_dir = D / (norm(D, axis=1, keepdims=True) + EPS_DIVIDE)   # (N, 3) [GCRS]

    # PRIMARY: solar panel normal (-Y body) onto the Sun  =>  +Y body = -sun_dir
    Y_gcrs = -sun_dir                                             # (N, 3)

    # SECONDARY: nadir, Gram-Schmidt'd into the plane perpendicular to Y
    N_dot_Y = np.sum(nadir * Y_gcrs, axis=1, keepdims=True)       # (N, 1)
    N_perp = nadir - N_dot_Y * Y_gcrs                             # (N, 3)

    N_perp_norm = norm(N_perp, axis=1, keepdims=True)             # (N, 1) no eps yet
    if np.any(N_perp_norm < EPS_SINGULAR):
        bad = int(np.count_nonzero(N_perp_norm < EPS_SINGULAR))
        raise ValueError(
            f"Sun direction parallel to nadir — singular attitude at {bad} time step(s)"
        )

    Z_gcrs = N_perp / N_perp_norm                                 # (N, 3) [GCRS]

    # Right-handed triad: X = Y x Z, so that X x Y = Z holds.
    X_gcrs = np.cross(Y_gcrs, Z_gcrs)                             # (N, 3)
    X_gcrs = X_gcrs / (norm(X_gcrs, axis=1, keepdims=True) + EPS_DIVIDE)

    Z_gcrs = np.cross(X_gcrs, Y_gcrs)                             # re-orthonormalize

    # DCM: BODY -> GCRS, columns are the body axes in GCRS  (N, 3, 3)
    DCM_body_to_gcrs = np.stack([X_gcrs, Y_gcrs, Z_gcrs], axis=2)

    # --- Tracker mounting: TRACKER -> BODY, scalar-first ---
    q = np.asarray(q_tracker_in_body, dtype=float)
    if q.shape[-1] != 4:
        raise ValueError(f"q_tracker_in_body must have last dimension 4 (scalar-first), got {q.shape}")

    if q.ndim == 1:
        # Single mounting quaternion — broadcast to all N
        DCM_tracker_to_body = quat_to_dcm_scalar_first(q)         # (3, 3)
        # (N, 3, 3) @ (3, 3) -> (N, 3, 3)
        DCM_full = DCM_body_to_gcrs @ DCM_tracker_to_body

    # Boresight: +Y of the tracker frame -> GCRS.  With identity mounting this
    # is body +Y, the star tracker face, which sits anti-Sun by construction.
    boresight_gcrs = DCM_full @ BORESIGHT_TRACKER                 # (N, 3)
    boresight_gcrs = boresight_gcrs / (norm(boresight_gcrs, axis=1, keepdims=True) + EPS_DIVIDE)

    # Spacecraft body attitude as a scalar-first quaternion, (N, 4)
    q_body_to_gcrs = dcm_to_quat_scalar_first(DCM_body_to_gcrs)

    if single:
        return q_body_to_gcrs[0], boresight_gcrs[0]
    return q_body_to_gcrs, boresight_gcrs
