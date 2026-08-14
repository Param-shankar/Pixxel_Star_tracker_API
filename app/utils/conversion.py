import numpy as np
from numpy.linalg import norm

# Single home for attitude conversions.
# QUATERNION CONVENTION: SCALAR-FIRST [q0, q1, q2, q3] == [w, x, y, z]
# DCM CONVENTION: columns are the body axes expressed in the reference frame,
#                 so  v_ref = DCM @ v_body.


def quat_to_dcm_scalar_first(q):
    """
    Quaternion → DCM.  SCALAR-FIRST [q0, q1, q2, q3].
    Works for single quaternion (4,) or batch (N, 4).
    """
    q = np.asarray(q, dtype=float)
    q = q / (norm(q, axis=-1, keepdims=True) + 1e-15)
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    # Shape: (..., 3, 3)
    return np.stack([
        np.stack([q0**2+q1**2-q2**2-q3**2,  2*(q1*q2-q0*q3),      2*(q1*q3+q0*q2)], axis=-1),
        np.stack([2*(q1*q2+q0*q3),          q0**2-q1**2+q2**2-q3**2, 2*(q2*q3-q0*q1)], axis=-1),
        np.stack([2*(q1*q3-q0*q2),          2*(q2*q3+q0*q1),      q0**2-q1**2-q2**2+q3**2], axis=-1)
    ], axis=-2)


def dcm_to_quat_scalar_first(R: np.ndarray) -> np.ndarray:
    """
    DCM → Quaternion.  Inverse of quat_to_dcm_scalar_first.

    R: (3, 3)    → q (4,)
    R: (N, 3, 3) → q (N, 4)

    Shape follows the input: a batch of one returns (1, 4), NOT (4,).
    Branch on the largest diagonal term to avoid the cancellation that a
    single trace-based formula hits near 180 deg rotations.
    """
    R = np.asarray(R, dtype=float)
    single = (R.ndim == 2)
    if single:
        R = R[np.newaxis, ...]

    N = R.shape[0]
    q = np.empty((N, 4))

    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]

    trace = m00 + m11 + m22
    handled = np.zeros(N, dtype=bool)

    # Case 1: trace > 0
    idx = trace > 0
    if np.any(idx):
        s = 0.5 / np.sqrt(trace[idx] + 1.0)
        q[idx, 0] = 0.25 / s
        q[idx, 1] = (m21[idx] - m12[idx]) * s
        q[idx, 2] = (m02[idx] - m20[idx]) * s
        q[idx, 3] = (m10[idx] - m01[idx]) * s
        handled[idx] = True

    # Case 2: m00 largest
    idx = (~handled) & (m00 > m11) & (m00 > m22)
    if np.any(idx):
        s = 2.0 * np.sqrt(1.0 + m00[idx] - m11[idx] - m22[idx])
        q[idx, 0] = (m21[idx] - m12[idx]) / s
        q[idx, 1] = 0.25 * s
        q[idx, 2] = (m01[idx] + m10[idx]) / s
        q[idx, 3] = (m02[idx] + m20[idx]) / s
        handled[idx] = True

    # Case 3: m11 largest
    idx = (~handled) & (m11 > m22)
    if np.any(idx):
        s = 2.0 * np.sqrt(1.0 + m11[idx] - m00[idx] - m22[idx])
        q[idx, 0] = (m02[idx] - m20[idx]) / s
        q[idx, 1] = (m01[idx] + m10[idx]) / s
        q[idx, 2] = 0.25 * s
        q[idx, 3] = (m12[idx] + m21[idx]) / s
        handled[idx] = True

    # Case 4: m22 largest
    idx = ~handled
    if np.any(idx):
        s = 2.0 * np.sqrt(1.0 + m22[idx] - m00[idx] - m11[idx])
        q[idx, 0] = (m10[idx] - m01[idx]) / s
        q[idx, 1] = (m02[idx] + m20[idx]) / s
        q[idx, 2] = (m12[idx] + m21[idx]) / s
        q[idx, 3] = 0.25 * s

    q = q / norm(q, axis=1, keepdims=True)

    # q and -q are the same rotation; pin the sign so a propagated series
    # does not flip branch-to-branch between adjacent time steps.
    q = np.where(q[:, [0]] < 0, -q, q)

    if single:
        return q[0]
    return q

def normalize(v: np.ndarray) -> np.ndarray:
    """
    Row-wise normalization.
    (3,)  → returns (3,)
    (N,3) → returns (N,3)
    """
    if v.ndim == 1:
        n = norm(v)
        if n < 1e-12:
            raise ValueError("Cannot normalize a zero vector.")
        return v / n

    n = norm(v, axis=1, keepdims=True)
    if np.any(n < 1e-12):
        raise ValueError("Cannot normalize a zero vector in batch.")
    return v / n