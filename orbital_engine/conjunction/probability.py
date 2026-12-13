"""Probability of collision (Pc) for a short-term encounter: the 2-D (Foster / Chan) formulation.

Assumptions, standard for short encounters: rectilinear relative motion during the encounter, Gaussian position
errors uncorrelated between the two objects, negligible velocity uncertainty, spherical hard bodies. The combined
covariance is projected onto the encounter plane (perpendicular to the relative velocity) and the 2-D Gaussian
centred on the miss vector is integrated over the hard-body disc.

These are textbook formulas for illustration; they are *not* the ESA operational Pc and must never be mixed with the
ESA ``risk`` labels (research/literature_review.md).
"""
from __future__ import annotations

import numpy as np

from orbital_engine.coordinate_frames.frames import rtn_basis

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def pc_2d(miss_2d, cov_2d, radius_km: float, n_phi: int = 128) -> float:
    """Integral over the disc |x| <= R of the bivariate normal N(miss, cov) (Gauss-Legendre in r, uniform in phi)."""
    mu = np.asarray(miss_2d, float)
    cov = np.asarray(cov_2d, float)
    det = float(np.linalg.det(cov))
    if det <= 0:
        raise ValueError("covariance must be positive definite")
    inv = np.linalg.inv(cov)
    rho = 0.5 * radius_km * (_GL_X + 1.0)
    w_rho = 0.5 * radius_km * _GL_W
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    x = rho[:, None] * np.cos(phi)[None, :] - mu[0]
    y = rho[:, None] * np.sin(phi)[None, :] - mu[1]
    q = inv[0, 0] * x**2 + 2 * inv[0, 1] * x * y + inv[1, 1] * y**2
    pdf = np.exp(-0.5 * q) / (2.0 * np.pi * np.sqrt(det))
    return float(np.clip(np.sum(w_rho[:, None] * rho[:, None] * pdf) * (2.0 * np.pi / n_phi), 0.0, 1.0))


def encounter_plane(r_rel, v_rel) -> np.ndarray:
    """2x3 projection onto the plane perpendicular to the relative velocity (first axis along the miss vector)."""
    speed = float(np.linalg.norm(v_rel))
    if speed < 1e-12:
        raise ValueError("zero relative velocity: the short-encounter model does not apply")
    v_hat = np.asarray(v_rel, float) / speed
    r_perp = np.asarray(r_rel, float) - np.dot(r_rel, v_hat) * v_hat
    if np.linalg.norm(r_perp) < 1e-12:  # head-on through the origin: any perpendicular axis will do
        r_perp = np.cross(v_hat, [1.0, 0.0, 0.0] if abs(v_hat[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 = r_perp / np.linalg.norm(r_perp)
    e2 = np.cross(v_hat, e1)
    return np.vstack([e1, e2])


def pc_from_states(r_a, v_a, cov_a_rtn, r_b, v_b, cov_b_rtn, radius_km: float) -> float:
    """Pc at TCA from inertial states (km, km/s) and each object's 3x3 RTN position covariance (km^2)."""
    Ra, Rb = rtn_basis(r_a, v_a), rtn_basis(r_b, v_b)
    cov = Ra.T @ np.asarray(cov_a_rtn, float) @ Ra + Rb.T @ np.asarray(cov_b_rtn, float) @ Rb
    r_rel = np.asarray(r_b, float) - np.asarray(r_a, float)
    P = encounter_plane(r_rel, np.asarray(v_b, float) - np.asarray(v_a, float))
    return pc_2d(P @ r_rel, P @ cov @ P.T, radius_km)


def max_pc_isotropic(miss_km: float, radius_km: float) -> float:
    """Upper bound of Pc over all isotropic covariances for R << d: R^2 / (e d^2) (Alfano 2005), capped at 1."""
    if miss_km <= radius_km:
        return 1.0
    return float(min(1.0, radius_km**2 / (np.e * miss_km**2)))
