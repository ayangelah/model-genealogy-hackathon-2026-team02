"""Token-geometry edits, computed exactly without N x N matrices.

An edit takes base rows B to S = B + D (both mean-centred over tokens). Its
geometry edit is dG = S Sᵀ - B Bᵀ = Z M Zᵀ with Z = [B, D] and
M = [[0, I], [I, I]]. Every inner product reduces to 2d x 2d (or 2d x d_T)
products in float64, and D is never formed as a difference of two Grams.
"""

import numpy as np


def prep(base: np.ndarray, other: np.ndarray, unit: bool) -> np.ndarray:
    """Z = [B, D] for the edit base -> other, centred, optionally unit rows."""
    b = base.astype(np.float64)
    s = other.astype(np.float64)
    if unit:
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        s /= np.linalg.norm(s, axis=1, keepdims=True)
    d = s - b
    b -= b.mean(0)
    d -= d.mean(0)
    return np.hstack([b, d])


def _m(d: int) -> np.ndarray:
    z, i = np.zeros((d, d)), np.eye(d)
    return np.block([[z, i], [i, i]])


def inner(z1: np.ndarray, z2: np.ndarray) -> float:
    """<dG1, dG2>_F = tr(M Z1ᵀZ2 M Z2ᵀZ1)."""
    m1, m2 = _m(z1.shape[1] // 2), _m(z2.shape[1] // 2)
    c = z1.T @ z2
    return float(np.trace(m1 @ c @ m2 @ c.T))


def spectrum(z: np.ndarray) -> np.ndarray:
    """Nonzero eigenvalues of dG, by |value| descending."""
    k = z.T @ z
    w, v = np.linalg.eigh(k)
    root = v @ np.diag(np.sqrt(np.clip(w, 0, None))) @ v.T
    ev = np.linalg.eigvalsh(root @ _m(z.shape[1] // 2) @ root)
    return ev[np.argsort(-np.abs(ev))]


def against(z: np.ndarray, teacher: np.ndarray) -> float:
    """<dG, T0> / ||T0||_F, with T0 the trace-free part of the teacher Gram T Tᵀ.

    The identity component is dropped because any unstructured edit D adds
    D Dᵀ ~ c I, and <I, T Tᵀ> / ||T Tᵀ|| is a per-teacher constant (an
    effective-rank term) that would favour flat-spectrum teachers.
    """
    t = teacher.astype(np.float64)
    t -= t.mean(0)
    n = len(t)
    m = _m(z.shape[1] // 2)
    p = z.T @ t
    tr_t = float(np.sum(t * t))
    tr_dg = float(np.trace(m @ (z.T @ z)))
    norm0 = np.sqrt(np.linalg.norm(t.T @ t) ** 2 - tr_t**2 / n)
    return float((np.trace(m @ p @ p.T) - tr_dg * tr_t / n) / norm0)
