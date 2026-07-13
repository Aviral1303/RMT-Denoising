"""Random Matrix Theory covariance denoising.

Implements the Marchenko-Pastur eigenvalue distribution and the classic
eigenvalue-clipping estimator of Laloux, Cizeau, Bouchaud & Potters (1999):
eigenvalues of the sample correlation matrix below the MP upper edge are
treated as noise and flattened to a common value chosen to preserve the
trace, while the signal eigenvectors (market + sector factors) are kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def mp_edges(q: float, sigma2: float = 1.0) -> tuple[float, float]:
    """Marchenko-Pastur support edges for aspect ratio q = N/T."""
    sq = np.sqrt(q)
    return sigma2 * (1 - sq) ** 2, sigma2 * (1 + sq) ** 2


def mp_pdf(lam: np.ndarray, q: float, sigma2: float = 1.0) -> np.ndarray:
    """Marchenko-Pastur density evaluated at eigenvalues `lam`."""
    lo, hi = mp_edges(q, sigma2)
    lam = np.asarray(lam, dtype=float)
    pdf = np.zeros_like(lam)
    inside = (lam > lo) & (lam < hi)
    x = lam[inside]
    pdf[inside] = np.sqrt((hi - x) * (x - lo)) / (2 * np.pi * q * sigma2 * x)
    return pdf


@dataclass
class ClipResult:
    cov: np.ndarray          # denoised covariance
    corr: np.ndarray         # denoised correlation
    eigenvalues: np.ndarray  # sample correlation eigenvalues (descending)
    n_signal: int            # eigenvalues above the MP edge
    lambda_max: float        # MP upper edge used for the cut
    q: float                 # N/T aspect ratio


def clip_covariance(returns: np.ndarray) -> ClipResult:
    """Eigenvalue-clipped covariance estimate from a (T x N) return matrix.

    Works on the correlation matrix: eigenvalues above the MP upper edge
    (computed with sigma^2 reduced by the variance the signal modes absorb,
    following Bouchaud & Potters) are kept; the rest are replaced by their
    average so the trace — total variance — is unchanged. Sample variances
    are reapplied on the diagonal.
    """
    X = np.asarray(returns, dtype=float)
    T, N = X.shape
    q = N / T
    std = X.std(axis=0, ddof=1)
    corr = np.corrcoef(X, rowvar=False)
    eigval, eigvec = np.linalg.eigh(corr)   # ascending
    eigval, eigvec = eigval[::-1], eigvec[:, ::-1]

    # Noise scale correction (Laloux et al.): the market mode absorbs a
    # large share of total variance, so the noise bulk fits MP with
    # sigma^2 = 1 - lambda_market / N rather than 1.
    sigma2 = max(1.0 - eigval[0] / N, 1e-12)
    _, lam_max = mp_edges(q, sigma2)
    n_signal = int(np.sum(eigval > lam_max))

    clipped = eigval.copy()
    if n_signal < N:
        noise = eigval[n_signal:]
        clipped[n_signal:] = max(noise.mean(), 1e-10)
    corr_c = (eigvec * clipped) @ eigvec.T
    # Renormalize to a true correlation matrix (unit diagonal)
    d = np.sqrt(np.diag(corr_c))
    corr_c = corr_c / np.outer(d, d)
    cov_c = corr_c * np.outer(std, std)
    return ClipResult(cov_c, corr_c, eigval, n_signal, lam_max, q)


def condition_number(mat: np.ndarray) -> float:
    w = np.linalg.eigvalsh(mat)
    return float(w[-1] / max(w[0], 1e-300))
