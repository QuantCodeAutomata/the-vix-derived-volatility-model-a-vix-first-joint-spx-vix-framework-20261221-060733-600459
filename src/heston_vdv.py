"""Heston specifics for the VDV framework (paper Section 2.8).

With X_t^2 = (1/Theta) E[int_t^{t+Theta} v_u du | F_t] and E[v_s | v_t] = eta + (v_t - eta) e^{-kappa (s-t)},
one gets X^2 = B v + eta (1 - B), B = (1 - e^{-Theta kappa}) / (Theta kappa), hence the exact quadratic coupling
v = psi(X) = X^2 / B + eta (1 - 1 / B), and by Ito the VIX diffusion dX = mu(X) dt + sigma(X) dW.
"""

import numpy as np


def heston_B(kappa: float, theta: float) -> float:
    """Return B = (1 - exp(-theta kappa)) / (theta kappa)."""
    return float((1.0 - np.exp(-theta * kappa)) / (theta * kappa))


def exact_coupling_coefficients(kappa: float, eta: float, theta: float) -> tuple[float, float, float]:
    """Return the exact coefficients (a0, a1, a2) = (eta (1 - 1/B), 0, 1/B) of psi(x) = a0 + a1 x + a2 x^2."""
    b = heston_B(kappa, theta)
    return eta * (1.0 - 1.0 / b), 0.0, 1.0 / b


def heston_vix_drift(x: np.ndarray, kappa: float, eta: float, xi: float, theta: float) -> np.ndarray:
    """Drift mu(x) of the Heston-implied VIX diffusion (Ito applied to X = sqrt(B v + eta (1 - B)))."""
    b = heston_B(kappa, theta)
    num = x**2 - eta * (1.0 - b)
    return (b * kappa * eta - kappa * num) / (2.0 * x) - b * xi**2 * num / (8.0 * x**3)


def heston_vix_diffusion(x: np.ndarray, kappa: float, eta: float, xi: float, theta: float) -> np.ndarray:
    """Diffusion sigma(x) = xi sqrt(B) sqrt(x^2 - eta (1 - B)) / (2 x); vanishes at x_min = sqrt(eta (1 - B))."""
    b = heston_B(kappa, theta)
    return xi * np.sqrt(b) / (2.0 * x) * np.sqrt(np.maximum(x**2 - eta * (1.0 - b), 0.0))
