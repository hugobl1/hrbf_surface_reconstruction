"""Gaussian HRBF initialization in the renderer's coefficient convention."""

import math


def closed_form_factors(radii, eta):
    """Return constant a and per-point b for effective radii (supplement, Eq. 9).

    The renderer uses a Gaussian divided by 2π and a displacement divided by R,
    so α = a/(2π) and β = R b n/(2π). The field offset is fixed at 0.5.
    """
    if type(eta) not in (int, float) or not math.isfinite(eta) or eta < 0:
        raise ValueError("closed_form_eta must be a finite non-negative number")
    # Paper, Eqs. 14–15: solve each diagonal block independently.
    a = -math.pi / (1.0 + eta)
    b = 2.0 * math.pi * radii / (1.0 + eta * radii**2)
    return a, b
