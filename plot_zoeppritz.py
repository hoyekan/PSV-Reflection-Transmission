"""P-incidence P-SV coefficients at welded elastic interfaces and free surfaces.

Medium 1 occupies z>0, medium 2 z<0; time convention exp(+i*omega*t).
Incident/transmitted potentials have exp(+i*kz*z), reflected potentials
exp(-i*kz*z). Outgoing evanescent waves therefore require Im(kz)<=0.
SV polarity follows u=(-psi_z, psi_x). Only lossless, homogeneous, isotropic,
elastically stable solids and incident P are implemented (not fluids or SV
incidence). Use consistent velocity and density units; plot labels assume SI.

Examples usage via CLI:
    python plot_zoeppritz.py --csv curves.csv
    python plot_zoeppritz.py --free-surface --csv free_surface.csv
    python plot_zoeppritz.py --model 3000 1500 2400 5000 2700 2700
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

DEFAULT_MODEL = (3000.0, 1500.0, 2400.0, 5000.0, 2700.0, 2700.0)
COEFFICIENT_NAMES = ("R_PP", "R_PS", "T_PP", "T_PS")
SERIES = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
# Blue, Orange, Green/Teal, Magenta/Pink


def _positive_scalar(value: float, name: str) -> float:
    """Require a finite positive real scalar without silently dropping a phase."""
    if np.iscomplexobj(value) or np.ndim(value) != 0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return value


def _solid(a: float, b: float, rho: float, name: str) -> tuple[float, float, float]:
    """Require rho>0, mu>0 and K>0; negative lambda is allowed for stable solids."""
    a, b, rho = (
        _positive_scalar(v, f"{name} {key}") for v, key in ((a, "Vp"), (b, "Vs"), (rho, "density"))
    )
    if a / b <= np.sqrt(4.0 / 3.0):
        raise ValueError(f"{name} requires Vp**2 > (4/3)*Vs**2 for positive bulk modulus")
    return a, b, rho


def _angles(deg: ArrayLike) -> NDArray[np.float64]:
    """Validate a scalar or nonempty 1D sequence of incidence angles in [0,90)."""
    if np.iscomplexobj(deg):
        raise ValueError("angles must be real")
    angles = np.atleast_1d(np.asarray(deg, dtype=float))
    if angles.ndim != 1 or angles.size == 0:
        raise ValueError("angles must be a scalar or nonempty one-dimensional sequence")
    if not np.all(np.isfinite(angles)) or np.any((angles < 0) | (angles >= 90)):
        raise ValueError("angles must be finite and satisfy 0 <= angle < 90 degrees")
    return angles


def kz(v: float, kx: ArrayLike, w: float) -> NDArray[np.complex128]:
    """Return the outgoing vertical wavenumber for exp(+i*omega*t).

    Parameters
    ----------
    v : float
        Positive wave speed, in m/s when using SI units.
    kx : array_like
        Real horizontal wavenumber, in rad/m when using SI units.
    w : float
        Positive angular frequency in rad/s: w = 2*pi*frequency_hz.

    Returns
    -------
    complex scalar or ndarray
        Vertical wavenumber with the same shape as kx. Propagating roots are
        positive real; evanescent roots are negative imaginary.

    Notes
    -----
    With medium 1 at z>0 and medium 2 at z<0, exp(+i*kz*z) decays into z<0
    and exp(-i*kz*z) decays into z>0. This sign follows from the complete
    time/spatial convention, not from a principal-root rule alone."""
    v, w = _positive_scalar(v, "velocity"), _positive_scalar(w, "angular frequency")
    if np.iscomplexobj(kx):
        raise ValueError("horizontal wavenumber must be real for this lossless solver")
    kx = np.asarray(kx, dtype=float)
    if not np.all(np.isfinite(kx)):
        raise ValueError("horizontal wavenumber must be finite")
    return np.sqrt(((w / v) - np.abs(kx)) * ((w / v) + np.abs(kx)) + 0j).conj()


def zoeppritz(
    a1: float,
    b1: float,
    r1: float,
    a2: float,
    b2: float,
    r2: float,
    deg: ArrayLike,
    w: float = 2.0 * np.pi * 30.0,
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Solve the welded-interface problem for incident P and return normal fluxes.

    Parameters
    ----------
    a1, b1, r1 : float
        Medium-1 P speed, SV speed and density (Vp1, Vs1, rho1).
    a2, b2, r2 : float
        Medium-2 P speed, SV speed and density (Vp2, Vs2, rho2).
    deg : array_like
        Incident P angle measured from the interface normal, in degrees.
        Supply a scalar or nonempty 1D sequence satisfying 0 <= deg < 90.
    w : float, optional
        Positive angular frequency in rad/s. The lossless, nondispersive
        coefficients are frequency independent; w does not enter the scaled solve.

    Returns
    -------
    coefficients : complex ndarray, shape (N, 4)
        Dimensionless analytic displacement coefficients, with columns ordered
        R_PP, R_PS, T_PP, T_PS. P is the incident mode; the second letter is
        the scattered mode, with S denoting SV. R and T indicate the side.
    energies : float ndarray, shape (N, 4)
        Outgoing normal energy-flux fractions in the same column order,
        normalized by incident normal flux. Each row should sum to one.
        Scalar angle input still produces one row, shape (1, 4).

    Raises
    ------
    ValueError
        If properties or angles are nonfinite, nonreal or outside the supported
        domain. Each solid requires rho>0, Vs>0 and Vp**2>(4/3)*Vs**2.
    numpy.linalg.LinAlgError
        If the numerical boundary matrix is singular.

    Notes
    -----
    Use consistent speed and density units; plotting labels assume m/s and kg/m^3.
    The matrix in theory Section 6 solves for potential ratios. Multiplication
    by [1, Vp1/Vs1, Vp1/Vp2, Vp1/Vs2] converts them to the returned convention.
    For evanescent modes these are analytic scalar amplitudes, not Euclidean
    displacement norms. Their normal flux is zero even when amplitude is nonzero.
    Exactly grazing incidence has zero incident normal flux and is excluded.
    The time factor is exp(+i*omega*t); SV polarity follows u=(-psi_z, psi_x)."""
    a1, b1, r1 = _solid(a1, b1, r1, "medium 1")
    a2, b2, r2 = _solid(a2, b2, r2, "medium 2")
    _positive_scalar(w, "angular frequency")
    angles = _angles(deg)
    theta = np.deg2rad(angles)
    # Nondimensionalize velocity by Vp1 and density by rho1 to remove omega
    # and avoid mixing small displacement rows with huge SI traction rows.
    # These p and q variables equal Vp1 times the physical slownesses (s/m).
    # mu is scaled by rho1*Vp1**2; n below is M/(rho1*omega**2) in Section 6.
    p, qa1 = np.sin(theta), np.cos(theta)
    # q**2 = (Vp1/v)**2 - sin(i)**2, rewritten to retain cos(i)**2.
    # Subtracting sin(i)**2 from 1 loses all grazing-angle information once
    # sin(i) rounds to 1, even for an otherwise invisible identical interface.
    qb1, qa2, qb2 = (
        np.sqrt(((a1 / v) - 1) * ((a1 / v) + 1) + qa1**2 + 0j).conj() for v in (b1, a2, b2)
    )
    mu1, mu2 = (b1 / a1) ** 2, (r2 / r1) * (b2 / a1) ** 2
    n1, n2 = 1.0 - 2 * mu1 * p**2, r2 / r1 - 2 * mu2 * p**2
    # Columns are potential ratios [R_PP, R_PS, T_PP, T_PS]. Rows enforce
    # continuity of [u_x, u_z, sigma_xz, sigma_zz], with the signs in Section 6.
    # Each angle has its own 4x4 matrix; rhs contains the unit incident P field.
    matrix = np.empty((angles.size, 4, 4), dtype=complex)
    matrix[:, 0] = np.stack([p, -qb1, -p, -qb2], axis=-1)
    matrix[:, 1] = np.stack([-qa1, -p, -qa2, p], axis=-1)
    matrix[:, 2] = np.stack([2 * mu1 * p * qa1, -n1, 2 * mu2 * p * qa2, n2], axis=-1)
    matrix[:, 3] = np.stack([n1, 2 * mu1 * p * qb1, -n2, 2 * mu2 * p * qb2], axis=-1)
    rhs = np.stack([-p, -qa1, 2 * mu1 * p * qa1, -n1], axis=-1)
    # Row equilibration preserves the equations; solve rather than invert.
    # The singleton RHS dimension works with both NumPy 1.x and 2.x.
    scale = np.max(np.abs(matrix), axis=-1)
    potential = np.linalg.solve(matrix / scale[..., None], (rhs / scale)[..., None])[..., 0]
    coefficients = potential * np.array([1.0, a1 / b1, a1 / a2, a1 / b2])
    # Potential normal flux is proportional to rho*Re(q)*|A|**2. Computing
    # it directly avoids cancelling velocity factors after conversion.
    weights = np.stack([qa1, qb1.real, (r2 / r1) * qa2.real, (r2 / r1) * qb2.real], axis=-1)
    energies = np.abs(potential) ** 2 * weights / qa1[:, None]
    return coefficients, energies


def free_surface(a: float, b: float, deg: ArrayLike) -> tuple[NDArray, NDArray, NDArray]:
    """Return incident-P reflection at a traction-free surface.

    Parameters
    ----------
    a, b : float
        Halfspace P and SV speeds (Vp, Vs) in consistent units. They must
        describe a stable elastic solid: Vp**2 > (4/3)*Vs**2.
    deg : array_like
        Scalar or nonempty 1D sequence of incident P angles in degrees,
        measured from the surface normal, with 0 <= deg < 90.

    Returns
    -------
    rp : float ndarray, shape (N,)
        Reflected P potential divided by incident P potential.
    rsv : float ndarray, shape (N,)
        Reflected SV potential divided by incident P potential. Multiply by
        Vp/Vs to compare with the displacement R_PS returned by zoeppritz.
    energy_sum : float ndarray, shape (N,)
        Sum of reflected P and SV normal-flux fractions; it should equal one.

    Notes
    -----
    Density cancels from the zero-traction equations in theory Sections 7-8.
    The slowness formula is regular at normal incidence, where (rp,rsv)=(-1,0).
    Internally p and q are scaled by Vp; the dimensionless ratios are unchanged.
    Exactly grazing incidence is excluded. As the angle approaches 90 degrees,
    rp tends to -1 unless lambda=0 (Vp/Vs=sqrt(2)), when it tends to +1.
    The function uses the same domain validation as zoeppritz and raises
    ValueError for unsupported properties or angles."""
    a, b, _ = _solid(a, b, 1.0, "halfspace")
    theta = np.deg2rad(_angles(deg))
    p, qa = np.sin(theta), np.cos(theta)
    qb = np.sqrt((a / b) ** 2 - p**2)
    # This equals (Vp/Vs)**2 - 2*sin(i)**2. Retaining cos(i)**2 is useful
    # near grazing, especially for the lambda=0 case (Vp/Vs=sqrt(2)).
    d = ((a / b) ** 2 - 2.0) + 2.0 * qa**2
    coupling = 4 * p**2 * qa * qb
    denominator = d**2 + coupling
    rp = (coupling - d**2) / denominator
    rsv = -4 * p * qa * d / denominator
    # Cancel qa analytically instead of dividing by tiny cos(i) near grazing.
    converted_energy = (4 * p * d / denominator) ** 2 * qa * qb
    return rp, rsv, rp**2 + converted_energy


def critical_angles(a1: float, a2: float, b2: float) -> list[tuple[float, str]]:
    """List transmitted-mode critical angles for incident P.

    Parameters
    ----------
    a1 : float
        Positive incident P speed in medium 1.
    a2, b2 : float
        Positive transmitted P and SV speeds in medium 2, in the same units.

    Returns
    -------
    list of (float, str)
        Pairs of incident angle in degrees and mode label, sorted by angle.
        A mode has a critical angle below 90 degrees only if its speed exceeds
        a1. An empty list means no transmitted critical angle in that range."""
    a1 = _positive_scalar(a1, "incident Vp")
    modes = (
        (_positive_scalar(a2, "transmitted Vp"), "P critical"),
        (_positive_scalar(b2, "transmitted Vs"), "SV critical"),
    )
    return sorted((float(np.rad2deg(np.arcsin(a1 / v))), label) for v, label in modes if v > a1)


def approximations(
    a1: float,
    b1: float,
    r1: float,
    a2: float,
    b2: float,
    r2: float,
    deg: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate the average-angle Aki-Richards and three-term Shuey formulas.

    Parameters
    ----------
    a1, b1, r1, a2, b2, r2 : float
        Vp1, Vs1, rho1, Vp2, Vs2, rho2, with the same units and stable-solid
        conditions as zoeppritz.
    deg : array_like
        Scalar or nonempty 1D sequence of incident P angles in degrees,
        strictly below the first transmitted critical angle and below 90 degrees.

    Returns
    -------
    ar, shuey : float ndarrays, shape (N,)
        Approximations to the dimensionless displacement R_PP. These two
        algebraic forms agree to roundoff when evaluated with this convention.

    Raises
    ------
    ValueError
        If the model or angles are invalid, including critical/post-critical input.

    Notes
    -----
    Theory Section 9 defines theta=(i1+i2)/2, arithmetic property means and
    p_bar=sin(theta)/Vp_bar. This effective p_bar differs from the exact Snell
    parameter. Accuracy requires weak contrasts and distance from critical and
    grazing incidence; a real-valued result alone does not establish accuracy."""
    a1, b1, r1 = _solid(a1, b1, r1, "medium 1")
    a2, b2, r2 = _solid(a2, b2, r2, "medium 2")
    angles = _angles(deg)
    critical = critical_angles(a1, a2, b2)
    if critical and np.any(angles >= critical[0][0]):
        raise ValueError("linearized AVO requires angles strictly below the first critical angle")
    i1 = np.deg2rad(angles)
    theta = 0.5 * (i1 + np.arcsin(np.sin(i1) * a2 / a1))
    am, bm, rm = (a1 + a2) / 2, (b1 + b2) / 2, (r1 + r2) / 2
    da, db, dr = (a2 - a1) / am, (b2 - b1) / bm, (r2 - r1) / rm
    # shear*sin2 equals Vs_bar**2*p_bar**2 in the average-medium notation.
    sin2, shear = np.sin(theta) ** 2, (bm / am) ** 2
    ar = 0.5 * (1 - 4 * shear * sin2) * dr + 0.5 * da / np.cos(theta) ** 2 - 4 * shear * sin2 * db
    intercept = 0.5 * (dr + da)
    gradient = 0.5 * da - 2 * shear * (dr + 2 * db)
    shuey = intercept + gradient * sin2 + 0.5 * da * (np.tan(theta) ** 2 - sin2)
    return ar, shuey


def clean_phase(c: ArrayLike, tol: float = 1e-9, atol: float = 1e-12) -> NDArray:
    """Return principal phase in degrees, masking negligible amplitudes.

    Parameters
    ----------
    c : array_like
        Complex or real analytic amplitude coefficients; scalars are supported.
    tol : float, optional
        Nonnegative relative imaginary tolerance for treating c as real.
    atol : float, optional
        Nonnegative absolute amplitude threshold for reporting phase as NaN.

    Returns
    -------
    ndarray
        Phase in degrees with the input shape (a scalar input gives a 0D array).
        Nearly real negative coefficients use +180 degrees consistently.
        Coefficients with magnitude <= atol have undefined/masked phase."""
    if not np.isfinite(tol) or not np.isfinite(atol) or min(tol, atol) < 0:
        raise ValueError("phase tolerances must be finite and nonnegative")
    c = np.asarray(c, dtype=complex)
    real = np.abs(c.imag) <= tol * np.abs(c)
    phase = np.where(real, np.where(c.real >= 0, 0.0, 180.0), np.rad2deg(np.angle(c)))
    return np.where(np.abs(c) <= atol, np.nan, phase)


def _style_axis(ax, ylabel: str) -> None:
    """Apply consistent labels and unobtrusive plot styling."""
    ax.set(xlabel="P incidence angle (deg)", ylabel=ylabel)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def _mark_critical(ax, critical: list[tuple[float, str]]) -> None:
    """Mark each physical transmitted-mode critical angle."""
    for angle, label in critical:
        ax.axvline(angle, color="0.55", linewidth=1, linestyle="--")
        ax.annotate(
            label,
            (angle, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, -3),
            textcoords="offset points",
            va="top",
            fontsize=8,
        )


def plot_interface(model: ArrayLike = DEFAULT_MODEL, deg: ArrayLike | None = None):
    """Create the four-panel interface figure for an incident P wave.

    Parameters
    ----------
    model : sequence of six floats, optional
        Vp1, Vs1, rho1, Vp2, Vs2, rho2. SI units are assumed by the figure labels.
    deg : array_like or None, optional
        Incident angles in degrees. None selects 1200 samples from 0 to 89.9.

    Returns
    -------
    matplotlib.figure.Figure
        Magnitude, principal phase, pre-critical AVO and normal-energy residual
        panels. The caller displays/saves/closes the figure; this function does
        not select a backend or write files.

    Notes
    -----
    Coefficients use the displacement convention. Large contrasts can cause
    substantial linearization error. The residual plot uses a display floor
    of machine epsilon, while the numerical energy values remain unchanged."""
    import matplotlib.pyplot as plt

    a1, b1, r1, a2, b2, r2 = model
    angles = _angles(np.linspace(0, 89.9, 1200) if deg is None else deg)
    disp, energy = zoeppritz(*model, angles)
    critical = critical_angles(a1, a2, b2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for k, (name, color) in enumerate(zip(COEFFICIENT_NAMES, SERIES)):
        axes[0, 0].plot(angles, np.abs(disp[:, k]), color=color, label=name)
        phase = clean_phase(disp[:, k])
        # Break principal-phase wraps rather than drawing false vertical lines.
        phase[1:] = np.where(np.abs(np.diff(phase)) > 180, np.nan, phase[1:])
        axes[0, 1].plot(angles, phase, color=color, label=name)
    axes[0, 0].set_title("Analytic displacement coefficients")
    axes[0, 1].set(
        title="Principal phase (undefined at zero amplitude)",
        yticks=[-180, -90, 0, 90, 180],
        ylim=(-190, 190),
    )
    for ax, ylabel in zip(axes[0], ("|coefficient|", "Phase (deg)")):
        _style_axis(ax, ylabel)
        _mark_critical(ax, critical)
        ax.set_xlim(0, 90)
        ax.legend(frameon=False)
    limit = min(critical[0][0] if critical else 90.0, 89.9)
    mask = angles < 0.97 * limit
    ax = axes[1, 0]
    if np.any(mask):
        ar, shuey = approximations(*model, angles[mask])
        ax.plot(angles[mask], disp[mask, 0].real, label="Exact", color=SERIES[0])
        ax.plot(angles[mask], ar, "--", label="Aki-Richards", color=SERIES[1])
        ax.plot(angles[mask], shuey, ":", label="Shuey (same algebra)", color="0.2")
        ax.legend(frameon=False)
    _style_axis(ax, "R_PP")
    contrasts = [abs((v2 - v1) / ((v1 + v2) / 2)) for v1, v2 in ((a1, a2), (b1, b2), (r1, r2))]
    ax.set_title(f"Linearized AVO; largest relative contrast = {max(contrasts):.0%}")
    ax = axes[1, 1]
    residual = np.abs(energy.sum(axis=1) - 1)
    ax.semilogy(angles, np.maximum(residual, np.finfo(float).eps), color=SERIES[0])
    _style_axis(ax, "|sum of normal fluxes - 1|")
    ax.set_title("Energy check (display floor: machine epsilon)")
    _mark_critical(ax, critical)
    ax.set_xlim(0, 90)
    fig.suptitle(
        f"P-SV interface: (Vp, Vs, rho) = ({a1:g}, {b1:g}, {r1:g}) / ({a2:g}, {b2:g}, {r2:g}) [SI]"
    )
    return fig


def plot_free_surface(a: float = 3000, b: float = 1500, deg: ArrayLike | None = None):
    """Create the free-surface coefficient and normal-energy residual figure.

    Parameters
    ----------
    a, b : float, optional
        Halfspace Vp and Vs in m/s, as assumed by the figure labels.
    deg : array_like or None, optional
        Incident P angles in degrees. None selects 1000 samples from 0 to 89.9.

    Returns
    -------
    matplotlib.figure.Figure
        Two panels using the potential-amplitude convention of free_surface.
        The caller displays/saves/closes the figure. No file is written here."""
    import matplotlib.pyplot as plt

    angles = _angles(np.linspace(0, 89.9, 1000) if deg is None else deg)
    rp, rsv, total = free_surface(a, b, angles)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    axes[0].plot(angles, rp, label="R_P (potential)", color=SERIES[0])
    axes[0].plot(angles, rsv, label="R_SV (potential)", color=SERIES[1])
    axes[0].axhline(0, color="0.5", linewidth=0.7)
    axes[0].legend(frameon=False)
    axes[0].set_title("Free-surface reflection, incident P")
    axes[1].semilogy(angles, np.maximum(np.abs(total - 1), np.finfo(float).eps), color=SERIES[0])
    axes[1].set_title("Energy check (display floor: machine epsilon)")
    for ax, ylabel in zip(axes, ("Potential-amplitude ratio", "|energy sum - 1|")):
        _style_axis(ax, ylabel)
        ax.set_xlim(0, 90)
    fig.suptitle(f"Traction-free surface: Vp={a:g}, Vs={b:g} m/s")
    return fig


def main(argv: list[str] | None = None) -> None:
    """Run the plotting command-line interface and optional CSV export.

    Parameters
    ----------
    argv : list of str or None, optional
        Arguments excluding the executable/script name. None reads sys.argv.

    Notes
    -----
    The CLI selects a headless backend, saves a 600 dpi figure and closes it.
    --model takes Vp1 Vs1 rho1 Vp2 Vs2 rho2 in SI units. --free-surface uses
    the medium-1 properties. --csv writes explicitly named coefficients and
    normal-flux fractions; the free-surface CSV includes both potential and
    displacement conventions. Output paths are relative to the working directory
    unless absolute paths are supplied. Parent directories must already exist."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        nargs=6,
        type=float,
        default=DEFAULT_MODEL,
        metavar=("A1", "B1", "RHO1", "A2", "B2", "RHO2"),
        help="Vp1 Vs1 rho1 Vp2 Vs2 rho2 (m/s, kg/m^3)",
    )
    parser.add_argument("--out", type=Path, help="output image path")
    parser.add_argument("--csv", type=Path, help="export coefficients and normalized fluxes")
    parser.add_argument("--free-surface", action="store_true", help="traction-free P reflection")
    args = parser.parse_args(argv)
    try:
        _solid(*args.model[:3], "medium 1")
        if not args.free_surface:
            _solid(*args.model[3:], "medium 2")
    except ValueError as exc:
        parser.error(str(exc))
    # Headless CLI only: importing this module leaves Jupyter's backend intact.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    angles = np.linspace(0, 89.9, 1200)
    if args.free_surface:
        a1, b1 = args.model[:2]
        rp, rsv, total = free_surface(a1, b1, angles)
        fig = plot_free_surface(a1, b1, angles)
        output = args.out or Path("zoeppritz_free_surface.png")
        columns = np.column_stack([angles, rp, rsv, (a1 / b1) * rsv, rp**2, total - rp**2, total])
        header = "angle_deg,R_P_potential,R_SV_potential,R_PS_displacement,E_PP,E_PS,energy_sum"
    else:
        disp, energy = zoeppritz(*args.model, angles)
        total = energy.sum(axis=1)
        fig = plot_interface(args.model, angles)
        output = args.out or Path("zoeppritz_avo.png")
        columns = np.column_stack(
            [angles]
            + [f(disp[:, k]) for k in range(4) for f in (np.real, np.imag)]
            + [energy[:, k] for k in range(4)]
            + [total]
        )
        header = "angle_deg," + ",".join(f"{n}_re,{n}_im" for n in COEFFICIENT_NAMES)
        header += ",E_PP,E_PS,E_TP,E_TS,energy_sum"
        a1, _, r1, a2, _, r2 = args.model
        normal, _ = zoeppritz(*args.model, 0)
        z1, z2 = r1 * a1, r2 * a2
        print(f"normal R_PP={normal[0, 0].real:+.8f}; impedance={(z2 - z1) / (z2 + z1):+.8f}")
        print(f"normal T_PP={normal[0, 2].real:+.8f}; impedance={2 * z1 / (z1 + z2):+.8f}")
        for angle, label in critical_angles(a1, args.model[3], args.model[4]):
            print(f"{label}: {angle:.6f} deg")
    fig.savefig(output, dpi=600)
    plt.close(fig)
    print(f"saved {output}")
    print(f"max |energy sum - 1| = {np.max(np.abs(total - 1)):.3e}")
    if args.csv:
        np.savetxt(args.csv, columns, delimiter=",", header=header, comments="")
        print(f"saved {args.csv}")


if __name__ == "__main__":
    main()
