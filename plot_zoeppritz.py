"""P-incidence P-SV coefficients at welded elastic interfaces and free surfaces.

Medium 1 occupies z>0, medium 2 z<0; time convention exp(+i*omega*t).
Incident/transmitted potentials have exp(+i*kz*z), reflected potentials
exp(-i*kz*z). Outgoing evanescent waves therefore require Im(kz)<=0.
SV polarity follows u=(-psi_z, psi_x). Only lossless, homogeneous, isotropic,
elastically stable solids and incident P are implemented (not fluids or SV
incidence). Use consistent velocity and density units; plot labels assume SI.

Examples:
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

    Positive real roots propagate; negative imaginary roots decay. In particular,
    exp(+i*kz*z) decays into z<0 and exp(-i*kz*z) decays into z>0.
    ``w`` is positive angular frequency (rad/s), and ``kx`` must be real.
    """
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
    """Return P-incidence displacement coefficients and normalized normal fluxes.

    Parameters: Vp1, Vs1, rho1, Vp2, Vs2, rho2, incidence in degrees. Both
    outputs have shape (N,4), even for scalar input, ordered R_PP,R_PS,T_PP,T_PS.
    Coefficients equal potential ratios times incident_speed/scattered_speed.
    Above critical angles they are analytic scalar coefficients, not Euclidean
    displacement norms. Evanescent modes can have nonzero amplitude and zero
    normal flux. Exactly 90 degrees is excluded because incident normal flux
    vanishes. ``w`` specifies positive angular frequency in rad/s; coefficients
    do not depend on frequency. Fluids and unstable elastic parameters are rejected.
    """
    a1, b1, r1 = _solid(a1, b1, r1, "medium 1")
    a2, b2, r2 = _solid(a2, b2, r2, "medium 2")
    _positive_scalar(w, "angular frequency")
    angles = _angles(deg)
    theta = np.deg2rad(angles)
    # Nondimensionalize velocity by Vp1 and density by rho1 to remove omega
    # and avoid mixing small displacement rows with huge SI traction rows.
    p, qa1 = np.sin(theta), np.cos(theta)
    # q**2 = (Vp1/v)**2 - sin(i)**2, rewritten to retain cos(i)**2.
    # Subtracting sin(i)**2 from 1 loses all grazing-angle information once
    # sin(i) rounds to 1, even for an otherwise invisible identical interface.
    qb1, qa2, qb2 = (
        np.sqrt(((a1 / v) - 1) * ((a1 / v) + 1) + qa1**2 + 0j).conj() for v in (b1, a2, b2)
    )
    mu1, mu2 = (b1 / a1) ** 2, (r2 / r1) * (b2 / a1) ** 2
    n1, n2 = 1.0 - 2 * mu1 * p**2, r2 / r1 - 2 * mu2 * p**2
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
    """Return R_P, R_SV in the *potential* convention and their energy sum.

    Returns three arrays of shape (N,). Multiply R_SV by Vp/Vs to obtain the
    displacement coefficient. The slowness form avoids cot(i) singularities:
    normal incidence is exactly (-1,0). Exactly grazing is excluded; the limit
    R_P -> -1 has an exception at lambda=0 (Vp/Vs=sqrt(2)), where R_P -> +1.
    Density cancels from the zero-traction problem.
    """
    a, b, _ = _solid(a, b, 1.0, "halfspace")
    theta = np.deg2rad(_angles(deg))
    p, qa = np.sin(theta), np.cos(theta)
    qb = np.sqrt((a / b) ** 2 - p**2)
    d = ((a / b) ** 2 - 2.0) + 2.0 * qa**2
    coupling = 4 * p**2 * qa * qb
    denominator = d**2 + coupling
    rp = (coupling - d**2) / denominator
    rsv = -4 * p * qa * d / denominator
    # Cancel qa analytically instead of dividing by tiny cos(i) near grazing.
    converted_energy = (4 * p * d / denominator) ** 2 * qa * qb
    return rp, rsv, rp**2 + converted_energy


def critical_angles(a1: float, a2: float, b2: float) -> list[tuple[float, str]]:
    """List transmitted P/SV critical angles for incident P in ascending order."""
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
    """Return equivalent average-angle Aki-Richards and three-term Shuey R_PP.

    Both use theta=(i1+i2)/2 and p_bar=sin(theta)/Vp_bar. This is the form
    rearranged in the derivation; p_bar differs from the exact Snell parameter.
    The outputs agree to roundoff. At/beyond critical incidence is rejected,
    not clipped. Accuracy requires weak contrasts and angles away from critical
    and grazing incidence; a real-valued result does not establish validity.
    """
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
    sin2, shear = np.sin(theta) ** 2, (bm / am) ** 2
    ar = 0.5 * (1 - 4 * shear * sin2) * dr + 0.5 * da / np.cos(theta) ** 2 - 4 * shear * sin2 * db
    intercept = 0.5 * (dr + da)
    gradient = 0.5 * da - 2 * shear * (dr + 2 * db)
    shuey = intercept + gradient * sin2 + 0.5 * da * (np.tan(theta) ** 2 - sin2)
    return ar, shuey


def clean_phase(c: ArrayLike, tol: float = 1e-9, atol: float = 1e-12) -> NDArray:
    """Return principal phase in degrees, masking negligible amplitudes with NaN.

    Near-real negative values use +180 degrees consistently. ``tol`` is relative
    imaginary tolerance; ``atol`` is the absolute amplitude threshold below
    which phase is not interpreted. Scalars and arrays are supported.
    """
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
    """Return an interface figure without changing Matplotlib's global backend."""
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
    """Return the free-surface figure in the potential-amplitude convention."""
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
    """Run the headless CLI and optionally export either mode to CSV."""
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
