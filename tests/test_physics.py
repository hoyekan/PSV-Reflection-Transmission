"""Physical checks independent of the production boundary-matrix assembly."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plot_zoeppritz as z


def wave_state(vp, vs, rho, p, vertical_sign, mode):
    """Compute (ux,uz,sigma_xz,sigma_zz) from derivatives and Hooke's law.

    Unit potential, omega=1. This deliberately does not reuse the production
    matrix, its traction identities, or its vertical-wavenumber helper.
    """
    speed = vp if mode == "P" else vs
    radicand = speed**-2 - p**2
    q = np.sqrt(radicand) if radicand >= 0 else -1j * np.sqrt(-radicand)
    dx, dz = -1j * p, 1j * vertical_sign * q
    ux, uz = (dx, dz) if mode == "P" else (-dz, dx)
    mu, lam = rho * vs**2, rho * (vp**2 - 2 * vs**2)
    sxz = mu * (dz * ux + dx * uz)
    szz = lam * (dx * ux + dz * uz) + 2 * mu * dz * uz
    return np.array([ux, uz, sxz, szz])


def direct_solution(model, angle):
    """Solve continuity using independently constructed physical field states."""
    a1, b1, r1, a2, b2, r2 = model
    p = np.sin(np.deg2rad(angle)) / a1
    incident = wave_state(a1, b1, r1, p, 1, "P")
    states = [
        wave_state(a1, b1, r1, p, -1, "P"),
        wave_state(a1, b1, r1, p, -1, "S"),
        wave_state(a2, b2, r2, p, 1, "P"),
        wave_state(a2, b2, r2, p, 1, "S"),
    ]
    matrix = np.column_stack([states[0], states[1], -states[2], -states[3]])
    scale = np.max(np.abs(matrix), axis=1)
    potential = np.linalg.solve(matrix / scale[:, None], -incident / scale)
    return potential * np.array([1, a1 / b1, a1 / a2, a1 / b2]), incident, states


@pytest.mark.parametrize(
    "model",
    [
        z.DEFAULT_MODEL,
        (3000, 1500, 2400, 6500, 3600, 2900),
        (5000, 2700, 2700, 3000, 1500, 2400),
        (2400, 2000, 2400, 2600, 2100, 2500),
    ],
)
def test_independent_hooke_solution_and_flux(model):
    angles = [0, 1e-8, 20, 40, 65, 85, 89.9]
    actual, energy = z.zoeppritz(*model, angles)
    a1, b1, _r1, a2, b2, _r2 = model
    for j, angle in enumerate(angles):
        expected, incident, states = direct_solution(model, angle)
        assert_allclose(actual[j], expected, rtol=3e-10, atol=3e-11)
        potential = actual[j] / np.array([1, a1 / b1, a1 / a2, a1 / b2])
        residual = incident + states[0] * potential[0] + states[1] * potential[1]
        residual -= states[2] * potential[2] + states[3] * potential[3]
        scale = np.abs(incident) + sum(np.abs(s * c) for s, c in zip(states, potential))
        assert np.max(np.abs(residual) / np.maximum(scale, 1e-15)) < 2e-10
        # Average normal power from -Re(traction dot conjugate(velocity))/2.
        incident_power = abs(-0.5 * np.real(np.dot(incident[2:], (1j * incident[:2]).conj())))
        powers = [
            abs(-0.5 * np.real(np.dot((s * c)[2:], (1j * (s * c)[:2]).conj())))
            for s, c in zip(states, potential)
        ]
        assert_allclose(energy[j], np.array(powers) / incident_power, atol=3e-10, rtol=3e-10)
    assert_allclose(energy.sum(axis=1), 1, atol=3e-12)


def test_normal_incidence_impedance_and_identical_media():
    coefficients, _ = z.zoeppritz(*z.DEFAULT_MODEL, 0)
    z1, z2 = 2400 * 3000, 2700 * 5000
    assert_allclose(coefficients[0], [(z2 - z1) / (z1 + z2), 0, 2 * z1 / (z1 + z2), 0], atol=1e-14)
    coefficients, energy = z.zoeppritz(3000, 1500, 2400, 3000, 1500, 2400, [0, 25, 80, 89.9])
    assert_allclose(coefficients, np.tile([0, 0, 1, 0], (4, 1)), atol=5e-11)
    assert_allclose(energy, np.tile([0, 0, 1, 0], (4, 1)), atol=5e-11)


def test_radiation_branch_and_nonzero_evanescent_amplitude():
    q = z.kz(5000, 0.05, 2 * np.pi * 30)
    assert q.imag < 0
    assert abs(np.exp(1j * q * (-100))) < abs(np.exp(1j * q * (-10))) < 1
    assert abs(np.exp(-1j * q * 100)) < abs(np.exp(-1j * q * 10)) < 1
    coefficients, energy = z.zoeppritz(*z.DEFAULT_MODEL, [50])
    assert abs(coefficients[0, 2]) > 0.01
    assert energy[0, 2] == 0
    # Conjugation preserves normal flux, so the radiation branch needs its own check.
    assert coefficients[0, 0].imag > 0


def test_identical_media_extremely_close_to_grazing():
    # Energy alone passes even with spurious grazing reflection if q_TP is
    # computed by subtracting rounded sin(i)**2 from 1.
    angles = [89.999, 89.99999, 89.9999999]
    coefficients, energy = z.zoeppritz(3000, 1500, 2400, 3000, 1500, 2400, angles)
    assert_allclose(coefficients, np.tile([0, 0, 1, 0], (3, 1)), atol=2e-12)
    assert_allclose(energy, np.tile([0, 0, 1, 0], (3, 1)), atol=2e-12)


def test_critical_angles_and_neighbourhoods():
    model = (3000, 1500, 2400, 6500, 3600, 2900)
    critical = z.critical_angles(model[0], model[3], model[4])
    assert len(critical) == 2
    for angle, _ in critical:
        coefficients, energy = z.zoeppritz(*model, [angle - 1e-6, angle, angle + 1e-6])
        assert np.isfinite(coefficients).all()
        assert_allclose(energy.sum(axis=1), 1, atol=2e-11)
        assert_allclose(coefficients[0], coefficients[2], atol=0.003)
    _, energy = z.zoeppritz(*model, [70, 89.9])
    assert_allclose(energy[:, 2:], 0, atol=0)


@pytest.mark.parametrize("ratio", [1.2, np.sqrt(2), np.sqrt(3), 2.0, 3.0])
def test_free_surface_against_zero_traction(ratio):
    a, b = 1500 * ratio, 1500
    angles = [0, 1e-8, 25, 50, 80, 89.99]
    rp, rsv, total = z.free_surface(a, b, angles)
    assert_allclose([rp[0], rsv[0]], [-1, 0], atol=1e-14)
    assert_allclose(total, 1, atol=2e-13)
    for i, angle in enumerate(angles):
        p = np.sin(np.deg2rad(angle)) / a
        incident = wave_state(a, b, 2400, p, 1, "P")[2:]
        reflected = np.column_stack(
            [
                wave_state(a, b, 2400, p, -1, "P")[2:],
                wave_state(a, b, 2400, p, -1, "S")[2:],
            ]
        )
        expected = np.linalg.solve(reflected, -incident)
        assert_allclose([rp[i], rsv[i]], expected, atol=2e-9, rtol=1e-8)


def test_free_surface_grazing_exception_and_elimination_zero():
    assert z.free_surface(3000, 1500, 89.99999)[0][0] < -0.9999
    assert z.free_surface(np.sqrt(2) * 1500, 1500, 89.99999)[0][0] > 0.9999
    # A stable negative-lambda medium crosses r_beta**2=1 internally.
    angle = np.rad2deg(np.arcsin(1.2 / np.sqrt(2)))
    rp, rsv, total = z.free_surface(1800, 1500, angle)
    assert_allclose([rp[0], rsv[0], total[0]], [1, 0, 1], atol=2e-14)


def test_random_models_frequency_and_units():
    rng = np.random.default_rng(427)
    angles = np.array([0, 10, 35, 60, 80, 89.0])
    for _ in range(40):
        b1, b2 = rng.uniform(800, 4000, 2)
        a1, a2 = np.array([b1, b2]) * rng.uniform(1.2, 2.8, 2)
        r1, r2 = rng.uniform(1000, 4000, 2)
        model = (a1, b1, r1, a2, b2, r2)
        coefficients, energy = z.zoeppritz(*model, angles)
        assert_allclose(energy.sum(axis=1), 1, atol=3e-11)
        assert (energy >= 0).all()
        assert_allclose(coefficients, z.zoeppritz(*model, angles, w=1e-10)[0], atol=0)
        scaled = (a1 / 1000, b1 / 1000, r1 / 1000, a2 / 1000, b2 / 1000, r2 / 1000)
        assert_allclose(coefficients, z.zoeppritz(*scaled, angles)[0], atol=3e-12)


def test_avo_rearrangement_and_weak_contrast_convergence():
    ar, shuey = z.approximations(*z.DEFAULT_MODEL, [0, 10, 30, 36])
    assert_allclose(ar, shuey, atol=3e-16)
    errors = []
    for eps in [0.02, 0.01, 0.005]:
        model = (
            3000,
            1500,
            2400,
            3000 * (1 + eps),
            1500 * (1 + 0.7 * eps),
            2400 * (1 + 0.3 * eps),
        )
        exact = z.zoeppritz(*model, [0, 15, 30])[0][:, 0].real
        approximate = z.approximations(*model, [0, 15, 30])[0]
        errors.append(np.max(np.abs(exact - approximate)))
    assert errors[1] < errors[0] / 3
    assert errors[2] < errors[1] / 3
    critical = z.critical_angles(3000, 5000, 2700)[0][0]
    for angle in [critical, critical + 1, 50]:
        with pytest.raises(ValueError, match="critical"):
            z.approximations(*z.DEFAULT_MODEL, angle)


@pytest.mark.parametrize("angles", [-1, 90, 91, np.nan, np.inf, [], [[20]], 1 + 2j])
def test_invalid_angles(angles):
    for function, args in [
        (z.zoeppritz, z.DEFAULT_MODEL),
        (z.free_surface, (3000, 1500)),
        (z.approximations, z.DEFAULT_MODEL),
    ]:
        with pytest.raises(ValueError):
            function(*args, angles)


@pytest.mark.parametrize(
    "model",
    [
        (3000, 0, 2400, 5000, 2700, 2700),
        (1000, 1500, 2400, 5000, 2700, 2700),
        (3000, 1500, -1, 5000, 2700, 2700),
        (np.inf, 1500, 2400, 5000, 2700, 2700),
        (3000 + 1j, 1500, 2400, 5000, 2700, 2700),
    ],
)
def test_invalid_solids(model):
    with pytest.raises(ValueError):
        z.zoeppritz(*model, 20)


def test_shapes_frequency_and_phase():
    assert z.zoeppritz(*z.DEFAULT_MODEL, 0)[0].shape == (1, 4)
    assert z.free_surface(3000, 1500, 0)[0].shape == (1,)
    for w in [0, -1, np.nan, 1j]:
        with pytest.raises(ValueError):
            z.zoeppritz(*z.DEFAULT_MODEL, 20, w=w)
    assert_allclose(z.clean_phase([1, -1, 1j, -1j]), [0, 180, 90, -90])
    assert np.isnan(z.clean_phase(0))
    assert z.clean_phase(-1) == 180


@pytest.mark.parametrize("free", [False, True])
def test_cli_csv_and_plots(tmp_path, free):
    image, csv = tmp_path / "plot.png", tmp_path / "curves.csv"
    cmd = [
        sys.executable,
        str(Path(z.__file__)),
        "--out",
        str(image),
        "--csv",
        str(csv),
    ]
    if free:
        cmd.append("--free-surface")
    completed = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert not completed.stderr
    assert image.stat().st_size > 10000
    data = np.genfromtxt(csv, delimiter=",", names=True)
    assert len(data) == 1200
    assert_allclose(data["energy_sum"], 1, atol=2e-11)
    assert data["angle_deg"][0] == 0
