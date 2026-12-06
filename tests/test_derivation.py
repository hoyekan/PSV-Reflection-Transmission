"""Exact symbolic checks of the derivation and its printed matrix entries."""

import re
from pathlib import Path

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

THEORY = Path(__file__).resolve().parents[1] / "theory"
SOURCE = (THEORY / "P_SV_Wave_Reflection_and_Transmission_Coefficients.tex").read_text(
    encoding="utf-8"
)
TRANSFORMATIONS = (*standard_transformations, implicit_multiplication_application)
NAMES = "kx ka1 kb1 ka2 kb2 mu1 mu2 N1 N2 A1 a1 b1 r1 a2 b2 r2 si1 ci1 sj1 cj1 si2 ci2 sj2 cj2 ra rb p qa qb d D0 da db dr a b rho theta pbar".split()
SYMBOLS = {name: sp.Symbol(name, real=True) for name in NAMES}


def fraction_arguments(source, start):
    """Read two balanced braced arguments of a LaTeX fraction."""
    arguments = []
    for _ in range(2):
        while source[start].isspace():
            start += 1
        assert source[start] == "{"
        depth, end = 1, start + 1
        while depth:
            depth += (source[end] == "{") - (source[end] == "}")
            end += 1
        arguments.append(source[start + 1 : end - 1])
        start = end
    return arguments, start


def expression(source):
    """Parse the limited algebraic LaTeX used in the displayed coefficient matrices.

    Reading entries from the actual source makes sign or factor changes in the
    document visible to these tests. This is not a general LaTeX parser.
    """
    source = source.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    while r"\frac" in source:
        start = source.index(r"\frac")
        arguments, end = fraction_arguments(source, start + len(r"\frac"))
        numerator, denominator = (str(expression(arg)) for arg in arguments)
        source = source[:start] + f"(({numerator})/({denominator}))" + source[end:]
    source = re.sub(r"k_\{z\\alpha_?([12])\}", r" ka\1 ", source)
    source = re.sub(r"k_\{z\\beta_?([12])\}", r" kb\1 ", source)
    source = re.sub(r"\\sin\s+2([ij])_([12])", lambda m: f"(2*s{m[1]}{m[2]}*c{m[1]}{m[2]})", source)
    source = re.sub(
        r"\\cos\s+2([ij])_([12])", lambda m: f"(c{m[1]}{m[2]}**2-s{m[1]}{m[2]}**2)", source
    )
    source = re.sub(r"\\(sin|cos)\s+([ij])_([12])", lambda m: f" {m[1][0]}{m[2]}{m[3]} ", source)
    for token, name in [
        (r"k_x", "kx"),
        (r"M_1", "N1"),
        (r"M_2", "N2"),
        (r"A_1", "A1"),
        (r"r_\alpha", "ra"),
        (r"r_\beta", "rb"),
        (r"q_\alpha", "qa"),
        (r"q_\beta", "qb"),
        (r"D_0", "D0"),
        (r"\Delta\alpha", "da"),
        (r"\Delta\beta", "db"),
        (r"\Delta\rho", "dr"),
        (r"\bar p", "pbar"),
    ]:
        source = source.replace(token, f" {name} ")
    for token, name in [(r"\alpha", "a"), (r"\beta", "b"), (r"\rho", "r"), (r"\mu", "mu")]:
        source = re.sub(re.escape(token) + r"_([12])", lambda m: f" {name}{m[1]} ", source)
    for token, name in [(r"\alpha", "a"), (r"\beta", "b"), (r"\rho", "rho")]:
        source = source.replace(token, f" {name} ")
    for token in [r"\left", r"\right", r"\displaystyle", r"\,", r"\quad", r"\qquad"]:
        source = source.replace(token, " ")
    for name in ["sin", "cos", "tan"]:
        source = source.replace("\\" + name + r"^2\theta", f"{name}(theta)**2")
    source = source.replace("^", "**").replace("{", "(").replace("}", ")")
    return parse_expr(source, local_dict=SYMBOLS, transformations=TRANSFORMATIONS)


def matrices():
    """Read every pmatrix, retaining the raw entries for vector identification."""
    result = []
    for body in re.findall(r"\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}", SOURCE, re.S):
        rows = re.split(r"\\\\(?:\[\d+pt\])?", body.strip())
        result.append([[entry.strip() for entry in row.split("&")] for row in rows if row.strip()])
    return result


def check_zero(value):
    """Require exact symbolic equality, entry by entry, without numerical tolerance."""
    for entry in value if isinstance(value, sp.MatrixBase) else [value]:
        assert sp.factor(entry) == 0, entry


def avo_formulas():
    """Read the average-angle AVO formulas from the derivation."""
    match = re.search(r"R\(\\theta\) \\approx (.*?)\\qquad", SOURCE, re.S)
    assert match
    ar = expression(match[1].rstrip().rstrip(","))
    coefficients = []
    for name in ["R_0", "G", "F"]:
        match = re.search(re.escape(name) + r" = (.*?)\n\\end\{equation\}", SOURCE, re.S)
        assert match
        coefficients.append(expression(match[1]))
    return ar, coefficients


def potential_system():
    """Construct the printed potential system from symbolic wavenumbers."""
    k, ka1, kb1, ka2, kb2, mu1, mu2, n1, n2 = (
        SYMBOLS[name] for name in "kx ka1 kb1 ka2 kb2 mu1 mu2 N1 N2".split()
    )
    matrix = sp.Matrix(
        [
            [k, -kb1, -k, -kb2],
            [-ka1, -k, -ka2, k],
            [
                2 * mu1 * k * ka1,
                mu1 * (k * k - kb1 * kb1),
                2 * mu2 * k * ka2,
                -mu2 * (k * k - kb2 * kb2),
            ],
            [n1, 2 * mu1 * k * kb1, -n2, 2 * mu2 * k * kb2],
        ]
    )
    rhs = sp.Matrix([-k, -ka1, 2 * mu1 * k * ka1, -n1])
    return matrix, rhs


def test_source_copies_and_every_potential_matrix():
    assert SOURCE == (THEORY / "P-SV Wave Reflection and Transmission Coefficients.txt").read_text(
        encoding="utf-8"
    )
    expected, rhs = potential_system()
    matrix_count = vector_count = 0
    for raw in matrices():
        if len(raw) == 4 and len(raw[0]) == 4 and "k_x" in raw[0][0]:
            check_zero(sp.Matrix([[expression(v) for v in row] for row in raw]) - expected)
            matrix_count += 1
        if len(raw) == 4 and len(raw[0]) == 1 and "k_x" in raw[0][0] and "-" in raw[0][0]:
            actual = sp.Matrix([expression(row[0]) for row in raw])
            multiplier = SYMBOLS["A1"] if "A_1" in raw[0][0] else 1
            check_zero(actual - rhs * multiplier)
            vector_count += 1
    assert matrix_count == 3
    assert vector_count == 3


def test_displacement_stress_and_navier_identities():
    x, z, t = sp.symbols("x z t", real=True)
    lam, mu, rho = sp.symbols("lambda mu rho", real=True)
    phi, psi = sp.Function("phi")(x, z, t), sp.Function("psi")(x, z, t)

    def lap(f):
        return sp.diff(f, x, 2) + sp.diff(f, z, 2)

    u = sp.Matrix([sp.diff(phi, x) - sp.diff(psi, z), sp.diff(phi, z) + sp.diff(psi, x)])
    div = sp.diff(u[0], x) + sp.diff(u[1], z)
    check_zero(div - lap(phi))
    sxx = lam * div + 2 * mu * sp.diff(u[0], x)
    szz = lam * div + 2 * mu * sp.diff(u[1], z)
    sxz = mu * (sp.diff(u[0], z) + sp.diff(u[1], x))
    check_zero(szz - (lam * lap(phi) + 2 * mu * (sp.diff(phi, z, 2) + sp.diff(psi, x, z))))
    check_zero(sxz - mu * (2 * sp.diff(phi, x, z) + sp.diff(psi, x, 2) - sp.diff(psi, z, 2)))
    stress_div = sp.Matrix([sp.diff(sxx, x) + sp.diff(sxz, z), sp.diff(sxz, x) + sp.diff(szz, z)])
    check_zero(
        stress_div
        - mu * sp.Matrix([lap(v) for v in u])
        - (lam + mu) * sp.Matrix([sp.diff(div, x), sp.diff(div, z)])
    )
    p_equation = rho * sp.diff(phi, t, 2) - (lam + 2 * mu) * lap(phi)
    s_equation = rho * sp.diff(psi, t, 2) - mu * lap(psi)
    check_zero(
        rho * u.diff(t, 2)
        - stress_div
        - sp.Matrix(
            [
                sp.diff(p_equation, x) - sp.diff(s_equation, z),
                sp.diff(p_equation, z) + sp.diff(s_equation, x),
            ]
        )
    )


def test_boundary_matrix_from_direct_potential_derivatives():
    x, z, t = sp.symbols("x z t", real=True)
    k, ka1, kb1, ka2, kb2, mu1, mu2, n1, n2 = (
        SYMBOLS[n] for n in "kx ka1 kb1 ka2 kb2 mu1 mu2 N1 N2".split()
    )
    ai, ar, br, at, bt = sp.symbols("AI AR BR AT BT")
    lam1, lam2 = sp.symbols("lambda1 lambda2")

    def phase(q):
        return sp.exp(sp.I * (t - k * x + q * z))

    def state(phi, psi, lam, mu):
        ux, uz = sp.diff(phi, x) - sp.diff(psi, z), sp.diff(phi, z) + sp.diff(psi, x)
        div = sp.diff(ux, x) + sp.diff(uz, z)
        return sp.Matrix(
            [ux, uz, mu * (sp.diff(ux, z) + sp.diff(uz, x)), lam * div + 2 * mu * sp.diff(uz, z)]
        ).subs({x: 0, z: 0, t: 0})

    mismatch = state(ai * phase(ka1) + ar * phase(-ka1), br * phase(-kb1), lam1, mu1) - state(
        at * phase(ka2), bt * phase(kb2), lam2, mu2
    )
    # These row factors implement the document's explicit cancellation of i
    # and sign reversal of the two traction equations.
    mismatch = sp.diag(sp.I, -sp.I, -1, -1) * mismatch
    matrix, rhs = sp.linear_eq_to_matrix(mismatch, [ar, br, at, bt])
    expected, expected_rhs = potential_system()
    substitutions = {
        n1: lam1 * (k * k + ka1 * ka1) + 2 * mu1 * ka1 * ka1,
        n2: lam2 * (k * k + ka2 * ka2) + 2 * mu2 * ka2 * ka2,
    }
    check_zero(matrix - expected.subs(substitutions))
    check_zero(rhs - expected_rhs.subs(substitutions) * ai)


def test_printed_trigonometric_matrix_and_rhs():
    matrix, rhs = potential_system()
    a1, b1, r1, a2, b2, r2, p, w = sp.symbols("a1 b1 r1 a2 b2 r2 p w", positive=True)
    qa1, qb1, qa2, qb2 = sp.symbols("qa1 qb1 qa2 qb2", real=True)
    substitutions = {
        SYMBOLS["kx"]: w * p,
        SYMBOLS["ka1"]: w * qa1,
        SYMBOLS["kb1"]: w * qb1,
        SYMBOLS["ka2"]: w * qa2,
        SYMBOLS["kb2"]: w * qb2,
        SYMBOLS["mu1"]: r1 * b1 * b1,
        SYMBOLS["mu2"]: r2 * b2 * b2,
        SYMBOLS["N1"]: r1 * w * w * (1 - 2 * b1 * b1 * p * p),
        SYMBOLS["N2"]: r2 * w * w * (1 - 2 * b2 * b2 * p * p),
    }
    expected = (
        sp.diag(a1 / w, a1 / w, a1 / w**2, a1 / w**2)
        * matrix.subs(substitutions)
        * sp.diag(1, b1 / a1, a2 / a1, b2 / a1)
    )
    expected_rhs = sp.diag(a1 / w, a1 / w, a1 / w**2, a1 / w**2) * rhs.subs(substitutions)
    trig = {
        SYMBOLS["a1"]: a1,
        SYMBOLS["b1"]: b1,
        SYMBOLS["r1"]: r1,
        SYMBOLS["a2"]: a2,
        SYMBOLS["b2"]: b2,
        SYMBOLS["r2"]: r2,
    }
    for name, value in [
        ("si1", p * a1),
        ("ci1", qa1 * a1),
        ("sj1", p * b1),
        ("cj1", qb1 * b1),
        ("si2", p * a2),
        ("ci2", qa2 * a2),
        ("sj2", p * b2),
        ("cj2", qb2 * b2),
    ]:
        trig[SYMBOLS[name]] = value
    dispersion = {qb1**2: 1 / b1**2 - p**2, qb2**2: 1 / b2**2 - p**2}
    count = 0
    for raw in matrices():
        if len(raw) == 4 and len(raw[0]) == 4 and r"\sin i_1" in raw[0][0]:
            actual = sp.Matrix([[expression(v).subs(trig) for v in row] for row in raw])
            check_zero((actual - expected).expand().subs(dispersion))
            count += 1
        if len(raw) == 4 and len(raw[0]) == 1 and raw[0][0] == r"-\sin i_1":
            actual = sp.Matrix([expression(row[0]).subs(trig) for row in raw])
            check_zero((actual - expected_rhs).expand().subs(dispersion))
            count += 1
    assert count == 2


def test_free_surface_closed_forms_and_flux_identity():
    ra, rb = SYMBOLS["ra"], SYMBOLS["rb"]
    formulas = []
    for name in ["R_P", "R_{SV}"]:
        match = re.search(
            r"\\boxed\{" + re.escape(name) + r" = .*? = (.*?)\}\s*\\end\{equation\}", SOURCE, re.S
        )
        assert match
        formulas.append(expression(match[1]))
    rp, rsv = formulas
    check_zero(2 * ra * (1 - rp) + (rb * rb - 1) * rsv)
    check_zero((rb * rb - 1) * (1 + rp) + 2 * rb * rsv)
    p, qa, qb = sp.symbols("p qa qb", positive=True)
    d = qb * qb - p * p
    denominator = d * d + 4 * p * p * qa * qb
    slow_rp = (4 * p * p * qa * qb - d * d) / denominator
    slow_rsv = -4 * p * qa * d / denominator
    check_zero(rp.subs({ra: qa / p, rb: qb / p}) - slow_rp)
    check_zero(rsv.subs({ra: qa / p, rb: qb / p}) - slow_rsv)
    check_zero(slow_rp**2 + slow_rsv**2 * qb / qa - 1)


def test_free_surface_normal_and_grazing_limits():
    a, b = sp.symbols("a b", positive=True)
    p = sp.symbols("p", nonnegative=True)
    qa, qb = sp.sqrt(1 / a**2 - p * p), sp.sqrt(1 / b**2 - p * p)
    d = 1 / b**2 - 2 * p * p
    den = d * d + 4 * p * p * qa * qb
    rp, rsv = (4 * p * p * qa * qb - d * d) / den, -4 * p * qa * d / den
    check_zero(rp.subs(p, 0) + 1)
    check_zero(rsv.subs(p, 0))
    vertical = sp.symbols("vertical", positive=True)
    near_grazing = {p: sp.sqrt(1 / a**2 - vertical**2)}
    assert sp.simplify(sp.limit(rp.subs(near_grazing), vertical, 0, dir="+")) == -1
    exceptional = sp.simplify(rp.subs(b, a / sp.sqrt(2)).subs(near_grazing))
    assert sp.simplify(sp.limit(exceptional, vertical, 0, dir="+")) == 1
    assert (
        sp.simplify(sp.limit(rsv.subs(b, a / sp.sqrt(2)).subs(near_grazing), vertical, 0, dir="+"))
        == 0
    )


def test_first_order_aki_richards_from_exact_boundary_system():
    p, qa, qb, rho = sp.symbols("p qa qb rho", positive=True)
    ca, cb, cr, e = sp.symbols("ca cb cr epsilon", real=True)
    beta2 = 1 / (p * p + qb * qb)
    mu = rho * beta2
    dm = mu * (cr / 2 + cb)
    qa1, qa2 = (
        qa + e * ca * (p * p + qa * qa) / (2 * qa),
        qa - e * ca * (p * p + qa * qa) / (2 * qa),
    )
    qb1, qb2 = (
        qb + e * cb * (p * p + qb * qb) / (2 * qb),
        qb - e * cb * (p * p + qb * qb) / (2 * qb),
    )
    mu1, mu2 = mu - e * dm, mu + e * dm
    n1, n2 = rho * (1 - e * cr / 2) - 2 * mu1 * p * p, rho * (1 + e * cr / 2) - 2 * mu2 * p * p
    matrix, rhs = potential_system()
    substitution = dict(
        zip(
            (SYMBOLS[n] for n in "kx ka1 kb1 ka2 kb2 mu1 mu2 N1 N2".split()),
            [p, qa1, qb1, qa2, qb2, mu1, mu2, n1, n2],
        )
    )
    matrix, rhs = matrix.subs(substitution), rhs.subs(substitution)
    zero_order = sp.Matrix([0, 0, 1, 0])
    check_zero(matrix.subs(e, 0) * zero_order - rhs.subs(e, 0))
    first_rhs = rhs.diff(e).subs(e, 0) - matrix.diff(e).subs(e, 0) * zero_order
    first_order = sp.Matrix(next(iter(sp.linsolve((matrix.subs(e, 0), first_rhs)))))
    expected = (
        ca * (p * p + qa * qa) / (2 * qa * qa)
        + (1 - 4 * p * p * beta2) * cr / 2
        - 4 * p * p * beta2 * cb
    )
    check_zero(first_order[0] - expected)
    printed_ar, _ = avo_formulas()
    a, b = SYMBOLS["a"], SYMBOLS["b"]
    printed_ar = printed_ar.subs(
        {
            SYMBOLS["pbar"]: p,
            SYMBOLS["da"]: a * ca,
            SYMBOLS["db"]: b * cb,
            SYMBOLS["dr"]: SYMBOLS["rho"] * cr,
        }
    )
    printed_ar = printed_ar.subs(sp.cos(SYMBOLS["theta"]) ** 2, a * a * qa * qa)
    printed_ar = printed_ar.subs({a * a: 1 / (p * p + qa * qa), b * b: beta2})
    check_zero(printed_ar - expected)


def test_shuey_rearrangement():
    ar, (intercept, gradient, curvature) = avo_formulas()
    theta, a = SYMBOLS["theta"], SYMBOLS["a"]
    ar = ar.subs(SYMBOLS["pbar"], sp.sin(theta) / a)
    shuey = (
        intercept
        + gradient * sp.sin(theta) ** 2
        + curvature * (sp.tan(theta) ** 2 - sp.sin(theta) ** 2)
    )
    assert sp.trigsimp(ar - shuey) == 0


def test_exact_normal_incidence_impedance():
    a1, b1, r1, a2, b2, r2 = sp.symbols("a1 b1 r1 a2 b2 r2", positive=True)
    matrix, rhs = potential_system()
    substitution = dict(
        zip(
            (SYMBOLS[n] for n in "kx ka1 kb1 ka2 kb2 mu1 mu2 N1 N2".split()),
            [0, 1 / a1, 1 / b1, 1 / a2, 1 / b2, r1 * b1 * b1, r2 * b2 * b2, r1, r2],
        )
    )
    potential = sp.Matrix(
        next(iter(sp.linsolve((matrix.subs(substitution), rhs.subs(substitution)))))
    )
    displacement = sp.diag(1, a1 / b1, a1 / a2, a1 / b2) * potential
    z1, z2 = r1 * a1, r2 * a2
    check_zero(displacement - sp.Matrix([(z2 - z1) / (z1 + z2), 0, 2 * z1 / (z1 + z2), 0]))


def test_direct_stress_velocity_normal_power():
    p, q, kappa, mu, rho = sp.symbols("p q kappa mu rho", positive=True)

    def normal_power(mode, vertical):
        dx, dz = -sp.I * p, sp.I * vertical
        ux, uz = (dx, dz) if mode == "P" else (-dz, dx)
        shear = mu if mode == "P" else rho / (p * p + vertical**2)
        lam = rho / (p * p + vertical**2) - 2 * shear
        sxz = shear * (dz * ux + dx * uz)
        szz = lam * (dx * ux + dz * uz) + 2 * shear * dz * uz
        return sp.simplify(
            -sp.re(sxz * sp.conjugate(sp.I * ux) + szz * sp.conjugate(sp.I * uz)) / 2
        )

    for mode in ["P", "SV"]:
        check_zero(normal_power(mode, q) + rho * q / 2)
        check_zero(normal_power(mode, -q) - rho * q / 2)
        check_zero(normal_power(mode, -sp.I * kappa))
