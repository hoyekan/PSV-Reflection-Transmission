P-SV reflection/transmission study
==================================

Compute and visualise exact P-incidence P-SV reflection and transmission at a
welded elastic interface or a traction-free surface. The Python module provides
the numerical implementation and command-line interface. The notebook uses the
same module for worked examples and physical validation.

Where to start
--------------

The intended reader knows basic linear elasticity, complex plane-wave notation
and introductory NumPy. Read in this order:

1. Read the scope, notation and worked example in this README.
2. Run plot_zoeppritz.ipynb from top to bottom for calculations and interpretation.
3. Read theory Sections 1-6 for potentials, stress and the interface matrix;
   Sections 7-8 for the free surface; Section 9 for linearized AVO.
4. Follow the matching functions in plot_zoeppritz.py: zoeppritz, free_surface
   and approximations. Their docstrings specify inputs, units and return shapes.
5. Read VALIDATION.txt and the test files for independent verification.

Use the project root (the directory containing this README and the Python
module) as the working directory for the commands and notebook below.

File purposes
-------------

| File | Purpose |
| --- | --- |
| README.txt | Project overview, file guide, setup and usage instructions. |
| plot_zoeppritz.py | Numerical solver, AVO approximations, plotting functions and command-line interface. |
| plot_zoeppritz.ipynb | Documented examples, figures and independent physical checks with saved outputs. |
| VALIDATION.txt | Mathematical conventions, numerical method and validation results. |
| tests/test_derivation.py | Exact symbolic checks of the LaTeX matrices, potential derivatives, free surface and AVO expansion. |
| tests/test_physics.py | Automated checks of boundary conditions, flux, limiting cases, inputs and CLI exports. |
| tests/test_notebook.py | Execute notebook examples for different model regimes and check model-aware exports. |
| pyproject.toml | Pytest configuration and Ruff lint/format settings. |
| requirements.txt | Dependencies for numerical calculations and plotting. |
| requirements-dev.txt | Dependencies for notebooks, automated checks and code formatting. |
| .gitattributes | Text line-ending rules and binary-file declarations for Git. |
| .gitignore | Exclusions for generated caches, exports and LaTeX build files. |
| theory/P_SV_Wave_Reflection_and_Transmission_Coefficients.tex | Canonical LaTeX source for the complete derivation. |
| theory/P_SV_Wave_Reflection_and_Transmission_Coefficients.pdf | Compiled derivation and physical interpretation. |
| theory/P-SV Wave Reflection and Transmission Coefficients.txt | Plain-text copy of the LaTeX source. |
| theory/mode_conversion.png | Geometry of incident, reflected and transmitted P-SV waves at an interface. |
| theory/free_surface.png | Geometry of incident and reflected waves at a traction-free surface. |

Read the theory PDF for the derivation, and open the notebook for worked examples.
Maintain the .tex file as the canonical source and keep its .txt copy synchronised with it.

Setup and command-line usage
----------------------------

Python 3.10+ is required. In a suitable environment:

  python -m pip install -r requirements.txt
  python plot_zoeppritz.py --csv curves.csv
  python plot_zoeppritz.py --free-surface --csv free_surface.csv
  python plot_zoeppritz.py --model 3000 1500 2400 5000 2700 2700 --out custom.png

The first command-line example saves zoeppritz_avo.png and curves.csv in the
working directory. The free-surface example saves zoeppritz_free_surface.png
and free_surface.csv. Images are exported at 600 dpi; CSV headers identify the
coefficient convention and the individual outgoing normal-flux fractions.

Notation and model order
------------------------

| Theory symbol | Python argument | Meaning | SI unit |
| --- | --- | --- | --- |
| alpha_1, alpha_2 | a1, a2 | P-wave speeds in media 1 and 2 | m/s |
| beta_1, beta_2 | b1, b2 | SV-wave speeds in media 1 and 2 | m/s |
| rho_1, rho_2 | r1, r2 | Densities in media 1 and 2 | kg/m^3 |
| i_1 | deg | Incident P angle from the interface normal | degrees |
| omega | w | Angular frequency, 2*pi*frequency_hz | rad/s |
| p | p in the theory | Horizontal slowness, sin(i_1)/alpha_1 | s/m |

The six-property model order is (a1, b1, r1, a2, b2, r2), grouped by medium.
Inside the interface solver, p and q are dimensionless slownesses scaled by
alpha_1. The notebook's field-reconstruction helpers use physical slowness in
s/m. This scaling leaves the reflection/transmission ratios unchanged.

R_PP and R_PS denote reflected P and SV waves in medium 1; T_PP and T_PS denote
transmitted P and SV waves in medium 2. The first letter after the underscore
is the incident mode, P; the second is the scattered mode, with S denoting SV.

Small Python example
--------------------

Run this in a Python session or a notebook cell with the project root on the
Python import path:

  import plot_zoeppritz as z
  model = (3000, 1500, 2400, 5000, 2700, 2700)
  coefficients, energies = z.zoeppritz(*model, [0, 20, 50])
  print(coefficients[0])
  print(energies.sum(axis=1))

The normal-incidence row is approximately [0.30434783, 0, 0.69565217, 0], in
the order [R_PP, R_PS, T_PP, T_PS]. The three energy sums should be one to
floating-point accuracy. Index [0] means the first sampled angle, not the
reflected P column; use coefficients[:, 0] for that column at every angle.

Public calculation functions
----------------------------

| Function | Return values | Convention |
| --- | --- | --- |
| zoeppritz(*model, deg) | coefficients (N,4), energies (N,4) | Analytic displacement coefficients; normal-flux fractions |
| free_surface(a, b, deg) | rp (N,), rsv (N,), energy_sum (N,) | Potential reflection coefficients; summed normal flux |
| approximations(*model, deg) | ar (N,), shuey (N,) | Two equivalent first-order approximations to displacement R_PP |
| critical_angles(a1, a2, b2) | List of (angle_degrees, mode_label) pairs | Incident P angles at which a transmitted mode grazes |

N is the number of incidence angles. A scalar angle still gives N=1. The
free-surface rsv must be multiplied by a/b to obtain a displacement coefficient.
Density cancels from the free-surface equations, so its function takes no density.

Reading the figures
-------------------

The interface figure shows magnitudes, principal phases, exact versus linearized
R_PP, and the energy residual. For the worked model the transmitted P critical
angle is about 36.87 degrees. Its coefficient remains nonzero above that angle,
but its normal energy flux is zero. Transmitted SV still carries normal flux.
Amplitude magnitudes can exceed one without violating energy conservation:
flux also depends on impedance and propagation angle.

Aki-Richards and three-term Shuey coincide under the documented average-angle
convention. Their agreement with each other does not imply agreement with the
exact solution for a large-contrast model. Small energy residuals are one check;
the tests also check the boundary fields and outgoing spatial decay.

The free-surface figure uses potential coefficients, as labeled on its axis.
Its coefficient signs describe the stated polarization convention. They should
not be interpreted as signs of a fixed Cartesian displacement component.

Notebook and development checks
-------------------------------

  python -m pip install -r requirements-dev.txt
  python -m pytest -q
  python -m ruff check .
  python -m ruff format --check .

Open the notebook from this project directory and use Restart Kernel and Run All.
Use the same Python environment for package installation and the notebook kernel;
select it in your Jupyter application or notebook-capable editor. The notebook
reads DEFAULT_MODEL from the saved script when its setup cell runs. To change
the model, edit DEFAULT_MODEL in plot_zoeppritz.py or assign a six-property
tuple to model in the setup cell, then run all cells in order. Example angles,
critical-angle checks, AVO samples, free-surface checks and optional exports
adapt to the selected properties, including models with no critical angles.
The default notebook execution displays figures without writing files. Its final
EXPORT flag can be enabled to save explicit figure and CSV exports in exports/.
Exports run in separate Python processes and preserve the notebook plotting backend.

If the import fails, check that plot_zoeppritz.py is in the notebook's working
directory. If a calculation raises ValueError, check the speed/density units,
elastic-stability conditions and angle domain in the function docstring.

Compile the theory.
-------------------

From the theory directory, use a LaTeX installation, e.g.:

  tectonic P_SV_Wave_Reflection_and_Transmission_Coefficients.tex

Keep mode_conversion.png and free_surface.png beside the .tex file. Tectonic may need
to fetch standard LaTeX packages/fonts on first use.

Physical conventions
--------------------

Incident P, exp(+i*omega*t), medium 1 at z>0, medium 2 at z<0,
SV displacement (-psi_z, psi_x), outgoing evanescent Im(kz)<=0. Solids must have
positive density, shear modulus and bulk modulus. Fluid interfaces, incident SV,
anisotropy, attenuation and layers are outside this solver's scope. See function
docstrings and the notebook for coefficient definitions, units and limitations.

GitHub contents
---------------

The project contains portable source, mathematical derivations, documentation,
theory figures and tests. Plot PNGs are generated by the CLI and are not
repository inputs. Generated caches, environment files, notebook checkpoints,
OS metadata and LaTeX build intermediates are excluded by .gitignore.
