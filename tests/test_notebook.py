"""Execute the notebook with saved script models spanning distinct physical regimes."""

import json
import math
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("model", "notebook_model"),
    [
        ((3000, 1500, 2400, 5000, 2700, 2700), None),
        ((3000, 1500, 2400, 6500, 3600, 2900), None),
        ((5000, 2700, 2700, 3000, 1500, 2400), None),
        ((3000, 1500, 2400, 3000, 1500, 2400), None),
        ((3000, 1500, 2400, 3010, 1504, 2402), None),
        ((1800, 1500, 2400, 1900, 1600, 2500), None),
        ((math.sqrt(2) * 1500, 1500, 2400, 3000, 1800, 2500), None),
        ((3000, 1500, 2400, 60000, 33000, 3500), None),
        ((3000, 1500, 2400, 5000, 2700, 2700), (5000, 2700, 2700, 3000, 1500, 2400)),
    ],
    ids=[
        "P-critical",
        "P-and-SV-critical",
        "no-critical",
        "identical",
        "weak-contrast",
        "negative-lambda",
        "zero-lambda",
        "small-critical-angles",
        "notebook-model-override",
    ],
)
def test_notebook_model_adaptation(model, notebook_model, tmp_path):
    """Change DEFAULT_MODEL on disk, execute every code cell, and inspect export arguments.

    Use a fresh interpreter and an isolated project copy to test module reloads
    without changing the user's files. Agg suppresses interactive windows; only
    display and the export subprocesses are intercepted. All physics calculations
    and assertions run as written in the notebook. CLI file generation is covered
    separately by test_physics.py.
    """
    module_source = (PROJECT / "plot_zoeppritz.py").read_text(encoding="utf-8")
    module_source, count = re.subn(
        r"(?m)^DEFAULT_MODEL = .+$", f"DEFAULT_MODEL = {model!r}", module_source
    )
    assert count == 1
    (tmp_path / "plot_zoeppritz.py").write_text(module_source, encoding="utf-8")
    notebook = json.loads((PROJECT / "plot_zoeppritz.ipynb").read_text(encoding="utf-8"))
    if notebook_model is not None:
        replacements = 0
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                source, count = re.subn(
                    r"(?m)^model = z\.DEFAULT_MODEL.*$",
                    f"model = {notebook_model!r}",
                    "".join(cell["source"]),
                )
                cell["source"] = source
                replacements += count
        assert replacements == 1
    (tmp_path / "plot_zoeppritz.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    runner = textwrap.dedent(
        """
        import json
        import os
        import subprocess
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        import matplotlib
        import matplotlib.pyplot as plt
        import plot_zoeppritz

        plt.show = lambda: None
        # Mimic a kernel with cached settings: the setup must read the saved script.
        plot_zoeppritz.DEFAULT_MODEL = (2000, 1000, 2000, 2000, 1000, 2000)
        notebook = json.loads(Path("plot_zoeppritz.ipynb").read_text(encoding="utf-8"))
        scope = {"__name__": "__main__"}
        code_cells = []
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                code_cells.append(source)
                exec(compile(source, f"notebook:cell {index}", "exec"), scope)
        assert not plt.get_fignums(), "Notebook left figures open"
        assert not Path("exports").exists(), "Default execution wrote exports"
        assert scope["model"] == tuple(json.loads(os.environ["NOTEBOOK_EXPECTED_MODEL"]))
        assert scope["has_p_critical"] == (scope["model"][3] > scope["model"][0])

        # Inspect isolated CLI commands without rendering large PNG files.
        captured = []
        def capture_export(command, **kwargs):
            assert kwargs == {"check": True, "capture_output": True, "text": True}
            captured.append(command)
            return SimpleNamespace(stdout="", stderr="")
        subprocess.run = capture_export
        backend = matplotlib.get_backend()
        export_cell = code_cells[-1]
        assert export_cell.count("EXPORT = False") == 1
        exec(export_cell.replace("EXPORT = False", "EXPORT = True"), scope)
        assert len(captured) == 2
        expected_prefix = [
            sys.executable, str(Path(scope["z"].__file__).resolve()),
            "--model", *[str(value) for value in scope["model"]]
        ]
        assert all(args[:9] == expected_prefix for args in captured)
        assert "--free-surface" not in captured[0]
        assert "--free-surface" in captured[1]
        assert matplotlib.get_backend() == backend
        """
    )
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", runner],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        env={
            **os.environ,
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(tmp_path / "matplotlib"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "NOTEBOOK_EXPECTED_MODEL": json.dumps(notebook_model or model),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
