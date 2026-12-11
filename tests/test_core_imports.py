"""Core import rule (AGENTS.md §11): the env core imports only the standard library and NumPy."""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest

CORE_MODULES = ("core", "constants", "geometry", "presets", "perception")
ENV_DIR = pathlib.Path(__file__).resolve().parents[1] / "hideseek" / "env"
FORBIDDEN = ("gym", "gymnasium", "matplotlib", "torch", "tensorboard", "moviepy", "einops",
             "ruamel", "pygame", "PIL", "cv2", "pyglet", "OpenGL", "tkinter", "numba", "jax")


@pytest.mark.parametrize("name", CORE_MODULES)
def test_static_imports_are_stdlib_numpy_or_core(name: str) -> None:
    tree = ast.parse((ENV_DIR / f"{name}.py").read_text())
    allowed_local = {f"hideseek.env.{m}" for m in CORE_MODULES} | {"hideseek.env"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{name}.py: use absolute imports"
            mods = [node.module or ""]
        else:
            continue
        for m in mods:
            top = m.split(".")[0]
            ok = (top in sys.stdlib_module_names and top != "tkinter") or top == "numpy" or m in allowed_local
            assert ok, f"hideseek/env/{name}.py imports {m!r} (only stdlib, numpy and the core are allowed)"


def test_importing_core_loads_no_framework_or_gui_module() -> None:
    code = (
        "import sys\n"
        "before = set(sys.modules)\n"  # interpreter start-up (.pth hooks) is not the core's doing
        + "".join(f"import hideseek.env.{m}\n" for m in CORE_MODULES)
        + "from hideseek.env.core import HideSeekCore\n"
        "e = HideSeekCore(); e.reset(seed=0); e.step(0, 0)\n"
        f"bad = sorted(m for m in set(sys.modules) - before if m.split('.')[0] in {FORBIDDEN!r})\n"
        "print(','.join(bad))\n"
    )
    root = ENV_DIR.parents[1]
    res = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True,
                         env={"PYTHONPATH": str(root), "PATH": ""}, check=True)
    assert res.stdout.strip() == "", f"framework/GUI modules loaded by the core: {res.stdout.strip()}"
