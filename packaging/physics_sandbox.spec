# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe for a single-file Windows executable:  dist/PhysicsSandbox.exe

Run from the project folder (build_windows.bat does this):
    python -m PyInstaller --noconfirm --clean packaging/physics_sandbox.spec
Set PS_CONSOLE=1 to build a variant that opens a console window (shows errors while diagnosing a problem).
"""
import os

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
CONSOLE = os.environ.get("PS_CONSOLE") == "1"

# pyglet picks its Windows / OpenGL / font back-ends by name at run time, so static analysis misses them;
# imgui_bundle is a native extension. If a build runs but reports a missing module or asset, add it here
# (or switch the imgui_bundle lines to PyInstaller.utils.hooks.collect_all("imgui_bundle")).
# PyOpenGL: imgui_bundle's pyglet backend needs it, and it loads its platform / array back-ends by name.
hiddenimports = (collect_submodules("pyglet") + collect_submodules("imgui_bundle") + collect_submodules("OpenGL")
                 + collect_submodules("physics_sim")
                 # imgui_bundle's pyglet backend imports distutils (provided by setuptools on Python 3.12+)
                 + ["distutils", "setuptools", "setuptools._distutils"])
binaries = collect_dynamic_libs("imgui_bundle")

a = Analysis(
    [os.path.join(ROOT, "run_physics_sim.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=collect_data_files("OpenGL"),
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "scipy", "IPython", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,          # one-file build: everything is packed into the .exe
    a.datas,
    [],
    name="PhysicsSandbox",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,           # UPX-packed exes trigger antivirus false positives and can break DLLs
    runtime_tmpdir=None,
    console=CONSOLE,
    disable_windowed_traceback=False,
)
