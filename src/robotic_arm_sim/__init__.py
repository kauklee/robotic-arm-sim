#!/usr/bin/env python3
"""Start Physics Sandbox:  python run_physics_sim.py [scene.physim.json]"""
import os
import sys
import tempfile
import traceback

from physics_sim.ui.app import main


def _report_crash():
    """A windowed .exe has no console: write the error to a log next to it and show a message box."""
    text = traceback.format_exc()
    for folder in (os.path.dirname(sys.executable), tempfile.gettempdir()):
        path = os.path.join(folder, "physics_sandbox_error.log")
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            break
        except OSError:
            path = None
    if sys.platform == "win32":
        try:
            import ctypes
            msg = "Physics Sandbox stopped because of an error.\n\n" + text.strip().splitlines()[-1]
            if path:
                msg += f"\n\nDetails: {path}"
            ctypes.windll.user32.MessageBoxW(0, msg, "Physics Sandbox", 0x10)
        except Exception:                                    # noqa: BLE001 - never hide the original error
            pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:
        if getattr(sys, "frozen", False):
            _report_crash()
        raise
