"""Runs every panel function once with a fake imgui (no display). It checks names, call shapes and begin / end
balance in both modes; it cannot check that the real imgui_bundle accepts each call."""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _Flag(int):
    def __or__(self, o):
        return _Flag(int(self) | int(o))


class _Enum:
    def __getattr__(self, name):
        return _Flag(1)


class FakeImgui:
    """Widgets report 'nothing clicked / changed'; begin_* report 'open'. Tracks begin / end balance."""
    BEGIN = {"begin": "end", "begin_child": "end_child", "begin_combo": "end_combo", "begin_menu": "end_menu",
             "begin_main_menu_bar": "end_main_menu_bar", "begin_disabled": "end_disabled",
             "begin_popup_modal": "end_popup", "begin_popup_context_item": "end_popup", "push_id": "pop_id"}

    def __init__(self, clicks=()):
        self.depth = {}
        self.calls = []
        self.clicks = set(clicks)                       # button labels to report as clicked

    def __getattr__(self, name):
        if name.endswith("_"):
            return _Enum()
        if name in ("ImVec2", "ImVec4"):
            return lambda *a: a
        return lambda *a, **k: self._call(name, a)

    def _call(self, name, a):
        self.calls.append((name, a))
        if name in self.BEGIN:
            self.depth[name] = self.depth.get(name, 0) + 1
            if name == "begin":
                return (True, True)
            if name == "begin_popup_context_item":
                self.depth[name] -= 1
                return False
            return True
        for b, e in self.BEGIN.items():
            if e == name:
                self.depth[b] = self.depth.get(b, 0) - 1
        if name == "get_io":
            return types.SimpleNamespace(key_ctrl=False, want_capture_mouse=False, want_text_input=False)
        if name in ("button", "small_button", "radio_button", "selectable_", "is_item_clicked", "is_item_hovered",
                    "tree_node_ex", "is_any_item_active", "is_mouse_down"):
            return a[0] in self.clicks if name in ("button", "small_button") else False
        if name == "collapsing_header":
            return True
        if name == "selectable":
            return (False, False)
        if name == "menu_item":
            return (False, a[2] if len(a) > 2 else False)
        if name == "checkbox" or name == "combo" or name.startswith(("drag_", "slider_", "input_", "color_edit")):
            return (False, a[1])
        if name in ("get_scroll_y", "get_scroll_max_y"):
            return 0.0
        return None

    def unbalanced(self):
        return {k: v for k, v in self.depth.items() if v != 0}


def load_panels(fake):
    mod = types.ModuleType("imgui_bundle")
    mod.imgui = fake
    sys.modules["imgui_bundle"] = mod
    for name in [m for m in sys.modules if m.startswith("physics_sim.ui.panels") or m.startswith("physics_sim.ui.painter_ui")]:
        del sys.modules[name]
    import physics_sim.ui as ui_pkg
    for n in ("panels", "painter_ui"):               # `from pkg import sub` would otherwise find the stale attribute
        if hasattr(ui_pkg, n):
            delattr(ui_pkg, n)
    from physics_sim.ui import panels
    return panels


class TestPanelsSmoke(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop("imgui_bundle", None)            # do not leave the fake behind for other tests
        for name in [m for m in sys.modules if m.startswith(("physics_sim.ui.panels", "physics_sim.ui.painter_ui"))]:
            del sys.modules[name]
        import physics_sim.ui as ui_pkg
        for n in ("panels", "painter_ui"):
            if hasattr(ui_pkg, n):
                delattr(ui_pkg, n)

    def build(self, clicks=()):
        from physics_sim.session import Session
        self.fake = FakeImgui(clicks)
        panels = load_panels(self.fake)
        self.s = Session()
        self.s.load_demo("Universal joint (gimbal)")
        self.p = panels.Panels(self.s)
        app = types.SimpleNamespace(open_dialog=lambda: None, save_dialog=lambda: None, save_as_dialog=lambda: None,
                                    request_close=lambda: None, file_dialog=types.SimpleNamespace(open=lambda *a, **k: None))
        return app

    def draw(self, app):
        self.p.draw(app)
        self.assertEqual(self.fake.unbalanced(), {})

    def names(self):
        return {c[0] for c in self.fake.calls}

    def test_simulation_mode_draws_balanced_and_has_no_edit_tools(self):
        app = self.build()
        self.draw(app)
        titles = [c[1][0] for c in self.fake.calls if c[0] == "begin"]
        self.assertNotIn("Edit Tools", titles)
        self.assertIn("Simulation", titles)

    def test_edit_mode_shows_edit_tools(self):
        app = self.build()
        self.s.set_mode("edit")
        self.draw(app)
        titles = [c[1][0] for c in self.fake.calls if c[0] == "begin"]
        self.assertIn("Edit Tools", titles)

    def test_every_edit_tools_state_draws(self):
        app = self.build()
        self.s.set_mode("edit")
        o = self.s.add("cube")
        for mode in ("object", "vertex", "edge", "face"):
            self.s.set_select_mode(mode)
            self.s.comp.items = set(list(self.s.comp.universe(self.s.comp_mesh()))[:2]) if mode != "object" else set()
            self.draw(app)
        for kind in ("array", "mirror", "boolean"):
            self.s.add_modifier(kind, o)
        self.s.select_all() if False else None
        self.draw(app)
        self.s.select(self.s.add("group"))
        self.draw(app)
        self.s.select(None)
        self.draw(app)

    def test_play_button_exists_but_edit_mode_disables_it(self):
        app = self.build(clicks=("Play (Space)",))
        self.s.set_mode("edit")
        self.draw(app)
        # begin_disabled(True) wraps the transport buttons in Edit mode
        disabled_flags = [c[1][0] for c in self.fake.calls if c[0] == "begin_disabled"]
        self.assertIn(True, disabled_flags)

    def test_edit_tool_buttons_drive_the_session(self):
        app = self.build(clicks=("+ Array", "Apply all modifiers", "Convert to editable mesh", "Extrude (Ctrl+E)"))
        self.s.set_mode("edit")
        o = self.s.add("cube")
        self.draw(app)
        self.assertTrue(o.modifiers or o.kind == "mesh")


if __name__ == "__main__":
    unittest.main()
