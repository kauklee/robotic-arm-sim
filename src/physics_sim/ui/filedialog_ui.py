"""Dear ImGui front end of the file dialog. All logic lives in core/filedialog.py (FileDialogModel);
this file only draws it and forwards clicks.

NOT run in the development sandbox (imgui_bundle missing there): see README "Not verified here".
"""
from __future__ import annotations

from imgui_bundle import imgui

from ..core.filedialog import (FileDialogModel, DialogState, format_size, format_time, places)

COLUMNS = (("name", "Name"), ("size", "Size"), ("modified", "Modified"), ("type", "Type"))
RED = (1.0, 0.45, 0.45, 1.0)
AMBER = (1.0, 0.8, 0.35, 1.0)
FOLDER = (0.95, 0.8, 0.4, 1.0)


def _v4(c):
    return imgui.ImVec4(*c)


class FileDialogUI:
    def __init__(self):
        self.model: FileDialogModel | None = None
        self.state = DialogState()
        self.on_accept = None
        self.title = "File##filedialog"
        self.warn_unsaved = False
        self.strip = None                    # None | "rename" | "folder" | "overwrite" | "discard"
        self._pending = ""                   # path waiting for the overwrite / discard answer
        self._request = False
        self._visible = True
        self._focus_name = False
        self._focus_strip = False
        self._shown_dir = ""
        self._discard_ok = False

    # ------------------------------------------------------------------ API
    @property
    def is_open(self):
        return self.model is not None

    def open(self, mode, directory, filename="", on_accept=None, warn_unsaved=False,
             title=None, filters=None, default_ext=None):
        """Show the dialog. on_accept(path) is called when the user confirms; if it raises, the
        message is shown in the dialog and the dialog stays open. `title`, `filters` and `default_ext`
        let other file types (e.g. tool path files) reuse it."""
        kw = {} if default_ext is None else {"default_ext": default_ext}
        self.model = FileDialogModel(mode, directory, filename, filters=filters, **kw)
        self.state = DialogState(path_text=self.model.directory)
        self.on_accept = on_accept
        self.warn_unsaved = warn_unsaved and mode == "open"
        self.title = (title or ("Open Scene" if mode == "open" else "Save Scene As")) + "##filedialog"
        self.strip, self._pending, self._discard_ok = None, "", False
        self._shown_dir = self.model.directory
        self._request, self._visible, self._focus_name = True, True, True

    def close(self):
        self.model = None
        self.strip = None

    def escape(self):
        """Esc: cancel an inline question first, then the dialog itself."""
        if self.strip is not None:
            self.strip = None
        elif self.model is not None:
            self.close()

    # ----------------------------------------------------------------- draw
    def draw(self, window_size):
        if self.model is None:
            return
        w, h = window_size
        imgui.set_next_window_pos(imgui.ImVec2(w * 0.5, h * 0.5), imgui.Cond_.appearing, imgui.ImVec2(0.5, 0.5))
        imgui.set_next_window_size(imgui.ImVec2(min(860, w - 40), min(540, h - 40)), imgui.Cond_.appearing)
        if self._request:
            imgui.open_popup(self.title)
            self._request = False
        opened, self._visible = imgui.begin_popup_modal(self.title, True)
        if not opened:
            self.close()
            return
        done = False
        if not self._visible:                              # closed with the title-bar X
            done = True
        else:
            done = self._body()
        if done:
            imgui.close_current_popup()
        imgui.end_popup()
        if done:
            self.close()

    def _body(self):
        m, st = self.model, self.state
        avail = imgui.get_content_region_avail()
        if m.directory != self._shown_dir:                 # navigated: keep the path bar in step
            self._shown_dir = st.path_text = m.directory

        # ---- toolbar: back / forward / up / refresh, path, search
        with_disabled = imgui.begin_disabled
        with_disabled(not m.can_back)
        if imgui.button("<##back"):
            m.back()
        imgui.end_disabled()
        imgui.same_line()
        with_disabled(not m.can_forward)
        if imgui.button(">##fwd"):
            m.forward()
        imgui.end_disabled()
        imgui.same_line()
        with_disabled(not m.can_up)
        if imgui.button("Up"):
            m.up()
        imgui.end_disabled()
        imgui.same_line()
        if imgui.button("Refresh"):
            m.refresh()
        imgui.same_line()
        imgui.set_next_item_width(max(120.0, avail.x - 420.0))
        entered, st.path_text = imgui.input_text("##path", st.path_text, imgui.InputTextFlags_.enter_returns_true)
        if entered and not m.go_text(st.path_text):
            st.status = m.error
        imgui.same_line()
        imgui.set_next_item_width(150.0)
        changed, text = imgui.input_text_with_hint("##search", "Search...", m.search)
        if changed:
            m.set_search(text)

        # ---- keyboard shortcuts (not while typing)
        if not imgui.get_io().want_text_input:
            if imgui.is_key_pressed(imgui.Key.backspace):
                m.up()
            if imgui.is_key_pressed(imgui.Key.f2) and m.selected and self.strip is None:
                self._start_rename()

        # ---- places + file list
        list_h = max(120.0, imgui.get_content_region_avail().y - imgui.get_frame_height_with_spacing() * 4.3)
        imgui.begin_child("##places", imgui.ImVec2(150.0, list_h))
        for label, path in places():
            if imgui.selectable(label, m.directory == path)[0]:
                m.navigate(path)
                st.status = ""
        imgui.end_child()
        imgui.same_line()
        todo = self._file_table(list_h)

        # ---- inline question / message line
        done = False
        if self.strip is not None:
            done = self._strip()
        else:
            msg = st.status or m.error
            if msg:
                imgui.text_colored(_v4(RED), msg)
            else:
                shown = len(m.entries)
                imgui.text_disabled(f"{shown} item(s)" + (f" shown of {m.total}" if shown != m.total else ""))

        # ---- file name row
        imgui.text("File name:")
        imgui.same_line()
        imgui.set_next_item_width(max(120.0, imgui.get_content_region_avail().x - 270.0))
        if self._focus_name:
            imgui.set_keyboard_focus_here()
            self._focus_name = False
        entered, m.filename = imgui.input_text("##filename", m.filename, imgui.InputTextFlags_.enter_returns_true)
        if entered and self.strip is None:
            done = self._accept() or done
        imgui.same_line()
        imgui.set_next_item_width(-1.0)
        labels = [f[0] for f in m.filters]
        ch, idx = imgui.combo("##filter", m.filter_index, labels)
        if ch:
            m.set_filter(idx)

        # ---- buttons row
        busy = self.strip is not None
        imgui.begin_disabled(busy)
        if imgui.button("Open" if m.mode == "open" else "Save", imgui.ImVec2(90, 0)):
            st.status = ""
            done = self._accept() or done
        imgui.same_line()
        if imgui.button("Cancel", imgui.ImVec2(90, 0)):
            done = True
        imgui.same_line()
        imgui.text("|")
        imgui.same_line()
        if imgui.button("New folder"):
            self.strip, st.new_folder_text, self._focus_strip = "folder", "New folder", True
        imgui.same_line()
        imgui.begin_disabled(not m.selected)
        if imgui.button("Rename (F2)"):
            self._start_rename()
        imgui.end_disabled()
        imgui.same_line()
        ch, hidden = imgui.checkbox("Show hidden", m.show_hidden)
        if ch:
            m.set_show_hidden(hidden)
        imgui.end_disabled()

        # ---- deferred list action (double click), done after drawing so the list is not changed mid-draw
        if todo is not None and not busy:
            st.status = ""
            done = self._handle(m.activate(todo)) or done
        return done

    # ------------------------------------------------------------ file list
    def _file_table(self, height):
        m = self.model
        flags = (imgui.TableFlags_.scroll_y | imgui.TableFlags_.row_bg
                 | imgui.TableFlags_.borders_inner_v | imgui.TableFlags_.resizable)
        activated = None
        if imgui.begin_table("##files", 4, flags, imgui.ImVec2(0.0, height)):
            imgui.table_setup_column("Name", imgui.TableColumnFlags_.width_stretch, 3.0)
            imgui.table_setup_column("Size", imgui.TableColumnFlags_.width_fixed, 80.0)
            imgui.table_setup_column("Modified", imgui.TableColumnFlags_.width_fixed, 130.0)
            imgui.table_setup_column("Type", imgui.TableColumnFlags_.width_fixed, 90.0)
            imgui.table_setup_scroll_freeze(0, 1)
            imgui.table_next_row()                           # our own clickable header row
            for i, (key, label) in enumerate(COLUMNS):
                imgui.table_set_column_index(i)
                arrow = (" v" if m.sort_desc else " ^") if m.sort_key == key else ""
                if imgui.selectable(f"{label}{arrow}##hdr_{key}")[0]:
                    m.sort_by(key)
            for e in list(m.entries):
                imgui.table_next_row()
                imgui.table_next_column()
                if e.is_dir:
                    imgui.push_style_color(imgui.Col_.text, _v4(FOLDER))
                clicked, _ = imgui.selectable(f"{e.name}{'/' if e.is_dir else ''}##{e.name}",
                                              m.selected == e.name, imgui.SelectableFlags_.span_all_columns)
                if e.is_dir:
                    imgui.pop_style_color()
                if imgui.is_item_hovered() and imgui.is_mouse_double_clicked(0):
                    activated = e.name
                elif clicked:
                    m.pick(e.name)
                    self.state.status = ""
                imgui.table_next_column()
                imgui.text("" if e.is_dir else format_size(e.size))
                imgui.table_next_column()
                imgui.text(format_time(e.mtime))
                imgui.table_next_column()
                imgui.text(e.kind)
            imgui.end_table()
        return activated

    # --------------------------------------------------------- inline strips
    def _strip(self):
        """The one-line question under the list. Returns True when the dialog should close."""
        m, st = self.model, self.state
        if self.strip in ("rename", "folder"):
            rename = self.strip == "rename"
            imgui.text("New name:" if rename else "Folder name:")
            imgui.same_line()
            imgui.set_next_item_width(280.0)
            if self._focus_strip:
                imgui.set_keyboard_focus_here()
                self._focus_strip = False
            entered, text = imgui.input_text("##strip", st.rename_text if rename else st.new_folder_text,
                                             imgui.InputTextFlags_.enter_returns_true)
            if rename:
                st.rename_text = text
            else:
                st.new_folder_text = text
            imgui.same_line()
            ok = imgui.button("OK##strip") or entered
            imgui.same_line()
            if imgui.button("Cancel##strip"):
                self.strip = None
            elif ok:
                good, msg = (m.rename(st.rename_target, st.rename_text) if rename
                             else m.make_folder(st.new_folder_text))
                st.status = "" if good else msg
                if good:
                    self.strip = None
        elif self.strip == "overwrite":
            imgui.text_colored(_v4(AMBER), f"'{self._pending.replace(chr(92), '/').rsplit('/', 1)[-1]}' already exists. Replace it?")
            imgui.same_line()
            if imgui.button("Replace"):
                self.strip = None
                return self._accept(confirmed=True)
            imgui.same_line()
            if imgui.button("Cancel##ow"):
                self.strip = None
        elif self.strip == "discard":
            imgui.text_colored(_v4(AMBER), "The current scene has unsaved changes that will be lost.")
            imgui.same_line()
            if imgui.button("Open anyway"):
                self.strip, self._discard_ok = None, True
                return self._finish(self._pending)
            imgui.same_line()
            if imgui.button("Cancel##dc"):
                self.strip = None
        return False

    def _start_rename(self):
        m = self.model
        if m.selected:
            self.strip, self._focus_strip = "rename", True
            self.state.rename_target = self.state.rename_text = m.selected

    # --------------------------------------------------------------- accept
    def _accept(self, confirmed=False):
        return self._handle(self.model.accept(overwrite_confirmed=confirmed))

    def _handle(self, r):
        """Act on a model Result. Returns True when the dialog should close."""
        st = self.state
        if r.status == "navigated":
            st.status = ""
            return False
        if r.status == "error":
            st.status = r.message
            return False
        if r.status == "confirm_overwrite":
            self.strip, self._pending = "overwrite", r.path
            return False
        if self.warn_unsaved and not self._discard_ok:      # r.status == "chosen"
            self.strip, self._pending = "discard", r.path
            return False
        return self._finish(r.path)

    def _finish(self, path):
        try:
            if self.on_accept is not None:
                self.on_accept(path)
        except Exception as e:                              # noqa: BLE001 - show any I/O / format error
            self.state.status = f"{type(e).__name__}: {e}"
            return False
        return True
