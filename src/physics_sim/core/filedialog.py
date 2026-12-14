"""File dialog logic without any GUI: directory listing, navigation, sorting, filtering, file-name
checks, rename, new folder and the open / save decision. The imgui front end (ui/filedialog_ui.py)
only draws this model and forwards clicks to it.

Typical use::

    m = FileDialogModel("save", directory=".", filename="scene.physim.json")
    m.filename = "robot"            # typed by the user
    r = m.accept()                  # -> Result("confirm_overwrite" | "chosen" | "error" | "navigated")
    if r.status == "chosen": save_to(r.path)
"""
from __future__ import annotations

import fnmatch
import os
import sys
import time
from dataclasses import dataclass, field

SCENE_EXT = ".physim.json"

# (label, patterns). Patterns are matched case-insensitively against file names; folders always show.
FILTERS = [
    ("All files (*)", ("*",)),
    ("Scenes (*.physim.json, *.json)", ("*.physim.json", "*.json")),
]

SORT_KEYS = ("name", "size", "modified", "type")

INVALID_NAME_CHARS = '<>:"/\\|?*\0'
RESERVED_WINDOWS = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                    *(f"LPT{i}" for i in range(1, 10))}


@dataclass
class Entry:
    name: str
    path: str
    is_dir: bool
    size: int = 0
    mtime: float = 0.0

    @property
    def kind(self):
        if self.is_dir:
            return "Folder"
        ext = os.path.splitext(self.name)[1]
        return (ext[1:].upper() + " file") if ext else "File"


@dataclass
class Result:
    status: str                 # "chosen" | "navigated" | "confirm_overwrite" | "error"
    path: str = ""
    message: str = ""


def format_size(n):
    if n < 1024:
        return f"{n} B"
    for unit in ("KB", "MB", "GB", "TB"):
        n /= 1024.0
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
    return f"{n} B"                                        # pragma: no cover


def format_time(t):
    if not t:
        return ""
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(t))
    except (OverflowError, OSError, ValueError):
        return ""


def check_name(name):
    """Return None if `name` is usable as a single file / folder name, else a message."""
    if not name or not name.strip():
        return "Enter a file name."
    if name != name.strip():
        return "A name cannot start or end with a space."
    if name in (".", ".."):
        return f"'{name}' is not a valid name."
    bad = sorted({c for c in name if c in INVALID_NAME_CHARS})
    if bad:
        return "A name cannot contain: " + " ".join(c if c != "\0" else "\\0" for c in bad)
    if sys.platform.startswith("win"):
        if name.endswith("."):
            return "A name cannot end with a dot."
        if name.split(".")[0].upper() in RESERVED_WINDOWS:
            return f"'{name}' is a reserved name."
    return None


def places():
    """[(label, path)] shortcuts that exist on this machine."""
    out, seen = [], set()

    def add(label, p):
        p = os.path.abspath(os.path.expanduser(p))
        if p not in seen and os.path.isdir(p):
            seen.add(p)
            out.append((label, p))

    add("Current folder", os.getcwd())
    home = os.path.expanduser("~")
    add("Home", home)
    for name in ("Desktop", "Documents", "Downloads"):
        add(name, os.path.join(home, name))
    if sys.platform.startswith("win"):
        for c in "CDEFGHIJKLMNOPQRSTUVWXYZ":
            add(f"{c}:", f"{c}:\\")
    else:
        add("Computer (/)", os.sep)
    return out


class FileDialogModel:
    def __init__(self, mode="open", directory=".", filename="", filters=None, default_ext=SCENE_EXT,
                 show_hidden=False):
        if mode not in ("open", "save"):
            raise ValueError("mode must be 'open' or 'save'")
        self.mode = mode
        self.filters = list(filters or FILTERS)
        self.filter_index = 0
        self.default_ext = default_ext
        self.show_hidden = show_hidden
        self.sort_key = "name"
        self.sort_desc = False
        self.filename = filename
        self.search = ""                       # optional "contains" text filter
        self.entries: list[Entry] = []         # what is shown (filtered + sorted)
        self.total = 0                         # entries in the folder before filtering
        self.error = ""                        # last listing / action problem, shown by the UI
        self.selected: str | None = None       # name of the highlighted entry
        self.directory = os.getcwd()
        self._back: list[str] = []
        self._forward: list[str] = []
        self._all: list[Entry] = []
        start = os.path.abspath(os.path.expanduser(directory or "."))
        if not os.path.isdir(start):
            start = os.getcwd()
        self.directory = start
        self.refresh()

    # ------------------------------------------------------------- listing
    def refresh(self):
        """Re-read the current folder from disk and rebuild the visible list."""
        self._all = []
        try:
            with os.scandir(self.directory) as it:
                for de in it:
                    try:
                        is_dir = de.is_dir()                  # follows symlinks; False if broken
                        st = de.stat()
                        size, mtime = (0 if is_dir else st.st_size), st.st_mtime
                    except OSError:                           # broken link, vanished file ...
                        is_dir, size, mtime = False, 0, 0.0
                    self._all.append(Entry(de.name, de.path, is_dir, size, mtime))
            self.error = ""
        except OSError as e:
            self.error = f"Cannot read folder: {e.strerror or e}"
        self.total = len(self._all)
        self._rebuild()

    def _rebuild(self):
        pats = self.filters[self.filter_index][1] if self.filters else ("*",)
        needle = self.search.strip().lower()
        shown = []
        for e in self._all:
            if not self.show_hidden and e.name.startswith("."):
                continue
            if needle and needle not in e.name.lower():
                continue
            if not e.is_dir and not any(fnmatch.fnmatch(e.name.lower(), p.lower()) for p in pats):
                continue
            shown.append(e)
        keys = {
            "name": lambda e: e.name.lower(),
            "size": lambda e: (e.size, e.name.lower()),
            "modified": lambda e: (e.mtime, e.name.lower()),
            "type": lambda e: (e.kind.lower(), e.name.lower()),
        }
        key = keys.get(self.sort_key, keys["name"])
        dirs = sorted((e for e in shown if e.is_dir), key=key, reverse=self.sort_desc)
        files = sorted((e for e in shown if not e.is_dir), key=key, reverse=self.sort_desc)
        self.entries = dirs + files                           # folders always first
        if self.selected and not any(e.name == self.selected for e in self.entries):
            self.selected = None

    def set_filter(self, index):
        self.filter_index = max(0, min(index, len(self.filters) - 1))
        self._rebuild()

    def set_search(self, text):
        self.search = text
        self._rebuild()

    def set_show_hidden(self, on):
        self.show_hidden = bool(on)
        self._rebuild()

    def sort_by(self, key, descending=None):
        """Sort by a column; choosing the same column again flips the direction."""
        if key not in SORT_KEYS:
            return
        if descending is None:
            descending = (not self.sort_desc) if key == self.sort_key else False
        self.sort_key, self.sort_desc = key, bool(descending)
        self._rebuild()

    def find(self, name):
        for e in self._all:
            if e.name == name:
                return e
        return None

    def exists(self, name):
        """Case-insensitive on Windows / macOS style file systems is decided by the OS itself."""
        return os.path.lexists(os.path.join(self.directory, name))

    # ---------------------------------------------------------- navigation
    def navigate(self, path, remember=True):
        """Go to a folder. Returns False (and stays put, with `error` set) if it cannot be opened."""
        target = os.path.abspath(os.path.expanduser(path))
        if not os.path.isdir(target):
            self.error = f"Not a folder: {target}"
            return False
        if not os.access(target, os.R_OK | os.X_OK):
            self.error = f"No permission to open: {target}"
            return False
        if target != self.directory:
            if remember:
                self._back.append(self.directory)
                del self._back[:-50]
                self._forward.clear()
            self.directory = target
        self.search = ""
        self.selected = None
        self.refresh()
        return True

    def up(self):
        parent = os.path.dirname(self.directory.rstrip("\\/")) or self.directory
        if parent == self.directory:
            return False
        return self.navigate(parent)

    @property
    def can_up(self):
        return os.path.dirname(self.directory.rstrip("\\/")) not in ("", self.directory)

    @property
    def can_back(self):
        return bool(self._back)

    @property
    def can_forward(self):
        return bool(self._forward)

    def back(self):
        while self._back:
            prev = self._back.pop()
            if os.path.isdir(prev):
                self._forward.append(self.directory)
                self.directory = prev
                self.search, self.selected = "", None
                self.refresh()
                return True
        return False

    def forward(self):
        while self._forward:
            nxt = self._forward.pop()
            if os.path.isdir(nxt):
                self._back.append(self.directory)
                self.directory = nxt
                self.search, self.selected = "", None
                self.refresh()
                return True
        return False

    def go_text(self, text):
        """Path-bar entry: a folder navigates there; a file navigates to its folder and picks it."""
        text = text.strip().strip('"')
        if not text:
            return False
        p = os.path.abspath(os.path.expanduser(text if os.path.isabs(os.path.expanduser(text))
                                               else os.path.join(self.directory, text)))
        if os.path.isdir(p):
            return self.navigate(p)
        if os.path.isfile(p):
            ok = self.navigate(os.path.dirname(p))
            if ok:
                self.pick(os.path.basename(p))
            return ok
        self.error = f"No such folder: {p}"
        return False

    # ----------------------------------------------------------- selection
    def pick(self, name):
        """Single click on an entry: highlight it; a file's name goes into the file-name box."""
        self.selected = name
        e = self.find(name)
        if e is not None and not e.is_dir:
            self.filename = e.name
        self.error = ""

    def activate(self, name):
        """Double click: enter a folder, or accept a file."""
        e = self.find(name)
        if e is None:
            return Result("error", message="That entry no longer exists.")
        if e.is_dir:
            if self.navigate(e.path):
                return Result("navigated", self.directory)
            return Result("error", message=self.error)
        self.filename = e.name
        self.selected = e.name
        return self.accept()

    # -------------------------------------------------------------- accept
    def full_path(self):
        """Resolve the file-name box to a path (an absolute or ~ path is allowed there too)."""
        name = self.filename.strip()
        name = os.path.expanduser(name)
        return os.path.abspath(name if os.path.isabs(name) else os.path.join(self.directory, name))

    def with_default_ext(self, name):
        """Save: a name without any extension gets the scene extension."""
        if self.mode == "save" and self.default_ext and not os.path.splitext(name)[1]:
            return name + self.default_ext
        return name

    def accept(self, overwrite_confirmed=False):
        """The OK / Open / Save button (or Enter, or double click).

        Open:  an existing file -> chosen; a folder -> navigates into it.
        Save:  a valid name -> chosen, or confirm_overwrite if the file already exists
               (call again with overwrite_confirmed=True once the user agrees).
        """
        raw = self.filename.strip()
        if not raw:
            return self._fail("Enter a file name.")
        path = self.full_path()
        if os.path.isdir(path):                           # typed a folder name: go there
            if self.navigate(path):
                self.filename = ""
                return Result("navigated", self.directory)
            return Result("error", message=self.error)
        if self.mode == "open":
            if not os.path.isfile(path):
                return self._fail(f"File not found: {os.path.basename(path)}")
            if not os.access(path, os.R_OK):
                return self._fail(f"No permission to read: {os.path.basename(path)}")
            return Result("chosen", path)
        # save
        folder, base = os.path.split(path)
        msg = check_name(base)
        if msg:
            return self._fail(msg)
        path = os.path.join(folder, self.with_default_ext(base))
        if not os.path.isdir(folder):
            return self._fail(f"Folder does not exist: {folder}")
        if not os.access(folder, os.W_OK):
            return self._fail(f"No permission to write in: {folder}")
        if os.path.isdir(path):
            return self._fail("A folder with that name already exists.")
        if os.path.exists(path) and not overwrite_confirmed:
            return Result("confirm_overwrite", path)
        self.error = ""
        return Result("chosen", path)

    def _fail(self, msg):
        self.error = msg
        return Result("error", message=msg)

    # ----------------------------------------------------- rename / folder
    def rename(self, old_name, new_name):
        """Rename a file or folder in the current directory. Returns (ok, message)."""
        e = self.find(old_name)
        if e is None:
            return self._ret(False, "That entry no longer exists.")
        msg = check_name(new_name)
        if msg:
            return self._ret(False, msg)
        if new_name == old_name:
            return self._ret(True, "")
        dst = os.path.join(self.directory, new_name)
        same_file_other_case = new_name.lower() == old_name.lower()
        if os.path.lexists(dst) and not same_file_other_case:
            return self._ret(False, f"'{new_name}' already exists.")
        try:
            os.rename(e.path, dst)
        except OSError as ex:
            return self._ret(False, f"Rename failed: {ex.strerror or ex}")
        if self.filename == old_name:
            self.filename = new_name
        self.refresh()
        self.selected = new_name if self.find(new_name) else None
        return self._ret(True, f"Renamed to {new_name}")

    def make_folder(self, name):
        """Create a sub-folder of the current directory and return (ok, message)."""
        msg = check_name(name)
        if msg:
            return self._ret(False, msg)
        path = os.path.join(self.directory, name)
        if os.path.lexists(path):
            return self._ret(False, f"'{name}' already exists.")
        try:
            os.mkdir(path)
        except OSError as ex:
            return self._ret(False, f"Cannot create folder: {ex.strerror or ex}")
        self.refresh()
        self.selected = name if self.find(name) else None
        return self._ret(True, f"Created folder {name}")

    def _ret(self, ok, msg):
        self.error = "" if ok else msg
        return ok, msg


@dataclass
class DialogState:
    """What the UI keeps besides the model: transient text boxes and sub-popups."""
    path_text: str = ""
    rename_target: str = ""
    rename_text: str = ""
    new_folder_text: str = ""
    status: str = ""
    pending_overwrite: str = ""
    extra: dict = field(default_factory=dict)
