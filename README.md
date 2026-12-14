# Physics Sandbox

A 3D rigid-body playground: place primitives, group them into models, set forces and constraints, press Play.
Window: **pyglet**. Widgets: **Dear ImGui Bundle**. Physics: written from scratch with numpy.

```bash
pip install -r requirements.txt
python src/robotic-arm-sim/__init__.py [scene.physim.json]      # or: python -m physics_sim
python -m unittest discover -s src/tests -t .   # 179 tests, no display needed

vu install -r requirement.txt
vu run robotic-arm-sim


World is right-handed, **Z up**. Euler angles are XYZ degrees.

## Objects
Rectangle (box), Sphere, Cylinder, Plane, Cone, Torus (cylinder / cone / torus axis = local Z; plane normal = +Z),
plus **Group** and **Empty** (plain axes, never rendered). Every shape has a **Rendering** switch: off = an
empty / invisible object (still simulated, drawn as a grey wire while *View > Show non-rendering objects* is on).

## Rigid bodies
Physics > **Rigid Body**, then **Type**:
* **Active** - simulated: mass, friction, bounciness, damping, gravity switch, initial velocity / spin, a constant
  **directional force** (N) and **angular force** (N·m), each in world or local axes. Editable between runs.
* **Passive** - fixed obstacle that active bodies collide with.

## Grouping
Select objects, **Group** (Ctrl+G). Enable Rigid Body on the **top** object: every shape under it becomes one
compound body (mass per shape summed, centre of mass and inertia computed from all parts).

## Universal joint / gimbal (2 rotation axes)
Ready-made: *File > Examples > Universal joint (gimbal)*. By hand:
1. Anchor object: Rigid Body on, Type **Passive**. Swinging object (or group): Rigid Body on, Type **Active**.
2. Select the anchor, Ctrl+click the swinging object, **Pivot constraint from selection** - an Empty with a
   Rigid Body Constraint (First = anchor, Second = swinging object). Move / rotate the Empty to the pivot.
3. Constraint Type **Generic**. Linear X, Y, Z checked, Lower = Upper = 0 (locked). Angular **Y** checked,
   0 / 0 (locked); angular **X** and **Z** unchecked (free) or checked with limits such as -45 .. 45.
   The button *Make Universal Joint* applies exactly this. Other types (Fixed, Point, Hinge, Slider, Piston) fill the limits for you.

The constraint frame is the Empty's transform; angular limits are the Euler XYZ angles of the second body's
frame relative to the first's, measured in the Empty's axes.

## 6-axis robot arm (example)
*File > Examples > 6-axis robot arm*, then **Play**. It is built only from the existing primitives (cylinders for
the arm segments and hubs, boxes for the cheeks, palm and fingers): a passive base on a pedestal and six active
links, joined by six joints. Open the **Joint drives** window and move a slider per axis, or tick **Demo motion**.

| Axis | Joint (Empty) | Moves | Range (from the start pose) |
|---|---|---|---|
| 1 | Base rotation | swivels the whole arm left / right about the vertical base | -170 .. +170 |
| 2 | Shoulder pitch | swings the lower arm forward / back (about world Y) | -100 .. +70 |
| 3 | Elbow pitch | raises / lowers the upper arm and everything beyond it | -110 .. +60 |
| 4 | Wrist roll | rolls the forearm section about the arm's long axis | unlimited (360) |
| 5 | Wrist pitch | tilts the wrist up / down | -110 .. +80 |
| 6 | Tool roll | rotates the gripper about its own axis | unlimited (360) |

Each joint is an Empty with a **Generic Rigid Body Constraint** (linear X/Y/Z locked at 0, angular X and Y locked
at 0, angular **Z** free or limited) plus a **servo drive** on Z. The Empty's Z axis is the hinge axis, so you can
rebuild or modify any joint by hand exactly like the universal joint above. Angles and limits are measured from
the pose the arm is in when Play is pressed (a bent "ready" pose). The links collide with each other and the floor,
so the arm stops when it touches something; the strongest joints are the shoulder and elbow.

## 6-axis robot arm drawing a square on Z-axis (example)
*File > Examples > 6-axis robot arm drawing a square on Z-axis*. The same arm, but the gripper is a **paint nozzle**
(a cone whose apex is the tip) and a white **canvas** lies in front of it. The nozzle always points straight down and
the square lies in a **horizontal plane, perpendicular to the Z axis**, at a fixed height just above the canvas. The
arm follows it with inverse kinematics, so all six servo joints move and the real physics arm paints the square
(about 3 mm mean error in the headless run).

**Painting window** (right side): the **Paint ON (spray)** switch, colour, brush width, spray reach, *Clear paint*,
and a **Play path** control (choose a path, *Play path* / *Stop*, tool speed, progress). Paint ON is also a manual
switch: tick it and move the joints in *Joint drives* to paint by hand. Paint lands on the canvas under the nozzle
while the switch is ON and the tip is within the spray reach. Paint is not part of the scene file and survives Reset.

**Path Manager** (separate window; menu bar **Paths > Path Manager...**, or the button in the Painting window).
It is a normal window, so you can leave it open while the simulation runs:
1. **The list** of all paths with their point count and length; click one to select it (it is drawn in the 3D view).
2. **Create Path...** opens the drawing dialog (also **Paths > Create Path...**), see below. The example starts
   with one ready-made square path in the list.
3. **Record the end-effector path**: name, *Start recording*, then play a path or move the joints. Every ~1 cm the
   tip position and the paint switch are stored. *Stop and keep* (or Reset) adds it to the list.
4. **Selected path**: rename it (Enter or *Rename*; names are unique, ignoring case), see its size, delete it.
5. **Path file (one path per file)**: *Save selected path...* writes the selected path to its own `*.path.json`;
   *Load path...* adds the one path in a file to the list (a repeated name gets "2", "3" ...). Both are also in
   the **Paths** menu and use the same file dialog as scenes. A file with several paths (an older format) is
   refused with a message. A recorded path can be played again.

**Create Path dialog** (a 2D canvas for custom paths):
* **The 2D canvas is a rectangle placed in the arm's 3D space**, in a horizontal plane (perpendicular to Z). Its
  placement is set on the right: *Centre X / Y*, *Height above canvas* (the drawing plane), *Rotation about Z*,
  *Width* and *Height*, and the *Approach lift* the nozzle rises between shapes. By default it lies exactly on the
  real canvas. The rectangle is outlined in the 3D view (its lifted copy too), together with a live preview of the path.
* **Its boundaries are the arm's reach.** The canvas is shaded: dark red = the arm cannot paint there (outside its
  reach or a joint limit, at the drawing height or at the lifted height; the rectangle's own edge also counts),
  blue-grey = reachable. The shading follows the placement as you change it, "Reachable: N %" says how much is
  left, and the orange dot is the robot base. Moving the canvas out of reach leaves nothing to draw on.
* **Tools:** Freehand, Line, Polyline (click vertices, double- or right-click to finish, optional *Close the
  shape*), Rectangle, Circle (centre to rim), Ellipse (box corners), Polygon (3-12 sides, centre to first corner) and
  Star (3-12 tips). *Snap to grid* rounds to 1 / 2 / 5 / 10 cm. *Paint ON for the next shapes* off makes a shape a
  dry move (shown blue) that is travelled without paint.
* **Limits while drawing:** the shape under the mouse is green while the whole of it is reachable and red if not;
  a red shape is refused with the place where it leaves the reach. Freehand keeps the reachable stretches and drops
  the rest; a polyline refuses a vertex that is unreachable. If you move the canvas afterwards, shapes that no longer
  fit turn red and the path cannot be created until you fix them.
* **Shapes list:** select, *Delete selected*, *Undo last*, *Clear*. Shapes are drawn in list order: the nozzle
  lifts, travels to the next shape and lowers. *Create path* (with the name you type) adds it to the path list; the path
  is checked against every joint limit first, including the lifted moves between shapes, and refused with a reason
  if the arm cannot follow it.

A path is a list of `[x, y, z, paint]` points (metres, paint 0 / 1) in world coordinates; the file is
`{"format": "physim-path", "version": 2, "path": {"name": ..., "points": [...]}}`, so you can edit it by hand.
Playing checks first that every point is inside the arm's reach and joint limits and says which point is not. The
tool moves at *Tool speed* and waits whenever the real arm lags more than 5 cm behind the target, so corners stay
square. The painting set-up is stored in the scene file (`painter_setup`), so saved scenes keep the painting
windows. Other examples have no painter (the Paths menu items are then disabled).

### Servo drive (motor)
Constraint panel > **Servo drive**: tick an angular axis to give it a motor. **Target** is the angle to hold or
move to (degrees, relative to the start pose), **Max torque** limits how hard it can push (too small and the load
wins, e.g. gravity on a long arm) and **Max speed** limits how fast it turns. A limited axis approaches its target
directly and never goes beyond its limits; a free axis takes the shortest way round. Drive X or Z: the middle axis (Y)
only measures -90..+90 degrees. The **Joint drives** window moves the *live* targets while running; they are not
saved in the scene, and **Reset** returns to the targets set in the constraint panel.

## Simulation mode and Edit mode
The app has two modes, switched with **Tab**, *Mode* in the menu bar, or the *Simulation / Edit* buttons at the top of
the Simulation window.

* **Simulation mode** (the default): Play / Pause / Step / Reset, the joint drives and the painting example work.
  Editing is **disabled**: no gizmo handles, no dragging or wheel-resizing, no Add / Edit menus, the Objects buttons
  and the Properties panel are read-only, no undo / redo, no delete / group / duplicate shortcuts. You can still
  click to select an object, orbit / zoom the camera, change gravity, speed and solver settings, and open or save files.
* **Edit mode**: switching to it **stops the simulation** and puts the scene back at its editable pose.
  **Play, Step and Reset are disabled** (and Space / R do nothing for the simulation). Switching back to Simulation mode
  drops the vertex / edge / face selection and the editing tools, and Play works again.

In Edit mode a new **Edit Tools** window appears:

| Section | What it does |
|---|---|
| **Tool** | **Select** (Q) click / Ctrl+click, box select in component modes. **Move** (W) drag the object or an arrow. **Rotate** (E) rings, or drag the object. **Scale** (R) arrow = stretch along an axis, drag the object or use the wheel = uniform. **Transform** (T) the combined gizmo described below (default) |
| **Select** | **Object** (0), **Vertex** (1), **Edge** (2), **Face** (3). Choosing a component mode on a primitive turns it into an *editable mesh* (undoable). All (A), None (Alt+A), Invert (Ctrl+I). Selections convert between modes the way Blender does (e.g. 4 vertices of a face become that face in face mode) |
| **Transform selection** | Type a *Move by*, *Rotate* (axis + degrees) or *Scale by* and press Apply. Works on whole objects or on the selected vertices / edges / faces (about their centre, in the object's local axes) |
| **Mesh** | **Convert to editable mesh**, **Extrude** (Ctrl+E) with a distance, **Delete** (X) the selected components, **Flip normals** |
| **Modifiers** | **+ Array**, **+ Mirror**, **+ Boolean**; each can be switched off, moved up / down, removed; **Apply all modifiers** bakes the stack into the mesh |

**Vertices, edges, faces.** The mesh being edited is drawn with its vertices, edges and faces over the scene
(selected ones orange; they are drawn on top, "X-ray" style). Click a vertex / edge / face, Ctrl+click to add or
remove, or drag a rubber-band box on empty space. With a selection the gizmo appears at its centre in the object's
axes: arrows move (or stretch, for the Scale tool), rings rotate, the wheel over the selection scales it.
A whole drag is one undo step.

**Extrude.** *Faces*: the selected faces are extruded as one region (side walls are added around the region's
boundary, the old faces are replaced by the new ones) and moved along their average normal by *Distance*; use
distance 0 and drag the arrows to pull them out freely. *Edges*: each selected edge gets a new wall face and a new
edge, moved away from the face. Vertices cannot be extruded (a mesh here has faces only, no loose edges).

**Modifiers** work on any shape (an editable mesh, or a primitive - the final geometry is then used for drawing,
picking and physics):
* **Array** (Blender's Array, fixed count): *Count* copies, offset by a *relative* factor of the shape's size and / or a
  *constant* distance, per axis.
* **Mirror**: reflects across the object's own X / Y / Z planes (through its origin); several axes can be ticked.
* **Boolean**: *union / difference / intersect* with an *operand* object (the Blender Boolean modifier - the request's
  "binary modifier" is read as Boolean). The operand is taken at its current position, can be shown as an outline,
  and is stored by object id. It is computed with a BSP-tree CSG, so use closed shapes (not planes); very large
  meshes (over ~1500 polygons together) are skipped with a note. The result is frozen at the editing pose, so it
  does not change while the bodies move in a simulation.

An editable mesh is stored in the scene file (vertices + polygon faces) with its modifiers, saves / loads, duplicates and
undoes like everything else. In a simulation a mesh is approximated by spheres filling its volume (a thin or open mesh
by spheres on its vertices), like the other shapes.

## Moving, resizing and rotating (transform gizmo)
The selected object shows a gizmo at its origin in the object's **own (local) axes**, labelled `x y z`, with three
**arrows** (move) and three **rings** (rotate - the "gimbal"). X is red, Y green, Z blue. It can be hidden with
*Show local axes + rings* (Simulation window). The world X / Y / Z axes are drawn at the origin of the scene
(*Show world XYZ axes*). There is no separate global (world-aligned) gizmo. The handles exist **in Edit mode only**,
and which ones show depends on the tool (Move / Scale: arrows, Rotate: rings, Transform: both). The table below
is the default **Transform** tool.

| Mouse | Result |
|---|---|
| Left-drag an object | Move it on the ground plane (Shift = vertical). Moves all selected objects |
| Left-drag an **arrow** | Move along that local axis only |
| Left-drag a **ring** | Rotate about that axis |
| **Wheel** over the object | Resize uniformly (a group resizes all its children, positions included) |
| **Wheel** over an arrow / ring | Resize along that axis only |
| **Wheel-press + drag** on the object | Free rotate: horizontal = turn about up, vertical = tilt (about the object's local axes) |
| **Wheel-press + drag** on a ring or arrow | Rotate about that axis (angle follows the mouse around the object) |
| Wheel / wheel-press elsewhere | Zoom camera / pan camera. **Ctrl + wheel** always zooms the camera |
| Right-drag, Shift + right-drag | Orbit, pan |
| Left click, Ctrl + left click | Select, add to selection |

The arrows start a short way out from the origin, so the middle of the object is free for plain move / resize.
Editing needs Edit mode (Tab). Sizes are clamped to 0.01 .. 1000.

## Groups
Properties > **Group** shows which group the selected object belongs to (and its full path). Open the box to move
it into any other group, or `<none>` for the scene root. The object keeps its world position, rotation and size;
a group cannot be placed inside itself or its own descendants (those are not listed).

## Undo / redo
Everything that changes the scene can be undone: moving, rotating and resizing on the canvas, adding, deleting,
duplicating, grouping, ungrouping and re-parenting objects, and every edit in the Properties and Simulation panels
(transforms, shape sizes, physics, constraints, gravity, ground ...).

* **Ctrl+Z** undo, **Ctrl+Y** or **Ctrl+Shift+Z** redo. Also *Edit > Undo / Redo* (named after the action, e.g.
  "Undo Rotate") and the **Undo / Redo** buttons in the Simulation window.
* One step per gesture: a whole mouse drag, or a whole drag on a slider, is a single step. A quick burst of
  wheel notches (resize) is a single step too.
* Selection restores with the step, objects keep their identity, and constraints stay linked.
* Undo / redo is part of Edit mode (the buttons, shortcuts and menu are disabled in Simulation mode). Mesh edits
  (vertex moves, extrudes, deletes, modifier changes, conversions) are undoable like everything else.
* Not undoable: camera moves, selecting, and the simulation itself (Reset returns to the editable scene).
  Undoing while a simulation exists stops it first. Opening a file, New and loading an example start a fresh history.
* Keeps the last 100 steps. Ctrl+Z is ignored while a drag is in progress or while typing in a text box.

## Files: Open, Save, Save As
*File > Open...*, *Save* and *Save As...* (Ctrl+O, Ctrl+S, Ctrl+Shift+S). Scenes are JSON (`*.physim.json`).
*Save* writes straight to the current file; if the scene has no file yet it opens *Save As*. The window title
shows the file name, with `*` in front while there are unsaved changes.

The file dialog lists **every file and folder** of the current directory (folders first), with size, modified
time and type:
* **Click** a column header to sort (click again to reverse). **Click** a file to put its name in the
  *File name* box - edit it there to save under a different name. **Double-click** a folder to enter it, or a
  file to open / save it. Typing a folder name, or a full path, in the file-name or path box also works.
* Toolbar: Back, Forward, Up (Backspace), Refresh, an editable **path bar**, and a **search** box. The left
  column has shortcuts (current folder, Home, Desktop / Documents / Downloads, drives / root).
* Filter: *All files* (default) or *Scenes* only. *Show hidden* shows dot-files.
* **New folder** and **Rename (F2)** work on the selected entry. Names with `\ / : * ? " < > |` are refused.
* *Save As* adds `.physim.json` when the name has no extension, asks before **replacing** an existing file, and
  refuses missing or read-only folders. *Open* warns before discarding unsaved edits.
* Errors (unreadable folder, bad scene file, ...) appear in red in the dialog, which stays open. Saving writes a
  temporary file first, and a scene file that fails to load leaves the current scene untouched.
* Esc or Cancel closes the dialog. The scene is locked behind it (no canvas editing or shortcuts).

## Keyboard
Always: **Tab** switch Simulation / Edit · F frame · Ctrl+N / O / S new / open / save · Ctrl+Shift+S save as.
Esc never closes the window.
Simulation mode: Space play/pause · R reset.
Edit mode: Q / W / E / R / T tools (select / move / rotate / scale / transform) · 0 / 1 / 2 / 3 object / vertex / edge / face ·
A select all, Alt+A none, Ctrl+I invert · Ctrl+E extrude · X / Del delete (components in a component mode) ·
Ctrl+G group · Shift+D duplicate · Ctrl+Z undo · Ctrl+Y or Ctrl+Shift+Z redo.

## Building a standalone Windows .exe
The app is packaged with [PyInstaller](https://pyinstaller.org) into **one file, `dist\PhysicsSandbox.exe`**, that runs
on Windows 10 / 11 without Python. PyInstaller cannot cross-compile, so the build has to run on Windows:

1. Install Python 3.11 (or 3.10 - 3.13) from python.org, ticking *Add python.exe to PATH*.
2. Unzip the project, then double-click **`build_windows.bat`** (or run it in a Command Prompt). It makes a private
   virtual environment, installs `requirements.txt` + PyInstaller, and builds. Takes a few minutes.
3. Take `dist\PhysicsSandbox.exe`. Scene files, paths and `imgui.ini` are read / written in the folder the app is
   started from.

* `build_windows.bat console` builds a variant that also opens a console window - use it if the exe closes straight away.
  The normal build has no console; if it crashes it writes **`physics_sandbox_error.log`** next to the exe (or in the
  temp folder) and shows a message box.
* No Windows machine? Copy `packaging/github-build-windows.yml` to `.github/workflows/` in a GitHub repository and run
  the workflow; the exe is attached to the run as an artifact.
* The recipe is `packaging/physics_sandbox.spec`. If a build reports a missing module or asset, add it to `hiddenimports`
  there. UPX is off on purpose (it causes antivirus false positives). An unsigned one-file exe may still trigger
  SmartScreen ("Windows protected your PC" > *More info* > *Run anyway*), and the first start is a few seconds slower while
  it unpacks itself.
* If the exe stops with `No module named ...`, add that module to `hiddenimports` in the spec and rebuild
  (`physics_sandbox_error.log` names it). PyOpenGL is required by imgui_bundle's pyglet backend and is in `requirements.txt`.
* The app needs an OpenGL 3.3 capable graphics driver (any PC from the last decade; install the vendor driver in a VM).

## Code layout
```
physics_sim/core/   no GUI: mathutil, shapes (meshes, collision proxies), mesh (editable mesh, selection, extrude, picking),
                    modifiers (Array / Mirror / Boolean CSG, evaluation), meshgeom (mesh proxies + ray hits), scene (graph, JSON), filedialog (listing, names),
                    arm_paint (arm kinematics, tool paths + path files, painter), path_draw (2D canvas placement, reach map, shape tools), collision,
                    physics (bodies, contacts, generic 6-DOF joint + servo drives), camera, picking, gizmo (handles, rotate/scale), presets
packaging/          PyInstaller spec + CI workflow (build_windows.bat in the project folder)
physics_sim/session.py   app state (simulate / edit mode, tools, component selection) + commands + undo/redo history (testable headless)
physics_sim/ui/     renderer (OpenGL 3.3 core, shaders), panels (imgui), filedialog_ui + painter_ui (imgui), app (pyglet loop, input)
tests/              edit mode (mesh, modifiers, session, mouse / keyboard, panels with a fake imgui), core physics, gimbal, scene, camera/picking, session, undo history, gizmo maths, mouse interaction (fake pyglet/imgui), the robot arm, painting
```

## Physics notes and limits
Sub-stepped sequential impulses (8 substeps x 10 iterations by default). Active bodies collide as clouds of
spheres, so boxes, cylinders and cones have slightly rounded corners; passive boxes and planes are exact.
Passive bodies never move, even if scripted - there is no animated passive mode. Thin, fast objects can tunnel.
Angular limits use Euler angles, so they are best behaviour away from +-90 deg on the middle (Y) axis.

## Not verified here
**The Windows .exe has not been built or run**: this development sandbox is Linux without Windows or network
access, so `build_windows.bat` / `packaging/physics_sandbox.spec` are written from PyInstaller's documented behaviour and
only syntax-checked. The most likely first-build snags are a missing hidden import (pyglet back-ends, imgui_bundle,
distutils on Python 3.12+) - see the notes above.

The edit-mode **logic** (meshes, selection, extrude, modifiers, mode switching, tool / handle behaviour, and every
panel function against a fake imgui) is covered by tests that pass. The new GUI-dependent parts are **not run** against the
real libraries: the component overlay drawn with imgui draw-list calls (`app._draw_component_overlay`, `_draw_band`),
the mesh vertex lists and gizmo `parts` in `renderer.py`, and the Edit Tools window's real imgui calls (`push_id`,
`drag_int`, `radio_button` return shapes) in `panels.py`.

The simulation, scene, picking and session logic are covered by tests that pass. The pyglet window, the OpenGL
renderer and the imgui panels were **not run**: pyglet and imgui_bundle are not installed in the development
sandbox and there is no display, so those files are only syntax-checked. If the first launch fails, look at
`physics_sim/ui/app.py` (GL config, `create_renderer`, input handlers), `renderer.py` (pyglet ShaderProgram
uniform / vertex-list calls, including the new paint / path vertex lists), `panels.py`, `filedialog_ui.py` and
`painter_ui.py` (imgui_bundle return-value shapes, table and selectable flag names). The file-dialog *logic* (`core/filedialog.py`) has no GUI and was only smoke-checked by
hand. The painting logic (`core/arm_paint.py`, `core/path_draw.py`) is covered by tests, including real physics runs. The
Create Path canvas (`painter_ui.py`: imgui draw-list calls, mouse handling) and the 3D preview in `renderer.py` are not.
