"""Edit mode: editable meshes, selection, extrude / delete, modifiers (Array, Mirror, Boolean), mode switching."""
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_sim.core import mesh as M
from physics_sim.core import meshgeom, modifiers as MD
from physics_sim.core.camera import OrbitCamera
from physics_sim.core.picking import pick
from physics_sim.core.physics import PhysicsWorld
from physics_sim.core.scene import Scene
from physics_sim.session import Session


def open_edges(m):
    return [e for e, f in m.edge_faces().items() if len(f) != 2]


class TestPrimitives(unittest.TestCase):
    def test_closed_outward_manifolds(self):
        for name, m in (("box", M.box()), ("cylinder", M.cylinder()), ("cone", M.cone()),
                        ("sphere", M.sphere()), ("torus", M.torus())):
            self.assertEqual(open_edges(m), [], name)
            self.assertGreater(m.signed_volume(), 0.0, name)

    def test_box_volume_and_plane(self):
        self.assertAlmostEqual(M.box((2, 3, 4)).signed_volume(), 24.0)
        self.assertEqual(len(M.plane().faces), 1)

    def test_from_primitive_matches_params(self):
        m = M.from_primitive("cylinder", {"radius": 1.0, "height": 2.0})
        lo, hi = m.bounds()
        self.assertAlmostEqual(hi[2] - lo[2], 2.0)
        with self.assertRaises(ValueError):
            M.from_primitive("group", {})

    def test_serialise_round_trip_and_sanitise(self):
        m = M.box()
        m2 = M.EditMesh.from_dict(json.loads(json.dumps(m.to_dict())))
        self.assertTrue(np.allclose(m.verts, m2.verts))
        self.assertEqual(m.faces, m2.faces)
        bad = M.EditMesh.from_dict({"verts": [[0, 0, 0]], "faces": [[0, 1, 2], [0, 0, 0]]})
        self.assertEqual(bad.faces, [])


class TestSelection(unittest.TestCase):
    def test_convert_between_modes(self):
        m = M.box()
        s = M.Selection("face")
        s.items = {0}
        s.convert(m, "vertex")
        self.assertEqual(s.items, set(m.faces[0]))
        s.convert(m, "edge")
        self.assertEqual(len(s.items), 4)
        s.convert(m, "face")
        self.assertEqual(s.items, {0})

    def test_all_none_invert(self):
        m = M.box()
        s = M.Selection("vertex")
        s.select_all(m)
        self.assertEqual(len(s), 8)
        s.invert(m)
        self.assertEqual(len(s), 0)

    def test_verts_of_each_mode(self):
        m = M.box()
        s = M.Selection("edge")
        s.items = {M.edge_key(0, 1)}
        self.assertEqual(s.verts(m), [0, 1])

    def test_validate_drops_missing(self):
        m = M.box()
        s = M.Selection("vertex")
        s.items = {1, 99}
        s.validate(m)
        self.assertEqual(s.items, {1})


class TestTransforms(unittest.TestCase):
    def test_rotate_and_scale_points(self):
        P = np.array([[1.0, 0, 0]])
        r = M.rotate_points(P, np.zeros(3), [0, 0, 1], np.pi / 2)
        self.assertTrue(np.allclose(r, [[0, 1, 0]]))
        s = M.scale_points(np.array([[2.0, 2, 2]]), np.array([1.0, 1, 1]), 3.0)
        self.assertTrue(np.allclose(s, [[4, 4, 4]]))
        a = M.scale_points(np.array([[2.0, 2, 2]]), np.zeros(3), 2.0, axis=[1, 0, 0])
        self.assertTrue(np.allclose(a, [[4, 2, 2]]))

    def test_xform_round_trip_with_scale(self):
        R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
        xf = M.Xform([1, 2, 3], R, [2, 1, 0.5])
        p = np.array([[0.3, -0.7, 1.1]])
        self.assertTrue(np.allclose(xf.to_local(xf.to_world(p)), p))

    def test_set_world_moves_vertices(self):
        m = M.box()
        xf = M.Xform([5, 0, 0], np.eye(3), [1, 1, 1])
        w = xf.to_world(m.verts[[0]])
        m.set_world([0], xf, w + [0, 0, 1])
        self.assertAlmostEqual(m.verts[0][2], -0.5 + 1.0)


class TestExtrudeDelete(unittest.TestCase):
    def test_extrude_face_keeps_closed_and_adds_volume(self):
        m = M.box()
        s = M.Selection("face")
        s.items = {0}                                      # the +Z face
        M.extrude(m, s, 0.5)
        self.assertEqual(open_edges(m), [])
        self.assertAlmostEqual(m.signed_volume(), 1.5)
        self.assertEqual(len(s.items), 1)
        top = next(iter(s.items))
        self.assertTrue(np.allclose(m.verts[m.faces[top]][:, 2], 1.0))

    def test_extrude_face_zero_distance_then_move(self):
        m = M.box()
        s = M.Selection("face")
        s.items = {0}
        M.extrude(m, s, 0.0)
        ids = s.verts(m)
        xf = M.Xform(np.zeros(3), np.eye(3), np.ones(3))
        m.set_world(ids, xf, xf.to_world(m.verts[ids]) + [0, 0, 1])
        self.assertAlmostEqual(m.signed_volume(), 2.0)

    def test_extrude_two_neighbouring_faces_as_a_region(self):
        m = M.box()
        s = M.Selection("face")
        s.items = {0, 2}                                   # +Z and +X share an edge
        M.extrude(m, s, 0.2)
        self.assertEqual(open_edges(m), [])
        self.assertEqual(len(s.items), 2)

    def test_extrude_edge_of_plane_makes_a_wall(self):
        p = M.plane()
        s = M.Selection("edge")
        s.items = {(0, 1)}
        M.extrude(p, s, 1.0)
        self.assertEqual(len(p.faces), 2)
        self.assertEqual(s.items, {(4, 5)})
        self.assertTrue(np.allclose(p.verts[4:, 1], -2.0))     # moved outwards, away from the face
        self.assertGreater(p.face_normal(1)[2], 0.9)           # wall winding matches the plane

    def test_extrude_vertices_refused(self):
        s = M.Selection("vertex")
        s.items = {0}
        with self.assertRaises(ValueError):
            M.extrude(M.box(), s, 1.0)

    def test_extrude_nothing_refused(self):
        with self.assertRaises(ValueError):
            M.extrude(M.box(), M.Selection("face"), 1.0)

    def test_delete_face_and_cleanup(self):
        m = M.box()
        s = M.Selection("face")
        s.items = {0}
        M.delete_selected(m, s)
        self.assertEqual(len(m.faces), 5)
        self.assertEqual(len(m.verts), 8)
        s.items = {0}
        M.delete_selected(m, s)
        self.assertEqual(len(s), 0)

    def test_delete_vertex_removes_its_faces(self):
        m = M.box()
        s = M.Selection("vertex")
        s.items = {0}
        M.delete_selected(m, s)
        self.assertEqual(len(m.faces), 3)                  # a corner touches three faces
        self.assertEqual(len(m.verts), 7)

    def test_flip_normals(self):
        m = M.box()
        M.flip_normals(m)
        self.assertLess(m.signed_volume(), 0)


class TestPicking(unittest.TestCase):
    def test_pick_vertex_edge_face(self):
        m = M.box()
        cam = OrbitCamera()
        cam.target = np.zeros(3)
        xy, ok = cam.project_many(m.verts, 800, 600)
        self.assertTrue(ok.all())
        v = M.pick_vertex(xy, ok, xy[3][0] + 2, xy[3][1] - 2)
        self.assertEqual(v, 3)
        self.assertIsNone(M.pick_vertex(xy, ok, -500, -500))
        a, b = 0, 1
        mid = (xy[a] + xy[b]) / 2
        self.assertEqual(M.pick_edge(m, xy, ok, mid[0], mid[1]), (0, 1))
        xf = M.Xform(np.zeros(3), np.eye(3), np.ones(3))
        fi = M.pick_face(m, xf, np.array([0.1, 0.2, 5.0]), np.array([0, 0, -1.0]))
        self.assertEqual(fi, 0)
        self.assertIsNone(M.pick_face(m, xf, np.array([3.0, 0, 5.0]), np.array([0, 0, -1.0])))

    def test_box_select(self):
        m = M.box()
        cam = OrbitCamera()
        cam.target = np.zeros(3)
        xy, ok = cam.project_many(m.verts, 800, 600)
        everything = (0, 0, 800, 600)
        self.assertEqual(M.box_select(m, "vertex", xy, ok, everything), set(range(8)))
        self.assertEqual(len(M.box_select(m, "face", xy, ok, everything)), 6)
        self.assertEqual(M.box_select(m, "vertex", xy, ok, (-9, -9, -5, -5)), set())


class TestModifiers(unittest.TestCase):
    def scene_obj(self, kind="mesh"):
        sc = Scene()
        return sc, sc.new_object(kind, position=(0, 0, 0))

    def test_array_relative_and_constant(self):
        sc, o = self.scene_obj()
        m = MD.new_modifier("array")
        m["count"] = 4
        o.modifiers.append(m)
        r = MD.evaluate(sc, o)
        self.assertEqual(len(r.verts), 32)
        self.assertAlmostEqual(r.verts[:, 0].max(), 3.5)
        m["use_relative"], m["use_constant"], m["constant"] = False, True, [2.0, 0, 0]
        r = MD.evaluate(sc, o)
        self.assertAlmostEqual(r.verts[:, 0].max(), 6.5)

    def test_array_count_is_clamped(self):
        v, f = MD.apply_array(M.box().verts, M.box().faces, {"count": 10 ** 6})
        self.assertEqual(len(v), 8 * MD.MAX_COUNT)

    def test_mirror_adds_outward_copy(self):
        box = M.box()
        v, f = MD.apply_mirror(box.verts + [1.0, 0, 0], box.faces, {"axis": [True, False, False]})
        self.assertAlmostEqual(M.EditMesh(v, f).signed_volume(), 2.0)
        v, f = MD.apply_mirror(box.verts + [1.0, 1.0, 0], box.faces, {"axis": [True, True, False]})
        self.assertAlmostEqual(M.EditMesh(v, f).signed_volume(), 4.0)

    def test_boolean_volumes(self):
        a, b = M.box((2, 2, 2)), M.sphere(0.7)
        vs = b.signed_volume()
        for op, expect in (("union", 8.0), ("difference", 8.0 - vs), ("intersect", vs)):
            v, f = MD.csg(a.verts, a.faces, b.verts, b.faces, op)
            self.assertAlmostEqual(M.EditMesh(v, f).signed_volume(), expect, places=4, msg=op)

    def test_boolean_overlapping_boxes(self):
        a, b = M.box((2, 2, 2)), M.box((2, 2, 2))
        b.verts = b.verts + [1.0, 0, 0]
        for op, expect in (("union", 12.0), ("difference", 4.0), ("intersect", 4.0)):
            v, f = MD.csg(a.verts, a.faces, b.verts, b.faces, op)
            self.assertAlmostEqual(M.EditMesh(v, f).signed_volume(), expect, msg=op)

    def test_boolean_modifier_uses_the_operand_pose(self):
        sc = Scene()
        base = sc.new_object("cube", position=(0, 0, 0))
        base.params["size"] = [2.0, 2.0, 2.0]
        tool = sc.new_object("cube", position=(1.0, 0, 0))
        tool.params["size"] = [2.0, 2.0, 2.0]
        m = MD.new_modifier("boolean")
        m["operation"], m["operand"] = "intersect", tool.id
        base.modifiers.append(m)
        r = MD.evaluate(sc, base)
        self.assertAlmostEqual(M.EditMesh(r.verts, r.faces).signed_volume(), 4.0)
        tool.position = np.array([5.0, 0, 0])               # moving the operand away empties the intersection
        r = MD.evaluate(sc, base)
        self.assertAlmostEqual(abs(M.EditMesh(r.verts, r.faces).signed_volume()), 0.0, places=6)

    def test_boolean_without_operand_is_a_note_not_a_crash(self):
        sc, o = self.scene_obj("cube")
        o.modifiers.append(MD.new_modifier("boolean"))
        r = MD.evaluate(sc, o)
        self.assertTrue(r.notes)
        self.assertEqual(len(r.verts), 8)

    def test_boolean_self_and_cycle_do_not_recurse_forever(self):
        sc = Scene()
        a, b = sc.new_object("cube"), sc.new_object("cube")
        ma, mb = MD.new_modifier("boolean"), MD.new_modifier("boolean")
        ma["operand"], mb["operand"] = b.id, a.id
        a.modifiers.append(ma)
        b.modifiers.append(mb)
        MD.evaluate(sc, a)                                  # must terminate
        ma["operand"] = a.id
        self.assertTrue(MD.evaluate(sc, a).notes)

    def test_disabled_modifier_is_ignored(self):
        sc, o = self.scene_obj("cube")
        m = MD.new_modifier("array")
        m["enabled"] = False
        o.modifiers.append(m)
        self.assertFalse(MD.uses_mesh(o))
        m["enabled"] = True
        self.assertTrue(MD.uses_mesh(o))

    def test_signature_changes_with_edits(self):
        sc, o = self.scene_obj()
        s0 = MD.signature(sc, o)
        o.mesh.verts[0] += 0.1
        o.mesh.touch()
        self.assertNotEqual(s0, MD.signature(sc, o))
        s1 = MD.signature(sc, o)
        o.modifiers.append(MD.new_modifier("mirror"))
        self.assertNotEqual(s1, MD.signature(sc, o))

    def test_apply_all_bakes_into_a_mesh(self):
        sc, o = self.scene_obj("cube")
        m = MD.new_modifier("array")
        m["count"] = 3
        o.modifiers.append(m)
        MD.apply_all(sc, o)
        self.assertEqual(o.kind, "mesh")
        self.assertEqual(o.modifiers, [])
        self.assertEqual(len(o.mesh.verts), 24)

    def test_hidden_operands(self):
        sc = Scene()
        a, b = sc.new_object("cube"), sc.new_object("sphere")
        m = MD.new_modifier("boolean")
        m["operand"] = b.id
        a.modifiers.append(m)
        self.assertEqual(MD.hidden_operands(sc), {b.id})
        m["hide_operand"] = False
        self.assertEqual(MD.hidden_operands(sc), set())


class TestSceneMeshes(unittest.TestCase):
    def test_save_load_and_duplicate_keep_mesh_and_modifiers(self):
        sc = Scene()
        o = sc.new_object("mesh")
        o.mesh.verts[0] = [-1, -1, -1]
        o.modifiers.append(MD.new_modifier("array"))
        d = json.loads(json.dumps(sc.to_dict()))
        sc2 = Scene()
        sc2.load_dict(d)
        o2 = next(sc2.all_objects())
        self.assertEqual(o2.kind, "mesh")
        self.assertTrue(np.allclose(o2.mesh.verts, o.mesh.verts, atol=1e-6))
        self.assertEqual(o2.modifiers, o.modifiers)
        dup = sc2.duplicate(o2)
        self.assertIsNot(dup.mesh, o2.mesh)
        dup.mesh.verts[0] += 1
        self.assertFalse(np.allclose(dup.mesh.verts, o2.mesh.verts))
        self.assertEqual(dup.modifiers, o2.modifiers)
        self.assertIsNot(dup.modifiers[0], o2.modifiers[0])

    def test_old_files_without_meshes_still_load(self):
        sc = Scene()
        sc.new_object("sphere")
        d = sc.to_dict()
        for ob in d["objects"]:
            self.assertNotIn("mesh", ob)
            self.assertNotIn("modifiers", ob)
        Scene().load_dict(d)

    def test_mesh_kind_without_mesh_data_gets_a_box(self):
        d = {"objects": [{"name": "m", "kind": "mesh", "id": 1}]}
        sc = Scene()
        sc.load_dict(d)
        self.assertEqual(len(next(sc.all_objects()).mesh.verts), 8)


class TestPhysicsAndPicking(unittest.TestCase):
    def test_mesh_falls_and_rests_on_the_ground(self):
        sc = Scene()
        o = sc.new_object("mesh", position=(0, 0, 3.0))
        o.rigid_body, o.body_type = True, "active"
        w = PhysicsWorld(sc)
        for _ in range(240):
            w.step(1 / 60, 8, 10)
        z = sc.world(o)[0][2]
        self.assertTrue(0.2 < z < 0.8, z)

    def test_modified_primitive_uses_mesh_collision(self):
        sc = Scene()
        o = sc.new_object("cube", position=(0, 0, 2.0))
        m = MD.new_modifier("array")
        m["count"] = 2
        o.modifiers.append(m)
        o.rigid_body = True
        w = PhysicsWorld(sc)
        self.assertGreater(len(w.bodies[0].sph_c), 0)
        for _ in range(30):
            w.step(1 / 60, 8, 10)

    def test_proxy_spheres_fill_a_box_and_handle_thin_meshes(self):
        sc = Scene()
        o = sc.new_object("mesh")
        prox = meshgeom.proxy_spheres(sc, o, (1.0, 1.0, 1.0))
        self.assertGreater(len(prox), 4)
        cs = np.array([c for c, _ in prox])
        self.assertTrue(np.all(np.abs(cs) <= 0.5 + 1e-9))
        thin = sc.new_object("mesh")
        thin.mesh = M.plane(2, 2)                         # not closed: falls back to vertex spheres
        self.assertGreater(len(meshgeom.proxy_spheres(sc, thin, (1, 1, 1))), 0)

    def test_pick_a_mesh_and_a_modified_primitive(self):
        sc = Scene()
        o = sc.new_object("mesh", position=(0, 0, 0))
        p = sc.new_object("sphere", position=(5, 0, 0))
        p.modifiers.append(MD.new_modifier("mirror"))
        self.assertIs(pick(sc, np.array([0.0, 0, 5]), np.array([0, 0, -1.0])), o)
        self.assertIs(pick(sc, np.array([5.0, 0, 5]), np.array([0, 0, -1.0])), p)
        self.assertIsNone(pick(sc, np.array([20.0, 0, 5]), np.array([0, 0, -1.0])))


class TestModes(unittest.TestCase):
    def setUp(self):
        self.s = Session()

    def test_starts_in_simulation_mode(self):
        self.assertEqual(self.s.mode, "simulate")
        self.assertTrue(self.s.can_play)
        self.assertFalse(self.s.can_edit)

    def test_edit_mode_stops_the_simulation_and_disables_play(self):
        s = self.s
        o = s.add("sphere")
        o.rigid_body = True
        s.play()
        for _ in range(10):
            s.update(1 / 60)
        self.assertTrue(s.running)
        s.set_mode("edit")
        self.assertFalse(s.running)
        self.assertIsNone(s.world)
        self.assertIsNone(o.sim_pos)
        self.assertFalse(s.play())
        s.step_once()
        s.toggle()
        self.assertIsNone(s.world)
        self.assertFalse(s.running)

    def test_back_to_simulation_re_enables_play_and_drops_component_state(self):
        s = self.s
        s.set_mode("edit")
        s.add("cube")
        self.assertTrue(s.set_select_mode("face"))
        s.set_mode("simulate")
        self.assertEqual(s.select_mode, "object")
        self.assertEqual(len(s.comp), 0)
        self.assertTrue(s.play())
        self.assertTrue(s.running)

    def test_editing_commands_refuse_in_simulation_mode(self):
        s = self.s
        o = s.add("cube")
        before = o.mesh, o.kind
        self.assertFalse(s.convert_to_mesh(o))
        self.assertFalse(s.set_select_mode("vertex"))
        self.assertIsNone(s.add_modifier("array"))
        self.assertFalse(s.numeric_move([1, 0, 0]))
        self.assertFalse(s.extrude_selected())
        self.assertEqual((o.mesh, o.kind), before)
        self.assertEqual(o.modifiers, [])

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            self.s.set_mode("paint")
        with self.assertRaises(ValueError):
            self.s.set_tool("lasso")


class TestEditSession(unittest.TestCase):
    def setUp(self):
        self.s = Session()
        self.s.set_mode("edit")
        self.o = self.s.add("cube")
        self.s.commit_history()                          # the cube is the starting point of each test

    def test_component_mode_converts_a_primitive(self):
        s = self.s
        self.assertEqual(self.o.kind, "cube")
        self.assertTrue(s.set_select_mode("vertex"))
        self.assertEqual(self.o.kind, "mesh")
        self.assertEqual(len(self.o.mesh.verts), 8)
        s.commit_history()
        self.assertEqual(s.undo_label(), "Convert to mesh")
        s.undo()
        self.assertEqual(s.scene.get(self.o.id).kind, "cube")

    def test_component_mode_needs_a_shape(self):
        s = self.s
        g = s.add("group")
        s.select(g)
        self.assertFalse(s.set_select_mode("face"))
        self.assertEqual(s.select_mode, "object")

    def test_selection_follows_the_primary_object(self):
        s = self.s
        s.set_select_mode("face")
        s.comp.items = {0, 1}
        other = s.add("sphere")
        s.select(other)
        s.refresh_components()
        self.assertEqual(s.select_mode, "object")       # a primitive has no components until converted
        self.assertEqual(len(s.comp), 0)

    def test_move_vertices_numerically_and_undo(self):
        s = self.s
        s.set_select_mode("vertex")
        s.comp.items = {0}
        s.commit_history()
        z0 = self.o.mesh.verts[0].copy()
        s.numeric_move([0, 0, 2.0])
        self.assertAlmostEqual(self.o.mesh.verts[0][2], z0[2] + 2.0)
        s.commit_history()
        s.undo()
        self.assertTrue(np.allclose(s.scene.get(self.o.id).mesh.verts[0], z0))

    def test_numeric_transforms_respect_object_scale_and_rotation(self):
        s = self.s
        self.o.scale = np.array([2.0, 2.0, 2.0])
        self.o.rotation = np.array([0.0, 0.0, 90.0])
        s.set_select_mode("vertex")
        s.comp.items = {0}
        w0 = s.mesh_xform(self.o).to_world(self.o.mesh.verts[[0]])[0]
        s.numeric_move([1.0, 0, 0])                      # one WORLD metre along X
        w1 = s.mesh_xform(self.o).to_world(self.o.mesh.verts[[0]])[0]
        self.assertTrue(np.allclose(w1 - w0, [1, 0, 0]))

    def test_rotate_and_scale_components_about_their_centre(self):
        s = self.s
        s.set_select_mode("face")
        s.comp.items = {0}
        c0 = s.comp_centroid()
        s.numeric_rotate(2, 90.0)
        self.assertTrue(np.allclose(s.comp_centroid(), c0))
        s.numeric_scale(2.0)
        self.assertTrue(np.allclose(s.comp_centroid(), c0))
        xs = self.o.mesh.verts[self.o.mesh.faces[0]]
        self.assertAlmostEqual(np.ptp(xs[:, 0]), 2.0)

    def test_object_numeric_transforms(self):
        s = self.s
        p0 = np.array(self.o.position)
        s.numeric_move([1, 2, 3])
        self.assertTrue(np.allclose(self.o.position, p0 + [1, 2, 3]))
        s.numeric_scale(2.0)
        self.assertTrue(np.allclose(self.o.scale, 2.0))
        s.numeric_rotate(2, 45.0)
        self.assertAlmostEqual(self.o.rotation[2], 45.0, places=3)

    def test_extrude_and_delete_through_the_session(self):
        s = self.s
        s.set_select_mode("face")
        s.comp.items = {0}
        self.assertTrue(s.extrude_selected(0.5))
        self.assertEqual(len(self.o.mesh.faces), 10)
        self.assertAlmostEqual(self.o.mesh.signed_volume(), 1.5)
        self.assertTrue(s.delete_components())
        self.assertEqual(len(s.comp), 0)
        s.set_select_mode("vertex")
        s.comp.items = {0}
        self.assertFalse(s.extrude_selected())            # vertices cannot be extruded

    def test_select_all_none_invert_for_objects_and_components(self):
        s = self.s
        s.add("sphere")
        s.select_all()
        self.assertEqual(len(s.selection), 2)
        s.select_invert()
        self.assertEqual(len(s.selection), 0)
        s.select(self.o)
        s.set_select_mode("vertex")
        s.select_all()
        self.assertEqual(len(s.comp), 8)
        s.select_none()
        self.assertEqual(len(s.comp), 0)

    def test_modifier_lifecycle_with_undo(self):
        s = self.s
        m = s.add_modifier("array")
        self.assertIsNotNone(m)
        s.add_modifier("mirror")
        s.commit_history()
        self.assertEqual([x["type"] for x in self.o.modifiers], ["array", "mirror"])
        self.assertTrue(s.move_modifier(1, -1))
        self.assertEqual([x["type"] for x in self.o.modifiers], ["mirror", "array"])
        self.assertTrue(s.remove_modifier(0))
        self.assertEqual([x["type"] for x in self.o.modifiers], ["array"])
        s.commit_history()
        s.undo()
        self.assertEqual(len(s.scene.get(self.o.id).modifiers), 2)
        s.undo()
        self.assertEqual(s.scene.get(self.o.id).modifiers, [])

    def test_boolean_modifier_picks_the_other_selected_shape(self):
        s = self.s
        tool = s.add("sphere")
        s.selection = [tool, self.o]
        m = s.add_modifier("boolean", self.o)
        self.assertEqual(m["operand"], tool.id)

    def test_apply_modifiers(self):
        s = self.s
        s.add_modifier("array")
        self.assertTrue(s.apply_modifiers())
        self.assertEqual(self.o.kind, "mesh")
        self.assertEqual(self.o.modifiers, [])
        self.assertEqual(len(self.o.mesh.verts), 24)

    def test_edited_mesh_survives_save_and_load(self):
        s = self.s
        s.set_select_mode("face")
        s.comp.items = {0}
        s.extrude_selected(0.5)
        s.add_modifier("mirror")
        import tempfile
        path = os.path.join(tempfile.mkdtemp(), "m.physim.json")
        s.save(path)
        s2 = Session()
        s2.load(path)
        o2 = next(s2.scene.all_objects())
        self.assertEqual(o2.kind, "mesh")
        self.assertEqual(len(o2.mesh.faces), 10)
        self.assertEqual(len(o2.modifiers), 1)

    def test_simulating_an_edited_mesh(self):
        s = self.s
        self.o.rigid_body = True
        self.o.position = np.array([0.0, 0.0, 3.0])
        s.set_select_mode("face")
        s.comp.items = {0}
        s.extrude_selected(0.5)
        s.set_mode("simulate")
        s.play()
        for _ in range(120):
            s.update(1 / 60)
        self.assertLess(s.scene.world(self.o)[0][2], 3.0)


if __name__ == "__main__":
    unittest.main()
