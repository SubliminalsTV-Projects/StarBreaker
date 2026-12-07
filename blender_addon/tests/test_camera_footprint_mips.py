"""Renders size tiled gloss mips from the scene camera (runtime/camera_footprint.py).

A 2 x 2 m plane, UV0 over 0..1 once, its gloss tiled 8 times from a 64-texel authored chain
(``..._ddna_roughness_TEX0..4.png``, 64 to 4 texels). Under an orthographic camera 2 m wide at
256 x 256 the plane fills the frame: 256 screen pixels per UV unit, footprint 8 x 64 / 256 = 2, so
mip 1. At 8 m wide it covers 64 pixels: footprint 8, mip 3.

Runs in headless Blender (skipped when Blender is not installed).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(os.environ.get("BLENDER_BIN", r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"))

SCRIPT = textwrap.dedent(
    """
    import bpy, json, math, sys, traceback
    from pathlib import Path
    sys.path.insert(0, {addon!r})
    import starbreaker_addon
    starbreaker_addon.register()
    from starbreaker_addon.runtime.camera_footprint import material_screen_density, update_camera_footprint_mips
    from starbreaker_addon.runtime.constants import SCENE_FOOTPRINT_MIPS_PROP

    result = {{}}
    try:
        textures = Path({tmp!r})
        textures.mkdir(parents=True)
        for level in range(5):
            size = 64 >> level
            image = bpy.data.images.new(f"weave{{level}}", size, size)
            image.filepath_raw = str(textures / f"weave_ddna_roughness_TEX{{level}}.png")
            image.file_format = "PNG"
            image.save()
            bpy.data.images.remove(image)

        scene = bpy.context.scene
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj)
        bpy.ops.mesh.primitive_plane_add(size=2.0)
        plane = bpy.context.object
        material = bpy.data.materials.new("weave_m")
        material.use_nodes = True
        nodes, links = material.node_tree.nodes, material.node_tree.links
        coords, mapping = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (8.0, 8.0, 8.0)
        gloss = nodes.new("ShaderNodeTexImage")
        gloss.image = bpy.data.images.load(str(textures / "weave_ddna_roughness_TEX0.png"))
        links.new(coords.outputs["UV"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], gloss.inputs["Vector"])
        links.new(gloss.outputs["Color"], nodes["Principled BSDF"].inputs["Roughness"])
        plane.data.materials.append(material)

        camera = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        scene.collection.objects.link(camera)
        camera.data.type = "ORTHO"
        camera.data.ortho_scale = 2.0
        camera.location = (0.0, 0.0, 5.0)
        scene.camera = camera
        scene.render.resolution_x = scene.render.resolution_y = 256
        scene.render.resolution_percentage = 100
        depsgraph = bpy.context.evaluated_depsgraph_get()

        def level():
            return int(Path(gloss.image.filepath).stem.rsplit("TEX", 1)[1])

        result["default_on"] = bool(getattr(scene, SCENE_FOOTPRINT_MIPS_PROP))
        result["density"] = material_screen_density(scene, depsgraph, camera).get("weave_m")
        update_camera_footprint_mips(scene, depsgraph)
        result["near"] = level()
        result["same_framing"] = update_camera_footprint_mips(scene, depsgraph)
        camera.data.ortho_scale = 8.0
        depsgraph.update()
        update_camera_footprint_mips(scene, depsgraph)
        result["far"] = level()
        setattr(scene, SCENE_FOOTPRINT_MIPS_PROP, False)
        result["off"] = level()
        setattr(scene, SCENE_FOOTPRINT_MIPS_PROP, True)
        camera.data.ortho_scale = 2.0
        scene.render.engine = "BLENDER_WORKBENCH"
        bpy.ops.render.render()
        result["render"] = level()
        plane.rotation_euler = (math.pi, 0.0, 0.0)
        depsgraph.update()
        result["back_facing"] = material_screen_density(scene, depsgraph, camera).get("weave_m")
    except Exception:
        result["error"] = traceback.format_exc()
    print("SB_RESULT", json.dumps(result))
    """
)


@unittest.skipUnless(BLENDER.exists(), "needs Blender 5.1 (BLENDER_BIN or the default install)")
class CameraFootprintMipsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "footprint.py"
            script.write_text(SCRIPT.format(addon=str(ADDON_ROOT), tmp=str(Path(tmp) / "textures")), encoding="utf-8")
            run = subprocess.run(
                [str(BLENDER), "-b", "--factory-startup", "--python", str(script)],
                capture_output=True, text=True, timeout=300,
            )
        line = next((l for l in run.stdout.splitlines() if l.startswith("SB_RESULT")), None)
        if line is None:
            raise AssertionError(run.stdout[-2000:] + run.stderr[-2000:])
        cls.result = json.loads(line[len("SB_RESULT"):])

    def test_it_runs(self) -> None:
        self.assertNotIn("error", self.result, self.result.get("error"))

    def test_the_option_defaults_on(self) -> None:
        self.assertTrue(self.result["default_on"])

    def test_density_is_screen_pixels_per_uv_unit(self) -> None:
        self.assertAlmostEqual(self.result["density"], 256.0, delta=1.0)

    def test_the_camera_footprint_picks_the_mip(self) -> None:
        self.assertEqual(self.result["near"], 1)
        self.assertEqual(self.result["far"], 3)

    def test_an_unchanged_framing_does_nothing(self) -> None:
        self.assertIsNone(self.result["same_framing"])

    def test_turning_it_off_returns_to_mip_0(self) -> None:
        self.assertEqual(self.result["off"], 0)

    def test_a_background_render_sizes_the_mips(self) -> None:
        self.assertEqual(self.result["render"], 1)

    def test_faces_turned_away_are_not_measured(self) -> None:
        self.assertIsNone(self.result["back_facing"])


if __name__ == "__main__":
    unittest.main()
