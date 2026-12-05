"""DDNA smoothness and derived roughness textures reach Blender as the engine's roughness.

ShadeLib GlossToRoughness gives the GGX alpha as (1 - gloss)^2 and Blender's alpha is
roughness^2, so Blender roughness is 1 - gloss. The exported `_ddna_roughness` textures
store sqrt(1 - gloss), so reading one gives back its square.

Runs the add-on's real groups in headless Blender (skipped when Blender is not installed)
and compares tiny Cycles renders with plain emissions of the expected values.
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

SMOOTHNESS_CASES = [0.0, 0.3, 0.66, 1.0]
STORED_ROUGHNESS_CASES = [0.2, 0.5, 0.9]
# (roughness source, palette gloss): paletteLib ApplyPaletteParams multiplies the smoothness by the palette gloss
PALETTE_CASES = [(0.4, 0.5), (0.34, 0.74), (0.8, 1.0), (0.0, 0.2)]

SCRIPT = textwrap.dedent(
    """
    import bpy, json, sys
    sys.path.insert(0, {addon!r})
    from starbreaker_addon.runtime.importer import PackageImporter
    bpy.ops.wm.read_factory_settings(use_empty=True)
    importer = object.__new__(PackageImporter)
    importer.package_root = None
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.render.resolution_x = scene.render.resolution_y = 4
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "OPEN_EXR"
    bpy.ops.mesh.primitive_plane_add(size=2)
    plane = bpy.context.object
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.location = (0, 0, 3)
    scene.camera = cam
    def render():
        path = bpy.app.tempdir + "rough.exr"
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(path)
        value = img.pixels[0]
        bpy.data.images.remove(img)
        return value
    def emit(build):
        mat = bpy.data.materials.new("m")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        e = nt.nodes.new("ShaderNodeEmission")
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(e.outputs[0], o.inputs[0])
        socket = build(nt)
        if isinstance(socket, float):
            e.inputs["Color"].default_value = (socket, socket, socket, 1.0)
        else:
            nt.links.new(socket, e.inputs["Color"])
        plane.data.materials.clear()
        plane.data.materials.append(mat)
        return render()
    group = importer._ensure_runtime_ddna_roughness_group()
    ddna = []
    for s in {smoothness_cases!r}:
        def build(nt):
            g = nt.nodes.new("ShaderNodeGroup")
            g.node_tree = group
            g.inputs["Smoothness"].default_value = s
            return g.outputs["Roughness"]
        ddna.append([emit(build), emit(lambda nt: 1.0 - s)])
    stored = []
    for r in {stored_cases!r}:
        img = bpy.data.images.new("stored", 4, 4, float_buffer=True)
        img.colorspace_settings.name = "Non-Color"
        img.pixels = [r, r, r, 1.0] * 16
        path = bpy.app.tempdir + "stored_%d.exr" % int(r * 100)
        img.filepath_raw = path
        img.file_format = "OPEN_EXR"
        img.save()
        importer._image_node = lambda nodes, image_path, x, y, is_color, _p=path: _load(nodes, _p)
        def _load(nodes, p):
            node = nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.load(p, check_existing=True)
            node.image.colorspace_settings.name = "Non-Color"
            return node
        green = emit(lambda nt: importer._metallic_roughness_green_socket(nt.nodes, path, x=0, y=0))
        stored.append([green, emit(lambda nt: r * r)])
    surface = importer._ensure_runtime_layer_surface_group()
    palette = []
    for rough, gloss in {palette_cases!r}:
        def build(nt):
            g = nt.nodes.new("ShaderNodeGroup")
            g.node_tree = surface
            g.inputs["Roughness Source"].default_value = rough
            g.inputs["Palette Glossiness"].default_value = gloss
            g.inputs["Detail Gloss Strength"].default_value = 0.0
            return g.outputs["Roughness"]
        palette.append([emit(build), emit(lambda nt: 1.0 - (1.0 - rough) * gloss)])
    print("SB_RESULT", json.dumps({{"ddna": ddna, "stored": stored, "palette": palette}}))
    """
)


@unittest.skipUnless(BLENDER.exists(), "needs Blender 5.1 (BLENDER_BIN or the default install)")
class EngineRoughnessTests(unittest.TestCase):
    result: dict

    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "rough.py"
            script.write_text(
                SCRIPT.format(
                    addon=str(ADDON_ROOT), smoothness_cases=SMOOTHNESS_CASES, stored_cases=STORED_ROUGHNESS_CASES,
                    palette_cases=PALETTE_CASES,
                ),
                encoding="utf-8",
            )
            run = subprocess.run(
                [str(BLENDER), "-b", "--factory-startup", "--python", str(script)],
                capture_output=True, text=True, timeout=300,
            )
        line = next((l for l in run.stdout.splitlines() if l.startswith("SB_RESULT")), None)
        if line is None:
            raise AssertionError(run.stdout[-2000:] + run.stderr[-2000:])
        cls.result = json.loads(line[len("SB_RESULT"):])

    def test_ddna_smoothness_maps_to_one_minus_gloss(self) -> None:
        for s, (value, expected) in zip(SMOOTHNESS_CASES, self.result["ddna"]):
            self.assertAlmostEqual(value, expected, places=3, msg=f"smoothness={s}")

    def test_stored_roughness_texture_decodes_to_its_square(self) -> None:
        for r, (value, expected) in zip(STORED_ROUGHNESS_CASES, self.result["stored"]):
            self.assertAlmostEqual(value, expected, places=3, msg=f"stored={r}")

    def test_palette_gloss_multiplies_smoothness(self) -> None:
        for case, (value, expected) in zip(PALETTE_CASES, self.result["palette"]):
            self.assertAlmostEqual(value, expected, places=3, msg=f"case={case}")


if __name__ == "__main__":
    unittest.main()
