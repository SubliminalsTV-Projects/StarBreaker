"""A GlassPBR material renders GlassPBR's blend: the background times ``glassOpacity``.

Builds the Strata visor's ``glass_m`` (Diffuse white, Specular 0.0452, Shininess 245, %NORMAL_MAP
%THIN_FILM %USE_TINT_PALETTE, ThinFilmThickness 0.2, ThinFilmStrength 1.5, GlassTintStrength 1) through
the add-on's real ``PackageImporter``, from a package written on the fly: a flat normal map, a mirror gloss
map, a constant thin-film gradient and a palette whose Glass colour is the visor's (0.078, 0.337, 0).

Cycles renders it over a white emitter, under a black world, so nothing is reflected toward the camera and a
pixel is the emitter seen through the glass, ``(1 - fresnel) * exp(-(1 / t - 1) * 0.1 * path)``:

- head on, the path is 1 and fresnel is the thin-film-scaled F0;
- at 60 degrees, the path is ``1 / cos(theta_t)`` (Snell at the F0's IOR) and fresnel adds ``(1 - F0) * 0.5^5``;
- a back face is culled: the emitter shows untinted.

The tint comes from the palette (the material's own Diffuse is white). Runs in headless Blender (skipped when
Blender is not installed).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(os.environ.get("BLENDER_BIN", r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"))

F0 = 0.04518621
GLASS = (0.078187428, 0.33716366, 0.0)
THIN_FILM_BYTE = 128

SCRIPT = textwrap.dedent(
    """
    import bpy, json, math, sys, traceback
    from pathlib import Path
    sys.path.insert(0, {addon!r})
    import starbreaker_addon
    starbreaker_addon.register()
    from starbreaker_addon.manifest import MaterialSidecar, PackageBundle, PaletteRecord
    from starbreaker_addon.runtime.importer import PackageImporter

    root = Path({tmp!r})
    package_dir = root / "Packages" / "glass test"
    package_dir.mkdir(parents=True)

    def png(relative, value, *, non_color):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        image = bpy.data.images.new(path.stem, 4, 4)
        image.pixels = list(value) * 16
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
        bpy.data.images.remove(image)
        return relative

    normal = png("Data/textures/visor_ddna_TEX0.png", (0.5, 0.5, 1.0, 1.0), non_color=True)
    gloss = png("Data/textures/visor_ddna_roughness_TEX0.png", (0.0, 0.0, 0.0, 1.0), non_color=True)
    film = {film_byte} / 255.0
    png("Engine/EngineAssets/Textures/thinfilm.png", (film, film, film, 1.0), non_color=False)

    (package_dir / "scene.json").write_text(json.dumps({{"version": 1, "package_rule": {{"package_dir": "Packages/glass test"}},
        "root_entity": {{"entity_name": "glass_test"}}, "children": []}}))
    (package_dir / "palettes.json").write_text(json.dumps({{"version": 1, "palettes": {{}}}}))
    (package_dir / "liveries.json").write_text(json.dumps({{"version": 1, "liveries": {{}}}}))

    attributes = [("Name", "glass_m"), ("Shader", "GlassPBR"), ("Diffuse", "1,1,1"),
                  ("Specular", "{f0},{f0},{f0}"), ("Shininess", "245")]
    submaterial = {{
        "index": 0, "submaterial_name": "glass_m", "shader": "GlassPBR", "shader_family": "GlassPBR",
        "decoded_feature_flags": {{"tokens": ["NORMAL_MAP", "THIN_FILM", "DEPTH_PASS", "USE_TINT_PALETTE"]}},
        "authored_attributes": [{{"name": k, "value": v}} for k, v in attributes],
        "public_params": {{"ThinFilmThickness": 0.2, "ThinFilmStrength": 1.5, "GlassTintStrength": 1, "Thickness": 0.014}},
        "alpha_config": {{"two_sided": False}},
        "direct_textures": [{{"role": "normal_gloss", "export_path": normal, "texture_identity": "ddna_normal",
                             "export_kind": "source"}}],
        "derived_textures": [{{"role": "roughness", "export_path": gloss, "derived_from_texture_identity": "ddna_normal",
                              "derived_from_semantic": "smoothness", "value_transform": "sqrt_one_minus",
                              "export_kind": "derived_ddna_alpha"}}],
        "texture_slots": [],
    }}
    sidecar_path = root / "Data" / "m_glass_test.materials.json"
    sidecar_path.write_text(json.dumps({{"version": 1, "submaterials": [submaterial]}}))
    palette = PaletteRecord.from_value({{"id": "palette/test", "primary": [1, 1, 1], "secondary": [1, 1, 1],
                                        "tertiary": [1, 1, 1], "glass": list({glass!r})}})

    result = {{}}
    try:
        importer = PackageImporter(bpy.context, PackageBundle.load(package_dir / "scene.json"))
        sidecar = MaterialSidecar.from_file(sidecar_path)
        material = importer.material_for_submaterial("Data/m_glass_test.materials.json", sidecar, sidecar.submaterials[0], palette)
        result["top_level"] = sorted({{n.bl_idname for n in material.node_tree.nodes}})
        group = next(n for n in material.node_tree.nodes if n.label == "StarBreaker GlassPBR")
        result["instance"] = [group.inputs[name].default_value for name in ("Instance Wear", "Instance Dirt")]

        scene = bpy.context.scene
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj)
        bpy.ops.mesh.primitive_plane_add(size=4.0)
        glass = bpy.context.object
        glass.data.materials.append(material)
        bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 0.0, -3.0))
        emitter = bpy.data.materials.new("emitter")
        emitter.use_nodes = True
        nodes = emitter.node_tree.nodes
        nodes.remove(nodes["Principled BSDF"])
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Strength"].default_value = 1.0
        emitter.node_tree.links.new(emission.outputs[0], nodes["Material Output"].inputs[0])
        bpy.context.object.data.materials.append(emitter)
        bpy.context.object.visible_glossy = False  # the tilted glass would mirror it
        world = bpy.data.worlds.new("black")
        world.use_nodes = True
        world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
        scene.world = world

        camera = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        scene.collection.objects.link(camera)
        camera.data.type = "ORTHO"
        camera.data.ortho_scale = 0.5
        camera.location = (0.0, 0.0, 5.0)
        scene.camera = camera
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 512  # Cycles passes transparency stochastically: average many paths
        scene.cycles.use_denoising = False
        scene.render.resolution_x = scene.render.resolution_y = 16
        scene.render.resolution_percentage = 100
        scene.view_settings.view_transform = "Standard"
        scene.render.image_settings.file_format = "OPEN_EXR"
        out = root / "render.exr"
        scene.render.filepath = str(out)

        def centre():
            # every pixel sees the glass at the same angle: the frame's mean
            bpy.ops.render.render(write_still=True)
            image = bpy.data.images.load(str(out), check_existing=False)
            pixels = list(image.pixels)
            bpy.data.images.remove(image)
            count = len(pixels) // 4
            return [sum(pixels[c::4]) / count for c in range(3)]

        result["head_on"] = centre()
        glass.rotation_euler = (math.radians(60.0), 0.0, 0.0)
        result["oblique"] = centre()
        glass.rotation_euler = (math.pi, 0.0, 0.0)
        result["back_face"] = centre()
    except Exception:
        result["error"] = traceback.format_exc()
    print("SB_RESULT", json.dumps(result))
    """
)


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _expected(cos_view: float) -> list[float]:
    """GlassShared's glassOpacity for the test's glass, viewed at ``cos_view`` to the vertex normal."""
    film = _srgb_to_linear(THIN_FILM_BYTE / 255.0)
    reflectance = min(1.0, F0 * ((film - 0.25) * 1.5 * 3 + 1))
    fresnel = reflectance + (1 - reflectance) * (1 - cos_view) ** 5
    root = math.sqrt(F0)
    ior = (1 + root) / (1 - root)
    sin_t = math.sqrt(1 - cos_view * cos_view) / ior
    path = 1 / math.sqrt(1 - sin_t * sin_t)
    return [(1 - fresnel) * math.exp(-(1 / max(t, 0.01) - 1) * 0.1 * path) for t in GLASS]


@unittest.skipUnless(BLENDER.exists(), "needs Blender 5.1 (BLENDER_BIN or the default install)")
class GlassPbrMaterialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "glass.py"
            script.write_text(
                SCRIPT.format(addon=str(ADDON_ROOT), tmp=str(Path(tmp) / "pkg"), f0=F0, glass=GLASS,
                              film_byte=THIN_FILM_BYTE),
                encoding="utf-8",
            )
            run = subprocess.run(
                [str(BLENDER), "-b", "--factory-startup", "--python", str(script)],
                capture_output=True, text=True, timeout=600,
            )
        line = next((l for l in run.stdout.splitlines() if l.startswith("SB_RESULT")), None)
        if line is None:
            raise AssertionError(run.stdout[-2000:] + run.stderr[-2000:])
        cls.result = json.loads(line[len("SB_RESULT"):])

    def assert_pixel(self, actual: list[float], expected: list[float]) -> None:
        for channel, (a, e) in enumerate(zip(actual, expected)):
            self.assertAlmostEqual(a, e, delta=0.01, msg=f"channel {channel}: {actual} vs {expected}")

    def test_it_runs(self) -> None:
        self.assertNotIn("error", self.result, self.result.get("error"))

    def test_the_top_level_holds_only_images_groups_and_mapping(self) -> None:
        # plus the palette group's Decal UV feed, which every palette consumer gets
        allowed = {"ShaderNodeOutputMaterial", "ShaderNodeTexImage", "ShaderNodeGroup", "ShaderNodeMapping",
                   "ShaderNodeTexCoord", "ShaderNodeUVMap", "ShaderNodeAttribute"}  # the vertex colour (wear mask)
        self.assertLessEqual(set(self.result["top_level"]), allowed)

    def test_head_on_the_background_is_tinted_by_the_palette_glass(self) -> None:
        self.assert_pixel(self.result["head_on"], _expected(1.0))

    def test_at_an_angle_the_path_and_fresnel_grow(self) -> None:
        self.assert_pixel(self.result["oblique"], _expected(0.5))

    def test_the_item_is_pristine_unless_told_otherwise(self) -> None:
        self.assertEqual(self.result["instance"], [0.0, 0.0])

    def test_a_back_face_is_culled(self) -> None:
        self.assert_pixel(self.result["back_face"], [1.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
