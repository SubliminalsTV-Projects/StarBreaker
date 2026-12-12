"""A UIMesh material renders the 4.10.3 UIMesh shader: an alpha-over of a glow color (``uimesh``).

Builds one UIMesh material through the add-on's real ``PackageImporter``, from a package written on the fly:
TexSlot1 is a flat color at TexMod tiling 12 x 10, as the Odyssey skull helmet's visor layer has it.

Cycles renders it over a white emitter, under a black world, so a pixel is ``1 - a + rgb * a``:

- head on, ``b`` is 0: ``a = InnerAlpha * Opacity * base.a`` and ``rgb = Diffuse * base * Glow``;
- at 60 degrees, ``1 - |N.V|`` is 0.5 and ``b = 0.5 ^ (1 / Gradient)``;
- a back face is culled: the emitter shows as it is.

Runs in headless Blender (skipped when Blender is not installed).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(os.environ.get("BLENDER_BIN", r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"))

DIFFUSE = (1.0, 0.5, 0.25)
OUTER_COLOR = (0.2, 0.4, 0.6)
OPACITY, GLOW, INNER_ALPHA, OUTER_ALPHA, GRADIENT = 0.5, 0.8, 0.6, 0.9, 0.5
BASE_BYTE = 200
TILE = (12.0, 10.0)

SCRIPT = textwrap.dedent(
    """
    import bpy, json, math, sys, traceback
    from pathlib import Path
    sys.path.insert(0, {addon!r})
    import starbreaker_addon
    starbreaker_addon.register()
    from starbreaker_addon.manifest import MaterialSidecar, PackageBundle
    from starbreaker_addon.runtime.importer import PackageImporter

    root = Path({tmp!r})
    package_dir = root / "Packages" / "uimesh test"
    package_dir.mkdir(parents=True)

    base = "Data/textures/visor_noise_TEX0.png"
    path = root / base
    path.parent.mkdir(parents=True, exist_ok=True)
    image = bpy.data.images.new(path.stem, 4, 4)
    value = {base_byte} / 255.0
    image.pixels = [value, value, value, 1.0] * 16
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)

    (package_dir / "scene.json").write_text(json.dumps({{"version": 1, "package_rule": {{"package_dir": "Packages/uimesh test"}},
        "root_entity": {{"entity_name": "uimesh_test"}}, "children": []}}))
    (package_dir / "palettes.json").write_text(json.dumps({{"version": 1, "palettes": {{}}}}))
    (package_dir / "liveries.json").write_text(json.dumps({{"version": 1, "liveries": {{}}}}))

    diffuse = ",".join(str(c) for c in {diffuse!r})
    attributes = [("Name", "emissiveglass_m"), ("Shader", "UIMesh"), ("Diffuse", diffuse),
                  ("Emissive", "1,0,0"), ("Opacity", "{opacity}"), ("Glow", "{glow}")]
    submaterial = {{
        "index": 0, "submaterial_name": "emissiveglass_m", "shader": "UIMesh", "shader_family": "UIMesh",
        "decoded_feature_flags": {{"tokens": []}},
        "authored_attributes": [{{"name": k, "value": v}} for k, v in attributes],
        "public_params": {{"InnerAlpha": {inner}, "OuterAlpha": {outer}, "InnerAngle": 0, "OuterAngle": 1,
                           "Gradient": {gradient}, "OuterNoisePower": 0, "OuterNoiseTiling": 1,
                           "OuterColor": ",".join(str(c) for c in {outer_color!r})}},
        "alpha_config": {{"opacity": {opacity}, "two_sided": False}},
        "texture_slots": [{{"slot": "TexSlot1", "role": "base_color", "export_path": base, "export_kind": "source",
                           "texture_transform": {{"scale": list({tile!r})}}}}],
        "direct_textures": [], "derived_textures": [],
    }}
    sidecar_path = root / "Data" / "m_uimesh_test.materials.json"
    sidecar_path.write_text(json.dumps({{"version": 1, "submaterials": [submaterial]}}))

    result = {{}}
    try:
        importer = PackageImporter(bpy.context, PackageBundle.load(package_dir / "scene.json"))
        sidecar = MaterialSidecar.from_file(sidecar_path)
        material = importer.material_for_submaterial("Data/m_uimesh_test.materials.json", sidecar, sidecar.submaterials[0], None)
        result["top_level"] = sorted({{n.bl_idname for n in material.node_tree.nodes}})
        mapping = next(n for n in material.node_tree.nodes if n.bl_idname == "ShaderNodeMapping")
        result["tile"] = list(mapping.inputs["Scale"].default_value)[:2]

        scene = bpy.context.scene
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj)
        bpy.ops.mesh.primitive_plane_add(size=4.0)
        layer = bpy.context.object
        layer.data.materials.append(material)
        bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 0.0, -3.0))
        emitter = bpy.data.materials.new("emitter")
        emitter.use_nodes = True
        nodes = emitter.node_tree.nodes
        nodes.remove(nodes["Principled BSDF"])
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Strength"].default_value = 1.0
        emitter.node_tree.links.new(emission.outputs[0], nodes["Material Output"].inputs[0])
        bpy.context.object.data.materials.append(emitter)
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

        def mean():
            # every pixel sees the layer at the same angle: the frame's mean
            bpy.ops.render.render(write_still=True)
            image = bpy.data.images.load(str(out), check_existing=False)
            pixels = list(image.pixels)
            bpy.data.images.remove(image)
            count = len(pixels) // 4
            return [sum(pixels[c::4]) / count for c in range(3)]

        result["head_on"] = mean()
        layer.rotation_euler = (math.radians(60.0), 0.0, 0.0)
        result["oblique"] = mean()
        layer.rotation_euler = (math.pi, 0.0, 0.0)
        result["back_face"] = mean()
    except Exception:
        result["error"] = traceback.format_exc()
    print("SB_RESULT", json.dumps(result))
    """
)


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _expected(cos_view: float) -> list[float]:
    """The UIMesh pixel over a white background, viewed at ``cos_view`` to the normal."""
    base = _srgb_to_linear(BASE_BYTE / 255.0)
    b = (1.0 - cos_view) ** (1.0 / GRADIENT)
    alpha = math.sqrt(INNER_ALPHA ** 2 + (OUTER_ALPHA ** 2 - INNER_ALPHA ** 2) * b) * OPACITY
    pixel = []
    for diffuse, outer in zip(DIFFUSE, OUTER_COLOR):
        near = math.sqrt(diffuse * base)
        color = (near + (math.sqrt(outer) - near) * b) ** 2 * GLOW
        pixel.append(1.0 - alpha + color * alpha)
    return pixel


def _load_uimesh_module() -> types.ModuleType:
    """``uimesh.noise_mean`` without Blender: stub the modules it imports."""
    before = set(sys.modules)
    for name in ("starbreaker_addon", "starbreaker_addon.runtime", "starbreaker_addon.runtime.importer"):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(ADDON_ROOT / Path(*name.split(".")))]
            sys.modules[name] = module
    for name in ("node_utils", "record_utils"):
        full = f"starbreaker_addon.runtime.{name}"
        if full not in sys.modules:
            stub = types.ModuleType(full)
            for attribute in ("_input_socket", "_output_socket", "_refresh_group_node_sockets",
                              "_authored_attribute_string", "_authored_attribute_triplet",
                              "_resolve_public_param_default"):
                setattr(stub, attribute, None)
            sys.modules[full] = stub
    if "starbreaker_addon.runtime.importer.node_math" not in sys.modules:
        stub = types.ModuleType("starbreaker_addon.runtime.importer.node_math")
        stub.NodeMath = None
        sys.modules["starbreaker_addon.runtime.importer.node_math"] = stub
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "starbreaker_addon.runtime.importer.uimesh",
        ADDON_ROOT / "starbreaker_addon" / "runtime" / "importer" / "uimesh.py",
    )
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        for name in set(sys.modules) - before:  # leave no stub behind for the other tests
            del sys.modules[name]
    return module


class NoiseMeanTests(unittest.TestCase):
    def test_power_zero_leaves_the_outer_alpha_alone(self) -> None:
        self.assertAlmostEqual(_load_uimesh_module().noise_mean(0.0), 1.0)

    def test_it_is_the_mean_of_n_to_the_power_over_the_noise_range(self) -> None:
        uimesh = _load_uimesh_module()
        low, high, steps = 32 / 255, 224 / 255, 20000
        for power in (1.63265, 30.0):
            mean = sum((low + (high - low) * (i + 0.5) / steps) ** power for i in range(steps)) / steps
            self.assertAlmostEqual(uimesh.noise_mean(power), mean, places=6)


@unittest.skipUnless(BLENDER.exists(), "needs Blender 5.1 (BLENDER_BIN or the default install)")
class UiMeshMaterialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "uimesh.py"
            script.write_text(
                SCRIPT.format(addon=str(ADDON_ROOT), tmp=str(Path(tmp) / "pkg"), base_byte=BASE_BYTE, diffuse=DIFFUSE,
                              outer_color=OUTER_COLOR, opacity=OPACITY, glow=GLOW, inner=INNER_ALPHA,
                              outer=OUTER_ALPHA, gradient=GRADIENT, tile=TILE),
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
        allowed = {"ShaderNodeOutputMaterial", "ShaderNodeTexImage", "ShaderNodeGroup", "ShaderNodeMapping",
                   "ShaderNodeTexCoord"}
        self.assertLessEqual(set(self.result["top_level"]), allowed)

    def test_texslot1_takes_its_texmod_tiling(self) -> None:
        self.assertEqual(self.result["tile"], list(TILE))

    def test_head_on_it_is_the_inner_alpha_over_the_diffuse(self) -> None:
        self.assert_pixel(self.result["head_on"], _expected(1.0))

    def test_at_an_angle_it_moves_toward_the_outer_terms(self) -> None:
        self.assert_pixel(self.result["oblique"], _expected(0.5))

    def test_a_back_face_is_culled(self) -> None:
        self.assert_pixel(self.result["back_face"], [1.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
