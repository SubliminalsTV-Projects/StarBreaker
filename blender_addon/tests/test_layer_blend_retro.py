"""A retroreflective LayerBlend_V2 layer turns the shading normal toward the camera.

Two checks in headless Blender:

1. Through the real ``PackageImporter``, a LayerBlend_V2 material whose BaseLayer1 is ``ShadingModel`` 5
   feeds the principled group a Retro Amount (only the first layer is drawn without %BLEND_MAP, and nothing
   wears, so it is 1) and scales that layer's smoothness by the view; the same material at
   ``ShadingModel`` 0 leaves both alone.
2. ``StarBreaker Runtime Retroreflective Normal`` gives, in world space, what ``Layer_ApplyLayerEffects``,
   ``ReconstructNormalZ`` and ``AddDetailNormals(macro, detail)`` give in tangent space. A plane tilted
   60 degrees from an orthographic camera writes the group's normal (encoded 0.5 n + 0.5) as emission; the
   expected value is computed here in tangent space, with a flat and a tilted macro normal, at full and half
   retro weight.

Skipped when Blender is not installed.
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

TILT = math.radians(60.0)
MACRO_TS = (0.3, 0.0, 1.0)  # the tilted macro normal, in the plane's tangent space (x along world x)
CASES = [(1.0, False), (0.5, False), (1.0, True)]  # (retro weight, tilted macro)

SCRIPT = textwrap.dedent(
    """
    import bpy, json, math, sys, traceback
    from pathlib import Path
    sys.path.insert(0, {addon!r})
    import starbreaker_addon
    starbreaker_addon.register()
    from starbreaker_addon.manifest import MaterialSidecar, PackageBundle
    from starbreaker_addon.runtime.importer import PackageImporter
    from starbreaker_addon.runtime.importer.layer_blend_retro import RETRO_LABEL, ensure_retro_normal_group

    root = Path({tmp!r})
    package_dir = root / "Packages" / "retro test"
    package_dir.mkdir(parents=True)
    textures = root / "Data" / "textures"
    textures.mkdir(parents=True)
    image = bpy.data.images.new("layer_diff", 4, 4)
    image.filepath_raw = str(textures / "layer_diff_TEX0.png")
    image.file_format = "PNG"
    image.save()
    diffuse = "Data/textures/layer_diff_TEX0.png"
    (package_dir / "scene.json").write_text(json.dumps({{"version": 1, "package_rule": {{"package_dir": "Packages/retro test"}},
        "root_entity": {{"entity_name": "retro_test"}}, "children": []}}))
    (package_dir / "palettes.json").write_text(json.dumps({{"version": 1, "palettes": {{}}}}))
    (package_dir / "liveries.json").write_text(json.dumps({{"version": 1, "liveries": {{}}}}))

    def layer(name, shading_model):
        return {{"name": name, "authored_attributes": [{{"name": "Name", "value": name}}, {{"name": "UVTiling", "value": "4"}}],
                "resolved_material": {{"authored_public_params": [{{"name": "ShadingModel", "value": str(shading_model)}}]}},
                "diffuse_export_path": diffuse, "texture_slots": [{{"role": "diffuse", "slot": "TexSlot1", "export_path": diffuse}}]}}

    def build(shading_model):
        submaterial = {{
            "index": 0, "submaterial_name": f"fabric_sm{{shading_model}}", "shader": "LayerBlend_V2",
            "shader_family": "LayerBlend_V2", "decoded_feature_flags": {{"tokens": []}},
            "layer_manifest": [layer("BaseLayer1", shading_model), layer("WearLayer1", 0)],
            "texture_slots": [], "public_params": {{}},
        }}
        path = root / "Data" / f"m_retro_{{shading_model}}.materials.json"
        path.write_text(json.dumps({{"version": 1, "submaterials": [submaterial]}}))
        sidecar = MaterialSidecar.from_file(path)
        material = importer.material_for_submaterial(f"Data/m_retro_{{shading_model}}.materials.json", sidecar,
                                                     sidecar.submaterials[0], None)
        group = next(n for n in material.node_tree.nodes
                     if n.bl_idname == "ShaderNodeGroup" and n.node_tree.name == "StarBreaker Runtime Principled")
        amount = group.inputs["Retro Amount"]
        if amount.is_linked:
            source = amount.links[0].from_socket
            value = "linked"
        else:
            value = amount.default_value
        return {{"amount": value, "smoothness_terms": sum(1 for n in material.node_tree.nodes if n.label == RETRO_LABEL)}}

    result = {{}}
    try:
        importer = PackageImporter(bpy.context, PackageBundle.load(package_dir / "scene.json"))
        result["retro"] = build(5)
        result["plain"] = build(0)

        scene = bpy.context.scene
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj)
        bpy.ops.mesh.primitive_plane_add(size=4.0, rotation=({tilt}, 0.0, 0.0))
        plane = bpy.context.object
        probe = bpy.data.materials.new("probe")
        probe.use_nodes = True
        nodes, links = probe.node_tree.nodes, probe.node_tree.links
        nodes.remove(nodes["Principled BSDF"])
        geometry = nodes.new("ShaderNodeNewGeometry")
        tangent = nodes.new("ShaderNodeVectorMath")  # world x is the plane's tangent
        tangent.operation = "SCALE"
        tangent.inputs[0].default_value = (1.0, 0.0, 0.0)
        tilt = nodes.new("ShaderNodeValue")
        macro = nodes.new("ShaderNodeVectorMath")
        macro.operation = "MULTIPLY_ADD"
        links.new(tangent.outputs[0], macro.inputs[0])
        links.new(tilt.outputs[0], macro.inputs[1])
        links.new(geometry.outputs["Normal"], macro.inputs[2])
        unit = nodes.new("ShaderNodeVectorMath")
        unit.operation = "NORMALIZE"
        links.new(macro.outputs[0], unit.inputs[0])
        retro = nodes.new("ShaderNodeGroup")
        retro.node_tree = ensure_retro_normal_group(importer)
        links.new(unit.outputs[0], retro.inputs["Normal"])
        encode = nodes.new("ShaderNodeVectorMath")
        encode.operation = "MULTIPLY_ADD"
        links.new(retro.outputs["Normal"], encode.inputs[0])
        encode.inputs[1].default_value = (0.5, 0.5, 0.5)
        encode.inputs[2].default_value = (0.5, 0.5, 0.5)
        emission = nodes.new("ShaderNodeEmission")
        links.new(encode.outputs[0], emission.inputs["Color"])
        links.new(emission.outputs[0], nodes["Material Output"].inputs[0])
        plane.data.materials.append(probe)

        camera = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        scene.collection.objects.link(camera)
        camera.data.type = "ORTHO"
        camera.data.ortho_scale = 0.5
        camera.location = (0.0, 0.0, 5.0)
        scene.camera = camera
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.cycles.pixel_filter_type = "BOX"
        scene.render.resolution_x = scene.render.resolution_y = 4
        scene.render.resolution_percentage = 100
        scene.view_settings.view_transform = "Standard"
        scene.render.image_settings.file_format = "OPEN_EXR"
        out = root / "render.exr"
        scene.render.filepath = str(out)

        normals = []
        for weight, tilted in {cases!r}:
            retro.inputs["Retro Amount"].default_value = weight
            tilt.outputs[0].default_value = {macro_x} if tilted else 0.0
            bpy.ops.render.render(write_still=True)
            img = bpy.data.images.load(str(out), check_existing=False)
            pixel = list(img.pixels)[(2 * 4 + 2) * 4:(2 * 4 + 2) * 4 + 3]
            bpy.data.images.remove(img)
            normals.append([2.0 * c - 1.0 for c in pixel])
        result["normals"] = normals
    except Exception:
        result["error"] = traceback.format_exc()
    print("SB_RESULT", json.dumps(result))
    """
)


def _norm(v):
    length = math.sqrt(sum(c * c for c in v))
    return [c / length for c in v]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _expected(weight: float, tilted: bool) -> list[float]:
    """The engine's normal, built in the plane's tangent space and taken to world space."""
    normal = (0.0, -math.sin(TILT), math.cos(TILT))  # the plane's +z turned about x
    tangent = (1.0, 0.0, 0.0)
    bitangent = (normal[1] * tangent[2] - normal[2] * tangent[1], normal[2] * tangent[0] - normal[0] * tangent[2],
                 normal[0] * tangent[1] - normal[1] * tangent[0])
    view = (0.0, 0.0, 1.0)
    view_ts = [_dot(view, tangent), _dot(view, bitangent), _dot(view, normal)]
    # Layer_ApplyLayerEffects on a flat layer normal
    n_dot_v = max(0.0, min(1.0, view_ts[2]))
    w = n_dot_v ** 0.2
    retro = _norm([w * view_ts[0], w * view_ts[1], (1 - w) + w * view_ts[2]])
    # MultiplyAdd by weight, then ReconstructNormalZ
    x, y = weight * retro[0], weight * retro[1]
    detail = [x, y, math.sqrt(max(1e-6, 1 - x * x - y * y))]
    # AddDetailNormals(macro, detail)
    base = _norm(MACRO_TS) if tilted else [0.0, 0.0, 1.0]
    base = [base[0], base[1], base[2] + 1.0]
    detail = [-detail[0], -detail[1], detail[2]]
    d = _dot(base, detail)
    ts = _norm([base[i] * d - detail[i] * base[2] for i in range(3)])
    return [ts[0] * tangent[i] + ts[1] * bitangent[i] + ts[2] * normal[i] for i in range(3)]


@unittest.skipUnless(BLENDER.exists(), "needs Blender 5.1 (BLENDER_BIN or the default install)")
class LayerBlendRetroTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "retro.py"
            script.write_text(
                SCRIPT.format(addon=str(ADDON_ROOT), tmp=str(Path(tmp) / "pkg"), tilt=TILT, cases=CASES,
                              macro_x=MACRO_TS[0]),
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

    def test_it_runs(self) -> None:
        self.assertNotIn("error", self.result, self.result.get("error"))

    def test_a_retro_base_layer_feeds_the_retro_amount(self) -> None:
        self.assertIn(self.result["retro"]["amount"], ("linked", 1.0))
        self.assertGreater(self.result["retro"]["smoothness_terms"], 0)

    def test_other_layers_leave_it_alone(self) -> None:
        self.assertEqual(self.result["plain"]["amount"], 0.0)
        self.assertEqual(self.result["plain"]["smoothness_terms"], 0)

    def test_a_full_weight_turns_the_normal_toward_the_camera(self) -> None:
        # the plane's own normal is 60 degrees off the view: cos 0.5
        self.assertGreater(self.result["normals"][0][2], 0.9)

    def test_the_normal_matches_the_engine(self) -> None:
        for (weight, tilted), actual in zip(CASES, self.result["normals"]):
            expected = _expected(weight, tilted)
            for a, e in zip(actual, expected):
                self.assertAlmostEqual(a, e, delta=0.01, msg=f"weight {weight}, tilted {tilted}: {actual} vs {expected}")


if __name__ == "__main__":
    unittest.main()
