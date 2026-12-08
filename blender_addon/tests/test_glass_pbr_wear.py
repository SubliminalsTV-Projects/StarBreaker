"""GlassPBR smoothness wears and dirties as glassLib ``GlassShared`` computes it.

    BlendFunc(o, m, b, s, f) = saturate((saturate(b + (1 - b) * o) - m * s) / f)^2
    wearAmt     = BlendFunc(instWear, vertexAlpha, WearBlendBase, WearBlendMask, WearBlendFalloff)
    Smoothness  = Shininess / 255 * gloss * lerp(1, TexSlot6, wearAmt)
    dirtAmt     = BlendFunc(instDirt, vertexAlpha, DirtBlendBase, DirtBlendMask, DirtBlendFalloff)    (%DIRT)
    Smoothness *= 1 - saturate(TexSlot11.a * dirtAmt * 2)                                             (DIRT_GLOSS 0)

Each case builds a material through the add-on's real ``PackageImporter`` from a package written on the fly,
then reroutes the GlassPBR group's GGX roughness (1 - smoothness) to an emission and renders it head on:
a pixel is the roughness. The plane has no vertex colours, so the vertex alpha is 1. Runs in headless
Blender (skipped when Blender is not installed).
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

SHININESS = 245
GLOSS_BYTE = 114  # the gloss map holds sqrt(1 - gloss): gloss = 1 - (114 / 255)^2 ~ 0.8
WEAR_GLOSS_BYTE = 128

# name: (public params, tokens, TexSlot6?, TexSlot11?, Instance Wear)
CASES = {
    "base_wear": ({"WearBlendBase": 0.435, "WearBlendMask": 0.069, "WearBlendFalloff": 0.462}, [], True, False, 0.0),
    "base_wear_no_slot": ({"WearBlendBase": 0.435, "WearBlendMask": 0.069, "WearBlendFalloff": 0.462}, [], False, False, 0.0),
    "pristine": ({"WearBlendBase": 0.0, "WearBlendMask": 0.125, "WearBlendFalloff": 0.5}, [], True, False, 0.0),
    "worn_instance": ({"WearBlendBase": 0.0, "WearBlendMask": 0.125, "WearBlendFalloff": 0.5}, [], True, False, 0.6),
    "dirt": ({"WearBlendBase": 0.0, "WearBlendMask": 0.125, "WearBlendFalloff": 0.5,
              "DirtBlendBase": 1.0, "DirtBlendMask": 0.5, "DirtBlendFalloff": 1.0}, ["DIRT"], True, True, 0.0),
    "dirt_no_map": ({"WearBlendBase": 0.0, "WearBlendMask": 0.125, "WearBlendFalloff": 0.5,
                     "DirtBlendBase": 1.0, "DirtBlendMask": 0.5, "DirtBlendFalloff": 1.0}, ["DIRT"], True, False, 0.0),
}

SCRIPT = textwrap.dedent(
    """
    import bpy, json, sys, traceback
    from pathlib import Path
    sys.path.insert(0, {addon!r})
    import starbreaker_addon
    starbreaker_addon.register()
    from starbreaker_addon.manifest import MaterialSidecar, PackageBundle
    from starbreaker_addon.runtime.importer import PackageImporter

    root = Path({tmp!r})
    package_dir = root / "Packages" / "glass test"
    package_dir.mkdir(parents=True)

    def png(relative, value):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        image = bpy.data.images.new(path.stem, 4, 4, alpha=True)
        image.pixels = list(value) * 16
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
        bpy.data.images.remove(image)
        return relative

    g = {gloss_byte} / 255.0
    w = {wear_byte} / 255.0
    normal = png("Data/textures/visor_ddna_TEX0.png", (0.5, 0.5, 1.0, 1.0))
    gloss = png("Data/textures/visor_ddna_roughness_TEX0.png", (g, g, g, 1.0))
    wear = png("Data/textures/visor_gloss_TEX0.png", (w, w, w, 1.0))
    dirt = png("Data/textures/visor_dirt_TEX0.png", (0.5, 0.4, 0.3, 1.0))
    (package_dir / "scene.json").write_text(json.dumps({{"version": 1, "package_rule": {{"package_dir": "Packages/glass test"}},
        "root_entity": {{"entity_name": "glass_test"}}, "children": []}}))
    (package_dir / "palettes.json").write_text(json.dumps({{"version": 1, "palettes": {{}}}}))
    (package_dir / "liveries.json").write_text(json.dumps({{"version": 1, "liveries": {{}}}}))

    cases = {cases!r}
    submaterials = []
    for index, (name, (params, tokens, wear_slot, dirt_slot, _)) in enumerate(cases.items()):
        slots = []
        if wear_slot:
            slots.append({{"slot": "TexSlot6", "role": "wear_gloss", "export_path": wear, "export_kind": "source"}})
        if dirt_slot:
            slots.append({{"slot": "TexSlot11", "role": "dirt", "export_path": dirt, "export_kind": "source"}})
        submaterials.append({{
            "index": index, "submaterial_name": name, "shader": "GlassPBR", "shader_family": "GlassPBR",
            "decoded_feature_flags": {{"tokens": ["NORMAL_MAP"] + tokens}},
            "authored_attributes": [{{"name": k, "value": v}} for k, v in
                                    [("Name", name), ("Shader", "GlassPBR"), ("Diffuse", "1,1,1"),
                                     ("Specular", "0.045,0.045,0.045"), ("Shininess", "{shininess}")]],
            "public_params": params,
            "alpha_config": {{"two_sided": False}},
            "direct_textures": [{{"role": "normal_gloss", "export_path": normal, "texture_identity": "ddna_normal",
                                 "export_kind": "source"}}],
            "derived_textures": [{{"role": "roughness", "export_path": gloss, "derived_from_texture_identity": "ddna_normal",
                                  "derived_from_semantic": "smoothness", "value_transform": "sqrt_one_minus",
                                  "export_kind": "derived_ddna_alpha"}}],
            "texture_slots": slots,
        }})
    sidecar_path = root / "Data" / "m_glass_test.materials.json"
    sidecar_path.write_text(json.dumps({{"version": 1, "submaterials": submaterials}}))

    result = {{}}
    try:
        importer = PackageImporter(bpy.context, PackageBundle.load(package_dir / "scene.json"))
        sidecar = MaterialSidecar.from_file(sidecar_path)
        materials = {{}}
        for sub, (name, case) in zip(sidecar.submaterials, cases.items()):
            material = importer.material_for_submaterial("Data/m_glass_test.materials.json", sidecar, sub, None)
            group = next(n for n in material.node_tree.nodes if n.label == "StarBreaker GlassPBR")
            group.inputs["Instance Wear"].default_value = case[4]
            materials[name] = material

        # the shared group's GGX roughness, rerouted to an emission
        tree = bpy.data.node_groups["StarBreaker Runtime GlassPBR"]
        glossy = next(n for n in tree.nodes if n.type == "BSDF_GLOSSY")  # ShaderNodeBsdfAnisotropic in 5.3
        roughness = glossy.inputs["Roughness"].links[0].from_socket
        emission = tree.nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = (1, 1, 1, 1)
        tree.links.new(roughness, emission.inputs["Strength"])
        output = next(n for n in tree.nodes if n.bl_idname == "NodeGroupOutput")
        tree.links.new(emission.outputs[0], output.inputs["Shader"])

        scene = bpy.context.scene
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj)
        bpy.ops.mesh.primitive_plane_add(size=4.0)
        plane = bpy.context.object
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
        scene.cycles.samples = 4
        scene.cycles.use_denoising = False
        scene.render.resolution_x = scene.render.resolution_y = 8
        scene.render.resolution_percentage = 100
        scene.view_settings.view_transform = "Standard"
        scene.render.image_settings.file_format = "OPEN_EXR"
        out = root / "render.exr"
        scene.render.filepath = str(out)
        for name, material in materials.items():
            plane.data.materials.clear()
            plane.data.materials.append(material)
            bpy.ops.render.render(write_still=True)
            image = bpy.data.images.load(str(out), check_existing=False)
            pixels = list(image.pixels)
            bpy.data.images.remove(image)
            result[name] = sum(pixels[0::4]) / (len(pixels) // 4)
    except Exception:
        result["error"] = traceback.format_exc()
    print("SB_RESULT", json.dumps(result))
    """
)


def _blend_func(amount: float, mask: float, base: float, strength: float, falloff: float) -> float:
    level = min(1.0, max(0.0, base + (1 - base) * amount))
    blend = min(1.0, max(0.0, (level - mask * strength) / max(falloff, 1e-6)))
    return blend * blend


def _roughness(case: str) -> float:
    params, tokens, wear_slot, dirt_slot, instance_wear = CASES[case]
    gloss = 1 - (GLOSS_BYTE / 255.0) ** 2
    smoothness = SHININESS / 255.0 * gloss
    wear_amount = _blend_func(instance_wear, 1.0, params["WearBlendBase"], params["WearBlendMask"], params["WearBlendFalloff"])
    wear_gloss = WEAR_GLOSS_BYTE / 255.0 if wear_slot else 1.0
    smoothness *= 1 + (wear_gloss - 1) * wear_amount
    if "DIRT" in tokens:
        dirt_amount = _blend_func(0.0, 1.0, params["DirtBlendBase"], params["DirtBlendMask"], params["DirtBlendFalloff"])
        dirt_alpha = 1.0 if dirt_slot else 0.0
        smoothness *= 1 - min(1.0, max(0.0, dirt_alpha * dirt_amount * 2))
    return 1 - smoothness


@unittest.skipUnless(BLENDER.exists(), "needs Blender 5.1 (BLENDER_BIN or the default install)")
class GlassPbrWearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "glass_wear.py"
            script.write_text(
                SCRIPT.format(addon=str(ADDON_ROOT), tmp=str(Path(tmp) / "pkg"), cases=CASES, shininess=SHININESS,
                              gloss_byte=GLOSS_BYTE, wear_byte=WEAR_GLOSS_BYTE),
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

    def assert_case(self, case: str) -> None:
        self.assertNotIn("error", self.result, self.result.get("error"))
        self.assertAlmostEqual(self.result[case], _roughness(case), delta=0.002, msg=case)

    def test_a_pristine_item_shows_no_wear(self) -> None:
        self.assert_case("pristine")
        self.assertAlmostEqual(self.result["pristine"], 1 - SHININESS / 255.0 * (1 - (GLOSS_BYTE / 255.0) ** 2), delta=0.002)

    def test_wear_blend_base_wears_a_pristine_item_through_the_wear_gloss(self) -> None:
        self.assert_case("base_wear")

    def test_without_a_wear_gloss_map_wear_changes_nothing(self) -> None:
        self.assert_case("base_wear_no_slot")

    def test_instance_wear_in_game_units(self) -> None:
        self.assert_case("worn_instance")

    def test_dirt_blend_base_lays_dirt_through_the_dirt_map_alpha(self) -> None:
        self.assert_case("dirt")

    def test_without_a_dirt_map_there_is_no_dirt(self) -> None:
        self.assert_case("dirt_no_map")


if __name__ == "__main__":
    unittest.main()
