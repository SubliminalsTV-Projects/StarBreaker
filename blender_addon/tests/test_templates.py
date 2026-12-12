from __future__ import annotations

from pathlib import Path
import sys
import unittest
import subprocess


ADDON_ROOT = Path(__file__).resolve().parents[1]
STARBREAKER_ROOT = ADDON_ROOT.parent
REPO_ROOT = STARBREAKER_ROOT.parent

sys.path.insert(0, str(ADDON_ROOT))

from starbreaker_addon.manifest import FeatureFlags, MaterialSidecar, PaletteRouting, SubmaterialRecord, TextureReference
from starbreaker_addon.templates import (
    active_submaterials,
    has_virtual_input,
    illum_alpha_test,
    material_palette_channels,
    representative_textures,
    smoothness_texture_reference,
    template_plan_for_submaterial,
)


ARGO_EXTERIOR = REPO_ROOT / "ships/Data/Objects/Spaceships/Ships/ARGO/MOLE/argo_mole_exterior_TEX0.materials.json"
ARGO_INTERIOR = REPO_ROOT / "ships/Data/Objects/Spaceships/Ships/ARGO/MOLE/argo_mole_coramor_TEX0.materials.json"
COMPONENT_MASTER = REPO_ROOT / "ships/Data/Materials/vehicles/components/component_master_01_TEX0.materials.json"
# the CLI as cargo builds it, debug or release (starbreaker.exe on Windows)
_STARBREAKER_BIN = next(
    (p for p in (STARBREAKER_ROOT / "target" / b / n for b in ("debug", "release") for n in ("starbreaker", "starbreaker.exe")) if p.is_file()),
    STARBREAKER_ROOT / "target/debug/starbreaker",
)


def _ensure_argo_mole_exported() -> None:
    """Run the decomposed export for ARGO MOLE if TEX0 fixture files are absent."""
    if ARGO_EXTERIOR.is_file() and ARGO_INTERIOR.is_file() and COMPONENT_MASTER.is_file():
        return
    if not _STARBREAKER_BIN.is_file():
        return  # binary not present; tests will skip naturally
    subprocess.run(
        [str(_STARBREAKER_BIN), "entity", "export", "argo_mole", str(REPO_ROOT / "ships"), "--kind", "decomposed", "--lod", "0", "--mip", "0"],
        check=False,
        capture_output=True,
    )


_ensure_argo_mole_exported()
VULTURE_BASE = REPO_ROOT / "ships/Data/Objects/Spaceships/Ships/DRAK/Vulture/DRAK_Vulture_TEX0.materials.json"
VULTURE_ALT_A = REPO_ROOT / "ships/Data/Objects/Spaceships/Ships/DRAK/Vulture/drak_vulture_alt_a_TEX0.materials.json"
VULTURE_PIRATE_SKULL = REPO_ROOT / "ships/Data/Objects/Spaceships/Ships/DRAK/Vulture/DRAK_Vulture_Pirate_Skull_TEX0.materials.json"
SCORPIUS_BASE = REPO_ROOT / "ships/Data/Objects/Spaceships/Ships/RSI/Scorpius/RSI_Scorpius_TEX0.materials.json"


def synthetic_submaterial(shader_family: str, *, tokens: list[str] | None = None, active: bool = True) -> SubmaterialRecord:
    return SubmaterialRecord(
        index=0,
        submaterial_name=f"synthetic_{shader_family.lower()}",
        blender_material_name=None,
        shader=shader_family,
        shader_family=shader_family,
        activation_state="active" if active else "inactive",
        activation_reason="visible" if active else "nodraw",
        decoded_feature_flags=FeatureFlags(
            tokens=tokens or [],
            has_decal="DECAL" in (tokens or []),
            has_iridescence=False,
            has_parallax_occlusion_mapping="PARALLAX_OCCLUSION_MAPPING" in (tokens or []),
            has_stencil_map="STENCIL_MAP" in (tokens or []),
            has_vertex_colors=False,
        ),
        direct_textures=[],
        derived_textures=[],
        texture_slots=[],
        layer_manifest=[],
        palette_routing=PaletteRouting(material_channel=None, layer_channels=[]),
        public_params={},
        variant_membership={},
        virtual_inputs=[],
        raw={},
    )


class TemplateTests(unittest.TestCase):
    @unittest.skipUnless(
        ARGO_EXTERIOR.is_file() and ARGO_INTERIOR.is_file() and COMPONENT_MASTER.is_file(),
        "ARGO MOLE fixtures not present; skipping fixture-dependent template test",
    )
    def test_fixture_submaterials_map_to_expected_template_families(self) -> None:
        exterior = MaterialSidecar.from_file(ARGO_EXTERIOR)
        pom = next(submaterial for submaterial in exterior.submaterials if submaterial.submaterial_name == "pom_decals")
        # an Illum POM decal sheet (MtlFlags 0x230000a0 carries 0x20000000) draws no colour: 00d94fe1
        self.assertEqual(template_plan_for_submaterial(pom).template_key, "nodraw")

        interior = MaterialSidecar.from_file(ARGO_INTERIOR)
        screen = next(submaterial for submaterial in interior.submaterials if submaterial.shader_family == "DisplayScreen")
        self.assertEqual(template_plan_for_submaterial(screen).template_key, "screen_hud")
        self.assertTrue(has_virtual_input(screen, "$RenderToTexture"))

        component = MaterialSidecar.from_file(COMPONENT_MASTER)
        layered = next(
            submaterial
            for submaterial in component.submaterials
            if submaterial.shader_family == "LayerBlend_V2"
            and any(layer.palette_channel is not None for layer in submaterial.layer_manifest)
        )
        self.assertEqual(template_plan_for_submaterial(layered).template_key, "layered_wear")
        self.assertEqual(template_plan_for_submaterial(synthetic_submaterial("Monitor")).template_key, "screen_hud")
        self.assertTrue(material_palette_channels(layered))

    def test_synthetic_support_covers_biology_hair_and_effect_templates(self) -> None:
        self.assertEqual(template_plan_for_submaterial(synthetic_submaterial("HumanSkin_V2")).template_key, "biological")
        self.assertEqual(template_plan_for_submaterial(synthetic_submaterial("HairPBR")).template_key, "hair")
        self.assertEqual(template_plan_for_submaterial(synthetic_submaterial("Hologram")).template_key, "effects")

    def test_hard_surface_stencil_material_stays_on_hard_surface_path(self) -> None:
        hard_surface_stencil = synthetic_submaterial("HardSurface", tokens=["STENCIL_MAP", "STENCIL_AS_STICKER"])
        self.assertEqual(template_plan_for_submaterial(hard_surface_stencil).template_key, "physical_surface")

    def test_mesh_decal_material_stays_on_decal_path(self) -> None:
        mesh_decal = synthetic_submaterial("MeshDecal", tokens=["DECAL"])
        plan = template_plan_for_submaterial(mesh_decal)

        self.assertEqual(plan.template_key, "decal_stencil")
        self.assertTrue(plan.uses_alpha)

    def test_non_hard_surface_stencil_material_stays_on_decal_path(self) -> None:
        decal_stencil = synthetic_submaterial("Illum", tokens=["STENCIL_MAP"])
        plan = template_plan_for_submaterial(decal_stencil)

        self.assertEqual(plan.template_key, "decal_stencil")
        self.assertTrue(plan.uses_alpha)

    def test_illum_decal_opacity_material_stays_on_decal_path(self) -> None:
        illum_decal = synthetic_submaterial("Illum", tokens=["NORMAL_MAP", "DECAL", "DECAL_OPACITY_MAP"])
        plan = template_plan_for_submaterial(illum_decal)

        self.assertEqual(plan.template_key, "decal_stencil")
        self.assertTrue(plan.uses_alpha)

    @unittest.skipUnless(
        VULTURE_BASE.is_file() and VULTURE_ALT_A.is_file() and VULTURE_PIRATE_SKULL.is_file(),
        "Vulture fixtures not present; skipping livery_decal template tests",
    )
    def test_empty_vulture_livery_decal_downgrades_to_nodraw(self) -> None:
        sidecar = MaterialSidecar.from_file(VULTURE_ALT_A)
        livery_decal = next(
            submaterial
            for submaterial in sidecar.submaterials
            if submaterial.submaterial_name == "livery_decal"
        )

        self.assertEqual(template_plan_for_submaterial(livery_decal).template_key, "nodraw")

    @unittest.skipUnless(
        VULTURE_BASE.is_file() and VULTURE_ALT_A.is_file() and VULTURE_PIRATE_SKULL.is_file(),
        "Vulture fixtures not present; skipping livery_decal template tests",
    )
    def test_base_vulture_livery_decal_without_authored_inputs_stays_nodraw(self) -> None:
        sidecar = MaterialSidecar.from_file(VULTURE_BASE)
        livery_decal = next(
            submaterial
            for submaterial in sidecar.submaterials
            if submaterial.submaterial_name == "livery_decal"
        )

        self.assertEqual(template_plan_for_submaterial(livery_decal).template_key, "nodraw")

    @unittest.skipUnless(
        VULTURE_BASE.is_file() and VULTURE_ALT_A.is_file() and VULTURE_PIRATE_SKULL.is_file(),
        "Vulture fixtures not present; skipping livery_decal template tests",
    )
    def test_textured_vulture_livery_decal_stays_on_decal_path(self) -> None:
        sidecar = MaterialSidecar.from_file(VULTURE_PIRATE_SKULL)
        livery_decal = next(
            submaterial
            for submaterial in sidecar.submaterials
            if submaterial.submaterial_name == "livery_decal"
        )

        self.assertEqual(template_plan_for_submaterial(livery_decal).template_key, "decal_stencil")

    @unittest.skipUnless(
        VULTURE_BASE.is_file() and VULTURE_ALT_A.is_file() and VULTURE_PIRATE_SKULL.is_file(),
        "Vulture fixtures not present; skipping livery_decal template tests",
    )
    def test_inactive_vulture_ext_livery_logo_stays_on_decal_path(self) -> None:
        sidecar = MaterialSidecar.from_file(VULTURE_ALT_A)
        ext_livery = next(
            submaterial
            for submaterial in sidecar.submaterials
            if submaterial.submaterial_name == "Ext_livery_01"
        )

        self.assertEqual(ext_livery.activation_state, "inactive")
        self.assertEqual(template_plan_for_submaterial(ext_livery).template_key, "decal_stencil")

    def test_inactive_non_decal_material_stays_nodraw(self) -> None:
        self.assertEqual(template_plan_for_submaterial(synthetic_submaterial("Illum", active=False)).template_key, "nodraw")

    @unittest.skipUnless(
        SCORPIUS_BASE.is_file(),
        "Scorpius fixture not present; skipping Scorpius livery_decal template test",
    )
    def test_scorpius_missing_texture_livery_decal_downgrades_to_nodraw(self) -> None:
        sidecar = MaterialSidecar.from_file(SCORPIUS_BASE)
        livery_decal = next(
            submaterial
            for submaterial in sidecar.submaterials
            if submaterial.submaterial_name == "Livery_Decal"
        )

        self.assertEqual(livery_decal.activation_state, "inactive")
        self.assertEqual(livery_decal.activation_reason, "missing_base_color_texture")
        self.assertEqual(template_plan_for_submaterial(livery_decal).template_key, "nodraw")

    @unittest.skipUnless(
        ARGO_EXTERIOR.is_file() and ARGO_INTERIOR.is_file() and COMPONENT_MASTER.is_file(),
        "ARGO MOLE fixtures not present; skipping fixture-dependent template test",
    )
    def test_representative_textures_pick_exportable_maps(self) -> None:
        component = MaterialSidecar.from_file(COMPONENT_MASTER)
        hard_surface = next(submaterial for submaterial in component.submaterials if submaterial.shader_family == "HardSurface")
        textures = representative_textures(hard_surface)
        self.assertIsNotNone(textures["base_color"])
        self.assertIsNotNone(textures["normal"])

    def test_representative_textures_include_opacity_roles(self) -> None:
        decal = synthetic_submaterial("MeshDecal", tokens=["DECAL"])
        decal = SubmaterialRecord(
            **{
                **decal.__dict__,
                "direct_textures": [
                    TextureReference(
                        role="opacity",
                        source_path="Data/Textures/test/decal_diff.dds",
                        export_path="Data/Textures/test/decal_diff.png",
                        export_kind="source",
                    )
                ],
            }
        )
        textures = representative_textures(decal)
        self.assertEqual(textures["opacity"], "Data/Textures/test/decal_diff.png")

    def test_layer_blend_surface_normal_is_texslot3_never_a_decal_slot(self) -> None:
        # LayerBlendParams: TexSlot3 = MacroNormalMap ("applies over all layers"); under %DECALS TexSlot2 is
        # POMDecalNormalMap, read only on the decal UV. The Morozov SH-I wore its decal atlas as a plate normal.
        def tex(slot, role, name, kind="source", source=None):
            return TextureReference(role=role, slot=slot, export_kind=kind,
                source_path=source or f"Data/t/{name}.tif", export_path=f"Data/t/{name}_TEX0.png")
        base = synthetic_submaterial("LayerBlend_V2", tokens=["NORMAL_MAP", "BLEND_MAP", "DECALS"])
        record = SubmaterialRecord(**{
            **base.__dict__,
            "texture_slots": [tex("TexSlot1", "base_color", "decal"), tex("TexSlot2", "normal_gloss", "poms_ddna"),
                              tex("TexSlot3", "normal_gloss", "legs_ddna")],
            "direct_textures": [tex(None, "normal_gloss", "poms_ddna")],
            "derived_textures": [
                tex(None, "roughness", "poms_ddna_roughness", "derived_ddna_alpha", "Data/t/poms_ddna.tif"),
                tex(None, "roughness", "legs_ddna_roughness", "derived_ddna_alpha", "Data/t/legs_ddna.tif"),
            ],
        })
        textures = representative_textures(record)
        self.assertEqual(textures["normal"], "Data/t/legs_ddna_TEX0.png")
        self.assertEqual(textures["roughness"], "Data/t/legs_ddna_roughness_TEX0.png")
        no_macro = SubmaterialRecord(**{**record.__dict__, "texture_slots": record.texture_slots[:2]})
        self.assertIsNone(representative_textures(no_macro)["normal"])

    @unittest.skipUnless(
        ARGO_EXTERIOR.is_file() and ARGO_INTERIOR.is_file() and COMPONENT_MASTER.is_file(),
        "ARGO MOLE fixtures not present; skipping fixture-dependent template test",
    )
    def test_smoothness_texture_reference_falls_back_to_layer_texture_slots(self) -> None:
        component = MaterialSidecar.from_file(COMPONENT_MASTER)
        layered_hard_surface = next(
            submaterial
            for submaterial in component.submaterials
            if submaterial.shader_family == "HardSurface"
            and any(layer.texture_slots for layer in submaterial.layer_manifest)
        )

        texture = smoothness_texture_reference(layered_hard_surface)

        self.assertIsNotNone(texture)
        self.assertEqual(texture.alpha_semantic, "smoothness")
        self.assertEqual(texture.texture_identity, "ddna_normal")

    def test_active_submaterials_filter_hidden_entries(self) -> None:
        active = synthetic_submaterial("HardSurface")
        inactive = synthetic_submaterial("NoDraw", active=False)
        self.assertEqual(active_submaterials([active, inactive]), [active])

    def test_illum_pom_decal_flag_draws_no_colour(self) -> None:
        # MtlFlags 0x20000000 marks POM decal sheets: white greeble atlases the game shows
        # only as relief on the surface beneath, never as white paint.
        tokens = ["NORMAL_MAP", "DECAL", "DECAL_OPACITY_MAP", "PARALLAX_OCCLUSION_MAPPING"]
        flagged = synthetic_submaterial("Illum", tokens=tokens)
        flagged.raw["authored_attributes"] = [{"name": "MtlFlags", "value": "1660944544"}]
        self.assertEqual(template_plan_for_submaterial(flagged).template_key, "nodraw")
        plain = synthetic_submaterial("Illum", tokens=tokens)
        plain.raw["authored_attributes"] = [{"name": "MtlFlags", "value": "50331776"}]
        self.assertEqual(template_plan_for_submaterial(plain).template_key, "decal_stencil")
        mesh_decal = synthetic_submaterial("MeshDecal", tokens=["PARALLAX_OCCLUSION_MAPPING"])
        mesh_decal.raw["authored_attributes"] = [{"name": "MtlFlags", "value": "1660944544"}]
        self.assertEqual(template_plan_for_submaterial(mesh_decal).template_key, "decal_stencil")

    def test_illum_alpha_test_clips_on_diffuse_alpha(self) -> None:
        # Oracle helmet eye_reticle_glow_m: AlphaTest 0.12 cuts ring reticles out of a square card;
        # drawn opaque, the card is a solid red box over each eye slot.
        clipped = synthetic_submaterial("Illum")
        clipped.raw["alpha_config"] = {"alpha_test": 0.12, "opacity": 1.0}
        self.assertAlmostEqual(illum_alpha_test(clipped), 0.12)
        plan = template_plan_for_submaterial(clipped)
        self.assertTrue(plan.uses_alpha)
        self.assertEqual(plan.blend_method, "CLIP")
        plain = synthetic_submaterial("Illum")
        plain.raw["alpha_config"] = {"alpha_test": 0.0, "opacity": 1.0}
        self.assertEqual(illum_alpha_test(plain), 0.0)
        self.assertFalse(template_plan_for_submaterial(plain).uses_alpha)
        self.assertEqual(illum_alpha_test(synthetic_submaterial("HardSurface")), 0.0)


if __name__ == "__main__":
    unittest.main()
