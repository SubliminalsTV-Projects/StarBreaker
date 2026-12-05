//! An entity can name its material on the `SGeometryResourceParams` component
//! itself, beside `Geometry`. That material is the entity's: the export must
//! use it rather than the mesh's own `.mtl` (the Novikov backpack finishes,
//! which name no other), and rather than a material the geometry names (the
//! lunar envelopes share one geometry entry naming the dog's), and so must a
//! loadout child (the P6-LR's magazine).
//!
//! Gated on `Data.p4k` being accessible; skips gracefully when absent.

use starbreaker_3d::{ExportFormat, ExportKind, ExportOptions};
use starbreaker_datacore::Database;
use starbreaker_datacore::loadout::{EntityIndex, resolve_loadout_indexed};

/// The material of `entity` as exported, lower case (`child`: of that loadout
/// child, else the root); `None` without a p4k.
fn exported_material(entity: &str, child: Option<&str>) -> Option<String> {
    let Ok(found) = starbreaker_common::discover::find_p4k() else {
        eprintln!("skipping: no Data.p4k installed");
        return None;
    };
    let p4k = starbreaker_p4k::MappedP4k::open(found.path).unwrap();
    let dcb = p4k.read_file(r"Data\Game2.dcb").or_else(|_| p4k.read_file(r"Data\Game.dcb")).unwrap();
    let db = Database::from_bytes(&dcb).unwrap();
    let index = EntityIndex::new(&db);
    let record = index.find_record(entity).unwrap_or_else(|| panic!("no {entity}"));
    let tree = resolve_loadout_indexed(&index, record);
    let opts = ExportOptions { kind: ExportKind::Decomposed, format: ExportFormat::Glb, ..Default::default() };
    let files = starbreaker_3d::assemble_glb_with_loadout(&db, &p4k, record, &tree, &opts).unwrap().decomposed.unwrap().files;
    let scene = files.iter().find(|f| f.relative_path.ends_with("/scene.json")).expect("no scene.json");
    let scene: serde_json::Value = serde_json::from_slice(&scene.bytes).unwrap();
    let node = match child {
        Some(child) => scene["children"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["entity_name"].as_str().is_some_and(|n| n.ends_with(child)))
            .unwrap_or_else(|| panic!("no child {child}")),
        None => &scene["root_entity"],
    };
    Some(node["material_path"].as_str().unwrap_or_default().to_ascii_lowercase())
}

#[test]
fn a_component_material_replaces_the_mesh_material() {
    let Some(material) = exported_material("clda_env_heavy_backpack_01_02_01", None) else { return };
    assert!(material.ends_with("/clda_env_heavy_backpack_01_02.mtl"), "{material}");
}

#[test]
fn a_component_material_overrides_the_geometry_material() {
    let Some(material) = exported_material("carryable_1h_cy_lunar_envelope_1_pig_a", None) else { return };
    assert!(material.ends_with("/lunar_envelope_1_pig_a.mtl"), "{material}");
}

#[test]
fn a_loadout_child_takes_its_component_material() {
    let Some(material) = exported_material("behr_sniper_ballistic_01", Some("behr_sniper_ballistic_01_mag")) else { return };
    assert!(material.ends_with("/mgzn_s03_behr_p6lr_mat.mtl"), "{material}");
}

/// The material sidecar of `entity`'s root as exported, lower case.
fn exported_root_sidecar(entity: &str) -> Option<String> {
    let Ok(found) = starbreaker_common::discover::find_p4k() else { return None };
    let p4k = starbreaker_p4k::MappedP4k::open(found.path).unwrap();
    let dcb = p4k.read_file(r"Data\Game2.dcb").or_else(|_| p4k.read_file(r"Data\Game.dcb")).unwrap();
    let db = Database::from_bytes(&dcb).unwrap();
    let index = EntityIndex::new(&db);
    let record = index.find_record(entity).unwrap_or_else(|| panic!("no {entity}"));
    let tree = resolve_loadout_indexed(&index, record);
    let opts = ExportOptions { kind: ExportKind::Decomposed, format: ExportFormat::Glb, ..Default::default() };
    let files = starbreaker_3d::assemble_glb_with_loadout(&db, &p4k, record, &tree, &opts).unwrap().decomposed.unwrap().files;
    let scene = files.iter().find(|f| f.relative_path.ends_with("/scene.json")).expect("no scene.json");
    let scene: serde_json::Value = serde_json::from_slice(&scene.bytes).unwrap();
    Some(scene["root_entity"]["material_sidecar"].as_str().unwrap_or_default().to_ascii_lowercase())
}

#[test]
fn a_finish_material_overrides_the_one_its_character_definition_binds() {
    // The Corbel Raider Camo's .cdf binds the base helmet material.
    let Some(sidecar) = exported_root_sidecar("omc_utility_heavy_helmet_01_03_01") else { return };
    assert!(sidecar.contains("/m_omc_utility_heavy_helmet_01_03_tex"), "{sidecar}");
}
