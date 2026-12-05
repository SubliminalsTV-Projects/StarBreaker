//! An entity can name its material on the `SGeometryResourceParams` component
//! itself, beside `Geometry`. That material is the entity's: the export must
//! use it rather than the mesh's own `.mtl` (the Novikov backpack finishes,
//! which name no other), and rather than a material the geometry names (the
//! lunar envelopes share one geometry entry naming the dog's).
//!
//! Gated on `Data.p4k` being accessible; skips gracefully when absent.

use starbreaker_3d::{ExportFormat, ExportKind, ExportOptions};
use starbreaker_datacore::Database;
use starbreaker_datacore::loadout::{EntityIndex, resolve_loadout_indexed};

/// The root material of `entity` as exported, lower case; `None` without a p4k.
fn exported_material(entity: &str) -> Option<String> {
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
    Some(scene["root_entity"]["material_path"].as_str().unwrap_or_default().to_ascii_lowercase())
}

#[test]
fn a_component_material_replaces_the_mesh_material() {
    let Some(material) = exported_material("clda_env_heavy_backpack_01_02_01") else { return };
    assert!(material.ends_with("/clda_env_heavy_backpack_01_02.mtl"), "{material}");
}

#[test]
fn a_component_material_overrides_the_geometry_material() {
    let Some(material) = exported_material("carryable_1h_cy_lunar_envelope_1_pig_a") else { return };
    assert!(material.ends_with("/lunar_envelope_1_pig_a.mtl"), "{material}");
}
