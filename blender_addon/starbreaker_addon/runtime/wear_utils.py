"""HardSurface wear, as Star Engine computes it (bpy-free).

Sources (decoded engine shaders):

- ``HardSurface.cfxb`` ``GetLayerAttribs``: vertex wear is the vertex colour
  alpha (``VertexData_FromVertColor``), scaled by ``CalculateVertexWear``
  (x 0.95); ``wearAmt = saturate(max(WearBlendBase, instWear) - vertexWear)``.
- ``CalcAlphas_BlendBased``: the primary layer's blend map (``Layer.cfxb``
  ``LayerBlendSampler`` = TexSlot8, sampled at the layer tiling) thresholds
  ``wearAmt`` via ``CalcBlendAlpha_FromLayer`` with the layer's
  ``WearDirtBlendFalloff`` as softness, then ``Layer_RemapWear`` for Paint,
  ClearCoat Paint and Cloth shading models.

- ``layerLib`` ``AddBlendAlphaDetails`` (LayerBlend_V2 only, through
  ``CalcBlendAlphaWithDetails``): ``saturate(0.25 * blendAlpha / detail^2)``
  between ``CalcBlendAlpha`` and ``Layer_RemapWear``. HardSurface has no detail
  term.

``engine_wear_alpha`` / ``add_blend_alpha_details`` / ``remap_wear`` /
``wear_amount`` are the reference implementation the node group is tested against.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VERTEX_WEAR_SCALE = 0.95  # layerLib CalculateVertexWear
WEAR_DETAIL_SCALE = 16.0  # LayerBlend_V2 GetAlphaBlendDetailMaps detailScale
WEAR_DETAIL_REST = 0.5  # its detail value without wear, dirt or frost: no change
_MAX_SLOPE_RATIO = 1.0 / 255.0  # layerLib CalcBlendInAlpha

# Layer.cfxb parameter defaults, used when a layer does not author them.
LAYER_DEFAULT_WEAR_FALLOFF = 0.5
LAYER_DEFAULT_SHADING_MODEL = 0

# layerLib SHADING_* and layerLibConstants remap starts.
SHADING_CLEARCOAT = 1
SHADING_PAINT = 2
SHADING_CLEARCOAT_PAINT = 3
SHADING_CLOTH = 4
SHADING_RETROREFLECTIVE = 5
PAINT_PRIMER_START = 0.5
CLOTH_COMPLEMENT_START = 0.75


def _saturate(value: float) -> float:
    return max(0.0, min(1.0, value))


def wear_amount(wear_blend_base: float, instance_wear: float, vertex_alpha: float) -> float:
    return _saturate(max(wear_blend_base, instance_wear) - vertex_alpha * VERTEX_WEAR_SCALE)


def engine_wear_alpha(blend_map: float, amount: float, softness: float) -> float:
    """layerLib ``CalcBlendAlpha``: ``1 - InAlpha * OutAlpha``."""
    remapped = blend_map * (1.0 - _MAX_SLOPE_RATIO - 0.001) + _MAX_SLOPE_RATIO + 0.001
    soft_slope = _saturate(2.0 * amount)
    hard_slope = 1.0 / max(soft_slope, _MAX_SLOPE_RATIO)
    soft_alpha = remapped * soft_slope + 1.0 - soft_slope
    hard_alpha = remapped * hard_slope
    in_alpha = _saturate(hard_alpha + (soft_alpha - hard_alpha) * softness)
    out_alpha = 1.0 + (blend_map * blend_map - 1.0) * _saturate(2.0 * amount - 1.0)
    return 1.0 - in_alpha * out_alpha


def add_blend_alpha_details(blend_alpha: float, detail: float) -> float:
    """layerLib ``AddBlendAlphaDetails``: ``saturate(0.25 * blendAlpha / detail^2)``; 0.5 changes nothing."""
    squared = detail * detail
    if squared <= 0.0:
        return 1.0 if blend_alpha > 0.0 else 0.0
    return _saturate(0.25 * blend_alpha / squared)


def remap_wear(wear_alpha: float, start: float) -> float:
    """layerLib ``Layer_RemapWear``; ``start`` 0 leaves the value unchanged."""
    return _saturate((wear_alpha - start) / (1.0 - start))


def remap_start_for_shading_model(shading_model: int) -> float:
    if shading_model in (SHADING_PAINT, SHADING_CLEARCOAT_PAINT):
        return 1.0 - PAINT_PRIMER_START
    if shading_model == SHADING_CLOTH:
        return 1.0 - CLOTH_COMPLEMENT_START
    return 0.0


@dataclass(frozen=True)
class LayerWearParams:
    blend_map_path: str
    tiling: float
    falloff: float
    remap_start: float


def _authored_param(layer: Any, name: str) -> float | None:
    for param in (layer.resolved_material or {}).get("authored_public_params", []):
        if param.get("name") != name:
            continue
        try:
            return float(param.get("value"))
        except (TypeError, ValueError):
            return None
    return None


def layer_shading_model(layer: Any) -> int:
    """A layer's ``ShadingModel`` (``Layer.cfxb``; 0 when not authored)."""
    value = _authored_param(layer, "ShadingModel") if layer is not None else None
    return LAYER_DEFAULT_SHADING_MODEL if value is None else int(value)


def layer_wear_falloff(layer: Any) -> float:
    """A layer's ``WearDirtBlendFalloff`` (``Layer.cfxb``; 0.5 when not authored)."""
    value = _authored_param(layer, "WearDirtBlendFalloff")
    return LAYER_DEFAULT_WEAR_FALLOFF if value is None else value


def primary_layer_wear_params(layer: Any) -> LayerWearParams | None:
    """Wear inputs from a primary ``LayerManifestEntry``; None without a blend map."""
    if layer is None:
        return None
    blend_path = next(
        (
            getattr(slot, "export_path", None)
            for slot in layer.texture_slots
            if getattr(slot, "slot", None) == "TexSlot8" and getattr(slot, "export_path", None)
        ),
        None,
    )
    if blend_path is None:
        return None
    return LayerWearParams(
        blend_map_path=blend_path,
        tiling=layer.uv_tiling if layer.uv_tiling is not None else 1.0,
        falloff=layer_wear_falloff(layer),
        remap_start=remap_start_for_shading_model(layer_shading_model(layer)),
    )
