"""LayerBlend_V2 glow, as GetLayerAttribs emits it.

``BlendLayers_BranchGradWear`` keeps the blended Albedo after the first layer
(``layer1_glowColour = attribs.Albedo * layerAlpha[0]``, where ``attribs`` then
holds layer 1 alone, already weighted by ``layerAlpha[0]``) and hands it on as
``attribs.Opacity``. ``GetLayerAttribs`` takes that as ``GlowColour`` (the
EmissiveMap instead when ``MISC_FLAG_USE_EMISSIVE_MAP`` is set) and adds
ShadeLib ``CalculateEmissive(GlowColour, materialGlow, objectGlow)`` =
``materialGlow * GlowColour`` (+ the instance's linked glow) to the emission:

    emission = 400 * Glow^2 * layerAlpha[0]^2 * lerp(base1, wear1, wear_1)

``layerAlpha[0]`` is the blend map's red channel (1 without ``%BLEND_MAP``);
``wear_1`` is layer 1's own wear alpha (``CalcBlendAlphaWithDetails`` with its
``WearDirtBlendFalloff``, then ``Layer_RemapWear`` by its shading model); the
base layer's colour has had ``Layer_ApplyLayerEffects`` (the HAL shift), the
wear layer's has not. The colour is taken before AO multiplies the Albedo. The
material's ``Emissive`` colour does not enter the shader. ``materialGlow`` is
``Glow`` as linear glow, ``400 * Glow^2`` (``material_glow_to_linear``), as for
Illum (``_illum_emission_strength``).

A layer 1 authored with an empty Path (``pathless_layers``) glows by the same rule: no layer file
means a white DiffRGB and no texture, so its colour is its tint (reference shot 07, Artimex Chairman's
Club: the face glows the layer tint (0.27, 0.014, 0), not the material's orange Emissive).

Not ported: the EmissiveMap (no LayerBlend_V2 material that authors Glow sets
``EmissiveMode`` 1), the instance's linked glow, and ``Emissive *= 1 -
dirtAmount`` (object dirt, which the add-on does not model).
"""

from __future__ import annotations

from typing import Any

from ..record_utils import _float_authored_attribute, material_glow_to_linear
from ..wear_utils import layer_shading_model, layer_wear_falloff, remap_start_for_shading_model
from .layer_blend_color import _color_mix, _layer_color, _set_input

GLOW_LABEL = "StarBreaker LayerBlend Glow"


def _first_layer_alpha(importer: Any, nodes: Any, submaterial: Any) -> Any:
    """``layerAlpha[0]``: the blend map's red channel (a socket), or 1.0 without ``%BLEND_MAP``."""
    tokens = {token.upper() for token in submaterial.decoded_feature_flags.tokens}
    if "BLEND_MAP" not in tokens:
        return 1.0
    mask = next((t for t in submaterial.texture_slots if t.role == "blend_mask" and t.export_path), None)
    image = importer._image_node(nodes, mask.export_path, x=-1800, y=-4300, is_color=False) if mask else None
    if image is None:
        return None
    image = importer._apply_uv_tiling(nodes, nodes.id_data.links, image,
        float(submaterial.public_params.get("BlendMapTiling", 1.0)), x=-2000, y=-4300)
    separate = nodes.new("ShaderNodeSeparateColor")
    separate.mode = "RGB"
    separate.label = GLOW_LABEL
    nodes.id_data.links.new(image.outputs[0], separate.inputs[0])
    return separate.outputs[0]


def _scale(nodes: Any, color: Any, factor: Any) -> Any:
    node = nodes.new("ShaderNodeVectorMath")
    node.operation = "SCALE"
    node.label = GLOW_LABEL
    links = nodes.id_data.links
    links.new(color, node.inputs[0])
    if isinstance(factor, float):
        node.inputs["Scale"].default_value = factor
    else:
        links.new(factor, node.inputs["Scale"])
    return node.outputs[0]


def _square(nodes: Any, value: Any) -> Any:
    node = nodes.new("ShaderNodeMath")
    node.operation = "MULTIPLY"
    node.label = GLOW_LABEL
    nodes.id_data.links.new(value, node.inputs[0])
    nodes.id_data.links.new(value, node.inputs[1])
    return node.outputs[0]


def apply_layer_blend_glow(importer: Any, nodes: Any, submaterial: Any, palette: Any, surface: Any, hal_shift=None) -> bool:
    """Drive ``surface``'s Emission Color and Strength from the material's Glow; False when it has none."""
    if submaterial.shader_family != "LayerBlend_V2":
        return False
    glow = _float_authored_attribute(submaterial, "Glow")
    if glow <= 0.0:
        return False
    indexed = {layer.name: layer for layer in submaterial.layer_manifest}
    pathless = {layer.name: layer for layer in getattr(submaterial, "pathless_layers", None) or ()}
    base = indexed.get("BaseLayer1") or pathless.get("BaseLayer1")
    wear = indexed.get("WearLayer1") or pathless.get("WearLayer1")
    if base is None:
        return False
    alpha = _first_layer_alpha(importer, nodes, submaterial)
    if alpha is None:
        return False
    color, _ = _layer_color(importer, nodes, base, palette, -4300, hal_shift)
    if wear is not None:
        wear_alpha = importer._layered_wear_factor_socket(
            nodes, nodes.id_data.links, submaterial, x=-1100, y=-4500,
            falloff=layer_wear_falloff(base),
            remap_start=remap_start_for_shading_model(layer_shading_model(base)),
        )
        if wear_alpha is not None:
            wear_color, _ = _layer_color(importer, nodes, wear, palette, -4700)
            color = _color_mix(nodes, wear_alpha, color, wear_color)
    if not isinstance(alpha, float):
        color = _scale(nodes, color, _square(nodes, alpha))
    _set_input(surface, "Emission Color", color)
    _set_input(surface, "Emission Strength", material_glow_to_linear(glow))
    return True
