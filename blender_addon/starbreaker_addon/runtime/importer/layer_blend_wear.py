"""LayerBlend_V2 wear, as GetLayerAttribs and BlendLayers_BranchGradWear compute it.

``GetLayerAttribs`` samples the material's ``WearMap`` (TexSlot11, "Wear (Curvature)" in
LayerBlendParams) at ``baseTC``, with no tiling, and takes

    wearAmt = saturate(objectWear - wear)

where ``wear`` is ``CalculateVertexWear(wearDirtAO.x)`` (vertex colour red x 0.95) under
``%WEAR_DIRT_AO_VERTEX`` and 0 otherwise. There is no ``WearBlendBase`` and no vertex-alpha term:
both belong to HardSurface (``wear_utils``). ``BlendLayers_BranchGradWear`` then gives each layer
its own alpha,

    blendAlpha_i = Layer_RemapWear(CalcBlendAlphaWithDetails(wearMap, wearAmt, falloff_i), model_i)

with the base layer's ``WearDirtBlendFalloff`` and shading model, and weighs base layer i by
``layerAlpha[i] * (1 - blendAlpha_i)`` and wear layer i by ``layerAlpha[i] * blendAlpha_i``.
``CalcBlendAlpha`` is 0 everywhere at ``wearAmt`` 0, so an unworn object shows no wear.

The add-on reuses the ``StarBreaker Wear Input`` group's ``CalcBlendAlpha`` and remap: Wear Blend
Base 0, no vertex colours, and ``wearAmt`` fed in as the Instance Wear. ``objectWear`` is the scene's
wear strength, or, with the scene's Geometry Wear toggle (default off), each object's authored
geometry ``Wear`` (DataCore ``SGeometryDataParams.Wear``, scene.json ``geometry_wear``), read per
object through an Attribute node. That the engine feeds that value to ``instData`` wear is an
inference from the data (the Geist's gender nodes carry ``Wear="0.15"``), not engine code. The
vertex colour is a BYTE_COLOR attribute, read through the sRGB curve, so the raw byte is recovered
first (as ``layer_blend_ao`` does for the blue channel).

Not ported: the wear detail map (``GetAlphaBlendDetailMaps`` samples the engine's
``WearDirtFrostDetailMap`` x16 when the object has wear) and the paint primer term of
``Layer_ApplyLayerEffects``, which scales a Paint layer's share of ``decalAmount``.
"""

from __future__ import annotations

from typing import Any

from ..constants import PROP_GEOMETRY_WEAR
from ..node_utils import _input_socket, _output_socket, _refresh_group_node_sockets
from ..wear_utils import VERTEX_WEAR_SCALE, layer_shading_model, layer_wear_falloff, remap_start_for_shading_model
from .layer_blend_ao import _channel, _srgb_encode

WEAR_LABEL = "StarBreaker LayerBlend Wear"


def _math(nodes: Any, operation: str, first: Any, second: Any = 0.0, *, clamp: bool = False) -> Any:
    node = nodes.new("ShaderNodeMath")
    node.operation = operation
    node.use_clamp = clamp
    node.label = WEAR_LABEL
    for target, value in zip(node.inputs, (first, second)):
        if isinstance(value, (int, float)):
            target.default_value = value
        else:
            node.id_data.links.new(value, target)
    return node.outputs[0]


def wear_map_texture(submaterial: Any) -> Any:
    """The material's ``WearMap`` (TexSlot11), or None."""
    return next((t for t in submaterial.texture_slots if t.slot == "TexSlot11" and t.export_path), None)


def wear_amount(importer: Any, nodes: Any, submaterial: Any) -> Any:
    """``wearAmt``: a float, or a socket (vertex wear, or the per-object geometry wear)."""
    if importer._geometry_wear_enabled():
        # objectWear from each object's geometry Wear (scene.json ``geometry_wear``), behind a toggle.
        attribute = nodes.new("ShaderNodeAttribute")
        attribute.attribute_type = "OBJECT"
        attribute.attribute_name = PROP_GEOMETRY_WEAR
        attribute.label = WEAR_LABEL
        object_wear = attribute.outputs["Fac"]
    else:
        object_wear = importer._wear_strength()
    tokens = {t.upper() for t in submaterial.decoded_feature_flags.tokens}
    if "WEAR_DIRT_AO_VERTEX" not in tokens:
        if isinstance(object_wear, float):
            return max(0.0, min(1.0, object_wear))
        return _math(nodes, "MULTIPLY", object_wear, 1.0, clamp=True)
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_name = "Color"
    attribute.label = WEAR_LABEL
    vertex_red = _srgb_encode(nodes, _channel(nodes, attribute.outputs[0], 0))
    vertex_wear = _math(nodes, "MULTIPLY", vertex_red, VERTEX_WEAR_SCALE)
    return _math(nodes, "SUBTRACT", object_wear, vertex_wear, clamp=True)


def layer_wear_alpha(
    importer: Any,
    nodes: Any,
    submaterial: Any,
    *,
    x: int,
    y: int,
    falloff: float,
    remap_start: float,
    amount: Any = None,
) -> Any:
    """One layer's ``blendAlpha``; None when it is 0 everywhere (no wear map, or ``wearAmt`` 0)."""
    texture = wear_map_texture(submaterial)
    if texture is None:
        return None
    if amount is None:
        amount = wear_amount(importer, nodes, submaterial)
    if isinstance(amount, float) and amount <= 0.0:
        return None
    image = importer._image_node(nodes, texture.export_path, x=x - 220, y=y, is_color=False)
    if image is None:
        return None
    links = nodes.id_data.links
    group = nodes.new("ShaderNodeGroup")
    group.node_tree = importer._ensure_runtime_wear_input_group()
    _refresh_group_node_sockets(group)
    group.location = (x, y)
    group.label = WEAR_LABEL
    importer._set_socket_default(_input_socket(group, "Blend Falloff"), falloff)
    importer._set_socket_default(_input_socket(group, "Wear Blend Base"), 0.0)
    importer._set_socket_default(_input_socket(group, "Use Vertex Colors"), 0.0)
    importer._set_socket_default(_input_socket(group, "Remap Start"), remap_start)
    importer._set_socket_default(_input_socket(group, "Use Damage"), 0.0)
    instance = _input_socket(group, "Instance Wear")
    if isinstance(amount, float):
        importer._set_socket_default(instance, amount)
    else:
        links.new(amount, instance)
    importer._link_group_input(links, image.outputs[0], group, "Blend Map")
    return _output_socket(group, "Wear Factor")


def layer_wear_alphas(importer: Any, nodes: Any, submaterial: Any) -> list[Any] | None:
    """``blendAlpha`` for BaseLayer1-4 (each by its own falloff and model); None when nothing wears."""
    if submaterial.shader_family != "LayerBlend_V2" or wear_map_texture(submaterial) is None:
        return None
    amount = wear_amount(importer, nodes, submaterial)
    indexed = {layer.name: layer for layer in submaterial.layer_manifest}
    alphas = []
    for index in range(4):
        base = indexed.get(f"BaseLayer{index + 1}")
        alphas.append(None if base is None else layer_wear_alpha(
            importer, nodes, submaterial, x=-1100, y=-5000 - index * 200,
            falloff=layer_wear_falloff(base),
            remap_start=remap_start_for_shading_model(layer_shading_model(base)),
            amount=amount,
        ))
    return alphas if any(alpha is not None for alpha in alphas) else None


def stacked_wear(nodes: Any, alphas: list[Any], channels: list[Any] | None) -> Any:
    """``1 - decalAmount`` = sum_i layerAlpha[i] * blendAlpha_i (``GetLayerAlpha`` weights, front to back).

    ``decalAmount`` sums the base layers' weights ``layerAlpha[i] * (1 - blendAlpha_i)``; the layer
    weights sum to 1. Without ``%BLEND_MAP`` (``channels`` None) layer 1 has all the weight.
    """
    if channels is None:
        return alphas[0]
    total: Any = 0.0
    remaining: Any = 1.0
    for index, alpha in enumerate(alphas):
        if index < 3:
            weight = _math(nodes, "MULTIPLY", channels[index], remaining)
            remaining = _math(nodes, "SUBTRACT", remaining, weight)
        else:
            weight = remaining
        if alpha is not None:
            total = _math(nodes, "ADD", total, _math(nodes, "MULTIPLY", weight, alpha))
    return total
