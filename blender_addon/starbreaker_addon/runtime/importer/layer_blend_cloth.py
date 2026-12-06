"""LayerBlend_V2 cloth amount, as the engine accumulates it.

A layer authored ``ShadingModel`` 4 is cloth (``layerLib`` ``LayerAttribs_Unpack``:
``attribs.Cloth = shadingModel == SHADING_CLOTH``). ``LayerBlend_V2``
``BlendLayers_BranchGradWear`` sums the layers front to back by the blend map
(``layerAlpha[i] = blendMap[i] * fPrevInvAlpha``, the fourth layer taking what is
left) and splits each layer between its base and wear layer by that layer's own
wear alpha (``CalcBlendAlphaWithDetails`` with the base layer's
``WearDirtBlendFalloff``, then ``Layer_RemapWear`` by the base layer's shading
model), accumulating ``Cloth`` with ``LayerAttribs_MultiplyAdd``:

    cloth = sum_i layerAlpha[i] * ((1 - wear_i) * baseCloth_i + wear_i * wearCloth_i)

Without a blend map only the first layer is drawn. A layer slot the material
leaves empty is not cloth, but still takes its share of the blend map.

``fragLib`` ``MaterialAttribs_WriteGBuffer`` lights a pixel with any cloth as
``LIGHTINGMODEL_CLOTH``, and the deferred pass (``TiledDeferredShadingCS``) lerps
each direct light's specular to the inverse-Gaussian sheen by this amount. Cycles
cannot evaluate that BRDF, so the amount is only exposed: an AOV output named
:data:`CLOTH_AOV`, which feeds no shader and leaves the render unchanged, for a
bake to read.
"""

from __future__ import annotations

from typing import Any

from ..wear_utils import (
    SHADING_CLOTH,
    layer_shading_model,
    layer_wear_falloff,
    remap_start_for_shading_model,
)

CLOTH_AOV = "SB Cloth Amount"
CLOTH_LABEL = "StarBreaker LayerBlend Cloth"


def _cloth(layer: Any) -> float:
    return 1.0 if layer is not None and layer_shading_model(layer) == SHADING_CLOTH else 0.0


def _math(nodes: Any, operation: str, first: Any, second: Any) -> Any:
    """``first <op> second``, folded when both are numbers."""
    if isinstance(first, float) and isinstance(second, float):
        return {"ADD": first + second, "SUBTRACT": first - second, "MULTIPLY": first * second}[operation]
    node = nodes.new("ShaderNodeMath")
    node.operation = operation
    node.label = CLOTH_LABEL
    for target, source in zip(node.inputs, (first, second)):
        if isinstance(source, float):
            target.default_value = source
        else:
            nodes.id_data.links.new(source, target)
    return node.outputs[0]


def _blend_channels(importer: Any, nodes: Any, submaterial: Any) -> list[Any] | None:
    mask = next((t for t in submaterial.texture_slots if t.role == "blend_mask" and t.export_path), None)
    if mask is None:
        return None
    image = importer._image_node(nodes, mask.export_path, x=-1500, y=-2300, is_color=False)
    if image is None:
        return None
    importer._apply_uv_tiling(nodes, nodes.id_data.links, image,
        float(submaterial.public_params.get("BlendMapTiling", 1.0)), x=-1700, y=-2300)
    separate = nodes.new("ShaderNodeSeparateColor")
    separate.mode = "RGB"
    separate.label = CLOTH_LABEL
    nodes.id_data.links.new(image.outputs[0], separate.inputs[0])
    return list(separate.outputs)


def layer_blend_cloth_socket(importer: Any, nodes: Any, submaterial: Any) -> Any:
    """The per-pixel cloth amount (a socket, or a float when constant); None when no layer is cloth."""
    if submaterial.shader_family != "LayerBlend_V2":
        return None
    indexed = {layer.name: layer for layer in submaterial.layer_manifest}
    layers = [(indexed.get(f"BaseLayer{i}"), indexed.get(f"WearLayer{i}")) for i in range(1, 5)]
    if not any(_cloth(base) or _cloth(wear) for base, wear in layers):
        return None
    channels = _blend_channels(importer, nodes, submaterial)
    if channels is None:
        layers = layers[:1]
    amount: Any = 0.0
    remaining: Any = 1.0
    for index, (base, wear) in enumerate(layers):
        if channels is None:
            weight = 1.0
        elif index < 3:
            weight = _math(nodes, "MULTIPLY", channels[index], remaining)
            remaining = _math(nodes, "SUBTRACT", remaining, weight)
        else:
            weight = remaining
        base_cloth, wear_cloth = _cloth(base), _cloth(wear)
        term: Any = base_cloth
        if wear_cloth != base_cloth and base is not None:
            wear_alpha = importer._layered_wear_factor_socket(
                nodes, nodes.id_data.links, submaterial, x=-1100, y=-2300 - index * 200,
                falloff=layer_wear_falloff(base),
                remap_start=remap_start_for_shading_model(layer_shading_model(base)),
            )
            if wear_alpha is not None:
                term = _math(nodes, "ADD", base_cloth, _math(nodes, "MULTIPLY", wear_alpha, wear_cloth - base_cloth))
        if term == 0.0:
            continue
        amount = _math(nodes, "ADD", amount, _math(nodes, "MULTIPLY", weight, term))
    return amount


def apply_layer_blend_cloth(importer: Any, nodes: Any, submaterial: Any) -> Any:
    """Add the :data:`CLOTH_AOV` output for a LayerBlend_V2 material with cloth layers; returns the node."""
    amount = layer_blend_cloth_socket(importer, nodes, submaterial)
    if amount is None:
        return None
    aov = nodes.new("ShaderNodeOutputAOV")
    aov.aov_name = CLOTH_AOV
    aov.label = CLOTH_LABEL
    aov.location = (600, -2300)
    value = aov.inputs["Value"]
    if isinstance(amount, float):
        value.default_value = amount
    else:
        nodes.id_data.links.new(amount, value)
    return aov
