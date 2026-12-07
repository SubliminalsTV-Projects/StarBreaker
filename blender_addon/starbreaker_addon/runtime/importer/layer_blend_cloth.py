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

from typing import Any, Callable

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


def _math(nodes: Any, operation: str, first: Any, second: Any, label: str = CLOTH_LABEL) -> Any:
    """``first <op> second``, folded when both are numbers."""
    if isinstance(first, float) and isinstance(second, float):
        return {"ADD": first + second, "SUBTRACT": first - second, "MULTIPLY": first * second}[operation]
    node = nodes.new("ShaderNodeMath")
    node.operation = operation
    node.label = label
    for target, source in zip(node.inputs, (first, second)):
        if isinstance(source, float):
            target.default_value = source
        else:
            nodes.id_data.links.new(source, target)
    return node.outputs[0]


def _blend_channels(importer: Any, nodes: Any, submaterial: Any, label: str) -> list[Any] | None:
    mask = next((t for t in submaterial.texture_slots if t.role == "blend_mask" and t.export_path), None)
    if mask is None:
        return None
    image = importer._image_node(nodes, mask.export_path, x=-1500, y=-2300, is_color=False)
    if image is None:
        return None
    image = importer._apply_uv_tiling(nodes, nodes.id_data.links, image,
        float(submaterial.public_params.get("BlendMapTiling", 1.0)), x=-1700, y=-2300)
    separate = nodes.new("ShaderNodeSeparateColor")
    separate.mode = "RGB"
    separate.label = label
    nodes.id_data.links.new(image.outputs[0], separate.inputs[0])
    return list(separate.outputs)


def layer_blend_amount_socket(
    importer: Any, nodes: Any, submaterial: Any, of_layer: Callable[[Any], float], label: str
) -> Any:
    """A per-layer attribute (``of_layer``, 0 or 1) as ``BlendLayers_BranchGradWear`` accumulates it.

    A socket, or a float when constant; None when no layer has it.
    """
    if submaterial.shader_family != "LayerBlend_V2":
        return None
    indexed = {layer.name: layer for layer in submaterial.layer_manifest}
    layers = [(indexed.get(f"BaseLayer{i}"), indexed.get(f"WearLayer{i}")) for i in range(1, 5)]
    if not any(of_layer(base) or of_layer(wear) for base, wear in layers):
        return None
    channels = _blend_channels(importer, nodes, submaterial, label)
    if channels is None:
        layers = layers[:1]
    amount: Any = 0.0
    remaining: Any = 1.0
    for index, (base, wear) in enumerate(layers):
        if channels is None:
            weight = 1.0
        elif index < 3:
            weight = _math(nodes, "MULTIPLY", channels[index], remaining, label)
            remaining = _math(nodes, "SUBTRACT", remaining, weight, label)
        else:
            weight = remaining
        base_value, wear_value = of_layer(base), of_layer(wear)
        term: Any = base_value
        if wear_value != base_value and base is not None:
            wear_alpha = importer._layered_wear_factor_socket(
                nodes, nodes.id_data.links, submaterial, x=-1100, y=-2300 - index * 200,
                falloff=layer_wear_falloff(base),
                remap_start=remap_start_for_shading_model(layer_shading_model(base)),
            )
            if wear_alpha is not None:
                term = _math(nodes, "ADD", base_value,
                             _math(nodes, "MULTIPLY", wear_alpha, wear_value - base_value, label), label)
        if term == 0.0:
            continue
        amount = _math(nodes, "ADD", amount, _math(nodes, "MULTIPLY", weight, term, label), label)
    return amount


def layer_blend_cloth_socket(importer: Any, nodes: Any, submaterial: Any) -> Any:
    """The per-pixel cloth amount (a socket, or a float when constant); None when no layer is cloth."""
    return layer_blend_amount_socket(importer, nodes, submaterial, _cloth, CLOTH_LABEL)


def add_amount_aov(nodes: Any, amount: Any, name: str, label: str, y: int) -> Any:
    """An AOV output named ``name`` carrying ``amount``; it feeds no shader."""
    aov = nodes.new("ShaderNodeOutputAOV")
    aov.aov_name = name
    aov.label = label
    aov.location = (600, y)
    value = aov.inputs["Value"]
    if isinstance(amount, float):
        value.default_value = amount
    else:
        nodes.id_data.links.new(amount, value)
    return aov


def apply_layer_blend_cloth(importer: Any, nodes: Any, submaterial: Any) -> Any:
    """Add the :data:`CLOTH_AOV` output for a LayerBlend_V2 material with cloth layers; returns the node."""
    amount = layer_blend_cloth_socket(importer, nodes, submaterial)
    if amount is None:
        return None
    return add_amount_aov(nodes, amount, CLOTH_AOV, CLOTH_LABEL, -2300)
