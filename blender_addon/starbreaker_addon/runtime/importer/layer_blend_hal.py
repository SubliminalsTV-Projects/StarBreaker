"""LayerBlend_V2 HAL hue / luminance shift, as ``Layer_ApplyComplementWearAndHAL`` applies it.

Mirrors ``runtime.hal_utils`` node for node. The ``StarBreaker LayerBlend HAL``
group takes a colour and the HAL shifts and returns the shifted colour; the LUT
is the exported 8 x 128 strip, read with two linear samples (the slices below
and above the colour's blue) blended by the blue's fraction, which is the
engine's trilinear lookup.
"""

from __future__ import annotations

from typing import Any

from ..hal_utils import HAL_LUM_MAX, HUE_LUT_DEPTH, HUE_LUT_EXPORT_PATH, HUE_LUT_RES

HAL_GROUP_NAME = "StarBreaker LayerBlend HAL"
HAL_SIGNATURE = "layer_blend_hal_v1"
HAL_INPUTS = [("Color", "NodeSocketColor"), ("Hue Shift", "NodeSocketFloat"), ("Lum Shift", "NodeSocketFloat")]
HAL_OUTPUTS = [("Color", "NodeSocketColor")]
HAL_LABEL = "StarBreaker LayerBlend HAL"


def build_hal_graph(nodes: Any, links: Any, group_input: Any, group_output: Any, lut_image: Any) -> None:
    def math(operation: str, *operands: Any) -> Any:
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        for index, operand in enumerate(operands):
            if isinstance(operand, (int, float)):
                node.inputs[index].default_value = float(operand)
            else:
                links.new(operand, node.inputs[index])
        return node.outputs[0]

    def vector(operation: str, first: Any, second: Any) -> Any:
        node = nodes.new("ShaderNodeVectorMath")
        node.operation = operation
        links.new(first, node.inputs[0])
        if isinstance(second, tuple):
            node.inputs[1].default_value = second
        else:
            links.new(second, node.inputs[1])
        return node.outputs[0]

    def mix(factor: Any, first: Any, second: Any) -> Any:
        node = nodes.new("ShaderNodeMixRGB")
        node.blend_type = "MIX"
        for socket, value in zip(node.inputs, (factor, first, second)):
            links.new(value, socket)
        return node.outputs[0]

    color, hue, lum = group_input.outputs[0], group_input.outputs[1], group_input.outputs[2]

    # colorWithLum = saturate(color * (lumShift * lumMax + (1 - lumMax)))
    factor = math("MULTIPLY_ADD", lum, HAL_LUM_MAX, 1.0 - HAL_LUM_MAX)
    scale = nodes.new("ShaderNodeVectorMath")
    scale.operation = "SCALE"
    links.new(color, scale.inputs[0])
    links.new(factor, scale.inputs["Scale"])
    with_lum = vector("MINIMUM", vector("MAXIMUM", scale.outputs[0], (0.0, 0.0, 0.0)), (1.0, 1.0, 1.0))

    split = nodes.new("ShaderNodeSeparateXYZ")
    links.new(with_lum, split.inputs[0])
    red, green, blue = split.outputs[0], split.outputs[1], split.outputs[2]

    # Texel x = R * 7, y = G * 7, z = B * 7 (+ 8 for a negative shift).
    rows = float(HUE_LUT_RES * HUE_LUT_DEPTH)
    u = math("MULTIPLY_ADD", red, (HUE_LUT_RES - 1) / HUE_LUT_RES, 0.5 / HUE_LUT_RES)
    y_centre = math("MULTIPLY_ADD", green, HUE_LUT_RES - 1.0, 0.5)
    half = math("MULTIPLY", math("LESS_THAN", hue, 0.0), float(HUE_LUT_RES))
    z = math("MULTIPLY", blue, HUE_LUT_RES - 1.0)
    z_low = math("FLOOR", z)
    z_high = math("MINIMUM", math("ADD", z_low, 1.0), HUE_LUT_RES - 1.0)
    z_fraction = math("SUBTRACT", z, z_low)

    def sample(slice_index: Any) -> Any:
        row = math("MULTIPLY_ADD", math("ADD", slice_index, half), float(HUE_LUT_RES), y_centre)
        combine = nodes.new("ShaderNodeCombineXYZ")
        links.new(u, combine.inputs[0])
        links.new(math("MULTIPLY_ADD", row, -1.0 / rows, 1.0), combine.inputs[1])
        image = nodes.new("ShaderNodeTexImage")
        image.label = HAL_LABEL
        image.interpolation = "Linear"
        image.extension = "EXTEND"
        image.image = lut_image
        links.new(combine.outputs[0], image.inputs[0])
        return image.outputs[0]

    looked_up = mix(z_fraction, sample(z_low), sample(z_high))
    links.new(mix(math("ABSOLUTE", hue), with_lum, looked_up), group_output.inputs[0])


def ensure_hal_group(importer: Any) -> Any | None:
    """The shared HAL group, or None when the package has no exported hue LUT."""
    import bpy

    resolved = importer.package.resolve_path(HUE_LUT_EXPORT_PATH)
    if resolved is None or not resolved.is_file():
        return None
    lut_image = bpy.data.images.load(str(resolved), check_existing=True)
    lut_image.colorspace_settings.name = "Non-Color"
    group_tree, group_input, group_output = importer._begin_runtime_shared_group(
        HAL_GROUP_NAME, signature=HAL_SIGNATURE, inputs=HAL_INPUTS, outputs=HAL_OUTPUTS)
    if group_tree.get("starbreaker_runtime_built_signature") != HAL_SIGNATURE:
        build_hal_graph(group_tree.nodes, group_tree.links, group_input, group_output, lut_image)
        group_tree["starbreaker_runtime_built_signature"] = HAL_SIGNATURE
    for node in group_tree.nodes:
        if node.bl_idname == "ShaderNodeTexImage":
            node.image = lut_image
    return group_tree


def hal_shift_sockets(importer: Any, nodes: Any, submaterial: Any) -> tuple[Any, Any, Any] | None:
    """(group, hue shift, lum shift) for a LayerBlend submaterial with a HAL map, else None.

    ``GetLayerAttribs``: hue shift = (HAL.r - 0.5) * 2, lum shift = HAL.b * 2.
    """
    hal = next((t for t in submaterial.texture_slots if t.role == "hal_control" and t.export_path), None)
    if hal is None:
        return None
    group = ensure_hal_group(importer)
    if group is None:
        return None
    image = importer._image_node(nodes, hal.export_path, x=-1800, y=-4600, is_color=False)
    if image is None:
        return None
    split = nodes.new("ShaderNodeSeparateColor")
    split.mode = "RGB"
    split.label = HAL_LABEL
    links = split.id_data.links
    links.new(image.outputs[0], split.inputs[0])

    def math(operation: str, value: Any, second: float, third: float | None = None) -> Any:
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        node.label = HAL_LABEL
        links.new(value, node.inputs[0])
        node.inputs[1].default_value = second
        if third is not None:
            node.inputs[2].default_value = third
        return node.outputs[0]

    hue = math("MULTIPLY_ADD", split.outputs[0], 2.0, -1.0)
    lum = math("MULTIPLY", split.outputs[2], 2.0)
    return group, hue, lum


def hal_shift(nodes: Any, hal: tuple[Any, Any, Any], color: Any) -> Any:
    """Run ``color`` (a socket or an RGB tuple) through the HAL group."""
    group, hue, lum = hal
    node = nodes.new("ShaderNodeGroup")
    node.node_tree = group
    node.label = HAL_LABEL
    links = node.id_data.links
    if isinstance(color, (tuple, list)):
        node.inputs[0].default_value = (*color[:3], 1.0)
    else:
        links.new(color, node.inputs[0])
    links.new(hue, node.inputs[1])
    links.new(lum, node.inputs[2])
    return node.outputs[0]
