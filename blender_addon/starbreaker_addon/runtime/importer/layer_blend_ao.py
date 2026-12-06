"""LayerBlend_V2 ambient occlusion, as GetLayerAttribs applies it.

``AO = HueAoLumMap.g``, multiplied by the vertex colour's blue channel when the
material declares ``%WEAR_DIRT_AO_VERTEX``; then ``Albedo *= AO`` and
``Reflectance *= AO``. The vertex colour is a BYTE_COLOR attribute, which
Blender reads through the sRGB curve, so the raw byte is recovered first.
Reflectance is the surface's F0 when it takes one (``Use F0`` = 1, set by
``layer_blend_color``), else its Specular Tint.
"""

from __future__ import annotations


AO_LABEL = "StarBreaker LayerBlend AO"


def _connect(node, target, value):
    if isinstance(value, (int, float, tuple, list)):
        target.default_value = value
    else:
        node.id_data.links.new(value, target)


def _math(nodes, operation, first, second=0.0):
    node = nodes.new("ShaderNodeMath")
    node.operation = operation
    node.label = AO_LABEL
    _connect(node, node.inputs[0], first)
    _connect(node, node.inputs[1], second)
    return node.outputs[0]


def _channel(nodes, color, index):
    separate = nodes.new("ShaderNodeSeparateColor")
    separate.mode = "RGB"
    separate.label = AO_LABEL
    _connect(separate, separate.inputs[0], color)
    return separate.outputs[index]


def _srgb_encode(nodes, value):
    low = _math(nodes, "MULTIPLY", value, 12.92)
    high = _math(nodes, "SUBTRACT", _math(nodes, "MULTIPLY", _math(nodes, "POWER", value, 1.0 / 2.4), 1.055), 0.055)
    is_low = _math(nodes, "LESS_THAN", value, 0.0031308)
    return _math(nodes, "ADD", _math(nodes, "MULTIPLY", low, is_low),
        _math(nodes, "MULTIPLY", high, _math(nodes, "SUBTRACT", 1.0, is_low)))


def _multiply_input(nodes, surface, name, factor):
    target = surface.inputs[name]
    node = nodes.new("ShaderNodeMixRGB")
    node.blend_type = "MULTIPLY"
    node.label = AO_LABEL
    node.inputs[0].default_value = 1.0
    if target.is_linked:
        link = target.links[0]
        source = link.from_socket
        surface.id_data.links.remove(link)
        _connect(node, node.inputs[1], source)
    else:
        node.inputs[1].default_value = tuple(target.default_value)
    _connect(node, node.inputs[2], factor)
    surface.id_data.links.new(node.outputs[0], target)


def reflectance_input(surface):
    """The surface input that holds Reflectance: F0 under the engine F0 model, else Specular Tint."""
    use_f0 = surface.inputs.get("Use F0") if hasattr(surface.inputs, "get") else None
    return "F0" if use_f0 is not None and float(use_f0.default_value) >= 0.5 else "Specular Tint"


def apply_layer_blend_ao(importer, nodes, submaterial, surface):
    if submaterial.shader_family != "LayerBlend_V2":
        return False
    tokens = {t.upper() for t in submaterial.decoded_feature_flags.tokens}
    ao = None
    hal = next((t for t in submaterial.texture_slots if t.role == "hal_control" and t.export_path), None)
    image = importer._image_node(nodes, hal.export_path, x=-1800, y=-4600, is_color=False) if hal else None
    if image is not None:
        ao = _channel(nodes, image.outputs[0], 1)
    if "WEAR_DIRT_AO_VERTEX" in tokens:
        attribute = nodes.new("ShaderNodeAttribute")
        attribute.attribute_name = "Color"
        attribute.label = AO_LABEL
        vertex_ao = _srgb_encode(nodes, _channel(nodes, attribute.outputs[0], 2))
        ao = vertex_ao if ao is None else _math(nodes, "MULTIPLY", ao, vertex_ao)
    if ao is None:
        return False
    _multiply_input(nodes, surface, "Base Color", ao)
    _multiply_input(nodes, surface, reflectance_input(surface), ao)
    return True
