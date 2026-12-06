"""LayerBlend_V2 iridescence (``%IRIDESCENCE``).

The shader samples a gradient texture (TexSlot5) with view-dependent UVs and scales the
reflectance by it (``iridescence.ApplyIridescence``)::

    tint = (gradient - 0.25) * IridescenceStrength * 3 + 1
    Reflectance = saturate(Reflectance * tint)

``CalcAnisotropicIridescenceUVs`` gives ``1 - |view - normal|`` per tangent axis: 1 face-on,
falling towards grazing. Blender has no tangent-space view vector here, so both axes use the
isotropic ``1 - sin(theta)``, scaled by IridescenceThicknessU / V as the shader does.
"""
from __future__ import annotations



def _connect(node, target, value):
    if isinstance(value, (tuple, list)):
        target.default_value = (*value[:3], 1.0)
    elif isinstance(value, (int, float)):
        target.default_value = value
    else:
        node.id_data.links.new(value, target)


def iridescence_inputs(submaterial):
    """(gradient export path, strength, thickness U, thickness V), or None."""
    if submaterial.shader_family != "LayerBlend_V2" or not submaterial.decoded_feature_flags.has_iridescence:
        return None
    slot = next((t for t in submaterial.texture_slots if t.role == "iridescence" and t.export_path), None)
    if slot is None:
        return None
    params = submaterial.public_params

    def param(name, default):
        try:
            return float(params.get(name, default))
        except (TypeError, ValueError):
            return default

    return slot.export_path, param("IridescenceStrength", 1.0), param("IridescenceThicknessU", 1.0), param("IridescenceThicknessV", 1.0)


def iridescence_tint_coefficients(strength):
    """(scale, offset) with tint = gradient * scale + offset, i.e. (gradient - 0.25) * strength * 3 + 1."""
    return strength * 3.0, 1.0 - 0.75 * strength


def _source(socket):
    if socket.is_linked:
        return socket.links[0].from_socket
    value = socket.default_value
    return tuple(value)[:3] if hasattr(value, "__len__") else float(value)


def _math(nodes, operation, a, b, *, clamp=False):
    node = nodes.new("ShaderNodeMath")
    node.operation = operation
    node.use_clamp = clamp
    _connect(node, node.inputs[0], a)
    _connect(node, node.inputs[1], b)
    return node.outputs[0]


def _mix(nodes, factor, first, second, *, multiply=False, clamp=False):
    node = nodes.new("ShaderNodeMixRGB")
    node.blend_type = "MULTIPLY" if multiply else "MIX"
    node.use_clamp = clamp
    node.label = "StarBreaker Iridescence"
    for socket, value in zip(node.inputs, (factor, first, second)):
        _connect(node, socket, value)
    return node.outputs[0]


def apply_layer_blend_iridescence(importer, nodes, submaterial, principled):
    inputs = iridescence_inputs(submaterial)
    if inputs is None:
        return False
    path, strength, thickness_u, thickness_v = inputs
    image = importer._image_node(nodes, path, x=-1800, y=-1500, is_color=True)
    if image is None:
        return False
    if hasattr(image, "extension"):
        image.extension = "EXTEND"
    links = image.id_data.links

    # 1 - sin(theta), from LayerWeight Facing (1 - |N.V| at Blend 0.5).
    weight = nodes.new("ShaderNodeLayerWeight")
    weight.inputs["Blend"].default_value = 0.5
    cos_theta = _math(nodes, "SUBTRACT", 1.0, weight.outputs["Facing"], clamp=True)
    sin_theta = _math(nodes, "SQRT", _math(nodes, "SUBTRACT", 1.0, _math(nodes, "MULTIPLY", cos_theta, cos_theta), clamp=True), 0.0)
    lookup = _math(nodes, "SUBTRACT", 1.0, sin_theta, clamp=True)
    uv = nodes.new("ShaderNodeCombineXYZ")
    _connect(uv, uv.inputs[0], _math(nodes, "MULTIPLY", lookup, thickness_u))
    _connect(uv, uv.inputs[1], _math(nodes, "MULTIPLY", lookup, thickness_v))
    links.new(uv.outputs[0], image.inputs["Vector"])

    # tint = (gradient - 0.25) * strength * 3 + 1
    tint = nodes.new("ShaderNodeVectorMath")
    tint.operation = "MULTIPLY_ADD"
    links.new(image.outputs[0], tint.inputs[0])
    scale, offset = iridescence_tint_coefficients(strength)
    tint.inputs[1].default_value = (scale,) * 3
    tint.inputs[2].default_value = (offset,) * 3
    tint_out = tint.outputs[0]

    use_f0 = principled.inputs.get("Use F0") if hasattr(principled.inputs, "get") else None
    if use_f0 is not None and float(use_f0.default_value) >= 0.5:
        # Engine F0 model: Reflectance is the F0 input; Reflectance = saturate(Reflectance * tint).
        f0 = _source(principled.inputs["F0"])
        _connect(principled, principled.inputs["F0"], _mix(nodes, 1.0, f0, tint_out, multiply=True, clamp=True))
        return True
    # Metal reflectance is the Base Color; a dielectric's is the Specular Tint.
    metallic = _source(principled.inputs["Metallic"])
    base = _source(principled.inputs["Base Color"])
    _connect(principled, principled.inputs["Base Color"],
             _mix(nodes, metallic, base, _mix(nodes, 1.0, base, tint_out, multiply=True, clamp=True)))
    specular = _source(principled.inputs["Specular Tint"])
    _connect(principled, principled.inputs["Specular Tint"],
             _mix(nodes, metallic, _mix(nodes, 1.0, specular, tint_out, multiply=True), specular))
    return True
