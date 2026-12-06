"""LayerBlend_V2 layer colours, as the engine builds them.

Each layer carries its own Albedo and Reflectance (F0) (layerLib ``LayerAttribs``): ``UnpackLayer`` and
paletteLib ``LayerAttribs_ApplyTintsAndPalette`` fill them, ``BlendLayers_BranchGradWear`` sums the
layers by their stacked blend weights, and the lighting takes both colours as they are. There is no
metallic term: a metal is a layer with a dark Albedo and a bright, coloured Reflectance. The surface
gets Base Color = Albedo, Metallic 0 and the F0 colour, which the Runtime Principled group turns into
IOR, Specular Tint and level (``engine_f0``).
"""

from __future__ import annotations


def layer_finish_values(layer):
    """(diffuse, specular): the layer's authored Diffuse and Specular (DiffRGB / SpecRGB)."""
    snapshot = layer.layer_snapshot
    diffuse = tuple(float(v) for v in snapshot.get("diffuse", (1.0, 1.0, 1.0)))
    specular = tuple(float(v) for v in snapshot.get("specular", (.04, .04, .04)))
    return diffuse, specular


def layer_tint_mode(layer):
    params = getattr(layer, "resolved_material", {}).get("authored_public_params", [])
    return next((int(float(p["value"])) for p in params if p.get("name") == "TintMode"), 0)


def layer_tint_targets(layer):
    """(tints Albedo, tints Reflectance) for the layer's TintMode.

    Layer.cfxb declares the enum: Diffuse and Specular = 0, Diffuse only = 1, Specular only = 2. The
    shaders never branch on it; it decides what the engine folds into the layer's DiffRGB / SpecRGB and
    which of ApplyPaletteParams' tintDiffuse / tintSpecular bits it sets.
    """
    mode = layer_tint_mode(layer)
    return mode != 2, mode != 1


def _connect(node, target, value):
    if isinstance(value, (tuple, list)):
        target.default_value = (*value[:3], 1.0)
    elif isinstance(value, (int, float)):
        target.default_value = value
    else:
        node.id_data.links.new(value, target)


def _color_mix(nodes, factor, first, second, *, multiply=False):
    node = nodes.new("ShaderNodeMixRGB")
    node.blend_type = "MULTIPLY" if multiply else "MIX"
    node.label = "StarBreaker LayerBlend Color"
    for socket, value in zip(node.inputs, (factor, first, second)):
        _connect(node, socket, value)
    return node.outputs[0]


def _set_input(surface, name, value):
    """Drive one surface input with ``value``, dropping whatever was linked to it before."""
    target = surface.inputs[name]
    for link in list(getattr(target, "links", None) or ()):
        surface.id_data.links.remove(link)
    _connect(surface, target, value)


def _layer_color(importer, nodes, layer, palette, row, hal_shift=None):
    """(Albedo, Reflectance) of one layer: ``UnpackLayer`` after ``LayerAttribs_ApplyTintsAndPalette``."""
    diffuse, specular = layer_finish_values(layer)
    tints_albedo, tints_reflectance = layer_tint_targets(layer)
    tint = layer.tint_color if layer.tint_color is not None else (1.0, 1.0, 1.0)
    color = _color_mix(nodes, 1.0, diffuse, tint if tints_albedo else (1.0, 1.0, 1.0), multiply=True)
    if tints_reflectance:
        specular = tuple(s * t for s, t in zip(specular, tint))
    palette_specular = None
    if layer.palette_channel is not None and palette is not None:
        # ApplyPaletteParams: tintDiffuse tints the Albedo; tintSpecular replaces the layer specular.
        if tints_albedo:
            palette_color = importer._palette_color_socket(nodes, palette, layer.palette_channel.name, x=-1600, y=row)
            color = _color_mix(nodes, 1.0, color, palette_color, multiply=True)
        if tints_reflectance:
            palette_specular = importer._palette_specular_socket(
                nodes, palette, layer.palette_channel.name, x=-1600, y=row - 110)
    image = importer._image_node(nodes, layer.diffuse_export_path, x=-1400, y=row, is_color=True)
    if image is not None:
        importer._apply_uv_tiling(nodes, image.id_data.links, image,
            layer.uv_tiling if layer.uv_tiling is not None else 1.0, x=-1800, y=row)
        color = _color_mix(nodes, 1.0, color, image.outputs[0], multiply=True)
    reflectance = specular if palette_specular is None else palette_specular
    if hal_shift is not None:
        # Layer_ApplyLayerEffects: the HAL hue / luminance shift on Albedo and Reflectance, per layer.
        color = hal_shift(color)
        reflectance = hal_shift(reflectance)
    return color, reflectance


def _blend_layers(importer, nodes, layers, channels, palette, row, hal_shift=None):
    """(Albedo, Reflectance) of the four-layer stack.

    ``GetLayerAlpha`` gives layer i the weight blendMap[i] x (1 - the weights above it), layer 4 the
    rest, and ``LayerAttribs_MultiplyAdd`` sums Albedo and Reflectance by those weights: the same as
    lerping from layer 4 up to layer 1 by each layer's blend channel.
    """
    values = [_layer_color(importer, nodes, layer, palette, row - i * 220, hal_shift) if layer is not None else None for i, layer in enumerate(layers)]
    albedo, reflectance = values[3]
    for index in (2, 1, 0):
        if values[index] is None:
            continue
        albedo = _color_mix(nodes, channels[index], albedo, values[index][0])
        reflectance = _color_mix(nodes, channels[index], reflectance, values[index][1])
    return albedo, reflectance


def apply_layer_blend_color(importer, nodes, submaterial, palette, wear_factor, principled, hal_shift=None):
    if submaterial.shader_family != "LayerBlend_V2":
        return False
    indexed = {layer.name: layer for layer in submaterial.layer_manifest}
    base_layers = [indexed.get(f"BaseLayer{i}") for i in range(1, 5)]
    wear_layers = [indexed.get(f"WearLayer{i}") for i in range(1, 5)]
    if base_layers[0] is not None and all(layer is None for layer in base_layers[1:]):
        # One layer and no blend map: the engine shades BaseLayer1 alone, by the same rules.
        albedo, reflectance = _layer_color(importer, nodes, base_layers[0], palette, -2200, hal_shift)
        wear = None
        if wear_factor is not None and wear_layers[0] is not None:
            # Wear layers skip the HAL: BlendLayers_BranchGradWear runs Layer_ApplyLayerEffects on base layers only.
            wear = _layer_color(importer, nodes, wear_layers[0], palette, -3200)
    else:
        if base_layers[3] is None:
            return False
        mask = next((t for t in submaterial.texture_slots if t.role == "blend_mask" and t.export_path), None)
        if mask is None:
            return False
        image = importer._image_node(nodes, mask.export_path, x=-1800, y=-500, is_color=False)
        if image is None:
            return False
        separate = nodes.new("ShaderNodeSeparateColor")
        separate.mode = "RGB"
        separate.id_data.links.new(image.outputs[0], separate.inputs[0])
        importer._apply_uv_tiling(nodes, separate.id_data.links, image,
            float(submaterial.public_params.get("BlendMapTiling", 1.0)), x=-2000, y=-500)
        albedo, reflectance = _blend_layers(importer, nodes, base_layers, separate.outputs, palette, -2200, hal_shift)
        wear = None
        if wear_factor is not None and wear_layers[3] is not None:
            wear = _blend_layers(importer, nodes, wear_layers, separate.outputs, palette, -3200)
    if wear is not None:
        wear_albedo, wear_reflectance = wear
        albedo = _color_mix(nodes, wear_factor, albedo, wear_albedo)
        reflectance = _color_mix(nodes, wear_factor, reflectance, wear_reflectance)
    for name, value in (("Base Color", albedo), ("Metallic", 0.0), ("F0", reflectance), ("Use F0", 1.0)):
        _set_input(principled, name, value)
    return True
