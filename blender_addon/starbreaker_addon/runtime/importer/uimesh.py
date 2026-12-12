"""UIMesh (a holographic HUD layer: helmet visor glows, the Odyssey skull veil), as the 4.10.3 shader draws it.

The engine draws it forward, with no depth write, as an alpha-over of an unpremultiplied color
(``dst * (1 - a) + rgb * a``). Per pixel:

    b   = pow(saturate((1 - |N.V| - InnerAngle) / (OuterAngle - InnerAngle)), 1 / Gradient)
    a   = sqrt(saturate(lerp(InnerAlpha^2, (OuterAlpha * n^OuterNoisePower)^2, b))) * Opacity * base.a
    rgb = lerp(sqrt(Diffuse * base.rgb), sqrt(OuterColor), b)^2 * Glow

``base`` is the material's TexSlot1 at its TexMod tiling (UV0); a material without TexSlot1 takes 1. The same
terms as the StarWear viewer's ``uimesh.js``. ``n`` is the engine's ``grain_bayer_mul``, sampled in screen space
and moved every frame, so a still takes its average: ``OuterAlpha * E[n^OuterNoisePower]`` over the red channel
of the texture the exporter writes (``NOISE_EXPORT_PATH``). INFERRED: the player sees the average
(the engine's TAA accumulates it); the average is exact while InnerAlpha is 0, and close while either term is
small. The Emissive color is not used. Shadow rays pass through (forward, no depth write). Back faces are
culled unless the material is two-sided.

Not ported: the pixel grid (TexSlot17, PixelGridTiling), interference, ping, the object tint, the TexMod
rotation and offset, the far-plane tint, ViewingAngle and fog.
"""

from __future__ import annotations

from typing import Any, Sequence

from ..node_utils import _input_socket, _output_socket, _refresh_group_node_sockets
from ..record_utils import _authored_attribute_string, _authored_attribute_triplet, _resolve_public_param_default
from .node_math import NodeMath

UIMESH_GROUP = "StarBreaker Runtime UIMesh"
UIMESH_SIGNATURE = "uimesh_v1"

# Written by the exporter (crate ``pipeline::textures::UI_NOISE_EXPORT``).
NOISE_EXPORT_PATH = "Engine/EngineAssets/ScreenSpace/grain_bayer_mul.png"


def noise_mean(values: Sequence[float], power: float) -> float:
    """E[n^power] over the noise texture's red values ``n`` (0..1)."""
    p = max(power, 0.0)
    return sum(v ** p for v in values) / len(values)


def _noise_values(importer: Any) -> list[float] | None:
    """The red channel of the exported screen noise (raw, 0..1), or None when the export lacks it."""
    if not hasattr(importer, "_uimesh_noise_values"):
        resolved = importer.package.resolve_path(NOISE_EXPORT_PATH)
        values = None
        if resolved is not None and resolved.is_file():
            image = importer._load_image_for_color_space(str(resolved), is_color=False)
            values = list(image.pixels)[0::4] or None
        else:
            print(f"StarBreaker: {NOISE_EXPORT_PATH} not in the export: UIMesh outer alpha drawn without its noise")
        importer._uimesh_noise_values = values
    return importer._uimesh_noise_values


def _param(submaterial: Any, name: str, default: float) -> float:
    value = _resolve_public_param_default(submaterial, name)
    return float(value) if isinstance(value, float) else default


def _color_param(submaterial: Any, name: str) -> tuple[float, float, float, float]:
    value = _resolve_public_param_default(submaterial, name)
    return (*value[:3], 1.0) if isinstance(value, tuple) else (0.0, 0.0, 0.0, 1.0)


def base_texture(submaterial: Any) -> tuple[str | None, tuple[float, float]]:
    """TexSlot1's export path and its TexMod (TileU, TileV); (1, 1) without a TexMod."""
    texture = next((t for t in submaterial.texture_slots if t.slot == "TexSlot1" and t.export_path), None)
    if texture is None:
        return None, (1.0, 1.0)
    scale = (texture.texture_transform or {}).get("scale")
    if isinstance(scale, (list, tuple)) and len(scale) == 2:
        return texture.export_path, (float(scale[0]), float(scale[1]))
    return texture.export_path, (1.0, 1.0)


def build_uimesh_material(importer: Any, material: Any, submaterial: Any, plan: Any) -> None:
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (600, 0)
    group = nodes.new("ShaderNodeGroup")
    group.node_tree = _ensure_uimesh_group(importer)
    _refresh_group_node_sockets(group)
    group.location = (300, 0)
    group.label = "StarBreaker UIMesh"

    def put(name: str, value: Any) -> None:
        _input_socket(group, name).default_value = value

    path, (tile_u, tile_v) = base_texture(submaterial)
    image = importer._image_node(nodes, path, x=0, y=0, is_color=True) if path else None
    if image is not None:
        # baseUV * (TileU, TileV), in the engine's top-down v
        coords = nodes.new("ShaderNodeTexCoord")
        coords.location = (-500, 0)
        mapping = nodes.new("ShaderNodeMapping")
        mapping.location = (-300, 0)
        mapping.vector_type = "POINT"
        mapping.inputs["Scale"].default_value = (tile_u, tile_v, 1.0)
        mapping.inputs["Location"].default_value = (0.0, 1.0 - tile_v, 0.0)
        links.new(coords.outputs["UV"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], image.inputs["Vector"])
        links.new(image.outputs["Color"], _input_socket(group, "Base Color"))
        links.new(image.outputs["Alpha"], _input_socket(group, "Base Alpha"))

    alpha_config = submaterial.raw.get("alpha_config") or {}
    opacity = alpha_config.get("opacity")
    if opacity is None:
        opacity = _authored_attribute_string(submaterial, "Opacity")
    glow = _authored_attribute_string(submaterial, "Glow")
    if glow is None:
        glow = (submaterial.raw.get("emissive") or {}).get("strength")
    diffuse = _authored_attribute_triplet(submaterial, "Diffuse") or (1.0, 1.0, 1.0)
    put("Diffuse", (*diffuse, 1.0))
    put("Outer Color", _color_param(submaterial, "outercolor"))
    put("Opacity", float(opacity) if opacity is not None else 1.0)
    put("Glow", float(glow) if glow is not None else 1.0)
    put("Inner Alpha", _param(submaterial, "inneralpha", 0.0))
    outer_alpha = _param(submaterial, "outeralpha", 0.0)
    noise = _noise_values(importer)
    put("Outer Alpha", outer_alpha * (noise_mean(noise, _param(submaterial, "outernoisepower", 0.0)) if noise else 1.0))
    put("Inner Angle", _param(submaterial, "innerangle", 0.0))
    put("Outer Angle", _param(submaterial, "outerangle", 1.0))
    put("Gradient", _param(submaterial, "gradient", 1.0))
    put("Cull Back Faces", 0.0 if alpha_config.get("two_sided") else 1.0)

    links.new(_output_socket(group, "Shader"), output.inputs[0])
    importer._configure_material(material, blend_method=plan.blend_method, shadow_method=plan.shadow_method)


def _ensure_uimesh_group(importer: Any) -> Any:
    tree, group_in, group_out = importer._begin_runtime_shared_group(
        UIMESH_GROUP,
        signature=UIMESH_SIGNATURE,
        inputs=[
            ("Base Color", "NodeSocketColor"),
            ("Base Alpha", "NodeSocketFloat"),
            ("Diffuse", "NodeSocketColor"),
            ("Outer Color", "NodeSocketColor"),
            ("Opacity", "NodeSocketFloat"),
            ("Glow", "NodeSocketFloat"),
            ("Inner Alpha", "NodeSocketFloat"),
            ("Outer Alpha", "NodeSocketFloat"),
            ("Inner Angle", "NodeSocketFloat"),
            ("Outer Angle", "NodeSocketFloat"),
            ("Gradient", "NodeSocketFloat"),
            ("Cull Back Faces", "NodeSocketFloat"),
        ],
        outputs=[("Shader", "NodeSocketShader")],
    )
    if tree.get("starbreaker_runtime_built_signature") == UIMESH_SIGNATURE:
        return tree
    for name, value in (("Base Color", (1.0, 1.0, 1.0, 1.0)), ("Base Alpha", 1.0), ("Diffuse", (1.0, 1.0, 1.0, 1.0)),
                        ("Opacity", 1.0), ("Glow", 1.0), ("Outer Angle", 1.0), ("Gradient", 1.0),
                        ("Cull Back Faces", 1.0)):
        tree.interface.items_tree[name].default_value = value
    nodes, links = tree.nodes, tree.links
    g = NodeMath(nodes, links)
    inp = lambda name: _output_socket(group_in, name)  # noqa: E731
    geometry = nodes.new("ShaderNodeNewGeometry")

    def saturate(value: Any) -> Any:
        return g.math("MAXIMUM", g.math("MINIMUM", value, 1.0), 0.0)

    def per_channel(op: str, value: Any) -> Any:
        return g.join(*(g.math(op, c) for c in g.split(value)))

    # b = pow(saturate((1 - |N.V| - InnerAngle) / (OuterAngle - InnerAngle)), 1 / Gradient)
    n_dot_v = g.math("ABSOLUTE", g.vec("DOT_PRODUCT", _output_socket(geometry, "Incoming"), _output_socket(geometry, "Normal")))
    ramp = g.math("DIVIDE", g.math("SUBTRACT", g.math("SUBTRACT", 1.0, n_dot_v), inp("Inner Angle")),
                  g.math("MAXIMUM", g.math("SUBTRACT", inp("Outer Angle"), inp("Inner Angle")), 1e-4))
    b = g.math("POWER", saturate(ramp), g.math("DIVIDE", 1.0, g.math("MAXIMUM", inp("Gradient"), 1e-4)))

    # a = sqrt(saturate(lerp(InnerAlpha^2, OuterAlpha^2, b))) * Opacity * base.a
    inner = g.math("MULTIPLY", inp("Inner Alpha"), inp("Inner Alpha"))
    outer = g.math("MULTIPLY", inp("Outer Alpha"), inp("Outer Alpha"))
    alpha = g.math("SQRT", saturate(g.lerp(inner, outer, b)))
    alpha = g.math("MULTIPLY", g.math("MULTIPLY", alpha, inp("Opacity")), inp("Base Alpha"), clamp=True)

    # rgb = lerp(sqrt(Diffuse * base.rgb), sqrt(OuterColor), b)^2 * Glow
    near = per_channel("SQRT", g.vec("MULTIPLY", inp("Diffuse"), inp("Base Color")))
    color = g.vlerp(near, per_channel("SQRT", inp("Outer Color")), b)
    color = g.scale(g.vec("MULTIPLY", color, color), inp("Glow"))

    emission = nodes.new("ShaderNodeEmission")
    links.new(color, _input_socket(emission, "Color"))
    _input_socket(emission, "Strength").default_value = 1.0
    behind = nodes.new("ShaderNodeBsdfTransparent")
    over = nodes.new("ShaderNodeMixShader")
    links.new(alpha, over.inputs[0])
    links.new(behind.outputs[0], over.inputs[1])
    links.new(emission.outputs[0], over.inputs[2])

    # culled back faces and shadow rays see nothing
    light_path = nodes.new("ShaderNodeLightPath")
    culled = g.math("MULTIPLY", _output_socket(geometry, "Backfacing"), inp("Cull Back Faces"))
    hidden = g.math("MAXIMUM", culled, _output_socket(light_path, "Is Shadow Ray"))
    nothing = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(hidden, mix.inputs[0])
    links.new(over.outputs[0], mix.inputs[1])
    links.new(nothing.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], group_out.inputs["Shader"])

    tree["starbreaker_runtime_built_signature"] = UIMESH_SIGNATURE
    return tree
