"""Principled inputs for an engine F0 (reflectance) colour.

Mirrors ``runtime.illum_utils.f0_to_principled`` node for node: the dielectric
IOR whose normal-incidence reflectance is the F0's strongest channel, a
Specular Tint that scales it back to the F0 colour, and a Specular IOR Level of
0.5 (no adjustment), or 0 when the F0 is black.
"""

from __future__ import annotations

from typing import Any

from ..illum_utils import F0_EPSILON, F0_MAX

ENGINE_F0_GROUP_NAME = "StarBreaker Engine F0"
ENGINE_F0_SIGNATURE = "engine_f0_v1"
ENGINE_F0_INPUTS = [("F0", "NodeSocketColor")]
ENGINE_F0_OUTPUTS = [("IOR", "NodeSocketFloat"), ("Specular Tint", "NodeSocketColor"), ("Specular Level", "NodeSocketFloat")]


def build_engine_f0_graph(nodes: Any, links: Any, group_input: Any, group_output: Any) -> None:
    def math(operation: str, *operands: Any) -> Any:
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        for index, operand in enumerate(operands):
            if isinstance(operand, (int, float)):
                node.inputs[index].default_value = float(operand)
            else:
                links.new(operand, node.inputs[index])
        return node.outputs[0]

    f0 = group_input.outputs[0]
    split = nodes.new("ShaderNodeSeparateColor")
    split.mode = "RGB"
    links.new(f0, split.inputs[0])
    strongest = math("MAXIMUM", math("MAXIMUM", split.outputs[0], split.outputs[1]), split.outputs[2])
    root = math("SQRT", math("MINIMUM", strongest, F0_MAX))
    links.new(math("DIVIDE", math("ADD", 1.0, root), math("SUBTRACT", 1.0, root)), group_output.inputs[0])

    scale = nodes.new("ShaderNodeVectorMath")
    scale.operation = "SCALE"
    links.new(f0, scale.inputs[0])
    links.new(math("DIVIDE", 1.0, math("MAXIMUM", strongest, F0_EPSILON)), scale.inputs["Scale"])
    links.new(scale.outputs[0], group_output.inputs[1])
    links.new(math("MULTIPLY", math("GREATER_THAN", strongest, F0_EPSILON), 0.5), group_output.inputs[2])


def ensure_engine_f0_group(importer: Any) -> Any:
    group_tree, group_input, group_output = importer._begin_runtime_shared_group(
        ENGINE_F0_GROUP_NAME, signature=ENGINE_F0_SIGNATURE, inputs=ENGINE_F0_INPUTS, outputs=ENGINE_F0_OUTPUTS)
    if group_tree.get("starbreaker_runtime_built_signature") != ENGINE_F0_SIGNATURE:
        build_engine_f0_graph(group_tree.nodes, group_tree.links, group_input, group_output)
        group_tree["starbreaker_runtime_built_signature"] = ENGINE_F0_SIGNATURE
    return group_tree
