"""Topologically order ONNX graphs, including lexical captures in subgraphs."""
from onnx import AttributeProto


def child_graphs(node):
    for attribute in node.attribute:
        if attribute.type==AttributeProto.GRAPH:
            yield attribute.g
        elif attribute.type==AttributeProto.GRAPHS:
            yield from attribute.graphs


def local_inputs(graph):
    return ({item.name for item in graph.input} | {item.name for item in graph.initializer}
            | {item.values.name for item in graph.sparse_initializer})


def captures(graph):
    defined=local_inputs(graph) | {name for node in graph.node for name in node.output if name}
    used={name for node in graph.node for name in node.input if name} | {item.name for item in graph.output}
    for node in graph.node:
        for child in child_graphs(node):used.update(captures(child))
    return used-defined


def order_graph(graph, outer=()):
    produced={name for node in graph.node for name in node.output if name}
    available=(set(outer)-produced) | local_inputs(graph)
    pending=list(graph.node); ordered=[]
    while pending:
        remaining=[]
        for node in pending:
            dependencies={name for name in node.input if name}
            for child in child_graphs(node):dependencies.update(captures(child))
            if not dependencies <= available:
                remaining.append(node)
                continue
            for child in child_graphs(node):order_graph(child,available)
            ordered.append(node)
            available.update(name for name in node.output if name)
        if len(remaining)==len(pending):
            raise ValueError('Graph has an unresolved input or dependency cycle: '+remaining[0].name)
        pending=remaining
    graph.ClearField('node');graph.node.extend(ordered)
