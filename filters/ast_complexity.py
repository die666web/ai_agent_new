from __future__ import annotations

import ast


class ComplexityError(ValueError):
    pass


def _max_depth(node: ast.AST, depth: int = 0) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return depth
    return max(_max_depth(child, depth + 1) for child in children)


def enforce_complexity(formula: str, max_depth: int, max_nodes: int) -> ast.AST:
    tree = ast.parse(formula, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        raise ComplexityError(f"AST node count {len(nodes)} exceeds max {max_nodes}")
    depth = _max_depth(tree)
    if depth > max_depth:
        raise ComplexityError(f"AST depth {depth} exceeds max {max_depth}")
    return tree
