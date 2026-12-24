"""Adapt generator expressions to pull-based iteration inside the guest."""

import ast


def _name(identifier):
    return ast.Name(id=identifier, ctx=ast.Load())


def _reduction(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("any", "all")
        and len(node.args) == 1
        and not isinstance(node.args[0], ast.Starred)
        and not node.keywords
    )


def _check_captures(node, guarded):
    # Per-item selectors cannot emulate Python's shared late-bound loop
    # cell in an escaping function. Avoid looking up the wrong video.
    targets = {
        n.id
        for g in node.generators
        for n in ast.walk(g.target)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    # Only the outermost iterable is evaluated before entering the loop.
    deferred = [node.elt, *(e for g in node.generators for e in g.ifs)]
    deferred.extend(g.iter for g in node.generators[1:])
    nodes = [n for expr in deferred for n in ast.walk(expr)]
    consumers = {n.args[0]: n for n in nodes if _reduction(n)}
    for n in nodes:
        if isinstance(n, ast.Lambda):
            args = n.args
            parameters = (
                *args.posonlyargs,
                *args.args,
                *args.kwonlyargs,
                args.vararg,
                args.kwarg,
            )
            bound = {a.arg for a in parameters if a is not None}
            body = n.body
        elif isinstance(n, ast.GeneratorExp):
            bound = set()
            body = n
        else:
            continue
        if any(
            isinstance(v, ast.Name)
            and isinstance(v.ctx, ast.Load)
            and v.id in targets - bound
            for v in ast.walk(body)
        ):
            if n in consumers:
                # An inner any/all is safe only when consumed immediately
                # by the actual built-in, not an arbitrary rebound function.
                guarded.add(consumers[n])
                continue
            raise NotImplementedError(
                "Capture loop variables with default arguments or use an explicit for loop"
            )


class _LazyExpressions(ast.NodeTransformer):
    def __init__(self):
        self.changed = False
        self.guarded = set()

    def visit_GeneratorExp(self, node):
        # Each selector consumes exactly one outer value. The one-element
        # comprehension preserves unpacking, filters and local target scope.
        # A second 'for' builds its own iterator only after the first matches.
        if any(isinstance(n, ast.NamedExpr) for n in ast.walk(node)):
            raise NotImplementedError(
                "Use an explicit for loop for assignments in generators"
            )
        _check_captures(node, self.guarded)
        self.generic_visit(node)
        self.changed = True
        value = node.elt
        for depth, gen in enumerate(reversed(node.generators)):
            if gen.is_async:
                raise NotImplementedError("Async generators are unavailable")
            item = "_pmm_item"
            single = ast.Tuple(elts=[_name(item)], ctx=ast.Load())
            step = ast.comprehension(
                target=gen.target, iter=single, ifs=gen.ifs, is_async=0
            )
            selector = ast.Lambda(
                args=ast.arguments(
                    posonlyargs=[],
                    args=[ast.arg(arg=item)],
                    vararg=None,
                    kwonlyargs=[],
                    kw_defaults=[],
                    kwarg=None,
                    defaults=[],
                ),
                body=ast.ListComp(elt=value, generators=[step]),
            )
            value = ast.Call(
                func=_name("_pmm_stream"),
                args=[gen.iter, selector, ast.Constant(value=bool(depth))],
                keywords=[],
            )
        return value

    def visit_Call(self, node):
        self.generic_visit(node)
        if _reduction(node):
            self.changed = True
            return ast.Call(
                func=_name("_pmm_reduce"),
                args=[
                    node.func,
                    node.args[0],
                    ast.Constant(value=node in self.guarded),
                ],
                keywords=[],
            )
        return node


def adapt_expressions(code, tree):
    """Lower only validated guest syntax. Nothing executes in the host."""
    transform = _LazyExpressions()
    transform.visit(tree)
    return ast.unparse(tree) if transform.changed else code


def source_line(frames, original, adapted):
    """Skip helper frames and map a normalized statement back to its input line."""
    frame = next(
        (f for f in reversed(frames) if f.filename != "<python-input-0>"), None
    )
    if frame is None or frame.filename != frames[0].filename:
        return None
    line = max(1, frame.line - 1)
    if original == adapted:
        return line

    # Rewriting expressions preserves the statement tree. Comments and
    # wrapped expressions can still change line numbers in unparsed code.
    def statements(source):
        return [
            n.lineno for n in ast.walk(ast.parse(source)) if isinstance(n, ast.stmt)
        ]

    mapping = dict(zip(statements(adapted), statements(original)))
    return mapping.get(line)
