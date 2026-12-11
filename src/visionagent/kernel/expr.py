"""安全表达式求值（绝不使用 eval）。

支持的工作流表达式：
    ${steps.detect.outputs.labels}
    ${params.conf * 2}
    ${len(steps.scan.outputs.images) > 0}
    ${'ok' if steps.train.metrics.map50 > 0.5 else 'bad'}

语法限制（AST 白名单）：
    - 字面量、名字、mapping 属性访问、下标、切片
    - 算术 / 比较 / 布尔 / 三元
    - list/tuple/dict 字面量
    - 少量白名单函数：len min max sum abs round int float str bool sorted any all
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Mapping

from .errors import ExpressionError

_EXPR_RE = re.compile(r"\$\{([^{}]*)\}")
_MAX_NODES = 200

_ALLOWED_FUNCS: dict[str, Any] = {
    "len": len,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "sorted": sorted,
    "any": any,
    "all": all,
    "list": list,
    "dict": dict,
    "json_dumps": lambda v: json.dumps(v, ensure_ascii=False, default=str),
}

_ALLOWED_NODES = (
    ast.Expression, ast.Constant, ast.Name, ast.Load, ast.Attribute, ast.Subscript,
    ast.Slice, ast.Tuple, ast.List, ast.Dict, ast.BinOp, ast.UnaryOp, ast.BoolOp,
    ast.Compare, ast.IfExp, ast.Call, ast.keyword,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Not,
    ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.In, ast.NotIn, ast.Is, ast.IsNot,
)


class _AttrDict(dict):
    """只允许 key 访问的只读视图，避免 `__class__` 之类逃逸。"""

    def __getattr__(self, item: str) -> Any:
        if item.startswith("_"):
            raise AttributeError(item)
        try:
            return self[item]
        except KeyError:
            raise AttributeError(f"字段 {item!r} 不存在，可用：{', '.join(sorted(self.keys())) or '（空）'}")


def wrap_scope(scope: Mapping[str, Any]) -> dict[str, Any]:
    return {k: _wrap(v) if isinstance(v, Mapping) else v for k, v in scope.items()}


def _wrap(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _AttrDict({k: (_wrap(v) if isinstance(v, (Mapping, list, tuple)) else v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_wrap(v) for v in value)
    return value


def _check_nodes(tree: ast.AST) -> None:
    count = 0
    for node in ast.walk(tree):
        count += 1
        if count > _MAX_NODES:
            raise ExpressionError("表达式过于复杂")
        if not isinstance(node, _ALLOWED_NODES):
            raise ExpressionError(f"表达式含不允许的语法：{type(node).__name__}")


def _eval(node: ast.AST, scope: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval(node.body, scope)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in scope:
            return scope[node.id]
        if node.id in _ALLOWED_FUNCS:
            return _ALLOWED_FUNCS[node.id]
        lowered = node.id.lower()
        if lowered in ("true", "false"):
            return lowered == "true"
        if lowered in ("null", "none"):
            return None
        raise ExpressionError(f"变量 {node.id!r} 不存在，可用：{', '.join(sorted(scope))}")
    if isinstance(node, ast.Attribute):
        base = _eval(node.value, scope)
        if node.attr.startswith("_"):
            raise ExpressionError(f"禁止访问私有属性 {node.attr!r}")
        if isinstance(base, Mapping):
            try:
                return base[node.attr]
            except KeyError:
                raise ExpressionError(
                    f"字段 {node.attr!r} 不存在，可用：{', '.join(sorted(base.keys())) or '（空）'}"
                )
        raise ExpressionError(f"{type(base).__name__} 不支持属性访问 .{node.attr}")
    if isinstance(node, ast.Subscript):
        base = _eval(node.value, scope)
        key = node.slice
        if isinstance(key, ast.Slice):
            return base[slice(
                _eval(key.lower, scope) if key.lower else None,
                _eval(key.upper, scope) if key.upper else None,
                _eval(key.step, scope) if key.step else None,
            )]
        k = _eval(key, scope)
        try:
            return base[k]
        except (KeyError, IndexError, TypeError):
            raise ExpressionError(f"下标取值失败：{k!r} 不在 {type(base).__name__}")
    if isinstance(node, (ast.List, ast.Tuple)):
        vals = [_eval(e, scope) for e in node.elts]
        return vals if isinstance(node, ast.List) else tuple(vals)
    if isinstance(node, ast.Dict):
        return {_eval(k, scope): _eval(v, scope) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left, scope), _eval(node.right, scope)
        op = type(node.op)
        if op is ast.Pow:
            if isinstance(right, (int, float)) and abs(right) > 8:
                raise ExpressionError("幂运算指数过大")
            if isinstance(left, (int, float)) and abs(left) > 10**6:
                raise ExpressionError("幂运算底数过大")
        if op is ast.Mult:
            if isinstance(left, (str, bytes, list, tuple)) and isinstance(right, int):
                if right > 10000 or len(left) * max(0, right) > 100_000:
                    raise ExpressionError("序列重复次数过大")
            elif isinstance(right, (str, bytes, list, tuple)) and isinstance(left, int):
                if left > 10000 or len(right) * max(0, left) > 100_000:
                    raise ExpressionError("序列重复次数过大")
        if op is ast.Mod and isinstance(left, (str, bytes)):
            raise ExpressionError("禁止对字符串使用 % 格式化运算")
        try:
            if op is ast.Add:
                return left + right
            if op is ast.Sub:
                return left - right
            if op is ast.Mult:
                return left * right
            if op is ast.Div:
                return left / right
            if op is ast.FloorDiv:
                return left // right
            if op is ast.Mod:
                return left % right
            if op is ast.Pow:
                return left ** right
        except Exception as exc:
            raise ExpressionError(f"运算失败：{exc}")
        raise ExpressionError(f"不支持的运算符 {op.__name__}")
    if isinstance(node, ast.UnaryOp):
        v = _eval(node.operand, scope)
        if isinstance(node.op, ast.Not):
            return not v
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        raise ExpressionError("不支持的一元运算")
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            result: Any = True
            for e in node.values:
                result = _eval(e, scope)
                if not result:
                    return result
            return result
        result = False
        for e in node.values:
            result = _eval(e, scope)
            if result:
                return result
        return result
    if isinstance(node, ast.Compare):
        left = _eval(node.left, scope)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval(comp, scope)
            ok = {
                ast.Eq: lambda a, b: a == b,
                ast.NotEq: lambda a, b: a != b,
                ast.Lt: lambda a, b: a < b,
                ast.LtE: lambda a, b: a <= b,
                ast.Gt: lambda a, b: a > b,
                ast.GtE: lambda a, b: a >= b,
                ast.In: lambda a, b: a in b,
                ast.NotIn: lambda a, b: a not in b,
                ast.Is: lambda a, b: a is b,
                ast.IsNot: lambda a, b: a is not b,
            }[type(op)](left, right)
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return _eval(node.body if _eval(node.test, scope) else node.orelse, scope)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ExpressionError("只允许调用白名单函数（不支持方法调用）")
        fn = _ALLOWED_FUNCS.get(node.func.id)
        if fn is None:
            raise ExpressionError(f"函数 {node.func.id!r} 不在白名单")
        args = [_eval(a, scope) for a in node.args]
        kwargs = {kw.arg: _eval(kw.value, scope) for kw in node.keywords if kw.arg}
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            raise ExpressionError(f"调用 {node.func.id} 失败：{exc}")
    raise ExpressionError(f"不支持的表达式节点 {type(node).__name__}")


def evaluate(expr: str, scope: Mapping[str, Any]) -> Any:
    src = expr.strip()
    if src.startswith("${") and src.endswith("}") and _EXPR_RE.fullmatch(src):
        src = src[2:-1]
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"表达式语法错误：{expr!r}（{exc.msg}）")
    _check_nodes(tree)
    try:
        return _eval(tree, scope)
    except ExpressionError:
        raise
    except Exception as exc:
        raise ExpressionError(f"表达式求值失败：{expr!r} → {exc}")


def contains_expr(value: Any) -> bool:
    if isinstance(value, str):
        return "${" in value
    if isinstance(value, dict):
        return any(contains_expr(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_expr(v) for v in value)
    return False


def resolve(value: Any, scope: Mapping[str, Any]) -> Any:
    """递归解析：整值引用保留原类型，字符串内插转 str。"""
    if isinstance(value, str):
        matches = list(_EXPR_RE.finditer(value))
        if not matches:
            return value
        whole = value.strip()
        if len(matches) == 1 and matches[0].group(0) == whole:
            return evaluate(matches[0].group(1), scope)
        out = []
        last = 0
        for m in matches:
            out.append(value[last:m.start()])
            out.append(str(evaluate(m.group(1), scope)))
            last = m.end()
        out.append(value[last:])
        return "".join(out)
    if isinstance(value, dict):
        return {k: resolve(v, scope) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, scope) for v in value]
    if isinstance(value, tuple):
        return tuple(resolve(v, scope) for v in value)
    return value


def extract_step_refs(value: Any) -> set[str]:
    """从字符串表达式中提取 `steps.<id>` 引用，用于自动推断依赖。"""
    refs: set[str] = set()
    if isinstance(value, str):
        for m in _EXPR_RE.finditer(value):
            for r in re.finditer(r"\bsteps\.([a-z][a-z0-9_]*)\b", m.group(1)):
                refs.add(r.group(1))
    elif isinstance(value, dict):
        for v in value.values():
            refs |= extract_step_refs(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            refs |= extract_step_refs(v)
    return refs


def extract_output_refs(value: Any) -> set[tuple[str, str]]:
    """提取 `steps.<id>.outputs.<port>` 引用，用于端口类型校验。"""
    refs: set[tuple[str, str]] = set()
    if isinstance(value, str):
        for m in _EXPR_RE.finditer(value):
            for r in re.finditer(
                r"\bsteps\.([a-z][a-z0-9_]*)\.outputs\.([a-z][a-z0-9_]*)\b", m.group(1)
            ):
                refs.add((r.group(1), r.group(2)))
    elif isinstance(value, dict):
        for v in value.values():
            refs |= extract_output_refs(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            refs |= extract_output_refs(v)
    return refs
