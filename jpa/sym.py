"""Thin helpers over the symbolica Python API.

Only a small, stable part of the API is used: S (symbols), E (parsing), +-*/**,
.derivative, .expand, .together, .series, .evaluate, .to_latex and replacement.
Version differences handled here (checked against symbolica 3.0.3):
replacement is `replace` (older: `replace_all`); `evaluate` takes only the constants dict and
returns a complex number (older: constants and functions); built-in constants such as pi live
on `symbolica.Symbol` (older: `Expression`).
"""
from __future__ import annotations

import math

from symbolica import E, Expression, S

try:  # symbolica >= 3 keeps the built-in constants on `Symbol`
    from symbolica import Symbol as _Builtin
except ImportError:  # older releases
    _Builtin = Expression

# pi: use symbolica's built-in constant when available, otherwise a plain symbol.
PI = getattr(_Builtin, "PI", None) or getattr(Expression, "PI", None)
PI_IS_SYMBOL = PI is None
if PI_IS_SYMBOL:
    PI = S("pi")


def symbols(*names):
    return [S(n) for n in names]


def as_expr(v):
    if isinstance(v, Expression):
        return v
    return E(repr(v)) if not isinstance(v, str) else E(v)


def subs(expr, old, new):
    """Replace every occurrence of `old` (a symbol or pattern) by `new`."""
    new = as_expr(new)
    f = getattr(expr, "replace", None) or getattr(expr, "replace_all")
    return f(old, new)


def subs_many(expr, mapping: dict):
    for k, v in mapping.items():
        expr = subs(expr, k, v)
    return expr


def num(expr, values: dict) -> float:
    """Numerically evaluate with {symbol: float}."""
    consts = {k: float(v) for k, v in values.items()}
    if PI_IS_SYMBOL:
        consts.setdefault(PI, math.pi)
    try:
        val = expr.evaluate(consts)            # symbolica >= 3: constants only, returns complex
    except TypeError:
        val = expr.evaluate(consts, {})        # older: (constants, functions)
    return float(complex(val).real)


def taylor(expr, var, order):
    s = expr.series(var, 0, order)
    return s.to_expression() if hasattr(s, "to_expression") else s


def simplify(expr):
    """Common denominator + cancellation + expansion of the numerator."""
    return expr.together().expand() if hasattr(expr, "together") else expr.expand()


def is_zero(expr) -> bool:
    return str(simplify(expr)) == "0"


def latex(expr) -> str:
    s = expr.to_latex() if hasattr(expr, "to_latex") else str(expr)
    return s.strip().strip("$").strip()
