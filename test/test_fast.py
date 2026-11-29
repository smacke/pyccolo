# -*- coding: utf-8 -*-
import ast
import sys
import warnings
from typing import Dict, Tuple

import pytest

import pyccolo.fast as fast
from pyccolo._fast.fast_ast import FastAst


@pytest.mark.parametrize("helpers", [fast, FastAst], ids=["module", "class"])
@pytest.mark.parametrize("inherit_location", [False, True])
@pytest.mark.parametrize(
    "name, args, kwargs, expected",
    [
        ("Str", ("text",), {}, "text"),
        ("Str", (), {"s": "text"}, "text"),
        ("Str", (), {"s": ""}, ""),
        ("Str", (), {"value": "text"}, "text"),
        ("Num", (42,), {}, 42),
        ("Num", (), {"n": 42}, 42),
        ("Num", (), {"n": 0}, 0),
        ("Num", (), {"n": -1.5}, -1.5),
        ("Num", (), {"n": 2j}, 2j),
        ("Num", (), {"value": 42}, 42),
        ("Bytes", (b"text",), {}, b"text"),
        ("Bytes", (), {"s": b"text"}, b"text"),
        ("Bytes", (), {"s": b""}, b""),
        ("Bytes", (), {"value": b"text"}, b"text"),
        ("NameConstant", (None,), {}, None),
        ("NameConstant", (), {"value": None}, None),
        ("NameConstant", (), {"value": True}, True),
        ("NameConstant", (), {"value": False}, False),
        ("Ellipsis", (), {}, Ellipsis),
        ("Constant", (None,), {}, None),
        ("Constant", (), {"value": False}, False),
        ("Constant", (), {"value": "text"}, "text"),
        ("Constant", (), {"value": b"text"}, b"text"),
        ("Constant", (), {"value": 42}, 42),
        ("Constant", (), {"value": 2j}, 2j),
        ("Constant", (), {"value": Ellipsis}, Ellipsis),
        ("Constant", (), {"value": (1, "text", None)}, (1, "text", None)),
        ("Constant", (), {"value": frozenset({1, 2})}, frozenset({1, 2})),
    ],
)
def test_constant_constructors(
    helpers: object,
    inherit_location: bool,
    name: str,
    args: Tuple[object, ...],
    kwargs: Dict[str, object],
    expected: object,
) -> None:
    if sys.version_info < (3, 8) and (
        name == "Constant" or "value" in kwargs and name in ("Str", "Num", "Bytes")
    ):
        pytest.skip("Constant compilation requires Python 3.8+")
    source = ast.parse("result = (\n    'original'\n)").body[0].value
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        if inherit_location:
            with fast.location_of(source):
                node = getattr(helpers, name)(*args, **kwargs)
        else:
            node = getattr(helpers, name)(*args, **kwargs)

    if sys.version_info >= (3, 8):
        assert type(node) is ast.Constant
        assert node.value == expected
        assert type(node.value) is type(expected)
        assert "s" not in vars(node)
        assert "n" not in vars(node)
    if inherit_location:
        for attr in source._attributes:
            assert getattr(node, attr, None) == getattr(source, attr, None)
    else:
        assert not hasattr(node, "lineno")
    expression = ast.fix_missing_locations(ast.Expression(body=node))
    result = eval(compile(expression, "<fast-constant>", "eval"))
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize("name", ["Str", "Bytes", "Constant"])
@pytest.mark.parametrize("positional_kind", [False, True])
def test_constant_kind_and_explicit_location(name: str, positional_kind: bool) -> None:
    if sys.version_info < (3, 8):
        pytest.skip("Constant kind requires Python 3.8+")
    value = b"text" if name == "Bytes" else "text"
    kwargs = {"lineno": 2, "col_offset": 4, "end_lineno": 2, "end_col_offset": 10}
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        if positional_kind:
            node = getattr(fast, name)(value, "u", **kwargs)
        else:
            value_field = "value" if name == "Constant" else "s"
            node = getattr(fast, name)(**{value_field: value}, kind="u", **kwargs)
    assert node.value == value
    assert node.kind == "u"
    for attr, expected in kwargs.items():
        assert getattr(node, attr) == expected


def test_nested_constant_locations_restore_after_exception() -> None:
    outer = ast.parse("'outer'").body[0].value
    inner = ast.parse("\n  # comment\n'inner'").body[0].value
    with fast.location_of(outer):
        with pytest.raises(RuntimeError):
            with fast.location_of(inner):
                assert fast.Str("inner").lineno == inner.lineno
                raise RuntimeError("leave inner location")
        assert fast.Num(42).lineno == outer.lineno
    assert not hasattr(fast.NameConstant(None), "lineno")
