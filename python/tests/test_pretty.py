# mypy: disable-error-code="empty-body"
from __future__ import annotations

import math
from collections.abc import Callable
from copy import copy
from functools import partial
from typing import TYPE_CHECKING, ClassVar

import pytest

from egglog import *
from egglog.declarations import EGraphDecl

if TYPE_CHECKING:
    from egglog.runtime import RuntimeExpr


class A(Expr):
    V: ClassVar[A]

    def __init__(self) -> None: ...
    @classmethod
    def cls_method(cls) -> A: ...
    def method(self) -> A: ...
    def __neg__(self) -> A: ...
    def __add__(self, other: A) -> A: ...
    def __getitem__(self, key: A) -> A: ...
    def __call__(self) -> A: ...
    def __delitem__(self, key: A) -> None: ...
    def __setitem__(self, key: A, value: A) -> None: ...
    @property
    def prop(self) -> A: ...

    def __sub__(self, other: A) -> A: ...
    def __mul__(self, other: A) -> A: ...
    def __truediv__(self, other: A) -> A: ...
    def __floordiv__(self, other: A) -> A: ...
    def __mod__(self, other: A) -> A: ...
    def __pow__(self, other: A) -> A: ...
    def __lshift__(self, other: A) -> A: ...
    def __rshift__(self, other: A) -> A: ...

    def __and__(self, other: A) -> A: ...
    def __xor__(self, other: A) -> A: ...
    def __lt__(self, other: A) -> A: ...
    def __le__(self, other: A) -> A: ...
    def __gt__(self, other: A) -> A: ...
    def __ge__(self, other: A) -> A: ...
    def __eq__(self, other: A) -> A: ...  # type: ignore[override]
    def __ne__(self, other: A) -> A: ...  # type: ignore[override]
    def __getattr__(self, name: StringLike) -> A: ...

    def __pos__(self) -> A: ...
    def __invert__(self) -> A: ...
    def __round__(self) -> A: ...
    def __abs__(self) -> A: ...
    def __trunc__(self) -> A: ...
    def __floor__(self) -> A: ...
    def __ceil__(self) -> A: ...


class Box(Expr):
    def __init__(self, vec: Vec[A] = Vec[A].empty()) -> None: ...


class Wrapper(Expr):
    def __init__(self, box: Box) -> None: ...


@function
def f(x: A) -> A: ...


@function
def g() -> A: ...


@function
def h() -> A: ...


@function
def p() -> i64: ...


@function
def has_default(x: A = A()) -> A: ...


@function
def higher_order(x: Callable[[A], A]) -> A: ...


@function
def binary(x: A, y: A) -> A: ...


del_a = A()
del del_a[g()]

del_del_a = copy(del_a)
del del_del_a[h()]

del_del_a_two = copy(del_a)
del del_del_a_two[A()]

setitem_a = A()
setitem_a[g()] = h()

b = constant("b", A)
c_i64 = constant("c_i64", i64)
rel = relation("rel", A)


@function
def my_very_long_function_name() -> A: ...


long_line = (
    my_very_long_function_name()
    + my_very_long_function_name()
    + my_very_long_function_name()
    + my_very_long_function_name()
)

r = ruleset(name="r")

bo = back_off(ban_length=5)
bo_persistent = back_off(ban_length=5).persistent()


class BadRepr:
    def __repr__(self) -> str:
        return "&&&"


PARAMS = [
    # expression function calls
    pytest.param(A(), "A()", id="init"),
    pytest.param(f(A()), "f(A())", id="call"),
    pytest.param(A.cls_method(), "A.cls_method()", id="class method"),
    pytest.param(A().method(), "A().method()", id="instance method"),
    pytest.param(-A(), "-A()", id="unary operator"),
    pytest.param(A() + g(), "A() + g()", id="binary operator"),
    pytest.param(A()[g()], "A()[g()]", id="getitem"),
    pytest.param(A()(), "A()()", id="call"),
    pytest.param(del_a, "_A_1 = A()\ndel _A_1[g()]\n_A_1", id="delitem"),
    pytest.param(setitem_a, "_A_1 = A()\n_A_1[g()] = h()\n_A_1", id="setitem"),
    pytest.param(del_a + del_a, "_A_1 = A()\ndel _A_1[g()]\n_A_1 + _A_1", id="existing de-duplicate"),
    pytest.param(del_del_a, "_A_1 = A()\ndel _A_1[g()]\ndel _A_1[h()]\n_A_1", id="re-use variable"),
    pytest.param(
        del_del_a + del_del_a_two,
        """_A_1 = A()
del _A_1[g()]
_A_2 = copy(_A_1)
del _A_2[h()]
_A_3 = copy(_A_1)
del _A_3[A()]
_A_2 + _A_3""",
        id="copy name",
    ),
    pytest.param(b, "b", id="constant"),
    pytest.param(A.V, "A.V", id="class variable"),
    pytest.param(A().prop, "A().prop", id="property"),
    pytest.param(ne(A()).to(g()), "ne(A()).to(g())", id="ne"),
    pytest.param(has_default(A()), "has_default()", id="has default"),
    pytest.param(
        rewrite(long_line).to(long_line),
        "_A_1 = my_very_long_function_name() + my_very_long_function_name() + my_very_long_function_name() + my_very_long_function_name()\nrewrite(_A_1).to(_A_1)",
        id="wrap long line",
    ),
    pytest.param(A() - A(), "A() - A()", id="subtraction"),
    pytest.param(A() * A(), "A() * A()", id="multiplication"),
    pytest.param(A() / A(), "A() / A()", id="division"),
    pytest.param(A() // A(), "A() // A()", id="floor division"),
    pytest.param(A() % A(), "A() % A()", id="modulus"),
    pytest.param(A() ** A(), "A() ** A()", id="exponentiation"),
    pytest.param(A() << A(), "A() << A()", id="left shift"),
    pytest.param(A() >> A(), "A() >> A()", id="right shift"),
    pytest.param(A() & A(), "A() & A()", id="and"),
    pytest.param(A() ^ A(), "A() ^ A()", id="xor"),
    pytest.param(A() < A(), "A() < A()", id="less than"),
    pytest.param(A() <= A(), "A() <= A()", id="less than or equal"),
    pytest.param(A() > A(), "A() > A()", id="greater than"),
    pytest.param(A() >= A(), "A() >= A()", id="greater than or equal"),
    pytest.param(A() == A(), "A() == A()", id="equal"),
    pytest.param(A() != A(), "A() != A()", id="not equal"),
    pytest.param(A().foo, "A().foo", id="getattr"),
    pytest.param(A().__getattr__(String("a") + "b"), 'A().__getattr__(join("a", "b"))', id="getattr expr"),
    pytest.param(+A(), "+A()", id="pos"),
    pytest.param(~A(), "~A()", id="invert"),
    pytest.param(round(A()), "round(A())", id="round"),
    pytest.param(abs(A()), "abs(A())", id="abs"),
    pytest.param(math.trunc(A()), "trunc(A())", id="trunc"),
    pytest.param(math.floor(A()), "floor(A())", id="floor"),
    pytest.param(math.ceil(A()), "ceil(A())", id="ceil"),
    # primitives
    pytest.param(Unit(), "Unit()", id="unit"),
    pytest.param(Bool(True), "Bool(True)", id="bool"),
    pytest.param(i64(42), "i64(42)", id="i64"),
    pytest.param(f64(42.1), "f64(42.1)", id="f64"),
    pytest.param(String("hello"), 'String("hello")', id="string"),
    pytest.param(PyObject("hi"), 'PyObject("hi")', id="pyobject"),
    pytest.param(PyObject(BadRepr()), 'PyObject(eval("&&&"))', id="pyobject-invalid-str"),
    pytest.param(var("x", A), "x", id="variable"),
    # commands
    pytest.param(rewrite(g()).to(h(), A()), "rewrite(g()).to(h(), A())", id="rewrite"),
    pytest.param(rule(g()).then(h()), "rule(g()).then(h())", id="rule"),
    # Actions
    pytest.param(expr_action(A()), "A()", id="action"),
    pytest.param(set_(p()).to(i64(1)), "set_(p()).to(i64(1))", id="set"),
    pytest.param(union(g()).with_(h()), "union(g()).with_(h())", id="union"),
    pytest.param(let("x", A()), 'let("x", A())', id="let"),
    pytest.param(expr_action(A()), "A()", id="expr action"),
    pytest.param(delete(p()), "delete(p())", id="delete"),
    pytest.param(panic("oh no"), 'panic("oh no")', id="panic"),
    # Fact
    pytest.param(expr_fact(A()), "A()", id="expr fact"),
    pytest.param(eq(g()).to(h()), "eq(g()).to(h())", id="eq"),
    # Ruleset
    pytest.param(ruleset(rewrite(g()).to(h())), "ruleset(rewrite(g()).to(h()))", id="ruleset"),
    # Schedules
    pytest.param(r, 'ruleset(name="r")', id="ruleset with name"),
    pytest.param(r.saturate(), 'ruleset(name="r").saturate()', id="saturate"),
    pytest.param(r * 10, 'ruleset(name="r") * 10', id="repeat"),
    pytest.param(r + r, 'ruleset(name="r") + ruleset(name="r")', id="sequence"),
    pytest.param(seq(r, r, r), 'seq(ruleset(name="r"), ruleset(name="r"), ruleset(name="r"))', id="seq"),
    pytest.param(run(r, h()), 'run(ruleset(name="r"), h())', id="run"),
    pytest.param(run(None, h()), "run(None, h())", id="default run with until"),
    pytest.param(
        run(None, h(), scheduler=bo),
        "run(None, h(), scheduler=back_off(ban_length=5))",
        id="default run with scheduler",
    ),
    pytest.param(
        run(r, h(), scheduler=bo),
        'run(ruleset(name="r"), h(), scheduler=back_off(ban_length=5))',
        id="run with scheduler",
    ),
    pytest.param(
        bo.scope(run(r, scheduler=bo)),
        '_scheduler_1 = back_off(ban_length=5)\n_scheduler_1.scope(run(ruleset(name="r"), scheduler=_scheduler_1))',
        id="scoped scheduler",
    ),
    pytest.param(bo_persistent, "back_off(ban_length=5).persistent()", id="persistent scheduler"),
    # Functions
    pytest.param(f, "f", id="function"),
    pytest.param(A().method, "A().method", id="method"),
    # lambda
    pytest.param(higher_order(lambda x: A() + x), "higher_order(lambda x: A() + x)", id="lambda"),
    # partial
    pytest.param(higher_order(partial(binary, A())), "higher_order(partial(binary, A()))", id="partial"),
    pytest.param(higher_order(lambda x: f(b)), "higher_order(lambda x: f(b))", id="partial-lambda"),
]


@pytest.mark.parametrize(("x", "s"), PARAMS)
def test_str(x: RuntimeExpr, s: str) -> None:
    assert str(x) == s


@pytest.mark.parametrize(
    ("eval_mode", "option"),
    [
        ("seminaive", ""),
        ("naive", ', eval_mode="naive"'),
        ("unsafe-seminaive", ', eval_mode="unsafe-seminaive"'),
    ],
)
def test_rule_eval_mode_pretty_round_trip(eval_mode: RuleEvalMode, option: str) -> None:
    original = rule(rel(g()), name="mode rule", eval_mode=eval_mode).then(rel(h()))
    rendered = f'rule(rel(g()), name="mode rule"{option}).then(rel(h()))'

    assert str(original) == rendered
    assert eval(rendered, globals()).decl == original.decl


def test_rule_no_decomp_pretty_round_trip() -> None:
    original = rule(rel(g()), name="no decomp rule", no_decomp=True).then(rel(h()))
    rendered = 'rule(rel(g()), name="no decomp rule", no_decomp=True).then(rel(h()))'

    assert str(original) == rendered
    assert eval(rendered, globals()).decl == original.decl


FREEZE_PARAMS = [
    pytest.param((A(),), "EGraph(A()).freeze()", id="freeze add"),
    pytest.param((b,), "EGraph(b).freeze()", id="freeze constant"),
    pytest.param((set_(p()).to(i64(1)),), "EGraph(set_(p()).to(i64(1))).freeze()", id="freeze set"),
    pytest.param((set_(c_i64).to(i64(1)),), "EGraph(set_(c_i64).to(i64(1))).freeze()", id="freeze constant set"),
    pytest.param((union(g()).with_(h()),), "EGraph(union(g()).with_(h())).freeze()", id="freeze union"),
    pytest.param((rel(g()),), "EGraph(rel(g())).freeze()", id="freeze relation"),
    pytest.param((g(), subsume(g())), "EGraph(subsume(g())).freeze()", id="freeze subsume"),
    pytest.param((g(), set_cost(g(), 10)), "EGraph(set_cost(g(), 10)).freeze()", id="freeze set cost"),
]


@pytest.mark.parametrize(("actions", "s"), FREEZE_PARAMS)
def test_frozen_egraph_str(actions: tuple[ActionLike, ...], s: str) -> None:
    egraph = EGraph(*actions)
    frozen = egraph.freeze()
    assert isinstance(frozen.decl, EGraphDecl)
    assert str(frozen) == s


def test_frozen_egraph_str_grounding() -> None:
    egraph = EGraph()
    egraph.register(f(g()), union(g()).with_(h()))
    frozen = egraph.freeze()
    assert isinstance(frozen.decl, EGraphDecl)
    assert str(frozen) == "EGraph(union(g()).with_(h()), f(g())).freeze()"


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (Vec.of(i64(2), i64(1)), "Vec.of(i64(2), i64(1))"),
        (Set([i64(2), i64(1)]), "Set.of(i64(2), i64(1))"),
        (MultiSet([i64(1), i64(1)]), "MultiSet.of(i64(1), i64(1))"),
        (Map({String("a"): i64(1)}), 'Map.of(String("a"), i64(1))'),
        (Map([(i64(1), i64(2)), (i64(1), i64(3))]), "Map.of(i64(1), i64(2), i64(1), i64(3))"),
        (Vec[i64](), "Vec[i64].of()"),
        (Set[i64](), "Set[i64].of()"),
        (MultiSet[i64](), "MultiSet[i64].of()"),
        (Map[String, i64](), "Map[String, i64].of()"),
    ],
)
def test_collection_round_trip(expr, expected):
    assert str(expr) == expected
    assert eval(str(expr)) == expr
    extracted = EGraph().extract(expr)
    assert eval(str(extracted)) == extracted
    frozen = EGraph(let("x", expr)).freeze()
    assert eval(str(frozen)) == frozen


def test_map_symbolic_key_round_trip():
    expr = Map({A(): i64(1)})
    assert str(expr) == "Map.of(A(), i64(1))"
    assert eval(str(expr)) == expr
    frozen = EGraph(let("x", expr)).freeze()
    # Frozen equality-sort values belong to their original graph.
    assert str(eval(str(frozen))) == str(frozen)


def test_callable_collection_round_trip():
    fn = convert(lambda x: x + 1, UnstableFn[i64, i64])
    for expr in (Vec([fn]), Set([fn]), MultiSet([fn]), Map({i64(1): fn}), Map([(fn, i64(1))])):
        assert eval(str(expr)) == expr
        frozen = EGraph(let("x", expr)).freeze()
        assert eval(str(frozen)) == frozen


def test_frozen_egraph_str_let_vec_constructor() -> None:
    egraph = EGraph()
    egraph.register(let("$x", Vec.of(A())))
    frozen = egraph.freeze()
    assert isinstance(frozen.decl, EGraphDecl)
    assert str(frozen) == 'EGraph(let("$x", Vec.of(A()))).freeze()'


def test_frozen_egraph_str_nested_vec_constructor() -> None:
    egraph = EGraph()
    egraph.register(Wrapper(Box(Vec.of(A()))))
    frozen = egraph.freeze()
    assert isinstance(frozen.decl, EGraphDecl)
    assert "Value(" not in str(frozen)
    assert str(frozen) == "EGraph(Wrapper(Box(Vec.of(A())))).freeze()"


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(BigRat(2, 1), id="integer BigRat"),
        pytest.param(BigRat(1, 2), id="fractional BigRat"),
        pytest.param(Map[String, BigRat].empty().insert(String("x"), BigRat(1, 2)), id="Map"),
        pytest.param(Maybe[String].some(String("value")), id="Maybe some"),
        pytest.param(Maybe[String].none(), id="Maybe none"),
        pytest.param(
            Pair[Map[String, BigRat], Maybe[String]](
                Map[String, BigRat].empty().insert(String("x"), BigRat(1, 2)),
                Maybe[String].some(String("value")),
            ),
            id="Pair",
        ),
    ],
)
def test_extracted_typed_pretty_is_executable(expr: BaseExpr) -> None:
    extracted = EGraph().extract(expr)

    rebuilt = eval(str(extracted), globals())

    check_eq(extracted, rebuilt)


def test_frozen_typed_container_pretty_is_executable() -> None:
    expr = Pair[Map[String, BigRat], Maybe[String]](
        Map[String, BigRat].empty().insert(String("x"), BigRat(1, 2)), Maybe[String].some(String("value"))
    )
    frozen = EGraph(expr).freeze()

    rebuilt = eval(str(frozen), globals())

    assert str(rebuilt) == str(frozen)
