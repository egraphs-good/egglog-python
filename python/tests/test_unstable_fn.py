# mypy: disable-error-code="empty-body"

# tests translated from unstable-fn.egg


from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from functools import partial
from typing import ClassVar, TypeAlias

from egglog import *
from egglog.runtime import RuntimeFunction


class Math(Expr):
    def __init__(self, n: i64Like) -> None: ...

    @classmethod
    def var(cls, s: StringLike) -> Math: ...

    def __add__(self, other: MathLike) -> Math: ...

    def __mul__(self, other: MathLike) -> Math: ...


MathLike: TypeAlias = Math | i64Like | StringLike

converter(String, Math, Math.var)
converter(i64, Math, Math)


@ruleset
def math_ruleset(x: i64, y: i64):
    yield rewrite(Math(x) * Math(y)).to(Math(x * y))


MathFn: TypeAlias = UnstableFn[Math, Math]


class MathList(Expr):
    NIL: ClassVar[MathList]

    def __init__(self, m: MathLike, l: MathListLike) -> None: ...

    def map(self, f: MathFn) -> MathList: ...

    def __mul__(self, x: MathLike) -> MathList: ...


MathListLike: TypeAlias = MathList | None

converter(type(None), MathList, lambda _: MathList.NIL)


class Adder(Expr):
    def __init__(self, x: i64Like) -> None: ...

    def add(self, y: i64Like) -> Adder: ...


converter(i64, Adder, Adder)


@function
def square(x: MathLike) -> Math: ...


@ruleset
def square_ruleset(x: Math):
    yield rewrite(square(x)).to(x * x)


def test_call_fn():
    check_eq(UnstableFn(square)(3), square(3))


def test_string_fn():
    assert str(UnstableFn(square)) == "square"


def test_string_fn_partial():
    assert str(UnstableFn(Math.__mul__, Math(2))) == "partial(Math.__mul__, Math(2))"


def test_bound_runtime_function_partial():
    adder = Adder(2)
    assert expr_parts(UnstableFn(adder.add)) == expr_parts(UnstableFn(Adder.add, adder))
    assert expr_parts(UnstableFn(adder.add, 3)) == expr_parts(UnstableFn(Adder.add, adder, 3))


@ruleset
def map_ruleset(f: MathFn, x: Math, xs: MathList):
    yield rewrite(MathList.NIL.map(f)).to(MathList.NIL)
    yield rewrite(MathList(x, xs).map(f)).to(MathList(f(x), xs.map(f)))


x = MathList(1, MathList(2, MathList(3, None)))


def test_map():
    check_eq(
        x.map(UnstableFn(square)),
        MathList(1, MathList(4, MathList(9, None))),
        (math_ruleset | square_ruleset | map_ruleset).saturate(),
    )


@ruleset
def list_multiple_ruleset(x: Math, xs: MathList):
    yield rewrite(xs * x).to(xs.map(UnstableFn(Math.__mul__, x)))


def test_partial_application():
    check_eq(
        x * 2,
        MathList(2, MathList(4, MathList(6, None))),
        (math_ruleset | list_multiple_ruleset | map_ruleset).saturate(),
    )


def test_partial_application_does_not_reuse_synthetic_let_for_its_call() -> None:
    class PartialLet(Expr):
        @classmethod
        def value(cls, value: i64Like) -> PartialLet: ...

        @classmethod
        def pair(cls, left: PartialLet, right: PartialLet) -> PartialLet: ...

    @function
    def apply0(f: UnstableFn[PartialLet]) -> PartialLet: ...

    shared = PartialLet.value(1)
    egraph = EGraph()

    egraph.register(PartialLet.pair(shared, shared))
    egraph.register(apply0(UnstableFn(PartialLet.value, i64(1))))

    assert egraph.function_size(apply0) == 1


@function
def composed_math(f: MathFn, g: MathFn, x: Math) -> Math: ...


@ruleset
def composed_math_ruleset(f: MathFn, g: MathFn, x: Math):
    yield rewrite(composed_math(f, g, x)).to(f(g(x)))


def test_composed():
    square_of_double = UnstableFn(composed_math, UnstableFn(square), UnstableFn(Math.__mul__, Math(2)))  # type: ignore[arg-type]
    check_eq(
        x.map(square_of_double),
        MathList(4, MathList(16, MathList(36, None))),
        (math_ruleset | square_ruleset | map_ruleset | composed_math_ruleset).saturate(),
    )


i64Fun: TypeAlias = UnstableFn[i64, i64]  # noqa: N816, PYI042


@function
def composed_i64_math(f: MathFn, g: i64Fun, i: i64Like) -> Math: ...


@ruleset
def composed_i64_math_ruleset(f: MathFn, g: i64Fun, i: i64):
    yield rewrite(composed_i64_math(f, g, i)).to(f(Math(g(i))))


def test_composed_i64_math():
    check_eq(
        composed_i64_math(UnstableFn(square), UnstableFn(i64.__mul__, i64(2)), 4),
        Math(64),
        (math_ruleset | square_ruleset | composed_i64_math_ruleset).saturate(),
    )


def test_extract():
    f = UnstableFn(i64.__mul__, i64(2))
    res = EGraph().extract(f)
    assert expr_parts(res) == expr_parts(f)


def test_pass_in_function():
    assert expr_parts(x.map(square)) == expr_parts(x.map(UnstableFn(square)))  # type: ignore[arg-type]


def test_pass_in_partial():
    assert expr_parts(x.map(partial(Math.__mul__, Math(2)))) == expr_parts(x.map(UnstableFn(Math.__mul__, Math(2))))  # type: ignore[arg-type]


class A(Expr):
    def __init__(self) -> None: ...


class B(Expr): ...


class C(Expr):
    def __init__(self) -> None: ...


def test_callable_accepted_as_type():
    @function
    def func(f: UnstableFn[C, A, B]) -> C: ...

    original_func: object = func
    assert isinstance(original_func, RuntimeFunction)
    original = original_func.__egg_decls__, original_func.__egg_ref__

    @function  # type: ignore[no-redef]
    def func(f: Callable[[A, B], C]) -> C: ...

    converted_func: object = func
    assert isinstance(converted_func, RuntimeFunction)
    converted = converted_func.__egg_decls__, converted_func.__egg_ref__

    assert converted == original


@function
def a_to_b(x: A) -> B: ...


@function
def b_to_c(b: B) -> C: ...


class TestNormalFns:
    """
    Verify that you can pass in normal function, that have not been annotated with @function
    and they will work with UnstableFn
    """

    def test_basic(self):
        """
        Verify that if we pass in a function it will work even if it isn't wrapped in @function
        """

        def f(x: A) -> C:
            return b_to_c(a_to_b(x))

        @function
        def call(f: Callable[[A], C], x: A) -> C:
            return f(x)

        x = call(f, A())

        assert check_eq(x, b_to_c(a_to_b(A())), run() * 10)

    def test_nonlocals_lifted(self):
        """
        Verify that if a function body refers to nonlocals, they are lifted into functions args which are partially applied
        """

        # convert to nullary function once this is fixed
        # https://github.com/egraphs-good/egglog/issues/382
        @function
        def call(f: Callable[[A], C]) -> C:
            return f(A())

        @function
        def fn(x: A) -> C:
            # Verify that inner variable is lifted to partial application in a rewrite like this
            def inner(_: A) -> C:
                return b_to_c(a_to_b(x))

            return call(inner)

        assert check_eq(fn(A()), b_to_c(a_to_b(A())), run() * 10)

    def test_rewrite_ruleset_used(self):
        """
        Verify if I use a function in a rule defined in a ruleset function, it will use that context for the ruleset name.
        """

        @function
        def transform_a(a: A) -> A: ...

        @function
        def my_transform_a(a: A) -> A: ...

        r = ruleset()

        @function(ruleset=r)
        def apply_f(f: Callable[[A], A], x: A) -> A:
            return f(x)

        @r.register
        def _rewrite(a: A):
            yield rewrite(transform_a(a)).to(apply_f(lambda x: my_transform_a(x), a))

        assert check_eq(transform_a(A()), my_transform_a(A()), r * 10)

    def test_rewrite_ruleset_used_constructor(self):
        """
        Verify if I use a function in a rule defined in a ruleset function, it will use that context for the ruleset name.
        """

        @function
        def transform_a(a: A) -> A: ...

        @function
        def my_transform_a(a: A) -> A: ...

        apply_ruleset = ruleset()

        @function(ruleset=apply_ruleset)
        def apply_f(f: Callable[[A], A], x: A) -> A:
            return f(x)

        @ruleset
        def my_ruleset(a: A):
            yield rewrite(transform_a(a)).to(apply_f(lambda x: my_transform_a(x), a))

        assert check_eq(transform_a(A()), my_transform_a(A()), (my_ruleset | apply_ruleset) * 10)

    def test_default_rewrite_used(self):
        """
        Verify that if I use a function in a default definition, it will use the the ruleset of the
        function that is being defined.
        """
        r = ruleset()

        @function
        def my_transform_a(a: A) -> A: ...

        @function(ruleset=r)
        def apply_f(f: Callable[[A], A], x: A) -> A:
            return f(x)

        @function(ruleset=r)
        def transform_a(a: A) -> A:
            return apply_f(lambda x: my_transform_a(x), a)

        assert check_eq(transform_a(A()), my_transform_a(A()), r * 10)

    def test_multiple_lambdas(self):
        """
        Verify that multiple lambdas can be added and the name won't conflict
        """

        @function
        def apply_f(f: Callable[[A], A], x: A) -> A:
            return f(x)

        alt_a = constant("alt_a", A)

        egraph = EGraph(save_egglog_string=True)
        x = egraph.let("x", apply_f(lambda x: A(), A()))
        y = egraph.let("y", apply_f(lambda x: alt_a, A()))
        egraph.run(10)
        egraph.check(eq(x).to(A()))
        egraph.check(eq(y).to(alt_a))

    def test_name_is_body(self):
        @function
        def higher_order(f: Callable[[A], A]) -> A: ...

        @function
        def transform_a(a: A) -> A: ...

        v = higher_order(lambda a: transform_a(a))
        assert str(v) == "higher_order(lambda a: transform_a(a))"

    def test_multiple_same(self):
        """
        Test that multiple lambdas with the same body.
        """

        @function
        def apply_f(f: Callable[[A], A], x: A) -> A:
            return f(x)

        egraph = EGraph()
        x = egraph.let("x", apply_f(lambda x: A(), A()))
        y = egraph.let("y", apply_f(lambda x: A(), A()))
        egraph.run(10)
        egraph.check(eq(x).to(A()))
        egraph.check(eq(y).to(A()))

    def test_multiple_same_different_type(self):
        """
        Test that multiple lambdas with the same body but different types work.
        """

        @function
        def apply_A(f: Callable[[A], A], x: A) -> A:
            return f(x)

        @function
        def apply_C(f: Callable[[C], C], x: C) -> C:
            return f(x)

        egraph = EGraph()
        x = egraph.let("x", apply_A(lambda x: x, A()))
        y = egraph.let("y", apply_C(lambda x: x, C()))
        egraph.run(10)
        egraph.check(eq(x).to(A()))
        egraph.check(eq(y).to(C()))

    def test_different_parameter_names_get_different_names(self):
        @function
        def apply_f(f: Callable[[A], A], x: A) -> A:
            return f(x)

        egraph = EGraph(save_egglog_string=True)
        egraph.register(apply_f(lambda left: A(), A()))
        egraph.register(apply_f(lambda right: A(), A()))

        egglog = egraph.as_egglog_string
        assert "_lambda_0" in egglog
        assert "_lambda_1" in egglog


def test_nested_lambda_distinguishes_shadowed_parameter() -> None:
    def subtract_from(x: i64) -> UnstableFn[i64, i64]:
        saved = x
        return convert(lambda x: saved - x, UnstableFn[i64, i64])

    tp = UnstableFn[UnstableFn[i64, i64], i64]
    fn = convert(subtract_from, tp)
    assert EGraph().extract(fn(i64(7))(i64(2))) == i64(5)


def test_lambda_argument_survives_copying() -> None:
    fn = convert(lambda x: deepcopy(x) + 1, UnstableFn[i64, i64])
    assert EGraph().extract(fn(i64(3))) == i64(4)


def test_capture_used_only_inside_a_cost_lookup() -> None:
    def build(x: i64) -> UnstableFn[i64, i64]:
        saved = x
        return convert(lambda x: get_cost(Math(saved)) - x, UnstableFn[i64, i64])

    tp = UnstableFn[UnstableFn[i64, i64], i64]
    fn = convert(build, tp)
    assert fn == convert(build, tp)
    g = EGraph(set_cost(Math(3), 11))
    assert g.extract(fn(i64(3))(i64(2))) == i64(9)


def test_cost_lookup_follows_the_capture_when_its_position_changes() -> None:
    @function
    def outer(x: i64, y: i64) -> UnstableFn[i64, i64]:
        # x is first in outer but second in the closure, which reads y first.
        return convert(lambda z: y - x + get_cost(Math(x)) + z, UnstableFn[i64, i64])

    g = EGraph(set_cost(Math(3), 11), set_cost(Math(4), 22))
    assert g.extract(outer(i64(3), i64(4))(i64(0))) == i64(12)


def test_repeated_conversion_preserves_capture_order() -> None:
    def build(x: i64, y: i64) -> UnstableFn[i64, i64]:
        return convert(lambda z: x - y + z, UnstableFn[i64, i64])

    functions = [convert(build, UnstableFn[UnstableFn[i64, i64], i64, i64]) for _ in range(32)]
    assert len(set(functions)) == 1
    assert EGraph().extract(functions[0](i64(7), i64(2))(i64(4))) == i64(9)


def test_closure_captures_follow_first_use() -> None:
    x, y, z = vars_("x y z", i64)
    fn = convert(lambda a: z - y + a + x - z, UnstableFn[i64, i64])
    captured = fn.value
    assert isinstance(captured, partial)
    assert captured.args == (z, y, x)
