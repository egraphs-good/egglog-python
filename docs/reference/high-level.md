---
file_format: mystnb
---

# High Level: `egglog`

The top level module contains the high level API for using e-graphs in Python.

The high level API is not documented yet, because adding supporting for our custom objects requires [a custom AutoDoc extension](https://www.sphinx-doc.org/en/master/development/tutorials/autodoc_ext.html#autodoc-ext-tutorial).

The high level API builds on the low level API and is designed to:

1. Statically type check as much as possible with MyPy
2. Be concise to write
3. Feel "pythonic"

Here is the same example using the high level API:

```{code-cell} python
from __future__ import annotations

from egglog import *

egraph = EGraph()

class Math(Expr):
    def __init__(self, value: i64Like) -> None:
        ...

    @classmethod
    def var(cls, v: StringLike) -> Math:
        ...

    def __add__(self, other: Math) -> Math:
        ...

    def __mul__(self, other: Math) -> Math:
        ...

# expr1 = 2 * (x + 3)
expr1 = egraph.let("expr1", Math(2) * (Math.var("x") + Math(3)))

# expr2 = 6 + 2 * x
expr2 = egraph.let("expr2", Math(6) + Math(2) * Math.var("x"))

a, b, c = vars_("a b c", Math)
x, y = vars_("x y", i64)

egraph.register(
    rewrite(a + b).to(b + a),
    rewrite(a * (b + c)).to((a * b) + (a * c)),
    rewrite(Math(x) + Math(y)).to(Math(x + y)),
    rewrite(Math(x) * Math(y)).to(Math(x * y)),
)

egraph.run(10)

egraph.check(eq(expr1).to(expr2))
```

## Collections

`Vec(xs)` consumes a Python iterable. `Vec.of(a, b)` builds the Egglog call
`(vec-of a b)` directly. Both produce the same expression, so the printer and
`get_callable_fn` show `Vec.of` either way. The same rule applies to `Set`, `MultiSet`, and `Map`.
Egglog infers the element type from expressions. Specify it for an empty collection
or to convert Python values at runtime, as in `Vec[i64]([1, 2])`.
For static type checking, pass expressions such as `i64(1)` and `i64(2)`.

```{code-cell} python
xs = Vec([i64(1), i64(2)])
assert xs == Vec.of(i64(1), i64(2))
assert get_callable_fn(xs) == Vec.of
assert get_callable_args(xs, Vec.of) == (i64(1), i64(2))
assert Vec[i64]().value == ()
assert Set([i64(1), i64(1)]).value == {i64(1)}
assert MultiSet.of(i64(1), i64(1)).value == [i64(1), i64(1)]
```

`Map` accepts a mapping or an iterable of key-value pairs. It calls `Map.of`
with alternating keys and values. For example, `Map([(k, v)])` builds `Map.of(k, v)`.
Use `Map[String, i64].of` to specify both types for the type checker. At runtime
each key must have a matching value. Keyword arguments
add string keys after the supplied entries, including keywords such as `items`,
`self`, and `_egg_function_types`. Specify both types for keyword-only calls
such as `Map[String, i64](x=1)` or whenever the entries lack expressions
for either keys or values.

When the same key appears more than once at construction, the last value wins.
This rule does not specify which value survives if distinct keys become equal later.
Use `get_callable_args` to inspect the original sequence of keys and values before extraction.

```{code-cell} python
key = String("x")
entries = Map([(key, i64(1)), (key, i64(2))])
assert get_callable_fn(entries) == Map.of
assert get_callable_args(entries, Map.of) == (key, i64(1), key, i64(2))
assert entries.value == Map[String, i64].of(key, i64(1), key, i64(2)).value
assert get_callable_fn(egraph.extract(entries)) == Map.of
assert egraph.extract(entries).value == {key: i64(2)}
assert Map[String, i64]({"x": 1}, x=2).value == entries.value
```

Passing a collection constructor to `UnstableFn` captures the entire iterable.
Call the result with no arguments.

```{code-cell} python
build = UnstableFn(Vec[i64], [i64(1), i64(2)])
assert egraph.extract(build()).value == xs.value
```

## API reference

```{eval-rst}
.. automodule:: egglog
   :members:
   :imported-members:
   :private-members:
   :show-inheritance:
```
