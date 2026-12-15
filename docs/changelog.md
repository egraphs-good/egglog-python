# Changelog

_This project uses semantic versioning_

## UNRELEASED

- Allow function parameters named `self` or `_egg_function_types` and type `inline_leaves()` as returning an integer [#496](https://github.com/egraphs-good/egglog-python/pull/496).
- Resolve nested callable annotations on first use and keep importing AnyExpr silent [#495](https://github.com/egraphs-good/egglog-python/pull/495).
- Preserve extraction errors when formatting fails and flag tree cost models passed to the greedy DAG extractor [#494](https://github.com/egraphs-good/egglog-python/pull/494).
- **Breaking change** for `Vec`, `Set`, and `MultiSet` constructors. Replace `Vec(a, b)` with `Vec([a, b])` or
  `Vec.of(a, b)`. For a single element, use `Vec([a])` or `Vec.of(a)`. Replace `Vec(*xs)` with `Vec(xs)`.
  Use explicit types for empty collections or plain Python values, as in `Vec[i64]()` or `Vec[i64]([1, 2])`.
  Printed expressions and `get_callable_fn` now use `Vec.of`, `Set.of`, and `MultiSet.of`.
  Update partial applications in the same way, for example `UnstableFn(Vec[i64], [a, b])`.
- Construct `Map` from a mapping, an iterable of key-value pairs, or keyword arguments.
  `Map.empty()` and `Set.empty()` now build the same calls as `Map()` and `Set.of()`, including for inspection.
  Extracted maps now use `Map(...)` instead of a chain of `.insert()` calls.
  `get_callable_args(expr, Map)` returns alternating keys and values. [#493](https://github.com/egraphs-good/egglog-python/pull/493).
- Keep captured values distinct from parameters of the same name when printing functions [#492](https://github.com/egraphs-good/egglog-python/pull/492).
- Reject invalid function, conversion and registration arguments consistently with and without `python -O` [#491](https://github.com/egraphs-good/egglog-python/pull/491).
- Keep literal constructors consistent with their declared types, including `f64(2)` and `value=`, and reject invalid arguments even under `python -O` [#490](https://github.com/egraphs-good/egglog-python/pull/490).
- Raise `TypeError` if the target of `set_`, `set_cost`, `delete` or `subsume` is a literal or variable, even under `python -O` [#489](https://github.com/egraphs-good/egglog-python/pull/489).
- Preserve Egglog classes when loading a `PyObject` containing an expression or a type such as `Vec[i64]` [#486](https://github.com/egraphs-good/egglog-python/pull/486).
- Keep named rules in their own phase and pick up rules added to a combined schedule after its first run [#485](https://github.com/egraphs-good/egglog-python/pull/485).
- Keep outer values distinct when an `UnstableFn` parameter reuses their name [#484](https://github.com/egraphs-good/egglog-python/pull/484).
- Make `convert()` and mixed binary operators agree when a value matches multiple abstract base classes [#483](https://github.com/egraphs-good/egglog-python/pull/483).
- Fix `ClassVar` declarations on Python 3.14 when a module uses the default annotation behavior [#482](https://github.com/egraphs-good/egglog-python/pull/482).
- Publish releases with `uv`, then tag and fast-forward `main` directly without a release PR or redundant CI.
- Fix missing macOS wheels for standard CPython 3.14 when building alongside free-threaded Python.

## 14.0.0 (2026-09-20)

This release brings Egglog 3 to Python, with sharing-aware extraction, additive
custom cost models, and beta support for free-threaded Python. Here are a few
examples to try with `pip install egglog==14.0.0` or `uv pip install egglog==14.0.0`.

### Greedy-DAG extraction

The default tree extractor counts repeated subexpressions each time they occur.
Use `extractor="greedy-dag"` to charge shared subexpressions only once. For example,
adding an expensive expression to itself can be cheaper than multiplying it by two:

```python
from __future__ import annotations

from egglog import EGraph, Expr, i64Like, method, union


class Math(Expr):
    def __init__(self, value: i64Like) -> None: ...

    @method(cost=10)
    def exp(self) -> Math: ...

    @method(cost=1)
    def __add__(self, other: Math) -> Math: ...

    @method(cost=3)
    def __mul__(self, other: Math) -> Math: ...


egraph = EGraph()
shared = Math(1).exp()
expr = shared + shared
egraph.register(union(expr).with_(Math(2) * shared))

print(egraph.extract(expr, include_cost=True, extractor="tree"))
# (Math(2) * Math(1).exp(), 17)
print(egraph.extract(expr, include_cost=True, extractor="greedy-dag"))
# (Math(1).exp() + Math(1).exp(), 13)
```

The tree extractor avoids paying for `exp()` twice; the DAG extractor shares it.
The printed Python expression repeats the call, but the DAG cost counts it once.
Greedy-DAG extraction is a heuristic, not a guarantee of the globally cheapest DAG.

### Custom costs

A `DagCostModel` works with either extractor. Its callback gives the cost of one
node, without its children; the extractor accounts for repetition or sharing.
Continuing the example, making addition expensive changes the DAG result:

```python
from egglog import BaseExpr, DagCostModel, default_cost_model, get_callable_fn


def expensive_addition(egraph: EGraph, node: BaseExpr) -> int:
    if get_callable_fn(node) == Math.__add__:
        return 100
    return default_cost_model(egraph, node, [])


model = DagCostModel(expensive_addition, identity=0)
print(egraph.extract(expr, include_cost=True, extractor="greedy-dag", cost_model=model))
# (Math(2) * Math(1).exp(), 17)
```

More general callbacks that combine child costs remain available as `TreeCostModel`
for tree extraction. See [extraction and cost models](reference/python-integration.md#extraction-and-cost-models).

### Eager functions and optional values

By default, function bodies now evaluate in Egglog without needing a ruleset run.
Combine them with `catch` and the new `Maybe[T]` sort to handle undefined primitive
calls, such as missing map entries:

```python
from egglog import EGraph, Map, String, catch, function, i64


@function
def lookup_or_zero(values: Map[String, i64], key: String) -> i64:
    return catch(lambda: values[key]).unwrap_or(i64(0))


values = Map[String, i64].empty().insert("answer", 42)
egraph = EGraph()
print(egraph.extract(lookup_or_zero(values, "answer")).value)  # 42
print(egraph.extract(lookup_or_zero(values, "missing")).value)  # 0
```

See [generic container operations](reference/egglog-translation.md#generic-container-operations)
for `Pair`, `Maybe`, and map folding, and [function declarations](reference/egglog-translation.md#functions-vs-constructors)
for when a body remains rewrite-backed.

### More highlights

- [Multi-root extraction](reference/python-integration.md#multiple-roots):
  `egraph.extract_multiple([expr1, expr2], 3, extractor="greedy-dag")` returns up to
  three variants per root, in input order. Each root is costed independently.
- [Persistent backoff](reference/egglog-translation.md#schedules):
  `back_off(match_limit=1000).persistent()` keeps rule bans across separate
  `EGraph.run()` calls. `RunReport.can_stop` distinguishes saturation from a round
  with temporarily deferred work.
- [Parallelism](reference/usage.md#parallelism-and-threads): `EGraph(num_threads=4)`
  configures Rust workers per e-graph. CPython 3.12–3.14 are supported, with beta
  support for 3.14t; concurrent Python use requires the documented
  [thread-safety setup](reference/python-integration.md#thread-safety).

### Changes and compatibility

- Fix release version bumps to update `Cargo.lock` before building locked wheels.

- Modernize dependencies and CI [#425](https://github.com/egraphs-good/egglog-python/pull/425).
  - BREAKING: Drop Python 3.11 support; supported CPython versions are now 3.12-3.14.
  - Add beta support for free-threaded CPython 3.14t; see
    [thread safety](reference/python-integration.md#thread-safety).
  - Add `Device.cpu`, returned by `NDArray.device` in the experimental array API.
  - Fix table lookups from custom extraction-cost callbacks when expressions are reused.

- Make shared-subexpression hoisting deterministic across Python processes,
  stabilizing generated `let` bindings and serialized e-graph output
  [#422](https://github.com/egraphs-good/egglog-python/pull/422).

- Upgrade to Egglog 3 and matching `egglog-experimental` APIs
  [#414](https://github.com/egraphs-good/egglog-python/pull/414).
  - BREAKING: container rebuilding is now handled by Egglog, so `Map.rebuild()`,
    `Set.rebuild()`, and `Vec.rebuild()` are removed; configure threads through
    `EGraph(num_threads=...)` instead of `RAYON_NUM_THREADS`; and replace the
    removed greedy-DAG cost helpers with `DagCostModel` and
    `extractor="greedy-dag"`.
  - BREAKING: function, method, constant, and class-variable bodies now execute
    eagerly unless an explicit `ruleset` keeps an eqsort body rewrite-backed.
    Add merged constants, `reverse_args` support for bodies, per-rule evaluation
    modes and decomposition control, and clear errors for invalid callable
    option combinations and non-call top-level expression actions.
  - Add generic `Pair` and `Maybe` values, `catch`, map folding, map/set lengths,
    more `f64` operations including `is_finite()`, integer coercions, exact
    `BigRat.to_i64()`, and `RationalLike` inputs, reflected arithmetic, and
    comparisons for the experimental `Rational` API. Also fix duplicate map
    keys and duplicate set iteration values.
  - Add tree and greedy-DAG extraction modes, ordered multi-root variant
    extraction, destructive `keep_best`, consistent dynamic `set_cost` support,
    and custom `TreeCostModel` and additive `DagCostModel` callbacks. Custom-cost
    failures now propagate without partially updating output term DAGs, and
    opaque lookup values from another e-graph, a popped scope, or before
    compaction are rejected. User-declared raw cost tables can be reused for
    table-backed callables, but not for eager or builtin primitives whose valid
    rows cannot be recovered from a snapshot.
  - Add persistent backoff schedules, `RunReport.can_stop`, per-e-graph thread
    and decomposition settings, constructor/relation table inspection, generic
    value extraction, and `var()` typing for parameterized expression types.
    Correct run-report durations that were previously 1,000 times too small.
    Add removable source transcripts that preserve rule evaluation and
    decomposition settings, use replay-safe names, report source-aware parse
    errors, and reject use after non-replayable failures.
    Python exceptions raised by `PyObject` primitives on worker threads now
    propagate to the caller, and the low-level bindings round-trip Egglog 3
    AST/report data, parse and run source programs directly, and expose
    structured experimental multi-extraction results. Generated backend names
    remain fully qualified, avoid spellings parsed as Egglog syntax, and
    reserve explicit names before lowering so ordinary explicit names remain
    available regardless of action order within one registration batch.
  - Preserve the paused Param-Eq work as a reusable experimental module and CLI,
    three bounded CI stress cases, and an optional external-corpus harness with
    explicit iteration-limit, timeout, memory-limit, error, and provenance
    reporting.

## 13.2.0 (2026-06-03)

- Add Python-friendly `RunReport` wrapper that returns `CommandDecl` objects as rule keys instead of raw egglog s-expression strings, with pretty-printed Python syntax in `str()` output [#416](https://github.com/egraphs-good/egglog-python/pull/416)

## 13.1.0 (2026-03-25)

- Improve high-level Python ergonomics and docs [#397](https://github.com/egraphs-good/egglog-python/pull/397)
  - Add `EGraph.freeze()`, returning a `FrozenEGraph` snapshot that can be pretty-printed back into replayable high-level Python actions for debugging and inspection.
  - Add a variadic `EGraph(*actions, seminaive=True, save_egglog_string=False)` constructor so actions can be registered at construction time, and export `ActionLike` from `egglog` for typing code that works with `EGraph.register(...)` and the constructor.
  - Add richer general-purpose builtin helpers used by the new containers/polynomials work, including additional `Vec`, `MultiSet`, numeric, and string operations.
  - Expand the [Python integration reference](reference/python-integration.md) with examples for `run`, `stats`, `function_values`, `freeze`, `display`, and `saturate`, and clarify that proof-mode commands exposed in low-level bindings are not yet supported as a full high-level Python workflow.
  - Add [OpenTelemetry tracing docs](how-to-guides/tracing.md) and the linked [`pytest` tracing workflow](reference/contributing.md#tracing) for debugging Python and Rust spans together.
  - Add the new [containers/polynomials write-up](explanation/2026_02_containers.md).
  - Fix several high-level bugs:
    - auto-prefix generated `let` bindings with `$` so recorded programs and round-tripped output are valid egglog;
    - keep schedules and default-rewrite rules live after materialization so later declarations are not missed;
    - fix empty Python container conversions and several higher-order callable / nested-lambda inference edge cases.
  - Update the experimental `egglog.exp.array_api` module.

## 13.0.1 (2026-03-04)

- Fix install by adding cloudpickle as required dependency [#405](https://github.com/egraphs-good/egglog-python/pull/405)
- Add __classdictcell__ to ignored attributes (Python 3.14 support) [#403](https://github.com/egraphs-good/egglog-python/pull/403)
## 13.0.0 (2026-03-03)

- Support using facts as union actions, add conversions to multisets, and update multiset example [#382](https://github.com/egraphs-good/egglog-python/pull/382)
- Fix lookup of cost model based on value (see [zulip for issue](https://egraphs.zulipchat.com/#narrow/channel/375765-egg.2Fegglog/topic/Cost.20function.3A.20using.20function.20values.20of.20subtrees/near/577062352))

## 12.0.0 (2025-11-16)

- Add support for setting report level with `egraph.set_report_level` [#375](https://github.com/egraphs-good/egglog-python/pull/375)
- Make docs builds fail on notebook execution errors and fix all doc issues [#369](https://github.com/egraphs-good/egglog-python/pull/369)
- Add WIP `egglog.exp.any_expr` code for tracing arbitrary expressions with Python fallback [#366](https://github.com/egraphs-good/egglog-python/pull/366)
  - BREAKING: Remove support for Python 3.10.
  - Allow mutating methods to update their underlying expression via `Expr.__replace_expr__`, and ensure default rewrites return the mutated receiver when using `mutates_self` or `mutates_first_arg`.
  - BREAKING: Store `PyObject` values as `cloudpickle` bytes instead of live references so duplicates merge by value; `.value` now returns a fresh copy and the sort accepts objects like `None` that previously failed.
  - Adds a `__call__` method (and `call_extended` for kwargs) to `PyObject` to replace `py_eval_fn`, which is now deprecated.
  - Improve doctest support, teaching expressions about their `__module__`, `__dir__`, and special methods.
  - Surface original Python exceptions from the runtime and tighten pretty-printing of values that cannot be re-parsed to make debugging e-graph executions easier.
  - Update the bundled Egglog crate, visualizer, and related dev dependencies (including `ipykernel`) to pick up the latest backend fixes.

## 11.4.0 (2025-10-02)

- Add ability to create custom model and pass them in to extract [#357](https://github.com/egraphs-good/egglog-python/pull/357)

## 11.3.0 (2025-09-12)

- Add egglog tutorials, change display to not inline by default, and fix bug looking up binary methods [#352](https://github.com/egraphs-good/egglog-python/pull/352)
- Add `back_off` scheduler [#350](https://github.com/egraphs-good/egglog-python/pull/350)

## 11.2.0 (2025-09-03)

- Add support for `set_cost` action to have row level costs for extraction [#343](https://github.com/egraphs-good/egglog-python/pull/343)
- Add `egraph.function_values(fn)` to export all function values like `print-function` [#340](https://github.com/egraphs-good/egglog-python/pull/340)
- Add `egraph.stats()` method to print overall stats [#339](https://github.com/egraphs-good/egglog-python/pull/339)
- Add `all_function_sizes` and `function_size` EGraph methods [#338](https://github.com/egraphs-good/egglog-python/pull/338)
- Fix execution of docs [#337](https://github.com/egraphs-good/egglog-python/pull/337)
- Emit warnings when functions omitted when visualizing [#336](https://github.com/egraphs-good/egglog-python/pull/336)
- Bump Egglog version [#335](https://github.com/egraphs-good/egglog-python/pull/335)

## 11.1.0 (2025-08-21)

- Allow changing number of threads with env variable [#330](https://github.com/egraphs-good/egglog-python/pull/330)

## 11.0.0 (2025-08-08)

- Change conversion between binary operators to consider converting both types [#320](https://github.com/egraphs-good/egglog-python/pull/320)
- Add ability to parse egglog expressions into Python values [#319](https://github.com/egraphs-good/egglog-python/pull/319)
  - Deprecates `.eval()` method on primitives in favor of `.value` which can be used with pattern matching.
- Support methods like on expressions [#315](https://github.com/egraphs-good/egglog-python/pull/315)
- Automatically Create Changelog Entry for PRs [#313](https://github.com/egraphs-good/egglog-python/pull/313) [#317](https://github.com/egraphs-good/egglog-python/pull/317)
- Upgrade egglog which includes new backend.
  - Fixes implementation of the Python Object sort to work with objects with dupliating hashes but the same value.
    Also changes the representation to be an index into a list instead of the ID, making egglog programs more deterministic.
  - Prefix constant declerations and unbound variables to not shadow let variables
  - BREAKING: Remove `simplify` since it was removed upstream. You can manually replace it with an insert, run, then extract.
- Change how anonymous functions are converted to remove metaprogramming and lift only the unbound variables as args
- Add support for getting the "value" of a function type with `.eval()`, i.e. `assert UnstableFn(f).eval() == f`.

## 10.0.2 (2025-06-22)

- Fix using `f64Like` when not importing star (also properly includes removal of `Callable` special case from previous release).
- Fix Python 3.10 compatibility

## 10.0.1 (2025-04-06)

- Fix bug on resolving types if not all imported to your module [#286](https://github.com/egraphs-good/egglog-python/pull/286)
  - Also stops special casing including `Callable` as a global. So if you previously included this in a `TYPE_CHECKING` block so it wasn't
    available at runtime you will have to move this to a runtime import if used in a type alias.

## 10.0.0 (2025-03-28)

- Change builtins to not evaluate values in egraph and changes facts to compare structural equality instead of using an egraph when converting to a boolean, removing magic context (`EGraph.current` and `Schedule.current`) that was added in release 9.0.0.
- Fix bug that improperly upcasted values for ==

## 9.0.1 (2025-03-20)

- Add missing i64.log2 method to the bindings

## 9.0.0 (2025-03-20)

### Evaluating Primitives

Previously, if you had an egglog primitive object like an `i64`, you would have to call
`egraph.eval(i)` to get back an `int`. Now you can just call `int(i)`. This will implicitly create an e-graph and use it to extract the int value of the expression. This also means you can use this to evaluate compound expressions, like `int(i64(1) + 10)`.

This is also supported for container types, like vecs and sets. You can also use the `.eval()` method on any primitive to get the Python object.

For example:

```python
>>> from egglog import *
>>> Vec(i64(1), i64(2))[0]
Vec(1, 2)[0]
>>> int(Vec(i64(1), i64(2))[0])
1
>>> list(Vec(i64(1), i64(2)))
[i64(1), i64(2)]
>>> Rational(1, 2).eval()
Fraction(1, 2)
```

You can also manually set the e-graph to use, instead of it having to create a new one, with the `egraph.set_current` context manager:

```python
>>> egraph = EGraph()
>>> x = egraph.let("x", i64(1))
>>> x + 2
x + 2
>>> (x + 2).eval()
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "/Users/saul/p/egg-smol-python/python/egglog/builtins.py", line 134, in eval
    value = _extract_lit(self)
            ^^^^^^^^^^^^^^^^^^
  File "/Users/saul/p/egg-smol-python/python/egglog/builtins.py", line 1031, in _extract_lit
    report = (EGraph.current or EGraph())._run_extract(cast("RuntimeExpr", e), 0)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/saul/p/egg-smol-python/python/egglog/egraph.py", line 1047, in _run_extract
    self._egraph.run_program(
EggSmolError: At 0:0 of
Unbound symbol %x
When running commands:
(extract (+ %x 2) 0)

Extracting: (+ %x 2)
>>> with egraph.set_current():
...     print((x + 2).eval())
...
3
```

There is a tradeoff here for more ease of use at the expense of some added implicit behavior using global state.

### Equal and Not Equal operators

Previously, if you wanted to create an equality fact, you would have to do `eq(x).to(y)`. And similarly, if you wanted to create a not equal expression, you would have to do `ne(x).to(y)`. I had set it up this way so that you could implement `__eq__` and `__ne__` on your custom data types to provide other functions (for monkeytyping purposes) and still be able to use the equality operators from egglog.

However, ergonmically this was a bit painful, so with this release, the `==` and `!=` methods are now supported on all egglog expressions. If you override them for your types, you can still use the functions:

```python
>>> i64(1) == i64(2)
eq(i64(1)).to(i64(2))
>>> i64(1) != i64(2)
ne(i64(1)).to(i64(2))
>>> class A(Expr):
...     def __init__(self) -> None: ...
...     def __eq__(self, other: "A") -> "A": ...
...
>>> A() == A()
A() == A()
>>> eq(A()).to(A())
eq(A()).to(A())
```

### Evaluating Facts

Similar to the above with primitives, you can now evaluate facts and see if they are true. This will implicitly create and run them on the e-graph. For example:

```python
>>> i64(10) == i64(9) + 1
eq(i64(10)).to(i64(9) + 1)
>>> bool(i64(10) == i64(9) + 1)
True
```

Again, you can set the current e-graph with the context manager to use that instead:

```python
>>> egraph = EGraph()
>>> s = egraph.let("s", MultiSet(i64(1), 2))
>>> with egraph.set_current():
...     assert s.contains(1)
```

### Experimental Array API Support

This release also continues to experiment with a proof of concept array API implementation
that allows deferred optimization and analysis. It is still very much a work in progress, but open to collaboration and feedback. The goal is to see egglog might be possible to be used as an end to end array compiler.

The changes in this release allow more functional programming constructrs to be used to create arrays, and then allow their properties to be optimized. For example, we can create
a linalg function (in [an example inspired by Siu](https://gist.github.com/sklam/5e5737137d48d6e5b816d14a90076f1d)):

```python
from egglog.exp.array_api import *


@function(ruleset=array_api_ruleset, subsume=True)
def linalg_norm(X: NDArrayLike, axis: TupleIntLike) -> NDArray:
    X = cast(NDArray, X)
    return NDArray(
        X.shape.deselect(axis),
        X.dtype,
        lambda k: (
            ndindex(X.shape.select(axis))
            .foldl_value(lambda carry, i: carry + ((x := X.index(i + k)).conj() * x).real(), init=0.0)
            .sqrt()
        ),
    )
```

Then we are able to check the shape of the output based on the input:

```python
>>> X = constant("X", NDArray)
>>> assume_shape(X, (3, 2, 3, 4))
>>> res = linalg_norm(X, (0, 1))
>>> assert res.shape.eval() == (Int(3), Int(4))
```

As well as see the symbolic form of it's output:

```python
>>> i = constant("i", Int)
>>> j = constant("j", Int)
>>> idxed = res.index((i, j))
>>> EGraph().simplify(idxed, array_api_schedule)
(
    (
        (
            (
                (
                    (X.index(TupleInt.from_vec(Vec[Int](Int(0), Int(0), i, j))).conj() * X.index(TupleInt.from_vec(Vec[Int](Int(0), Int(0), i, j)))).real()
                    + (X.index(TupleInt.from_vec(Vec[Int](Int(0), Int(1), i, j))).conj() * X.index(TupleInt.from_vec(Vec[Int](Int(0), Int(1), i, j)))).real()
                )
                + (X.index(TupleInt.from_vec(Vec[Int](Int(1), Int(0), i, j))).conj() * X.index(TupleInt.from_vec(Vec[Int](Int(1), Int(0), i, j)))).real()
            )
            + (X.index(TupleInt.from_vec(Vec[Int](Int(1), Int(1), i, j))).conj() * X.index(TupleInt.from_vec(Vec[Int](Int(1), Int(1), i, j)))).real()
        )
        + (X.index(TupleInt.from_vec(Vec[Int](Int(2), Int(0), i, j))).conj() * X.index(TupleInt.from_vec(Vec[Int](Int(2), Int(0), i, j)))).real()
    )
    + (X.index(TupleInt.from_vec(Vec[Int](Int(2), Int(1), i, j))).conj() * X.index(TupleInt.from_vec(Vec[Int](Int(2), Int(1), i, j)))).real()
).sqrt()
```

### All changes

- Fix pretty printing of lambda functions
- Add support for subsuming rewrite generated by default function and method definitions
- Add better error message when using @function in class (thanks @shinawy)
- Add error method if `@method` decorator is in wrong place
- Subsumes lambda functions after replacing
- Add working loopnest test and rewrite array api suport to be more general
- Improve tracebacks on failing conversions.
- Use `add_note` for exception to add more context, instead of raising a new exception, to make it easier to debug.
- Add conversions from generic types to be supported at runtime and typing level (so can go from `(1, 2, 3)` to `TupleInt`)
- Open files with webbrowser instead of internal graphviz util for better support
- Add support for not visualizing when using `.saturate()` method [#254](https://github.com/egraphs-good/egglog-python/pull/254)
- Upgrade [egglog](https://github.com/egraphs-good/egglog/compare/b0d b06832264c9b22694bd3de2bdacd55bbe9e32...saulshanabrook:egg-smol:889ca7635368d7e382e16a93b2883aba82f1078f) [#258](https://github.com/egraphs-good/egglog-python/pull/258)
  - This includes a few big changes to the underlying bindings, which I won't go over in full detail here. See the [pyi diff](https://github.com/egraphs-good/egglog-python/pull/258/files#diff-f34a5dd5d6568cd258ed9f786e5abce03df5ee95d356ea9e1b1b39e3505e5d62) for all public changes.
  - Creates seperate parent classes for `BuiltinExpr` vs `Expr` (aka eqsort aka user defined expressions). This is to
    allow us statically to differentiate between the two, to be more precise about what behavior is allowed. For example,
    `union` can only take `Expr` and not `BuiltinExpr`.
  - Removes deprecated support for modules and building functions off of the e-egraph.
  - Updates function constructor to remove `default` and `on_merge`. You also can't set a `cost` when you use a `merge`
    function or return a primitive.
  - `eq` now only takes two args, instead of being able to compare any number of values.
- Removes `eval` method from `EGraph` and moves primitive evaluation to methods on each builtin and support `int(...)` type conversions on primitives. [#265](https://github.com/egraphs-good/egglog-python/pull/265)
- Change how to set global EGraph context with `with egraph.set_current()` and `EGraph.current` and add support for setting global schedule as well with `with schedule.set_current()` and `Schedule.current`. [#265](https://github.com/egraphs-good/egglog-python/pull/265)
- Adds support for using `==` and `!=` directly on values instead of `eq` and `ne` functions. [#265](https://github.com/egraphs-good/egglog-python/pull/265)
- Add multiset, bigint, and bigrat builtins

## 8.0.1 (2024-10-24)

- Upgrade dependencies including [egglog](https://github.com/egraphs-good/egglog/compare/saulshanabrook:egg-smol:a555b2f5e82c684442775cc1a5da94b71930113c...b0db06832264c9b22694bd3de2bdacd55bbe9e32)
- Fix bug with non glob star import
- Fix bug extracting functions

## 8.0.0 (2024-10-17)

- Adds ability to use anonymous functions where callables are needed. These are automatically transformed to egglog
  functions with default rewrites.
- Upgrade [egglog](https://github.com/egraphs-good/egglog/compare/fb4a9f114f9bb93154d6eff0dbab079b5cb4ebb6...saulshanabrook:egg-smol:a555b2f5e82c684442775cc1a5da94b71930113c)
  - Adds source annotations to expressions for tracebacks
  - Adds ability to inline other functions besides primitives in serialized output
- Adds `remove` and `set` methods to `Vec`
- Upgrades to use the new egraph-visualizer so we can have interactive visualizations

## 7.2.0 (2024-05-23)

- Adds ability to use function bodies as default rewrites ([#167](https://github.com/egraphs-good/egglog-python/pull/167))
- Fixed bug with creating empty maps and adding to maps ([#168](https://github.com/egraphs-good/egglog-python/pull/168))

## 7.1.0 (2024-05-03)

## New Feaatures

- Upgrade [egglog](https://github.com/egraphs-good/egglog/compare/0113af1d6476b75d4319591cc3d675f96a71cdc5...fb4a9f114f9bb93154d6eff0dbab079b5cb4ebb6) ([#143](https://github.com/egraphs-good/egglog-python/pull/143))
  - Adds `bindings.UnstableCombinedRulset` to commands
  - Adds `UnstableFn` sort
- Adds support for first class functions as values using Python's built in `Callable` syntax and `partial`.
- Adds way to combine ruleset with `r1 | r2` syntax or the experimental `unstable_combine_rulesets(*rs, name=None)` function.

## Minor improvements

- Fixes a bug where you could not write binary dunder methods (like `__add__`) that didn't have symetric arguments
- Use function name as ruleset name by default when creating ruleset from function
- Adds ability to refer to methods and property off of classes instead of only off of instances (i.e. `Math.__add__(x, y)`)

## 7.0.0 (2024-04-27)

- Defers adding rules in functions until they are used, so that you can use types that are not present yet.
- Removes ability to set custom default ruleset for egraph. Either just use the empty default ruleset or explicitly set it for every run
- Automatically mark Python builtin operators as preserved if they must return a real Python value
- Properly pretty print all items (rewrites, actions, exprs, etc) so that expressions are de-duplicated and state is handled correctly.
- Add automatic releases from github manual action

## 6.1.0 (2024-03-06)

- Upgrade [egglog](https://github.com/egraphs-good/egglog/compare/4cc011f6b48029dd72104a38a2ca0c7657846e0b...0113af1d6476b75d4319591cc3d675f96a71cdc5)
  - Adds subsume action
- Makes all objects besides EGraphs "sendable" aka threadsafe ([#129](https://github.com/egraphs-good/egglog-python/pull/129))

## 6.0.1 (2024-02-28)

- Upgrade dependencies, including [egglog](https://github.com/egraphs-good/egglog/compare/ceed816e9369570ffed9feeba157b19471dda70d...4cc011f6b48029dd72104a38a2ca0c7657846e0b)
- Fix bug where saturate wasn't properly getting translated.

## 6.0.0 (2024-02-06)

### Remove modules / Auto register functions/classes

You can now create classes and functions without an EGraph! They will be automatically registered on any EGraph if they
are used in any of the rules or commands. This means the methods to add functions/classes on an EGraph are deprecated and
moved to the top level module:

- `egraph.class_` -> Removed, simply subclass from `egglog.Expr`
- `egraph.method` -> `egglog.method`
- `egraph.function` -> `egglog.function`
- `egraph.relation` -> `egglog.relation`
- `egraph.ruleset` -> `egglog.Ruleset`
- `egraph.Module` -> Removed

The goal of this change is to remove the complexity of `Module`s and remove the need to think about what functions/classes
need to be registered for each `EGraph`.

In turn, if you want to collect a set of rules, you can do that with a ruleset. Whenever you now run a ruleset or schedule,
the ruleset will be automatically registered on the EGraph.

For backwards compatability, the existing methods and functions are preserved, to make this easier to adopt. They will
all now raise deprication warnings.

### Allow future type references in classes

Classes can now reference types that have not been defined yet, as long as they are defined before the class is used in a
rule or expression. For example:

```python
class A(Expr):
    def __init__(self, b: B) -> None: ...


class B(Expr): ...
```

### Top level commands

We can now simplify and check expressions without explicity making an EGraph:

```python
check(<fact>, [<schedule>], *[<actions>])
# is equivalent to
e = EGraph()
e.register(*<actions>)
e.run(<schedule>)
e.check(<fact>)

simplify(<expr>, [<schedule>])
# is equivalent to
EGraph().simplify(<expr>, [<schedule>])
```

## 5.0.0 (2024-01-16)

- Move egglog `!=` function to be called with `ne(x).to(y)` instead of `x != y` so that user defined expressions
  can

## 4.0.1 (2023-11-27)

- Fix keyword args for `__init__` methods (#96)[https://github.com/metadsl/egglog-python/pull/96].

## 4.0.0 (2023-11-24)

- Fix `as_egglog_string` proprety.
- Move `EGraph.eval_fn` to `py_eval_fn` since it doesn't need the `EGraph` anymore.

## 3.1.0 (2023-11-21)

- Update graphs to include more compact Python names of functions (#79)[https://github.com/metadsl/egglog-python/pull/79].
- Add `as_egglog_string` property to get egglog source from e-graph (#82)[https://github.com/metadsl/egglog-python/pull/82].
- Add `include_cost` flag to `egraph.extract` to return the integer cost as well as an expression (#86)[https://github.com/metadsl/egglog-python/pull/86].
- Automatically try converting arguments to `eq`, `rewrite`, `set_`, and `union` to the correct type (#84)[https://github.com/metadsl/egglog-python/pull/84].
- Update RTD name to new project name of `egglog-python` from `egg-smol-python` (#18)[https://github.com/egraphs-good/egglog-python/pull/18].
- Move project to egraphs-good org!

## 3.0.0 (2023-11-19)

Add support for outputing the serialization e-graph from the low level bindings. Note that this is not yet exposed a the high level yet.

This removes the existing to graphviz function on the EGraph low level binding and moves it to a method on the serialized EGraph.

See (#78)[https://github.com/egraphs-good/egglog-python/pull/78] for more details.

## 2.0.0 (2023-11-17)

## Simplify accessing primitives

Previously, there was no public way of turning an egglog primitive, i.e. `i64(10)`, into a Python primitive, i.e. `int(10)`. Now there is a `egraph.eval(...)` method which will evaluate a primitive expression and return a Python object.

We also change the `PyObject` primitive to behave similarly. Instead of calling `egraph.load_object(pyobj)` you can now call `egraph.eval(pyobj)` to get the underlying Python object. Also, to unify it with the other objects, you can create a `PyObject` by using the constructor instead of `egraph.save_object(pyobj)`.

## Bug fixes

- Properly expose `birewrite` at top level (#72)[https://github.com/egraphs-good/egglog-python/pull/72].
- Fix generation of graphviz interactive SVGs in docs.

## Enhancements

- Added PyData lighting talk and Portland state talk to [explanations](./explanation).
- Add experimental `jit` decorator to wrap all ndarray/numba functionality together.
- Switch to Ruff for linting

## 1.0.1 (2023-10-26)

- Adds youtube video to [presentation slides](./explanation/2023_07_presentation).

## 1.0.0 (2023-10-26)

### Breaking Changes

- Test on Python 3.9 - 3.11, stop testing on 3.8 to follow Scientific Python versioning policy
- Bump [egglog dep](https://github.com/egraphs-good/egglog/compare/45d05e727cceaab13413b4e51a60ee3be9fbf403...ceed816e9369570ffed9feeba157b19471dda70d)
  - Adds `Bool` builtin
  - Rename `PrintTable` command to `PrintFunction`
  - Change extract command back to taking an expression instead of a fact
  - Adds `numer` and `denom` functions to `Rational` sort.
  - Adds `terms_encoding` boolean flag for creating an EGraph
  - Allow print size command to be called with no args to print all sizes
  - Add `rebuild` method for sets, maps, and vecs.

### New Features

- Add ability to print egglog string of module with `.as_egglog_string`
- Add ability to visualize changes in egraph as it runs with `.saturate()`
- Add ability to make functions and module unextractable as well as increase the cost of a whole module.
- Convert reflected methods based on both types
- Allow specifying custom costs for conversions
- In `py_exec` make a temporary file with source for tracebacks
- Add an experimental Array API implementation with a scikit-learn test

## 0.7.0 (2023-10-04)

- Bump [egglog dep](https://github.com/egraphs-good/egglog/compare/4d67f262a6f27aa5cfb62a2cfc7df968959105df...45d05e727cceaab13413b4e51a60ee3be9fbf403)

### New Features

- Adds ability for custom user defined types in a union for proper static typing with conversions [#49](https://github.com/egraphs-good/egglog-python/pull/49)
- Adds `py_eval` function to `EGraph` as a helper to eval Python code. [#49](https://github.com/egraphs-good/egglog-python/pull/49)
- Adds on hover behavior for edges in graphviz SVG output to make them easier to trace [#49](https://github.com/egraphs-good/egglog-python/pull/49)
- Adds `egglog.exp.program_gen` module that will compile expressions into Python statements/functions [#49](https://github.com/egraphs-good/egglog-python/pull/49)
- Adds `py_exec` primitive function for executing Python code [#49](https://github.com/egraphs-good/egglog-python/pull/49)

### Bug fixes

- Clean up example in tutorial with demand based expression generation [#49](https://github.com/egraphs-good/egglog-python/pull/49)

## 0.6.0 (2023-09-20)

- Bump [egglog dep](https://github.com/egraphs-good/egglog/compare/c83fc750878755eb610a314da90f9273b3bfe25d...4d67f262a6f27aa5cfb62a2cfc7df968959105df)

### Breaking Changes

- Switches `RunReport` to include more granular timings

### New Features

- Add ability to pass `seminaive` flag to Egraph to replicate `--naive` CLI flag [#48](https://github.com/egraphs-good/egglog-python/pull/48)
- Add ability to inline leaves $n$ times instead of just once for visualization [#48](https://github.com/egraphs-good/egglog-python/pull/48)
- Add `Relation` and `PrintOverallStatistics` low level commands [#46](https://github.com/egraphs-good/egglog-python/pull/46)
- Adds `count-matches` and `replace` string commands [#46](https://github.com/egraphs-good/egglog-python/pull/46)

### Uncategorized

- Added initial supported for Python objects [#31](https://github.com/egraphs-good/egglog-python/pull/31)

  - Renamed `BaseExpr` to `Expr` for succinctness
  - Add [slides for zoom presentation with Open Teams](explanation/2023_07_presentation)
  - Started adding tutorial for using with array API and sklearn], using this to drive
    the support for more Python integration
  - Added a PyObject sort with the `save_object` and `load_object` egraphs methods and the `exec`
  - Added more general mechanism to upcast Python arguments into egglog expressions, by registering `converter`s
  - Added support for default arguments (this required refactoring declerations so that pretty printing can lookup expressions)
  - Added support for properties
  - Added support for passing args as keywords
  - Add support for pure Python methods, using the `preserve` kwarg to implement functions like `__bool__` on expressions.
  - Fix `__str__` method when pretty printing breaks.
  - Added to/from i64 to i64 methods.
  - Upgraded `egg-smol` dependency ([changes](https://github.com/saulshanabrook/egg-smol/compare/353c4387640019bd2066991ee0488dc6d5c54168...2ac80cb1162c61baef295d8e6d00351bfe84883f))

- Add support for functions which mutates their args, like `__setitem__` [#35](https://github.com/egraphs-good/egglog-python/pull/35)
- Makes conversions transitive [#38](https://github.com/egraphs-good/egglog-python/pull/38)
- Add support for reflective operators [#39](https://github.com/egraphs-good/egglog-python/pull/39)
  - Make reflective operators map directly to non-reflective [#40](https://github.com/egraphs-good/egglog-python/pull/40)
- Includes latest egglog changes [#42](https://github.com/egraphs-good/egglog-python/pull/42)
  - Switches to termdag introduced in [egglog #176](https://github.com/egraphs-good/egglog/pull/176)
  - Removes custom fork of egglog now that visualizations are in core
  - Adds int and float to string functions
  - Switches `define` to `let`
- Tidy up notebook appearence [#43](https://github.com/egraphs-good/egglog-python/pull/43)
  - Display expressions as code in Jupyter notebook
  - Display all expressions when graphing
- Start adding to string support [#45](https://github.com/egraphs-good/egglog-python/pull/45)
  - Fix adding rules for sorts defined in other modules
  - Split out array API into multiple module
  - tidy up docs homepage

## 0.5.1 (2023-07-18)

- Added support for negation on `f64` sort
- Upgraded `egg-smol` dependency ([changes](https://github.com/saulshanabrook/egg-smol/compare/4b7ec0a640b430bc86ec1d9f79e38a06e62c0cb7...353c4387640019bd2066991ee0488dc6d5c54168))

## 0.5.0 (2023-05-03)

- Renamed `config()` to `run()` to better match `egglog` command
- Fixed `relation` type signature
- Added default limit of 1 to `run()` to match `egglog` command and moved to second arg
- Upgraded `egglog` dependency ([changes](https://github.com/egraphs-good/egglog/compare/30feaaab88452ec4b6c5f7a199345298bac2dd0f...39b199d9bfce9cc47d0c54977279c5b04231e717))
  - Added `Set` sort and removed set method from `Map`
  - Added `Vec` sort
  - Added support for variable args for builtin functions, to use in creation of `Vec` and `Set` sorts.
  - Added suport for joining `String`s
- Switch generated egg names to use `.` as seperate (i.e. `Math.__add__`) instead of `_` (i.e. `Math___add__`)
- Adds support for modules to define functions/sorts/rules without executing them, for reuse in other modules
  - Moved simplifying and running rulesets to the `run` and `simplify` methods on the `EGraph` from those methods on the `Ruleset` since we can now create `Rulset`s for modules which don't have an EGraph attached and can't be run
- Fixed extracting classmethods which required generic args to cls
- Added support for alternative way of creating variables using functions
- Add NDarray example
- Render EGraphs with `graphviz` in the notebook (used in progress egglog PR).
  - Add images to doc examples
- Add `%%egglog` magic to the notebook

## 0.4.0 (2023-05-03)

- Change name to `egglog` from `egg-smol`, to mirror [upstream change](https://github.com/egraphs-good/egglog/commit/9484242f025f6c2adb6f29d75a45dd77b0eaad57). Note that all previous versions are published under the `egg-smol` PyPi package while this and later are under `egglog`.

## 0.3.1 (2023-05-02)

- Fix bug calling methods on paramterized types (e.g. `Map[i64, i64].empty().insert(i64(0), i64(1))`)
- Fix bug for Unit type (egg name is `Unit` not `unit`)
- Use `@class_` decorator to force subclassing `Expr`
- Workaround extracting definitions until [upstream is fixed](https://github.com/egraphs-good/egglog/pull/140)
- Rename `Map.map_remove` to `Map.remove`.
- Add lambda calculus example

## 0.3.0 (2023-04-26)

- [Upgrade `egglog` from `08a6e8fecdb77e6ba72a1b1d9ff4aff33229912c` to `6f2633a5fa379487fb389b80fc1225866f8b8c1a`.](https://github.com/egraphs-good/egglog-python/pull/14)

## 0.2.0 (2023-03-27)

This release adds support for a high level API for e-graphs.

There is an examples of the high level API in the [tutorials](tutorials/getting-started).
