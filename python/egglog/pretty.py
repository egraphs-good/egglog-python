"""
Pretty printing for declarations.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import batched
from textwrap import indent
from typing import TypeAlias, assert_never

import black
import cloudpickle

from .declarations import *

__all__ = [
    "BINARY_METHODS",
    "UNARY_METHODS",
    "pretty_callable_ref",
    "pretty_decl",
]
MAX_LINE_LENGTH = 110
LINE_DIFFERENCE = 10
BLACK_MODE = black.Mode(line_length=180)

# Use this special character in place of the args, so that if the args are inlined
# in the viz, they will replace it
ARG_STR = "·"

# Special methods which we might want to use as functions
# Mapping to the operator they represent for pretty printing them
# https://docs.python.org/3/reference/datamodel.html
BINARY_METHODS = {
    "__lt__": "<",
    "__le__": "<=",
    "__eq__": "==",
    "__ne__": "!=",
    "__gt__": ">",
    "__ge__": ">=",
    # Numeric
    "__add__": "+",
    "__sub__": "-",
    "__mul__": "*",
    "__matmul__": "@",
    "__truediv__": "/",
    "__floordiv__": "//",
    "__mod__": "%",
    # TODO: Support divmod, with tuple return value
    # "__divmod__": "divmod",
    # TODO: Three arg power
    "__pow__": "**",
    "__lshift__": "<<",
    "__rshift__": ">>",
    "__and__": "&",
    "__xor__": "^",
    "__or__": "|",
}


UNARY_METHODS = {
    "__pos__": "+",
    "__neg__": "-",
    "__invert__": "~",
}

NAMED_UNARY_METHODS = {
    "__abs__": "abs",
    "__round__": "round",
    "__trunc__": "trunc",
    "__floor__": "floor",
    "__ceil__": "ceil",
}

AllDecls: TypeAlias = (
    RulesetDecl
    | CombinedRulesetDecl
    | CommandDecl
    | ActionDecl
    | FactDecl
    | ExprDecl
    | ScheduleDecl
    | BackOffDecl
    | EGraphDecl
    | TypedExprDecl
)


def pretty_decl(
    decls: Declarations, decl: AllDecls, *, wrapping_fn: str | None = None, ruleset_ident: Ident | None = None
) -> str:
    """Print the declaration as a final expression preceded by any statements it needs."""
    pretty = PrettyContext(decls)
    if ruleset_ident is None:  # A named ruleset prints just its name.
        pretty.traversal(decl, toplevel=True)
    expr = pretty.render(decl, ruleset_ident=ruleset_ident)
    if wrapping_fn:
        expr = f"{wrapping_fn}({expr})"
    program = "\n".join([*pretty.statements, expr])
    # First unparse AST to get consistent formatting, then use black to format it nicely
    try:
        ast_tree = ast.parse(program, mode="exec")
    except SyntaxError:
        return program
    program = ast.unparse(ast_tree)
    try:
        # TODO: Try replacing with ruff for speed
        # https://github.com/amyreese/ruff-api
        return black.format_str(program, mode=BLACK_MODE).strip()
    except black.parsing.InvalidInput:
        return program


def pretty_callable_ref(
    decls: Declarations,
    ref: CallableRef,
    first_arg: TypedExprDecl | None = None,
    bound_tp_params: tuple[JustTypeRef, ...] | None = None,
    include_all_args: bool = False,
) -> str:
    """
    Pretty print a callable reference, using a dummy value for
    the args if the function is not in the form `f(x, ...)`.

    To be used in the visualization.
    """
    if ref == FunctionRef(Ident.builtin("!=")):
        return "!="

    if isinstance(ref, UnnamedFunctionRef):
        body = pretty_decl(decls, PartialCallDecl(CallDecl(ref)))
        return f"({body})({', '.join([ARG_STR] * len(ref.args))})" if include_all_args else body

    # Pass in three dummy args, which are the max used for any operation that
    # is not a generic function call
    signature = decls.get_callable_decl(ref).signature

    def concrete_type(tp: TypeOrVarRef) -> JustTypeRef:
        match tp:
            case TypeVarRef():
                return JustTypeRef(Ident.builtin("Unit"))
            case TypeRefWithVars(ident, type_args):
                return JustTypeRef(ident, tuple(concrete_type(arg) for arg in type_args))

    if isinstance(signature, FunctionSignature):
        args = [TypedExprDecl(concrete_type(tp), UnboundVarDecl(ARG_STR)) for tp in signature.arg_types]
    else:
        args = []
    args.extend(
        TypedExprDecl(JustTypeRef(Ident.builtin("Unit")), UnboundVarDecl(ARG_STR)) for _ in range(3 - len(args))
    )
    context = PrettyContext(decls)
    if first_arg is not None:
        args[0] = first_arg
        context.traversal(first_arg)
    res = context._call_inner(ref, args, bound_tp_params=bound_tp_params, parens=False)
    # Either returns a function or a function with args. If args are provided, they would just be called,
    # on the function, so return them, because they are dummies
    if isinstance(res, tuple):
        # If we want to include all args as ARG_STR, then we need to figure out how many to use
        # used for set_cost so that `cost(E(...))` will show up as a call
        if include_all_args:
            assert isinstance(signature, FunctionSignature)
            correct_args = args[: len(signature.arg_types)]
            return f"{res[0]}({', '.join(context(a, parens=False, unwrap_lit=res[2]) for a in correct_args)})"
        res = res[0]
    return "\n".join([*context.statements, res])


# TODO: Print callable references such as Math.__add__ without placeholder arguments.


@dataclass
class TraverseContext:
    """Count uses and collect names separately in each function body."""

    # All expressions we have seen (incremented the parent counts of all children)
    _seen: set[AllDecls] = field(default_factory=set)
    # The number of parents for each expressions
    parents: Counter[AllDecls] = field(default_factory=Counter)

    # The names a local parameter or temporary would hide.
    references: set[str] = field(default_factory=set)
    # Number of nested expressions until the next temporary.
    depths: dict[TypedExprDecl, int] = field(default_factory=dict)
    functions: dict[UnnamedFunctionRef, TraverseContext] = field(default_factory=dict)

    def _visit_expr(self, root: TypedExprDecl) -> None:
        for node, args in root.postorder():
            if node in self.depths:
                continue
            self.parents.update(args)
            self.parents[node.expr] += 1
            depth = max((self.depths[a] for a in args), default=0) + 1
            # Split long chains before Python runs out of parser or recursion depth.
            self.depths[node] = 0 if depth >= 96 else depth
            match node.expr:
                case LetRefDecl(name):
                    self.references.add(name)
                case GetCostDecl(ref):
                    self.references.add("get_cost")
                    self._visit_ref(ref, False)
                case CallDecl(ref) | PartialCallDecl(CallDecl(ref)):
                    self._visit_ref(ref, isinstance(node.expr, PartialCallDecl))

    def _visit_ref(self, ref: CallableRef, partial: bool) -> None:
        match ref:
            case UnnamedFunctionRef((), res):
                # Parameterless functions can share temporaries with their caller.
                self(res)
            case UnnamedFunctionRef(_, res):
                if ref not in self.functions:
                    child = self.functions[ref] = TraverseContext()
                    child(res)
                    self.references.update(child.references)
            case _ if partial:
                self.references.update(("partial", ref.ident.name))
            case MethodRef(_, method):
                if helper := NAMED_UNARY_METHODS.get(method):
                    self.references.add(helper)
            case FunctionRef(Ident("!=")):
                self.references.add("ne")
            case _:
                self.references.add(ref.ident.name)

    def __call__(self, decl: AllDecls, toplevel: bool = False) -> None:  # noqa: C901, PLR0912
        if not toplevel:
            self.parents[decl] += 1
        if decl in self._seen:
            return
        match decl:
            case RewriteDecl(_, lhs, rhs, conditions) | BiRewriteDecl(_, lhs, rhs, conditions):
                self(lhs)
                self(rhs)
                for cond in conditions:
                    self(cond)
            case RuleDecl(head, body, _, _, _):
                for action in head:
                    self(action)
                for fact in body:
                    self(fact)
            case SetDecl(_, lhs, rhs) | UnionDecl(_, lhs, rhs) | EqDecl(_, lhs, rhs):
                self(lhs)
                self(rhs)
            case LetDecl(_, d) | ExprActionDecl(d) | ExprFactDecl(d):
                self(d)
            case ChangeDecl(_, d, _) | SaturateDecl(d) | RepeatDecl(d, _) | ActionCommandDecl(d):
                self(d)
            case PanicDecl(_) | UnboundVarDecl(_) | LetRefDecl(_) | LitDecl(_) | PyObjectDecl(_):
                pass
            case SequenceDecl(decls) | RulesetDecl(decls):
                for de in decls:
                    if isinstance(de, DefaultRewriteDecl):
                        continue
                    self(de)
            case CallDecl(ref, exprs, _) | GetCostDecl(ref, exprs):
                self._visit_ref(ref, False)
                for expr in exprs:
                    self(expr)
            case RunDecl(_, until, scheduler):
                if until:
                    for f in until:
                        self(f)
                if scheduler:
                    self(scheduler)
            case PartialCallDecl(c):
                self(c)
            case CombinedRulesetDecl(_):
                pass
            case DefaultRewriteDecl():
                pass
            case SetCostDecl(_, e, c):
                self(e)
                self(c)
            case BackOffDecl() | ValueDecl():
                pass
            case LetSchedulerDecl(scheduler, schedule):
                self(scheduler)
                self(schedule)
            case DummyDecl():
                pass
            case EGraphDecl() as eg:
                for a in eg.to_actions:
                    self(a)
            case TypedExprDecl():
                self._visit_expr(decl)
            case _:
                assert_never(decl)

        self._seen.add(decl)


@dataclass
class PrettyContext:
    """Collect assignments and render an expression in one Python scope."""

    decls: Declarations
    traversal: TraverseContext = field(default_factory=TraverseContext)
    local: bool = False
    reserved: set[str] = field(default_factory=set)

    # All the expressions we have saved as names
    names: dict[AllDecls, str] = field(default_factory=dict)
    # A list of statements assigning variables or calling destructive ops
    statements: list[str] = field(default_factory=list)
    # Mapping of type to the number of times we have generated a name for that type, used to generate unique names
    _gen_name_types: dict[str, int] = field(default_factory=lambda: defaultdict(lambda: 0))

    def render(self, decl: AllDecls, *, ruleset_ident: Ident | None = None) -> str:
        # Depth resets are in postorder, so each segment can use previously named segments.
        for node, depth in self.traversal.depths.items():
            if depth == 0:
                self.names[node] = self._name_expr(node.tp.ident.name, self(node), copy_identifier=False)
        return self(decl, ruleset_ident=ruleset_ident)

    def __call__(
        self, decl: AllDecls, *, unwrap_lit: bool = False, parens: bool = False, ruleset_ident: Ident | None = None
    ) -> str:
        if decl in self.names:
            return self.names[decl]
        expr, tp_name = self.uncached(decl, unwrap_lit=unwrap_lit, parens=parens, ruleset_ident=ruleset_ident)
        # We use a heuristic to decide whether to name this sub-expression as a variable.
        # The rough goal is to reduce the number of newlines, given our line length of ~180
        # We determine it's worth making a new line for this expression if the total characters
        # it would take up is > than some constant (~ line length).
        line_diff: int = len(expr) - LINE_DIFFERENCE
        n_parents = self.traversal.parents[decl]
        if n_parents > 1 and (
            n_parents * line_diff > MAX_LINE_LENGTH
            # Repeating a small subexpression can expand a shared function body exponentially.
            or (
                self.local
                and isinstance(decl, TypedExprDecl)
                and isinstance(decl.expr, CallDecl | PartialCallDecl | GetCostDecl)
            )
            # Schedulers with multiple parents need to be the same object, b/c are created with hidden UUIDs
            or tp_name == "scheduler"
        ):
            self.names[decl] = expr_name = self._name_expr(tp_name, expr, copy_identifier=False)
            return expr_name
        return expr

    def uncached(  # noqa: C901, PLR0911, PLR0912
        self, decl: AllDecls, *, unwrap_lit: bool, parens: bool, ruleset_ident: Ident | None
    ) -> tuple[str, str]:
        """
        Returns a tuple of a string value of the declaration and the "type" to use when create a memoized cached version
        for deduplication.
        """
        match decl:
            case LitDecl(value):
                match value:
                    case None:
                        return "Unit()", "Unit"
                    case bool(b):
                        return str(b) if unwrap_lit else f"Bool({b})", "Bool"
                    case int(i):
                        return str(i) if unwrap_lit else f"i64({i})", "i64"
                    case float(f):
                        return str(f) if unwrap_lit else f"f64({f})", "f64"
                    case str(s):
                        return repr(s) if unwrap_lit else f"String({s!r})", "String"
                assert_never(value)
            case UnboundVarDecl(name) | LetRefDecl(name):
                return name, name
            case CallDecl(_, _, _):
                return self._call(decl, parens)
            case PartialCallDecl(CallDecl(ref, typed_args, bound)):
                if isinstance(ref, InitRef) and self.decls.get_callable_decl(ref).signature == "collection-of":
                    return self._collection(JustTypeRef(ref.ident, bound), list(typed_args), partial=True), "fn"
                return self._pretty_partial(ref, list(typed_args), parens), "fn"
            case PyObjectDecl(pickled):
                value = cloudpickle.loads(pickled)
                value_str = repr(value)
                if not is_valid_python_expr(value_str):
                    # If this isn't a valid python expr, represent as string
                    value_str = f"eval({value_str!r})"
                return value_str if unwrap_lit else f"PyObject({value_str})", "PyObject"
            case ActionCommandDecl(action):
                return self(action), "action"
            case RewriteDecl(_, lhs, rhs, conditions) | BiRewriteDecl(_, lhs, rhs, conditions):
                args = ", ".join(map(self, (rhs, *conditions)))
                fn = "rewrite" if isinstance(decl, RewriteDecl) else "birewrite"
                return f"{fn}({self(lhs)}).to({args})", "rewrite"
            case RuleDecl(head, body, name, eval_mode, no_decomp):
                args = list(map(self, body))
                if name:
                    args.append(f"name={name!r}")
                if eval_mode != "seminaive":
                    args.append(f"eval_mode={eval_mode!r}")
                if no_decomp:
                    args.append("no_decomp=True")
                r = ", ".join(map(self, head))
                return f"rule({', '.join(args)}).then({r})", "rule"
            case SetDecl(_, lhs, rhs):
                return f"set_({self(lhs)}).to({self(rhs)})", "action"
            case UnionDecl(_, lhs, rhs):
                return f"union({self(lhs)}).with_({self(rhs)})", "action"
            case LetDecl(name, expr):
                return f"let({name!r}, {self(expr.expr)})", "action"
            case ExprActionDecl(expr):
                return self(expr.expr), "action"
            case ExprFactDecl(expr):
                return self(expr.expr), "fact"
            case ChangeDecl(_, expr, change):
                return f"{change}({self(expr)})", "action"
            case PanicDecl(s):
                return f"panic({s!r})", "action"
            case SetCostDecl(_, expr, cost):
                return f"set_cost({self(expr)}, {self(cost, unwrap_lit=True)})", "action"
            case EqDecl(_, left, right):
                return f"eq({self(left)}).to({self(right)})", "fact"
            case RulesetDecl(rules):
                if ruleset_ident:
                    return f"ruleset(name={ruleset_ident.name!r})", f"ruleset_{ruleset_ident.name}"
                args = ", ".join(self(r) for r in rules if not isinstance(r, DefaultRewriteDecl))
                return f"ruleset({args})", "ruleset"
            case CombinedRulesetDecl(rulesets):
                list_args = [r.name for r in rulesets]
                if ruleset_ident:
                    list_args.append(f"name={ruleset_ident.name!r})")
                return (f"unstable_combine_rulesets({', '.join(list_args)})", "combined_ruleset")
            case SaturateDecl(schedule):
                return f"{self(schedule, parens=True)}.saturate()", "schedule"
            case RepeatDecl(schedule, times):
                return f"{self(schedule, parens=True)} * {times}", "schedule"
            case SequenceDecl(schedules):
                if len(schedules) == 2:
                    return f"{self(schedules[0], parens=True)} + {self(schedules[1], parens=True)}", "schedule"
                args = ", ".join(map(self, schedules))
                return f"seq({args})", "schedule"
            case LetSchedulerDecl(scheduler, schedule):
                return f"{self(scheduler, parens=True)}.scope({self(schedule, parens=True)})", "schedule"
            case RunDecl(ruleset_ident, until, scheduler):
                if ruleset_ident.name == "" and ruleset_ident not in self.decls._rulesets:
                    ruleset_str = None
                else:
                    ruleset = self.decls._rulesets[ruleset_ident]
                    ruleset_str = self(ruleset, ruleset_ident=ruleset_ident)
                if not until and not scheduler:
                    return "run()" if ruleset_str is None else ruleset_str, "schedule"
                arg_lst = ["None" if ruleset_str is None else ruleset_str, *map(self, until or [])]
                if scheduler:
                    arg_lst.append(f"scheduler={self(scheduler)}")
                return f"run({', '.join(arg_lst)})", "schedule"
            case DefaultRewriteDecl():
                msg = "implicit rewrites should not be pretty printed"
                raise TypeError(msg)
            case BackOffDecl(_, match_limit, ban_length, persistent):
                list_args = []
                if match_limit is not None:
                    list_args.append(f"match_limit={match_limit}")
                if ban_length is not None:
                    list_args.append(f"ban_length={ban_length}")
                rendered = f"back_off({', '.join(list_args)})"
                if persistent:
                    rendered += ".persistent()"
                return rendered, "scheduler"
            case ValueDecl(value):
                return str(value), "value"
            case DummyDecl():
                return "__InternalDummyValueShouldNotBeSeenOpenAnIssue()", "dummy"
            case GetCostDecl(ref, args):
                return f"get_cost({self(CallDecl(ref, args))})", "get_cost"
            case EGraphDecl() as eg:
                return f"EGraph({', '.join(map(self, eg.to_actions))}).freeze()", "egraph"
            case TypedExprDecl(tp, expr):
                return (
                    self(expr, unwrap_lit=unwrap_lit, ruleset_ident=ruleset_ident, parens=parens),
                    tp.ident.name,
                )
        assert_never(decl)

    def _call(
        self,
        decl: CallDecl,
        parens: bool,
    ) -> tuple[str, str]:
        """
        Pretty print the call. Also returns if it was saved as a name.

        :param parens: If true, wrap the call in parens if it is a binary method call.
        """
        args = list(decl.args)
        ref = decl.callable
        # Special case !=
        if decl.callable == FunctionRef(Ident.builtin("!=")):
            l, r = self(args[0]), self(args[1])
            return f"ne({l}).to({r})", "Unit"
        signature = self.decls.get_callable_decl(ref).signature
        if signature == "collection-of":
            assert isinstance(ref, InitRef)
            tp = JustTypeRef(ref.ident, decl.bound_tp_params)
            return self._collection(tp, args), ref.ident.name

        # Determine how many of the last arguments are defaults, by iterating from the end and comparing the arg with the default
        n_defaults = 0
        # Dont try counting defaults for function application
        if isinstance(signature, FunctionSignature):
            for arg, default in zip(
                reversed(args), reversed(signature.arg_defaults), strict=not signature.var_arg_type
            ):
                if arg.expr != default:
                    break
                n_defaults += 1
        if n_defaults:
            args = args[:-n_defaults]

        # If this is a function application, the type is the first type arg of the function object
        if signature == "fn-app":
            tp_name = decl.args[0].tp.args[0].ident.name
        else:
            assert isinstance(signature, FunctionSignature)
            tp_name = signature.semantic_return_type.ident.name
        if isinstance(signature, FunctionSignature) and signature.mutates:
            first_arg = args[0]
            expr_str = self(first_arg)
            # A captured receiver can also be used outside this scope.
            shared = self.local or self.traversal.parents[first_arg] > 1
            self.names[decl] = expr_name = self._name_expr(tp_name, expr_str, copy_identifier=shared)
            # Set the first arg to be the name of the mutated arg and return the name
            args[0] = TypedExprDecl(args[0].tp, LetRefDecl(expr_name))
        else:
            expr_name = None
        res = self._call_inner(ref, args, decl.bound_tp_params, parens)
        expr = (
            (f"{res[0]}({', '.join(self(a, parens=False, unwrap_lit=res[2]) for a in res[1])})")
            if isinstance(res, tuple)
            else res
        )
        # If we have a name, then we mutated
        if expr_name:
            self.statements.append(expr)
            return expr_name, tp_name
        return expr, tp_name

    def _collection(self, tp: JustTypeRef, args: list[TypedExprDecl], *, partial: bool = False) -> str:
        if not args:
            return f"UnstableFn({tp})" if partial else f"{tp}()"
        prefix = f"UnstableFn({tp}, " if partial else f"{tp}("
        # A bare Python callable cannot supply an inferred collection element type.
        items = [
            f"convert({self(a)}, {a.tp})" if not tp.args and isinstance(a.expr, PartialCallDecl) else self(a)
            for a in args
        ]
        if tp.ident == Ident.builtin("Map"):
            # Only use a dict when Python cannot collapse authored pairs or compare symbolic keys.
            distinct = {
                key.expr.parts
                for key in args[::2]
                if isinstance(key.expr, LitDecl) and type(key.expr.value) in (int, str, bool)
            }
            if len(distinct) * 2 == len(args):
                body = ", ".join(f"{k}: {v}" for k, v in batched(items, 2))
                return f"{prefix}{{{body}}})"
            items = [f"({k}, {v})" for k, v in batched(items, 2)]
        return f"{prefix}[{', '.join(items)}])"

    def _call_inner(  # noqa: C901, PLR0911, PLR0912
        self,
        ref: CallableRef,
        args: list[TypedExprDecl],
        bound_tp_params: tuple[JustTypeRef, ...] | None,
        parens: bool,
    ) -> tuple[str, list[TypedExprDecl], bool] | str:
        """
        Pretty print the call, returning either the full function call or a tuple of the function and the args.
        """
        match ref:
            case FunctionRef(Ident(name)):
                return name, args, True
            case ClassMethodRef(class_name, method_name):
                tp_ref = JustTypeRef(class_name, bound_tp_params or ())
                # Generic calls retain wrappers so their class parameters remain inferable from the arguments.
                unwrap_lit = not self.decls.get_class_decl(class_name).type_vars
                return f"{tp_ref}.{method_name}", args, unwrap_lit
            case MethodRef(class_name, method_name):
                slf, *args = args
                non_str_slf = slf
                slf = self(slf, parens=True)
                cls_has_generic_params = self.decls.get_class_decl(class_name).type_vars
                # only unwrap literals if the class doesn't have generic params, otherwise we might lose type information that is needed for the method call
                unwrap_lit = not cls_has_generic_params
                match method_name:
                    case _ if method_name in UNARY_METHODS:
                        expr = f"{UNARY_METHODS[method_name]}{slf}"
                        return f"({expr})" if parens else expr
                    case _ if method_name in BINARY_METHODS:
                        expr = (
                            f"{slf} {BINARY_METHODS[method_name]} {self(args[0], parens=True, unwrap_lit=unwrap_lit)}"
                        )
                        return f"({expr})" if parens else expr
                    case "__getitem__":
                        return f"{slf}[{self(args[0], unwrap_lit=unwrap_lit)}]"
                    case "__call__":
                        return slf, args, unwrap_lit
                    case "__delitem__":
                        return f"del {slf}[{self(args[0], unwrap_lit=unwrap_lit)}]"
                    case "__setitem__":
                        return f"{slf}[{self(args[0], unwrap_lit=unwrap_lit)}] = {self(args[1], unwrap_lit=unwrap_lit)}"
                    case _ if method_name in NAMED_UNARY_METHODS:
                        return NAMED_UNARY_METHODS[method_name], [non_str_slf, *args], unwrap_lit
                    case "__getattr__" if isinstance(args[0].expr, LitDecl) and isinstance(args[0].expr.value, str):
                        return f"{slf}.{args[0].expr.value}"
                    case _:
                        return f"{slf}.{method_name}", args, unwrap_lit
            case ConstantRef(Ident(name)):
                return name
            case ClassVariableRef(Ident(class_name), variable_name):
                return f"{class_name}.{variable_name}"
            case PropertyRef(_class_name, property_name):
                return f"{self(args[0], parens=True)}.{property_name}"
            case InitRef(class_name):
                tp_ref = JustTypeRef(class_name, bound_tp_params or ())
                unwrap_lit = not self.decls.get_class_decl(class_name).type_vars
                return str(tp_ref), args, unwrap_lit
            case UnnamedFunctionRef():
                expr = self._pretty_function_body(ref, [])
                return f"({expr})", args, True
        assert_never(ref)

    def _generate_name(self, typ: str) -> str:
        while True:
            self._gen_name_types[typ] += 1
            name = f"_{typ}_{self._gen_name_types[typ]}"
            if name not in self.reserved and name not in self.traversal.references:
                return name

    def _name_expr(self, tp_name: str, expr_str: str, copy_identifier: bool) -> str:
        # tp_name =
        # If the thing we are naming is already a variable, we don't need to name it
        if expr_str.isidentifier():
            if copy_identifier:
                name = self._generate_name(tp_name)
                self.statements.append(f"{name} = copy({expr_str})")
            else:
                name = expr_str
        else:
            name = self._generate_name(tp_name)
            self.statements.append(f"{name} = {expr_str}")
        return name

    def _pretty_partial(self, ref: CallableRef, args: list[TypedExprDecl], parens: bool) -> str:
        """
        Returns a partial function call as a string.
        """
        match ref:
            case FunctionRef(Ident(name)):
                fn = name
            case UnnamedFunctionRef():
                res = self._pretty_function_body(ref, args)
                return f"({res})" if parens and not res.isidentifier() else res
            case (
                ClassMethodRef(Ident(class_name), method_name)
                | MethodRef(Ident(class_name), method_name)
                | PropertyRef(Ident(class_name), method_name)
            ):
                fn = f"{class_name}.{method_name}"
            case InitRef(Ident(class_name)):
                fn = class_name
            case ConstantRef(_):
                msg = "Constants should not be callable"
                raise NotImplementedError(msg)
            case ClassVariableRef(_, _):
                msg = "Class variables should not be callable"
                raise NotADirectoryError(msg)
            case _:
                assert_never(ref)
        if not args:
            return fn
        arg_strs = (
            fn,
            *(self(a, parens=False, unwrap_lit=True) for a in args),
        )
        return f"partial({', '.join(arg_strs)})"

    def _pretty_function_body(self, fn: UnnamedFunctionRef, args: list[TypedExprDecl]) -> str:
        """
        Pretty print the body of a function, partially applying some arguments.
        """
        if not fn.args:
            return f"lambda: {self(fn.res)}"

        scope = PrettyContext(
            self.decls, self.traversal.functions[fn], local=True, _gen_name_types=self._gen_name_types
        )
        scope.reserved.update(scope.traversal.references)
        # Captures resolve in the caller, before binding this function's parameters.
        for formal, arg in zip(fn.args, args, strict=False):
            value = self(arg, parens=True)
            scope.names[formal] = value
            try:
                tree = ast.parse(value, mode="eval")
            except SyntaxError:
                # Visualization labels can contain non-Python placeholders.
                continue
            scope.reserved.update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))
        params = []
        for formal in fn.args[len(args) :]:
            assert isinstance(formal.expr, UnboundVarDecl)
            name = formal.expr.name
            while name in scope.reserved:
                name = "_" + name
            scope.names[formal] = name
            scope.reserved.add(name)
            params.append(name)
        body = scope.render(fn.res)
        signature = ", ".join(params)
        if not scope.statements:
            return f"lambda {signature}: {body}" if params else f"lambda: {body}"
        name = self._generate_name("fn")
        block = "\n".join([*scope.statements, f"return {body}"])
        self.statements.append(f"def {name}({signature}):\n{indent(block, '    ')}")
        return name


def is_valid_python_expr(s: str) -> bool:
    try:
        ast.parse(s, mode="eval")
    except SyntaxError:
        return False
    return True
