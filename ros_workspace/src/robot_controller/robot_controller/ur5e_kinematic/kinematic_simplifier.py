#!/usr/bin/env python3
import ast
import importlib.util
import pathlib
import time
from fractions import Fraction

import numpy as np
import sympy as sp
from sympy.simplify.fu import TR10

ORIG = pathlib.Path(
    "/home/kovan/USTA1.1/ros_workspace/src/robot_controller/robot_controller/ur5e_kinematic/ur5e_kinematics_old.py"
)
OUT = ORIG.with_name("ur5e_kinematics.py")


def has_bigint(node):
    return any(
        isinstance(n, ast.Constant) and isinstance(n.value, int) and abs(n.value) > 10000
        for n in ast.walk(node)
    )


def get_int(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = get_int(node.operand)
        if v is not None:
            return -v
    return None


def clean_float(c: float) -> float:
    if abs(c) < 1e-14:
        return 0.0
    r = round(c, 10)
    if abs(c - r) < 1e-12:
        return 0.0 if r == 0.0 else r
    return c


def scale_expr(node, factor: Fraction):
    v = get_int(node)
    if v is not None:
        return ast.Constant(value=clean_float(float(v * factor)))
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return ast.BinOp(
                left=scale_expr(node.left, factor),
                op=node.op,
                right=scale_expr(node.right, factor),
            )
        if isinstance(node.op, ast.Mult):
            if get_int(node.left) is not None or (has_bigint(node.left) and not has_bigint(node.right)):
                return ast.BinOp(left=scale_expr(node.left, factor), op=ast.Mult(), right=node.right)
            if get_int(node.right) is not None or has_bigint(node.right):
                return ast.BinOp(left=node.left, op=ast.Mult(), right=scale_expr(node.right, factor))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return ast.UnaryOp(op=ast.USub(), operand=scale_expr(node.operand, factor))
    return ast.BinOp(left=ast.Constant(value=clean_float(float(factor))), op=ast.Mult(), right=node)


class FoldRationalsInFunc(ast.NodeTransformer):
    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Div):
            den = get_int(node.right)
            if den is not None and den != 0:
                return scale_expr(node.left, Fraction(1, den))
        return node


def clean_sympy_floats(expr):
    expr = sp.sympify(expr)
    repl = {}
    for n in expr.atoms(sp.Float):
        val = float(n)
        if abs(val) < 1e-13:
            repl[n] = sp.Integer(0)
        else:
            r = round(val, 10)
            if abs(val - r) < 1e-12:
                repl[n] = sp.Integer(int(r)) if r == int(r) else sp.Float(str(r))
    expr = sp.expand(expr.xreplace(repl))
    # Run a second pass after expand in case products like 0.5 * 0.3922 produced new cleanable floats
    repl2 = {}
    for n in expr.atoms(sp.Float):
        val = float(n)
        if abs(val) < 1e-13:
            repl2[n] = sp.Integer(0)
        else:
            r = round(val, 10)
            if abs(val - r) < 1e-12:
                repl2[n] = sp.Integer(int(r)) if r == int(r) else sp.Float(str(r))
    return expr.xreplace(repl2) if repl2 else expr


def simplify_function_with_sympy(fn_node: ast.FunctionDef) -> ast.FunctionDef:
    fn_folded = ast.fix_missing_locations(FoldRationalsInFunc().visit(fn_node))

    th1, th2, th3, th4, th5, th6 = sp.symbols("theta1 theta2 theta3 theta4 theta5 theta6")
    th23, th234 = sp.symbols("th23 th234")
    ns = {
        "sin": sp.sin,
        "cos": sp.cos,
        "atan": sp.atan,
        "theta1": th1,
        "theta2": th2,
        "theta3": th3,
        "theta4": th4,
        "theta5": th5,
        "theta6": th6,
        "theta_1": sp.Symbol("theta_1"),
    }

    header_stmts = []
    init_stmt = None
    ret_stmt = None
    assigns = []

    for s in fn_folded.body:
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
            header_stmts.append(s)
        elif isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name):
            if s.targets[0].id.startswith("theta"):
                header_stmts.append(s)
            else:
                init_stmt = s
        elif isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Subscript):
            lhs_str = ast.unparse(s.targets[0])
            e = sp.sympify(eval(ast.unparse(s.value), ns))
            e_parallel = clean_sympy_floats(TR10(e.subs({th4: th234 - th23, th3: th23 - th2})))
            e_direct = clean_sympy_floats(TR10(e))
            best = e_parallel if sp.count_ops(e_parallel) <= sp.count_ops(e_direct) else e_direct
            assigns.append((lhs_str, best))
        elif isinstance(s, ast.Return):
            ret_stmt = s

    # Prune unused theta assignments if desired? Keep original theta assignments so unused vars don't surprise readers
    rhs_list = [rhs for _, rhs in assigns]
    used_syms = set().union(*(r.free_symbols for r in rhs_list)) if rhs_list else set()

    helper_lines = []
    if th23 in used_syms:
        helper_lines.append("th23 = theta2 + theta3")
    if th234 in used_syms:
        helper_lines.append("th234 = theta2 + theta3 + theta4")

    sub_exprs, reduced = sp.cse(rhs_list, symbols=sp.numbered_symbols("_c"), optimizations="basic")
    for sym, sub in sub_exprs:
        code_sub = sp.pycode(sub).replace("math.", "")
        helper_lines.append(f"{sym} = {code_sub}")

    assign_lines = []
    for (lhs, _), r in zip(assigns, reduced):
        code_r = sp.pycode(r).replace("math.", "")
        assign_lines.append(f"{lhs} = {code_r}")

    fn_lines = [f"def {fn_node.name}({ast.unparse(fn_node.args)}):"]
    for hs in header_stmts:
        for hl in ast.unparse(hs).splitlines():
            fn_lines.append("    " + hl)
    for hl in helper_lines:
        fn_lines.append("    " + hl)
    fn_lines.append("    " + ast.unparse(init_stmt))
    for al in assign_lines:
        fn_lines.append("    " + al)
    fn_lines.append("    " + ast.unparse(ret_stmt))
    return ast.parse("\n".join(fn_lines)).body[0]


def main():
    t0 = time.perf_counter()
    raw_src = (
        ORIG.read_text()
        .replace("from numpy import sin, cos", "from math import sin, cos")
        .replace("from numpy import arctan as atan", "from math import atan")
    )
    tree = ast.parse(raw_src)

    # Preserve exact formatting/comments of the top-level header (before first def), only replacing sin/cos imports
    first_def_line = next(n.lineno for n in tree.body if isinstance(n, ast.FunctionDef))
    header_text = "\n".join(raw_src.splitlines()[: first_def_line - 1]).rstrip() + "\n\n\n"

    fn_texts = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name == "get_link_transforms":
                # Keep get_link_transforms verbatim (uses np.cos / np.sin)
                fn_src = ast.get_source_segment(raw_src, node)
                fn_texts.append(fn_src)
            else:
                simp_fn = simplify_function_with_sympy(node)
                fn_texts.append(ast.unparse(simp_fn))

    OUT.write_text(header_text + "\n\n\n".join(fn_texts) + "\n")
    elapsed = time.perf_counter() - t0

    # --- Verify numerical equivalence & benchmark against original ---
    def load_mod(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    m_orig, m_fast = load_mod("m_orig", ORIG), load_mod("m_fast", OUT)
    rng = np.random.default_rng(42)
    qs = rng.uniform(-np.pi, np.pi, size=(500, 6))

    funcs = [
        name
        for name in dir(m_orig)
        if callable(getattr(m_orig, name)) and name not in ("sin", "cos", "atan")
    ]
    max_err = max(
        float(np.max(np.abs(np.asarray(getattr(m_orig, fn)(q)) - np.asarray(getattr(m_fast, fn)(q)))))
        for fn in funcs
        for q in qs
    )
    assert max_err < 1e-13, f"Mismatch detected: {max_err}"

    q0 = qs[0].tolist()
    tb0 = time.perf_counter()
    for _ in range(2000):
        m_orig.get_jacobian(q0)
        m_orig.get_inverse_ee_transformation(q0)
    tb1 = time.perf_counter()
    for _ in range(2000):
        m_fast.get_jacobian(q0)
        m_fast.get_inverse_ee_transformation(q0)
    tb2 = time.perf_counter()

    print(f"Simplified in {elapsed:.2f}s -> wrote {OUT}")
    print(f"Verified {len(funcs)} functions x 500 random poses -> max abs error: {max_err:.3e}")
    print(
        f"Benchmark (get_jacobian + get_inverse_ee_transformation): "
        f"{(tb1 - tb0) / 2:.3f} ms -> {(tb2 - tb1) / 2:.4f} ms ({(tb1 - tb0) / (tb2 - tb1):.1f}x faster)"
    )


if __name__ == "__main__":
    main()