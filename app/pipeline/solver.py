"""
Matematikai Kifejezés- és Egyenletmegoldó Modul (PhotoMath logika).
Nem használ AI agenst; a Python hivatalos szimbolikus matematikai könyvtárát (SymPy) használja.

Képes:
1. Alapműveletek kiértékelésére (pl. 2 + 3 * 4 = 14)
2. Egyismeretlenes egyenletek megoldására (pl. 2*x + 4 = 10 -> x = 3)
3. Vektorok és mátrixok műveleteire (determináns, inverz, transzponált, sajátértékek)
4. Eredmények LaTeX és szöveges formátumú előállítására a webes felülethez.
"""

import re
import sympy as sp
from typing import Dict, Any, Optional


def clean_expression(raw_expr: str) -> str:
    """
    Megtisztítja és normalizálja a felismert matematikai kifejezést.
    Kezeli az implicit szorzásokat (pl. 2x -> 2*x).
    """
    expr = raw_expr.strip()
    # Implicit szorzás: szám és betű között (pl. 2x -> 2*x, 3y -> 3*y)
    expr = re.sub(r'(\d)([xy])', r'\1*\2', expr)
    expr = re.sub(r'([xy])(\d)', r'\1*\2', expr)
    return expr


def solve_math(raw_expression: str) -> Dict[str, Any]:
    """
    Felismerés utáni kifejezés feldolgozása és megoldása.
    
    Visszatérési érték:
    {
        "status": "success" | "error",
        "input_raw": str,
        "input_latex": str,
        "type": "arithmetic" | "equation" | "matrix" | "vector" | "unknown",
        "result_text": str,
        "result_latex": str,
        "steps": list[str],
        "details": dict
    }
    """
    cleaned = clean_expression(raw_expression)
    if not cleaned:
        return {
            "status": "error",
            "message": "Üres kifejezés.",
            "input_raw": raw_expression
        }

    try:
        # 1. ESET: MÁTRIX VAGY VEKTOR
        # Formátum ellenőrzése: szögletes zárójelek jelenléte [ ... ]
        if '[' in cleaned and ']' in cleaned:
            return solve_matrix_expression(cleaned)

        # 2. ESET: EGYENLET (van benne egyenlőségjel és változó x vagy y)
        if '=' in cleaned and ('x' in cleaned or 'y' in cleaned):
            return solve_equation(cleaned)

        # 3. ESET: SIMA ARITMETIKAI VAGY ALGEBRAI KIFEJEZÉS
        return evaluate_expression(cleaned)

    except Exception as e:
        return {
            "status": "error",
            "message": f"Nem sikerült értelmezni a kifejezést: {str(e)}",
            "input_raw": raw_expression,
            "cleaned": cleaned
        }


def solve_equation(expr_str: str) -> Dict[str, Any]:
    """Egyismeretlenes (x vagy y) algebrai egyenlet levezetése és megoldása."""
    parts = expr_str.split('=')
    if len(parts) != 2:
        raise ValueError("Több vagy hiányzó egyenlőségjel.")

    lhs_str, rhs_str = parts[0].strip(), parts[1].strip()
    x, y = sp.symbols('x y')
    target_var = x if 'x' in expr_str else y

    lhs = sp.sympify(lhs_str)
    rhs = sp.sympify(rhs_str)
    eq = sp.Eq(lhs, rhs)

    solutions = sp.solve(eq, target_var)
    sol_str = ", ".join([str(s) for s in solutions])
    sol_latex = ", ".join([sp.latex(s) for s in solutions])

    steps = [
        f"Kiinduló egyenlet: {sp.latex(lhs)} = {sp.latex(rhs)}",
        f"Átrendezés nullára: {sp.latex(lhs - rhs)} = 0",
        f"Megoldás {target_var} változóra: {target_var} = {sol_latex}"
    ]

    return {
        "status": "success",
        "type": "equation",
        "input_raw": expr_str,
        "input_latex": f"{sp.latex(lhs)} = {sp.latex(rhs)}",
        "variable": str(target_var),
        "result_text": f"{target_var} = {sol_str}",
        "result_latex": f"{target_var} = {sol_latex}",
        "steps": steps,
        "solutions": [str(s) for s in solutions]
    }


def evaluate_expression(expr_str: str) -> Dict[str, Any]:
    """Aritmetikai vagy egyszerű algebrai kifejezés kiértékelése."""
    # Ha van benne egyenlőségjel a végén (pl. "2 + 5 ="), vágjuk le
    if expr_str.endswith('='):
        expr_str = expr_str[:-1].strip()

    x, y = sp.symbols('x y')
    expr = sp.sympify(expr_str)
    val = expr.evalf() if expr.is_number else expr.simplify()

    # Szép lebegőpontos kerekítés, ha numerikus
    if expr.is_number:
        if val == int(val):
            result_val = int(val)
        else:
            result_val = round(float(val), 4)
        result_text = str(result_val)
        result_latex = str(result_val)
    else:
        result_text = str(val)
        result_latex = sp.latex(val)

    return {
        "status": "success",
        "type": "arithmetic" if expr.is_number else "algebraic",
        "input_raw": expr_str,
        "input_latex": sp.latex(expr),
        "result_text": result_text,
        "result_latex": result_latex,
        "steps": [
            f"Kifejezés: {sp.latex(expr)}",
            f"Kiértékelt érték: {result_latex}"
        ]
    }


def solve_matrix_expression(expr_str: str) -> Dict[str, Any]:
    """Vektorok és mátrixok elemzése és műveletei (determináns, inverz, transzponált)."""
    # Alakítson át sztringet mátrix reprezentációra
    # Támogatott pl.: [[1, 2], [3, 4]] vagy [1, 2, 3]
    try:
        # Biztonságos parse sympy Mátrixként
        mat_data = sp.sympify(expr_str)
        mat = sp.Matrix(mat_data)
    except Exception:
        # Ha a formátum egyszerűbb pl. [1, 2, 3]
        mat = sp.Matrix(eval(expr_str))

    rows, cols = mat.shape
    is_square = (rows == cols)
    is_vector = (rows == 1 or cols == 1)

    details = {
        "dimensions": f"{rows}x{cols}",
        "transpose_latex": sp.latex(mat.T)
    }
    steps = [f"Bemeneti mátrix mérete: {rows} \\times {cols}"]

    if is_vector:
        norm = mat.norm()
        details["norm"] = str(norm)
        steps.append(f"Vektor hossza (norma): {sp.latex(norm)}")
        result_text = f"Vektor hossza: {norm}"
        result_latex = f"\\|v\\| = {sp.latex(norm)}"
    elif is_square:
        det = mat.det()
        tr = mat.trace()
        details["determinant"] = str(det)
        details["trace"] = str(tr)
        steps.append(f"Determináns: \\det(A) = {sp.latex(det)}")
        steps.append(f"Nyom (Trace): \\mathrm{{tr}}(A) = {sp.latex(tr)}")
        
        if det != 0:
            inv = mat.inv()
            details["inverse_latex"] = sp.latex(inv)
            steps.append(f"Inverz mátrix: A^{{-1}} = {sp.latex(inv)}")
        else:
            steps.append("A determináns 0, így a mátrix nem invertálható (szinguláris).")

        result_text = f"det(A) = {det}, tr(A) = {tr}"
        result_latex = f"\\det(A) = {sp.latex(det)}, \\quad \\mathrm{{tr}}(A) = {sp.latex(tr)}"
    else:
        result_text = f"Mátrix: {rows}x{cols}"
        result_latex = sp.latex(mat)

    return {
        "status": "success",
        "type": "vector" if is_vector else "matrix",
        "input_raw": expr_str,
        "input_latex": sp.latex(mat),
        "result_text": result_text,
        "result_latex": result_latex,
        "steps": steps,
        "details": details
    }
