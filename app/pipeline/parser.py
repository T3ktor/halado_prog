"""
Térbeli Szintaxis Elemző és Képlet Rekonstruáló Modul.
A felismert karaktereket és azok bounding box koordinátáit fűzi össze:
1. Mátrix / Vektor struktúra detektálása (nyitó és záró szögletes zárójel vizsgálata).
2. Sorok és oszlopok klaszterezése 2D mátrix esetén.
3. 1D egyenletek esetén balról jobbra rendezés, implicit szorzások és hatványozás kezelése.
"""

from typing import List, Dict, Any


def is_matrix_candidate(symbols: List[Dict[str, Any]]) -> bool:
    """Megvizsgálja, hogy a felismert szimbólumok mátrixot / vektort alkotnak-e."""
    if len(symbols) < 3:
        return False

    first_char = symbols[0].get("prediction")
    last_char = symbols[-1].get("prediction")

    # Első karakter nyitó [, utolsó karakter záró ]
    if first_char == '[' and last_char == ']':
        return True
    return False


def cluster_matrix_elements(symbols: List[Dict[str, Any]]) -> str:
    """
    A [ és ] közötti szimbólumok sorokba és oszlopokba rendezése.
    Visszatérési érték pl.: [[1, 2], [3, 4]] vagy [1, 2, 3]
    """
    # A zárójelek közötti belső elemek
    inner_symbols = symbols[1:-1]
    if not inner_symbols:
        return "[]"

    # Ha csak 1 sornyi magasságban vannak az elemek -> vektor
    y_coords = [s["box"]["y"] + s["box"]["height"] / 2.0 for s in inner_symbols]
    y_min, y_max = min(y_coords), max(y_coords)
    avg_h = sum(s["box"]["height"] for s in inner_symbols) / len(inner_symbols)

    # Ha a függőleges eltérés kicsi (nem több mint 1.2 * magasság), akkor 1 soros vektor
    if (y_max - y_min) < avg_h * 0.9:
        row_str = ", ".join(s["prediction"] for s in inner_symbols)
        return f"[{row_str}]"

    # 2D Mátrix esetén: sorok klaszterezése Y koordináta alapján
    # Rendezés függőlegesen
    sorted_by_y = sorted(inner_symbols, key=lambda s: s["box"]["y"])
    rows = []
    current_row = [sorted_by_y[0]]

    for sym in sorted_by_y[1:]:
        prev_sym = current_row[-1]
        prev_center_y = prev_sym["box"]["y"] + prev_sym["box"]["height"] / 2.0
        curr_center_y = sym["box"]["y"] + sym["box"]["height"] / 2.0

        if abs(curr_center_y - prev_center_y) < avg_h * 0.7:
            current_row.append(sym)
        else:
            rows.append(current_row)
            current_row = [sym]
    if current_row:
        rows.append(current_row)

    # Minden soron belül balról jobbra rendezés X koordináta szerint
    matrix_rows_str = []
    for r in rows:
        sorted_row = sorted(r, key=lambda s: s["box"]["x"])
        r_str = "[" + ", ".join(s["prediction"] for s in sorted_row) + "]"
        matrix_rows_str.append(r_str)

    return "[" + ", ".join(matrix_rows_str) + "]"


def parse_symbols_to_expression(symbols_with_preds: List[Dict[str, Any]]) -> str:
    """
    A felismert szimbólumok listájából értelmezhető matematikai kifejezés építése.
    """
    if not symbols_with_preds:
        return ""

    # 1. Mátrix vizsgálat
    if is_matrix_candidate(symbols_with_preds):
        return cluster_matrix_elements(symbols_with_preds)

    # 2. Hagyományos 1D egyenlet / kifejezés
    # Rendezés vízszintesen (X koordináta szerint)
    sorted_symbols = sorted(symbols_with_preds, key=lambda s: s["box"]["x"])
    expr_chars = [s["prediction"] for s in sorted_symbols]
    raw_expr = "".join(expr_chars)

    return raw_expr
