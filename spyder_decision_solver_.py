# -*- coding: utf-8 -*-
"""
Spyder-friendly Decision Criteria Solver (no hard dependency on xlsxwriter)
-------------------------------------------------------------------------
This version tries to export to Excel with 'openpyxl' first (common in Anaconda),
falls back to 'xlsxwriter' if available, and if neither is installed, exports CSVs.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Literal, Tuple, Optional

# ========= CONFIG =========
A = np.array([[10,17,13],[12,15,9],[21,8,14]], dtype=float)
STRATEGIES = ["S1 (вътрешен ремонт)","S2 (външен екип)","S3 (подмяна)"]
STATES = ["E1","E2","E3"]
MODE: Literal["loss","gain"] = "loss"
Q: Optional[np.ndarray] = np.array([0.35,0.55,0.10])
ALPHA: float = 0.60
EXCEL_FILE = "decision_results.xlsx"   # set to None to skip file export
# ========= END CONFIG =========

@dataclass
class Problem:
    A: np.ndarray
    strategies: List[str]
    states: List[str]
    mode: Literal["loss","gain"] = "loss"
    q: Optional[np.ndarray] = None
    alpha: float = 0.6

def criterion_bayes(prob: Problem):
    if prob.q is None:
        raise ValueError("Bayes requires probability vector q.")
    q = np.asarray(prob.q, dtype=float)
    if not np.isclose(q.sum(), 1.0):
        raise ValueError("Vector q must sum to 1.")
    values = prob.A @ q
    winner = int(np.argmin(values) if prob.mode=="loss" else np.argmax(values))
    return winner, pd.Series(values, index=prob.strategies, name="Bayes values")

def criterion_laplace(prob: Problem):
    values = prob.A.mean(axis=1)
    winner = int(np.argmin(values) if prob.mode=="loss" else np.argmax(values))
    return winner, pd.Series(values, index=prob.strategies, name="Laplace values")

def criterion_wald(prob: Problem):
    values = prob.A.max(axis=1) if prob.mode=="loss" else prob.A.min(axis=1)
    winner = int(np.argmin(values) if prob.mode=="loss" else np.argmax(values))
    return winner, pd.Series(values, index=prob.strategies, name="Wald values")

def criterion_savage(prob: Problem):
    if prob.mode=="loss":
        ref = prob.A.min(axis=0)
        R = prob.A - ref
    else:
        ref = prob.A.max(axis=0)
        R = ref - prob.A
    R_df = pd.DataFrame(R, index=prob.strategies, columns=prob.states)
    values = R.max(axis=1)
    winner = int(np.argmin(values))
    return winner, pd.Series(values, index=prob.strategies, name="Savage (max regret)"), R_df

def criterion_hurwicz(prob: Problem):
    row_min = prob.A.min(axis=1); row_max = prob.A.max(axis=1)
    if prob.mode=="loss":
        score = prob.alpha*row_min + (1-prob.alpha)*row_max
        winner = int(np.argmin(score))
    else:
        score = prob.alpha*row_max + (1-prob.alpha)*row_min
        winner = int(np.argmax(score))
    return winner, pd.Series(score, index=prob.strategies, name=f"Hurwicz (alpha={prob.alpha:.2f})")

def hr(title: str, ch: str="─", width: int=80) -> str:
    pad = max(0, width - len(title) - 2)
    return f"{ch} {title} {ch*pad}"

def print_section(title: str, df, winner: Optional[str]=None):
    print(hr(title))
    if isinstance(df, pd.Series):
        df = df.to_frame("Value")
    print(df.round(4).to_string())
    if winner is not None:
        print(f"\n✔ Победител: {winner}")
    print()

def _excel_writer(path: str):
    # Try openpyxl (Anaconda default), then xlsxwriter
    try:
        return pd.ExcelWriter(path, engine="openpyxl")
    except Exception:
        try:
            return pd.ExcelWriter(path, engine="xlsxwriter")
        except Exception:
            return None

def solve_and_report(problem: Problem, excel_file: Optional[str]=EXCEL_FILE):
    results = []
    base_df = pd.DataFrame(problem.A, index=problem.strategies, columns=problem.states)
    print_section("Матрица на данните ({} mode)".format(problem.mode), base_df)

    if problem.q is not None:
        b_idx, b_ser = criterion_bayes(problem)
        b_win = problem.strategies[b_idx]
        print_section("Критерий на Байес", b_ser, b_win)
        results.append(("Bayes", b_win, b_ser))

    l_idx, l_ser = criterion_laplace(problem); l_win = problem.strategies[l_idx]
    print_section("Критерий на Лаплас", l_ser, l_win); results.append(("Laplace", l_win, l_ser))

    w_idx, w_ser = criterion_wald(problem); w_win = problem.strategies[w_idx]
    print_section("Критерий на Валд", w_ser, w_win); results.append(("Wald", w_win, w_ser))

    s_idx, s_ser, R_df = criterion_savage(problem); s_win = problem.strategies[s_idx]
    print_section("Критерий на Савидж – матрица на съжаленията", R_df)
    print_section("Критерий на Савидж – максимално съжаление по стратегия", s_ser, s_win)
    results.append(("Savage", s_win, s_ser))

    h_idx, h_ser = criterion_hurwicz(problem); h_win = problem.strategies[h_idx]
    print_section("Критерий на Хурвиц", h_ser, h_win); results.append(("Hurwicz", h_win, h_ser))

    rows = []
    for name, win, series in results:
        row = {"Критерий": name, "Победител": win}
        for s, v in series.items():
            row[s] = round(float(v), 4)
        rows.append(row)
    summary_df = pd.DataFrame(rows)
    print_section("Обобщение", summary_df)

    if excel_file:
        writer = _excel_writer(excel_file)
        if writer is not None:
            with writer as xw:
                base_df.to_excel(xw, sheet_name="Matrix")
                if problem.q is not None: b_ser.to_excel(xw, sheet_name="Bayes")
                l_ser.to_excel(xw, sheet_name="Laplace")
                w_ser.to_excel(xw, sheet_name="Wald")
                R_df.to_excel(xw, sheet_name="Savage_Regret")
                s_ser.to_excel(xw, sheet_name="Savage_MaxRegret")
                h_ser.to_excel(xw, sheet_name="Hurwicz")
                summary_df.to_excel(xw, sheet_name="Summary", index=False)
            print(hr(f"Експорт в Excel: {excel_file}"))
        else:
            # Fallback to CSVs
            base_df.to_csv("Matrix.csv")
            if problem.q is not None: b_ser.to_csv("Bayes.csv")
            l_ser.to_csv("Laplace.csv"); w_ser.to_csv("Wald.csv")
            R_df.to_csv("Savage_Regret.csv"); s_ser.to_csv("Savage_MaxRegret.csv")
            h_ser.to_csv("Hurwicz.csv"); summary_df.to_csv("Summary.csv", index=False)
            print(hr("Excel модул липсва – експортирах CSV файлове в текущата папка"))

    return summary_df

if __name__ == "__main__":
    prob = Problem(A=A, strategies=STRATEGIES, states=STATES, mode=MODE, q=Q, alpha=ALPHA)
    solve_and_report(prob, excel_file=EXCEL_FILE)
