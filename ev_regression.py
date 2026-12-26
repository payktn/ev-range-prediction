"""
Least-Squares Regression Project
Outcome variable  y : range_km              (EV driving range, km)
Predictor x1        : battery_capacity_kWh  (usable battery capacity, kWh)
Predictor x2        : top_speed_kmh         (top speed, km/h)

Models (curve fitting by regression):
  1. Linear       f(x) = a0 + a1 x                    (Section 2)
  2. Quadratic    f(x) = a0 + a1 x + a2 x^2           (Section 3)
  3. Exponential  f(x) = b e^(m x)   via  ln y = ln b + m x        (Section 6.2)
  4. Power        f(x) = b x^m       via  ln y = ln b + m ln x     (Section 6.1)

Every model is solved from the normal equations  S a = rhs,
where S and rhs are built from the sums  Sx, Sxx, Sxy, ...  exactly as in the note.
Goodness of fit (Section 4):  SSres, SStot, R^2 = 1 - SSres/SStot, plus RMSE.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_FILE = sys.argv[1] if len(sys.argv) > 1 else "electric_vehicles_spec_2025.csv"
Y_COL = "range_km"
X_COLS = ["battery_capacity_kWh", "top_speed_kmh"]
X_LABELS = {"battery_capacity_kWh": "Battery capacity (kWh)",
            "top_speed_kmh": "Top speed (km/h)"}


# ---------------------------------------------------------------------------
# 1) Normal equations built from sums (lecture note, Sections 2-3)
# ---------------------------------------------------------------------------
def poly_normal_equations(X, Y, m):
    """Build the (m+1)x(m+1) system  S a = rhs  for a polynomial of degree m.
       S[j][k] = sum x_i^(j+k),   rhs[j] = sum y_i x_i^j   (S[0][0] = n)."""
    S = np.zeros((m + 1, m + 1))
    rhs = np.zeros(m + 1)
    for j in range(m + 1):
        for k in range(m + 1):
            S[j, k] = np.sum(X ** (j + k))
        rhs[j] = np.sum(Y * X ** j)
    return S, rhs


def linear_ls(X, Y):
    """Linear least squares Y = a0 + a1 X.
       System:  [ n   Sx  ] [a0]   [ Sy  ]
                [ Sx  Sxx ] [a1] = [ Sxy ]"""
    n = len(X)
    Sx, Sy = np.sum(X), np.sum(Y)
    Sxx, Sxy = np.sum(X ** 2), np.sum(X * Y)
    S = np.array([[n, Sx],
                  [Sx, Sxx]])
    rhs = np.array([Sy, Sxy])
    a0, a1 = np.linalg.solve(S, rhs)
    return a0, a1, S, rhs


def quadratic_ls(X, Y):
    """Quadratic least squares Y = a0 + a1 X + a2 X^2 (3x3 normal equations)."""
    S, rhs = poly_normal_equations(X, Y, 2)
    a = np.linalg.solve(S, rhs)
    return a, S, rhs


def exponential_ls(x, y):
    """f(x) = b e^(m x).  Set Y = ln y, X = x, fit Y = a0 + a1 X,
       then b = e^a0, m = a1   (Section 6.2)."""
    a0, a1, S, rhs = linear_ls(x, np.log(y))
    return np.exp(a0), a1, S, rhs


def power_ls(x, y):
    """f(x) = b x^m.  Set Y = ln y, X = ln x, fit Y = a0 + a1 X,
       then b = e^a0, m = a1   (Section 6.1)."""
    a0, a1, S, rhs = linear_ls(np.log(x), np.log(y))
    return np.exp(a0), a1, S, rhs


# ---------------------------------------------------------------------------
# 2) Goodness of fit (Section 4)
# ---------------------------------------------------------------------------
def goodness_of_fit(y, y_hat):
    ss_res = np.sum((y - y_hat) ** 2)          # SSres = E
    ss_tot = np.sum((y - np.mean(y)) ** 2)     # SStot
    r2 = 1 - ss_res / ss_tot
    rmse = np.sqrt(ss_res / len(y))
    return ss_res, ss_tot, r2, rmse


# ---------------------------------------------------------------------------
# 3) Fit all four models for one predictor
# ---------------------------------------------------------------------------
def fit_all(x, y):
    models = {}

    a0, a1, S, rhs = linear_ls(x, y)
    models["Linear"] = dict(
        f=lambda t, a0=a0, a1=a1: a0 + a1 * t,
        coef={"a0": a0, "a1": a1},
        eq=f"y = {a0:.4f} + {a1:.4f}x", S=S, rhs=rhs)

    a, S, rhs = quadratic_ls(x, y)
    models["Quadratic"] = dict(
        f=lambda t, a=a: a[0] + a[1] * t + a[2] * t ** 2,
        coef={"a0": a[0], "a1": a[1], "a2": a[2]},
        eq=f"y = {a[0]:.4f} + {a[1]:.4f}x {a[2]:+.6f}x^2", S=S, rhs=rhs)

    b, m, S, rhs = exponential_ls(x, y)
    models["Exponential"] = dict(
        f=lambda t, b=b, m=m: b * np.exp(m * t),
        coef={"b": b, "m": m},
        eq=f"y = {b:.4f} e^({m:.6f}x)", S=S, rhs=rhs)

    b, m, S, rhs = power_ls(x, y)
    models["Power"] = dict(
        f=lambda t, b=b, m=m: b * t ** m,
        coef={"b": b, "m": m},
        eq=f"y = {b:.4f} x^{m:.4f}", S=S, rhs=rhs)

    for name, mdl in models.items():
        mdl["SSres"], mdl["SStot"], mdl["R2"], mdl["RMSE"] = goodness_of_fit(y, mdl["f"](x))
    return models


def plot_models(x, y, models, xcol, fname):
    order = np.argsort(x)
    xs = np.linspace(x.min(), x.max(), 300)
    styles = {"Linear": "-", "Quadratic": "--", "Exponential": "-.", "Power": ":"}
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x, y, s=14, alpha=0.45, color="#7a8ba6", label=f"Data (n = {len(x)})")
    for name, mdl in models.items():
        ax.plot(xs, mdl["f"](xs), styles[name], lw=2.2,
                label=f"{name}: {mdl['eq']}  (R² = {mdl['R2']:.4f})")
    ax.set_xlabel(X_LABELS[xcol])
    ax.set_ylabel("Range (km)")
    ax.set_title(f"Range vs {X_LABELS[xcol]} - least-squares fits")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=160)
    plt.close(fig)


def plot_single(x, y, mdl, name, xcol, fname):
    xs = np.linspace(x.min(), x.max(), 300)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(x, y, s=12, alpha=0.45, color="#7a8ba6", label="Data")
    ax.plot(xs, mdl["f"](xs), color="#c0392b", lw=2.2, label=mdl["eq"])
    ax.set_xlabel(X_LABELS[xcol]); ax.set_ylabel("Range (km)")
    ax.set_title(f"{name} fit (R² = {mdl['R2']:.4f}, RMSE = {mdl['RMSE']:.2f} km)")
    ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fname, dpi=160); plt.close(fig)


# ---------------------------------------------------------------------------
# 4) Main
# ---------------------------------------------------------------------------
def main():
    df = pd.read_csv(DATA_FILE)
    df = df.dropna(subset=[Y_COL] + X_COLS)
    y = df[Y_COL].to_numpy(dtype=float)
    print(f"n = {len(y)} vehicles,  mean range = {y.mean():.2f} km\n")

    rows = []
    all_models = {}
    for xcol in X_COLS:
        x = df[xcol].to_numpy(dtype=float)
        models = fit_all(x, y)
        all_models[xcol] = models
        print(f"=== y = {Y_COL}  vs  x = {xcol} ===")
        for name, mdl in models.items():
            print(f"{name:12s} {mdl['eq']:42s} SSres={mdl['SSres']:14.2f} "
                  f"R2={mdl['R2']:.4f}  RMSE={mdl['RMSE']:.2f}")
            rows.append(dict(x=xcol, model=name, equation=mdl["eq"],
                             SSres=mdl["SSres"], R2=mdl["R2"], RMSE=mdl["RMSE"]))
            plot_single(x, y, mdl, name, xcol, f"fit_{xcol}_{name.lower()}.png")
        print("Normal-equation matrix S for the linear model:\n", models["Linear"]["S"])
        print("Right-hand side:", models["Linear"]["rhs"], "\n")
        plot_models(x, y, models, xcol, f"fit_{xcol}_all.png")

    pd.DataFrame(rows).to_csv("results_summary.csv", index=False)
    return df, all_models


if __name__ == "__main__":
    main()
