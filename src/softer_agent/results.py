"""Summary metrics, CSV/JSON export and plots. Needs numpy; plots need matplotlib."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

FARADAY = 96485.33212  # C/mol


def _charging_phases(current) -> list[tuple[int, int, int]]:
    """(start, end, next_start) indices of each charging phase (current > 0).

    `end` is the last index of the phase; `next_start` is where the following
    charging phase begins (or the last index), so removal can be followed
    through the effluent delay after the current reverses.
    """
    pos = [c > 1e-9 * max(1e-30, max(abs(x) for x in current)) for c in current]
    starts = [i for i in range(len(pos)) if pos[i] and (i == 0 or not pos[i - 1])]
    phases = []
    for k, s in enumerate(starts):
        e = s
        while e + 1 < len(pos) and pos[e + 1]:
            e += 1
        nxt = starts[k + 1] if k + 1 < len(starts) else len(pos) - 1
        phases.append((s, e, nxt))
    return phases


def summarize(data: dict[str, Any], mw_g_per_mol: float) -> dict[str, float]:
    """Key performance numbers per charging phase.

    For each charging phase (current > 0):
      * charge Q = cumulative charge at the end of charging minus at its start,
      * removal = highest cumulative removal before the next charging phase
        (this follows the effluent delay) minus the value at the start,
      * charge efficiency = removal [mol] * F / Q.
    A phase only counts as complete if discharge follows it. The headline
    numbers (SAC_mg_per_g, charge_efficiency) come from the last complete
    cycle; the first cycle (starting from uncharged electrodes) is reported
    separately when the run has more than one.

    Removal is normalized with Mw (KCl by default) and the electrode mass, as in
    the model. For multi-ion runs, removal is the Cl removal (one Cl per
    elementary charge); per-cation removal is reported too.
    """
    import numpy as np

    s: dict[str, float] = {}
    t = np.asarray(data["time_s"], dtype=float)
    if "cum_removal_mg_per_g" in data:
        rem = np.asarray(data["cum_removal_mg_per_g"], dtype=float)
    elif "cum_removal_Cl_mg_per_g" in data:
        rem = np.asarray(data["cum_removal_Cl_mg_per_g"], dtype=float)
    else:
        return s
    for col in ("c_out_mM", "c_out_Cl_mM"):
        if col in data:
            s[f"min_{col}"] = float(np.min(data[col]))
    for col in ("min_c_electrodes_mM", "min_c_cell_mM"):
        if col in data:
            i_min = int(np.argmin(data[col]))
            s[col] = float(data[col][i_min])
            s[col.replace("_mM", "_time_s")] = float(t[i_min])
    if "cum_charge_C_per_g" not in data or "current_mA" not in data:
        s["SAC_mg_per_g"] = float(np.max(rem))
        return s
    ch = np.asarray(data["cum_charge_C_per_g"], dtype=float)
    cur = np.asarray(data["current_mA"], dtype=float)

    cycles = []
    for a, e, nxt in _charging_phases(list(cur)):
        complete = e < len(cur) - 1 and nxt > e
        if not complete:
            continue
        q = float(ch[e] - ch[a])
        window = slice(a, nxt + 1)
        i_peak = a + int(np.argmax(rem[window]))
        removed = float(rem[i_peak] - rem[a])
        c = {"start_s": float(t[a]), "end_of_charging_s": float(t[e]), "_next": nxt,
             "removal_mg_per_g": removed, "charge_C_per_g": q}
        if q > 0:
            c["charge_efficiency"] = removed * 1e-3 / mw_g_per_mol * FARADAY / q
        for ion in ("K", "Ca"):
            col = f"cum_removal_{ion}_mg_per_g"
            if col in data:
                r_ion = np.asarray(data[col], dtype=float)
                c[f"removal_{ion}_mg_per_g"] = float(np.max(r_ion[window]) - r_ion[a])
        cycles.append(c)

    if not cycles:
        s["SAC_mg_per_g"] = float(np.max(rem))
        return s
    last = cycles[-1]
    s["cycles_complete"] = len(cycles)
    s["SAC_mg_per_g"] = last["removal_mg_per_g"]
    s["charge_C_per_g"] = last["charge_C_per_g"]
    if "charge_efficiency" in last:
        s["charge_efficiency"] = last["charge_efficiency"]
    s["cycle_start_s"] = last["start_s"]
    if len(cycles) > 1:
        s["first_cycle_SAC_mg_per_g"] = cycles[0]["removal_mg_per_g"]
        if "charge_efficiency" in cycles[0]:
            s["first_cycle_charge_efficiency"] = cycles[0]["charge_efficiency"]
    if "removal_K_mg_per_g" in last and "removal_Ca_mg_per_g" in last and last["removal_K_mg_per_g"] > 0:
        # Molar ratio removed Ca/K (the common Mw normalization cancels out).
        s["removed_Ca_to_K_molar_ratio"] = last["removal_Ca_mg_per_g"] / last["removal_K_mg_per_g"]
    if "separation_factor" in data:
        # The model's own separation factor (Ca over K, per feed concentration), set when charging ends.
        sep = float(np.asarray(data["separation_factor"], dtype=float)[last["_next"]])
        if sep > 0:
            s["separation_factor_Ca_K"] = sep
    return s


def write_timeseries(data: dict[str, Any], path: Path) -> None:
    cols = list(data.keys())
    n = min(len(data[c]) for c in cols)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(n):
            w.writerow([f"{float(data[c][i]):.6g}" for c in cols])


def write_json(obj: Any, path: Path) -> None:
    """Write atomically, so a reader never sees a half-written file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    import os
    os.replace(tmp, path)


def write_sweep_table(rows: list[dict[str, Any]], path: Path) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def plot_run(data: dict[str, Any], path: Path, title: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    t_h = data["time_s"] / 3600.0
    panels = [
        ("Concentration [mM]", [c for c in data if c.startswith("c_out")] +
         [c for c in ("min_c_electrodes_mM",) if c in data]),
        ("Current [mA]", ["current_mA"]),
        ("Cell voltage [V]", ["voltage_V"]),
        ("Cumulative removal [mg/g]", [c for c in data if c.startswith("cum_removal")]),
    ]
    panels = [(lab, [c for c in cols if c in data]) for lab, cols in panels]
    panels = [p for p in panels if p[1]]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 2.3 * len(panels)), sharex=True)
    if len(panels) == 1:
        axes = [axes]
    for ax, (lab, cols) in zip(axes, panels):
        for c in cols:
            ax.plot(t_h, data[c], label=c.replace("_mM", "").replace("_mg_per_g", ""), lw=1.4)
        ax.set_ylabel(lab, fontsize=9)
        ax.grid(alpha=0.3)
        if len(cols) > 1:
            ax.legend(fontsize=8, frameon=False)
    axes[-1].set_xlabel("Time [h]")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_sweep(rows: list[dict[str, Any]], parameter: str, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    labels = [str(r[parameter]) for r in rows]
    metrics = [m for m in ("SAC_mg_per_g", "charge_efficiency") if any(m in r for r in rows)]
    if not metrics:
        return False
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.5 * len(metrics), 3.2))
    if len(metrics) == 1:
        axes = [axes]
    for ax, m in zip(axes, metrics):
        ax.plot(range(len(rows)), [r.get(m, float("nan")) for r in rows], "o-")
        ax.set_xticks(range(len(rows)), labels, rotation=30, fontsize=8)
        ax.set_xlabel(parameter)
        ax.set_ylabel(m)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True
