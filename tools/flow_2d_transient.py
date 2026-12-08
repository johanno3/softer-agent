"""2D transient comparison of the flow description (in memory only; SofTer.mph is never saved).

Runs Study 1 [run with 2D] of the saved model (its default configuration) three times:
  BR  as saved: stationary Brinkman flow, then the transient ion transport
  LF  Laminar Flow (P2+P1, Stokes, no consistent stabilization, Darcy force -mu/kappa*u in the
      electrodes) solved in the stationary step instead of Brinkman; transport reads u_lf
  AN  analytic Poiseuille profile in spacer and pipes as a user-defined velocity, zero in
      the electrodes (Brinkman still solved in the stationary step, but not used)
and compares effluent, current, salt adsorption, charge efficiency and computing time.

Usage: .venv\\Scripts\\python tools\\flow_2d_transient.py [--only BR LF AN] [--tmax 7500[s]]
Results: experiments/flow_2d_transient/<date-time>/
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import flow_2d_test as ft  # noqa: E402
from softer_agent.comsol import SofTerSession, java_message  # noqa: E402
from softer_agent.results import plot_run, summarize, write_timeseries  # noqa: E402

OUTPUTS = {"c_out_mM": ("comp1.c_out", "mM"), "current_mA": ("comp1.current", "mA"),
           "voltage_V": ("comp1.Vtot", None), "cum_removal_mg_per_g": ("comp1.cumRem", "mg/g"),
           "cum_charge_C_per_g": ("comp1.cumCh", "C/g")}


def set_activation(step, changes: dict):
    pairs = [str(x) for x in step.getStringArray("activate")]
    d = dict(zip(pairs[0::2], pairs[1::2]))
    order = pairs[0::2]
    for k, v in changes.items():
        if k not in d:
            order.append(k)
        d[k] = v
    flat = []
    for k in order:
        flat += [k, d[k]]
    step.set("activate", ft._jstr(flat))


def fix_vi0n_2d(s: SofTerSession, log) -> list:
    """COMSOL 6.3 cannot evaluate the user-defined equilibrium potential of the 2D double-layer
    reactions ('Undefined variable ...Vi0N'). Same workaround as in the 1D release fix: Nernst
    option with cref = the species' own concentrations (ln(c/cref) = 0, so the potential equals
    the user-defined balance pd + pm + Vpre +/- ...)."""
    pce = s.jm.component("comp1").physics("tcd").feature("pce1")
    done = []
    for tag in ("per2", "per3"):
        r = pce.feature(tag)
        expr = str(r.getString("Eeq"))
        r.set("Eeq_mat", "NernstEquation")
        r.set("Eeq_ref", expr)
        r.set("i0Type", "userdef")
        for i, sp in enumerate(("cK", "cCl")):
            r.setIndex("cref", sp, i, 0)
        done.append(f"{tag}: Nernst, cref = cK, cCl, Eeq_ref = {expr}")
    for d in done:
        log(f"  2D equilibrium fix {d}")
    return done


def setup(s: SofTerSession, key: str, log) -> dict:
    jm = s.jm
    tcd = jm.component("comp1").physics("tcd")
    info = {"vi0n_fix": fix_vi0n_2d(s, log)}
    if key == "LF":
        ft.NO_STAB = True
        sel = ft.selections(jm)
        ft.add_laminar(jm, sel, "", log)
        std = jm.study("std1")
        set_activation(std.feature("stat"), {"br": "off", "softer_spf": "on"})
        set_activation(std.feature("time"), {"br": "off", "softer_spf": "off"})
        for f in ("ice1", "pce1"):
            tcd.feature(f).set("u_src", "root.comp1.u_lf")
        info["u_src"] = "root.comp1.u_lf"
    elif key == "AN":
        std = jm.study("std1")
        set_activation(std.feature("time"), {"br": "off"})
        for f, expr in (("ice1", ft.AN_EXPR), ("pce1", "0")):
            tcd.feature(f).set("u_src", "userdef")
            tcd.feature(f).set("u", ft._jstr([expr, "0", "0"]))
        info["u"] = ft.AN_EXPR
    log(f"  setup {key}: {info}")
    return info


def results(s: SofTerSession, log) -> dict:
    import numpy as np
    jm = s.jm
    cands = []
    for t in [str(x) for x in jm.sol().tags()]:
        try:
            if str(jm.sol(t).study()) == "std1":
                cands.append(t)
        except Exception:  # noqa: BLE001
            continue
    cands.sort(key=lambda t: (t != "sol9", t))
    last_err = ""
    for sol in cands:
        tag = f"softer_2d_{sol}"
        label = f"softer 2d {sol}"
        dsets = jm.result().dataset()
        if tag in [str(x) for x in dsets.tags()]:
            dsets.remove(tag)
        ds = dsets.create(tag, "Solution")
        ds.set("solution", sol)
        ds.set("comp", "comp1")
        ds.label(label)
        try:
            data = {"time_s": np.asarray(s.model.evaluate("t", "s", dataset=label)).ravel()}
            for col, (expr, unit) in OUTPUTS.items():
                v = s.model.evaluate(expr, unit, dataset=label) if unit else s.model.evaluate(expr, dataset=label)
                data[col] = np.asarray(v).ravel()
            log(f"  results from {sol} ({len(data['time_s'])} times)")
            return data
        except Exception as exc:  # noqa: BLE001
            last_err = " | ".join(ln.strip() for ln in java_message(exc).splitlines() if ln.strip())[:600]
            log(f"  ({sol}: {last_err})")
    raise RuntimeError(f"no readable solution among {cands}: {last_err}")


def run(s: SofTerSession, key: str, tmax: str, folder: Path, log) -> dict:
    log(f"\n=== {key} ===")
    s.client.clear()
    s.model = s.client.load(str(s.model_path))
    s.jm = s.model.java
    res: dict = {"run": key}
    if tmax:
        s.jm.param().set("tMax", tmax)
    try:
        res["setup"] = setup(s, key, log)
    except Exception as exc:  # noqa: BLE001
        res["outcome"] = "setup failed: " + java_message(exc)[:800]
        log("  setup failed: " + " | ".join(java_message(exc).splitlines()[:5]))
        return res
    run_dir = folder / key
    run_dir.mkdir(parents=True, exist_ok=True)
    s.enable_progress(run_dir / "progress.txt")
    t0 = time.time()
    try:
        s.jm.study("std1").run()
        res["outcome"] = "finished"
    except Exception as exc:  # noqa: BLE001
        res["outcome"] = "error"
        res["error"] = java_message(exc)[:1500]
        msg = [ln.strip() for ln in res["error"].splitlines() if ln.strip()]
        log("  solver error: " + " | ".join(msg[:12]))
    res["wall_s"] = round(time.time() - t0, 1)
    log(f"  computing time {res['wall_s']:.0f} s")
    if res["outcome"] == "finished":
        try:
            data = results(s, log)
            m = summarize(data, s.evaluate_parameter("Mw") * 1000.0)
            res["metrics"] = m
            write_timeseries(data, run_dir / "timeseries.csv")
            plot_run(data, run_dir / "overview.png", f"2D {key}")
            log("  " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()))
        except Exception as exc:  # noqa: BLE001
            res["evaluate_error"] = java_message(exc)[:800]
            log("  evaluation failed: " + " | ".join(ln.strip() for ln in java_message(exc).splitlines() if ln.strip())[:800])
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--tmax", default="", help="override tMax, e.g. 7500[s] for one half-cycle")
    args = ap.parse_args()
    folder = ROOT / "experiments" / "flow_2d_transient" / _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    s = SofTerSession(log=log)
    out = []
    try:
        for key in ("BR", "LF", "AN"):
            if args.only and key not in args.only:
                continue
            out.append(run(s, key, args.tmax, folder, log))
            (folder / "results.json").write_text(json.dumps(out, indent=1, default=float))
        ref = next((r for r in out if r["run"] == "BR" and "metrics" in r), None)
        if ref:
            log("\nCompared with BR:")
            for r in out:
                if r["run"] != "BR" and "metrics" in r:
                    for k in ("SAC_mg_per_g", "charge_efficiency", "min_c_out_mM"):
                        a, b = ref["metrics"].get(k), r["metrics"].get(k)
                        if a and b:
                            log(f"  {r['run']} {k}: {b:.4g} vs {a:.4g} ({100 * (b - a) / a:+.2f} %)")
                    log(f"  {r['run']} computing time: {r['wall_s']:.0f} s vs {ref['wall_s']:.0f} s")
    finally:
        s.close()
        (folder / "log.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"\nDone. Results in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
