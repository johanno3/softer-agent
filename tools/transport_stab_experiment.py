"""Experiment: transport stabilization in the spacer + hold time after switching.

Two candidate measures, applied in memory only (SofTer.mph is never saved):

  g  "mobility throttle": in Electrolyte 1 (the spacer) the ion mobilities become
        u_m,i = D_i/(F*V_T) * g(c_i),  g = 1 - 0.99*step_int(0.05*c_i/c0)
     i.e. Nernst-Einstein above ~5% of c0 and down to 1% of it as c_i -> 0. The
     conductivity then falls faster than c, which should throttle the current in
     CV before the spacer empties (negative feedback) and make CC hit the voltage
     limit quickly instead of crawling.

  H  "hold time": after each voltage-triggered switch, the implicit events are
     blocked for thold (default 30 s), against chattering at the thresholds.
     Implemented with an extra discrete state tsw (time of the last switch).

Cases (1D component, results compared with the reference runs of 2026-12-01):
  cv20   CV default (c0 = 20 mM)                       g
  cv05   CV, c0 = 0.5 mM                               g
  cc089  MCDI CC 3.0 mA at 5 mM, 0-1 V (R = 0.89)      g, H, g+H
  cc101  MCDI CC 3.4 mA at 5 mM, 0-1 V (R = 1.01)      g, H, g+H   (reference took 15 min)

Usage (from the softer-agent folder):
    .venv\\Scripts\\python tools\\transport_stab_experiment.py              # all
    .venv\\Scripts\\python tools\\transport_stab_experiment.py --skip-slow  # without R = 1.01
    .venv\\Scripts\\python tools\\transport_stab_experiment.py --only cc089_g
Results: softer-agent/experiments/transport_stab/<date-time>/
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

from softer_agent.comsol import SofTerSession, java_message  # noqa: E402
from softer_agent.config import build_plan, config_from_dict  # noqa: E402
from softer_agent.results import plot_run, summarize, write_timeseries  # noqa: E402
from softer_agent.stability import parse_steps  # noqa: E402

THOLD = "30[s]"
G_EXPR = "(1-0.99*step_int(0.05*{c}/c0))"
SPECIES = {"cK": "D_K", "cCl": "D_Cl"}

MCDI = {"charging": "CC", "switching": "voltage", "membrane": True}
BASE = {
    "cv20": {"name": "CV default"},
    "cv05": {"name": "CV 0.5 mM", "parameters": {"c0": "0.5[mM]"}},
    "cc089": {"name": "MCDI CC R=0.89", "variant": MCDI,
              "parameters": {"c0": "5[mM]", "iCC_0": "3.0[mA]", "Vupper": "1.0[V]", "Vlower": "0[V]"}},
    "cc101": {"name": "MCDI CC R=1.01", "variant": MCDI,
              "parameters": {"c0": "5[mM]", "iCC_0": "3.4[mA]", "Vupper": "1.0[V]", "Vlower": "0[V]"}},
}
# Reference results without g/H (agent_runs of 2026-12-01)
REFERENCE = {
    "cv20": {"wall_s": 40.5, "SAC_mg_per_g": 5.15, "charge_efficiency": 0.640, "min_c_cell_mM": 7.13, "cycles_complete": 1},
    "cv05": {"wall_s": 39.4, "SAC_mg_per_g": 0.92, "charge_efficiency": 0.868, "min_c_cell_mM": 0.0146, "cycles_complete": 1},
    "cc089": {"wall_s": 31.0, "SAC_mg_per_g": 2.24, "charge_efficiency": 0.780, "min_c_cell_mM": 0.0112, "cycles_complete": 4},
    "cc101": {"wall_s": 928.5, "SAC_mg_per_g": 0.49, "charge_efficiency": 0.435, "min_c_cell_mM": 0.0016, "cycles_complete": 14},
}
RUNS = [("cv20", "g"), ("cv05", "g"), ("cc089", "g"), ("cc089", "H"), ("cc089", "gH"),
        ("cc101", "g"), ("cc101", "H"), ("cc101", "gH")]


def _arr(values, kind="str"):
    import jpype
    return jpype.JArray(jpype.JString if kind == "str" else jpype.JInt)(values)


def discover_mobility(feat, log) -> dict:
    """Find how the Electrolyte node stores mobilities (names differ between versions)."""
    props = sorted(str(p) for p in feat.properties())
    cand = [p for p in props if "um" in p.lower() or "mob" in p.lower()]
    log(f"  Electrolyte 1 properties mentioning mobility: {cand}")
    return {"all": props, "candidates": cand}


def apply_mobility_throttle(jm, log) -> dict:
    """Electrolyte 1 stores all species' mobilities in one property 'um' and the model
    choice in 'MobilityModel' (COMSOL 6.3). Read the layout, switch to user defined and
    fill one entry (or one tensor diagonal) per species."""
    feat = jm.component("comp2").physics("tcd2").feature("ice1")
    info = discover_mobility(feat, log)
    out: dict = {"ok": False, "candidates": info["candidates"]}
    try:
        model_old = str(feat.getString("MobilityModel"))
        um_old = [[str(x) for x in r] for r in feat.getStringMatrix("um")]
    except Exception as exc:  # noqa: BLE001
        log(f"  ! cannot read um/MobilityModel: {java_message(exc).splitlines()[0]}")
        return out
    out.update({"MobilityModel_before": model_old, "um_before": um_old})
    log(f"  MobilityModel = {model_old}; um layout {len(um_old)}x{len(um_old[0]) if um_old else 0}: {um_old}")
    # 1) switch to user-defined mobility (accept a few spellings; keep what reads back)
    chosen = None
    for val in ("userdef", "UserDefined", "user_defined", "userDefined"):
        try:
            feat.set("MobilityModel", val)
            back = str(feat.getString("MobilityModel"))
            if back == val:
                chosen = val
                break
        except Exception:  # noqa: BLE001
            continue
    if chosen is None:
        log("  ! could not switch MobilityModel to user defined")
        feat.set("MobilityModel", model_old)
        return out
    log(f"  MobilityModel -> {chosen}")
    # 2) fill um: one entry per species (n = 2) or 9 tensor entries per species (n = 18), column vector
    species = list(SPECIES)
    n_rows = len(um_old)
    n_cols = len(um_old[0]) if um_old else 0
    exprs = [f"{SPECIES[sp]}/(F_const*V_T)*{G_EXPR.format(c=sp)}" for sp in species]
    try:
        if n_rows == len(species) and n_cols == 1:
            for i, e in enumerate(exprs):
                feat.setIndex("um", e, i, 0)
        elif n_rows == 9 * len(species) and n_cols == 1:
            for k, e in enumerate(exprs):
                for d in (0, 4, 8):
                    feat.setIndex("um", e, 9 * k + d, 0)
        elif n_rows == len(species) and n_cols == 9:
            for k, e in enumerate(exprs):
                for d in (0, 4, 8):
                    feat.setIndex("um", e, k, d)
        elif n_rows == 9 and n_cols == len(species):
            for k, e in enumerate(exprs):
                for d in (0, 4, 8):
                    feat.setIndex("um", e, d, k)
        else:
            log(f"  ! unexpected um layout {n_rows}x{n_cols}; not changed")
            feat.set("MobilityModel", model_old)
            return out
    except Exception as exc:  # noqa: BLE001
        log(f"  ! could not set um: {java_message(exc).splitlines()[0]}")
        feat.set("MobilityModel", model_old)
        return out
    um_new = [[str(x) for x in r] for r in feat.getStringMatrix("um")]
    log(f"  um now: {um_new}")
    out.update({"ok": True, "MobilityModel": chosen, "um_after": um_new})
    return out


def apply_hold_time(jm, log) -> dict:
    ev = jm.component("comp2").physics("ev2")
    try:
        jm.param().set("thold", THOLD, "hold time after switching (experiment)")
        tags = [str(t) for t in ev.feature().tags()]
        if "dshold" not in tags:
            ev.create("dshold", "DiscreteStates")
        ds = ev.feature("dshold")
        ds.set("dim", _arr(["tsw"]))
        ds.set("dimInit", _arr(["-1e6"]))
        ds.set("dimDescr", _arr(["time of last switch [s]"]))
        for tag, cond, on in (("impl1", "tooHigh>0", "0"), ("impl2", "tooLow<0", "1")):
            f = ev.feature(tag)
            f.set("condition", f"{cond}&&(t/1[s]-tsw)>thold/1[s]")
            f.set("reInitName", _arr(["ON", "tsw"]))
            f.set("reInitValue", _arr([on, "t/1[s]"]))
            log(f"  hold time: {tag} condition = {f.getString('condition')}")
        return {"ok": True, "thold": THOLD}
    except Exception as exc:  # noqa: BLE001
        msg = java_message(exc).splitlines()[0]
        log(f"  ! hold time not applied: {msg}")
        return {"ok": False, "error": msg}


def run_one(s: SofTerSession, case: str, variant: str, folder: Path, log) -> dict:
    key = f"{case}_{variant}"
    res: dict = {"run": key, "case": case, "variant": variant}
    log(f"\n=== {key}: {BASE[case]['name']} with {'+'.join({'g': 'mobility throttle', 'H': 'hold time'}[v] for v in variant)} ===")
    s.client.clear()
    s.model = s.client.load(str(s.model_path))
    s.jm = s.model.java
    cfg = config_from_dict(BASE[case])
    s.apply(build_plan(cfg))
    if "g" in variant:
        res["mobility"] = apply_mobility_throttle(s.jm, log)
        if not res["mobility"]["ok"]:
            res["outcome"] = "skipped (mobility throttle not applicable)"
            return res
    if "H" in variant:
        res["hold"] = apply_hold_time(s.jm, log)
        if not res["hold"]["ok"]:
            res["outcome"] = "skipped (hold time not applicable)"
            return res
    run_dir = folder / key
    run_dir.mkdir(parents=True, exist_ok=True)
    flags = {}

    def on_progress(info):
        if info.get("stalled") and "first_slow" not in flags:
            flags["first_slow"] = {"t": info.get("t"), "wall_s": info.get("wall_s")}

    t0 = time.time()
    try:
        s.solve("1d", progress_file=run_dir / "progress.txt", on_progress=on_progress)
        res["outcome"] = "finished"
    except Exception as exc:  # noqa: BLE001
        res["outcome"] = "error"
        res["error"] = java_message(exc)[:1500]
        log("  solver error: " + res["error"].splitlines()[0][:300])
    res["wall_s"] = round(time.time() - t0, 1)
    try:
        rows = parse_steps((run_dir / "progress.txt").read_text(encoding="utf-8", errors="replace"))
        longest, cur = 0, 0
        for _, _, dt in rows:
            cur = cur + 1 if dt < 1.0 else 0
            longest = max(longest, cur)
        res["steps"], res["longest_small_run"] = len(rows), longest
    except OSError:
        pass
    res["slow_phase"] = flags.get("first_slow")
    if res["outcome"] == "finished":
        try:
            data = s.results("1d")
            m = summarize(data, 74.55)
            res["metrics"] = {k: m.get(k) for k in ("SAC_mg_per_g", "charge_efficiency", "cycles_complete",
                                                       "min_c_cell_mM", "min_c_electrodes_mM", "min_c_out_mM")}
            write_timeseries(data, run_dir / "timeseries.csv")
            plot_run(data, run_dir / "overview.png", key)
        except Exception as exc:  # noqa: BLE001
            res["evaluate_error"] = java_message(exc)[:500]
    m = res.get("metrics", {})
    ref = REFERENCE[case]
    log(f"  wall {res['wall_s']} s (ref {ref['wall_s']}), steps {res.get('steps')}, longest small-step run "
        f"{res.get('longest_small_run')}, slow phase {res['slow_phase']}")
    if m:
        log(f"  SAC {m.get('SAC_mg_per_g', float('nan')):.3g} (ref {ref['SAC_mg_per_g']}), CE "
            f"{m.get('charge_efficiency', float('nan')):.3g} (ref {ref['charge_efficiency']}), cycles "
            f"{m.get('cycles_complete')} (ref {ref['cycles_complete']}), min cell c "
            f"{m.get('min_c_cell_mM', float('nan')):.3g} mM (ref {ref['min_c_cell_mM']})")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-slow", action="store_true", help="skip the R = 1.01 runs")
    ap.add_argument("--only", nargs="+", help="run only these, e.g. --only cv20_g cc089_g")
    ap.add_argument("--model")
    args = ap.parse_args()
    folder = ROOT / "experiments" / "transport_stab" / _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    s = SofTerSession(args.model, log=log)
    results = []
    try:
        for case, variant in RUNS:
            key = f"{case}_{variant}"
            only = {k.strip() for item in (args.only or []) for k in item.replace(";", ",").split(",") if k.strip()}
            if only and key not in only:
                continue
            if args.skip_slow and case == "cc101":
                continue
            results.append(run_one(s, case, variant, folder, log))
            (folder / "results.json").write_text(json.dumps({"reference": REFERENCE, "runs": results}, indent=1))
    finally:
        s.close()
        (folder / "log.txt").write_text("\n".join(lines), encoding="utf-8")
    if not results:
        log(f"\nNo run matched. Available: {', '.join(f'{c}_{v}' for c, v in RUNS)}")
    log(f"\nDone. Results in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
