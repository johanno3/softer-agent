"""Experiment: multi-ion component, (A) membrane options and (B) double-layer stabilization.

Everything is applied in memory only; SofTer.mph is never saved.

A  Membrane probe (no solve): which thin-layer types COMSOL offers for the membrane
   nodes, the current settings of Membrane Cathode, and whether a resolved
   ion-exchange-membrane domain feature (fixed space charge, Donnan at its faces)
   can be created in the multi-ion Nernst-Planck interface. Printed only.

B  Stabilization per species (each relative to its own feed concentration):
       S1  double-layer reactions, as in the 1D component:
             anode   (Cl reaction) + Vstab*step_int(0.05*cCl/c0_Cl)
             cathode (K reaction)  - Vstab*step_int(0.05*cK/c0_K)
       S2  S1 + the ion exchange into the micropores throttled per cation near its own
           depletion (uptake only):  R_e,i = -k_balance*e_i*(1 - 0.99*step_int(0.05*c_i/c0_i)*(e_i>0))
           for i = K, Ca. In the multi-ion component the cathode reaction carries K only;
           Ca enters the micropores only through this exchange term.
   Cases (CV, default 0.6 V, time switching): default feed (20 mM K + 20 mM Ca), a dilute
   feed (2 mM K + 1 mM Ca) and a trace-Ca feed (5 mM K + 0.25 mM Ca, where Ca is taken up
   preferentially and can run out locally), each with 0 / S1 / S2: computing time, SAC,
   charge efficiency, Ca/K ratio and the lowest concentrations.

Usage (from the softer-agent folder):
    .venv\\Scripts\\python tools\\multi_ion_experiment.py            # A + all of B
    .venv\\Scripts\\python tools\\multi_ion_experiment.py --probe    # A only (~30 s)
    .venv\\Scripts\\python tools\\multi_ion_experiment.py --only trace_0 trace_S1 trace_S2
Results: softer-agent/experiments/multi_ion/<date-time>/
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

STAB = {
    "per2": "pd + pm + Vpre_anode + Vstab*step_int(0.1/2*cCl/c0_Cl)",
    "per3": "pd + pm + Vpre_cathode - Vstab*step_int(0.1/2*cK/c0_K)",
}
EXCHANGE = {
    "R_eK": "-k_balance*e_K*(1-0.99*step_int(0.1/2*cK/c0_K)*(e_K>0))",
    "R_eCa": "-k_balance*e_Ca*(1-0.99*step_int(0.1/2*cCa/c0_Ca)*(e_Ca>0))",
}
BASE = {
    "cv60": {"name": "multi-ion CV default (20 mM K + 20 mM Ca)", "component": "multi_ion"},
    "cv04": {"name": "multi-ion CV 2 mM K + 1 mM Ca", "component": "multi_ion",
             "parameters": {"c0": "2[mM]", "c0_Ca": "1[mM]"}},
    "trace": {"name": "multi-ion CV 5 mM K + 0.25 mM Ca (trace Ca)", "component": "multi_ion",
              "parameters": {"c0": "5[mM]", "c0_Ca": "0.25[mM]"}},
    "cv01": {"name": "multi-ion CV 0.5 mM K + 0.25 mM Ca", "component": "multi_ion",
             "parameters": {"c0": "0.5[mM]", "c0_Ca": "0.25[mM]"}},
    "cv004": {"name": "multi-ion CV 0.2 mM K + 0.1 mM Ca", "component": "multi_ion",
              "parameters": {"c0": "0.2[mM]", "c0_Ca": "0.1[mM]"}},
    "trace01": {"name": "multi-ion CV 1 mM K + 0.02 mM Ca (trace Ca, dilute)", "component": "multi_ion",
                "parameters": {"c0": "1[mM]", "c0_Ca": "0.02[mM]"}},
}
RUNS = [(c, v) for c in ("cv60", "cv04", "trace", "cv01", "cv004", "trace01") for v in ("0", "S1", "S2")]


def probe_membranes(s: SofTerSession, log) -> dict:
    out: dict = {}
    tcd = s.jm.component("comp3").physics("tcd3")
    tel = tcd.feature("tel2")
    log("\n=== A: membrane probe (multi-ion, Membrane Cathode = tcd3/tel2) ===")
    props = sorted(str(p) for p in tel.properties())
    out["tel2_properties"] = props
    vals = {}
    for p in props:
        try:
            vals[p] = str(tel.getString(p))
        except Exception:  # noqa: BLE001
            try:
                vals[p] = [str(x) for x in tel.getStringArray(p)]
            except Exception:  # noqa: BLE001
                pass
    out["tel2_values"] = vals
    log(f"  tel2 settings: {json.dumps(vals)[:1500]}")
    for name in ("ThinLayerType", "ChargeCarryingSpeciesConcentration"):
        for meth in ("getAllowedPropertyValues", "getAllowedValues"):
            try:
                allowed = [str(x) for x in getattr(tel, meth)(name)]
                out[f"allowed_{name}"] = allowed
                log(f"  allowed {name}: {allowed}")
                break
            except Exception:  # noqa: BLE001
                continue
    # Can a resolved membrane domain feature be created?
    created = {}
    for ftype, dim in (("IonExchangeMembrane", 1), ("IonExchangeMembraneDomain", 1),
                       ("IonExchangeMembraneBoundary", 0), ("ElectrolyteIonExchangeMembraneBoundary", 0),
                       ("NoFlux", 0), ("ThinImpermeableBarrier", 0), ("InteriorWall", 0),
                       ("ThinElectrolyteLayer", 0)):
        tag = "softer_probe"
        try:
            if tag in [str(t) for t in tcd.feature().tags()]:
                tcd.feature().remove(tag)
            f = tcd.create(tag, ftype, dim)
            fprops = sorted(str(p) for p in f.properties())
            created[ftype] = fprops
            log(f"  can create {ftype} (dim {dim}); properties: {fprops[:40]}")
        except Exception as exc:  # noqa: BLE001
            created[ftype] = "no: " + java_message(exc).splitlines()[0][:200]
            log(f"  cannot create {ftype}: {created[ftype]}")
        finally:
            try:
                tcd.feature().remove(tag)
            except Exception:  # noqa: BLE001
                pass
    out["domain_features"] = created
    # Properties of the membrane thin layer for each available thin-layer type (on a copy).
    types = out.get("allowed_ThinLayerType") or ["IonExchangeMembrane", "General", "Electrolyte",
                                                  "Resistive", "GeneralElectrolyte"]
    per_type = {}
    tag = "softer_tel"
    for tt in types:
        try:
            if tag in [str(t) for t in tcd.feature().tags()]:
                tcd.feature().remove(tag)
            f = tcd.create(tag, "ThinElectrolyteLayer", 0)
            f.set("ThinLayerType", tt)
            per_type[tt] = sorted(str(p) for p in f.properties())
            log(f"  ThinLayerType {tt}: properties {per_type[tt]}")
        except Exception as exc:  # noqa: BLE001
            per_type[tt] = "no: " + java_message(exc).splitlines()[0][:200]
            log(f"  ThinLayerType {tt}: {per_type[tt]}")
        finally:
            try:
                tcd.feature().remove(tag)
            except Exception:  # noqa: BLE001
                pass
    out["thin_layer_types"] = per_type
    return out


def apply_exchange_throttle(s: SofTerSession, log) -> dict:
    var = s.jm.component("comp3").variable("var9")
    done = {}
    for name, expr in EXCHANGE.items():
        try:
            var.set(name, expr)
            done[name] = expr
            log(f"  exchange throttle {name} = {expr}")
        except Exception as exc:  # noqa: BLE001
            done[name] = "error: " + java_message(exc).splitlines()[0]
            log(f"  ! could not set {name}: {done[name]}")
    return done


def apply_stabilization(s: SofTerSession, log) -> dict:
    pce = s.jm.component("comp3").physics("tcd3").feature("pce1")
    done = {}
    for tag, expr in STAB.items():
        f = pce.feature(tag)
        before = str(f.getString("Eeq"))
        for prop in ("Eeq", "Eeq_ref"):
            try:
                f.set(prop, expr)
            except Exception as exc:  # noqa: BLE001
                log(f"  ! could not set {tag}.{prop}: {java_message(exc).splitlines()[0]}")
        done[tag] = {"before": before, "after": str(f.getString("Eeq"))}
        log(f"  stabilization {tag}: {done[tag]['after']}")
    return done


def run_one(s: SofTerSession, case: str, variant: str, folder: Path, log) -> dict:
    key = f"{case}_{variant}"
    res: dict = {"run": key, "case": case, "variant": variant}
    log(f"\n=== {key}: {BASE[case]['name']}, stabilization {variant} ===")
    s.client.clear()
    s.model = s.client.load(str(s.model_path))
    s.jm = s.model.java
    s.apply(build_plan(config_from_dict(BASE[case])))
    if variant in ("S1", "S2"):
        res["stabilization"] = apply_stabilization(s, log)
    if variant == "S2":
        res["exchange"] = apply_exchange_throttle(s, log)
    run_dir = folder / key
    run_dir.mkdir(parents=True, exist_ok=True)
    flags: dict = {}

    def on_progress(info):
        if info.get("stalled") and "first_slow" not in flags:
            flags["first_slow"] = {"t": info.get("t"), "wall_s": info.get("wall_s")}

    t0 = time.time()
    try:
        s.solve("multi_ion", progress_file=run_dir / "progress.txt", on_progress=on_progress)
        res["outcome"] = "finished"
    except Exception as exc:  # noqa: BLE001
        res["outcome"] = "error"
        res["error"] = java_message(exc)[:1500]
        log("  solver error: " + " | ".join(ln.strip() for ln in res["error"].splitlines()[2:6]))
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
            data = s.results("multi_ion")
            mw = s.evaluate_parameter("Mw") * 1000.0
            m = summarize(data, mw)
            res["metrics"] = {k: m.get(k) for k in ("SAC_mg_per_g", "charge_efficiency", "cycles_complete",
                                                       "removed_Ca_to_K_molar_ratio", "min_c_electrodes_mM",
                                                       "min_c_cell_mM", "min_c_out_Cl_mM")}
            write_timeseries(data, run_dir / "timeseries.csv")
            plot_run(data, run_dir / "overview.png", key)
        except Exception as exc:  # noqa: BLE001
            res["evaluate_error"] = java_message(exc)[:500]
    m = res.get("metrics", {})
    log(f"  wall {res['wall_s']} s, steps {res.get('steps')}, longest small-step run "
        f"{res.get('longest_small_run')}, slow phase {res['slow_phase']}")
    if m:
        log("  " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="only the membrane probe (part A)")
    ap.add_argument("--only", nargs="+", help="only these runs of part B, e.g. --only trace_0 trace_S1")
    ap.add_argument("--model")
    args = ap.parse_args()
    folder = ROOT / "experiments" / "multi_ion" / _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    s = SofTerSession(args.model, log=log)
    out: dict = {"stabilization_expressions": STAB, "exchange_throttle": EXCHANGE, "runs": []}
    try:
        if not args.only:
            out["membrane_probe"] = probe_membranes(s, log)
            (folder / "results.json").write_text(json.dumps(out, indent=1))
        if not args.probe:
            only = {k.strip() for item in (args.only or []) for k in item.replace(";", ",").split(",") if k.strip()}
            for case, variant in RUNS:
                if only and f"{case}_{variant}" not in only:
                    continue
                out["runs"].append(run_one(s, case, variant, folder, log))
                (folder / "results.json").write_text(json.dumps(out, indent=1))
    finally:
        s.close()
        (folder / "log.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"\nDone. Results in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
