"""Membrane test A (multi-ion, in memory only, nothing saved).

Replaces the two thin ion-exchange membranes (Membrane Anode/Cathode, one charge
carrier each) by COMSOL's Ion Exchange Membrane Boundary with the transport model
"MultipleIons" and a Donnan potential condition, directly on the same internal
points (no membrane domain). Question: does COMSOL accept it, and does it then
block the co-ions while letting both K+ and Ca2+ through?

Runs (MCDI, CV 0.6 V, time switching, 5 mM K + 2.5 mM Ca, one cycle):
  ref    current model (thin layers: anode passes Cl only, cathode K only)
  A      IEM boundaries, MultipleIons, fixed charge cm, anode fm = +1, cathode fm = -1
  Aflip  the same with the signs of fm swapped (in case fm means the opposite)
Reported: removal of K, Ca and Cl per charging phase, charge efficiency, effluent.

Usage: .venv\\Scripts\\python tools\\membrane_test.py [--cm 1000] [--only A]
Results: experiments/multi_ion/membrane_<date-time>/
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

CFG = {"name": "multi-ion MCDI CV", "component": "multi_ion", "variant": {"membrane": True},
       "parameters": {"c0": "5[mM]", "c0_Ca": "2.5[mM]"}}
POINTS = {"anode": 2, "cathode": 3}


def use_iem_boundaries(s: SofTerSession, cm: str, flip: bool, log) -> dict:
    tcd = s.jm.component("comp3").physics("tcd3")
    info: dict = {}
    for tag in ("tel1", "tel2"):
        tcd.feature(tag).active(False)
    for side, point in POINTS.items():
        tag = f"softer_iem_{side}"
        if tag in [str(t) for t in tcd.feature().tags()]:
            tcd.feature().remove(tag)
        f = tcd.create(tag, "IonExchangeMembraneBoundary", 0)
        f.selection().set([point])
        sign = 1 if side == "anode" else -1
        if flip:
            sign = -sign
        for prop, val in (("IEMTransportModel", "MultipleIons"), ("PotentialCondition", "Donnan"),
                          ("cm", cm), ("fm", str(sign))):
            try:
                f.set(prop, val)
            except Exception as exc:  # noqa: BLE001
                log(f"  ! {side}: could not set {prop}: {java_message(exc).splitlines()[0]}")
        info[side] = {p: str(f.getString(p)) for p in ("IEMTransportModel", "PotentialCondition", "cm", "fm",
                                                         "ChargeCarryingSpeciesConcentration")}
        log(f"  IEM boundary {side} (point {point}): {info[side]}")
    return info


def run(s: SofTerSession, key: str, cm: str, folder: Path, log) -> dict:
    log(f"\n=== {key} ===")
    s.client.clear()
    s.model = s.client.load(str(s.model_path))
    s.jm = s.model.java
    s.apply(build_plan(config_from_dict(CFG)))
    res: dict = {"run": key}
    if key != "ref":
        try:
            res["iem"] = use_iem_boundaries(s, cm, key == "Aflip", log)
        except Exception as exc:  # noqa: BLE001
            res["outcome"] = "setup failed: " + java_message(exc)[:500]
            log("  setup failed: " + java_message(exc).splitlines()[0])
            return res
    run_dir = folder / key
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        s.solve("multi_ion", progress_file=run_dir / "progress.txt")
        res["outcome"] = "finished"
    except Exception as exc:  # noqa: BLE001
        res["outcome"] = "error"
        res["error"] = java_message(exc)[:1500]
        log("  solver error: " + " | ".join(ln.strip() for ln in res["error"].splitlines()[2:7]))
    res["wall_s"] = round(time.time() - t0, 1)
    if res["outcome"] == "finished":
        import numpy as np
        data = s.results("multi_ion")
        m = summarize(data, s.evaluate_parameter("Mw") * 1000.0)
        cur = np.asarray(data["current_mA"])
        t = np.asarray(data["time_s"])
        ch = cur > 0
        i_end = int(np.where(ch)[0][-1]) if ch.any() else len(t) - 1
        rem = {}
        for ion, mw in (("K", 39.1), ("Ca", 40.08), ("Cl", 35.45)):
            col = f"cum_removal_{ion}_mg_per_g"
            if col in data:
                rem[f"removed_{ion}_mg_per_g_end_of_charge"] = float(np.asarray(data[col])[i_end])
        res["metrics"] = {**{k: m.get(k) for k in ("SAC_mg_per_g", "charge_efficiency", "removed_Ca_to_K_molar_ratio",
                                                    "min_c_out_K_mM", "min_c_out_Ca_mM", "min_c_out_Cl_mM",
                                                    "min_c_electrodes_mM")}, **rem}
        write_timeseries(data, run_dir / "timeseries.csv")
        plot_run(data, run_dir / "overview.png", key)
        log("  " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                             for k, v in res["metrics"].items()))
    log(f"  wall {res['wall_s']} s")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cm", default="1000[mol/m^3]", help="membrane fixed charge concentration")
    ap.add_argument("--only", nargs="+")
    args = ap.parse_args()
    folder = ROOT / "experiments" / "multi_ion" / ("membrane_" + _dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    folder.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    s = SofTerSession(log=log)
    out = []
    try:
        for key in ("ref", "A", "Aflip"):
            if args.only and key not in args.only:
                continue
            out.append(run(s, key, args.cm, folder, log))
            (folder / "results.json").write_text(json.dumps(out, indent=1))
    finally:
        s.close()
        (folder / "log.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"\nDone. Results in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
