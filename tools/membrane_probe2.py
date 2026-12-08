"""Second membrane probe (multi-ion, no solve, nothing saved).

Looks for a way to make the internal membrane points (tcd3, points 2 and 3) block
anions completely while letting all cations through:
  - the options of the Ion Exchange Membrane Boundary feature (IEMTransportModel,
    PotentialCondition, ...) when placed on the cathode membrane point,
  - which other point (dim 0) features the Nernst-Planck interface accepts there,
    and their settings (e.g. per-species flux conditions).

Usage: .venv\\Scripts\\python tools\\membrane_probe2.py
Output: printed, and experiments/multi_ion/membrane_probe2.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from softer_agent.comsol import SofTerSession, java_message  # noqa: E402

CANDIDATES = ["IonExchangeMembraneBoundary", "NoFlux", "Flux", "FluxDiscontinuity", "PartitionCondition",
              "ThinDiffusionBarrier", "ThinImpermeableBarrierPoint", "Concentration", "Continuity",
              "ElectrodeSurface", "InternalElectrodeSurface", "ElectrolyteElectrodeBoundaryInterface",
              "BoundaryElectrodeReaction", "Symmetry", "Inflow", "Outflow"]
SKIP = ("minput_", "StudyStep", "editModelInputs", "pairContrib")


def describe(f) -> dict:
    out = {}
    for p in sorted(str(x) for x in f.properties()):
        if p.startswith(SKIP):
            continue
        entry: dict = {}
        try:
            entry["value"] = str(f.getString(p))
        except Exception:  # noqa: BLE001
            try:
                entry["value"] = [str(x) for x in f.getStringArray(p)]
            except Exception:  # noqa: BLE001
                try:
                    entry["value"] = [[str(x) for x in r] for r in f.getStringMatrix(p)]
                except Exception:  # noqa: BLE001
                    pass
        try:
            allowed = [str(x) for x in f.getAllowedPropertyValues(p)]
            if allowed:
                entry["allowed"] = allowed
        except Exception:  # noqa: BLE001
            pass
        out[p] = entry
    return out


def main() -> int:
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    s = SofTerSession(log=log)
    result: dict = {}
    try:
        tcd = s.jm.component("comp3").physics("tcd3")
        for ftype in CANDIDATES:
            tag = "softer_probe2"
            try:
                if tag in [str(t) for t in tcd.feature().tags()]:
                    tcd.feature().remove(tag)
                f = tcd.create(tag, ftype, 0)
                try:
                    f.selection().set([3])
                except Exception:  # noqa: BLE001
                    pass
                d = describe(f)
                result[ftype] = d
                log(f"\n{ftype}: can be created on the membrane point")
                for p, e in d.items():
                    log(f"   {p} = {e.get('value')}" + (f"   allowed: {e['allowed']}" if "allowed" in e else ""))
                # For the IEM boundary, list what each transport model / potential option exposes.
                if ftype == "IonExchangeMembraneBoundary":
                    for prop in ("IEMTransportModel", "PotentialCondition"):
                        for val in d.get(prop, {}).get("allowed", []):
                            try:
                                f.set(prop, val)
                                extra = sorted(set(describe(f)) - set(d))
                                log(f"   {prop} = {val}: additional properties {extra}")
                                result[f"{ftype}:{prop}={val}"] = describe(f)
                            except Exception as exc:  # noqa: BLE001
                                log(f"   {prop} = {val}: {java_message(exc).splitlines()[0][:150]}")
            except Exception as exc:  # noqa: BLE001
                result[ftype] = "no"
                log(f"\n{ftype}: not available ({java_message(exc).splitlines()[0][:120]})")
            finally:
                try:
                    tcd.feature().remove(tag)
                except Exception:  # noqa: BLE001
                    pass
    finally:
        s.close()
        out = ROOT / "experiments" / "multi_ion"
        out.mkdir(parents=True, exist_ok=True)
        (out / "membrane_probe2.json").write_text(json.dumps(result, indent=1))
        (out / "membrane_probe2_log.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
