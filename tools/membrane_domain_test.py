"""Membrane test B (multi-ion, in memory only, nothing saved).

The thin ion-exchange membranes (one charge carrier each) are replaced by two thin
membrane DOMAINS of thickness Lmem (1 um by default) at the electrode faces of the
spacer, with COMSOL's Ion Exchange Membrane domain feature (fixed space charge, Donnan
conditions at its faces). Both cations can then pass the cathode membrane; anions are
excluded by the fixed charge.

What the script does to the multi-ion component (comp3, 1D):
  1. records every selection (physics features, probes, materials, mesh),
  2. splits the geometry: 0 | te | te+Lmem | te+ts-Lmem | te+ts | 2te+ts
     (domains: electrode, membrane A, spacer, membrane C, electrode),
  3. maps the recorded selections to the new numbering (old domains 1,2,3 -> 1,3,5;
     old points 1,2,3,4 -> 1,2,5,6; materials on the spacer also cover the membranes),
  4. switches the thin membrane layers off and adds the membrane domain features.

Runs (MCDI, CV 0.6 V, time switching, 5 mM K + 2.5 mM Ca, one cycle):
  ref  current model (thin layers: cathode passes K only)
  B    membrane domains, fixed charge --cm (default 1 M): anode +, cathode -
  Bw   B with weak instead of pointwise constraints for the Donnan conditions
  Bc   B with the time solver's consistent initialization switched off
  Bwc  both
  ref1d / E1d  1D single salt: real thin membranes vs. NO membranes with the co-ion diffusion
       blocked (--block) in the electrodes (cations in the anode, Cl in the cathode). Validates E.
  E    the same co-ion blocking in the multi-ion component (no membranes): K and Ca both move.
  F    both thin membranes kept; Ca transfer added across the cathode membrane point
       (weak contribution with up()/down(), Boltzmann-consistent across the potential jump)
  F2   F plus the charge carried by Ca in the electrolyte-potential equation
  D    thin slabs WITHOUT fixed charge: the anode slab lets cations diffuse --block (1e-6)
       times slower, the cathode slab Cl. Johan's idea: blocks the co-ions, all counter-ions pass.
Usage: .venv\\Scripts\\python tools\\membrane_domain_test.py [--cm 1000[mol/m^3]] [--only B]
Results: experiments/multi_ion/membrane_domain_<date-time>/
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
CFG_1D = {"name": "1D MCDI CV", "component": "1d", "variant": {"membrane": True}, "parameters": {"c0": "5[mM]"}}
# Runs: key -> (config, membranes kept?, component)
RUNS = {
    "ref1d": (CFG_1D, True, "1d"),        # 1D single salt with the real thin membranes (correct for one cation)
    "E1d": (CFG_1D, False, "1d"),         # 1D, no membranes, co-ion diffusion blocked in the electrodes
    "ref": (CFG, True, "multi_ion"),
    "E": (CFG, False, "multi_ion"),
    "D": (CFG, True, "multi_ion"),
    "F": (CFG, True, "multi_ion"),
    "F2": (CFG, True, "multi_ion"),
    "F2p01": (CFG, True, "multi_ion"),     # permeance x 0.1
    "F2p10": (CFG, True, "multi_ion"),     # permeance x 10
    "reftrace": ({**CFG, "parameters": {"c0": "5[mM]", "c0_Ca": "0.01[mM]"}}, True, "multi_ion"),
    "F2trace": ({**CFG, "parameters": {"c0": "5[mM]", "c0_Ca": "0.01[mM]"}}, True, "multi_ion"),
    "reftrace_r0": ({**CFG, "parameters": {"c0": "5[mM]", "c0_Ca": "0.01[mM]"}}, True, "multi_ion"),
    "F2trace_r0": ({**CFG, "parameters": {"c0": "5[mM]", "c0_Ca": "0.01[mM]"}}, True, "multi_ion"),
    "ref_r0": (CFG, True, "multi_ion"),
    "F2_r0": (CFG, True, "multi_ion"),
    "B": (CFG, True, "multi_ion"), "Bw": (CFG, True, "multi_ion"),
    "Bc": (CFG, True, "multi_ion"), "Bwc": (CFG, True, "multi_ion"),
}
ELECTRODE = {"1d": ("comp2", "tcd2", {"cK": "D_K", "cCl": "D_Cl"}),
             "multi_ion": ("comp3", "tcd3", {"cK": "D_K", "cCl": "D_Cl", "cCa": "D_Ca"})}


def block_coions_in_electrodes(s: SofTerSession, component: str, factor: float, log, smooth: str = "") -> dict:
    """No membranes; in the porous electrodes the co-ions diffuse 'factor' times slower:
    cations in the anode (x < te), anions in the cathode (x > te+ts). With smooth = a width
    (e.g. "50[um]"), the factor ramps smoothly from 1 at the electrode/spacer interface to
    'factor' at that depth into the electrode, instead of jumping at the interface."""
    comp_tag, tcd_tag, species = ELECTRODE[component]
    pce = s.jm.component(comp_tag).physics(tcd_tag).feature("pce1")
    out = {}
    f = f"{factor:g}"
    for sp, d in species.items():
        if smooth:
            w = smooth
            if sp == "cCl":   # cathode: blocked for x > te+ts+w
                expr = f"{d}*(1-(1-{f})*flc2hs(x-(te+ts+({w})/2),({w})/2))"
            else:             # anode: blocked for x < te-w
                expr = f"{d}*(1-(1-{f})*flc2hs((te-({w})/2)-x,({w})/2))"
        elif sp == "cCl":
            expr = f"{d}*if(x>te+ts/2,{f},1)"
        else:
            expr = f"{d}*if(x<te+ts/2,{f},1)"
        tensor = [expr, "0", "0", "0", expr, "0", "0", "0", expr]
        try:
            import jpype
            arr = jpype.JArray(jpype.JArray(jpype.JString))([[v] for v in tensor])
        except ImportError:
            arr = [[v] for v in tensor]
        pce.set(f"D_{sp}", arr)
        out[sp] = expr
    log(f"  co-ion blocking in the electrodes: {out}")
    return out
DOMAIN_MAP = {1: [1], 2: [3], 3: [5]}
DOMAIN_MAP_MATERIAL = {1: [1], 2: [2, 3, 4], 3: [5]}
POINT_MAP = {1: [1], 2: [2], 3: [5], 4: [6]}
FIXED_CHARGE_NAMES = ("cfix", "Xfix", "X", "rhofix", "rho_fix", "cm", "c_fix", "FixedSpaceCharge", "rhoq")


def _jint(values):
    try:
        import jpype
        return jpype.JArray(jpype.JInt)(list(values))
    except ImportError:
        return list(values)


def holders(comp):
    """(path, entity, is_material) for everything in comp3 that has a selection."""
    def walk(container, path):
        try:
            tags = [str(t) for t in container.feature().tags()]
        except Exception:  # noqa: BLE001
            return
        for t in tags:
            f = container.feature(t)
            yield f"{path}/{t}", f
            yield from walk(f, f"{path}/{t}")
    for ptag in [str(t) for t in comp.physics().tags()]:
        p = comp.physics(ptag)
        yield f"physics/{ptag}", p, False
        for path, f in walk(p, f"physics/{ptag}"):
            yield path, f, False
    for t in [str(x) for x in comp.probe().tags()]:
        yield f"probe/{t}", comp.probe(t), False
    for kind in ("variable", "cpl", "extraDim", "selection"):
        try:
            group = getattr(comp, kind)()
            for t in [str(x) for x in group.tags()]:
                yield f"{kind}/{t}", getattr(comp, kind)(t), False
        except Exception:  # noqa: BLE001
            continue
    for t in [str(x) for x in comp.material().tags()]:
        yield f"material/{t}", comp.material(t), True
    for mtag in [str(x) for x in comp.mesh().tags()]:
        for path, f in walk(comp.mesh(mtag), f"mesh/{mtag}"):
            yield path, f, False


POINT_HINTS = ("tel", "pot", "/in", "/out", "probe/point", "material/mat9")


def _sel_dim(sel, path: str, ents: list) -> int | None:
    for meth in ("dimension", "dim", "getDimension"):
        try:
            return int(getattr(sel, meth)())
        except Exception:  # noqa: BLE001
            continue
    # Fallback: the 1D component has domains 1-3 and points 1-4.
    if any(e >= 4 for e in ents) or any(h in path for h in POINT_HINTS):
        return 0
    return 1


def snapshot(comp, log) -> list:
    snap = []
    errors = []
    for path, obj, is_mat in holders(comp):
        try:
            sel = obj.selection()
        except Exception:  # noqa: BLE001 - feature without selection
            continue
        try:
            named = str(sel.named() or "")
        except Exception:  # noqa: BLE001
            named = ""
        if named:
            continue
        try:
            ents = [int(x) for x in sel.entities()]
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path}: {java_message(exc).splitlines()[0][:100]}")
            continue
        dim = _sel_dim(sel, path, ents)
        snap.append((path, obj, is_mat, dim, ents))
    log(f"  recorded {len(snap)} selections ({len(errors)} without readable entities)")
    for e in errors[:8]:
        log(f"    skipped {e}")
    return snap


def remap(snap, log) -> list:
    changed = []
    for path, obj, is_mat, dim, ents in snap:
        if dim == 1:
            m = DOMAIN_MAP_MATERIAL if is_mat else DOMAIN_MAP
        elif dim == 0:
            m = POINT_MAP
        else:
            continue
        if dim == 1 and sorted(ents) == [1, 2, 3]:
            new = [1, 2, 3, 4, 5]          # whole component: include the membranes
        else:
            new = sorted({n for e in ents for n in m.get(e, [e])})
        try:
            now = [int(x) for x in obj.selection().entities()]
        except Exception:  # noqa: BLE001
            now = None
        if new != now:
            try:
                obj.selection().set(_jint(new))
                changed.append(f"{path} (dim {dim}): {ents} -> {new}")
            except Exception as exc:  # noqa: BLE001
                changed.append(f"{path}: could not set {new}: {java_message(exc).splitlines()[0]}")
    for c in changed:
        log(f"    {c}")
    return changed


def describe(f) -> dict:
    out = {}
    for p in sorted(str(x) for x in f.properties()):
        if p.startswith(("minput_", "StudyStep", "editModelInputs")):
            continue
        try:
            out[p] = str(f.getString(p))
        except Exception:  # noqa: BLE001
            try:
                out[p] = [str(x) for x in f.getStringArray(p)]
            except Exception:  # noqa: BLE001
                out[p] = "?"
    return out


def split_geometry(s: SofTerSession, log) -> dict:
    comp = s.jm.component("comp3")
    info: dict = {}
    snap = snapshot(comp, log)
    if len(snap) < 10:
        raise RuntimeError(f"only {len(snap)} selections could be recorded; not changing the geometry")
    geom = comp.geom("geom4")
    coords = ["0", "te", "te+Lmem", "te+ts-Lmem", "te+ts", "te+ts+te"]
    geom.feature("i1").set("coord", coords)
    geom.run()
    log(f"  geometry: {coords}")
    info["remapped"] = remap(snap, log)
    for tag in ("tel1", "tel2"):
        comp.physics("tcd3").feature(tag).active(False)
    return info


def build_blocking_slabs(s: SofTerSession, factor: float, log) -> dict:
    """Thin slabs without fixed charge where the blocked ions diffuse 'factor' times slower:
    anode slab blocks the cations, cathode slab blocks the anion (Cl)."""
    info = split_geometry(s, log)
    tcd = s.jm.component("comp3").physics("tcd3")
    normal = {"cK": "D_K", "cCl": "D_Cl", "cCa": "D_Ca"}
    blocked = {"anode": ("cK", "cCa"), "cathode": ("cCl",)}
    info["slabs"] = {}
    for side, dom in (("anode", 2), ("cathode", 4)):
        tag = f"softer_slab_{side}"
        f = None
        for ftype in ("Ice", "Electrolyte", "ElectrolyteModel"):
            try:
                f = tcd.create(tag, ftype, 1)
                break
            except Exception:  # noqa: BLE001
                continue
        if f is None:
            raise RuntimeError("could not create an electrolyte domain feature")
        f.selection().set(_jint([dom]))
        vals = {}
        for sp, d in normal.items():
            expr = f"({factor:g})*{d}" if sp in blocked[side] else d
            tensor = [expr, "0", "0", "0", expr, "0", "0", "0", expr]
            try:
                import jpype
                arr = jpype.JArray(jpype.JArray(jpype.JString))([[v] for v in tensor])
            except ImportError:
                arr = [[v] for v in tensor]
            try:
                f.set(f"D_{sp}_mat", "userdef")
            except Exception:  # noqa: BLE001
                pass
            f.set(f"D_{sp}", arr)
            vals[sp] = expr
        info["slabs"][side] = {"domain": dom, "D": vals}
        log(f"  slab {side} (domain {dom}): D = {vals}")
    return info


def build_membrane_domains(s: SofTerSession, cm: str, log, weak: bool = False, consistent_off: bool = False) -> dict:
    info = split_geometry(s, log)
    tcd = s.jm.component("comp3").physics("tcd3")
    info["membranes"] = {}
    for side, dom, sign in (("anode", 2, 1), ("cathode", 4, -1)):
        tag = f"softer_mem_{side}"
        f = tcd.create(tag, "IonExchangeMembrane", 1)
        f.selection().set(_jint([dom]))
        props = describe(f)
        if side == "anode":
            log(f"  Ion Exchange Membrane domain properties: {json.dumps(props)[:3000]}")
        set_ok = {}
        for name in FIXED_CHARGE_NAMES:
            if name in props:
                try:
                    # rhofix is a space charge density [C/m^3]: sign * F * fixed-charge concentration
                    f.set(name, f"({sign})*F_const*{cm}" if name in ("rhofix", "rhoq") else cm)
                    set_ok[name] = cm
                except Exception as exc:  # noqa: BLE001
                    set_ok[name] = "error: " + java_message(exc).splitlines()[0]
        for prop, val in (("fm", str(sign)), ("FixedChargeSign", str(sign)), ("zfix", str(sign))):
            if prop in props:
                try:
                    f.set(prop, val)
                    set_ok[prop] = val
                except Exception as exc:  # noqa: BLE001
                    set_ok[prop] = "error: " + java_message(exc).splitlines()[0]
        for sp, d in (("cK", "D_K"), ("cCl", "D_Cl"), ("cCa", "D_Ca")):
            for prop, val in ((f"D_{sp}_mat", "userdef"), (f"D_{sp}", d)):
                if prop in props:
                    try:
                        f.set(prop, val)
                    except Exception:  # noqa: BLE001
                        pass
        if "ApplyDonnanBoundaryConditions" in props:
            f.set("ApplyDonnanBoundaryConditions", "1")
        if weak and "constraintOptions" in props:
            f.set("constraintOptions", "weakConstraints")
            log(f"    {side}: weak constraints")
        # Initial values inside the membrane: electroneutral with the fixed charge
        # (counter-ions ~ cm, co-ions small), otherwise the initial state is inconsistent.
        it = f"softer_init_{side}"
        try:
            ini = tcd.create(it, "init", 1)
            ini.selection().set(_jint([dom]))
            if sign < 0:   # cation exchange: K and Ca share the fixed charge as in the feed
                initc = [f"{cm}*c0/(c0+2*c0_Ca)+0.01[mM]", "0.01[mM]", f"{cm}*c0_Ca/(c0+2*c0_Ca)"]
            else:          # anion exchange
                initc = ["0.01[mM]", f"{cm}+0.03[mM]", "0.01[mM]"]
            try:
                import jpype
                arr = jpype.JArray(jpype.JArray(jpype.JString))([[v] for v in initc])
            except ImportError:
                arr = [[v] for v in initc]
            ini.set("initc", arr)
            log(f"    initial values {side}: cK, cCl, cCa = {initc}")
        except Exception as exc:  # noqa: BLE001
            log(f"    ! initial values {side} not set: {java_message(exc).splitlines()[0]}")
        after = describe(f)
        info["membranes"][side] = {"domain": dom, "set": set_ok, "after": after}
        log(f"    check {side}: rhofix = {after.get('rhofix')}, D_cK = {after.get('D_cK')}, "
            f"D_cCa = {after.get('D_cCa')}, D_cCl = {after.get('D_cCl')}")
        log(f"  membrane {side} (domain {dom}): set {set_ok}")
    if consistent_off:
        try:
            s.jm.sol("sol11").feature("t1").set("consistent", "off")
            log("  time solver: consistent initialization off")
        except Exception as exc:  # noqa: BLE001
            log(f"  ! could not switch off consistent initialization: {java_message(exc).splitlines()[0]}")
    return info


CA_FLUX = "P_Ca_mem*(up(cCa)-down(cCa)*exp(zCa*(down(phil)-up(phil))/V_T))"


def add_ca_transfer(s: SofTerSession, with_charge: bool, log, p_factor: str = "1") -> dict:
    """Keep both thin membranes (anode: Cl carrier, cathode: K carrier) and add Ca transfer
    across the cathode membrane point as a weak contribution between its two sides:
        J = P*(up(cCa) - down(cCa)*exp(zCa*(down(phil)-up(phil))/V_T)),  P = D_Ca/Lmem
    (zero at Boltzmann equilibrium across the membrane potential jump). The 'up' side loses J,
    the 'down' side gains it. With with_charge, the charge it carries is added to the
    electrolyte-potential equation as well."""
    tcd = s.jm.component("comp3").physics("tcd3")
    s.jm.param().set("P_Ca_mem", f"({p_factor})*D_Ca/Lmem", "Ca permeance of the cathode membrane (softer-agent test)")
    tag = "softer_ca_transfer"
    if tag in [str(t) for t in tcd.feature().tags()]:
        tcd.feature().remove(tag)
    w = tcd.create(tag, "WeakContribution", 0)
    w.selection().set(_jint([3]))
    expr = f"(down(test(cCa))-up(test(cCa)))*({CA_FLUX})"
    if with_charge:
        expr += f"+zCa*F_const*(down(test(phil))-up(test(phil)))*({CA_FLUX})"
    w.set("weakExpression", expr)
    log(f"  Ca transfer at the cathode membrane: {expr}")
    return {"weak": expr}


def profiles(s: SofTerSession, component: str, run_dir: Path, log) -> dict:
    """Concentration and potential profiles along the cell at a few times (diagnostics)."""
    import numpy as np
    from softer_agent.catalog import COMPONENTS
    comp = COMPONENTS[component]
    ds_tag, label = "softer_prof", "softer profiles"
    datasets = s.jm.result().dataset()
    if ds_tag in [str(t) for t in datasets.tags()]:
        datasets.remove(ds_tag)
    ds = datasets.create(ds_tag, "Solution")
    ds.set("solution", comp.solution)
    ds.set("comp", comp.comp)
    ds.label(label)
    names = ["x", "cK", "cCl"] + (["cCa"] if component == "multi_ion" else []) + ["phil"]
    vals = {n: np.asarray(s.model.evaluate(n, dataset=label)) for n in names}
    t = np.asarray(s.model.evaluate("t", dataset=label)).ravel()
    out = {"times_s": t.tolist()}
    x = vals["x"][-1] if vals["x"].ndim > 1 else vals["x"]
    order = np.argsort(x)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(names) - 1, 1, figsize=(7, 2.2 * (len(names) - 1)), sharex=True)
        idx = sorted(set([0, len(t) // 4, len(t) // 2, 3 * len(t) // 4, len(t) - 1]))
        for ax, n in zip(axes, names[1:]):
            v = vals[n]
            for i in idx:
                row = v[i] if v.ndim > 1 else v
                ax.plot(x[order] * 1e3, row[order], label=f"t = {t[i]:.1f} s")
            ax.set_ylabel(n)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        axes[-1].set_xlabel("x [mm]")
        fig.tight_layout()
        fig.savefig(run_dir / "profiles.png", dpi=110)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        log(f"  (no profile plot: {exc})")
    for n in names[1:]:
        v = vals[n][-1] if vals[n].ndim > 1 else vals[n]
        g = np.abs(np.gradient(v[order], x[order]))
        i = int(np.argmax(g))
        out[n] = {"min": float(np.min(v)), "max": float(np.max(v)), "steepest_at_mm": float(x[order][i] * 1e3)}
        log(f"  profile {n} at t = {t[-1]:.1f} s: min {np.min(v):.4g}, max {np.max(v):.4g}, "
            f"steepest at x = {x[order][i]*1e3:.4f} mm")
    datasets.remove(ds_tag)
    return out


def run(s: SofTerSession, key: str, cm: str, folder: Path, log, factor: float = 1e-6,
        smooth: str = "", tmax: str = "", want_profiles: bool = False) -> dict:
    log(f"\n=== {key} ===")
    s.client.clear()
    s.model = s.client.load(str(s.model_path))
    s.jm = s.model.java
    cfg, keep_membranes, component = RUNS[key]
    cfg = dict(cfg)
    if not keep_membranes:
        cfg["variant"] = {**cfg["variant"], "membrane": False}
    if tmax:
        cfg["parameters"] = {**cfg.get("parameters", {}), "tMax": tmax}
    s.apply(build_plan(config_from_dict(cfg)))
    res: dict = {"run": key, "component": component}
    if key.endswith("_r0"):
        pce = s.jm.component("comp3").physics("tcd3").feature("pce1")
        old = str(pce.getString("Rfilm"))
        pce.set("Rfilm", f"({old})*0")
        log(f"  film resistance switched off: Rfilm = ({old})*0")
    if key.startswith("F"):
        try:
            pf = {"F2p01": "0.1", "F2p10": "10"}.get(key, "1")
            res["setup"] = add_ca_transfer(s, key != "F", log, pf)
        except Exception as exc:  # noqa: BLE001
            res["outcome"] = "setup failed: " + java_message(exc)[:800]
            log("  setup failed: " + " | ".join(java_message(exc).splitlines()[:4]))
            return res
    if key.startswith("E"):
        try:
            res["setup"] = block_coions_in_electrodes(s, component, factor, log, smooth)
        except Exception as exc:  # noqa: BLE001
            res["outcome"] = "setup failed: " + java_message(exc)[:800]
            log("  setup failed: " + " | ".join(java_message(exc).splitlines()[:4]))
            return res
    if key == "D":
        try:
            res["setup"] = build_blocking_slabs(s, factor, log)
        except Exception as exc:  # noqa: BLE001
            res["outcome"] = "setup failed: " + java_message(exc)[:800]
            log("  setup failed: " + " | ".join(java_message(exc).splitlines()[:4]))
            return res
    if key.startswith("B"):
        try:
            res["setup"] = build_membrane_domains(s, cm, log, weak="w" in key[1:], consistent_off="c" in key[1:])
        except Exception as exc:  # noqa: BLE001
            res["outcome"] = "setup failed: " + java_message(exc)[:800]
            log("  setup failed: " + " | ".join(java_message(exc).splitlines()[:4]))
            return res
    run_dir = folder / key
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        s.solve(component, progress_file=run_dir / "progress.txt")
        res["outcome"] = "finished"
    except Exception as exc:  # noqa: BLE001
        res["outcome"] = "error"
        res["error"] = java_message(exc)[:2000]
        log("  solver error: " + " | ".join(ln.strip() for ln in res["error"].splitlines()[2:8]))
    res["wall_s"] = round(time.time() - t0, 1)
    if want_profiles and res["outcome"] == "finished":
        try:
            res["profiles"] = profiles(s, component, run_dir, log)
        except Exception as exc:  # noqa: BLE001
            log(f"  (profiles failed: {java_message(exc).splitlines()[0]})")
    if res["outcome"] == "finished":
        import numpy as np
        try:
            data = s.results(component)
            m = summarize(data, s.evaluate_parameter("Mw") * 1000.0)
            cur = np.asarray(data["current_mA"])
            ch = np.where(cur > 0)[0]
            i_end = int(ch[-1]) if len(ch) else len(cur) - 1
            rem = {f"removed_{ion}_mg_per_g_end_of_charge": float(np.asarray(data[f"cum_removal_{ion}_mg_per_g"])[i_end])
                   for ion in ("K", "Ca", "Cl") if f"cum_removal_{ion}_mg_per_g" in data}
            res["metrics"] = {**{k: m.get(k) for k in ("SAC_mg_per_g", "charge_efficiency",
                                                        "removed_Ca_to_K_molar_ratio", "min_c_out_mM",
                                                        "min_c_out_Cl_mM", "min_c_electrodes_mM")
                                 if m.get(k) is not None}, **rem}
            write_timeseries(data, run_dir / "timeseries.csv")
            plot_run(data, run_dir / "overview.png", key)
            log("  " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                                 for k, v in res["metrics"].items()))
        except Exception as exc:  # noqa: BLE001
            res["evaluate_error"] = java_message(exc)[:800]
            log("  evaluation failed: " + java_message(exc).splitlines()[0])
    log(f"  wall {res['wall_s']} s")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cm", default="1000[mol/m^3]", help="membrane fixed charge concentration")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--block", type=float, default=1e-6, help="D factor for blocked ions (runs D and E)")
    ap.add_argument("--smooth", default="", help="E: ramp width into the electrode, e.g. 50[um]")
    ap.add_argument("--tmax", default="", help="override tMax, e.g. 40[s] for a short diagnostic run")
    ap.add_argument("--profiles", action="store_true", help="save concentration/potential profiles")
    args = ap.parse_args()
    folder = ROOT / "experiments" / "multi_ion" / ("membrane_domain_" + _dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    folder.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    s = SofTerSession(log=log)
    out = []
    try:
        for key in RUNS:
            if args.only and key not in args.only:
                continue
            out.append(run(s, key, args.cm, folder, log, args.block, args.smooth, args.tmax, args.profiles))
            (folder / "results.json").write_text(json.dumps(out, indent=1))
    finally:
        s.close()
        (folder / "log.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"\nDone. Results in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
