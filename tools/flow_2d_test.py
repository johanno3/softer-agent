"""2D flow test: is Laminar Flow (+ Darcy volume force in the electrodes) a substitute for
the Brinkman equations? In memory only; SofTer.mph is never saved.

The 2D component (comp1) solves the flow once, stationary, with Brinkman (electrodes porous,
kappa from the electrode material), and the transient Nernst-Planck step reads that velocity.
This script solves only the stationary flow, three ways, on the same mesh:
  BR   the model's Brinkman interface (reference)
  LF   Laminar Flow with a volume force -mu/kappa*u in the electrodes (base-licence route)
  AN   analytic Poiseuille profile in spacer and pipes, zero in the electrodes (no flow solve)
and compares the axial velocity across the cell at x = L/2 and near the inlet/outlet, the
share of the flow inside the electrodes, and the maximum velocity.

Usage: .venv\\Scripts\\python tools\\flow_2d_test.py [--kappa-spacer 1e-10]
  --kappa-spacer  also give the spacer a Darcy term (a less permeable spacer mesh)
Results: experiments/flow_2d/<date-time>/ (results.json, profiles.png)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from softer_agent.comsol import SofTerSession, java_message  # noqa: E402

KAPPA_E = "8.9e-12[m^2]"          # electrode permeability (material mat1)
NO_STAB = False
AN_EXPR = "6*v0*((y-te)/ts)*(1-(y-te)/ts)*(y>te)*(y<te+ts)"


def _jint(v):
    import jpype
    return jpype.JArray(jpype.JInt)(list(v))


def _jstr(v):
    import jpype
    return jpype.JArray(jpype.JString)(list(v))


def all_physics(jm):
    out = []
    for c in [str(t) for t in jm.component().tags()]:
        out += [str(p) for p in jm.component(c).physics().tags()]
    return out


def stationary_study(jm, tag, active: str, log):
    if tag in [str(t) for t in jm.study().tags()]:
        jm.study().remove(tag)
    st = jm.study().create(tag)
    step = st.create("stat", "Stationary")
    acts = []
    for p in all_physics(jm):
        acts += [p, "on" if p == active else "off"]
    step.set("activate", _jstr(acts))
    try:
        step.set("activateCoupling", _jstr(["rfd1", "off"]))
    except Exception:  # noqa: BLE001
        pass
    st.createAutoSequences("all")
    log(f"  study {tag}: stationary, only {active} active")
    return st


def selections(jm):
    br = jm.component("comp1").physics("br")
    out = {}
    for tag in ("porous1", "fp1", "inl1", "out1"):
        try:
            out[tag] = [int(x) for x in br.feature(tag).selection().entities()]
        except Exception:  # noqa: BLE001
            out[tag] = None
    # The electrodes are porous through the default Fluid and Matrix Properties node (all
    # domains); fp1 makes spacer and pipes free fluid. Porous = all domains minus fp1.
    if not out.get("porous1"):
        try:
            n = int(jm.component("comp1").geom("geom1").getNDomains())
        except Exception:  # noqa: BLE001
            n = 5
        out["porous1"] = [d for d in range(1, n + 1) if d not in (out.get("fp1") or [])]
    return out


def add_laminar(jm, sel, kappa_spacer, log):
    comp = jm.component("comp1")
    if "softer_spf" in [str(t) for t in comp.physics().tags()]:
        comp.physics().remove("softer_spf")
    spf = comp.physics().create("softer_spf", "LaminarFlow", "geom1")
    spf.field("velocity").component(_jstr(["u_lf", "v_lf", "w_lf"]))
    spf.field("pressure").field("p_lf")
    # Same discretization as Brinkman (P2+P1) and creeping (Stokes) flow
    for prop, name, val in (("ShapeProperty", "order_fluid", "2"),
                            ("PhysicalModelProperty", "StokesFlowProp", "1")):
        try:
            spf.prop(prop).set(name, val)
            log(f"  Laminar Flow: {name} = {val}")
        except Exception as exc:  # noqa: BLE001
            log(f"  ! Laminar Flow {name}: {java_message(exc).splitlines()[0]}")
    if NO_STAB:
        done = []
        for group in ("StabilizationProperty", "Stabilization", "ConsistentStabilization"):
            for name in ("StreamlineDiffusion", "CrosswindDiffusion", "streamlineDiffusion", "crosswindDiffusion"):
                try:
                    spf.prop(group).set(name, "0")
                    done.append(f"{group}.{name}")
                except Exception:  # noqa: BLE001
                    pass
        log(f"  Laminar Flow stabilization off: {done or 'property not found'}")
    fp = spf.feature("fp1")
    for prop, val in (("rho_mat", "userdef"), ("rho", "1000[kg/m^3]"), ("mu_mat", "userdef"), ("mu", "1e-3[Pa*s]")):
        try:
            fp.set(prop, val)
        except Exception as exc:  # noqa: BLE001
            log(f"  ! fp1 {prop}: {java_message(exc).splitlines()[0]}")
    porous = sel.get("porous1") or []
    free = sel.get("fp1") or []
    vf = spf.create("vf_e", "VolumeForce", 2)
    vf.selection().set(_jint(porous))
    vf.set("F", _jstr([f"-(1e-3[Pa*s])/({KAPPA_E})*u_lf", f"-(1e-3[Pa*s])/({KAPPA_E})*v_lf", "0"]))
    if kappa_spacer:
        sp = [d for d in free if d not in (min(free), max(free))] or free
        vs = spf.create("vf_s", "VolumeForce", 2)
        vs.selection().set(_jint(sp))
        vs.set("F", _jstr([f"-(1e-3[Pa*s])/({kappa_spacer})*u_lf", f"-(1e-3[Pa*s])/({kappa_spacer})*v_lf", "0"]))
        log(f"  spacer Darcy term on domains {sp}, kappa = {kappa_spacer}")
    inl = spf.create("inl1", "InletBoundary", 1)
    inl.selection().set(_jint(sel["inl1"]))
    inl.set("U0in", "v0")
    out = spf.create("out1", "OutletBoundary", 1)
    out.selection().set(_jint(sel["out1"]))
    log(f"  Laminar Flow: Darcy force on electrodes {porous}, inlet {sel['inl1']}, outlet {sel['out1']}")
    return spf


def maybe_spacer_darcy_brinkman(jm, sel, kappa_spacer, log):
    """For the 'less permeable spacer' case: make the spacer porous in Brinkman too."""
    if not kappa_spacer:
        return
    br = jm.component("comp1").physics("br")
    free = sel.get("fp1") or []
    sp = [d for d in free if d not in (min(free), max(free))] or free
    pm = br.create("softer_pm_spacer", "PorousMedium", 2)
    pm.selection().set(_jint(sp))
    tensor = _jstr([kappa_spacer, "0", "0", "0", kappa_spacer, "0", "0", "0", kappa_spacer])
    targets = [("PorousMedium", pm)]
    try:
        targets += [(str(t), pm.feature(str(t))) for t in pm.feature().tags()]
    except Exception:  # noqa: BLE001
        pass
    done = []
    for name, f in targets:
        props = [str(x) for x in f.properties()]
        for prop, val in (("kappa_mat", "userdef"), ("kappa", tensor), ("epsilon_p_mat", "userdef"),
                          ("epsilon_p", "0.7"), ("FluidMaterial", None)):
            if prop in props and val is not None:
                try:
                    f.set(prop, val)
                    done.append(f"{name}.{prop}")
                except Exception as exc:  # noqa: BLE001
                    log(f"  ! {name}.{prop}: {java_message(exc).splitlines()[0]}")
        log(f"  Brinkman spacer node {name}: properties with kappa/epsilon: "
            f"{[p for p in props if 'kappa' in p or 'epsilon' in p]}")
    log(f"  set: {done}")
    log(f"  Brinkman: spacer porous on {sp}, kappa = {kappa_spacer}")


def profile(s, solution_ds_tag, uexpr, xs, ymax, log, npts=401):
    """Axial velocity vs y at the given x positions: a column of cut points, evaluated with
    COMSOL's point evaluation (MPh's evaluate() only accepts solution datasets)."""
    import numpy as np
    jm = s.jm
    dsets = jm.result().dataset()
    num = jm.result().numerical()
    out = {}
    ys = np.linspace(0.0, ymax, npts)
    for name, x0 in xs.items():
        tag, etag = f"softer_cpt_{name}", f"softer_ev_{name}"
        for group, t in ((dsets, tag), (num, etag)):
            if t in [str(x) for x in group.tags()]:
                group.remove(t)
        cp = dsets.create(tag, "CutPoint2D")
        cp.set("data", solution_ds_tag)
        cp.set("pointx", " ".join(f"{x0:.9g}" for _ in ys))
        cp.set("pointy", " ".join(f"{y:.9g}" for y in ys))
        ev = num.create(etag, "EvalPoint")
        ev.set("data", tag)
        import jpype
        ev.set("expr", jpype.JArray(jpype.JString)([uexpr]))
        vals = np.asarray([list(r) for r in ev.getReal()], dtype=float).ravel()
        if len(vals) != len(ys):
            log(f"  ({name}: got {len(vals)} values for {len(ys)} points)")
            n = min(len(vals), len(ys))
            vals, yy = vals[:n], ys[:n]
        else:
            yy = ys
        out[name] = {"y": yy.tolist(), "u": vals.tolist()}
        num.remove(etag)
        dsets.remove(tag)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappa-spacer", default="", help="also make the spacer porous, e.g. 1e-10[m^2]")
    ap.add_argument("--no-stab", action="store_true", help="Laminar Flow without consistent stabilization")
    args = ap.parse_args()
    global NO_STAB
    NO_STAB = args.no_stab
    folder = ROOT / "experiments" / "flow_2d" / _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    import numpy as np
    s = SofTerSession(log=log)
    res: dict = {"kappa_spacer": args.kappa_spacer}
    try:
        jm = s.jm
        sel = selections(jm)
        res["selections"] = sel
        log(f"  Brinkman selections: {sel}")
        vals = {n: float(jm.param().evaluate(n)) for n in ("L", "Lp", "te", "ts", "v0")}
        res["params"] = vals
        L, te, ts, v0 = vals["L"], vals["te"], vals["ts"], vals["v0"]
        xs = {"inlet_edge": 0.02 * L, "middle": 0.5 * L, "outlet_edge": 0.98 * L}
        maybe_spacer_darcy_brinkman(jm, sel, args.kappa_spacer, log)
        add_laminar(jm, sel, args.kappa_spacer, log)
        cases = {}
        for key, phys in (("BR", "br"), ("LF", "softer_spf")):
            st = stationary_study(jm, f"softer_flow_{key}", phys, log)
            try:
                st.run()
            except Exception as exc:  # noqa: BLE001
                cases[key] = {"error": java_message(exc)[:800]}
                msg = [ln.strip() for ln in java_message(exc).splitlines() if ln.strip()]
                log(f"  {key} failed: " + " | ".join(msg[:14]))
                continue
            # the dataset of the new solution
            sol_tag = None
            for t in [str(x) for x in jm.sol().tags()]:
                if str(jm.sol(t).study()) == f"softer_flow_{key}":
                    sol_tag = t
            ds = jm.result().dataset().create(f"softer_ds_{key}", "Solution")
            ds.set("solution", sol_tag)
            ds.set("comp", "comp1")
            ds.label(f"softer flow {key}")
            uexpr = "u" if key == "BR" else "u_lf"
            ymax = 2 * te + ts
            cases[key] = profile(s, f"softer_ds_{key}", uexpr, xs, ymax, log)
            if key == "BR":
                cases["AN"] = profile(s, f"softer_ds_{key}", AN_EXPR, xs, ymax, log)
        res["cases"] = cases
        # Summary at the middle: max velocity, share of flow in the electrodes
        summ = {}
        for key, c in cases.items():
            if "error" in c:
                summ[key] = c
                continue
            y = np.asarray(c["middle"]["y"])
            u = np.asarray(c["middle"]["u"])
            inside = (y > te) & (y < te + ts)
            q_total = np.trapezoid(u, y)
            q_elec = q_total - np.trapezoid(np.where(inside, u, 0.0), y)
            summ[key] = {"u_max_over_v0": float(u.max() / v0), "flow_share_in_electrodes": float(q_elec / q_total),
                         "flux_over_v0_ts": float(q_total / (v0 * ts))}
            log(f"  {key}: u_max/v0 = {summ[key]['u_max_over_v0']:.4f}, share in electrodes = "
                f"{summ[key]['flow_share_in_electrodes']:.2e}, flux/(v0*ts) = {summ[key]['flux_over_v0_ts']:.4f}")
        if "BR" in cases and "error" not in cases["BR"]:
            for key in ("LF", "AN"):
                if key in cases and "error" not in cases[key]:
                    for pos in xs:
                        ub = np.asarray(cases["BR"][pos]["u"])
                        uk = np.asarray(cases[key][pos]["u"])
                        n = min(len(ub), len(uk))
                        dev = float(np.max(np.abs(uk[:n] - ub[:n])) / max(np.max(np.abs(ub)), 1e-30))
                        summ.setdefault(key, {})[f"max_dev_vs_BR_{pos}"] = dev
                        log(f"  {key} vs BR at {pos}: max deviation {100 * dev:.2f} % of u_max")
        res["summary"] = summ
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
            for ax, pos in zip(axes, xs):
                for key, style in (("BR", "-"), ("LF", "--"), ("AN", ":")):
                    c = cases.get(key, {})
                    if pos in c:
                        ax.plot(np.asarray(c[pos]["u"]) / v0, np.asarray(c[pos]["y"]) * 1e3, style, label=key)
                for yy in (te, te + ts):
                    ax.axhline(yy * 1e3, color="0.7", lw=0.8)
                ax.set_title(pos)
                ax.set_xlabel("u / v0")
                ax.grid(alpha=0.3)
            axes[0].set_ylabel("y [mm]")
            axes[0].legend()
            fig.tight_layout()
            fig.savefig(folder / "profiles.png", dpi=110)
        except Exception as exc:  # noqa: BLE001
            log(f"  (no plot: {exc})")
    finally:
        s.close()
        (folder / "results.json").write_text(json.dumps(res, indent=1))
        (folder / "log.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"\nDone. Results in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
