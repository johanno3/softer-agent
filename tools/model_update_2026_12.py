"""Model update of SofTer.mph (December 2026), applied through the API.

Changes (each checks the expected old state first and stops otherwise; steps that are
already present are reported as "(already)"):

  2D component (comp1)
   1. Double-layer reactions: Nernst option with cref = own concentrations, as in the 1D
      components. Without it COMSOL 6.3 fails with "Undefined variable ...Vi0N".
   2. Brinkman Equations replaced by Laminar Flow (base COMSOL licence): P2+P1, Stokes flow,
      consistent stabilization off, Darcy volume force -mu_w/kappa_e*u in the electrodes.
      Tested against Brinkman: flow field within 0.4 %, SAC within 0.2 %; with a less
      permeable spacer the same electrode flow share. The transport still reads root.comp1.u.
   3. The unused Reacting Flow coupling (rfd1) is removed.
  Stabilization
   4. The term +/-Vstab*step_int(0.05*c/c0) is removed from the double-layer reactions of
      the 1D and 2D components (no benefit in tests); Vstab stays in the intercalation terms.
   5. Multi-ion film resistance: each species relative to its own feed,
      Rfilm = (1/k_film)/min(cK/c0_K, cCl/c0_Cl, cCa/c0_Ca)*Rc*a*vol
      (was c0/min(cCl, cK, cCa): a trace species inflated it for the whole electrode).
  Multi-ion membranes
   6. Ca transfer across the cathode membrane (the thin ion-exchange membrane carries one
      species, K): weak contribution "Ca Transfer Membrane Cathode [enable with membrane]",
      J = P_Ca_mem*(up(cCa) - down(cCa)*exp(zCa*(down(phil)-up(phil))/V_T)), P_Ca_mem = D_Ca/Lmem,
      with the charge it carries in the electrolyte-potential equation. Off by default, like
      the membranes.
  Smaller items
   7. Multi-ion separation factor sep also updated by Implicit Threshold Upper.
   8. iCC_0 default C*Vext_0/tSwitch (was 2*C*Vext_0/tSwitch).
   9. Explicit Events 1/2 of the 1D and multi-ion components labelled "[disable with implicit]".

The input file is never modified. Usage (from the softer-agent folder):
    .venv\\Scripts\\python tools\\model_update_2026_12.py ..\\softer-cdi-comsol\\model\\SofTer.mph ..\\SofTer_update.mph [--verify]
Writes SofTer_update.mph and SofTer_update.java. With --verify it then solves the 1D and
multi-ion defaults and one 2D half-cycle and prints the key results next to the references.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from softer_agent.comsol import SofTerSession, java_message  # noqa: E402

VSTAB_TERM = re.compile(r"\s*[+-]\s*Vstab\s*\*\s*step_int\(\s*0\.1/2\s*\*\s*c(?:Cl|K)\s*/\s*c0\s*\)")
RFILM_OLD = "(1/k_film)*c0/min(min(cCl,cK),cCa) *Rc*a*vol"
RFILM_NEW = "(1/k_film)/min(min(cK/c0_K,cCl/c0_Cl),cCa/c0_Ca)*Rc*a*vol"
CA_FLUX = "P_Ca_mem*(up(cCa)-down(cCa)*exp(zCa*(down(phil)-up(phil))/V_T))"
CA_WEAK = (f"(down(test(cCa))-up(test(cCa)))*({CA_FLUX})"
           f"+zCa*F_const*(down(test(phil))-up(test(phil)))*({CA_FLUX})")
SEP_EXPR = "1/((cumRem_K_sep/c0_K)/((cumRem_Ca_sep+1e-5)/c0_Ca))"


def jstr(v):
    import jpype
    return jpype.JArray(jpype.JString)(list(v))


def jint(v):
    import jpype
    return jpype.JArray(jpype.JInt)(list(v))


def strings(f, name):
    try:
        return [str(x) for x in f.getStringArray(name)]
    except Exception:  # noqa: BLE001
        return [str(x) for row in f.getStringMatrix(name) for x in row]


def nows(x: str) -> str:
    return x.replace(" ", "")


def main(src: str, dst: str, verify: bool) -> int:
    src_p, dst_p = Path(src).resolve(), Path(dst).resolve()
    if src_p == dst_p:
        print("Output must be a different file from the input.")
        return 1
    s = SofTerSession(src_p)
    jm = s.jm
    done: list[str] = []
    try:
        # ---- 1 + 4: double-layer reactions (2D: Nernst fix; 1D/2D: remove Vstab term) ----
        for comp, phys, tags in (("comp1", "tcd", ("per2", "per3")),
                                 ("comp2", "tcd2", ("per2", "per3", "per5", "per6"))):
            pce = jm.component(comp).physics(phys).feature("pce1")
            for tag in tags:
                r = pce.feature(tag)
                where = f"{comp} > {r.label()}"
                for prop in ("Eeq", "Eeq_ref"):
                    try:
                        old = str(r.getString(prop))
                    except Exception:  # noqa: BLE001
                        continue
                    new = VSTAB_TERM.sub("", old)
                    if new != old:
                        r.set(prop, new)
                        done.append(f"{where}: {prop} '{old}' -> '{new}'")
                if comp == "comp1":
                    mode = str(r.getString("Eeq_mat"))
                    if mode == "NernstEquation":
                        done.append(f"(already) {where}: Nernst")
                    elif mode == "userdef":
                        expr = str(r.getString("Eeq"))
                        r.set("Eeq_mat", "NernstEquation")
                        r.set("Eeq_ref", expr)
                        r.set("i0Type", "userdef")
                        for i, sp in enumerate(("cK", "cCl")):
                            r.setIndex("cref", sp, i, 0)
                        done.append(f"{where}: Nernst with cref = cK, cCl (Vi0N fix); Eeq_ref = {expr}")
                    else:
                        raise SystemExit(f"STOP: {where} Eeq_mat = {mode}, expected userdef")

        # ---- 3 + 2: 2D flow: remove rfd1 and Brinkman, add Laminar Flow ----
        comp1 = jm.component("comp1")
        mph_tags = [str(t) for t in comp1.multiphysics().tags()]
        if "rfd1" in mph_tags:
            comp1.multiphysics().remove("rfd1")
            done.append("comp1: removed unused Reacting Flow coupling rfd1")
        else:
            done.append("(already) comp1: no rfd1")
        phys_tags = [str(t) for t in comp1.physics().tags()]
        if "br" in phys_tags:
            br = comp1.physics("br")
            free = [int(x) for x in br.feature("fp1").selection().entities()]
            inl = [int(x) for x in br.feature("inl1").selection().entities()]
            outl = [int(x) for x in br.feature("out1").selection().entities()]
            n_dom = int(comp1.geom("geom1").getNDomains())
            porous = [d for d in range(1, n_dom + 1) if d not in free]
            v0 = str(br.feature("inl1").getString("U0in"))
            if (free, porous, inl, outl, v0) != ([1, 3, 5], [2, 4], [1], [16], "v0"):
                raise SystemExit(f"STOP: unexpected Brinkman setup free={free} porous={porous} "
                                 f"inlet={inl} outlet={outl} U0in={v0}")
            comp1.physics().remove("br")
            done.append("comp1: removed Brinkman Equations (br)")
            jm.param().set("kappa_e", "8.9e-12[m^2]", "electrode hydraulic permeability (2D flow)")
            jm.param().set("mu_w", "1e-3[Pa*s]", "water viscosity (2D flow; creeping flow, no effect on u)")
            spf = comp1.physics().create("spf", "LaminarFlow", "geom1")
            spf.label("Laminar Flow (Darcy drag in electrodes)")
            spf.prop("ShapeProperty").set("order_fluid", "2")
            spf.prop("PhysicalModelProperty").set("StokesFlowProp", "1")
            for group in ("Stabilization", "ConsistentStabilization"):
                for name in ("StreamlineDiffusion", "CrosswindDiffusion"):
                    try:
                        spf.prop(group).set(name, "0")
                    except Exception:  # noqa: BLE001
                        pass
            fp = spf.feature("fp1")
            fp.set("rho_mat", "userdef")
            fp.set("rho", "1000[kg/m^3]")
            fp.set("mu_mat", "userdef")
            fp.set("mu", "mu_w")
            vf = spf.create("vf1", "VolumeForce", 2)
            vf.label("Darcy Drag Electrodes")
            vf.selection().set(jint(porous))
            vf.set("F", jstr(["-mu_w/kappa_e*u", "-mu_w/kappa_e*v", "0"]))
            i1 = spf.create("inl1", "InletBoundary", 1)
            i1.selection().set(jint(inl))
            i1.set("U0in", "v0")
            o1 = spf.create("out1", "OutletBoundary", 1)
            o1.selection().set(jint(outl))
            done.append(f"comp1: Laminar Flow 'spf' (P2+P1, Stokes, no stabilization), Darcy drag "
                        f"-mu_w/kappa_e*u on domains {porous}, inlet {inl} (v0), outlet {outl}")
            # Study activation: spf only in the stationary step of Study 1
            for st_tag in [str(t) for t in jm.study().tags()]:
                st = jm.study(st_tag)
                for step_tag in [str(t) for t in st.feature().tags()]:
                    step = st.feature(step_tag)
                    try:
                        pairs = [str(x) for x in step.getStringArray("activate")]
                    except Exception:  # noqa: BLE001
                        continue
                    want = "on" if (st_tag == "std1" and step_tag == "stat") else "off"
                    d = dict(zip(pairs[0::2], pairs[1::2]))
                    order = pairs[0::2]
                    if "spf" not in d:
                        order.append("spf")
                    d["spf"] = want
                    flat = []
                    for k in order:
                        flat += [k, d[k]]
                    step.set("activate", jstr(flat))
                    try:
                        step.set("activateCoupling", jstr([]))
                    except Exception:  # noqa: BLE001
                        pass
            done.append("studies: spf active only in Study 1 > Stationary")
        else:
            done.append("(already) comp1: no Brinkman interface")
        # Removing Brinkman resets the transport's velocity source to user-defined; point it
        # at the Laminar Flow velocity (same field name u).
        tcd = comp1.physics("tcd")
        for f in ("ice1", "pce1"):
            node = tcd.feature(f)
            if str(node.getString("u_src")) != "root.comp1.u":
                node.set("u_src", "root.comp1.u")
            src_u = str(node.getString("u_src"))
            if src_u != "root.comp1.u":
                raise SystemExit(f"STOP: comp1 tcd {f} u_src = {src_u}, could not set root.comp1.u")
        done.append("comp1: transport velocity u_src = root.comp1.u (Laminar Flow velocity)")

        # ---- 5: multi-ion film resistance ----
        pce3 = jm.component("comp3").physics("tcd3").feature("pce1")
        rf = str(pce3.getString("Rfilm"))
        if nows(rf) == nows(RFILM_NEW):
            done.append("(already) comp3 Rfilm relative")
        elif nows(rf) == nows(RFILM_OLD):
            pce3.set("Rfilm", RFILM_NEW)
            done.append(f"comp3 Rfilm: '{rf}' -> '{RFILM_NEW}'")
        else:
            raise SystemExit(f"STOP: comp3 Rfilm = '{rf}'")

        # ---- 6: Ca transfer across the cathode membrane ----
        tcd3 = jm.component("comp3").physics("tcd3")
        point = [int(x) for x in tcd3.feature("tel2").selection().entities()]
        if point != [3]:
            raise SystemExit(f"STOP: Membrane Cathode on point {point}, expected [3]")
        existing = [t for t in [str(x) for x in tcd3.feature().tags()]
                    if "P_Ca_mem" in str(tcd3.feature(t).getString("weakExpression") if
                                         str(tcd3.feature(t).getType()) == "WeakContribution" else "")]
        jm.param("par13").set("P_Ca_mem", "D_Ca/Lmem", "Ca permeance of the cathode membrane")
        if existing:
            done.append(f"(already) comp3 Ca transfer ({existing[0]})")
        else:
            w = tcd3.create("wkCa", "WeakContribution", 0)
            w.selection().set(jint(point))
            w.set("weakExpression", CA_WEAK)
            w.label("Ca Transfer Membrane Cathode [enable with membrane]")
            w.active(bool(tcd3.feature("tel2").isActive()))
            done.append("comp3: weak contribution 'Ca Transfer Membrane Cathode [enable with membrane]' on point 3, "
                        "P_Ca_mem = D_Ca/Lmem (Membrane group)")

        # ---- 7: sep also at Implicit Threshold Upper ----
        impl1 = jm.component("comp3").physics("ev3").feature("impl1")
        names = strings(impl1, "reInitName")
        values = strings(impl1, "reInitValue")
        if "sep" in names:
            done.append("(already) comp3 impl1 sets sep")
        else:
            impl1.set("reInitName", jstr(names + ["sep"]))
            impl1.set("reInitValue", jstr(values + [SEP_EXPR]))
            done.append("comp3 Implicit Threshold Upper: also sets sep (separation factor)")

        # ---- 8: iCC_0 default ----
        g = jm.param("par12")
        cur = str(g.get("iCC_0"))
        if nows(cur) == nows("C*Vext_0/tSwitch"):
            done.append("(already) iCC_0 = C*Vext_0/tSwitch")
        elif nows(cur) == nows("2*C*Vext_0/tSwitch"):
            g.set("iCC_0", "C*Vext_0/tSwitch", "CC")
            done.append("iCC_0 default: 2*C*Vext_0/tSwitch -> C*Vext_0/tSwitch")
        else:
            raise SystemExit(f"STOP: iCC_0 = '{cur}'")

        # ---- 9: labels of the explicit events ----
        for comp, ev in (("comp2", "ev2"), ("comp3", "ev3")):
            for tag, base in (("expl1", "Explicit Event 1"), ("expl2", "Explicit Event 2")):
                node = jm.component(comp).physics(ev).feature(tag)
                lab = str(node.label())
                new = f"{base} [disable with implicit]"
                if lab == new:
                    done.append(f"(already) {comp} {tag} label")
                elif lab == base:
                    node.label(new)
                    done.append(f"{comp} {tag}: '{base}' -> '{new}'")
                else:
                    raise SystemExit(f"STOP: {comp} {tag} label '{lab}'")

        problems = s.verify("1d") + s.verify("multi_ion")
        if problems:
            raise SystemExit("STOP: label check failed:\n  " + "\n  ".join(problems))
        jm.resetHist()
        print("\nChanges:")
        for line in done:
            print("  " + line)
        s.save_copy(dst_p)
        java = dst_p.with_suffix(".java")
        try:
            s.model.save(str(java), format="Java")
            print(f"\nSaved {dst_p.name} and {java.name}")
        except Exception as exc:  # noqa: BLE001
            print(f"\nSaved {dst_p.name}. Java export failed ({exc}).")
        if verify:
            run_checks(s)
    finally:
        s.close()
    return 0


def run_checks(s: SofTerSession) -> None:
    """Solve the saved defaults (1D, multi-ion) and one 2D half-cycle; print key results."""
    import time
    import numpy as np
    from softer_agent.results import summarize
    print("\nVerification (references: before this update):")
    for comp, ref in (("1d", "SAC 5.149, CE 0.640 (with the old Vstab term)"),
                      ("multi_ion", "SAC 2.156, CE 0.241, Ca/K 2.96")):
        t0 = time.time()
        try:
            s.solve(comp)
            m = summarize(s.results(comp), s.evaluate_parameter("Mw") * 1000.0)
            print(f"  {comp}: SAC {m.get('SAC_mg_per_g', float('nan')):.4g}, CE {m.get('charge_efficiency', float('nan')):.3g}"
                  + (f", Ca/K {m['removed_Ca_to_K_molar_ratio']:.3g}" if "removed_Ca_to_K_molar_ratio" in m else "")
                  + f"  ({time.time() - t0:.0f} s; ref {ref})")
        except Exception as exc:  # noqa: BLE001
            print(f"  {comp}: FAILED: {' | '.join(java_message(exc).splitlines()[:6])}")
    jm = s.jm
    t0 = time.time()
    try:
        jm.param().set("tMax", "7500[s]")
        jm.study("std1").run()
        sol = next(t for t in [str(x) for x in jm.sol().tags()] if t == "sol9") if "sol9" in [str(x) for x in jm.sol().tags()] else None
        ds = jm.result().dataset().create("softer_v2d", "Solution")
        ds.set("solution", sol)
        ds.set("comp", "comp1")
        ds.label("softer v2d")
        rem = np.asarray(s.model.evaluate("comp1.cumRem", "mg/g", dataset="softer v2d")).ravel()
        cout = np.asarray(s.model.evaluate("comp1.c_out", "mM", dataset="softer v2d")).ravel()
        print(f"  2D half-cycle: SAC {rem.max():.4g}, min c_out {cout.min():.4g} mM  ({time.time() - t0:.0f} s; "
              "ref Brinkman 5.142 / 14.34 mM, with the old Vstab term)")
    except Exception as exc:  # noqa: BLE001
        print(f"  2D: FAILED: {' | '.join(java_message(exc).splitlines()[:8])}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        print(__doc__)
        sys.exit(1)
    sys.exit(main(args[0], args[1], "--verify" in sys.argv))
