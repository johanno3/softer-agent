"""Apply the intended GitHub-release changes to the original SofTer model.

The 2026 GitHub upload ("SofTer demo") turned out to have lost settings in the
1D component (Double Layer Reaction Anode domains, Nernst equilibrium
potentials, spacer flow-through velocity). We therefore start again from the
original model and carry over only the intended changes:

  1. Multi-ion FCDI Donnan fix (Component 3 > Local Donnan > Donnan 2):
     the Ca macropore term moved inside the subtraction, as in Donnan 1.
  2. Label typos "Continous" -> "Continuous" and the tag "[enable with fcdi]"
     -> "[enable with FCDI]".
  3. Component 2 saved with constant voltage (CV) on and CC off, so the
     default matches the README.
  4. Equilibrium potential of the double-layer reactions (Components 2 and 3):
     the intended physics is the user-defined potential balance
     Eeq = pd + pm + Vpre (+ stabilization); the ln(c) dependence is already in
     the Donnan potential. COMSOL 6.3 fails with "Undefined variable ...Vi0N"
     when the electroneutrality species takes part in a user-defined reaction,
     so we use the Nernst option with cref = the species' own concentration:
     the term ln(c/cref) is then zero and the potential equals Eeq_ref.
     (The original 1D component used cref = c0, which double-counted ln(c/c0).)
  5. Component 2: Double Layer Reaction Anode back on the anode only
     (domains 1, 2), as designed; the extra cathode domain in the original was
     a workaround for the same error.
  6. Component 3 intercalation: stoichiometric coefficients -1/zK and -1/zCa,
     so the Cl coefficient computed from electroneutrality is zero (with n = 1
     and nu_Ca = -1 the Ca reaction also consumed one Cl).

Steps that are already present in the input (e.g. SofTer_fix.mph, where
Johan applied 4-6 by hand) are reported as "(already)" and left unchanged.

Every change first checks that the model holds the expected old value and
stops otherwise. The input file is never modified.

Usage (from the softer-agent folder):
    .venv\\Scripts\\python tools\\port_release_fixes.py ..\\SofTer_fix.mph ..\\SofTer_release.mph
Writes SofTer_release.mph and SofTer_release.java.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from softer_agent.comsol import SofTerSession  # noqa: E402

# Expected potential expressions, per (component, physics, reaction).
EEQ = {
    ("comp2", "tcd2", "per2"): "pd + pm + Vpre_anode + Vstab*step_int(0.1/2*cCl/c0)",
    ("comp2", "tcd2", "per3"): "pd + pm + Vpre_cathode - Vstab*step_int(0.1/2*cK/c0)",
    ("comp3", "tcd3", "per2"): "pd + pm + Vpre_anode",
    ("comp3", "tcd3", "per3"): "pd + pm + Vpre_cathode",
}
SPECIES = {"comp2": ["cK", "cCl"], "comp3": ["cK", "cCl", "cCa"]}

DONNAN_OLD = ("((zK*cads_K+zCl*cads_Cl+zCa*cads_Ca) - (zK*cK*emK*exp(-zK*pd/V_T)+zCl*cCl*emCl*exp(-zCl*pd/V_T))"
              "+zCa*cCa*emCa*exp(-zCa*pd/V_T)) *1[V/s/mM]")
DONNAN_NEW = ("((zK*cads_K+zCl*cads_Cl+zCa*cads_Ca) - (zK*cK*emK*exp(-zK*pd/V_T)+zCl*cCl*emCl*exp(-zCl*pd/V_T)"
              "+zCa*cCa*emCa*exp(-zCa*pd/V_T))) *1[V/s/mM]")


def main(src: str, dst: str) -> int:
    src_p, dst_p = Path(src).resolve(), Path(dst).resolve()
    if src_p == dst_p:
        print("Output must be a different file from the input.")
        return 1
    s = SofTerSession(src_p)
    jm = s.jm
    done: list[str] = []

    def relabel(node, old: str, new: str, where: str) -> None:
        cur = str(node.label())
        if cur == new:
            done.append(f"(already) {where}: '{new}'")
            return
        if cur != old:
            raise SystemExit(f"STOP: {where} has label '{cur}', expected '{old}'.")
        node.label(new)
        done.append(f"{where}: '{old}' -> '{new}'")

    try:
        # 1. Donnan fix
        d2 = jm.component("comp3").physics("dode6").feature("dode2")
        f = [[str(x) for x in row] for row in d2.getStringMatrix("f")]
        cur = f[0][0]
        if cur.replace(" ", "") == DONNAN_NEW.replace(" ", ""):
            done.append("(already) Donnan 2 (multi-ion) is fixed")
        elif cur.replace(" ", "") == DONNAN_OLD.replace(" ", ""):
            d2.setIndex("f", DONNAN_NEW, 0, 0)
            done.append("Donnan 2 (multi-ion FCDI): Ca term moved inside the subtraction")
        else:
            raise SystemExit(f"STOP: unexpected Donnan 2 expression:\n  {cur}")

        # 2. Labels
        ge = jm.component("comp1").physics("ge")
        relabel(ge.feature("ge1"), "Continous Flow", "Continuous Flow", "Component 1 > Continous Flow")
        desc = str(ge.feature("ge2").getString("description"))
        if "Continous" in desc:
            ge.feature("ge2").set("description", desc.replace("Continous", "Continuous"))
            done.append("Component 1 > batch-flow description: typo fixed")
        relabel(jm.component("comp3").physics("ge7").feature("ge1"), "Continous", "Continuous",
                "Component 3 > Continous")
        relabel(jm.component("comp1").mesh("mesh1").feature("ref1"), "Refine 1 [enable with fcdi]",
                "Refine 1 [enable with FCDI]", "Component 1 > Mesh > Refine 1")

        # 3. Component 2 default: CV on, CC off (global equations, no selections)
        cv = jm.component("comp2").physics("ge3").feature("ge1")
        cc = jm.component("comp2").physics("ge3").feature("ge2")
        if not cv.isActive() or cc.isActive():
            cv.active(True)
            cc.active(False)
            done.append("Component 2 > Charging Mode: CV enabled, CC disabled")
        else:
            done.append("(already) Component 2 charging mode is CV")

        # 4. Equilibrium potentials: Nernst option with cref = c (ln term = 0)
        def matrix(feat, name):
            try:
                return [[str(x) for x in row] for row in feat.getStringMatrix(name)]
            except Exception:  # noqa: BLE001
                return []

        for (comp, phys, tag), expr in EEQ.items():
            r = jm.component(comp).physics(phys).feature("pce1").feature(tag)
            where = f"{comp} > {r.label()}"
            mode = str(r.getString("Eeq_mat"))
            cur = str(r.getString("Eeq_ref") if mode == "NernstEquation" else r.getString("Eeq"))
            if cur.replace(" ", "") != expr.replace(" ", ""):
                raise SystemExit(f"STOP: {where} has potential '{cur}' ({mode}), expected '{expr}'.")
            cref = [row[0] for row in matrix(r, "cref")]
            if mode == "NernstEquation" and cref == SPECIES[comp] and str(r.getString("i0Type")) == "userdef":
                done.append(f"(already) {where}: Nernst with cref = {', '.join(SPECIES[comp])}")
                continue
            r.set("Eeq_mat", "NernstEquation")
            r.set("Eeq_ref", expr)
            r.set("Eeq", expr)  # keeps the user-defined field consistent if someone switches back
            r.set("i0Type", "userdef")  # keep the exchange current density i0 as before
            for i, sp in enumerate(SPECIES[comp]):
                r.setIndex("cref", sp, i, 0)
            done.append(f"{where}: Nernst with cref = {', '.join(SPECIES[comp])} "
                        f"(was {mode}, cref {cref}); Eeq_ref = {expr}")

        # 5. Component 2 anode reaction on the anode only
        import jpype
        per2 = jm.component("comp2").physics("tcd2").feature("pce1").feature("per2")
        before = [int(x) for x in per2.selection().entities()]
        if set(before) <= {1, 2} and 1 in before:
            done.append(f"(already) comp2 > Double Layer Reaction Anode: domains {before}")
        else:
            per2.selection().set(jpype.JArray(jpype.JInt)([1, 2]))
            after = [int(x) for x in per2.selection().entities()]
            done.append(f"comp2 > Double Layer Reaction Anode: domains {before} -> {after}")

        # 6. Multi-ion intercalation: nu_i = -1/z_i, so that with n = 1 the
        #    electroneutrality species (Cl) gets nu = 0 and each reaction only
        #    involves its own cation.
        for tag, row, ion in (("per4", 0, "K"), ("per5", 2, "Ca")):
            r = jm.component("comp3").physics("tcd3").feature("pce1").feature(tag)
            want = f"-1/z{ion}"
            cur = matrix(r, "Vi0")[row][0].replace(" ", "")
            if cur == want:
                done.append(f"(already) comp3 > {r.label().strip()}: nu_{ion} = {want}")
            elif cur in ("-1", "-1.0"):
                r.setIndex("Vi0", want, row, 0)
                done.append(f"comp3 > {r.label().strip()}: nu_{ion} -1 -> {want}")
            else:
                raise SystemExit(f"STOP: comp3 {tag} has nu_{ion} = '{cur}', expected -1 or {want}.")

        # Sanity check: every node the tool switches is present with the right label.
        problems = s.verify("1d") + s.verify("multi_ion")
        if problems:
            raise SystemExit("STOP: label check failed after porting:\n  " + "\n  ".join(problems))

        # Compact the history so the saved file and its Java export show only the final state.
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
            print(f"\nSaved {dst_p.name}. Java export failed ({exc}); use File > Save As > Java in COMSOL.")
    finally:
        s.close()
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    sys.exit(main(sys.argv[1], sys.argv[2]))
