"""Static description of SofTer.mph: components, switchable nodes and parameters.

Everything here was read from model/SofTer.java (the Java export of SofTer.mph,
COMSOL 6.3). The test suite re-checks every entry against that file, so if the
model is changed in COMSOL, re-export the Java file and run the tests.

A node is addressed by a Java path, a tuple of (method, tag) pairs, e.g.
    (("component", "comp2"), ("physics", "tcd2"), ("feature", "tel1"))
which corresponds to model.component("comp2").physics("tcd2").feature("tel1").
Each node also stores the start of its label in the Model Builder; the runner
checks it before touching the node, so a renumbered model fails loudly instead
of silently switching the wrong thing.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Node:
    path: tuple[tuple[str, str], ...]
    label: str  # expected label prefix (whitespace-trimmed); alternatives separated by " | "
    # True if the node still has COMSOL's default label, which the Java export
    # does not write out (the test then only checks that the node exists).
    default_label: bool = False

    def labels(self) -> list[str]:
        return [x.strip() for x in self.label.split(" | ")]

    def matches(self, actual: str) -> bool:
        return any(actual.strip().startswith(x) for x in self.labels())

    def java(self) -> str:
        """Readable Java-style path, used in plans and error messages."""
        return "model." + ".".join(f'{m}("{t}")' for m, t in self.path)


def _phys(comp: str, *chain: str, label: str, default_label: bool = False) -> Node:
    """Physics node: _phys('comp2', 'tcd2', 'tel1') -> physics feature path."""
    path = [("component", comp), ("physics", chain[0])]
    path += [("feature", t) for t in chain[1:]]
    return Node(tuple(path), label, default_label)


def _probe(comp: str, tag: str, label: str) -> Node:
    return Node((("component", comp), ("probe", tag)), label)


def _var(comp: str, tag: str, label: str) -> Node:
    return Node((("component", comp), ("variable", tag)), label)


# --------------------------------------------------------------------------
# Components that this version supports.
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Component:
    key: str
    comp: str
    study: str
    solution: str  # solver sequence attached to the study in the saved model
    description: str
    species: tuple[str, ...]


COMPONENTS: dict[str, Component] = {
    "2d": Component(
        key="2d", comp="comp1", study="std1", solution="sol9",
        description="Component 1 [use with 2D]: single salt (K+/Cl-), spatially resolved with the water "
                    "flow field (Laminar Flow, Darcy drag in the electrodes); slower (~3 min per run)",
        species=("K", "Cl"),
    ),
    "1d": Component(
        key="1d", comp="comp2", study="std2", solution="sol8",
        description="Component 2 [use with 1D]: single salt (K+/Cl-), fast",
        species=("K", "Cl"),
    ),
    "multi_ion": Component(
        key="multi_ion", comp="comp3", study="std3", solution="sol11",
        description="Component 3 [use with multi-ion]: K+, Ca2+, Cl-",
        species=("K", "Ca", "Cl"),
    ),
}

STUDY_LABELS = {
    "std1": "Study 1 [run with 2D]",
    "std2": "Study 2 [run with 1D]",
    "std3": "Study 3 [run with 1D multi-ion]",
}

# --------------------------------------------------------------------------
# Switchable nodes, per component. Keys are shared between components where
# the role is the same, so the variant rules below can be written once.
# --------------------------------------------------------------------------

NODES: dict[str, dict[str, Node]] = {
    "2d": {
        "cv": _phys("comp1", "Veff", "ge1", label="Constant Voltage (CV)"),
        "cc": _phys("comp1", "Veff", "ge2", label="Constant Current (CC) [optional]"),
        "continuous": _phys("comp1", "ge", "ge1", label="Continuous"),
        "batch": _phys("comp1", "ge", "ge2", label="Batch Flow [optional]"),
        "implicit_upper": _phys("comp1", "ev", "impl1", label="Implicit Threshold Upper [enable with implicit]"),
        "implicit_lower": _phys("comp1", "ev", "impl2", label="Implicit Threshold Lower [enable with implicit]"),
        "indicator_states": _phys("comp1", "ev", "is1", label="Indicator States [enable with implicit]"),
        "explicit_charge": _phys("comp1", "ev", "expl1", default_label=True,
                                 label="Explicit Event 1 | [disable with implicit]"),
        "explicit_discharge": _phys("comp1", "ev", "expl2", default_label=True,
                                    label="Explicit Event 2 | [disable with implicit]"),
        "membrane_anode": _phys("comp1", "tcd", "tel1", label="Membrane Anode [enable with membrane]"),
        "membrane_cathode": _phys("comp1", "tcd", "tel2", label="Membrane Cathode [enable with membrane]"),
        "reactions_carbon": _phys("comp1", "tcd", "reac1", label="Reactions [disable with intercalation]"),
        "reactions_intercalation": _phys("comp1", "tcd", "reac2", label="Reactions [enable with intercalation]"),
        "intercalation_cathode_1": _phys("comp1", "tcd", "pce1", "per6", label="Intercalation Cathode [enable with intercalation]"),
        "particle_diffusion_1": _phys("comp1", "tcd", "weak3", label="Particle Diffusion"),
        "particle_bc_1": _phys("comp1", "tcd", "weak4", label="Particle Boundary Condition"),
        "intercalation_variables": _var("comp1", "var7", "Intercalation Variables [enable with intercalation]"),
        "soc_probe": _probe("comp1", "dom2", "State of Charge [enable with intercalation]"),
    },
    "1d": {
        # charging mode
        "cv": _phys("comp2", "ge3", "ge1", label="Constant Voltage (CV)"),
        "cc": _phys("comp2", "ge3", "ge2", label="Constant Current (CC) [optional]"),
        # flow mode
        "continuous": _phys("comp2", "ge4", "ge1", label="Continuous"),
        "batch": _phys("comp2", "ge4", "ge2", label="Batch Flow [optional]"),
        # voltage-threshold switching
        "implicit_upper": _phys("comp2", "ev2", "impl1", label="Implicit Threshold Upper [enable with implicit]"),
        "implicit_lower": _phys("comp2", "ev2", "impl2", label="Implicit Threshold Lower [enable with implicit]"),
        "indicator_states": _phys("comp2", "ev2", "is1", label="Indicator States [enable with implicit]"),
        # Time-based switching (charge at t = 0, tPer, ...; discharge at tSwitch, tSwitch + tPer, ...).
        # Must be off when the implicit (voltage) events are on. Default labels for now;
        # a future model release may tag them "[disable with implicit]".
        "explicit_charge": _phys("comp2", "ev2", "expl1", default_label=True,
                                 label="Explicit Event 1 | [disable with implicit]"),
        "explicit_discharge": _phys("comp2", "ev2", "expl2", default_label=True,
                                    label="Explicit Event 2 | [disable with implicit]"),
        # membranes
        "membrane_anode": _phys("comp2", "tcd2", "tel1", label="Membrane Anode [enable with membrane]"),
        "membrane_cathode": _phys("comp2", "tcd2", "tel2", label="Membrane Cathode [enable with membrane]"),
        # intercalation
        "reactions_carbon": _phys("comp2", "tcd2", "reac2", label="Reactions 2 [disable with intercalation]"),
        "reactions_intercalation": _phys("comp2", "tcd2", "reac3", label="Reactions 3 [enable with intercalation]"),
        "intercalation_cathode_1": _phys("comp2", "tcd2", "pce1", "per4", label="Intercalation Cathode [enable with intercalation]"),
        "particle_diffusion_1": _phys("comp2", "tcd2", "weak2", label="Particle Diffusion"),
        "particle_bc_1": _phys("comp2", "tcd2", "weak1", label="Particle Boundary Condition"),
        "intercalation_variables": _var("comp2", "var10", "Variables intercalation [enable with intercalation]"),
        "soc_probe": _probe("comp2", "dom12", "State of charge [enable with intercalation]"),
        # flow-electrode CDI
        "fcdi_adsorption": _phys("comp2", "dode2", "dode2", label="Adsorption 2 [enable with FCDI]"),
        "fcdi_donnan": _phys("comp2", "dode4", "dode2", label="Donnan 2 [enable with FCDI]"),
        # flow-by vs flow-through
        "flow_by": _phys("comp2", "tcd2", "reac1", label="Flow [disable with ft-CDI]"),
        "ft_inflow": _phys("comp2", "tcd2", "in1", label="Inflow [enable with ft-CDI]"),
        "ft_outflow": _phys("comp2", "tcd2", "out1", label="Outflow [enable with ft-CDI]"),
        "effluent_flow_by": _probe("comp2", "dom3", "effluent_concentration [disable with ft-CDI]"),
        "effluent_ft": _probe("comp2", "point4", "effluent_ft-CDI [enable with ft-CDI]"),
    },
    "multi_ion": {
        "cv": _phys("comp3", "ge6", "ge1", label="Constant Voltage (CV)"),
        "cc": _phys("comp3", "ge6", "ge2", label="Constant Current (CC) [optional]"),
        "continuous": _phys("comp3", "ge7", "ge1", label="Continuous"),
        "batch": _phys("comp3", "ge7", "ge2", label="Batch Flow [optional]"),
        "implicit_upper": _phys("comp3", "ev3", "impl1", label="Implicit Threshold Upper [enable with implicit]"),
        "implicit_lower": _phys("comp3", "ev3", "impl2", label="Implicit Threshold Lower [enable with implicit]"),
        "indicator_states": _phys("comp3", "ev3", "is1", label="Indicator States [enable with implicit]"),
        # Time-based switching (charge at t = 0, tPer, ...; discharge at tSwitch, tSwitch + tPer, ...).
        # Must be off when the implicit (voltage) events are on. Default labels for now;
        # a future model release may tag them "[disable with implicit]".
        "explicit_charge": _phys("comp3", "ev3", "expl1", default_label=True,
                                 label="Explicit Event 1 | [disable with implicit]"),
        "explicit_discharge": _phys("comp3", "ev3", "expl2", default_label=True,
                                    label="Explicit Event 2 | [disable with implicit]"),
        "membrane_anode": _phys("comp3", "tcd3", "tel1", label="Membrane Anode [enable with membrane]"),
        "membrane_cathode": _phys("comp3", "tcd3", "tel2", label="Membrane Cathode [enable with membrane]"),
        "membrane_ca_transfer": _phys("comp3", "tcd3", "wkCa",
                                      label="Ca Transfer Membrane Cathode [enable with membrane]"),
        "reactions_carbon": _phys("comp3", "tcd3", "reac2", label="Reactions 2 [disable with intercalation]"),
        "reactions_intercalation": _phys("comp3", "tcd3", "reac3", label="Reactions 3 [enable with intercalation]"),
        "intercalation_cathode_1": _phys("comp3", "tcd3", "pce1", "per4", label="Intercalation Cathode 1 [enable with intercalation]"),
        "intercalation_cathode_2": _phys("comp3", "tcd3", "pce1", "per5", label="Intercalation Cathode 2 [enable with intercalation]"),
        "particle_diffusion_1": _phys("comp3", "tcd3", "weak3", label="Particle Diffusion 1"),
        "particle_diffusion_2": _phys("comp3", "tcd3", "weak4", label="Particle Diffusion 2"),
        "particle_bc_1": _phys("comp3", "tcd3", "weak1", label="Particle Boundary Condition 1"),
        "particle_bc_2": _phys("comp3", "tcd3", "weak2", label="Particle Boundary Condition 2"),
        # var11 is active in the saved default; we only ever switch it on.
        "intercalation_variables": _var("comp3", "var11", "Variables intercalation [enable with intercalation]"),
        "soc_probe": _probe("comp3", "dom13", "State of Charge [enable with intercalation]"),
        "soc_probe_K": _probe("comp3", "dom14", "State of Charge K [enable with intercalation]"),
        "soc_probe_Ca": _probe("comp3", "dom15", "State of Charge Ca [enable with intercalation]"),
        "fcdi_adsorption": _phys("comp3", "dode5", "dode2", label="Adsorption 2 [enable with FCDI]"),
        "fcdi_donnan": _phys("comp3", "dode6", "dode2", label="Donnan 2 [enable with FCDI]"),
        # NB: in the multi-ion component the flow node is labelled just "Flow"
        # (no ft-CDI tag) and the flow-by effluent probes carry no tag either.
        "flow_by": _phys("comp3", "tcd3", "reac1", label="Flow"),
        "ft_inflow": _phys("comp3", "tcd3", "in1", label="Inflow [enable with ft-CDI]"),
        "ft_outflow": _phys("comp3", "tcd3", "out1", label="Outflow [enable with ft-CDI]"),
        "effluent_flow_by_K": _probe("comp3", "dom7", "effluent_K"),
        "effluent_flow_by_Ca": _probe("comp3", "dom8", "effluent_Ca"),
        "effluent_flow_by_Cl": _probe("comp3", "dom5", "effluent_Cl"),
        "effluent_ft_K": _probe("comp3", "point1", "effluent_K_ft"),
        "effluent_ft_Ca": _probe("comp3", "point2", "effluent_Ca_ft"),
        "effluent_ft_Cl": _probe("comp3", "point3", "effluent_Cl_ft"),
    },
}

# --------------------------------------------------------------------------
# Outputs evaluated after a run (global expressions, per component).
# column name -> (expression, unit or None)
# --------------------------------------------------------------------------

OUTPUTS: dict[str, dict[str, tuple[str, str | None]]] = {
    "2d": {
        "c_out_mM": ("comp1.c_out", "mM"),
        "current_mA": ("comp1.current", "mA"),
        "voltage_V": ("comp1.Vtot", None),
        "cum_removal_mg_per_g": ("comp1.cumRem", "mg/g"),
        "cum_charge_C_per_g": ("comp1.cumCh", "C/g"),
    },
    "1d": {
        "c_out_mM": ("comp2.c_out", "mM"),
        "current_mA": ("comp2.current", "mA"),
        "voltage_V": ("comp2.Vtot", None),
        "cum_removal_mg_per_g": ("comp2.cumRem", "mg/g"),
        "cum_charge_C_per_g": ("comp2.cumCh", "C/g"),
    },
    "multi_ion": {
        "c_out_K_mM": ("comp3.c_out_K", "mM"),
        "c_out_Ca_mM": ("comp3.c_out_Ca", "mM"),
        "c_out_Cl_mM": ("comp3.c_out_Cl", "mM"),
        "current_mA": ("comp3.current", "mA"),
        "voltage_V": ("comp3.Vtot", None),
        "cum_removal_K_mg_per_g": ("comp3.cumRem_K", "mg/g"),
        "cum_removal_Ca_mg_per_g": ("comp3.cumRem_Ca", "mg/g"),
        "cum_removal_Cl_mg_per_g": ("comp3.cumRem_Cl", "mg/g"),
        "cum_charge_C_per_g": ("comp3.cumCh", "C/g"),
        "separation_factor": ("comp3.sep", None),
    },
}

SOC_OUTPUTS: dict[str, dict[str, tuple[str, str | None]]] = {
    "2d": {"soc": ("comp1.soc_probe", None)},
    "1d": {"soc": ("comp2.soc_probe", None)},
    "multi_ion": {
        "soc_K": ("comp3.soc_probe_K", None),
        "soc_Ca": ("comp3.soc_probe_Ca", None),
    },
}

# --------------------------------------------------------------------------
# Parameters: name -> (group tag, group label, default, description)
# Group tag "default" is the unnamed "Structure" group (model.param()).
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Parameter:
    name: str
    group: str
    group_label: str
    default: str
    description: str = ""


def _group(tag: str, label: str, rows: list[tuple[str, str, str]]) -> dict[str, Parameter]:
    return {n: Parameter(n, tag, label, d, desc) for n, d, desc in rows}


PARAMETERS: dict[str, Parameter] = {
    **_group("default", "Structure", [
        ("L", "100 [mm]", "Electrode/cell length"),
        ("W", "20[mm]", "Cell width"),
        ("te", "0.65[mm]", "Electrode thickness"),
        ("ts", "0.8[mm]", "Spacer thickness"),
        ("Lp", "L/10", "Inlet/outlet spacer sections (2D only)"),
        ("kappa_e", "8.9e-12[m^2]", "Electrode hydraulic permeability (2D flow)"),
        ("mu_w", "1e-3[Pa*s]", "Water viscosity (2D flow)"),
    ]),
    **_group("par2", "Fitting", [
        ("C", "20.01 [F/g]*mass", "Capacitance (fit to data)"),
        ("Rc", "30[ohm]", "Circuit resistance (fit to data)"),
        ("mu_att_K", "1.5", "Micropore attraction; mu_att_Cl = mu_att_K (fit to data)"),
    ]),
    **_group("par4", "Operation", [
        ("Vext_0", "0.6[V]", "Charging voltage"),
        ("c0", "20 [mM]", "Inlet concentration"),
        ("volFlow", "0.42e-3[L/min]", "Water flow rate"),
        ("tMax", "(tPer -2[s])", "End time"),
        ("tSwitch", "7500[s]", "Half-cycle length"),
        ("tPer", "2*tSwitch", "Cycle length"),
    ]),
    **_group("par5", "Material and Solution", [
        ("sigma_ACC", "106 [S/m]", "Electrode conductivity (Rc is main resistance)"),
        ("mass", "1.42[g]", "Electrode mass (normalization only)"),
        ("Mw", "74.55 [g/mol]", "Salt molar mass (normalization only)"),
        ("ptot", "0.7", "Total porosity"),
        ("pm", "0.3", "Micropore porosity"),
        ("zK", "1", "Charge of K"),
        ("zCl", "-1", "Charge of Cl"),
        ("D_K", "1.89e-9 [m^2/s]", "Diffusivity of K"),
        ("D_Cl", "1.98e-9[m^2/s]", "Diffusivity of Cl"),
    ]),
    **_group("par3", "Internal", [
        ("Cdl", "2*C/vol", ""),
        ("vol", "te*W*L", ""),
        ("tSmooth", "2[s]", ""),
        ("a", "1e6[1/m]", "Dummy"),
        ("v0", "volFlow/W/ts", ""),
        ("pM", "ptot-pm", ""),
        ("V_T", "25.69 [mV]", ""),
        ("emK", "exp(mu_att_K)*pm", ""),
        ("emCl", "emK", ""),
        ("mu_att_Cl", "log(emCl/pm)", ""),
        ("tStart", "-10000[s]  *(abs(Vpre_anode-Vpre_cathode)>0)*0 -1000[s]*0",
         "Start time; the -1000[s] helps stabilize intercalation simulations"),
    ]),
    **_group("par8", "Numerical Control", [
        ("k_balance", "0.5 [1/s]", ""),
        ("R_k2", "Rc/100", ""),
        ("k_film", "50", ""),
        ("Vstab", "Vext_0", ""),
    ]),
    **_group("par9", "Multi-ion", [
        ("mu_att_Ca", "2", "Micropore attraction of Ca (selectivity)"),
        ("zCa", "2", "Charge of Ca"),
        ("D_Ca", "0.79e-9[m^2/s]", "Diffusivity of Ca"),
        ("c0_Ca", "c0", "Inlet Ca concentration"),
        ("Dads_Ca", "Dads", "Intercalation"),
        ("E_Ca", "0 [V]", "Intercalation"),
        ("Eref_Ca", "425[mV]-555[mV]", "Intercalation"),
        ("g_Ca", "90[mV]", "Intercalation"),
        ("gavg", "(g_Ca+g)/2", "Intercalation"),
    ]),
    **_group("par10", "Pre-charge", [
        ("Vpre_cathode", "0[V]", "Pre-charge"),
        ("Vpre_anode", "0[V]", "Pre-charge"),
    ]),
    **_group("par11", "Intercalation", [
        ("Dads", "1e-15[cm^2/s]", "Solid diffusivity"),
        ("cads_init", "cads_max*0.05", "Initial intercalated concentration"),
        ("cads_max", "0.5*C*1[V]/F_const/vol/Lads*1[m]", "Maximum intercalated concentration"),
        ("cref", "cads_init", "Reference concentration"),
        ("Lads", "100[nm]", "Particle size"),
        ("Eref", "555 [mV]*0", "Reference potential"),
        ("g", "150[mV]", "Interaction parameter"),
        ("Rint", "0.2[ohm]", "Intercalation resistance"),
    ]),
    **_group("par12", "Constant Current (CC)", [
        ("iCC_0", "C*Vext_0/tSwitch", "Charging current"),
        ("isCCdisch", "1", "1 = discharge at constant current, 0 = discharge at 0 V"),
        ("Vupper", "Vext_0", "Upper voltage for implicit event"),
        ("Vlower", "-0[V]", "Lower voltage for implicit event"),
    ]),
    **_group("par13", "Membrane", [("Lmem", "1 [um]", "Membrane thickness"),
                                   ("P_Ca_mem", "D_Ca/Lmem", "Ca permeance of the cathode membrane (multi-ion)")]),
    **_group("par14", "Batch flow", [("batchVol", "20e-3[L]", "Batch reservoir volume")]),
    **_group("par15", "FCDI", [("volFlow_fcdi", "volFlow/100*0", "Electrode slurry flow rate")]),
    **_group("par16", "Flow through", [("isFlowThrough", "0", "1 = flow-through velocity on")]),
}

# Groups a user normally should not edit; validation warns instead of failing.
CAUTION_GROUPS = {"Internal", "Numerical Control"}
