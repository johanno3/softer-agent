"""Simulation configs: loading, validation and turning a config into a plan.

A config describes *what* to simulate (variant + parameters + optional sweep).
A plan is the exact list of node switches and parameter values that the runner
applies to SofTer.mph. Building the plan needs no COMSOL, so configs can be
checked (by a person or an AI agent) before anything is solved.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .catalog import CAUTION_GROUPS, COMPONENTS, NODES, PARAMETERS

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]


CHOICES = {
    "charging": ("CV", "CC"),
    "flow": ("continuous", "batch"),
    "switching": ("time", "voltage"),
}
FLAGS = ("membrane", "intercalation", "fcdi", "flow_through")


class ConfigError(ValueError):
    """Raised when a config has errors; .errors holds the individual messages."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("Invalid config:\n  - " + "\n  - ".join(errors))


@dataclass
class Variant:
    charging: str = "CV"
    flow: str = "continuous"
    switching: str = "time"
    membrane: bool = False
    intercalation: bool = False
    fcdi: bool = False
    flow_through: bool = False

    def describe(self) -> str:
        parts = ["flow-through" if self.flow_through else "flow-by"]
        if self.membrane:
            parts.append("MCDI")
        if self.fcdi:
            parts.append("FCDI")
        parts.append("intercalation" if self.intercalation else "carbon (EDL)")
        parts.append(f"{self.charging} charging")
        parts.append(f"{self.flow} flow")
        parts.append("voltage-threshold switching" if self.switching == "voltage" else "time switching")
        return ", ".join(parts)


@dataclass
class Sweep:
    parameter: str
    values: list[str]


@dataclass
class SimulationConfig:
    name: str
    component: str = "1d"
    variant: Variant = field(default_factory=Variant)
    parameters: dict[str, str] = field(default_factory=dict)
    sweep: Sweep | None = None
    output_folder: str | None = None
    save_model: bool = False
    description: str = ""


@dataclass
class Plan:
    config: SimulationConfig
    switches: list[tuple[str, Any, bool]]  # (key, Node, active)
    parameters: dict[str, str]            # applied before every run
    runs: list[tuple[str, dict[str, str]]]  # (run label, extra parameters)
    warnings: list[str]
    stability: list[tuple[str, list[dict]]] = field(default_factory=list)  # (run label, checks)
    hold: dict[str, float | None] = field(default_factory=dict)  # run label -> hold time [s] after a switch

    def checks_for(self, label: str) -> list[dict]:
        return next((c for lab, c in self.stability if lab == label), [])

    def worst_level(self) -> str:
        order = {"ok": 0, "info": 0, "warning": 1, "critical": 2}
        lv = [c["level"] for _, checks in self.stability for c in checks]
        return max(lv, key=lambda x: order.get(x, 0)) if lv else "ok"

    def summary(self) -> str:
        c = self.config
        comp = COMPONENTS[c.component]
        lines = [
            f"Simulation: {c.name}",
            f"Component:  {comp.description}",
            f"Variant:    {c.variant.describe()}",
            "",
            "Node switches:",
        ]
        for key, node, active in self.switches:
            lines.append(f"  {'ON ' if active else 'off'}  {node.labels()[0]:<55} ({key})")
        lines.append("")
        lines.append("Parameters set:" if self.parameters else "Parameters: model defaults")
        for k, v in self.parameters.items():
            p = PARAMETERS[k]
            lines.append(f"  {k} = {v}    (default {p.default}; {p.group_label})")
        if len(self.runs) > 1:
            lines.append("")
            lines.append(f"Sweep: {len(self.runs)} runs over {c.sweep.parameter}: "
                         + ", ".join(v for _, d in self.runs for v in d.values()))
        if self.stability:
            lines.append("")
            worst = self.worst_level()
            head = {"ok": "OK", "info": "OK", "warning": "WARNING", "critical": "LIKELY TO STALL"}[worst]
            lines.append(f"Stability check: {head}")
            single = len(self.stability) == 1
            for label, checks in self.stability:
                for c in checks:
                    if not single and c["level"] in ("ok", "info"):
                        continue
                    tag = {"ok": "ok      ", "info": "info    ", "warning": "WARNING ", "critical": "CRITICAL"}[c["level"]]
                    prefix = "" if single else f"[{label}] "
                    lines.append(f"  {tag} {prefix}{c['check']}: {c['message']}")
            if not single and all(c["level"] in ("ok", "info") for _, cs in self.stability for c in cs):
                lines.append("  ok for all sweep values")
        holds = sorted({h for h in self.hold.values() if h})
        if holds:
            lines.append("")
            lines.append(f"Switching guard: after each voltage switch the next switch is held back for "
                         f"{'/'.join(f'{h:g}' for h in holds)} s and the run is stopped if the voltage "
                         "is still outside the window after that (added in memory; runs beyond the limiting "
                         "current end within about a minute instead of stalling).")
        if self.warnings:
            lines.append("")
            lines.append("Warnings:")
            lines.extend(f"  ! {w}" for w in self.warnings)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _as_expr(value: Any) -> str:
    """COMSOL expressions are strings; allow plain numbers in the config."""
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value).strip()


def config_from_dict(data: dict[str, Any], default_name: str = "simulation") -> SimulationConfig:
    errors: list[str] = []
    known_top = {"name", "description", "component", "variant", "parameters", "sweep", "output"}
    for key in data:
        if key not in known_top:
            errors.append(f"Unknown section or key '{key}'. Allowed: {', '.join(sorted(known_top))}.")

    v = data.get("variant", {}) or {}
    variant = Variant()
    for key, value in v.items():
        if key in CHOICES:
            options = CHOICES[key]
            match = next((o for o in options if str(value).lower() == o.lower()), None)
            if match is None:
                errors.append(f"variant.{key} = '{value}' is not allowed; choose one of {options}.")
            else:
                setattr(variant, key, match)
        elif key in FLAGS:
            if not isinstance(value, bool):
                errors.append(f"variant.{key} must be true or false, got {value!r}.")
            else:
                setattr(variant, key, value)
        else:
            errors.append(f"Unknown variant option '{key}'. Allowed: "
                          f"{', '.join(list(CHOICES) + list(FLAGS))}.")

    params = {k: _as_expr(val) for k, val in (data.get("parameters") or {}).items()}

    sweep = None
    if "sweep" in data:
        s = data["sweep"] or {}
        if "parameter" not in s or "values" not in s:
            errors.append("[sweep] needs both 'parameter' and 'values'.")
        elif not isinstance(s["values"], list) or not s["values"]:
            errors.append("sweep.values must be a non-empty list.")
        else:
            sweep = Sweep(str(s["parameter"]), [_as_expr(x) for x in s["values"]])

    out = data.get("output", {}) or {}
    if errors:
        raise ConfigError(errors)
    return SimulationConfig(
        name=str(data.get("name", default_name)),
        description=str(data.get("description", "")),
        component=str(data.get("component", "1d")),
        variant=variant,
        parameters=params,
        sweep=sweep,
        output_folder=out.get("folder"),
        save_model=bool(out.get("save_model", False)),
    )


def load_config(path: str | Path) -> SimulationConfig:
    path = Path(path)
    if path.suffix.lower() == ".json":
        import json
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open("rb") as f:
            data = tomllib.load(f)
    return config_from_dict(data, default_name=path.stem)


# ---------------------------------------------------------------------------
# Validation + plan
# ---------------------------------------------------------------------------

def _unknown_param(name: str) -> str:
    close = difflib.get_close_matches(name, PARAMETERS.keys(), n=3)
    hint = f" Did you mean {', '.join(close)}?" if close else ""
    return f"Unknown parameter '{name}'.{hint}"


def _looks_zero(expr: str) -> bool:
    e = expr.replace(" ", "")
    return e in {"0", "0.0"} or e.endswith("*0") or e.startswith("0[")


def build_plan(cfg: SimulationConfig) -> Plan:
    errors: list[str] = []
    warnings: list[str] = []

    if cfg.component not in COMPONENTS:
        msg = f"component = '{cfg.component}' is not supported; choose one of {tuple(COMPONENTS)}."
        if cfg.component.lower() in {"2d", "comp1"}:
            msg += " The 2D component is not supported yet in this version."
        raise ConfigError([msg])

    v = cfg.variant
    params = dict(cfg.parameters)

    for name in params:
        if name not in PARAMETERS:
            errors.append(_unknown_param(name))
        elif name == "Vstab" and _looks_zero(params[name]):
            warnings.append("Vstab = 0 switches off the stabilization: concentrations below ~5% of c0 become "
                            "resolvable, but runs near ion starvation may be slow or stall.")
        elif PARAMETERS[name].group_label in CAUTION_GROUPS:
            warnings.append(f"'{name}' is in the {PARAMETERS[name].group_label} group; "
                            "change it only if you know why.")

    if cfg.sweep:
        if cfg.sweep.parameter not in PARAMETERS:
            errors.append("sweep: " + _unknown_param(cfg.sweep.parameter))
        if cfg.sweep.parameter in params:
            warnings.append(f"'{cfg.sweep.parameter}' is both set and swept; the sweep values win.")

    # --- variant rules ---------------------------------------------------
    if v.flow_through:
        if params.get("isFlowThrough", "1") not in {"1", "1.0"}:
            errors.append("flow_through = true needs isFlowThrough = 1 (it is set automatically; remove it).")
        params["isFlowThrough"] = "1"
    elif params.get("isFlowThrough", "0") not in {"0", "0.0"}:
        errors.append("isFlowThrough is set but variant.flow_through is false; set flow_through = true instead.")

    if v.fcdi:
        fl = params.get("volFlow_fcdi", PARAMETERS["volFlow_fcdi"].default)
        if _looks_zero(fl):
            errors.append("FCDI needs a non-zero slurry flow: set parameters.volFlow_fcdi "
                          "(e.g. \"volFlow/100\"). The model default evaluates to zero.")

    if v.switching == "voltage" and v.charging == "CV":
        warnings.append("Voltage-threshold switching with CV charging: the cell voltage is fixed, "
                        "so the thresholds may trigger immediately or never. It is normally used with CC.")
    if v.switching == "voltage" and "tMax" not in params and not (cfg.sweep and cfg.sweep.parameter == "tMax"):
        warnings.append("Voltage switching: the time-based switching is turned off, so the run length is "
                        "set by tMax (default 2*tSwitch - 2 s, about 4.2 h). Set tMax to choose the duration.")
    if v.charging == "CC" and "Vext_0" in params:
        warnings.append("Vext_0 is set although charging is CC. In CC mode the switching voltages are Vupper/"
                        "Vlower; Vext_0 only enters through defaults and the stabilization Vstab = Vext_0, so "
                        "changing it alters the numerical stabilization. Remove it unless intended.")
    if v.charging == "CC" and "iCC_0" not in params and not (cfg.sweep and cfg.sweep.parameter == "iCC_0"):
        warnings.append("CC charging with the default current iCC_0 = 2*C*Vext_0/tSwitch.")

    if cfg.component == "multi_ion" and v.membrane:
        warnings.append("Multi-ion with membranes: in the current SofTer model the cathode membrane passes K+ "
                        "only (COMSOL's ion-exchange membrane carries one species), so Ca2+ is not removed and "
                        "the K/Ca selectivity is not meaningful. A model fix is planned; until then use the "
                        "multi-ion component without membranes for selectivity studies.")

    combos = [n for n, on in (("membrane", v.membrane), ("intercalation", v.intercalation),
                              ("fcdi", v.fcdi), ("flow_through", v.flow_through)) if on]
    if len(combos) >= 2:
        warnings.append(f"Combination {' + '.join(combos)} is not among the benchmarked cases in the "
                        "SofTer paper; check convergence and results carefully.")
    if v.intercalation and _looks_zero(params.get("tStart", "0")):
        warnings.append("Intercalation: the model notes that a negative tStart (e.g. -1000[s]) "
                        "can help stabilize these runs if the solver struggles.")

    if cfg.component == "1d":
        mi = [n for n in params if PARAMETERS.get(n) and PARAMETERS[n].group_label == "Multi-ion"
              and not n.startswith(("Dads_", "E_", "Eref_", "g_", "gavg"))]
        if mi:
            warnings.append(f"Multi-ion parameters {mi} have no effect in the 1D single-salt component.")

    if errors:
        raise ConfigError(errors)

    # --- node switches -----------------------------------------------------
    n = NODES[cfg.component]
    want: dict[str, bool] = {
        "cv": v.charging == "CV",
        "cc": v.charging == "CC",
        "continuous": v.flow == "continuous",
        "batch": v.flow == "batch",
        "implicit_upper": v.switching == "voltage",
        "implicit_lower": v.switching == "voltage",
        "indicator_states": v.switching == "voltage",
        "explicit_charge": v.switching != "voltage",
        "explicit_discharge": v.switching != "voltage",
        "membrane_anode": v.membrane,
        "membrane_cathode": v.membrane,
        "reactions_carbon": not v.intercalation,
        "reactions_intercalation": v.intercalation,
        "fcdi_adsorption": v.fcdi,
        "fcdi_donnan": v.fcdi,
        "flow_by": not v.flow_through,
        "ft_inflow": v.flow_through,
        "ft_outflow": v.flow_through,
    }
    for key in n:
        if key.startswith(("intercalation_cathode", "particle_", "soc_probe")):
            want[key] = v.intercalation
        elif key.startswith("effluent_ft"):
            want[key] = v.flow_through
        elif key.startswith("effluent_flow_by"):
            want[key] = not v.flow_through
    # The multi-ion intercalation variables are on in the saved default and are
    # harmless when unused, so they are only ever switched on, never off.
    if v.intercalation or cfg.component == "1d":
        want["intercalation_variables"] = v.intercalation

    switches = [(k, n[k], want[k]) for k in n if k in want]

    if cfg.sweep:
        runs = [(f"{cfg.sweep.parameter}={val}", {cfg.sweep.parameter: val}) for val in cfg.sweep.values]
    else:
        runs = [("run", {})]

    from .stability import hold_time_s, precheck
    stability = []
    hold: dict[str, float | None] = {}
    for label, extra in runs:
        try:
            hold[label] = hold_time_s(cfg, {**params, **extra})
        except Exception:  # noqa: BLE001
            hold[label] = None
        try:
            checks = precheck(cfg, {**params, **extra})
        except Exception as exc:  # noqa: BLE001 - never block a plan on the pre-check
            checks = [{"level": "info", "check": "skipped", "message": f"pre-check failed: {exc}"}]
        stability.append((label, checks))

    return Plan(cfg, switches, params, runs, warnings, stability, hold)
