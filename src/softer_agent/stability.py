"""Stability: a pre-check from the parameters, and a watchdog for running solves.

Pre-check (no COMSOL): the parameter expressions are evaluated in Python
(COMSOL units in brackets, references to other parameters, simple functions)
and turned into a few dimensionless indicators of ion starvation. If an
expression cannot be evaluated, that check is skipped and reported, never
guessed.

Watchdog: COMSOL writes its time-stepping log (step, time, step size) to the
progress file while solving. A stall shows as a long run of small steps with
almost no progress in simulated time; switching and start-up only give short
bursts (healthy runs: at most ~120 consecutive steps below 1 s, within ~11 s
of simulated time). Thresholds below come from the stability experiment of
2026-12-01 and are meant to be refined with the calibration series.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .catalog import PARAMETERS

F = 96485.33212   # C/mol
R_GAS = 8.314462618

# --------------------------------------------------------------------------
# Units and expressions
# --------------------------------------------------------------------------

_BASE = {
    # length
    "m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "nm": 1e-9,
    # volume
    "L": 1e-3, "l": 1e-3, "mL": 1e-6, "ml": 1e-6, "uL": 1e-9,
    # amount / concentration (SI: mol/m^3)
    "mol": 1.0, "mmol": 1e-3, "M": 1e3, "mM": 1.0, "uM": 1e-3,
    # mass (SI: kg)
    "kg": 1.0, "g": 1e-3, "mg": 1e-6,
    # time
    "s": 1.0, "min": 60.0, "h": 3600.0,
    # electrical
    "A": 1.0, "mA": 1e-3, "uA": 1e-6, "V": 1.0, "mV": 1e-3, "F": 1.0, "C": 1.0,
    "ohm": 1.0, "S": 1.0, "W": 1.0, "J": 1.0,
    # other
    "K": 1.0, "Pa": 1.0, "1": 1.0,
}


def unit_factor(unit: str) -> float:
    """SI factor of a COMSOL unit string such as 'F/g', 'L/min', 'm^2/s', '1/m'."""
    unit = unit.replace(" ", "")
    if unit in ("", "1"):
        return 1.0
    total, op, i = 1.0, "*", 0
    tokens = re.findall(r"[*/]|[^*/]+", unit)
    for tok in tokens:
        if tok in "*/":
            op = tok
            continue
        m = re.fullmatch(r"([A-Za-z]+|1)(?:\^\(?(-?[\d.]+)\)?)?", tok)
        if not m or m.group(1) not in _BASE:
            raise ValueError(f"unknown unit '{tok}' in [{unit}]")
        f = _BASE[m.group(1)] ** float(m.group(2) or 1)
        total = total * f if op == "*" else total / f
        i += 1
    return total


_FUNCS = {"exp": math.exp, "log": math.log, "ln": math.log, "log10": math.log10, "sqrt": math.sqrt,
          "abs": abs, "min": min, "max": max, "sin": math.sin, "cos": math.cos, "pi": math.pi}
_CONSTS = {"F_const": F, "R_const": R_GAS, "pi": math.pi}


class ExpressionError(ValueError):
    pass


def _to_python(expr: str) -> str:
    expr = re.sub(r"\[([^\]]*)\]", lambda m: f"*({unit_factor(m.group(1))!r})", expr)
    expr = expr.replace("^", "**")
    if re.search(r"[;=]|__|lambda|import", expr.replace("==", "").replace("<=", "").replace(">=", "").replace("!=", "")):
        raise ExpressionError(f"unsupported syntax in '{expr}'")
    return expr


def evaluate_parameters(overrides: dict[str, str] | None = None) -> dict[str, float]:
    """SI values of all parameters that can be evaluated (model defaults + overrides)."""
    exprs = {name: p.default for name, p in PARAMETERS.items()}
    exprs.update(overrides or {})
    values: dict[str, float] = {}
    failed: dict[str, str] = {}

    def value(name: str, stack: tuple[str, ...] = ()) -> float:
        if name in values:
            return values[name]
        if name in _CONSTS:
            return _CONSTS[name]
        if name not in exprs:
            raise ExpressionError(f"unknown name '{name}'")
        if name in stack:
            raise ExpressionError(f"circular definition via {' -> '.join(stack + (name,))}")
        code = _to_python(exprs[name])
        names = set(re.findall(r"\b[A-Za-z_][A-Za-z_0-9]*\b", code)) - set(_FUNCS)
        ns: dict[str, Any] = dict(_FUNCS)
        for n in names:
            ns[n] = value(n, stack + (name,))
        try:
            v = float(eval(code, {"__builtins__": {}}, ns))  # noqa: S307 - restricted namespace
        except Exception as exc:  # noqa: BLE001
            raise ExpressionError(f"cannot evaluate {name} = {exprs[name]}: {exc}") from exc
        values[name] = v
        return v

    for name in exprs:
        try:
            value(name)
        except (ExpressionError, ValueError) as exc:
            failed[name] = str(exc)
    values["_failed"] = failed  # type: ignore[assignment]
    return values


# --------------------------------------------------------------------------
# Pre-check
# --------------------------------------------------------------------------

def _fmt(x: float, unit: str = "") -> str:
    return f"{x:.3g}{(' ' + unit) if unit else ''}"


def precheck(cfg, params: dict[str, str]) -> list[dict]:
    """Stability indicators for a config. Each item: level (ok/warning/critical/info), check, message."""
    out: list[dict] = []
    v = evaluate_parameters(params)
    failed = v.pop("_failed")  # type: ignore[arg-type]

    def need(*names: str) -> bool:
        missing = [n for n in names if n not in v]
        if missing:
            out.append({"level": "info", "check": "skipped",
                        "message": f"Could not evaluate {', '.join(missing)} "
                                   f"({failed.get(missing[0], 'unknown')}); related checks skipped."})
            return False
        return True

    var = cfg.variant
    multi = cfg.component == "multi_ion"
    if not need("c0", "volFlow", "C", "tSwitch"):
        return out
    c_eq = v["c0"] + (2 * v.get("c0_Ca", 0.0) if multi else 0.0)  # mol/m^3 of charge equivalents
    Q = v["volFlow"]
    # Multi-ion MCDI: in the current model the cathode membrane passes K+ only (Ca2+ is blocked),
    # so only the K feed can be removed (see config warning; a model fix is planned).
    k_only = multi and var.membrane
    c_sup = v["c0"] if k_only else c_eq
    supply = F * c_sup * Q  # A: current that would remove all incoming salt (ideal, CE = 1)
    k_note = " (K+ feed only: the membrane in the multi-ion component passes K+ only)" if k_only else ""

    if c_eq < 1.0:
        out.append({"level": "warning", "check": "low concentration",
                    "message": f"Very low feed concentration ({_fmt(c_eq, 'mM')} equivalents). Small "
                               "concentrations make the solver slow, and a concentration of exactly zero "
                               "is undefined in this model."})

    if var.flow == "batch":
        if need("batchVol"):
            vmax = v.get("Vupper" if var.charging == "CC" else "Vext_0", v.get("Vext_0", 0.6))
            ratio = v["C"] * vmax / F / (c_sup * v["batchVol"])
            lvl = "critical" if ratio >= 0.8 else "warning" if ratio >= 0.4 else "ok"
            msg = (f"Electrode capacity C*V/F is {_fmt(ratio)} x the salt in the batch reservoir. "
                   "Close to 1 or above, the reservoir runs out of ions.")
            if ratio >= 0.4:
                msg += (" With the stabilization, the reservoir concentration cannot be resolved below ~5% of "
                        "c0 (it is bounded there), so a final concentration in that range means 'essentially "
                        "complete removal'. For trace-level targets, a run without stabilization (Vstab = 0) "
                        "can resolve lower values but may stall.")
            out.append({"level": lvl, "check": "batch reservoir", "value": ratio, "message": msg})
        return out

    if var.charging == "CC":
        if need("iCC_0"):
            R = v["iCC_0"] / supply
            # Calibration 2026-12-01 (MCDI, c0 = 5 mM, voltage switching 0-1 V): R = 0.59/0.80 healthy
            # (CE ~0.97); R = 0.89 fast to compute but performance collapses (spacer at 0.2% of c0,
            # early 1 V cut-off, SAC 10.4 -> 2.2 mg/g); R = 1.01/1.10 very slow (15/37 min instead of
            # ~1 min, voltage chattering at the limit) and hardly any desalination (CE 0.44/0.36).
            lvl = "critical" if R >= 1.0 else "warning" if R >= 0.85 else "ok"
            c_out = c_sup * max(0.0, 1 - R)
            msg = (f"Removal rate vs. salt supply R = I/(F*c0*Q) = {_fmt(R)} "
                   f"(I = {_fmt(v['iCC_0'] * 1e3, 'mA')}, supply {_fmt(supply * 1e3, 'mA')} at CE = 1{k_note}). "
                   f"Expected effluent while charging ~{_fmt(c_out, 'mM')}.")
            limit = _fmt(0.8 * supply * 1e3, "mA")
            if lvl == "critical":
                guarded = hold_time_s(cfg, params) is not None
                msg += (" The current exceeds what the flow can supply. The first charge runs normally at first, but "
                        "during it the spacer runs out of ions (the limiting current is reached) and the cell "
                        "voltage climbs steeply to the switching limit. "
                        + ("The run is expected to be stopped early, within about a minute of computing, as soon as the "
                           "voltage window can no longer be held (switching guard; prevents a 15-40 min stall). "
                           if guarded else
                           "The run becomes very slow (tested: 15-40 min of computing instead of ~1 min) with "
                           "hardly any useful desalination (charge efficiency ~0.4). ")
                        + f"Use a current up to ~{limit}, a higher flow rate or a higher concentration.")
            elif lvl == "warning":
                msg += (" Close to the limiting current: the spacer nearly runs out of ions, so the voltage reaches "
                        "the limit early, cycles become short and salt removal drops sharply (tested at R = 0.89: "
                        f"SAC 10.4 -> 2.2 mg/g), although the run still computes quickly. Up to ~{limit} is safe.")
            if not var.membrane:
                msg += " (Thresholds calibrated with MCDI; without membranes the charge efficiency is lower, so the limit is somewhat higher.)"
            out.append({"level": lvl, "check": "CC removal vs supply", "value": R, "message": msg})
            if var.switching == "time":
                vmax = v.get("Vext_0", 0.6)
                over = v["iCC_0"] * v["tSwitch"] / (v["C"] * vmax)
                if over > 1.0:
                    out.append({"level": "warning", "check": "CC overcharge",
                                "value": over,
                                "message": f"With time switching, each half-cycle passes {_fmt(over)} x the "
                                           f"charge C*Vext_0 ({_fmt(v['C'] * vmax, 'C')}); the cell voltage "
                                           "will rise well above Vext_0. Consider voltage switching "
                                           "(switching = \"voltage\") or a lower current."})
    else:  # CV
        vmax = v.get("Vext_0", 0.6)
        S = v["C"] * vmax / F / (c_sup * Q * v["tSwitch"])
        # Calibration 2026-12-01: CV runs solved normally up to S = 6.7 (the current drops by itself
        # when the pores empty), so S predicts feed-limited adsorption, not a stall.
        lvl = "info"
        msg = f"Electrode capacity vs. salt supplied per half-cycle S = C*V/F / (c0*Q*tSwitch) = {_fmt(S)}."
        if S >= 0.5:
            msg += (" Salt adsorption will be limited by the salt the flow supplies rather than by the "
                    "electrode capacity, and the electrode pores will reach the stabilized range (< 5% of "
                    "c0). Constant-voltage runs still solve normally (tested up to S = 6.7).")
        out.append({"level": lvl, "check": "CV capacity vs supply", "value": S, "message": msg})
        if need("Rc"):
            peak = vmax / v["Rc"] / supply
            out.append({"level": "info", "check": "CV initial current",
                        "value": peak,
                        "message": f"Initial current V/Rc is {_fmt(peak)} x the salt supply (default case: "
                                   "~1.5 and healthy; the water in the cell buffers the start)."})
    if var.intercalation:
        out.append({"level": "info", "check": "intercalation",
                    "message": "Intercalation near full or empty (soc -> 0 or 1) slows the solver; "
                               "a negative tStart (e.g. -1000[s]) helps stabilize."})
    return out


# --------------------------------------------------------------------------
# Watchdog (step log from the COMSOL progress file)
# --------------------------------------------------------------------------

STEP_RE = re.compile(r"\s*(\d+)\s+([-\d.eE+]+)\s+([\d.eE+-]+)\s+(?:out\s+)?\d+\s+\d+\s+\d+")
SMALL_STEP_S = 1.0          # a "small" step
MAX_SMALL_RUN = 500         # healthy runs: <= ~120 consecutive small steps
WINDOW_WALL_S = 120.0       # look-back window for progress
MIN_PROGRESS_S = 10.0       # simulated seconds required within the window
MIN_RUN_FOR_SLOW = 150      # the progress criterion only counts beyond any healthy burst


def parse_steps(text: str) -> list[tuple[int, float, float]]:
    rows = []
    for ln in text.splitlines():
        m = STEP_RE.match(ln)
        if m:
            try:
                rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
            except ValueError:
                pass
    return rows


def assess(rows: list[tuple[int, float, float]], history: list[tuple[float, float]],
           wall_s: float, t_end: float | None = None) -> dict:
    """Progress summary and stall flag.

    rows: step log so far; history: (wall_s, simulated t) samples taken by the caller.
    """
    info: dict[str, Any] = {"wall_s": round(wall_s, 1), "steps": len(rows), "stalled": False}
    if not rows:
        info["phase"] = "preparing (compiling equations)"
        return info
    _, t, dt = rows[-1]
    run = 0
    for _, _, d in reversed(rows):
        if d >= SMALL_STEP_S:
            break
        run += 1
    info.update({"phase": "solving", "t": t, "dt": dt, "small_step_run": run})
    if t_end:
        info["fraction"] = max(0.0, min(1.0, t / t_end))
    reasons = []
    if run > MAX_SMALL_RUN:
        reasons.append(f"{run} consecutive time steps below {SMALL_STEP_S:g} s (healthy runs: at most ~120)")
    first_step_wall = next((w for w, tt in history if tt is not None), None)
    if first_step_wall is not None and wall_s - first_step_wall >= WINDOW_WALL_S:
        past = [tt for w, tt in history if tt is not None and w <= wall_s - WINDOW_WALL_S]
        if past:
            progress = t - past[-1]
            info["progress_last_window_s"] = progress
            if t_end and progress > 0:
                info["eta_wall_s"] = (t_end - t) / progress * WINDOW_WALL_S
            if progress < MIN_PROGRESS_S and run > MIN_RUN_FOR_SLOW:
                reasons.append(f"only {progress:.2g} s of process time in the last "
                               f"{WINDOW_WALL_S / 60:.0f} min of computing")
    if reasons:
        info["stalled"] = True
        info["stall_reason"] = "; ".join(reasons)
    return info


# --------------------------------------------------------------------------
# Stabilization summary (after a run)
# --------------------------------------------------------------------------

def step_int(x: float, loc: float = 1e-3, width: float = 3e-3) -> float:
    """Approximation of the model's smoothed step 'step_int' (1 -> 0 at loc, smoothed over width)."""
    u = min(1.0, max(0.0, (x - (loc - width / 2)) / width))
    return 1.0 - (3 * u * u - 2 * u ** 3)


def stabilization_summary(t, c_min_electrodes, c_feed: float, vstab: float, charging=None) -> dict:
    """How strongly the double-layer stabilization Vstab*step_int(0.05*c/c0) acted during a run.

    Returns the time with the pore minimum below 5% of the feed (total and during charging, if a
    boolean `charging` mask is given) and the estimated largest contribution in mV.
    """
    import numpy as np
    t = np.asarray(t, dtype=float)
    c = np.asarray(c_min_electrodes, dtype=float)
    frac = c / c_feed
    active = frac < 0.05
    dt = np.diff(t, prepend=t[0])
    out = {"stabilization_active_s": float(dt[active].sum()),
           "stabilization_max_mV": float(1e3 * vstab * max(step_int(0.05 * f) for f in frac))}
    if charging is not None:
        ch = np.asarray(charging, dtype=bool)
        if ch.any():
            out["stabilization_share_of_charging"] = float(dt[active & ch].sum() / max(dt[ch].sum(), 1e-12))
    return out


# --------------------------------------------------------------------------
# Clean exit: hold time, failure explanation, automatic stop
# --------------------------------------------------------------------------

HOLD_MAX_S = 30.0          # hold time after a voltage-triggered switch
HOLD_FRACTION = 0.02       # ... but at most 2% of the ideal half-cycle C*dV/I
AUTO_STOP_CRITICAL_S = 180.0   # slow phase this long + pre-check critical -> stop
AUTO_STOP_ANY_S = 600.0        # slow phase this long -> stop in any case (clean exit < 15 min)


def hold_time_s(cfg, params: dict[str, str]) -> float | None:
    """Hold time after each voltage-triggered switch, or None when not used.

    Used for CC with voltage switching in the 1D component. Above the limiting
    current every switch immediately triggers the opposite threshold (the 2*I*R
    jump exceeds the voltage window), and the solver crawls for 15-40 min. With
    the hold the voltage cannot flip straight back: such runs fail within a
    minute instead (tested 2026-12-01: R = 1.01 failed after 20-34 s instead of
    a 15 min stall), while healthy runs are unchanged (R = 0.89: same results).
    """
    var = cfg.variant
    if cfg.component not in ("1d", "multi_ion") or var.charging != "CC" or var.switching != "voltage":
        return None
    hold = HOLD_MAX_S
    try:
        v = evaluate_parameters(params)
        window = abs(v["Vupper"] - v["Vlower"])
        if v["iCC_0"] > 0 and window > 0:
            hold = min(hold, HOLD_FRACTION * v["C"] * window / v["iCC_0"])
    except Exception:  # noqa: BLE001 - keep the default
        pass
    return round(max(hold, 1.0), 1)


_TIME_RE = re.compile(r"Time:\s*([-\d.eE+]+)\s*s")
_SOLVER_FAIL = ("singularity", "repeated error test failures", "not converged",
                "maximum number of segregated iterations", "nonlinear solver did not converge")


def failure_time(message: str) -> float | None:
    m = _TIME_RE.search(message)
    try:
        return float(m.group(1)) if m else None
    except ValueError:
        return None


def explain_failure(message: str, checks: list[dict], membrane: bool = False) -> str:
    """Plain-language reading of a COMSOL solver failure, using the pre-check."""
    low = message.lower()
    if not any(s in low for s in _SOLVER_FAIL):
        return ("COMSOL stopped with an error that is not a convergence failure; see the full message. "
                "This usually points to a model setup problem rather than the operating conditions.")
    t = failure_time(message)
    at = f" at process time t = {t:.0f} s" if t is not None else ""
    cc = next((c for c in checks if c.get("check") == "CC removal vs supply"), None)
    where = "the spacer" if membrane else "the cell"
    if cc and cc["level"] == "critical":
        return (f"The solver stopped{at} because the cell ran out of ions: the applied current is above the "
                f"limiting current (pre-check R = {cc['value']:.2f} >= 1, i.e. more salt removal is demanded than "
                "the flow supplies). No current can be pushed through a fully depleted solution, so this is a "
                "physical limit, not a numerical problem or a slow computer (the switching guard makes such runs "
                "fail quickly instead of crawling for 15-40 min). Lower the current (see the pre-check for a safe value), or "
                "raise the flow rate or the concentration.")
    if cc and cc["level"] == "warning":
        return (f"The solver stopped{at}. The current is close to the limiting current (pre-check R = "
                f"{cc['value']:.2f}), so {where} nearly runs out of ions and the solution becomes very steep. "
                "Lower the current somewhat, or raise the flow rate or the concentration.")
    return (f"The solver stopped{at} without converging. This usually means extreme local conditions "
            "(an ion concentration approaching zero, or a very steep front). Check the pre-check, and try milder "
            "conditions (lower current or voltage, higher flow or concentration) or more stabilization.")


def window_stop_explanation(t_stop: float | None, checks: list[dict], membrane: bool = False) -> str:
    """The switching-window stop condition ended the run (see SofTerSession._window_stop)."""
    at = f" at process time t = {t_stop:.0f} s" if t_stop is not None else ""
    cc = next((c for c in checks if c.get("check") == "CC removal vs supply"), None)
    where = "the spacer" if membrane else "the cell"
    r_txt = f" (pre-check R = {cc['value']:.2f})" if cc else ""
    return (f"The run was stopped{at}: right after a voltage switch the cell voltage jumped outside the "
            "switching window and stayed there. The voltage jump at a switch is about 2*I*R, so the cell "
            f"resistance has become so high that this jump alone exceeds the window: {where} has run out of ions "
            f"and the applied current is at or above the limiting current{r_txt}. Continuing would only give "
            "meaningless results (or a solver failure after a long time), so the run ends here; the results "
            "up to this point are kept. This is a physical limit of the operating conditions, not a numerical "
            "problem or a slow computer. Lower the current (see the pre-check for a safe value), widen the "
            "voltage window, or raise the flow rate or the concentration.")


def auto_stop_reason(stalled_for_s: float, checks: list[dict]) -> str | None:
    """Reason to end a run that has been in a very slow phase for stalled_for_s seconds of computing."""
    critical = any(c.get("level") == "critical" for c in checks)
    if critical and stalled_for_s >= AUTO_STOP_CRITICAL_S:
        return (f"very slow phase for {stalled_for_s / 60:.0f} min of computing, and the pre-check had rated "
                "these conditions as likely to stall (beyond the limiting current)")
    if stalled_for_s >= AUTO_STOP_ANY_S:
        return f"very slow phase for {stalled_for_s / 60:.0f} min of computing"
    return None
