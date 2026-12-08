"""Run a config end to end: plan -> COMSOL -> result files."""

from __future__ import annotations

import datetime as _dt
import re
import traceback
from pathlib import Path
from typing import Any

from .config import Plan, SimulationConfig, build_plan
from .stability import auto_stop_reason, explain_failure, stabilization_summary, window_stop_explanation
from .results import plot_run, plot_sweep, summarize, write_json, write_sweep_table, write_timeseries


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=-]+", "_", text).strip("_")[:80] or "run"


def _end_own_process_tree() -> None:
    """End this process and the COMSOL server it started (used by the automatic stop)."""
    import os
    import subprocess
    import sys
    sys.stdout.flush()
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(os.getpid()), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    os._exit(3)


def run_config(cfg: SimulationConfig, model_path: str | None = None, out_root: str | Path = "results",
               cores: int | None = None, version: str | None = None, log=print,
               session: str = "client-server") -> Path:
    from .comsol import SofTerSession, java_message

    plan: Plan = build_plan(cfg)
    log(plan.summary())
    log("")

    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(cfg.output_folder) if cfg.output_folder else Path(out_root) / f"{stamp}_{_slug(cfg.name)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plan.txt").write_text(plan.summary())

    session = SofTerSession(model_path, cores=cores, version=version, log=log, session=session)
    rows: list[dict[str, Any]] = []
    try:
        for label, extra in plan.runs:
            run_dir = out_dir if len(plan.runs) == 1 else out_dir / _slug(label)
            run_dir.mkdir(parents=True, exist_ok=True)
            if len(plan.runs) > 1:
                log(f"--- {label} ---")
            session.apply(plan, extra)
            if cfg.component == "multi_ion" and cfg.variant.switching == "voltage":
                if session.fix_separation_factor(cfg.component):
                    log("  separation factor: also updated at voltage switching (end of charging)")
            hold = plan.hold.get(label)
            if session.set_hold_time(cfg.component, hold):
                log(f"  switching guard: next voltage switch held back for {hold:g} s after each switch")
            row: dict[str, Any] = {"run": label, **extra}
            state: dict[str, Any] = {}
            checks = plan.checks_for(label)

            def on_progress(info: dict, _label=label, _i=len(rows), _dir=run_dir, _checks=checks,
                            _extra=extra) -> None:
                if info.get("stalled"):
                    if "stall_first" not in state:
                        state["stall_first"] = {"t": info.get("t"), "wall_s": info.get("wall_s"),
                                                "reason": info.get("stall_reason")}
                    state.setdefault("stall_since", info.get("wall_s", 0.0))
                    info["stalled_for_s"] = round(info.get("wall_s", 0.0) - state["stall_since"], 1)
                else:
                    state.pop("stall_since", None)
                state.update(info)
                write_json({"run": _label, "run_index": _i + 1, "runs_total": len(plan.runs), **info},
                           out_dir / "progress.json")
                reason = auto_stop_reason(info.get("stalled_for_s", 0.0), _checks) if info.get("stalled") else None
                if reason:
                    t_now = info.get("t", 0.0)
                    explanation = (f"AUTO-STOPPED at process time t = {t_now:.0f} s after "
                                   f"{info.get('wall_s', 0) / 60:.0f} min of computing: {reason}. "
                                   + (explain_failure("singularity", _checks, cfg.variant.membrane)
                                      .replace("The solver stopped because", "Cause:")
                                      .replace(" (the switching guard makes such runs fail quickly instead "
                                               "of crawling for 15-40 min)", "")
                                      if any(c.get("level") == "critical" for c in _checks) else
                                      "This comes from the simulated conditions (typically ions running out "
                                      "somewhere in the cell), not from computer speed. Try milder conditions "
                                      "(lower current or voltage, higher flow or concentration)."))
                    write_json({"config": cfg.name, "run": _label, "variant": cfg.variant.describe(),
                                "parameters": {**plan.parameters, **_extra}, "outcome": "auto-stopped",
                                "failure_explanation": explanation, "stability_precheck": _checks,
                                "solver": {"steps": info.get("steps"), "t_s": t_now}}, _dir / "summary.json")
                    write_json({"run": _label, "run_index": _i + 1, "runs_total": len(plan.runs),
                                **info, "phase": "auto-stopped"}, out_dir / "progress.json")
                    log("")
                    log(explanation)
                    if len(plan.runs) > 1:
                        log("  (the remaining runs of this sweep were not started)")
                    log("AUTO-STOPPED")
                    _end_own_process_tree()

            try:
                row["solve_time_s"] = round(session.solve(cfg.component, progress_file=run_dir / "progress.txt",
                                                          on_progress=on_progress), 1)
                if "stall_first" in state:
                    sf = state["stall_first"]
                    row["slow_phase"] = (f"very slow phase from t = {sf['t']:.0f} s ({sf['reason']}); "
                                         + ("still slow at the end" if state.get("stalled")
                                            else "the run recovered and finished"))
                data = session.results(cfg.component, intercalation=cfg.variant.intercalation)
                try:
                    mw = session.evaluate_parameter("Mw") * 1000.0  # kg/mol -> g/mol
                except Exception:  # noqa: BLE001
                    mw = 74.55
                metrics = summarize(data, mw)
                if hold and len(data.get("time_s", [])):
                    try:
                        t_max = session.evaluate_parameter("tMax")
                    except Exception:  # noqa: BLE001
                        t_max = None
                    t_last = float(data["time_s"][-1])
                    if t_max and t_last < t_max - max(10.0, 1e-3 * t_max):
                        metrics["outcome"] = "stopped early: voltage outside the switching window"
                        metrics["stopped_at_s"] = t_last
                        metrics["failure_explanation"] = window_stop_explanation(t_last, checks,
                                                                                 cfg.variant.membrane)
                        log(f"  STOPPED EARLY at t = {t_last:.0f} s (voltage outside the switching window)")
                # Post-run notes on low concentrations. In the 1D component the double-layer
                # reactions carry the stabilization Vstab*step_int(0.05*c/c0): below ~5% of c0 the
                # local reaction is throttled (a bounded stand-in for the ln(c) divergence). Global
                # results stay meaningful; concentrations below ~5% of c0 mean "near-complete removal".
                try:
                    c_feed = session.evaluate_parameter("c0")  # mol/m^3 = mM
                    if cfg.component == "multi_ion":
                        c_feed = c_feed + 2 * session.evaluate_parameter("c0_Ca")
                    effl = min((v for k, v in metrics.items() if k.startswith("min_c_out")), default=None)
                    cell_min = metrics.get("min_c_cell_mM")
                    if cfg.variant.membrane and cell_min is not None and cell_min < 0.05 * c_feed:
                        metrics["spacer_depletion_note"] = (
                            f"the spacer ran nearly out of ions (lowest concentration {cell_min:.3g} mM at t = "
                            f"{metrics.get('min_c_cell_time_s', 0):.0f} s, < 5% of the feed): with membranes the "
                            "electrodes keep their salt and the spacer is the bottleneck (limiting current in the "
                            "spacer). The stabilization acts only in the electrodes, so this depletion is not "
                            "stabilized; expect early voltage cut-off, short cycles and lower salt removal")
                    if cfg.component == "1d" and "min_c_electrodes_mM" in data:
                        import numpy as np
                        st = stabilization_summary(data["time_s"], data["min_c_electrodes_mM"], c_feed,
                                                   session.evaluate_parameter("Vstab"),
                                                   charging=np.asarray(data.get("current_mA", [0])) > 0)
                        if st["stabilization_active_s"] > 0:
                            metrics.update(st)
                            share = st.get("stabilization_share_of_charging")
                            metrics["stabilization_note"] = (
                                "stabilization used as designed (electrode pores below ~5% of c0 for "
                                f"{st['stabilization_active_s']:.0f} s"
                                + (f", {100 * share:.0f}% of charging" if share is not None else "")
                                + "); global results such as effluent, SAC and charge efficiency are accurate "
                                "to within ~5% of c0")
                    elif "min_c_electrodes_mM" in metrics and metrics["min_c_electrodes_mM"] < 0.05 * c_feed:
                        metrics["low_pore_concentration_note"] = (
                            f"the lowest salt concentration in the electrode pores was "
                            f"{metrics['min_c_electrodes_mM']:.3g} mM (< 5% of the feed); this component has no "
                            "double-layer stabilization, so check convergence and treat results there with care")
                    if effl is not None and c_feed > 0 and effl < 0.05 * c_feed:
                        metrics["resolution_note"] = (
                            f"the effluent dropped to {effl:.3g} mM, below ~5% of the feed ({0.05 * c_feed:.3g} mM), "
                            "which the stabilized model cannot resolve: the true minimum lies between 0 and "
                            f"~{0.05 * c_feed:.3g} mM. A run without stabilization (Vstab = 0) can resolve it, "
                            "but may be slow or stall")
                except Exception:  # noqa: BLE001
                    pass
                row.update(metrics)
                write_timeseries(data, run_dir / "timeseries.csv")
                plot_run(data, run_dir / "overview.png", f"{cfg.name} ({label})" if extra else cfg.name)
                write_json({"config": cfg.name, "run": label, "variant": cfg.variant.describe(),
                            "parameters": {**plan.parameters, **extra}, "metrics": metrics,
                            "stability_precheck": checks,
                            "solver": {"steps": state.get("steps"), "slow_phase": row.get("slow_phase")}},
                           run_dir / "summary.json")
                for k, v in metrics.items():
                    log(f"  {k}: {v:.4g}" if isinstance(v, (int, float)) else f"  {k}: {v}")
                if cfg.save_model:
                    session.save_copy(run_dir / "SofTer_configured.mph")
            except Exception as exc:  # noqa: BLE001 - keep going with the next sweep value
                full = java_message(exc)
                lines = [ln.strip() for ln in full.splitlines() if ln.strip()]
                useful = [ln for ln in lines if ln.rstrip(":") not in {"Exception", "COMSOL could not solve the study"}]
                row["error"] = (useful[0] if useful else full)[:300]
                (run_dir / "error.txt").write_text(full + "\n\n" + traceback.format_exc())
                log("  FAILED. Full COMSOL message:")
                for ln in lines:
                    log(f"    {ln}")
                log(f"  (also saved to {run_dir / 'error.txt'})")
                explanation = (window_stop_explanation(None, checks, cfg.variant.membrane)
                               if "stop condition" in full.lower() and "inconsistent" not in full.lower()
                               else explain_failure(full, checks, cfg.variant.membrane))
                row["failure_explanation"] = explanation
                log(f"  Explanation: {explanation}")
                # COMSOL usually keeps the solution up to the failure: report it as a partial result.
                partial: dict[str, Any] = {}
                try:
                    data = session.results(cfg.component, intercalation=cfg.variant.intercalation)
                    if len(data.get("time_s", [])) > 1:
                        try:
                            mw = session.evaluate_parameter("Mw") * 1000.0
                        except Exception:  # noqa: BLE001
                            mw = 74.55
                        partial = summarize(data, mw)
                        partial["partial_until_s"] = float(data["time_s"][-1])
                        write_timeseries(data, run_dir / "timeseries_partial.csv")
                        plot_run(data, run_dir / "overview.png",
                                 f"{cfg.name} ({label}) - partial, solver stopped" if extra
                                 else f"{cfg.name} - partial, solver stopped")
                        log(f"  partial result saved (up to t = {partial['partial_until_s']:.0f} s)")
                except Exception as exc2:  # noqa: BLE001
                    log(f"  (no partial result: {java_message(exc2).splitlines()[0] if str(exc2) else exc2})")
                write_json({"config": cfg.name, "run": label, "variant": cfg.variant.describe(),
                            "parameters": {**plan.parameters, **extra}, "outcome": "solver stopped",
                            "failure_explanation": explanation, "error": row["error"],
                            "partial_metrics": partial, "stability_precheck": checks,
                            "solver": {"steps": state.get("steps"), "slow_phase": row.get("slow_phase")}},
                           run_dir / "summary.json")
            rows.append(row)
    finally:
        session.close()

    if len(plan.runs) > 1:
        write_sweep_table(rows, out_dir / "sweep_summary.csv")
        plot_sweep([r for r in rows if "error" not in r], cfg.sweep.parameter, out_dir / "sweep.png")
    log(f"\nResults written to {out_dir.resolve()}")
    return out_dir
