"""Minimal MCP server so a Claude chat can set up and run SofTer simulations.

Start (normally done by the Claude desktop app, see docs/claude-desktop.md):
    python -m softer_agent.mcp_server

Tools
  describe_model     what SofTer can simulate: components, variants, parameters
  check_simulation   validate a config, return the plan and warnings, store it
  run_simulation     start a stored config in COMSOL (background); needs approval
  simulation_status  progress, key results and the overview plot of a run

The protocol layer is written by hand (JSON-RPC 2.0 over stdin/stdout, one
message per line) because the official MCP package needs Python >= 3.10.
Nothing may be printed to stdout except protocol messages.
"""

from __future__ import annotations

import base64
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

from .catalog import COMPONENTS, PARAMETERS
from .config import CHOICES, FLAGS, ConfigError, build_plan, config_from_dict

SERVER_NAME = "softer"
SERVER_VERSION = "0.1.0"
PROTOCOL_VERSION = "2025-06-18"
MAX_RUNS_PER_REQUEST = 6

ROOT = Path(__file__).resolve().parents[2]  # the softer-agent folder
RUNS_DIR = Path(os.environ.get("SOFTER_RUNS_DIR", ROOT / "agent_runs"))
MODEL_PATH = os.environ.get("SOFTER_MODEL")  # optional override

INSTRUCTIONS = """\
These tools run SofTer, a COMSOL model of capacitive deionization (CDI), on the user's own computer.
Workflow: (1) call describe_model if you need to know the options; (2) translate the user's request
into a config and call check_simulation; (3) show the user the plan, parameter changes and warnings in
plain words and ASK for approval; (4) only after the user explicitly approves in chat, call
run_simulation with the config_id; (5) poll simulation_status (each 1D run takes about 1 minute,
plus ~15 s start-up) and explain the results. Never call run_simulation without explicit approval
of that specific plan. Change only the parameters the user asked for (or that are strictly needed
for the requested variant); keep model defaults otherwise. If you add a parameter the user did not
mention, say so explicitly and why. In CC mode the switching voltages are Vupper/Vlower; do not
change Vext_0 (it sets the stabilization Vstab).
The plan includes a stability pre-check. If it says WARNING or LIKELY TO STALL, explain the reason
in plain words before asking for approval and suggest milder settings (the check gives concrete
numbers). If simulation_status reports that a run is numerically stuck, explain that this comes from
the simulated conditions, not computer speed, and offer cancel_simulation and a milder retry.
If these tools are unavailable, say so; do not substitute a different model.
Always distinguish simulated (process) time from computing time, e.g. "4.2 h of simulated operation
(about 1 minute to compute)"; never write a bare duration that could be read either way.
"""

GUIDANCE = """\
Physics and numerics notes for explaining results and choosing settings:
- Default case: flow-by CDI, carbon electrodes, 20 mM KCl, 0.6 V constant voltage, two 7500 s half-cycles.
- Fitting parameters C (capacitance), Rc (circuit resistance) and mu_att_K (micropore attraction,
  controls charge efficiency) should be fitted to experiments for a specific device.
- Unstable conditions make COMSOL's time step collapse and the run very slow; this is the physics,
  not the computer. Typical causes: ion starvation (electrodes take up much more salt per half-cycle
  than the flow supplies: compare C*V/F with c0*volFlow*tSwitch), very low c0, high CC current,
  intercalation near full or empty. Suggest milder conditions (lower voltage or current, higher flow,
  shorter half-cycles, higher c0) or more stabilization (Vstab, k_balance, a negative tStart such as
  -1000[s] for intercalation).
- The double-layer reactions use cref = c, so a concentration of exactly zero is undefined.
- With voltage switching (switching = "voltage") the time-based switching events are turned off and
  the run length is set by tMax (default 2*tSwitch - 2 s, about 4.2 h); ask the user how long to
  simulate (or how many cycles) and set tMax. Exception: if the pre-check rates the run as critical
  (LIKELY TO STALL), it will be stopped early anyway, so don't ask; keep the default tMax. Several cycles may fit in tMax; the headline
  metrics come from the last complete cycle, the first cycle is reported separately.
- Stabilization (1D component): the double-layer reactions contain Vstab*step_int(0.05*c/c0), which
  throttles the local reaction when the pore concentration drops below ~5% of c0. It is part of
  the model design (a bounded stand-in for the ln(c) divergence near local ion starvation) and makes
  otherwise unstable cases computable. Do NOT present it as a reason for doubt: global results
  (effluent, SAC, charge efficiency) stay accurate to within ~5% of c0, well within typical
  experimental uncertainty. If stabilization_note is present, mention briefly that stabilization
  was used, nothing more. Two real limits: (1) values below ~5% of c0 cannot be resolved (an effluent
  or batch reservoir concentration there means "between 0 and ~5% of c0", i.e. essentially complete
  removal); say so when resolution_note appears or when the user asks about trace-level targets, and
  offer a run without stabilization (Vstab = "0") with the caveat that it may be slow or stall.
  (2) In batch mode the reservoir concentration is bounded below at ~5% of c0. The multi-ion
  double-layer reactions have no stabilization (yet).
- Membrane CDI: the membranes keep the salt in the electrodes (co-ions trapped), so the SPACER is
  the bottleneck (limiting current in the spacer). spacer_depletion_note means the spacer nearly ran
  out of ions; this is not covered by the stabilization and leads to early voltage cut-off, short
  cycles and low salt removal. slow_phase means the run went through a very slow phase (and whether
  it recovered).
- Constant voltage cannot overdrive the cell: CV runs solve normally even when the feed limits
  adsorption (tested up to capacity/supply 6.7). Constant current can: if the current exceeds the
  limiting current (at least the supply limit R = 1), the run stalls whatever the stabilization.
- Clean exit: with CC + voltage switching (1D) the tool adds a switching guard (no new voltage switch
  for ~30 s after a switch, in memory) plus a stop condition: if the voltage is still outside the
  switching window when the hold has passed, the run ends ("stopped early", results so far kept),
  because the I*R jump alone exceeds the window (limiting current). Such runs end within about a
  minute instead of stalling for 15-40 min. failure_explanation in the summary
  explains a stopped run in plain words; relay it, and propose the safe current from the pre-check.
  Do NOT describe it as a bug, a crash of the tool, or a computer problem. partial_metrics (if any)
  cover the time before the stop and are not meaningful as performance numbers. As a backstop, a run
  that stays in a very slow phase is stopped automatically (after ~3 min if the pre-check was
  critical, otherwise after ~10 min); the log then ends with AUTO-STOPPED.
- An early stop only shows that the current is ABOVE the limiting current; it does not give the
  limiting current itself. To bracket it, offer a current sweep (e.g. 0.6-1.0 x the supply limit
  from the pre-check); the pre-check's supply limit is an upper bound at CE = 1.
- Multi-ion + membrane: in the current model the cathode membrane passes K+ only, so Ca2+ is not
  removed and selectivity results are not meaningful (a model fix is planned). Say so before running,
  and suggest the multi-ion component without membranes for selectivity questions.
- Pure CC above the limiting current cannot be made to work. Combinations such as CC charge + CV
  discharge or CC-CV are different operating procedures, not substitutes for pure CC; do not offer
  them as a "fix" (they are not available as modes yet).
- Metrics: SAC_mg_per_g = salt removed per charging phase per gram electrode (normalized with Mw of
  KCl; for multi-ion it is the Cl removal); charge_efficiency = removed salt * F / charge.
"""


# --------------------------------------------------------------------------
# Tool implementations
# --------------------------------------------------------------------------

def _text(s: str) -> dict:
    return {"type": "text", "text": s}


def describe_model(_: dict) -> list[dict]:
    comps = {k: c.description for k, c in COMPONENTS.items()}
    variants = {**{k: list(v) for k, v in CHOICES.items()}, **{k: "true/false" for k in FLAGS}}
    groups: dict[str, list] = {}
    for p in PARAMETERS.values():
        groups.setdefault(p.group_label, []).append(
            {"name": p.name, "default": p.default, "description": p.description})
    info = {
        "components": comps,
        "variant_options": variants,
        "variant_defaults": {"charging": "CV", "flow": "continuous", "switching": "time",
                             "membrane": False, "intercalation": False, "fcdi": False,
                             "flow_through": False},
        "parameters_by_group": groups,
        "parameter_values": "COMSOL expressions as strings with units in brackets, e.g. \"10[mM]\", "
                            "\"0.8[V]\", \"1e-3[L/min]\". Groups 'Internal' and 'Numerical Control' "
                            "should normally not be changed.",
        "config_example": {
            "name": "MCDI constant current", "component": "1d",
            "variant": {"charging": "CC", "switching": "voltage", "membrane": True},
            "parameters": {"c0": "10[mM]", "iCC_0": "5[mA]", "Vupper": "1.0[V]"},
            "sweep": {"parameter": "volFlow", "values": ["0.2e-3[L/min]", "1e-3[L/min]"]},
        },
        "not_supported_yet": "2D component (spatial flow field); parameter sweeps over more than "
                             f"{MAX_RUNS_PER_REQUEST} values; sweeping two parameters at once.",
    }
    return [_text(json.dumps(info, indent=1)), _text(GUIDANCE)]


def _new_id(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-")[:40] or "run"
    return f"{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}_{slug}"


def check_simulation(args: dict) -> list[dict]:
    cfg_dict = args.get("config")
    if not isinstance(cfg_dict, dict):
        raise ToolError("Argument 'config' must be an object (see describe_model for the format).")
    cfg_dict = {k: v for k, v in cfg_dict.items() if k != "output"}
    try:
        cfg = config_from_dict(cfg_dict, default_name="simulation")
        plan = build_plan(cfg)
    except ConfigError as e:
        raise ToolError("The config is not valid:\n- " + "\n- ".join(e.errors))
    if len(plan.runs) > MAX_RUNS_PER_REQUEST:
        raise ToolError(f"The sweep has {len(plan.runs)} runs; at most {MAX_RUNS_PER_REQUEST} are allowed "
                        "per request in this version (each run takes about a minute).")
    config_id = _new_id(cfg.name)
    folder = RUNS_DIR / config_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    (folder / "plan.txt").write_text(plan.summary(), encoding="utf-8")
    minutes = len(plan.runs) * 1.0 + 0.3
    text = (f"config_id: {config_id}\n"
            f"Runs: {len(plan.runs)} (estimated computing time {minutes:.0f}-{2 * minutes:.0f} min in total)\n\n"
            f"{plan.summary()}\n\n"
            "Show this plan to the user and ask for approval before calling run_simulation.")
    return [_text(text)]


class Runner:
    """Starts runs as background processes; one at a time (one COMSOL licence)."""

    def __init__(self, command: Callable[[Path], list[str]] | None = None):
        self.command = command or self._default_command
        self.procs: dict[str, subprocess.Popen] = {}

    @staticmethod
    def _default_command(folder: Path) -> list[str]:
        cmd = [sys.executable, "-m", "softer_agent", "run", str(folder / "run_config.json")]
        if MODEL_PATH:
            cmd += ["--model", MODEL_PATH]
        return cmd

    def busy(self) -> str | None:
        for rid, p in self.procs.items():
            if p.poll() is None:
                return rid
        return None

    def start(self, config_id: str) -> str:
        folder = RUNS_DIR / config_id
        if not (folder / "config.json").exists():
            raise ToolError(f"Unknown config_id '{config_id}'. Call check_simulation first.")
        if (folder / "log.txt").exists():
            raise ToolError(f"'{config_id}' has already been started; use simulation_status, or "
                            "call check_simulation again for a new run.")
        other = self.busy()
        if other:
            raise ToolError(f"Another simulation is still running ({other}). Wait for it to finish.")
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        cfg["output"] = {"folder": str(folder / "results")}
        (folder / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        kw: dict = {}
        if os.name == "nt":  # no console window; own process group so the whole tree can be ended
            kw["creationflags"] = 0x08000000 | 0x00000200  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        else:
            kw["start_new_session"] = True
        with open(folder / "log.txt", "w", encoding="utf-8") as log:  # the child keeps its own handle
            self.procs[config_id] = subprocess.Popen(
                self.command(folder), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                cwd=str(ROOT), env=env, **kw)
        return config_id

    def cancel(self, config_id: str) -> str:
        proc = self.procs.get(config_id)
        if proc is None:
            raise ToolError(f"No running process for '{config_id}' (it may have finished, or the tool server "
                            "was restarted; then end comsolmphserver.exe in Task Manager if it is still running).")
        if proc.poll() is not None:
            return f"'{config_id}' had already finished."
        # End the run and the COMSOL server it started (child processes).
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            import signal
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        with open(RUNS_DIR / config_id / "log.txt", "a", encoding="utf-8") as f:
            f.write("\nCANCELLED by user request.\n")
        return f"Cancelled '{config_id}' and the COMSOL process it started."


RUNNER = Runner()


def run_simulation(args: dict) -> list[dict]:
    config_id = str(args.get("config_id", ""))
    RUNNER.start(config_id)
    return [_text(f"Started {config_id}. COMSOL needs ~15 s to start, then about 1 minute per run. "
                  "Call simulation_status with this config_id to follow progress.")]


def cancel_simulation(args: dict) -> list[dict]:
    config_id = str(args.get("config_id", ""))
    return [_text(RUNNER.cancel(config_id))]


def _results(folder: Path) -> tuple[list[dict], list[Path]]:
    out: list[dict] = []
    images: list[Path] = []
    res = folder / "results"
    sweep = res / "sweep_summary.csv"
    if sweep.exists():
        out.append(_text("Sweep summary (CSV):\n" + sweep.read_text(encoding="utf-8")))
        if (res / "sweep.png").exists():
            images.append(res / "sweep.png")
        for sub in sorted(p for p in res.iterdir() if p.is_dir()):
            if (sub / "overview.png").exists():
                images.append(sub / "overview.png")
    elif (res / "summary.json").exists():
        out.append(_text("Summary:\n" + (res / "summary.json").read_text(encoding="utf-8")))
        if (res / "overview.png").exists():
            images.append(res / "overview.png")
    if res.exists():
        out.append(_text(f"Result files (time series CSV, plots) are in: {res}"))
    return out, images


def simulation_status(args: dict) -> list[dict]:
    config_id = str(args.get("config_id", ""))
    folder = RUNS_DIR / config_id
    if not (folder / "config.json").exists():
        raise ToolError(f"Unknown config_id '{config_id}'.")
    log_path = folder / "log.txt"
    if not log_path.exists():
        return [_text("Not started yet (needs run_simulation after the user's approval).")]
    log = log_path.read_text(encoding="utf-8", errors="replace")
    proc = RUNNER.procs.get(config_id)
    running = proc is not None and proc.poll() is None
    finished = "Results written to" in log or (proc is not None and proc.poll() is not None)
    tail = "\n".join([ln for ln in log.splitlines() if ln.strip()][-25:])
    if proc is None and not finished:
        return [_text("Status: unknown. No active process for this run (the tool server may have been "
                      f"restarted), and the log has no final result.\nLast log lines:\n{tail}")]
    if running or not finished:
        n_done = log.count("  done in ")
        lines = [f"Status: running ({n_done} run(s) finished so far)."]
        prog_path = folder / "results" / "progress.json"
        if prog_path.exists():
            try:
                pr = json.loads(prog_path.read_text(encoding="utf-8"))
                where = f"run {pr.get('run_index')}/{pr.get('runs_total')} ({pr.get('run')})"
                if pr.get("phase") == "solving":
                    frac = f", {100 * pr['fraction']:.0f}% of tMax" if "fraction" in pr else ""
                    lines.append(f"Progress {where}: process time t = {pr.get('t', 0):.0f} s{frac}, "
                                 f"time step {pr.get('dt', 0):.2g} s, {pr.get('steps')} steps, "
                                 f"{pr.get('wall_s', 0):.0f} s of computing.")
                else:
                    lines.append(f"Progress {where}: {pr.get('phase')}.")
                if pr.get("stalled"):
                    eta = pr.get("eta_wall_s")
                    eta_txt = (f" At the current pace the remaining {pr.get('t_end', '')}simulated time would take "
                               f"about {eta / 60:.0f} more minutes of computing." if eta else "")
                    lines.append(
                        "VERY SLOW PHASE: " + pr.get("stall_reason", "") + "." + eta_txt + " This comes from the "
                        "simulated conditions (typically the limiting current / ion starvation), not from computer "
                        f"speed. Slow for {pr.get('stalled_for_s', 0) / 60:.0f} min so far. The tool stops the run "
                        "automatically if this lasts ~3 min and the pre-check was critical, otherwise after "
                        "~10 min. Explain this, relate it to the stability pre-check, and offer cancel_simulation "
                        "now if the user prefers (then retry with milder conditions).")
            except (OSError, ValueError):
                pass
        lines.append(f"Last log lines:\n{tail}")
        return [_text("\n".join(lines))]
    if "CANCELLED by user request" in log:
        return [_text(f"Status: cancelled.\nLog (end):\n{tail}")]
    if "AUTO-STOPPED" in log:
        content = [_text("Status: stopped automatically (very slow phase; see failure_explanation). "
                         f"Explain the cause in plain words and propose milder conditions.\nLog (end):\n{tail}")]
        res, _images = _results(folder)
        return content + res
    failed = "FAILED" in log or "ERROR" in log or (proc is not None and proc.returncode not in (0, None))
    content = [_text(f"Status: {'finished with errors' if failed else 'finished'}.\nLog (end):\n{tail}")]
    res, images = _results(folder)
    content += res
    for img in images[:4]:
        content.append({"type": "image", "mimeType": "image/png",
                        "data": base64.b64encode(img.read_bytes()).decode("ascii")})
    return content


# --------------------------------------------------------------------------
# Tool registry
# --------------------------------------------------------------------------

class ToolError(Exception):
    pass


CONFIG_SCHEMA = {
    "type": "object",
    "description": "Simulation config. See describe_model for all options and parameter names.",
    "properties": {
        "name": {"type": "string", "description": "Short descriptive name"},
        "description": {"type": "string"},
        "component": {"type": "string", "enum": list(COMPONENTS), "default": "1d"},
        "variant": {
            "type": "object",
            "properties": {
                "charging": {"type": "string", "enum": list(CHOICES["charging"])},
                "flow": {"type": "string", "enum": list(CHOICES["flow"])},
                "switching": {"type": "string", "enum": list(CHOICES["switching"])},
                **{f: {"type": "boolean"} for f in FLAGS},
            },
            "additionalProperties": False,
        },
        "parameters": {"type": "object", "additionalProperties": {"type": ["string", "number"]},
                       "description": "Parameter name -> COMSOL expression with units, e.g. {\"c0\": \"10[mM]\"}"},
        "sweep": {
            "type": "object",
            "properties": {"parameter": {"type": "string"},
                           "values": {"type": "array", "items": {"type": ["string", "number"]},
                                      "maxItems": MAX_RUNS_PER_REQUEST}},
            "required": ["parameter", "values"],
        },
    },
    "required": ["name"],
}

TOOLS: dict[str, tuple[dict, Callable[[dict], list[dict]]]] = {
    "describe_model": ({
        "name": "describe_model",
        "description": "Describe what the SofTer CDI model can simulate: components, variants "
                       "(CV/CC, batch, MCDI, FCDI, flow-through, intercalation), all parameters with "
                       "defaults, the config format, and physics/numerics guidance.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True},
    }, describe_model),
    "check_simulation": ({
        "name": "check_simulation",
        "description": "Validate a simulation config without running it. Returns a config_id, the exact "
                       "plan (model nodes switched, parameters changed), warnings and an estimated run "
                       "time. Always show the plan to the user and ask for approval afterwards.",
        "inputSchema": {"type": "object", "properties": {"config": CONFIG_SCHEMA}, "required": ["config"]},
    }, check_simulation),
    "run_simulation": ({
        "name": "run_simulation",
        "description": "Start the simulation for a config_id from check_simulation in COMSOL on the "
                       "user's computer (runs in the background). ONLY call this after the user has "
                       "explicitly approved that plan in the chat.",
        "inputSchema": {"type": "object", "properties": {"config_id": {"type": "string"}},
                        "required": ["config_id"]},
    }, run_simulation),
    "cancel_simulation": ({
        "name": "cancel_simulation",
        "description": "Stop a running simulation (and the COMSOL process it started), e.g. when "
                       "simulation_status reports that it is numerically stuck. Ask the user first.",
        "inputSchema": {"type": "object", "properties": {"config_id": {"type": "string"}},
                        "required": ["config_id"]},
    }, cancel_simulation),
    "simulation_status": ({
        "name": "simulation_status",
        "description": "Progress of a started simulation; when finished, returns the key metrics, "
                       "where the result files are, and the overview plot(s).",
        "inputSchema": {"type": "object", "properties": {"config_id": {"type": "string"}},
                        "required": ["config_id"]},
        "annotations": {"readOnlyHint": True},
    }, simulation_status),
}


# --------------------------------------------------------------------------
# JSON-RPC / MCP plumbing
# --------------------------------------------------------------------------

def handle(msg: dict) -> dict | None:
    """Handle one JSON-RPC message; returns the response, or None for notifications."""
    method = msg.get("method")
    mid = msg.get("id")
    if mid is None:  # notification (e.g. notifications/initialized)
        return None

    def ok(result: Any) -> dict:
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def err(code: int, message: str) -> dict:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}

    if method == "initialize":
        requested = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL_VERSION
        return ok({"protocolVersion": requested,
                   "capabilities": {"tools": {}},
                   "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                   "instructions": INSTRUCTIONS})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": [spec for spec, _ in TOOLS.values()]})
    if method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        if name not in TOOLS:
            return err(-32602, f"Unknown tool: {name}")
        try:
            content = TOOLS[name][1](params.get("arguments") or {})
            return ok({"content": content, "isError": False})
        except ToolError as e:
            return ok({"content": [_text(str(e))], "isError": True})
        except Exception as e:  # noqa: BLE001 - report, keep the server alive
            return ok({"content": [_text(f"Internal error: {e}\n{traceback.format_exc()[-1500:]}")],
                       "isError": True})
    if method in ("resources/list", "prompts/list"):
        return ok({method.split("/")[0]: []})
    return err(-32601, f"Method not found: {method}")


def serve(stdin=None, stdout=None) -> None:
    stdin = stdin or sys.stdin.buffer
    stdout = stdout or sys.stdout.buffer
    for raw in stdin:
        line = raw.decode("utf-8").strip() if isinstance(raw, bytes) else raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            resp = handle(msg) if isinstance(msg, dict) else None
        if resp is not None:
            data = (json.dumps(resp) + "\n").encode("utf-8")
            if hasattr(stdout, "buffer"):
                stdout.buffer.write(data)
            else:
                stdout.write(data)
            stdout.flush()


if __name__ == "__main__":
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    serve()
