# softer-agent

Describe a capacitive deionization (CDI) simulation in words, and let Claude set up and run the [SofTer](https://github.com/johanno3/softer-cdi-comsol) COMSOL model for you.

softer-agent has two layers:

1. **A Python tool** that runs SofTer from a short config file instead of switching nodes by hand in COMSOL. It checks the config, shows exactly which model nodes and parameters it will change, runs the study in COMSOL, and writes the time series (CSV), key numbers (salt adsorption capacity, charge efficiency) and an overview plot.
2. **A connection to the Claude desktop app** (a small local MCP server). You describe the simulation in a chat; Claude writes the config, shows you the plan, and starts COMSOL on your computer only after you approve.

The original `SofTer.mph` is never overwritten. COMSOL runs on your own computer with your own licence.

**Version 0.1 supports the 1D components** (single salt K+/Cl-, and multi-ion K+/Ca2+/Cl-). The 2D component comes later.

## Requirements

- Windows (tested), COMSOL 6.3 with the Electrochemistry Module (or another module with *Tertiary Current Distribution, Nernst–Planck*) and a local licence.
- Python 3.9 or newer.
- The SofTer model repository [softer-cdi-comsol](https://github.com/johanno3/softer-cdi-comsol), cloned **next to** this folder:

  ```
  SofTer\
    softer-cdi-comsol\     model\SofTer.mph
    softer-agent\          this repository
  ```

  (Or pass `--model path\to\SofTer.mph`.)

## One-time setup (Windows)

Open **PowerShell** and run these lines one at a time:

```powershell
cd path\to\SofTer          # for example C:\Users\<you>\Documents\SofTer
git clone https://github.com/johanno3/softer-cdi-comsol.git
git clone https://github.com/johanno3/softer-agent.git
cd softer-agent

# 1. Create a private Python environment in the folder .venv
python -m venv .venv

# 2. Install this tool and its dependencies (mph, numpy, matplotlib)
.venv\Scripts\python -m pip install -e .

# 3. Offline self-test: checks the tool against SofTer.java (takes a second)
.venv\Scripts\python -m unittest discover -s tests
```

Step 3 should end with `OK`.

> Every command below starts with `.venv\Scripts\python`. That runs the Python inside `.venv`, so you never need to "activate" anything.

## Use it from a Claude chat

See [docs/claude-desktop.md](docs/claude-desktop.md): connect the included MCP server to the Claude desktop app, then describe simulations in words, for example *"Simulate membrane CDI with constant current 2 mA at 5 mM KCl, switching between 0 and 1 V."*

## First COMSOL test

```powershell
.venv\Scripts\python -m softer_agent inspect
```

This starts COMSOL in the background (no window opens), loads `..\softer-cdi-comsol\model\SofTer.mph` and checks that every node the tool may switch exists. It should end with `All nodes found.` If COMSOL is not found, add `--comsol-version 6.3`.

## Running simulations from config files

```powershell
# See what a config will do, without running anything
.venv\Scripts\python -m softer_agent check examples\01_default_1d.toml

# Run it
.venv\Scripts\python -m softer_agent run examples\01_default_1d.toml
```

Results go to `results\<date-time>_<name>\`:

| File | Contents |
|---|---|
| `plan.txt` | The exact switches and parameters used, and the stability check |
| `timeseries.csv` | Time, effluent concentration, current, voltage, cumulative removal and charge, lowest concentration in the electrodes and in the cell |
| `summary.json` | Salt adsorption capacity (SAC), charge efficiency, notes on low concentrations, and an explanation if the run stopped early |
| `overview.png` | Four-panel plot of the run |
| `sweep_summary.csv`, `sweep.png` | For sweeps: one row per value |

Other commands:

```powershell
.venv\Scripts\python -m softer_agent params          # list all parameters and defaults
.venv\Scripts\python -m softer_agent run FILE --cores 4
```

## Writing a config

Configs are [TOML](https://toml.io) files; copy one from `examples\` and edit it.

```toml
name = "MCDI constant current"
component = "1d"            # "1d" (K+/Cl-) or "multi_ion" (K+, Ca2+, Cl-)

[variant]                   # leave out anything you want at its default
charging = "CC"             # "CV" (default) or "CC"
flow = "continuous"         # "continuous" (default) or "batch"
switching = "voltage"       # "time" (default) or "voltage" (Vupper/Vlower)
membrane = true             # MCDI
intercalation = false
fcdi = false                # needs parameters.volFlow_fcdi > 0
flow_through = false        # sets isFlowThrough = 1 automatically

[parameters]                # COMSOL expressions, with units in [brackets]
c0 = "10[mM]"
iCC_0 = "5[mA]"
Vupper = "1.0[V]"

[sweep]                     # optional: one run per value
parameter = "volFlow"
values = ["0.2e-3[L/min]", "1e-3[L/min]"]

[output]                    # optional
folder = "results/my_run"   # default: results/<date-time>_<name>
save_model = false          # true saves a configured copy of the .mph per run
```

`check` catches typos ("Unknown parameter 'muattK'. Did you mean mu_att_K?"), invalid combinations and missing settings (FCDI without slurry flow) before COMSOL starts. It also warns about combinations that were not benchmarked in the SofTer paper.

## Stability: early warning and clean exit

Some operating conditions are physically impossible to sustain, for example a constant current above what the feed can supply (the limiting current). In COMSOL such runs used to crawl for 15–40 minutes without a useful result. softer-agent handles them in layers:

- **Pre-check (before the run, no COMSOL):** the parameters are evaluated in Python and turned into indicators of ion starvation, e.g. for constant current the ratio R = I/(F·c0·Q) of salt removal to salt supply. The plan shows *OK*, *WARNING* or *LIKELY TO STALL* with an explanation and a safe value. Thresholds were calibrated with MCDI runs.
- **Switching guard (constant current with voltage switching, 1D):** after each voltage switch the next switch is held back for up to 30 s, and the run is stopped if the cell voltage is still outside the switching window after that. Then the voltage jump at a switch (about 2·I·R) alone exceeds the window: the cell has run out of ions. The run ends within about a minute of computing, keeps its results so far, and `summary.json` explains why. The guard is added in memory only; healthy runs are unchanged.
- **Watchdog (during the run):** COMSOL's time-stepping log is followed live. A long run of tiny time steps with almost no progress is reported as a *very slow phase*, with an estimate of the remaining time. As a backstop, such a run is stopped automatically after 3 minutes if the pre-check was critical, otherwise after 10 minutes.
- **After the run:** the lowest salt concentration inside the electrodes and in the whole cell is reported, with notes when the model's built-in stabilization was used, when the spacer ran nearly out of ions (MCDI), or when the effluent fell below what the stabilized model resolves (~5% of the feed).

The `tools\` folder holds the experiment scripts used to calibrate these thresholds.

## How it works

| File | Role |
|---|---|
| `src/softer_agent/catalog.py` | Every switchable node (exact COMSOL path + expected label) and every parameter, read from `SofTer.java` |
| `src/softer_agent/config.py` | Reads configs, validates them, and turns them into a plan |
| `src/softer_agent/stability.py` | Parameter evaluator, pre-check, watchdog, switching guard settings, failure explanations |
| `src/softer_agent/comsol.py` | The only part that talks to COMSOL (through [MPh](https://mph.readthedocs.io)), including the selection guard and the switching guard |
| `src/softer_agent/runner.py` | Runs a config end to end and writes the results and notes |
| `src/softer_agent/results.py` | Metrics, CSV and plots |
| `src/softer_agent/mcp_server.py` | The MCP server for the Claude desktop app |
| `tests/` | Offline tests: catalog against `SofTer.java`, pre-check and watchdog against real COMSOL step logs, MCP server |

Before switching anything, the tool checks each node's label in the loaded model. If the model has changed, it stops with a clear message instead of switching the wrong node. It only toggles nodes whose state must change and restores any domain selections COMSOL drops while switching (a known COMSOL behaviour). After you edit SofTer in COMSOL, re-export `SofTer.java` and run the tests.

### Differences from `docs/configuration.md` of the model

The multi-ion component's labels differ from the guide in two places. The tool handles both:

- For flow-through CDI in the multi-ion component, the tool also switches off the flow-by node (labelled just **Flow**, without a tag) and the flow-by effluent probes **effluent_K/Ca/Cl**. Those probes share their names with the `_ft` probes, so leaving both sets on would clash.
- **Variables intercalation** is active by default in the multi-ion component but not in the 1D one. The tool leaves it as saved.

## Metrics

- **SAC** (mg/g): salt removed per charging phase per gram of electrode. Removal is normalized with `Mw` (KCl) and `mass`, as in the model. With several cycles the headline values come from the last complete cycle; the first cycle is reported separately.
- **Charge efficiency**: removed salt × F divided by the charge passed in the same charging phase. For multi-ion runs, both use Cl removal, and the Ca/K molar removal ratio is also reported.

## Licence and citation

The code in this repository is released under the [MIT licence](LICENSE). The SofTer model itself is licensed separately (CC BY 4.0); if you use it in your work, please cite it as described in the [softer-cdi-comsol](https://github.com/johanno3/softer-cdi-comsol) repository.
