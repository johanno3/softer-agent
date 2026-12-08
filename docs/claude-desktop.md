# Using SofTer from a Claude chat (Claude desktop app)

The folder contains a small MCP server (`softer_agent.mcp_server`) that lets a Claude chat in the Claude desktop app set up and run SofTer simulations on this computer. You describe the simulation in words; Claude writes the config, shows you the plan, and starts COMSOL only after you approve.

## One-time setup

1. In the Claude desktop app, open **Settings → Desktop app → Extensions (Manage) → Local MCP servers → Edit config**. Always use this button: it opens the file the app really reads. With the packaged Windows app this can be a file under `%LOCALAPPDATA%\Claude-Data\...\claude_desktop_config.json`, *not* the `%APPDATA%\Claude\...` file mentioned in older guides.
2. Add the `softer` entry under `mcpServers`. If the file is empty, use exactly this:

   ```json
   {
     "mcpServers": {
       "softer": {
         "command": "C:\\path\\to\\SofTer\\softer-agent\\.venv\\Scripts\\python.exe",
         "args": ["-m", "softer_agent.mcp_server"]
       }
     }
   }
   ```

   The file normally already contains the app's own settings (`"preferences"` etc.). Do not replace them: insert the `"mcpServers": {...},` block right after the first `{` (mind the comma after its closing `}`). If there is already an `mcpServers` section, add only the `"softer": {...}` block inside it. Replace `C:\\path\\to\\SofTer` with your folder. Backslashes must be doubled in JSON.
3. Save the file and **quit and restart** the Claude desktop app completely (tray icon → Quit; a computer restart also works).
4. *Local MCP servers* should now show **softer — Running**. In a chat, the five tools `describe_model`, `check_simulation`, `run_simulation`, `simulation_status`, `cancel_simulation` become available (start a new chat if an open one does not see them).

## Try it

Start a new chat and write, for example:

- "What can the SofTer model simulate?"
- "Simulate membrane CDI with constant current 5 mA at 10 mM KCl, switching between 0 and 1 V."
- "How do salt adsorption and charge efficiency change if I double and halve the flow rate?"

Claude calls `check_simulation`, shows you which nodes it switches and which parameters it changes, and asks for approval. After you say yes, it calls `run_simulation` (the desktop app may also ask you to allow the tool), then follows progress with `simulation_status` and shows the plot and key numbers.

## Stability check and stopped runs

- **Before a run**, the plan contains a *Stability check* (OK / WARNING / LIKELY TO STALL). It estimates from the parameters whether the cell risks running out of ions, e.g. for constant current the ratio R = I/(F·c0·Q) of salt removal to salt supply (R ≥ 1: the current is above what the feed can supply). Claude explains warnings and suggests a safe value before asking for approval.
- **Constant current with voltage switching** gets a switching guard: if the cell voltage is still outside the switching window shortly after a switch, the run ends early, keeps its results so far, and the summary explains why (the cell has reached the limiting current). This takes about a minute instead of a 15–40 min stall.
- **During a run**, the tool follows COMSOL's time-stepping log. If the solver keeps taking tiny steps with almost no progress, `simulation_status` reports a *very slow phase* and why; Claude offers `cancel_simulation`, which also ends the COMSOL server process. As a backstop the run is stopped automatically after 3 min (if the pre-check was critical) or 10 min.
- **After a run**, the lowest salt concentration inside the electrodes and in the whole cell is reported, with notes when the model's stabilization was used, when the spacer ran nearly out of ions (MCDI), or when the effluent fell below ~5% of the feed.

## Where things are

Each request gets a folder in `softer-agent\agent_runs\<date-time>_<name>\`:

| File | Contents |
|---|---|
| `config.json` | The config Claude wrote |
| `plan.txt` | Exact node switches and parameters |
| `log.txt` | Output of the COMSOL run |
| `results\` | `timeseries.csv`, `summary.json`, `overview.png` (sweeps: one subfolder per value plus `sweep_summary.csv`, `sweep.png`) |

## Limits of this first version

- 1D components only (single salt and multi-ion); at most 6 runs per request; one simulation at a time.
- Each run takes about a minute of computing plus ~15 s for COMSOL to start.
- The original `SofTer.mph` is never changed.

## Troubleshooting

- **"No servers added" after a restart:** the block is probably in a different copy of the config file. Open it with the **Edit config** button and check it is there.
- **softer listed but not running, or not in the chat:** check the JSON (doubled backslashes, commas) and that the path to `python.exe` exists; use **View logs** under Local MCP servers for start-up errors; restart the app fully.
- **A run fails:** ask Claude to show `simulation_status`; the full COMSOL message is in `log.txt` of that run.
- Test the server by hand in PowerShell (it waits silently for input; stop with Ctrl+C):
  `.venv\Scripts\python -m softer_agent.mcp_server`
