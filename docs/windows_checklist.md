# Windows check for v0.4 (about 35 minutes, plus the downloads)

Use a BIDMC CSV (`bidmc_01_Signals.csv`) and any short file of your own.

| # | Do | Expect |
|---|---|---|
| 1 | Double-click `setup.bat` | Every model is downloaded or reported with a clear reason; the ONNX exports print a difference of about 1e-6; self-test lists nine models `ok` with their device and speed; ends with "Done"; shortcuts on desktop and Start menu |
| 2 | `setup.bat --zhu --capnobase <CapnoBase folder>` | "Matches Track 1 (27,661 cycles …)"; `Zhu DCT ok` in the self-test |
| 3 | `run_tests.bat` with `set BIDMC_DIR=…\bidmc_csv` first | All tests pass (the Track 1 test takes about 6 minutes) |
| 4 | Start the app from the shortcut | Window opens in 1–2 s; the dots turn green one by one (template and Zhu DCT first, RDDM and PPGFlowECG last); Run all is disabled with tooltip "Drop a PPG file first" |
| 5 | Drop `bidmc_01_Signals.csv` on the PPG tab | Spinner "Adjusting data to preferred format…"; pop-up "Long file" → *Use the first 2 minutes*; file card: 125 Hz (time column) → 128 Hz; True ECG tab fills itself from column II with a side notification |
| 6 | Run all | Traces appear model by model, fastest first; generation times on the rows and plots; metrics drawer opens with nine rows; both tabs filled, best values bold |
| 7 | Show 5 s from 30 s; scroll, drag, double-click on the plot | Window follows; double-click returns to 30–35 s; status bar reads time and value |
| 8 | ⚙ → untick each option | Traces shift / R-peak lines disappear / filtering changes, no error |
| 9 | ✕ on the True ECG card, Run all | No ECG row; side notification "No true ECG given"; Errors tab shows the message |
| 10 | Drop a file shorter than 10 s | Big central pop-up "File too short"; the previous file stays |
| 11 | Drop a one-column CSV without a rate | Rate question; answer 125; next file from the same folder is not asked again |
| 12 | `.venv\Scripts\python -m studio.cli <bidmc_01> --ecg same --full` | Template row: 1.21 / 0.988 / 0.920; CLEP-GAN row: 0.78 / 0.991 / 0.965 (heart-rate error, R-peak F1 dc, beat shape r) |
| 13 | `setup.bat --list` | Nine models, flags, sizes, device and "10 s of PPG in" for each |
| 14 | Drop `examples\bidmc_45_ppg_ecg_90s.npz`, Run all, then 💾 → option 1, choose a folder, Export | Side notification "Exported" with *Open folder*; a PNG of the plots (same window and rows as on screen) and a TXT with both tables |
| 15 | 💾 → option 4 | One `.npz` per model with `ecg` and `fs` = 125; the TXT again |
| 16 | Ctrl+S | The last export is written again into the same folder |
| 17 | ✕ on the PPG card, then drop `bidmc_45_ppg_ecg_90s.npz` again | Pop-up "Saved results" → *Show the saved results*: all traces and the metrics at once, no run |
| 18 | File → Recent | The entries run so far; picking one shows it |
| 19 | Drop `examples\bidmc_16_ppg_windows_4s_125Hz.npy`, tick *Windows are separate recordings*, Run all | "30 separate recordings" on the card, orange lines every 4 s in the plots |
| 20 | Settings → Clear cache | Confirmation, then the status bar shows "Cache: 0 B" |
| 21 | ➕ in the Input panel | Warning with the minutes per hour of recording; *Choose folder and continue* → folder picker; orange *Large-file mode* banner, limits 2 h · 500 MB |
| 22 | Drop `<data>\bidmc_01_Signals.csv` (8 min) | Status bar shows the estimate; the first 60 s run as a preview (PPG row: *preview 60 s*); then the strip with progress, time left and a red Abort; one progress bar per model |
| 23 | Wait for the end | Side notification *Whole file reconstructed* with *Open folder*: one `…_whole_ecg_<model>.csv` per model (8 min, 125 Hz) and the TXT |
| 24 | Drop it again, then Abort → *Abort* | *Aborted*; no partial files left in the folder |
| 25 | ⇆ → pick an earlier entry | Two columns of plots, current on the left; the drawer has a third tab *Both entries*; ✕ closes it |
| 26 | Settings → *Keep models ready after closing*, close the window | A tray icon "PPG2ECG Studio engine: N models ready"; starting the app again shows every dot green within about 2 s |
| 27 | Tray icon → *Stop the engine* | The icon disappears; the next start loads the models again |
| 28 | `setup.bat --add-model models\_example` (after giving it a real adapter) | The checks table; *Added* or *Refused* with the reason |
