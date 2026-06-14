# GC-MFA — lean multi-trace GC analyzer

Analyze batches of gas chromatogram traces with a reusable integration method.

## Workflow

1. **Method Builder** — upload one representative trace (Shimadzu GCMSsolution
   ASCII export `.txt` or plain 2-column CSV/TSV). Tune the detection threshold
   in the sidebar and press **Detect peaks**. Adjust each peak's integration
   window (Left/Right, in minutes) in the table; areas update live. Label each
   peak with a compound name, functional group, and carbon number. Download the
   method as JSON.
2. **Batch Analysis** — load the method (or use the one from the builder),
   upload any number of traces, and run. Every method window is integrated as a
   fixed retention-time window on each trace (after per-trace baseline
   correction). Outputs:
   - fractions by compound (area % of total integrated area)
   - fractions by functional group
   - carbon number range per functional group (min–max + area-weighted mean)
   - raw per-peak integration data
   - Excel workbook / CSV downloads

If a peak's apex sits near a window edge in some sample, the app flags it as
possible retention-time drift — widen that window in the method.

## Run on Windows (easiest — for labmates)

1. Unzip the GC-MFA folder anywhere (e.g. your Desktop).
2. Install Python 3 once from https://www.python.org/downloads/ if you don't
   have it — tick **"Add python.exe to PATH"** in the installer.
3. Double-click **`run_gc_mfa.bat`**. The first run downloads the required
   packages into a private `.venv` folder (a few minutes, one time only);
   after that it starts instantly. Your browser opens the app automatically.
4. Keep the black console window open while using the app; close it to stop.

## Run from a terminal (any OS)

```
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- Areas are trapezoidal integrals of the baseline-corrected (rolling-minimum)
  signal. Smoothing is used for peak *detection* only, never for integration.
- Methods live in downloaded JSON files, not on the server — keep them with
  your data. Session state is per browser tab.
- For Shimadzu exports with multiple chromatogram blocks, the first TIC block
  is used automatically.
