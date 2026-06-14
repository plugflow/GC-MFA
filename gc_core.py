"""GC-MFA core: trace parsing, peak detection, integration, method I/O, aggregation.

Importable without Streamlit so the pipeline can be tested from a plain REPL.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.ndimage import minimum_filter1d
from scipy.signal import find_peaks, peak_widths, savgol_filter

METHOD_FORMAT = "gc-mfa-method"
METHOD_VERSION = 1

DEFAULT_DETECTION = {
    "threshold_pct": 1.0,       # min peak height, % of tallest signal
    "prominence_pct": 0.5,      # min prominence, % of tallest signal
    "rel_height": 0.95,         # boundary position (1.0 = peak base)
    "smooth_window": 11,        # Savitzky-Golay window (points, odd)
    "baseline_window_pct": 5.0, # rolling-minimum window, % of trace length
}

PEAK_FIELDS = ["rt", "left", "right", "ignore", "compound", "group", "carbon_number", "notes"]

# Apex closer than this fraction of the window span to either bound is
# flagged as possible retention-time drift out of the window.
EDGE_FRACTION = 0.10


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def parse_shimadzu_ascii(text: str):
    """Parse a GCMSsolution ASCII export.

    Returns (time, intensity, sample_name_or_None). Picks the first
    [MS Chromatogram] block whose channel ends in "TIC"; falls back to the
    first block with data. Uses the Absolute Intensity column.
    """
    sample_name = None
    blocks = []          # each: {"channel": str, "rows": [(t, y), ...]}
    current = None
    in_data = False

    for line in text.splitlines():
        if line.startswith("["):
            if line.startswith("[MS Chromatogram]"):
                current = {"channel": "", "rows": []}
                blocks.append(current)
            else:
                current = None
            in_data = False
            continue
        if sample_name is None and line.startswith("Sample Name\t"):
            sample_name = line.split("\t", 1)[1].strip() or None
            continue
        if current is None:
            continue
        if in_data:
            parts = line.split("\t")
            if len(parts) >= 2:
                try:
                    current["rows"].append((float(parts[0]), float(parts[1])))
                except ValueError:
                    pass
        elif line.startswith("m/z"):
            current["channel"] = line.split("\t", 1)[1].strip() if "\t" in line else ""
        elif line.startswith("Ret.Time"):
            in_data = True

    blocks = [b for b in blocks if b["rows"]]
    if not blocks:
        raise ValueError("No [MS Chromatogram] data found in Shimadzu file.")
    chosen = next((b for b in blocks if b["channel"].upper().endswith("TIC")), blocks[0])
    arr = np.asarray(chosen["rows"], dtype=float)
    return arr[:, 0], arr[:, 1], sample_name


def parse_simple_csv(text: str):
    """Parse a plain 2-column (time, intensity) file.

    Sniffs the separator among tab/comma/semicolon and starts at the first
    line whose first two fields are numeric, so junk headers are tolerated.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    sep = start = None
    for i, ln in enumerate(lines):
        for cand in ("\t", ",", ";"):
            parts = [p.strip() for p in ln.split(cand)]
            if len(parts) >= 2:
                try:
                    float(parts[0]), float(parts[1])
                except ValueError:
                    continue
                sep, start = cand, i
                break
        if sep is not None:
            break
    if sep is None:
        raise ValueError("No two-column numeric data found.")
    rows = []
    for ln in lines[start:]:
        parts = [p.strip() for p in ln.split(sep)]
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0], arr[:, 1]


def load_trace(filename: str, raw: bytes):
    """Dispatch to the right parser. Returns (time, intensity, label) sorted and finite."""
    text = _decode(raw)
    stem = Path(filename).stem
    if "[MS Chromatogram]" in text:
        time, intensity, sample_name = parse_shimadzu_ascii(text)
        label = sample_name or stem
    else:
        time, intensity = parse_simple_csv(text)
        label = stem
    time = np.asarray(time, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    mask = np.isfinite(time) & np.isfinite(intensity)
    time, intensity = time[mask], intensity[mask]
    order = np.argsort(time, kind="stable")
    time, intensity = time[order], intensity[order]
    if time.size < 5:
        raise ValueError(f"Only {time.size} usable data points in '{filename}'.")
    return time, intensity, label


# --------------------------------------------------------------------------
# Signal processing & peak detection
# --------------------------------------------------------------------------

def baseline_correct(intensity: np.ndarray, window_pct: float):
    """Rolling-minimum baseline subtraction. Returns (corrected, baseline)."""
    size = max(3, int(round(intensity.size * window_pct / 100.0)))
    baseline = minimum_filter1d(intensity, size=size, mode="nearest")
    return intensity - baseline, baseline


def _smooth(signal: np.ndarray, window: int) -> np.ndarray:
    window = max(5, int(window) | 1)  # force odd, >= 5
    if signal.size <= window:
        return signal.copy()
    return savgol_filter(signal, window, 3)


def empty_peaks() -> pd.DataFrame:
    df = pd.DataFrame(columns=PEAK_FIELDS)
    return normalize_peaks(df)


def normalize_peaks(df: pd.DataFrame, sort: bool = True) -> pd.DataFrame:
    """Coerce a peak table to canonical columns/dtypes.

    sort=False preserves row order — used for in-place table edits so rows
    don't jump around (and so the editor widget's state stays valid).
    """
    src = df if df is not None else pd.DataFrame()
    out = pd.DataFrame(index=src.index)
    def col_series(name, default):
        if name in src.columns:
            return src[name]
        return pd.Series([default] * len(src), index=src.index)

    for col in ("rt", "left", "right"):
        out[col] = pd.to_numeric(col_series(col, np.nan), errors="coerce").astype("float64")
    out["ignore"] = col_series("ignore", False).astype("object").fillna(False).astype(bool)
    for col in ("compound", "group", "notes"):
        out[col] = col_series(col, "").astype("object").fillna("").astype(str)
    out["carbon_number"] = pd.to_numeric(col_series("carbon_number", np.nan), errors="coerce").astype("Float64")
    out = out[PEAK_FIELDS]
    if sort:
        out = out.sort_values("left", na_position="last", kind="stable")
    return out.reset_index(drop=True)


def detect_peaks(time: np.ndarray, corrected: np.ndarray, params: dict) -> pd.DataFrame:
    """Detect peaks on the smoothed corrected signal; return a fresh peak table."""
    smoothed = _smooth(corrected, params["smooth_window"])
    top = float(smoothed.max(initial=0.0))
    if top <= 0:
        return empty_peaks()
    idx, _ = find_peaks(
        smoothed,
        height=top * float(params["threshold_pct"]) / 100.0,
        prominence=top * float(params["prominence_pct"]) / 100.0,
    )
    if idx.size == 0:
        return empty_peaks()
    _, _, left_ips, right_ips = peak_widths(smoothed, idx, rel_height=float(params["rel_height"]))
    pos = np.arange(time.size)
    lefts = np.interp(left_ips, pos, time)
    rights = np.interp(right_ips, pos, time)
    apex = time[idx]
    # Clip overlapping bounds at the midpoint between adjacent apexes (fused peaks).
    for j in range(idx.size):
        if j > 0:
            lefts[j] = max(lefts[j], (apex[j - 1] + apex[j]) / 2.0)
        if j + 1 < idx.size:
            rights[j] = min(rights[j], (apex[j] + apex[j + 1]) / 2.0)
    df = pd.DataFrame({
        "rt": np.round(apex, 3),
        "left": np.round(lefts, 3),
        "right": np.round(rights, 3),
    })
    return normalize_peaks(df)


def suggest_window(time, corrected, smooth_window, rt,
                   max_half_width=1.0, min_half_width=0.02):
    """Suggest (apex_rt, left, right) for a manually added peak near `rt`.

    Snaps to the tallest point of the smoothed signal close to the requested
    RT, then walks each flank down to the nearest valley. The walk tolerates
    noise ripple: it only stops once the signal rebounds by 15% of the drop
    from the apex. Half-widths are clamped to [min_half_width, max_half_width]
    minutes so windows on noisy baselines stay usable.
    """
    k = int(np.clip(np.searchsorted(time, rt), 1, time.size - 2))
    smoothed = _smooth(corrected, smooth_window)
    lo, hi = max(0, k - 15), min(time.size, k + 16)
    k = lo + int(np.argmax(smoothed[lo:hi]))
    apex = smoothed[k]

    def walk(step):
        i = valley = k
        low = apex
        while 0 < i + step < time.size - 1 and abs(time[i + step] - time[k]) <= max_half_width:
            i += step
            if smoothed[i] < low:
                low, valley = smoothed[i], i
            elif apex > low and smoothed[i] > low + 0.15 * (apex - low):
                break
        return valley

    apex_rt = float(time[k])
    left = min(float(time[walk(-1)]), apex_rt - min_half_width)
    right = max(float(time[walk(+1)]), apex_rt + min_half_width)
    return apex_rt, max(left, float(time[0])), min(right, float(time[-1]))


# --------------------------------------------------------------------------
# Integration
# --------------------------------------------------------------------------

def integrate_window(time: np.ndarray, corrected: np.ndarray, left: float, right: float) -> dict:
    """Trapezoidal area of the corrected signal between two retention times.

    Single source of truth for areas — used by both the Method Builder and
    batch analysis. Also reports the apex found inside the window and whether
    it sits within EDGE_FRACTION of a bound (possible RT drift).
    """
    bad = dict(area=0.0, apex_rt=np.nan, apex_height=0.0, apex_at_edge=False)
    if not (np.isfinite(left) and np.isfinite(right)) or right <= left:
        return bad
    i0 = np.searchsorted(time, left, side="left")
    i1 = np.searchsorted(time, right, side="right")
    seg_t, seg_y = time[i0:i1], corrected[i0:i1]
    if seg_t.size < 2:
        return bad
    area = max(float(trapezoid(seg_y, seg_t)), 0.0)
    k = int(np.argmax(seg_y))
    apex_rt, apex_height = float(seg_t[k]), float(seg_y[k])
    margin = EDGE_FRACTION * (right - left)
    at_edge = (apex_rt - left) < margin or (right - apex_rt) < margin
    return dict(area=area, apex_rt=apex_rt, apex_height=apex_height, apex_at_edge=at_edge)


def peak_display_names(peaks: pd.DataFrame) -> list[str]:
    """Compound name per peak, falling back to 'Peak n (RT x.xx)' for unlabeled rows."""
    names = []
    for i, (_, row) in enumerate(peaks.iterrows(), start=1):
        name = str(row["compound"]).strip()
        if not name:
            rt = row["rt"]
            name = f"Peak {i} (RT {rt:.2f})" if np.isfinite(rt) else f"Peak {i}"
        names.append(name)
    return names


def analyze_trace(time, intensity, sample: str, peaks: pd.DataFrame, baseline_window_pct: float) -> pd.DataFrame:
    """Fixed-window integration of every method peak on one trace (long format)."""
    corrected, _ = baseline_correct(intensity, baseline_window_pct)
    names = peak_display_names(peaks)
    rows = []
    for i, ((_, p), name) in enumerate(zip(peaks.iterrows(), names), start=1):
        res = integrate_window(time, corrected, p["left"], p["right"])
        cn = p["carbon_number"]
        rows.append({
            "sample": sample,
            "peak": i,
            "compound": name,
            "group": str(p["group"]).strip() or "Ungrouped",
            "carbon_number": float(cn) if pd.notna(cn) else np.nan,
            "left": p["left"],
            "right": p["right"],
            "apex_rt": res["apex_rt"],
            "area": res["area"],
            "apex_at_edge": res["apex_at_edge"],
        })
    df = pd.DataFrame(rows)
    total = df["area"].sum()
    df["area_pct"] = df["area"] / total * 100.0 if total > 0 else 0.0
    return df


# --------------------------------------------------------------------------
# Method I/O
# --------------------------------------------------------------------------

def method_to_json(detection: dict, peaks: pd.DataFrame, source_trace: str) -> str:
    payload = []
    for _, p in peaks.iterrows():
        cn = p["carbon_number"]
        payload.append({
            "rt": None if pd.isna(p["rt"]) else round(float(p["rt"]), 4),
            "left": None if pd.isna(p["left"]) else round(float(p["left"]), 4),
            "right": None if pd.isna(p["right"]) else round(float(p["right"]), 4),
            "ignore": bool(p["ignore"]),
            "compound": str(p["compound"]).strip(),
            "group": str(p["group"]).strip(),
            "carbon_number": None if pd.isna(cn) else int(cn),
            "notes": str(p["notes"]).strip(),
        })
    doc = {
        "format": METHOD_FORMAT,
        "version": METHOD_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_trace": source_trace,
        "detection": {k: detection.get(k, v) for k, v in DEFAULT_DETECTION.items()},
        "peaks": payload,
    }
    return json.dumps(doc, indent=2)


def method_from_json(text: str) -> dict:
    doc = json.loads(text)
    if doc.get("format") != METHOD_FORMAT:
        raise ValueError("Not a GC-MFA method file (missing/incorrect 'format' field).")
    if doc.get("version") != METHOD_VERSION:
        raise ValueError(f"Unsupported method version {doc.get('version')!r} (expected {METHOD_VERSION}).")
    detection = {**DEFAULT_DETECTION, **(doc.get("detection") or {})}
    detection = {k: detection[k] for k in DEFAULT_DETECTION}
    peaks = normalize_peaks(pd.DataFrame(doc.get("peaks") or [], columns=PEAK_FIELDS))
    return {
        "detection": detection,
        "peaks": peaks,
        "source_trace": str(doc.get("source_trace") or ""),
    }


# --------------------------------------------------------------------------
# Batch aggregation & exports
# --------------------------------------------------------------------------

def batch_tables(raw: pd.DataFrame):
    """From the long per-peak table, build (compound_fractions, group_fractions, carbon_ranges).

    Wide tables preserve upload order for samples and method order for columns.
    """
    samples = list(dict.fromkeys(raw["sample"]))
    compounds = list(dict.fromkeys(raw["compound"]))
    groups = list(dict.fromkeys(raw["group"]))

    comp = (raw.pivot_table(index="sample", columns="compound", values="area_pct", aggfunc="sum")
            .reindex(index=samples, columns=compounds))
    grp = (raw.pivot_table(index="sample", columns="group", values="area_pct", aggfunc="sum")
           .reindex(index=samples, columns=groups))
    comp.index.name = grp.index.name = "sample"

    sub = raw[raw["carbon_number"].notna() & (raw["area"] > 0)]
    if sub.empty:
        carbon = pd.DataFrame(columns=["sample", "group", "C min", "C max",
                                       "Area-weighted mean C", "Peaks counted"])
    else:
        recs = []
        for (sample, group), g in sub.groupby(["sample", "group"], sort=False):
            recs.append({
                "sample": sample,
                "group": group,
                "C min": int(g["carbon_number"].min()),
                "C max": int(g["carbon_number"].max()),
                "Area-weighted mean C": float((g["carbon_number"] * g["area"]).sum() / g["area"].sum()),
                "Peaks counted": int(len(g)),
            })
        carbon = pd.DataFrame(recs)
    return comp, grp, carbon


def excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Write {sheet_name: DataFrame} to a single .xlsx workbook in memory."""
    import io
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
    return buf.getvalue()
