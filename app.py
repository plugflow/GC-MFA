"""GC-MFA — lean multi-trace gas chromatogram analyzer (Streamlit UI)."""

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import gc_core as core

st.set_page_config(page_title="GC-MFA", page_icon="🧪", layout="wide")

WINDOW_FILL = "rgba(255, 160, 40, 0.18)"
WINDOW_LINE = "rgba(255, 140, 0, 0.55)"
IGNORED_FILL = "rgba(140, 140, 140, 0.12)"
IGNORED_LINE = "rgba(140, 140, 140, 0.45)"


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------

def init_state():
    ss = st.session_state
    ss.setdefault("peaks", core.empty_peaks())
    ss.setdefault("trace", None)             # (time, raw_intensity, label)
    ss.setdefault("trace_file_id", None)
    ss.setdefault("method_file_id", None)
    ss.setdefault("confirm_redetect", False)
    ss.setdefault("batch", None)
    for key, val in core.DEFAULT_DETECTION.items():
        ss.setdefault(key, val)
    # Detection params loaded from a method file must be applied before the
    # sidebar widgets are instantiated, hence this pending hand-off.
    pending = ss.pop("pending_detection", None)
    if pending:
        for key, val in pending.items():
            ss[key] = val


def current_params() -> dict:
    return {k: st.session_state[k] for k in core.DEFAULT_DETECTION}


# --------------------------------------------------------------------------
# Shared UI pieces
# --------------------------------------------------------------------------

def sidebar_params():
    sb = st.sidebar
    sb.title("Peak detection")
    sb.slider("Peak threshold (% of tallest signal)", 0.05, 20.0, step=0.05,
              key="threshold_pct",
              help="Peaks shorter than this are ignored. This is the main knob.")
    sb.slider("Prominence (% of tallest signal)", 0.0, 10.0, step=0.05,
              key="prominence_pct",
              help="How much a peak must stand out from its surroundings. "
                   "Raise it to suppress shoulders and ripple.")
    sb.slider("Boundary position (1.0 = peak base)", 0.80, 0.999, step=0.001,
              key="rel_height",
              help="Where the initial integration window edges are placed on each "
                   "peak's flanks. Closer to 1.0 = wider windows.")
    with sb.expander("Advanced"):
        st.number_input("Smoothing window (points, odd)", 5, 101, step=2,
                        key="smooth_window",
                        help="Savitzky-Golay smoothing used for detection only; "
                             "areas are always integrated on the unsmoothed signal.")
        st.number_input("Baseline window (% of trace)", 0.5, 50.0, step=0.5,
                        key="baseline_window_pct",
                        help="Rolling-minimum window for baseline subtraction.")


def trace_figure(time, signal, label, peaks=None, raw=None, height=460):
    """Chromatogram with shaded integration windows and numbered apex markers."""
    fig = go.Figure()
    if raw is not None:
        fig.add_scatter(x=time, y=raw, name="raw signal",
                        line=dict(width=1, color="rgba(150,150,150,0.6)"))
    fig.add_scatter(x=time, y=signal, name="signal (baseline-corrected)",
                    line=dict(width=1.2, color="#1f77b4"))
    if peaks is not None and len(peaks):
        names = core.peak_display_names(peaks)
        xs, ys, texts, hovers, colors = [], [], [], [], []
        for i, (_, p) in enumerate(peaks.iterrows()):
            ignored = bool(p.get("ignore", False))
            left, right = p["left"], p["right"]
            if np.isfinite(left) and np.isfinite(right) and right > left:
                fig.add_vrect(x0=left, x1=right,
                              fillcolor=IGNORED_FILL if ignored else WINDOW_FILL,
                              line_width=1,
                              line_color=IGNORED_LINE if ignored else WINDOW_LINE)
            rt = p["rt"]
            if np.isfinite(rt):
                k = int(np.searchsorted(time, rt))
                k = min(max(k, 0), len(time) - 1)
                xs.append(time[k])
                ys.append(signal[k])
                texts.append(str(i + 1))
                colors.append("#8c8c8c" if ignored else "#d62728")
                area_pct = p.get("area_pct", np.nan)
                pct_txt = f"{area_pct:.2f}%" if np.isfinite(area_pct) else "–"
                tag = " (ignored)" if ignored else ""
                hovers.append(f"#{i + 1}  {names[i]}{tag}<br>RT {rt:.3f} min<br>"
                              f"window {left:.3f}–{right:.3f}<br>area {pct_txt}")
        if xs:
            fig.add_scatter(x=xs, y=ys, mode="markers+text", text=texts,
                            textposition="top center", textfont=dict(size=9),
                            marker=dict(symbol="triangle-down", size=8, color=colors),
                            hovertext=hovers, hoverinfo="text", name="peaks")
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        title=dict(text=label, font=dict(size=14)),
        xaxis_title="Retention time (min)", yaxis_title="Intensity",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    )
    return fig


def file_id(uploaded) -> str:
    return f"{uploaded.name}:{uploaded.size}"


def slug(name: str) -> str:
    return re.sub(r"[^\w\-.]+", "_", name.strip()) or "gc-method"


# --------------------------------------------------------------------------
# Tab 1 — Method Builder
# --------------------------------------------------------------------------

def run_detection(params):
    time, raw, _ = st.session_state.trace
    corrected, _ = core.baseline_correct(raw, params["baseline_window_pct"])
    st.session_state.peaks = core.detect_peaks(time, corrected, params)
    st.session_state.confirm_redetect = False
    st.session_state.pop("peak_editor", None)


def compute_live_areas(peaks, time, corrected):
    """Areas/apexes for the current (possibly hand-edited) bounds.

    Area % is computed over non-ignored peaks only; ignored rows get NaN.
    """
    results = [core.integrate_window(time, corrected, p["left"], p["right"])
               for _, p in peaks.iterrows()]
    areas = np.array([r["area"] for r in results], dtype=float)
    active = ~peaks["ignore"].to_numpy(dtype=bool)
    total = areas[active].sum()
    pct = np.where(active, areas / total * 100.0, np.nan) if total > 0 else np.full_like(areas, np.nan)
    apex_rts = np.array([r["apex_rt"] for r in results], dtype=float)
    return areas, pct, apex_rts


def render_builder():
    ss = st.session_state
    up_col, method_col = st.columns(2)
    trace_file = up_col.file_uploader(
        "GC trace — Shimadzu ASCII export (.txt) or 2-column CSV/TSV",
        type=["txt", "csv", "tsv"], key="builder_trace_upl")
    method_file = method_col.file_uploader(
        "Continue an existing method (JSON, optional)",
        type=["json"], key="builder_method_upl")

    if trace_file is not None and ss.trace_file_id != file_id(trace_file):
        try:
            ss.trace = core.load_trace(trace_file.name, trace_file.getvalue())
            ss.trace_file_id = file_id(trace_file)
        except Exception as exc:
            st.error(f"Could not read '{trace_file.name}': {exc}")
            return

    if method_file is not None and ss.method_file_id != file_id(method_file):
        try:
            method = core.method_from_json(core._decode(method_file.getvalue()))
        except Exception as exc:
            st.error(f"Could not load method: {exc}")
            return
        ss.peaks = method["peaks"]
        ss.method_file_id = file_id(method_file)
        ss.pending_detection = method["detection"]
        st.session_state.pop("peak_editor", None)
        st.rerun()

    if ss.trace is None:
        st.info("Upload a GC trace to get started. Detection parameters live in the sidebar.")
        if not ss.peaks.empty:
            st.caption(f"A method with {len(ss.peaks)} peaks is loaded — upload its "
                       "trace to keep editing it, or go to **Batch Analysis** to apply it.")
        return

    params = current_params()
    time, raw, label = ss.trace
    corrected, _ = core.baseline_correct(raw, params["baseline_window_pct"])

    # --- detection trigger -------------------------------------------------
    has_labels = bool((ss.peaks["compound"].str.strip() != "").any()) if len(ss.peaks) else False
    if st.sidebar.button("🔍 Detect peaks", type="primary", width="stretch"):
        if has_labels:
            ss.confirm_redetect = True
        else:
            run_detection(params)
            st.rerun()
    if ss.confirm_redetect:
        st.sidebar.warning("The current table has compound labels. "
                           "Re-detecting will replace it.")
        c1, c2 = st.sidebar.columns(2)
        if c1.button("Replace", width="stretch"):
            run_detection(params)
            st.rerun()
        if c2.button("Cancel", width="stretch"):
            ss.confirm_redetect = False
            st.rerun()

    st.caption(f"**{label}** — {time.size:,} points, "
               f"{time[0]:.2f}–{time[-1]:.2f} min")

    # --- live areas + plot --------------------------------------------------
    peaks = ss.peaks
    display = peaks.copy()
    if len(peaks):
        areas, pct, apex_rts = compute_live_areas(peaks, time, corrected)
        display["area"] = areas
        display["area_pct"] = pct
        # Back-fill RT for hand-added rows from the apex inside their window.
        missing_rt = display["rt"].isna() & np.isfinite(apex_rts)
        if missing_rt.any():
            ss.peaks.loc[missing_rt, "rt"] = np.round(apex_rts[missing_rt.values], 3)
            st.rerun()
    else:
        display["area"] = pd.Series(dtype=float)
        display["area_pct"] = pd.Series(dtype=float)

    def add_peak_at(rt_clicked: float):
        """Insert a manual peak near rt_clicked with auto-suggested bounds."""
        apex_rt, left_b, right_b = core.suggest_window(
            time, corrected, params["smooth_window"], float(rt_clicked))
        if len(ss.peaks) and (np.abs(ss.peaks["rt"] - apex_rt) < 0.01).any():
            st.toast(f"A peak already exists at RT {apex_rt:.3f} min.")
            return
        new_row = pd.DataFrame([{"rt": round(apex_rt, 3), "left": round(left_b, 3),
                                 "right": round(right_b, 3)}])
        ss.peaks = core.normalize_peaks(pd.concat([ss.peaks, new_row], ignore_index=True))
        st.session_state.pop("peak_editor", None)
        st.session_state.pop("builder_chart", None)
        st.rerun()

    tgl_col, add_col = st.columns([3, 1])
    show_raw = tgl_col.toggle("Show raw signal (before baseline correction)", value=False)
    click_add = tgl_col.toggle(
        "➕ Click-to-add: click a point on the trace to add a peak there "
        "(works below the detection threshold)", value=False, key="click_add")
    with add_col.popover("➕ Add peak at RT…", width="stretch"):
        st.caption("Adds a peak even if it is below the detection threshold. "
                   "Bounds are auto-suggested from the nearest valleys; "
                   "fine-tune them in the table.")
        manual_rt = st.number_input("Retention time (min)",
                                    min_value=float(time[0]), max_value=float(time[-1]),
                                    value=float(round(time[time.size // 2], 2)),
                                    step=0.01, format="%.3f", key="manual_add_rt")
        if st.button("Add peak", key="manual_add_btn", type="primary"):
            add_peak_at(manual_rt)

    fig = trace_figure(time, corrected, label, peaks=display,
                       raw=raw if show_raw else None)
    if click_add:
        event = st.plotly_chart(fig, width="stretch", key="builder_chart",
                                on_select="rerun", selection_mode="points")
        points = event.selection.points if event and event.selection else []
        if points and points[0].get("x") is not None:
            add_peak_at(points[0]["x"])
    else:
        st.plotly_chart(fig, width="stretch")

    # --- editable peak table --------------------------------------------------
    if not len(peaks):
        st.info("No peaks yet — press **Detect peaks** in the sidebar, "
                "or add rows manually below.")
    st.caption("Edit freely — nothing reloads while you type. Click **Apply table "
               "changes** to recompute areas and redraw the chart. Add or delete rows "
               "as needed. Spell functional groups consistently — grouping is by "
               "exact text.")
    display.insert(0, "num", np.arange(1, len(display) + 1))
    # The editor lives in a form so cell edits stay client-side — no server
    # round-trip (and no chart redraw) per keystroke. Everything commits at
    # once when the user clicks Apply.
    with st.form("peak_form", border=False):
        edited = st.data_editor(
            display,
            key="peak_editor",
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_order=["num", "rt", "left", "right", "area", "area_pct", "ignore",
                          "compound", "group", "carbon_number", "notes"],
            column_config={
                "num": st.column_config.NumberColumn("#", disabled=True, width="small"),
                "ignore": st.column_config.CheckboxColumn(
                    "Ignore", width="small", default=False,
                    help="Keep the peak in the method but exclude it from area "
                         "totals and batch results."),
                "rt": st.column_config.NumberColumn("RT (min)", format="%.3f",
                                                    disabled=True, width="small"),
                "left": st.column_config.NumberColumn("Left (min)", format="%.3f",
                                                      step=0.005, width="small"),
                "right": st.column_config.NumberColumn("Right (min)", format="%.3f",
                                                       step=0.005, width="small"),
                "area": st.column_config.NumberColumn("Area", format="%.4g",
                                                      disabled=True, width="small"),
                "area_pct": st.column_config.NumberColumn("Area %", format="%.2f",
                                                          disabled=True, width="small"),
                "compound": st.column_config.TextColumn("Compound"),
                "group": st.column_config.TextColumn("Functional group"),
                "carbon_number": st.column_config.NumberColumn("C#", step=1, format="%d",
                                                               width="small"),
                "notes": st.column_config.TextColumn("Notes"),
            },
        )
        submitted = st.form_submit_button("✅ Apply table changes", type="primary")
    if submitted:
        ss.peaks = core.normalize_peaks(edited)
        # Reset the editor so its internal edit log can't re-apply on top of
        # the committed (re-sorted) table and duplicate added rows.
        st.session_state.pop("peak_editor", None)
        st.rerun()

    # --- save method ----------------------------------------------------------
    st.divider()
    name_col, dl_col = st.columns([3, 1], vertical_alignment="bottom")
    method_name = name_col.text_input("Method name", value=label, key="method_name")
    dl_col.download_button(
        "⬇️ Download method (JSON)",
        data=core.method_to_json(params, ss.peaks, source_trace=label),
        file_name=f"{slug(method_name)}.json",
        mime="application/json",
        disabled=ss.peaks.empty,
        width="stretch",
    )
    st.caption("Methods are saved as files, not on the server — download the JSON "
               "before closing the tab.")


# --------------------------------------------------------------------------
# Tab 2 — Batch Analysis
# --------------------------------------------------------------------------

def get_batch_method():
    ss = st.session_state
    builder_ready = len(ss.peaks) > 0 and ss.peaks[["left", "right"]].notna().all(axis=1).any()
    options = (["Use method from Method Builder", "Upload method JSON"]
               if builder_ready else ["Upload method JSON"])
    source = st.radio("Method source", options, horizontal=True,
                      label_visibility="collapsed")
    if source == "Use method from Method Builder":
        return {"detection": current_params(), "peaks": ss.peaks,
                "source_trace": ss.trace[2] if ss.trace else ""}
    mf = st.file_uploader("Method JSON", type=["json"], key="batch_method_upl")
    if mf is None:
        return None
    try:
        return core.method_from_json(core._decode(mf.getvalue()))
    except Exception as exc:
        st.error(f"Could not load method: {exc}")
        return None


def run_batch(method, files):
    peaks = method["peaks"]
    valid = peaks[peaks[["left", "right"]].notna().all(axis=1) & ~peaks["ignore"]]
    dropped = (peaks[["left", "right"]].isna().any(axis=1) & ~peaks["ignore"]).sum()
    bw = float(method["detection"]["baseline_window_pct"])
    frames, traces, failures = [], {}, []
    for f in files:
        try:
            time, intensity, label = core.load_trace(f.name, f.getvalue())
        except Exception as exc:
            failures.append(f"{f.name}: {exc}")
            continue
        if label in traces:  # keep duplicate sample names distinguishable
            label = f"{label} ({f.name})"
        corrected, _ = core.baseline_correct(intensity, bw)
        frames.append(core.analyze_trace(time, intensity, label, valid, bw))
        traces[label] = (time, corrected)
    st.session_state.batch = {
        "raw": pd.concat(frames, ignore_index=True) if frames else None,
        "traces": traces,
        "failures": failures,
        "peaks": valid.reset_index(drop=True),
        "dropped_peaks": dropped,
    }


def render_batch():
    ss = st.session_state
    method = get_batch_method()
    if method is not None and len(method["peaks"]):
        st.caption(f"Method: **{len(method['peaks'])} peaks** "
                   f"(built on '{method['source_trace'] or 'unknown trace'}')")
    files = st.file_uploader("GC traces to analyze", type=["txt", "csv", "tsv"],
                             accept_multiple_files=True, key="batch_files_upl")
    if st.button("▶️ Run batch", type="primary",
                 disabled=method is None or not len(method.get("peaks", [])) or not files):
        run_batch(method, files)

    batch = ss.batch
    if batch is None:
        return
    if batch["dropped_peaks"]:
        st.warning(f"{batch['dropped_peaks']} method peak(s) had missing bounds "
                   "and were skipped.")
    if batch["failures"]:
        st.warning("Some files could not be read:\n\n- " + "\n- ".join(batch["failures"]))
    raw = batch["raw"]
    if raw is None or raw.empty:
        st.error("No traces were analyzed.")
        return

    drifted = raw[raw["apex_at_edge"] & (raw["area"] > 0)]
    if len(drifted):
        st.warning(
            "⚠️ In these windows the tallest point sits near a window edge — the peak "
            "may have drifted; consider widening the window in the method:\n\n- "
            + "\n- ".join(f"**{r['sample']}** / {r['compound']} "
                          f"(apex {r['apex_rt']:.3f} in {r['left']:.3f}–{r['right']:.3f})"
                          for _, r in drifted.iterrows()))

    comp, grp, carbon = core.batch_tables(raw)

    st.subheader("Fractions by compound (area % of total integrated area)")
    st.dataframe(comp.style.format("{:.2f}", na_rep="–"), width="stretch")

    st.subheader("Fractions by functional group (area %)")
    st.dataframe(grp.style.format("{:.2f}", na_rep="–"), width="stretch")

    st.subheader("Carbon number range by functional group")
    if carbon.empty:
        st.caption("No peaks with a carbon number entered — fill the C# column "
                   "in the Method Builder to populate this table.")
    else:
        st.dataframe(carbon.style.format({"Area-weighted mean C": "{:.2f}"}),
                     width="stretch", hide_index=True)

    st.subheader("Raw integration data")
    st.dataframe(
        raw.style.format({"carbon_number": "{:.0f}", "left": "{:.3f}", "right": "{:.3f}",
                          "apex_rt": "{:.3f}", "area": "{:.4g}", "area_pct": "{:.2f}"},
                         na_rep="–"),
        width="stretch", hide_index=True, height=320)

    # --- QC inspector ---------------------------------------------------------
    st.subheader("Inspect a sample")
    sample = st.selectbox("Sample", list(batch["traces"]), label_visibility="collapsed")
    if sample:
        time, corrected = batch["traces"][sample]
        sample_rows = raw[raw["sample"] == sample].copy()
        qc_peaks = batch["peaks"].copy()
        qc_peaks["area_pct"] = sample_rows["area_pct"].values
        st.plotly_chart(trace_figure(time, corrected, sample, peaks=qc_peaks, height=380),
                        width="stretch")

    # --- downloads --------------------------------------------------------------
    st.divider()
    d1, d2 = st.columns(2)
    sheets = {
        "Compound Fractions": comp.reset_index(),
        "Group Fractions": grp.reset_index(),
        "Carbon Ranges": carbon,
        "Raw Peak Data": raw,
    }
    d1.download_button("⬇️ Excel workbook (all tables)", data=core.excel_bytes(sheets),
                       file_name="gc_mfa_results.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       width="stretch")
    d2.download_button("⬇️ Raw integration data (CSV)",
                       data=raw.to_csv(index=False).encode(),
                       file_name="gc_mfa_raw_peaks.csv", mime="text/csv",
                       width="stretch")


# --------------------------------------------------------------------------

def main():
    init_state()
    st.title("🧪 GC-MFA — GC trace analyzer")
    sidebar_params()
    tab_build, tab_batch = st.tabs(["**Method Builder**", "**Batch Analysis**"])
    with tab_build:
        render_builder()
    with tab_batch:
        render_batch()


main()
