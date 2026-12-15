import streamlit as st
import sqlite3
import pandas as pd
import io
import os
from datetime import datetime

st.set_page_config(page_title="Assembly Line QC Monitor", layout="wide")
st.title("Automotive Assembly Line — Bolt Fastening QC Dashboard")

conn = sqlite3.connect("assembly_qc.db")
df = pd.read_sql_query("SELECT * FROM cycle_logs ORDER BY id DESC", conn)

if df.empty:
    st.info("No assembly cycles logged yet. Run `qc_detector.py` and log in as an operator to start.")
else:
    st.sidebar.header("Supervisor Filters")
    shifts = ["All Shifts"] + sorted(df["shift"].dropna().unique().tolist())
    selected_shift = st.sidebar.selectbox("Filter by Shift", shifts)

    emp_ids = ["All Employees"] + sorted(df["employee_id"].dropna().unique().tolist())
    selected_emp = st.sidebar.selectbox("Filter by Employee ID", emp_ids)

    status_filter = st.sidebar.selectbox("Filter by Verdict", ["All", "RIGHT", "DEFAULTER"])

    filtered_df = df.copy()
    if selected_shift != "All Shifts":
        filtered_df = filtered_df[filtered_df["shift"] == selected_shift]
    if selected_emp != "All Employees":
        filtered_df = filtered_df[filtered_df["employee_id"] == selected_emp]
    if status_filter != "All":
        filtered_df = filtered_df[filtered_df["status"] == status_filter]

    total = len(filtered_df)
    right_count = len(filtered_df[filtered_df["status"] == "RIGHT"])
    defaulter_count = len(filtered_df[filtered_df["status"] == "DEFAULTER"])
    ftt_rate = (right_count / total * 100) if total > 0 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Units Inspected", total)
    c2.metric("RIGHT (Passed)", right_count)
    c3.metric("DEFAULTER (Flagged)", defaulter_count)
    c4.metric("First-Time-Through (FTT)", f"{ftt_rate:.1f}%")

    # Operator Performance Summary
    summary = (
        filtered_df.groupby(["employee_id", "employee_name", "shift"])
        .agg(
            Total_Cycles=("id", "count"),
            Right=("status", lambda x: (x == "RIGHT").sum()),
            Defaulters=("status", lambda x: (x == "DEFAULTER").sum())
        )
        .reset_index()
    )

    # Export Buttons (Excel & CSV)
    st.subheader("Export Supervisor Report")
    export_cols = ["id", "timestamp", "station_id", "employee_id", "employee_name", "shift", "status", "reason", "completed_bolts"]
    export_df = filtered_df[export_cols]

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name="Cycle_Audit_Log")
        summary.to_excel(writer, index=False, sheet_name="Operator_Summary")

    date_tag = datetime.now().strftime("%Y%m%d_%H%M")
    dl1, dl2, _ = st.columns([1, 1, 3])
    dl1.download_button(
        label="Download Excel Report (.xlsx)",
        data=excel_buffer.getvalue(),
        file_name=f"assembly_qc_report_{date_tag}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    dl2.download_button(
        label="Download CSV Log (.csv)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=f"assembly_qc_log_{date_tag}.csv",
        mime="text/csv"
    )

    st.subheader("Operator & Shift Summary")
    st.dataframe(summary, use_container_width=True)

    st.subheader("Detailed Cycle Audit Log")
    st.dataframe(export_df, use_container_width=True)

    st.subheader("Recent Defaulter Evidence Snapshots")
    defaulters = filtered_df[(filtered_df["status"] == "DEFAULTER") & (filtered_df["snapshot_path"] != "")].head(4)
    if not defaulters.empty:
        cols = st.columns(len(defaulters))
        for col, (_, row) in zip(cols, defaulters.iterrows()):
            if os.path.exists(row["snapshot_path"]):
                col.image(
                    row["snapshot_path"],
                    caption=f"{row['employee_id']} ({row['employee_name']}) | {row['shift']} | {row['reason']}"
                )
