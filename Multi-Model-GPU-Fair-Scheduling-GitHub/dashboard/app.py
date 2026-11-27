from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Multi-Model GPU Fair Scheduler", page_icon="⚡", layout="wide")
BASE = Path(__file__).resolve().parents[1]
st.title("⚡ Multi-Model GPU Inference")
st.subheader("Fair Scheduling Performance Dashboard")
st.caption("FCFS, Round Robin and Weighted Round Robin — recorded project experiments")

st.sidebar.title("Project Information")
st.sidebar.write("Course: PGC")
st.sidebar.write("Hardware used: Intel Core i7-1355U / Intel Iris Xe")
st.sidebar.write("OpenVINO execution device reported: GPU.0")

def load_csv(name):
    path = BASE / "results" / name
    return pd.read_csv(path) if path.exists() else None

st.header("Repeated High-Contention Experiment")
df = load_csv("high_contention_repeated_trials.csv")
if df is None:
    st.warning("No repeated high-contention CSV found. Run the experiment script first.")
else:
    summary = df.groupby("Algorithm", as_index=False).agg(
        Throughput_Mean=("Throughput", "mean"),
        Throughput_Std=("Throughput", "std"),
        Waiting_Mean=("Average_Waiting_ms", "mean"),
        Waiting_Std=("Average_Waiting_ms", "std"),
        Execution_Mean=("Average_Execution_ms", "mean"),
        Max_Queue_Mean=("Maximum_Queue_Length", "mean"),
        Completed=("Completed", "sum"),
        Failed=("Failed", "sum"),
    )
    c1, c2, c3 = st.columns(3)
    best = summary.loc[summary["Throughput_Mean"].idxmax()]
    lowest = summary.loc[summary["Waiting_Mean"].idxmin()]
    c1.metric("Highest mean throughput", f"{best['Throughput_Mean']:.2f} req/s", best["Algorithm"])
    c2.metric("Lowest mean waiting", f"{lowest['Waiting_Mean']:.2f} ms", lowest["Algorithm"])
    c3.metric("Total completed", f"{int(summary['Completed'].sum()):,}")
    fig = px.bar(summary, x="Algorithm", y="Throughput_Mean", error_y="Throughput_Std",
                 title="Mean Throughput ± Standard Deviation")
    st.plotly_chart(fig, use_container_width=True)
    fig = px.bar(summary, x="Algorithm", y="Waiting_Mean", error_y="Waiting_Std",
                 title="Mean Waiting Time ± Standard Deviation")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Five-Trial Summary")
    st.dataframe(summary.round(4), use_container_width=True, hide_index=True)
    st.subheader("Individual Runs")
    st.dataframe(df.sort_values(["Trial", "Algorithm"]), use_container_width=True, hide_index=True)
    st.info("The repeated experiment used one scheduler worker and a burst workload. Host-side timings are not pure GPU kernel timings.")

st.divider()
st.header("Recorded experiment summaries")
for name, title in [
    ("fairness_stress_results.csv", "Fairness Stress Test"),
    ("realistic_arrival_results.csv", "Realistic Request Arrivals"),
    ("sustained_load_results.csv", "Sustained Load"),
    ("fair_scheduling_comparison.csv", "Sequential / Asynchronous Benchmark"),
]:
    data = load_csv(name)
    if data is not None:
        with st.expander(title):
            st.dataframe(data, use_container_width=True, hide_index=True)
