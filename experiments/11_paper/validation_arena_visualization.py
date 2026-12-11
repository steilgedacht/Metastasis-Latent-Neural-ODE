"""
MLflow metrics dashboard (Streamlit)

Install:  pip install streamlit mlflow pandas plotly
Run:      streamlit run experiments/11_paper/validation_arena_visualization.py

Metric names are expected as  <method>_<eval>_<metric>, e.g.
    inr_interpolation_dice_score
    dilation_lesion_specific_extrapolation_dice_score
"""

import mlflow
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DEFAULT_URI = "http://localhost:5124"
DEFAULT_EXPERIMENT_ID = "9"  # Uniform Grid Validation
DEFAULT_EXPERIMENT_NAME = "Uniform Grid Validation"

# Order matters: longest suffixes first so "median_wrongly_..." is not
# mistaken for "wrongly_predicted_volume_cm3".
METRIC_NAMES = sorted(
    [
        "dice_score",
        "median_wrongly_predicted_volume_cm3",
        "average_wrongly_predicted_volume_cm3",
        "wrongly_predicted_volume_cm3",
    ],
    key=len,
    reverse=True,
)
# Longer names first: "node_embedding_extrapolation" must match
# embedding_extrapolation (method "node"), not extrapolation.
EVAL_NAMES = ["embedding_trajectory", "embedding_extrapolation", "interpolation", "extrapolation"]

# Display names, in plot order: models first, then baselines.
METHOD_LABELS = {
    "inr": "INR",
    "node": "Neural ODE",
    "lstm": "LSTM (grid)",
    "plstm": "Point-LSTM",
    "pmamba": "Point-Mamba",
    "node_patientwise": "Patient-wise Neural ODE",
    "last_scan": "Baseline: copy last scan",
    "dilation_global": "Baseline: dilation (global rate)",
    "dilation_lesion_specific": "Baseline: dilation (lesion rate)",
}
MODEL_FAMILIES = ["inr", "node", "lstm", "plstm", "pmamba", "node_patientwise"]
REFERENCE_METHOD = "last_scan"
TARGET_DICE = 0.65  # reference line of the per-lesion plots
FIT_LABELS = {"main": "improved fit", "main_combination": "improved fit, phase 1 only",
              "arena": "arena fit (safety net)"}


def method_label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def method_order(methods) -> list:
    known = [m for m in METHOD_LABELS if m in set(methods)]
    return known + sorted(set(methods) - set(known))

st.set_page_config(page_title="MLflow metrics", layout="wide")
st.title("MLflow metrics explorer")


# ---------------------------------------------------------------- helpers
def parse_metric(name: str):
    """'inr_interpolation_dice_score' -> ('inr', 'interpolation', 'dice_score')"""
    for metric in METRIC_NAMES:
        if name.endswith("_" + metric):
            rest = name[: -len(metric) - 1]
            for ev in EVAL_NAMES:
                if rest.endswith("_" + ev):
                    return rest[: -len(ev) - 1], ev, metric
    return None


@st.cache_data(ttl=600, show_spinner="Loading artifact ...")
def load_csv_artifact(uri: str, run_id: str, path: str):
    """CSV artifact of a run as a DataFrame, None if the run has none."""
    mlflow.set_tracking_uri(uri)
    try:
        local = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=path)
    except Exception:
        return None
    return pd.read_csv(local)


def param(r: pd.Series, key: str, default: str = "") -> str:
    value = r.get(f"params.{key}")
    return value if isinstance(value, str) else default


@st.cache_data(ttl=60, show_spinner="Loading experiments ...")
def load_experiments(uri: str):
    """{experiment_id: experiment_name}"""
    mlflow.set_tracking_uri(uri)
    return {e.experiment_id: e.name for e in mlflow.search_experiments()}


@st.cache_data(ttl=60, show_spinner="Loading runs ...")
def load_runs(uri: str, experiment_id: str) -> pd.DataFrame:
    mlflow.set_tracking_uri(uri)
    return mlflow.search_runs(
        experiment_ids=[experiment_id],
        max_results=5000,
        order_by=["attributes.start_time DESC"],
    )


@st.cache_data(ttl=60, show_spinner="Loading run ...")
def load_runs_by_id(uri: str, run_ids: tuple) -> pd.DataFrame:
    """Load specific runs and mimic the layout of mlflow.search_runs()."""
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    rows = []
    for rid in run_ids:
        run = client.get_run(rid)
        row = {"run_id": run.info.run_id,
               "tags.mlflow.runName": run.data.tags.get("mlflow.runName")}
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def is_long_horizon(r: pd.Series) -> bool:
    """Run made with validation_arena.py --long-horizon-prediction: its
    embedding_extrapolation metrics skip the second-to-last scan."""
    return param(r, "embedding_long_horizon_prediction") == "True"


def run_label(r: pd.Series) -> str:
    """Readable label for the run picker."""
    name = r.get("tags.mlflow.runName") or r["run_id"][:8]
    label = f"{name} ({r['run_id'][:6]})"
    start = r.get("start_time")
    if pd.notna(start):
        label += f" · {pd.Timestamp(start):%Y-%m-%d %H:%M}"
    status = r.get("status")
    if isinstance(status, str) and status != "FINISHED":
        label += f" · {status}"
    return label


def to_long(runs: pd.DataFrame) -> pd.DataFrame:
    """Wide MLflow dataframe -> long format (run, method, eval, metric, value)."""
    rows = []
    metric_cols = [c for c in runs.columns if c.startswith("metrics.")]
    for _, r in runs.iterrows():
        run_name = r.get("tags.mlflow.runName") or r["run_id"][:8]
        label = f"{run_name} ({r['run_id'][:6]})"
        for col in metric_cols:
            val = r[col]
            if pd.isna(val):
                continue
            parsed = parse_metric(col.removeprefix("metrics."))
            if parsed:
                method, ev, metric = parsed
                rows.append(
                    dict(run=label, run_id=r["run_id"], method=method, eval=ev,
                         metric=metric, value=val)
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- sidebar: data source
with st.sidebar:
    st.header("Connection")
    uri = st.text_input("Tracking URI", DEFAULT_URI)
    if st.button("Refresh"):
        st.cache_data.clear()

    manual_ids_text = ""
    try:
        experiments = load_experiments(uri)
    except Exception as e:
        st.error(f"Could not load experiments from MLflow at {uri}\n\n{e}")
        st.stop()

    st.header("Experiment & Run")
    exp_ids = list(experiments)
    # By name first: experiment ids differ between MLflow servers
    # (server: 9, local: 11), and id 9 is another experiment locally.
    by_name = [i for i, n in experiments.items() if n == DEFAULT_EXPERIMENT_NAME]
    if by_name:
        default_idx = exp_ids.index(by_name[0])
    elif DEFAULT_EXPERIMENT_ID in experiments:
        default_idx = exp_ids.index(DEFAULT_EXPERIMENT_ID)
    else:
        default_idx = 0
    exp_id = st.selectbox(
        "Experiment",
        exp_ids,
        index=default_idx,
        format_func=lambda i: f"{experiments[i]} (id {i})",
    )

    try:
        exp_runs = load_runs(uri, exp_id)
    except Exception as e:
        st.error(f"Could not load runs\n\n{e}")
        st.stop()

    if exp_runs.empty:
        st.warning("This experiment has no runs.")
        st.stop()

    labels = {r["run_id"]: run_label(r) for _, r in exp_runs.iterrows()}
    # newest completed run (status FINISHED), else the newest run of any status
    finished = [r["run_id"] for _, r in exp_runs.iterrows() if r.get("status") == "FINISHED"]
    sel_run_ids = st.multiselect(
        "Run(s)",
        list(labels),
        default=(finished[:1] or list(labels)[:1]),
        format_func=lambda rid: labels[rid],
    )

    with st.expander("Or enter run ID(s) manually"):
        manual_ids_text = st.text_input("Run ID(s), comma-separated", "")

manual_ids = tuple(r.strip() for r in manual_ids_text.split(",") if r.strip())

try:
    if manual_ids:
        runs_raw = load_runs_by_id(uri, manual_ids)
    else:
        runs_raw = exp_runs[exp_runs["run_id"].isin(sel_run_ids)]
except Exception as e:
    st.error(f"Could not load runs from MLflow at {uri}\n\n{e}")
    st.stop()

if runs_raw.empty:
    st.info("Select at least one run in the sidebar.")
    st.stop()

df = to_long(runs_raw)
if df.empty:
    st.warning("No metrics matched the <method>_<eval>_<metric> naming scheme.")
    st.stop()

# --long-horizon-prediction runs log their metrics as the normal
# embedding_extrapolation; flag them here so they are not mistaken for it.
long_horizon_runs = [
    f"{r.get('tags.mlflow.runName') or r['run_id'][:8]} ({r['run_id'][:6]})"
    for _, r in runs_raw.iterrows() if is_long_horizon(r)
]
if long_horizon_runs:
    every_run = len(long_horizon_runs) == len(runs_raw)
    st.warning(
        "**Long-horizon prediction**"
        + ("" if every_run else " in " + ", ".join(long_horizon_runs))
        + ": the **embedding_extrapolation** results below fit all scans except the "
        "last TWO, skip the second-to-last scan and predict only the last one "
        "(e.g. 5 scans: fitted on 3, scored on the 5th). Lesions with fewer than "
        "4 growth scans are not part of this task. embedding_trajectory and the "
        "validation splits are unchanged.",
        icon="⚠️",
    )

# ---------------------------------------------------------------- sidebar: filters
with st.sidebar:
    st.header("Filters")
    all_methods = method_order(df["method"].unique())
    sel_methods = st.multiselect(
        "Methods", all_methods, default=all_methods, format_func=method_label
    )
    sel_evals = st.multiselect(
        "Evaluations", sorted(df["eval"].unique()), default=sorted(df["eval"].unique())
    )
    use_log = st.checkbox("Log y-axis", value=False)

df_all = df.copy()  # unfiltered, so the copy-last-scan reference survives the method filter
df = df[df["method"].isin(sel_methods) & df["eval"].isin(sel_evals)]
if df.empty:
    st.info("Nothing selected.")
    st.stop()

multi = df["run"].nunique() > 1
df["method_label"] = df["method"].map(method_label)
EVAL_ORDER = {
    "eval": ["interpolation", "extrapolation", "embedding_trajectory", "embedding_extrapolation"],
    "method_label": [method_label(m) for m in method_order(df["method"].unique())],
}

# ---------------------------------------------------------------- models in the run(s)
st.header("Evaluated models")
model_rows = []
for _, r in runs_raw.iterrows():
    run_name = r.get("tags.mlflow.runName") or r["run_id"][:8]
    for family in MODEL_FAMILIES:
        training_run = r.get(f"params.{family}_run_id")
        if isinstance(training_run, str) and training_run:
            model_rows.append(
                {"validation run": f"{run_name} ({r['run_id'][:6]})",
                 "model": method_label(family),
                 "training run ID": training_run}
            )
if model_rows:
    st.dataframe(pd.DataFrame(model_rows), width="stretch", hide_index=True)
LESION_SETS = {
    "default": "YG_69FMUN9PHHKE_2 (never trained) + the PROTEAS lesions",
    "yale": "YG_69FMUN9PHHKE_2 only",
}
setup_rows = []
for _, r in runs_raw.iterrows():
    lesion_set = param(r, "embedding_lesion_set", "default (older run)")
    fit = param(r, "embedding_fit", "arena (older run)")
    setup_rows.append({
        "validation run": f"{r.get('tags.mlflow.runName') or r['run_id'][:8]} ({r['run_id'][:6]})",
        "new-lesion set": LESION_SETS.get(lesion_set, lesion_set),
        "lesions": param(r, "embedding_lesions"),
        "embedding fit (INR / NODE)": fit,
        "embedding_extrapolation": (
            "long horizon (last 2 held out, last scored)" if is_long_horizon(r)
            else "last scan held out"
        ),
        "validation scans evaluated": "no" if param(r, "embedding_only") == "True" else "yes",
        "grid points per axis": param(r, "resolution_per_axis"),
    })
st.dataframe(pd.DataFrame(setup_rows), width="stretch", hide_index=True)
st.caption(
    "New-lesion tests (utils/new_lesion_fit.py), growth phase only, on the lesion set above "
    "(a saved list such as yale_15_big_growing_lesions.json or the default set). "
    "embedding_trajectory = fit quality: INR / Neural ODE / LSTM fit only an embedding "
    "(frozen network) on ALL scans of the lesion and are scored on those same scans; the "
    "Point-LSTM / Point-Mamba and the baselines (nothing to fit) predict every scan but the "
    "first from the scans before it (copy / dilate the previous scan; lesion rate from the "
    "first and previous scan). "
    "embedding_extrapolation: fitted on every scan except the last one, the last one is "
    "predicted; the Point-LSTM / Point-Mamba (no fitting) predict it from the same scans and "
    "the baselines copy or dilate (mm growth) the last fitted scan. Embedding fit 'improved' "
    "(INR / NODE): dense crop fit, threshold calibrated on the fitted scans and the best of "
    "three candidates by Dice on the fitted scans; 'arena': the original fit at threshold 0.5. "
    "With --long-horizon-prediction (see the warning at the top and the setup table) "
    "embedding_extrapolation instead fits every scan except the last two and predicts "
    "only the last one. "
    "Older runs used other definitions (held-out scans for embedding_trajectory, a single "
    "lesion before that)."
)


def bar(metric: str, title: str, height: int = 380, y_max=None, log: bool | None = None):
    # log=None follows the sidebar "Log y-axis" checkbox; True/False overrides it.
    log_y = use_log if log is None else log
    d = df[df["metric"] == metric]
    fig = px.bar(
        d,
        x="method_label",
        y="value",
        color="eval",
        barmode="group",
        text_auto=".3g",
        facet_row="run" if multi else None,
        log_y=log_y,
        category_orders=EVAL_ORDER,
        title=title,
        height=height * (df["run"].nunique() if multi else 1),
    )
    if y_max is not None and not log_y:
        fig.update_yaxes(range=[0, y_max * 1.1])
    fig.update_layout(legend_title_text="", xaxis_title="")
    return fig


# ---------------------------------------------------------------- Dice
st.header("Dice")
st.caption(
    "Hard Dice; higher is better. Threshold 0.5, except the INR / Neural ODE new-lesion tests "
    "with the improved embedding fit (threshold calibrated per lesion on the fitted scans). "
    "Extrapolation averages weight lesions equally."
)
st.plotly_chart(bar("dice_score", "Dice score"), width="stretch")

# ---------------------------------------------------------------- Dice vs. copy-last-scan
reference = df_all[(df_all["metric"] == "dice_score") & (df_all["method"] == REFERENCE_METHOD)]
if not reference.empty:
    st.header("Dice gain over copying the last scan")
    st.caption(
        "Model Dice minus the Dice of the copy-last-scan baseline on the same targets. "
        "Above 0 means the model predicts the change, not just the last observation."
    )
    dice = df[(df["metric"] == "dice_score") & (df["method"] != REFERENCE_METHOD)]
    gain = dice.merge(
        reference[["run", "eval", "value"]].rename(columns={"value": "reference"}),
        on=["run", "eval"],
    )
    gain["value"] = gain["value"] - gain["reference"]
    fig = px.bar(
        gain,
        x="method_label",
        y="value",
        color="eval",
        barmode="group",
        text_auto="+.3f",
        facet_row="run" if multi else None,
        category_orders=EVAL_ORDER,
        title="Δ Dice vs. copy last scan",
        height=380 * (gain["run"].nunique() if multi else 1),
    )
    fig.add_hline(y=0, line_color="gray")
    fig.update_layout(legend_title_text="", xaxis_title="")
    st.plotly_chart(fig, width="stretch")
else:
    st.info(
        "This validation run has no copy-last-scan baseline yet "
        "(rerun validation_arena.py to get the 'Dice gain' chart)."
    )

# ---------------------------------------------------------------- Volume
st.header("Wrongly predicted volume (cm³)")
st.caption("Lower is better. Median and average share the same y-scale.")
vol = df[df["metric"].isin(["median_wrongly_predicted_volume_cm3",
                            "average_wrongly_predicted_volume_cm3"])]
y_max = vol["value"].max() if not vol.empty else None

st.plotly_chart(
    bar("average_wrongly_predicted_volume_cm3", "Average", y_max=y_max, log=True),
    width="stretch",
)
st.plotly_chart(
    bar("median_wrongly_predicted_volume_cm3", "Median", y_max=y_max, log=True),
    width="stretch",
)
st.plotly_chart(
    bar("wrongly_predicted_volume_cm3", "Total wrongly predicted volume", log=True),
    width="stretch",
)

# ---------------------------------------------------------------- New lesions per lesion
embedding_evals = [e for e in sel_evals if e.startswith("embedding_")]
if embedding_evals:
    st.header("New-lesion tests per lesion")
    st.caption(
        f"Dice per lesion (mean over its scored scans) from validation_arena_results.csv. "
        f"Dashed line: {TARGET_DICE}. Lesions with very small volumes (Yale: 5 mm slices) "
        "are hard to score; see the lesion set above."
    )
    per_lesion = []
    for _, r in runs_raw.iterrows():
        results = load_csv_artifact(uri, r["run_id"], "validation_arena_results.csv")
        if results is None:
            continue
        results = results[results["model"].str.endswith("_embedding")].copy()
        results["method"] = results["model"].str.removesuffix("_embedding")
        results["eval"] = "embedding_" + results["split"]
        lesion = (results.groupby(["method", "eval", "lesion_id"], as_index=False)["dice_score"]
                  .mean())
        lesion["run"] = f"{r.get('tags.mlflow.runName') or r['run_id'][:8]} ({r['run_id'][:6]})"
        per_lesion.append(lesion)
    if per_lesion:
        per_lesion = pd.concat(per_lesion)
        per_lesion = per_lesion[per_lesion["method"].isin(sel_methods)
                                & per_lesion["eval"].isin(embedding_evals)]
    if isinstance(per_lesion, pd.DataFrame) and not per_lesion.empty:
        per_lesion["method_label"] = per_lesion["method"].map(method_label)
        fig = px.box(
            per_lesion, x="method_label", y="dice_score", color="eval", points="all",
            hover_data=["lesion_id"], facet_row="run" if multi else None,
            category_orders=EVAL_ORDER, title="Dice per new lesion",
            height=420 * (per_lesion["run"].nunique() if multi else 1),
        )
        fig.add_hline(y=TARGET_DICE, line_dash="dash", line_color="gray")
        fig.update_layout(legend_title_text="", xaxis_title="", yaxis_range=[0, 1])
        st.plotly_chart(fig, width="stretch")
        summary = (per_lesion.groupby(["run", "method_label", "eval"])["dice_score"]
                   .agg(mean="mean", std="std", median="median", min="min", max="max",
                        lesions="count",
                        **{f"lesions >= {TARGET_DICE}": lambda v: int((v >= TARGET_DICE).sum())})
                   .round(3))
        st.dataframe(summary, width="stretch")
    else:
        st.info("No per-lesion results (the run has no validation_arena_results.csv artifact).")

    fit_tables = []
    for _, r in runs_raw.iterrows():
        fits = load_csv_artifact(uri, r["run_id"], "embedding_fits.csv")
        if fits is not None:
            fits.insert(0, "run", f"{r.get('tags.mlflow.runName') or r['run_id'][:8]} ({r['run_id'][:6]})")
            fit_tables.append(fits)
    if fit_tables:
        fits = pd.concat(fit_tables)
        fits = fits[fits["model"].str.removesuffix("_embedding").isin(sel_methods)
                    & ("embedding_" + fits["split"]).isin(embedding_evals)]
    if fit_tables and not fits.empty:
        st.subheader("Improved embedding fit: chosen candidate and threshold")
        st.caption(
            "Per (task, lesion) the candidate with the best Dice on the fitted scans is scored, "
            "at the threshold calibrated on them; held-out scans are never used for the choice."
        )
        counts = fits.assign(chosen=fits["chosen_fit"].map(lambda f: FIT_LABELS.get(f, f)))
        fig = px.histogram(
            counts, x="split", color="chosen", barmode="group", facet_row="run" if multi else None,
            title="Chosen candidate", height=320 * (counts["run"].nunique() if multi else 1),
        )
        fig.update_layout(legend_title_text="", xaxis_title="")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(fits.round(3), width="stretch", hide_index=True)

# ---------------------------------------------------------------- Table
st.header("All values")
wide = df.pivot_table(index=["method_label", "eval", "run"], columns="metric", values="value")
st.dataframe(wide, width="stretch")
st.download_button("Download CSV", wide.to_csv().encode(), "metrics.csv", "text/csv")

# ---------------------------------------------------------------- LaTeX table (paper)
st.header("LaTeX table")
show_spread = st.toggle(
    "Show spread (Dice: ± standard deviation, median volume error: [interquartile range])",
    value=True,
)
st.caption(
    "Copy-paste block for the paper's performance table, filled from the selected run(s) "
    "(first one if several); cells the runs do not provide use the standard values. "
    "Bold: best value per column (highest Dice, lowest volume error). '-': no value. "
    "With the toggle on, cells from the runs carry their spread: Dice ± standard deviation, "
    "median volume error [interquartile range] (see below the preview)."
)

PAPER_TABLE_HEAD = r"""\begin{table}[htbp]
    \centering
    \caption{Performance comparison of different approaches}
    \label{tab:results}
    \setlength{\tabcolsep}{4pt}
    \begin{tabular}{@{}lcccccc@{}}
        \toprule
        & \multicolumn{2}{c}{\begin{tabular}[c]{@{}c@{}}\textbf{Validation} \\ \textbf{Dice Score}\end{tabular}} & \multicolumn{2}{c}{\begin{tabular}[c]{@{}c@{}}\textbf{Median Volume} \\ \textbf{Error/Lesion[cm$^3$]}\end{tabular}} & \multicolumn{2}{c}{\begin{tabular}[c]{@{}c@{}}\textbf{New-lesion-fit} \\ \textbf{Dice Score}\end{tabular}} \\
        \cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}
        \textbf{Model} & \textbf{\scriptsize{Interp.}} & \textbf{\scriptsize{Extrap.}} & \textbf{\scriptsize{Interp.}} & \textbf{\scriptsize{Extrap.}} & \textbf{\scriptsize{Traj. Fit}} & \textbf{\scriptsize{Extrap.}}\\
        \midrule
"""
PAPER_TABLE_TAIL = r"""        \bottomrule
    \end{tabular}
\end{table}
"""
# (eval, metric, higher is better) per table column, in table order
PAPER_COLUMNS = [
    ("interpolation", "dice_score", True),
    ("extrapolation", "dice_score", True),
    ("interpolation", "median_wrongly_predicted_volume_cm3", False),
    ("extrapolation", "median_wrongly_predicted_volume_cm3", False),
    ("embedding_trajectory", "dice_score", True),
    ("embedding_extrapolation", "dice_score", True),
]
# (row label, method key, bold row name); None = rule. The Patient-wise row is the arena's
# node_patientwise (validation_arena.py --node-patientwise-run-id).
PAPER_ROWS = [
    ("Global Dilation Model", "dilation_global", False),
    ("Last-day-copy Model", "last_scan", False),
    ("Lesion-specific Dilation Model", "dilation_lesion_specific", False),
    ("INR", "inr", False),
    ("Latent LSTM", "plstm", False),
    ("Latent Mamba", "pmamba", False),
    ("Latent Neural ODE", "node", True),
    None,
    ("Patient-wise Latent NODE", "node_patientwise", False),
]


# Standard values: the paper's current hand-written table, in PAPER_COLUMNS order. Used for every
# cell the runs do not provide; the preview shows them in grey, the copy block as plain values.
STANDARD_VALUES = {
    "dilation_global": [0.673, 0.630, 0.165, 1.46, 0.658, 0.633],
    "last_scan": [0.674, 0.648, 0.29, 0.563, 0.602, 0.579],
    "dilation_lesion_specific": [0.680, 0.659, 0.29, 1.02, 0.613, 0.603],
    "inr": [0.448, 0.522, 1.72, 1.51, 0.152, 0.120],
    "plstm": [0.642, 0.589, 0.397, 0.957, 0.308, 0.231],
    "pmamba": [0.673, 0.610, 0.379, 0.863, None, None],
    "node": [0.719, 0.661, 0.092, 0.992, 0.573, 0.533],
    "node_patientwise": [0.572, 0.599, 0.607, 1.256, None, None],
}


def paper_value(method: str, ev: str, metric: str):
    d = df_all[(df_all["method"] == method) & (df_all["eval"] == ev) & (df_all["metric"] == metric)]
    return None if d.empty else round(float(d["value"].iloc[0]), 3)


def weighted_std(values, weights):
    """Sample std with reliability weights (equal weights: the usual ddof=1 std)."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    if len(values) < 2:
        return None
    mean = np.average(values, weights=weights)
    v1, v2 = weights.sum(), (weights**2).sum()
    return float(np.sqrt((weights * (values - mean) ** 2).sum() / (v1 - v2 / v1)))


def paper_spread(method: str, ev: str, metric: str):
    """Spread of a cell, from the per-target validation_arena_results.csv of the
    run the value comes from:
    - Dice (mean): its std (float) over the items the mean averages (as
      validation_arena._average_metric): the scored scans, or for extrapolation
      the per-lesion means, weighted like the mean (scans per lesion / most scans);
    - median volume error: its interquartile range (q25, q75) over the scored
      scans, the same values the median is taken over.
    None for standard values and runs without the CSV."""
    if metric not in ("dice_score", "median_wrongly_predicted_volume_cm3"):
        return None
    d = df_all[(df_all["method"] == method) & (df_all["eval"] == ev) & (df_all["metric"] == metric)]
    if d.empty:
        return None
    results = load_csv_artifact(uri, d["run_id"].iloc[0], "validation_arena_results.csv")
    if results is None:
        return None
    embedding = ev.startswith("embedding_")
    split = ev.removeprefix("embedding_")
    rows = results[(results["model"] == method + ("_embedding" if embedding else ""))
                   & (results["split"] == split)]
    if rows.empty:
        return None
    if metric == "median_wrongly_predicted_volume_cm3":
        q25, q75 = np.percentile(rows["wrongly_predicted_volume_cm3"], [25, 75])
        return float(q25), float(q75)
    if split != "extrapolation":
        return weighted_std(rows["dice_score"], np.ones(len(rows)))
    lesions = rows.groupby("lesion_id").agg(
        dice=("dice_score", "mean"), scans=("extrapolation_timepoints", "first"))
    return weighted_std(lesions["dice"], lesions["scans"] / lesions["scans"].max())


values, is_standard, stds = {}, {}, {}
for row in PAPER_ROWS:
    if row is None:
        continue
    method = row[1]
    measured = [paper_value(method, ev, m) for ev, m, _ in PAPER_COLUMNS]
    standard = STANDARD_VALUES.get(method, [None] * len(PAPER_COLUMNS))
    values[method] = [v if v is not None else s for v, s in zip(measured, standard)]
    is_standard[method] = [v is None and s is not None for v, s in zip(measured, standard)]
    # std only for measured values (the standard values have no per-target results)
    stds[method] = [paper_spread(method, ev, m) if v is not None and show_spread else None
                    for v, (ev, m, _) in zip(measured, PAPER_COLUMNS)]

best = []
for j, (_, _, higher) in enumerate(PAPER_COLUMNS):
    col = [v[j] for v in values.values() if v[j] is not None]
    best.append((max if higher else min)(col) if col else None)


def paper_cell(v, is_best: bool, std=None) -> str:
    if v is None:
        return "-"
    s = f"{v:.3f}"
    s = rf"\textbf{{{s}}}" if is_best else s
    if std is None:
        return s
    if isinstance(std, tuple):  # interquartile range of a median
        spread = rf"[{std[0]:.3f}--{std[1]:.3f}]"
    else:
        spread = rf"$\pm${std:.3f}"
    # spread on a second line, small and grey (needs \usepackage{xcolor}), pulled
    # up to the value so the rows stay tight and the columns narrow
    return (rf"\begin{{tabular}}[c]{{@{{}}c@{{}}}}{s} \\[-3pt] "
            rf"{{\scriptsize\textcolor{{gray}}{{{spread}}}}}\end{{tabular}}")


body = []
for row in PAPER_ROWS:
    if row is None:
        body.append(r"        \midrule" + "\n")
        continue
    label, method, bold_name = row
    name = rf"\textbf{{{label}}}" if bold_name else label
    cells = [paper_cell(v, v is not None and v == best[j], stds[method][j])
             for j, v in enumerate(values[method])]
    body.append("        " + " & ".join([name, *cells]) + r" \\" + "\n")

latex = PAPER_TABLE_HEAD + "".join(body) + PAPER_TABLE_TAIL
st.code(latex, language="latex")


# Browser rendering of the same table (LaTeX tabular is not typeset in the browser, so this
# is an HTML rendition with the same rows, columns and bold values).
# small grey spread line, close under the value
SPREAD_STYLE = "font-size:0.75em;color:gray;line-height:1;display:inline-block"


def preview_cell(v, is_best: bool, grey: bool, std=None) -> str:
    if v is None:
        text = "-"
    else:
        text = f"{v:.3f}"
        if is_best:
            text = f"<b>{text}</b>"
        if isinstance(std, tuple):  # interquartile range of a median
            text += f"<br><span style='{SPREAD_STYLE}'>[{std[0]:.3f}–{std[1]:.3f}]</span>"
        elif std is not None:
            text += f"<br><span style='{SPREAD_STYLE}'>±&nbsp;{std:.3f}</span>"
    styles = ["padding:2px 6px", "line-height:1.1"]  # tight rows
    if grey:  # semi-transparent grey: readable on both light and dark backgrounds
        styles.append("background:rgba(128,128,128,0.35)")
    if is_best:  # gold frame marks the best value of the column
        styles.append("border:2px solid #d4a017")
    return f"<td style='{';'.join(styles)}'>{text}</td>"


headers = ["Interp.", "Extrap.", "Interp.", "Extrap.", "Traj. Fit", "Extrap."]
html = [
    "<table style='border-collapse:collapse;text-align:center'>",
    "<thead>",
    "<tr><th></th>"
    "<th colspan=2 style='border-bottom:1px solid #888'>Validation<br>Dice Score</th>"
    "<th colspan=2 style='border-bottom:1px solid #888'>Median Volume<br>Error/Lesion [cm³]</th>"
    "<th colspan=2 style='border-bottom:1px solid #888'>New-lesion-fit<br>Dice Score</th>"
    "</tr>",
    "<tr><th style='text-align:left'>Model</th>"
    + "".join(f"<th>{h}</th>" for h in headers) + "</tr>",
    "</thead><tbody>",
]
for row in PAPER_ROWS:
    if row is None:
        html.append("<tr><td colspan=7 style='padding:0'><hr style='margin:2px 0'></td></tr>")
        continue
    label, method, bold_name = row
    name = f"<b>{label}</b>" if bold_name else label
    cells = [preview_cell(v, v is not None and v == best[j], is_standard[method][j],
                          stds[method][j])
             for j, v in enumerate(values[method])]
    html.append(f"<tr><td style='text-align:left;padding-right:12px'>{name}</td>"
                + "".join(cells) + "</tr>")
html.append("</tbody></table>")

st.markdown("**Performance comparison of different approaches**")
st.markdown("".join(html), unsafe_allow_html=True)
st.caption(
    "Grey: standard value (not in the selected runs). Bold: best per column (by the mean). "
    "± : standard deviation of the Dice columns over the items the mean averages (the scored "
    "scans; extrapolation: the lesions, weighted like the mean). [a–b]: interquartile range "
    "(25th–75th percentile) of the volume error over the scored scans the median is taken over. "
    "Both from the run's validation_arena_results.csv; none for the standard values."
)


# Change against the standard values, preview only (not part of the LaTeX block).
def delta_cell(method: str, j: int) -> str:
    _, _, higher = PAPER_COLUMNS[j]
    std = STANDARD_VALUES.get(method, [None] * len(PAPER_COLUMNS))[j]
    v = values[method][j]
    if v is None or std is None:
        return "<td>-</td>"
    if is_standard[method][j]:
        return "<td style='color:gray'>standard</td>"
    d = round(v - std, 3)
    if abs(d) < 0.0005:
        return "<td>±0.000</td>"
    better = d > 0 if higher else d < 0
    color = "rgba(0,170,0,0.3)" if better else "rgba(220,0,0,0.3)"
    return f"<td style='background:{color}'>{d:+.3f}</td>"


diff_html = [
    "<table style='border-collapse:collapse;text-align:center'>",
    "<thead><tr><th style='text-align:left'>Model</th>"
    + "".join(f"<th>{h}</th>" for h in headers) + "</tr></thead><tbody>",
]
for row in PAPER_ROWS:
    if row is None:
        diff_html.append("<tr><td colspan=7 style='padding:0'><hr style='margin:2px 0'></td></tr>")
        continue
    label, method, _ = row
    cells = [delta_cell(method, j) for j in range(len(PAPER_COLUMNS))]
    diff_html.append(f"<tr><td style='text-align:left;padding-right:12px'>{label}</td>"
                     + "".join(cells) + "</tr>")
diff_html.append("</tbody></table>")

st.markdown("**Change against the standard values**")
st.markdown("".join(diff_html), unsafe_allow_html=True)
st.caption(
    "Green: better than the standard value, red: worse (Dice: higher is better; "
    "volume error: lower is better). Grey 'standard': the value is the standard value itself."
)