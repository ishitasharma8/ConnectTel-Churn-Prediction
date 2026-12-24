from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# CONNECTTEL CHURN INTELLIGENCE DASHBOARD
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUTS = PROJECT_ROOT / "outputs"
REPORTS = PROJECT_ROOT / "reports"

RAW_DATA = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "telecom_churn.csv"
)

# ============================================================
# COLORS
# ============================================================

BLUE = "#2563EB"
CYAN = "#06B6D4"
GREEN = "#22C55E"
AMBER = "#F59E0B"
RED = "#EF4444"

PLOT_BACKGROUND = "#F8FAFC"
PLOT_TEXT = "#1E293B"
PLOT_GRID = "#CBD5E1"
PLOT_BORDER = "#E2E8F0"


# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ConnectTel Churn Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# FILE LOADERS
# ============================================================

def _read_csv(
    base_dir: Path,
    relative_path: str,
    source_name: str,
) -> pd.DataFrame:

    path = base_dir / relative_path

    if not path.exists():
        st.error(
            f"Required {source_name} is unavailable."
        )
        st.stop()

    try:
        return pd.read_csv(path)

    except Exception as error:
        st.error(
            f"Unable to read required {source_name}: {error}"
        )
        st.stop()


def _read_json(
    base_dir: Path,
    relative_path: str,
    source_name: str,
) -> dict:

    path = base_dir / relative_path

    if not path.exists():
        st.error(
            f"Required {source_name} is unavailable."
        )
        st.stop()

    try:
        return json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

    except Exception as error:
        st.error(
            f"Unable to read required {source_name}: {error}"
        )
        st.stop()


def output_csv(
    relative_path: str,
) -> pd.DataFrame:

    return _read_csv(
        OUTPUTS,
        relative_path,
        "pipeline output",
    )


def output_json(
    relative_path: str,
) -> dict:

    return _read_json(
        OUTPUTS,
        relative_path,
        "pipeline output",
    )


def report_csv(
    relative_path: str,
) -> pd.DataFrame:

    return _read_csv(
        REPORTS,
        relative_path,
        "business report",
    )


def report_json(
    relative_path: str,
) -> dict:

    return _read_json(
        REPORTS,
        relative_path,
        "business report",
    )


# ============================================================
# CORE DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_core_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:

    raw = pd.read_csv(
        RAW_DATA
    )

    scores = output_csv(
        "customer_scoring/"
        "heldout_customer_churn_scores.csv"
    )

    review = output_csv(
        "retention_strategy/"
        "retention_review_queue.csv"
    )

    return (
        raw,
        scores,
        review,
    )


@st.cache_data(show_spinner=False)
def load_business_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:

    headline = report_csv(
        "final_business_summary/"
        "executive_headline_metrics.csv"
    )

    priorities = report_csv(
        "customer_prioritization/"
        "customer_retention_priorities.csv"
    )

    silent = report_csv(
        "silent_churn_analysis/"
        "silent_churn_customers.csv"
    )

    return (
        headline,
        priorities,
        silent,
    )


# ============================================================
# COMMON UI HELPERS
# ============================================================

def page_header(
    title: str,
    description: str,
) -> None:

    st.title(title)
    st.caption(description)


def configure_figure(
    figure: go.Figure,
    height: int = 390,
) -> go.Figure:

    figure.update_layout(
        height=height,
        margin=dict(
            l=25,
            r=25,
            t=60,
            b=35,
        ),

        # Light readable chart surface
        paper_bgcolor=PLOT_BACKGROUND,
        plot_bgcolor=PLOT_BACKGROUND,

        font=dict(
            color=PLOT_TEXT,
            size=13,
        ),

        title=dict(
            font=dict(
                color="#0F172A",
                size=18,
            ),
            x=0.02,
            xanchor="left",
        ),

        legend=dict(
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor=PLOT_BORDER,
            borderwidth=1,
            font=dict(
                color=PLOT_TEXT,
            ),
        ),

        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=PLOT_BORDER,
            font=dict(
                color="#0F172A",
                size=13,
            ),
        ),
    )

    figure.update_xaxes(
        showgrid=True,
        gridcolor=PLOT_GRID,
        gridwidth=1,

        zeroline=True,
        zerolinecolor=PLOT_BORDER,

        linecolor=PLOT_BORDER,

        tickfont=dict(
            color=PLOT_TEXT,
            size=12,
        ),

        title_font=dict(
            color="#334155",
            size=13,
        ),

        automargin=True,
    )

    figure.update_yaxes(
        showgrid=True,
        gridcolor=PLOT_GRID,
        gridwidth=1,

        zeroline=True,
        zerolinecolor=PLOT_BORDER,

        linecolor=PLOT_BORDER,

        tickfont=dict(
            color=PLOT_TEXT,
            size=12,
        ),

        title_font=dict(
            color="#334155",
            size=13,
        ),

        automargin=True,
    )

    return figure


def metric_value(
    headline: pd.DataFrame,
    metric_name: str,
    default: float = 0.0,
) -> float:

    matched = headline.loc[
        headline["metric"].eq(
            metric_name
        ),
        "value",
    ]

    if matched.empty:
        return default

    try:
        return float(
            matched.iloc[0]
        )

    except (
        TypeError,
        ValueError,
    ):
        return default


# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

def overview_page() -> None:

    raw, scores, _ = load_core_data()

    headline, priorities, silent = (
        load_business_data()
    )

    page_header(
        "Executive Overview",
        (
            "Business-level churn intelligence, "
            "customer prioritization and "
            "retention decision support."
        ),
    )

    churn_rate = (
        raw["is_churn"].mean()
    )

    high_risk = int(
        metric_value(
            headline,
            "High-risk customers",
        )
    )

    p1_customers = int(
        metric_value(
            headline,
            "P1 High Risk + High Value",
        )
    )

    silent_churners = int(
        metric_value(
            headline,
            "Silent churners",
        )
    )

    cards = st.columns(6)

    cards[0].metric(
        "Customers Analysed",
        f"{len(raw):,}",
    )

    cards[1].metric(
        "Observed Churn Rate",
        f"{churn_rate:.2%}",
    )

    cards[2].metric(
        "Scored Customers",
        f"{len(scores):,}",
    )

    cards[3].metric(
        "High-Risk Customers",
        f"{high_risk:,}",
    )

    cards[4].metric(
        "P1 High Risk + High Value",
        f"{p1_customers:,}",
    )

    cards[5].metric(
        "Silent Churners",
        f"{silent_churners:,}",
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        figure = px.histogram(
            scores,
            x="churn_probability",
            nbins=20,
            title="Customer Churn Probability Distribution",
            labels={
                "churn_probability":
                    "Churn Probability"
            },
            color_discrete_sequence=[
                CYAN
            ],
        )

        figure.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            configure_figure(
                figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    with right:

        counts = (
            priorities[
                "retention_priority"
            ]
            .value_counts()
            .rename_axis(
                "retention_priority"
            )
            .reset_index(
                name="customers"
            )
        )

        figure = px.bar(
            counts,
            x="customers",
            y="retention_priority",
            orientation="h",
            title="Retention Priority Distribution",
            labels={
                "retention_priority": "",
                "customers": "Customers",
            },
            color_discrete_sequence=[
                BLUE
            ],
            text="customers",
        )

        st.plotly_chart(
            configure_figure(
                figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    st.subheader(
        "Highest-Priority Customers"
    )

    p1 = priorities.loc[
        priorities[
            "priority_level"
        ].eq(1)
    ].copy()

    p1 = p1.sort_values(
        "retention_queue_rank"
    )

    columns = [
        "customer_id",
        "churn_probability",
        "arpu",
        "value_class",
        "retention_priority",
        "retention_queue_rank",
        "segment_value",
        "plan_type",
        "contract_type",
    ]

    st.dataframe(
        p1[
            columns
        ].head(15),
        width="stretch",
        hide_index=True,
        column_config={
            "churn_probability":
                st.column_config.ProgressColumn(
                    "Churn Probability",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                )
        },
    )

    st.caption(
        f"{len(silent):,} silent churners "
        "were identified in the completed analysis."
    )


# ============================================================
# CUSTOMER RISK
# ============================================================

def customer_risk_page() -> None:

    _, _, review = load_core_data()

    _, priorities, _ = (
        load_business_data()
    )

    page_header(
        "Customer Risk Explorer",
        (
            "Search scored customers and inspect "
            "churn risk, customer value and "
            "retention priority."
        ),
    )

    review_columns = [
        column
        for column in [
            "customer_id",
            "primary_review_driver",
            "review_domain",
            "review_queue",
            "decision_status",
            "proposed_review",
        ]
        if column in review.columns
    ]

    merged = priorities.merge(
        review[
            review_columns
        ],
        on="customer_id",
        how="left",
        validate="one_to_one",
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        search = st.text_input(
            "Customer ID",
            placeholder="Search customer ID",
        )

    with c2:

        selected_priority = (
            st.selectbox(
                "Retention Priority",
                [
                    "All"
                ]
                + sorted(
                    merged[
                        "retention_priority"
                    ]
                    .dropna()
                    .unique()
                    .tolist()
                ),
            )
        )

    with c3:

        selected_value = (
            st.selectbox(
                "Customer Value",
                [
                    "All"
                ]
                + sorted(
                    merged[
                        "value_class"
                    ]
                    .dropna()
                    .unique()
                    .tolist()
                ),
            )
        )

    selected_risk = st.selectbox(
        "Risk Class",
        [
            "All"
        ]
        + sorted(
            merged[
                "risk_class"
            ]
            .dropna()
            .unique()
            .tolist()
        ),
    )

    filtered = merged.copy()

    if search.strip():

        filtered = filtered.loc[
            filtered[
                "customer_id"
            ]
            .astype(str)
            .str.contains(
                search.strip(),
                case=False,
            )
        ]

    if selected_priority != "All":

        filtered = filtered.loc[
            filtered[
                "retention_priority"
            ].eq(
                selected_priority
            )
        ]

    if selected_value != "All":

        filtered = filtered.loc[
            filtered[
                "value_class"
            ].eq(
                selected_value
            )
        ]

    if selected_risk != "All":

        filtered = filtered.loc[
            filtered[
                "risk_class"
            ].eq(
                selected_risk
            )
        ]

    st.caption(
        f"Matching customers: {len(filtered):,}"
    )

    columns = [
        "customer_id",
        "churn_probability",
        "risk_class",
        "arpu",
        "value_class",
        "retention_priority",
        "retention_queue_rank",
        "segment_value",
        "plan_type",
        "contract_type",
        "probability_percentile",
    ]

    optional = [
        "primary_review_driver",
        "review_domain",
        "review_queue",
        "decision_status",
    ]

    for column in optional:

        if column in filtered.columns:
            columns.append(
                column
            )

    st.dataframe(
        filtered[
            columns
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "churn_probability":
                st.column_config.ProgressColumn(
                    "Churn Probability",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                )
        },
    )

    st.download_button(
        "Download Filtered Customer Risk Data",
        filtered.to_csv(
            index=False
        ),
        "connecttel_customer_risk.csv",
        "text/csv",
    )


# ============================================================
# SILENT CHURN
# ============================================================

def silent_churn_page() -> None:

    headline, _, silent = (
        load_business_data()
    )

    page_header(
        "Silent Churn Intelligence",
        (
            "Identify customers who churned "
            "without recorded complaint evidence."
        ),
    )

    total_churners = int(
        metric_value(
            headline,
            "Total churners",
        )
    )

    silent_count = int(
        metric_value(
            headline,
            "Silent churners",
        )
    )

    silent_share = metric_value(
        headline,
        "Silent share of all churners",
    )

    complaint_count = int(
        metric_value(
            headline,
            "Churners with complaints",
        )
    )

    cards = st.columns(4)

    cards[0].metric(
        "Total Churners",
        f"{total_churners:,}",
    )

    cards[1].metric(
        "Silent Churners",
        f"{silent_count:,}",
    )

    cards[2].metric(
        "Silent Share",
        f"{silent_share:.2%}",
    )

    cards[3].metric(
        "Complaint-Driven Churners",
        f"{complaint_count:,}",
    )

    left, right = st.columns(2)

    with left:

        region_counts = (
            silent[
                "region_circle"
            ]
            .value_counts()
            .rename_axis(
                "region_circle"
            )
            .reset_index(
                name="customers"
            )
        )

        figure = px.bar(
            region_counts,
            x="region_circle",
            y="customers",
            title="Silent Churn by Region",
            labels={
                "region_circle":
                    "Region",
                "customers":
                    "Customers",
            },
            color_discrete_sequence=[
                BLUE
            ],
            text="customers",
        )

        st.plotly_chart(
            configure_figure(
                figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    with right:

        plan_counts = (
            silent[
                "plan_type"
            ]
            .value_counts()
            .rename_axis(
                "plan_type"
            )
            .reset_index(
                name="customers"
            )
        )

        figure = px.pie(
            plan_counts,
            names="plan_type",
            values="customers",
            hole=0.6,
            title="Silent Churn by Plan Type",
        )

        st.plotly_chart(
            configure_figure(
                figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    st.subheader(
        "Silent Churn Customer Explorer"
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        selected_region = st.selectbox(
            "Region",
            [
                "All"
            ]
            + sorted(
                silent[
                    "region_circle"
                ]
                .dropna()
                .unique()
                .tolist()
            ),
        )

    with c2:

        selected_plan = st.selectbox(
            "Plan Type",
            [
                "All"
            ]
            + sorted(
                silent[
                    "plan_type"
                ]
                .dropna()
                .unique()
                .tolist()
            ),
        )

    with c3:

        selected_value = st.selectbox(
            "Value Segment",
            [
                "All"
            ]
            + sorted(
                silent[
                    "segment_value"
                ]
                .dropna()
                .unique()
                .tolist()
            ),
        )

    filtered = silent.copy()

    if selected_region != "All":

        filtered = filtered.loc[
            filtered[
                "region_circle"
            ].eq(
                selected_region
            )
        ]

    if selected_plan != "All":

        filtered = filtered.loc[
            filtered[
                "plan_type"
            ].eq(
                selected_plan
            )
        ]

    if selected_value != "All":

        filtered = filtered.loc[
            filtered[
                "segment_value"
            ].eq(
                selected_value
            )
        ]

    columns = [
        "customer_id",
        "region_circle",
        "plan_type",
        "contract_type",
        "tenure_months",
        "monthly_charges",
        "arpu",
        "segment_value",
        "network_issues_3m",
        "dropped_call_rate",
        "avg_data_speed_mbps",
        "app_logins_30d",
        "avg_payment_delay_days",
        "nps_score",
        "service_rating_last_6m",
        "received_competitor_offer_flag",
    ]

    st.dataframe(
        filtered[
            columns
        ],
        width="stretch",
        hide_index=True,
    )


# ============================================================
# SEGMENT INTELLIGENCE
# ============================================================

def segment_intelligence_page() -> None:

    page_header(
        "Segment Intelligence",
        (
            "Compare churn rates across customer "
            "segments and inspect the strongest "
            "observed churn-driver differences."
        ),
    )

    rates = report_csv(
        "segment_churn_drivers/"
        "segment_churn_rates.csv"
    )

    drivers = report_csv(
        "segment_churn_drivers/"
        "top_segment_churn_drivers.csv"
    )

    dimensions = sorted(
        rates[
            "segment_column"
        ]
        .dropna()
        .unique()
        .tolist()
    )

    selected_dimension = st.selectbox(
        "Segment Dimension",
        dimensions,
    )

    selected_rates = rates.loc[
        rates[
            "segment_column"
        ].eq(
            selected_dimension
        )
    ].copy()

    selected_rates = (
        selected_rates
        .sort_values(
            "churn_rate",
            ascending=False,
        )
    )

    if selected_rates.empty:

        st.warning(
            "No segment results are available."
        )

        return

    overall_rate = float(
        selected_rates[
            "overall_churn_rate"
        ].iloc[0]
    )

    highest = selected_rates.iloc[0]

    cards = st.columns(4)

    cards[0].metric(
        "Segments",
        len(
            selected_rates
        ),
    )

    cards[1].metric(
        "Overall Churn",
        f"{overall_rate:.2%}",
    )

    cards[2].metric(
        "Highest-Risk Segment",
        str(
            highest[
                "segment_value"
            ]
        ),
    )

    cards[3].metric(
        "Highest Segment Churn",
        f"{highest['churn_rate']:.2%}",
    )

    left, right = st.columns(2)

    with left:

        figure = px.bar(
            selected_rates,
            x="segment_value",
            y="churn_rate",
            title=(
                "Segment Churn Rate"
            ),
            labels={
                "segment_value":
                    "Segment",
                "churn_rate":
                    "Churn Rate",
            },
            color_discrete_sequence=[
                BLUE
            ],
        )

        figure.update_yaxes(
            tickformat=".0%"
        )

        figure.add_hline(
            y=overall_rate,
            line_dash="dash",
            annotation_text="Overall",
        )

        st.plotly_chart(
            configure_figure(
                figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    with right:

        figure = px.bar(
            selected_rates.sort_values(
                "churn_lift_vs_overall"
            ),
            x="churn_lift_vs_overall",
            y="segment_value",
            orientation="h",
            title="Churn Lift vs Overall",
            labels={
                "segment_value": "",
                "churn_lift_vs_overall":
                    "Churn Lift",
            },
            color_discrete_sequence=[
                CYAN
            ],
        )

        figure.add_vline(
            x=1.0,
            line_dash="dash",
        )

        st.plotly_chart(
            configure_figure(
                figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    st.subheader(
        "Segment Churn Drivers"
    )

    segment_options = sorted(
        drivers.loc[
            drivers[
                "segment_column"
            ].eq(
                selected_dimension
            ),
            "segment_value",
        ]
        .dropna()
        .unique()
        .tolist()
    )

    if not segment_options:

        st.info(
            "No driver analysis available."
        )

        return

    selected_segment = st.selectbox(
        "Segment",
        segment_options,
    )

    selected_drivers = drivers.loc[
        drivers[
            "segment_column"
        ].eq(
            selected_dimension
        )
        & drivers[
            "segment_value"
        ].eq(
            selected_segment
        )
    ].copy()

    selected_drivers = (
        selected_drivers
        .sort_values(
            "driver_rank"
        )
    )

    figure = px.bar(
        selected_drivers.sort_values(
            "absolute_effect"
        ),
        x="absolute_effect",
        y="feature",
        orientation="h",
        color="business_domain",
        title=(
            f"Top Drivers — {selected_segment}"
        ),
        labels={
            "absolute_effect":
                "Absolute Effect",
            "feature":
                "Feature",
        },
    )

    st.plotly_chart(
        configure_figure(
            figure,
            470,
        ),
        width="stretch",
        config={
            "displayModeBar": False
        },
    )

    st.dataframe(
        selected_drivers[
            [
                "driver_rank",
                "feature",
                "business_domain",
                "direction",
                "driver_strength",
                "churner_mean",
                "non_churner_mean",
                "absolute_effect",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Observed driver relationships are "
        "associations and do not establish causality."
    )


# ============================================================
# NETWORK & QoS
# ============================================================

def network_qos_page() -> None:

    page_header(
        "Network & QoS Intelligence",
        (
            "Regional churn and service-quality "
            "signals for network operations."
        ),
    )

    data = report_csv(
        "region_qos_analysis/"
        "top_qos_risk_regions.csv"
    )

    if data.empty:

        st.warning(
            "No Network/QoS results available."
        )

        return

    region_summary = (
        data[
            [
                "region_value",
                "customers",
                "churners",
                "churn_rate",
            ]
        ]
        .drop_duplicates(
            subset=[
                "region_value"
            ]
        )
    )

    highest_region = (
        region_summary
        .sort_values(
            "churn_rate",
            ascending=False,
        )
        .iloc[0]
    )

    strongest_signal = (
        data
        .sort_values(
            "absolute_effect",
            ascending=False,
        )
        .iloc[0]
    )

    cards = st.columns(4)

    cards[0].metric(
        "Regions Analysed",
        region_summary[
            "region_value"
        ].nunique(),
    )

    cards[1].metric(
        "Highest Churn Region",
        str(
            highest_region[
                "region_value"
            ]
        ),
    )

    cards[2].metric(
        "Highest Regional Churn",
        f"{highest_region['churn_rate']:.2%}",
    )

    cards[3].metric(
        "Strongest QoS Signal",
        str(
            strongest_signal[
                "qos_feature"
            ]
        ),
    )

    left, right = st.columns(2)

    with left:

        figure = px.bar(
            region_summary.sort_values(
                "churn_rate",
                ascending=False,
            ),
            x="region_value",
            y="churn_rate",
            title="Regional Churn Rate",
            labels={
                "region_value":
                    "Region",
                "churn_rate":
                    "Churn Rate",
            },
            color_discrete_sequence=[
                BLUE
            ],
        )

        figure.update_yaxes(
            tickformat=".0%"
        )

        st.plotly_chart(
            configure_figure(
                figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    with right:

        figure = px.bar(
            data.sort_values(
                "absolute_effect"
            ),
            x="absolute_effect",
            y="region_value",
            orientation="h",
            color="qos_feature",
            title="QoS Signal by Region",
            labels={
                "absolute_effect":
                    "Absolute Effect",
                "region_value":
                    "Region",
            },
        )

        st.plotly_chart(
            configure_figure(
                figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    st.subheader(
        "Network Operations Priority"
    )

    st.dataframe(
        data[
            [
                "region_value",
                "customers",
                "churners",
                "churn_rate",
                "qos_feature",
                "churner_mean",
                "non_churner_mean",
                "direction",
                "absolute_effect",
                "qos_signal_strength",
            ]
        ],
        width="stretch",
        hide_index=True,
    )


# ============================================================
# RETENTION OPERATIONS
# ============================================================

def retention_page() -> None:

    _, _, review = load_core_data()

    page_header(
        "Retention Operations",
        (
            "Human-review retention workflow "
            "for churn-risk customers."
        ),
    )

    st.warning(
        "Retention actions require business review "
        "before customer contact."
    )

    domains = sorted(
        review[
            "review_domain"
        ]
        .dropna()
        .unique()
        .tolist()
    )

    selected_domain = st.multiselect(
        "Review Domains",
        domains,
    )

    filtered = review.copy()

    if selected_domain:

        filtered = filtered.loc[
            filtered[
                "review_domain"
            ].isin(
                selected_domain
            )
        ]

    left, right = st.columns(2)

    with left:

        counts = (
            filtered[
                "review_domain"
            ]
            .value_counts()
            .reset_index(
                name="customers"
            )
        )

        figure = px.pie(
            counts,
            names="review_domain",
            values="customers",
            hole=0.62,
            title="Retention Workload by Domain",
        )

        st.plotly_chart(
            configure_figure(
                figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    with right:

        counts = (
            filtered[
                "primary_review_driver"
            ]
            .value_counts()
            .head(12)
            .reset_index(
                name="customers"
            )
        )

        figure = px.bar(
            counts.sort_values(
                "customers"
            ),
            x="customers",
            y="primary_review_driver",
            orientation="h",
            title="Most Frequent Review Drivers",
            color_discrete_sequence=[
                CYAN
            ],
        )

        st.plotly_chart(
            configure_figure(
                figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True,
    )


# ============================================================
# OPERATIONAL THRESHOLD & CAPACITY
# ============================================================

def operational_threshold_page() -> None:

    page_header(
        "Operational Threshold & Capacity",
        (
            "Translate churn probabilities into "
            "retention workload and capacity."
        ),
    )

    existing = report_csv(
        "operational_threshold_analysis/"
        "existing_threshold_performance.csv"
    )

    capacity = report_csv(
        "operational_threshold_analysis/"
        "retention_capacity_lookup.csv"
    )

    row = existing.iloc[0]

    cards = st.columns(6)

    cards[0].metric(
        "Current Threshold",
        f"{row['threshold']:.5f}",
    )

    cards[1].metric(
        "Customers Targeted",
        f"{int(row['targeted_customers']):,}",
    )

    cards[2].metric(
        "Contact Rate",
        f"{row['contact_rate']:.1%}",
    )

    cards[3].metric(
        "Precision",
        f"{row['precision']:.1%}",
    )

    cards[4].metric(
        "Recall",
        f"{row['recall']:.1%}",
    )

    cards[5].metric(
        "F1 Score",
        f"{row['f1']:.3f}",
    )

    st.warning(
        "The analytical threshold should be "
        "adjusted to actual retention-team capacity."
    )

    total_scored = int(
        row[
            "total_scored_customers"
        ]
    )

    selected_capacity = st.slider(
        "Maximum Customers Retention Team Can Contact",
        min_value=1,
        max_value=total_scored,
        value=min(
            500,
            total_scored,
        ),
        step=1,
    )

    distance = (
        capacity[
            "targeted_customers"
        ]
        - selected_capacity
    ).abs()

    capacity_row = capacity.loc[
        distance.idxmin()
    ]

    results = st.columns(6)

    results[0].metric(
        "Required Threshold",
        f"{capacity_row['threshold']:.4f}",
    )

    results[1].metric(
        "Customers",
        f"{int(capacity_row['targeted_customers']):,}",
    )

    results[2].metric(
        "Precision",
        f"{capacity_row['precision']:.1%}",
    )

    results[3].metric(
        "Churn Capture",
        f"{capacity_row['churn_capture_rate']:.1%}",
    )

    results[4].metric(
        "Contact Rate",
        f"{capacity_row['contact_rate']:.1%}",
    )

    results[5].metric(
        "Average Targeted ARPU",
        f"{capacity_row['average_targeted_arpu']:.2f}",
    )

    chart_data = (
        capacity
        .sort_values(
            "targeted_customers"
        )
    )

    figure = px.line(
        chart_data,
        x="targeted_customers",
        y="churn_capture_rate",
        title="Capacity vs Churn Capture",
        labels={
            "targeted_customers":
                "Customers Targeted",
            "churn_capture_rate":
                "Churn Capture Rate",
        },
    )

    figure.update_yaxes(
        tickformat=".0%"
    )

    figure.add_vline(
        x=selected_capacity,
        line_dash="dash",
        annotation_text="Selected Capacity",
    )

    st.plotly_chart(
        configure_figure(
            figure,
            430,
        ),
        width="stretch",
        config={
            "displayModeBar": False
        },
    )

    left, right = st.columns(2)

    with left:

        precision_figure = px.line(
            chart_data,
            x="targeted_customers",
            y="precision",
            title="Capacity vs Precision",
            labels={
                "targeted_customers":
                    "Customers Targeted",
                "precision":
                    "Precision",
            },
        )

        precision_figure.update_yaxes(
            tickformat=".0%"
        )

        st.plotly_chart(
            configure_figure(
                precision_figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    with right:

        contact_figure = px.line(
            chart_data,
            x="threshold",
            y="contact_rate",
            title="Threshold vs Contact Rate",
            labels={
                "threshold":
                    "Threshold",
                "contact_rate":
                    "Contact Rate",
            },
        )

        contact_figure.update_yaxes(
            tickformat=".0%"
        )

        st.plotly_chart(
            configure_figure(
                contact_figure
            ),
            width="stretch",
            config={
                "displayModeBar": False
            },
        )


# ============================================================
# RETENTION ACTIONS
# ============================================================

def retention_actions_page() -> None:

    page_header(
        "Retention Action Mapping",
        (
            "Translate segment-level churn drivers "
            "into practical business-team actions."
        ),
    )

    primary = report_csv(
        "retention_actions/"
        "primary_retention_action_by_segment.csv"
    )

    recommendations = report_csv(
        "retention_actions/"
        "segment_retention_recommendations.csv"
    )

    cards = st.columns(4)

    cards[0].metric(
        "Segments Covered",
        f"{len(primary):,}",
    )

    cards[1].metric(
        "Business Teams",
        f"{primary['business_team'].nunique():,}",
    )

    cards[2].metric(
        "Intervention Types",
        f"{primary['intervention_type'].nunique():,}",
    )

    important = (
        primary[
            "action_priority"
        ]
        .isin(
            [
                "Priority 1",
                "Priority 2",
            ]
        )
        .sum()
    )

    cards[3].metric(
        "Higher-Priority Actions",
        f"{int(important):,}",
    )

    dimensions = sorted(
        primary[
            "segment_column"
        ]
        .dropna()
        .unique()
        .tolist()
    )

    selected_dimension = st.selectbox(
        "Segment Dimension",
        dimensions,
        key="action_dimension",
    )

    filtered = primary.loc[
        primary[
            "segment_column"
        ].eq(
            selected_dimension
        )
    ].copy()

    st.subheader(
        "Primary Retention Actions"
    )

    st.dataframe(
        filtered[
            [
                "segment_value",
                "segment_churn_rate",
                "feature",
                "business_domain",
                "direction",
                "driver_strength",
                "action_priority",
                "business_team",
                "intervention_type",
                "retention_action",
                "recommended_next_step",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    team_counts = (
        primary[
            "business_team"
        ]
        .value_counts()
        .rename_axis(
            "business_team"
        )
        .reset_index(
            name="actions"
        )
        .sort_values(
            "actions"
        )
    )

    figure = px.bar(
        team_counts,
        x="actions",
        y="business_team",
        orientation="h",
        title="Retention Actions by Business Team",
        color_discrete_sequence=[
            CYAN
        ],
        text="actions",
    )

    st.plotly_chart(
        configure_figure(
            figure
        ),
        width="stretch",
        config={
            "displayModeBar": False
        },
    )

    segment_options = sorted(
        recommendations.loc[
            recommendations[
                "segment_column"
            ].eq(
                selected_dimension
            ),
            "segment_value",
        ]
        .dropna()
        .unique()
        .tolist()
    )

    if segment_options:

        selected_segment = st.selectbox(
            "Detailed Segment",
            segment_options,
            key="action_segment",
        )

        details = recommendations.loc[
            recommendations[
                "segment_column"
            ].eq(
                selected_dimension
            )
            & recommendations[
                "segment_value"
            ].eq(
                selected_segment
            )
        ].sort_values(
            "driver_rank"
        )

        st.dataframe(
            details[
                [
                    "driver_rank",
                    "feature",
                    "business_domain",
                    "direction",
                    "driver_strength",
                    "action_priority",
                    "intervention_type",
                    "retention_action",
                    "recommended_next_step",
                    "business_team",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    st.warning(
        "Retention recommendations are "
        "decision-support guidance and should "
        "not automatically trigger customer actions."
    )


# ============================================================
# BUSINESS INSIGHTS
# ============================================================

def business_insights_page() -> None:

    headline, priorities, silent = (
        load_business_data()
    )

    segment_rates = report_csv(
        "segment_churn_drivers/"
        "segment_churn_rates.csv"
    )

    qos = report_csv(
        "region_qos_analysis/"
        "top_qos_risk_regions.csv"
    )

    threshold = report_csv(
        "operational_threshold_analysis/"
        "existing_threshold_performance.csv"
    )

    actions = report_csv(
        "retention_actions/"
        "primary_retention_action_by_segment.csv"
    )

    page_header(
        "Business Insights",
        (
            "Executive interpretation of churn risk, "
            "customer value, service quality and "
            "retention opportunities."
        ),
    )

    highest_segment = (
        segment_rates
        .sort_values(
            "churn_rate",
            ascending=False,
        )
        .iloc[0]
    )

    highest_region = (
        qos
        .sort_values(
            "churn_rate",
            ascending=False,
        )
        .iloc[0]
    )

    threshold_row = (
        threshold.iloc[0]
    )

    p1_count = int(
        metric_value(
            headline,
            "P1 High Risk + High Value",
        )
    )

    silent_count = int(
        metric_value(
            headline,
            "Silent churners",
        )
    )

    silent_share = metric_value(
        headline,
        "Silent share of all churners",
    )

    st.subheader(
        "Key Business Findings"
    )

    st.markdown(
        f"""
### Customer Risk

**{p1_count:,} customers** fall into the highest-priority
**High Risk + High Value** retention group.

### Silent Churn

**{silent_count:,} churners** showed no recorded complaint evidence,
representing approximately **{silent_share:.1%} of all churners**.

### Highest-Risk Segment

The highest observed segment churn rate is
**{highest_segment['churn_rate']:.1%}**
for **{highest_segment['segment_value']}**
within **{highest_segment['segment_column']}**.

### Network / QoS

The highest regional churn rate among the analysed regions is
**{highest_region['churn_rate']:.1%}**
in **{highest_region['region_value']}**.

The strongest reported QoS indicator for this regional analysis is
**{highest_region['qos_feature']}**.

### Retention Capacity

The analytical threshold of
**{threshold_row['threshold']:.5f}**
targets **{int(threshold_row['targeted_customers']):,} customers**
and captures approximately
**{threshold_row['churn_capture_rate']:.1%} of observed churners**.

This contact volume should be adjusted to actual retention-team capacity.
"""
    )

    st.subheader(
        "Business Teams Involved"
    )

    team_counts = (
        actions[
            "business_team"
        ]
        .value_counts()
        .rename_axis(
            "business_team"
        )
        .reset_index(
            name="segments"
        )
    )

    st.dataframe(
        team_counts,
        width="stretch",
        hide_index=True,
    )

    st.info(
        "These findings support prioritization "
        "and investigation. Observed associations "
        "do not prove causal treatment effects."
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

def performance_page() -> None:

    page_header(
        "Model Performance",
        (
            "Model comparison, evaluation, "
            "calibration and threshold evidence."
        ),
    )

    st.warning(
        "The tuned-model evaluation reused the "
        "model-comparison test cohort. Metrics "
        "should therefore not be interpreted as "
        "a pristine independent final holdout."
    )

    comparison = output_csv(
        "models/"
        "model_comparison.csv"
    )

    tuned = output_csv(
        "final_evaluation/"
        "tuned_catboost_metrics.csv"
    )

    calibration = output_csv(
        "calibration/"
        "calibration_comparison.csv"
    )

    threshold = output_csv(
        "threshold_analysis/"
        "training_oof_threshold_analysis.csv"
    )

    row = tuned.iloc[0]

    cards = st.columns(5)

    metrics = [
        (
            "ROC AUC",
            "roc_auc",
        ),
        (
            "PR AUC",
            "pr_auc",
        ),
        (
            "Precision",
            "precision",
        ),
        (
            "Recall",
            "recall",
        ),
        (
            "F1",
            "f1",
        ),
    ]

    for column, (
        name,
        key,
    ) in zip(
        cards,
        metrics,
    ):

        column.metric(
            name,
            f"{row[key]:.4f}",
        )

    tabs = st.tabs(
        [
            "Model Comparison",
            "Calibration",
            "Threshold Analysis",
        ]
    )

    with tabs[0]:

        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True,
        )

    with tabs[1]:

        st.dataframe(
            calibration,
            width="stretch",
            hide_index=True,
        )

        image_path = (
            OUTPUTS
            / "calibration"
            / "calibration_curve.png"
        )

        if image_path.exists():

            st.image(
                str(
                    image_path
                ),
                caption=(
                    "Probability Calibration Curve"
                ),
            )

    with tabs[2]:

        st.dataframe(
            threshold,
            width="stretch",
            hide_index=True,
        )


# ============================================================
# MODEL EXPLAINABILITY
# ============================================================

def explainability_page() -> None:

    page_header(
        "Model Explainability",
        (
            "Global feature importance and "
            "customer-level SHAP explanations."
        ),
    )

    st.info(
        "SHAP and feature importance explain "
        "model behaviour, not proven causal effects."
    )

    importance = output_csv(
        "explainability/"
        "catboost_aggregated_feature_importance.csv"
    )

    explanations = output_csv(
        "customer_explanations/"
        "customer_top_driver_explanations.csv"
    )

    top = (
        importance
        .sort_values(
            "importance",
            ascending=False,
        )
        .head(15)
        .sort_values(
            "importance"
        )
    )

    figure = px.bar(
        top,
        x="importance",
        y="feature",
        orientation="h",
        title="Top 15 Global Feature Importances",
        color_discrete_sequence=[
            BLUE
        ],
    )

    st.plotly_chart(
        configure_figure(
            figure,
            520,
        ),
        width="stretch",
        config={
            "displayModeBar": False
        },
    )

    customer = st.selectbox(
        "Customer Explanation",
        explanations[
            "customer_id"
        ]
        .astype(str)
        .tolist(),
    )

    selected = explanations.loc[
        explanations[
            "customer_id"
        ]
        .astype(str)
        .eq(
            customer
        )
    ].iloc[0]

    st.metric(
        "Calibrated Churn Probability",
        f"{selected['calibrated_churn_probability']:.2%}",
    )

    rows = []

    for rank in range(
        1,
        4,
    ):

        rows.append(
            {
                "Rank":
                    rank,

                "Driver":
                    selected[
                        f"driver_{rank}"
                    ],

                "Effect":
                    selected[
                        f"driver_{rank}_effect"
                    ],

                "SHAP Value":
                    selected[
                        f"driver_{rank}_shap"
                    ],
            }
        )

    st.dataframe(
        pd.DataFrame(
            rows
        ),
        width="stretch",
        hide_index=True,
    )


# ============================================================
# NAVIGATION
# ============================================================

PAGES = {
    "📊 Executive Overview":
        overview_page,

    "💼 Business Insights":
        business_insights_page,

    "👥 Customer Risk":
        customer_risk_page,

    "🔇 Silent Churn":
        silent_churn_page,

    "🧩 Segment Intelligence":
        segment_intelligence_page,

    "📡 Network & QoS":
        network_qos_page,

    "🎯 Retention Operations":
        retention_page,

    "📈 Threshold & Capacity":
        operational_threshold_page,

    "🧭 Retention Actions":
        retention_actions_page,

    "🧠 Model Performance":
        performance_page,

    "🔍 Model Explainability":
        explainability_page,
}


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title(
        "📡 ConnectTel"
    )

    st.caption(
        "Churn Intelligence"
    )

    selected_page = st.radio(
        "Navigation",
        list(
            PAGES
        ),
        label_visibility="collapsed",
    )

    st.divider()

    st.caption(
        "Analytics & Retention Decision Support"
    )

    st.caption(
        "Python • Machine Learning • Business Intelligence"
    )


# ============================================================
# RENDER SELECTED PAGE
# ============================================================

PAGES[
    selected_page
]()