import streamlit as st
from datetime import date
import re
import time
import analysis_utils as analysis_core
import research_utils as research_core
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis_utils import (
    CANDIDATE_RULE_PRESETS,
    EXPERIMENT_COST_PRESETS,
    MAX_CROSS_SECTIONAL_TICKERS,
    build_workspace_state_payload,
    build_model_metrics_dataframe,
    count_multi_stock_input_items,
    format_metric_value_or_fallback,
    format_model_name_list,
    get_model_short_name,
    get_valid_metric_df,
    parse_multi_stock_codes,
    build_candidate_rule_calibration,
    build_candidate_rule_context_analysis,
    build_candidate_rule_robustness,
    safe_metric_row,
    safe_metric_sorted_df,
    safe_metric_spread,
    summarize_metric_leader,
)
from features import (
    FEATURE_GROUPS,
    get_feature_columns_for_groups,
    normalize_feature_group_selection,
)
from market_data import (
    build_workflow_data_source_summary,
    get_market_monitoring_catalog,
    get_research_data_source_catalog,
    normalize_market_data_source,
    normalize_monitor_refresh_interval,
)
from model import MODEL_NAMES
from research_utils import (
    build_manual_decision_log_record,
    build_research_snapshot_record,
    build_research_history_row_display,
    dataframe_to_csv_bytes,
    format_comparison_display_value,
    load_manual_decision_log_records,
    load_research_snapshot_records,
    prepare_research_management_bundle,
    save_manual_decision_log_records,
    save_research_snapshot_records,
    upsert_manual_decision_log_record,
)
from service_facade import (
    run_candidate_pipeline_service,
    run_manual_decision_review_service,
    run_multi_stock_research_service,
    run_posterior_validation_service,
    run_replay_workflow_service,
    run_snapshot_review_service,
    run_workspace_research_service,
)

MAX_RESEARCH_HISTORY = 10
MAX_CANDIDATE_HISTORY = 10
MAX_RESEARCH_SNAPSHOTS = 30
MAX_MANUAL_DECISION_LOGS = 200


def build_workspace_research_request(request_config=None, **kwargs):
    builder = getattr(analysis_core, "build_workspace_research_request", None)
    request_payload = dict(request_config or {})
    request_payload.update(kwargs)
    if callable(builder):
        return builder(request_payload)
    return request_payload


def build_multi_stock_research_request(request_config=None, **kwargs):
    builder = getattr(analysis_core, "build_multi_stock_research_request", None)
    request_payload = dict(request_config or {})
    request_payload.update(kwargs)
    if callable(builder):
        return builder(request_payload)
    return request_payload


def build_candidate_pipeline_request(request_config=None, **kwargs):
    builder = getattr(analysis_core, "build_candidate_pipeline_request", None)
    request_payload = dict(request_config or {})
    request_payload.update(kwargs)
    if callable(builder):
        return builder(request_payload)
    return request_payload


def build_posterior_validation_request(request_config=None, **kwargs):
    builder = getattr(analysis_core, "build_posterior_validation_request", None)
    request_payload = dict(request_config or {})
    request_payload.update(kwargs)
    if callable(builder):
        return builder(request_payload)
    return request_payload


def build_replay_workflow_request(request_config=None, **kwargs):
    builder = getattr(analysis_core, "build_replay_workflow_request", None)
    request_payload = dict(request_config or {})
    request_payload.update(kwargs)
    if callable(builder):
        return builder(request_payload)
    return request_payload


def build_manual_decision_review_request(request_config=None, **kwargs):
    builder = getattr(analysis_core, "build_manual_decision_review_request", None)
    request_payload = dict(request_config or {})
    request_payload.update(kwargs)
    if callable(builder):
        return builder(request_payload)
    return request_payload


def build_snapshot_review_request(request_config=None, **kwargs):
    builder = getattr(research_core, "build_snapshot_review_request", None)
    request_payload = dict(request_config or {})
    request_payload.update(kwargs)
    if callable(builder):
        return builder(request_payload)
    return request_payload


def format_selection_summary(selected_items):
    return "、".join(str(item) for item in selected_items)


def build_uploaded_df_signature(uploaded_df):
    if uploaded_df is None or uploaded_df.empty:
        return None

    signature_columns = [
        column_name
        for column_name in ["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]
        if column_name in uploaded_df.columns
    ]
    if not signature_columns:
        signature_columns = uploaded_df.columns.tolist()

    signature_df = uploaded_df[signature_columns].copy()
    if "Date" in signature_df.columns:
        signature_df["Date"] = pd.to_datetime(signature_df["Date"], errors="coerce").astype(str)

    return {
        "shape": tuple(uploaded_df.shape),
        "columns": tuple(signature_columns),
        "digest": int(pd.util.hash_pandas_object(signature_df, index=True).sum()),
    }


def build_analysis_request_signature(request_snapshot):
    return {
        "scope_mode": request_snapshot.get("scope_mode"),
        "data_source": request_snapshot.get("data_source"),
        "active_ticker": request_snapshot.get("active_ticker"),
        "active_ticker_list": tuple(request_snapshot.get("active_ticker_list", [])),
        "start_date": str(request_snapshot.get("start_date")),
        "end_date": str(request_snapshot.get("end_date")),
        "feature_groups": tuple(request_snapshot.get("selected_feature_groups", [])),
        "feature_columns": tuple(request_snapshot.get("selected_feature_columns", [])),
        "primary_model": request_snapshot.get("primary_model_name"),
        "strategy_mode": request_snapshot.get("strategy_label"),
        "trade_cost_pct": float(request_snapshot.get("trade_cost_pct", 0)),
        "slippage_pct": float(request_snapshot.get("slippage_pct", 0)),
        "robustness_window_count": int(request_snapshot.get("robustness_window_count", 0)),
        "robustness_validation_mode": request_snapshot.get("robustness_validation_mode"),
        "experiment_strategy_modes": tuple(request_snapshot.get("experiment_strategy_modes", [])),
        "experiment_model_names": tuple(request_snapshot.get("experiment_model_names", [])),
        "experiment_cost_levels": tuple(request_snapshot.get("experiment_cost_levels", [])),
        "experiment_window_counts": tuple(request_snapshot.get("experiment_window_counts", [])),
        "uploaded_df_signature": build_uploaded_df_signature(request_snapshot.get("uploaded_df")),
    }


def build_candidate_deep_signature(
    analysis_signature,
    rule_config,
    ranking_metric,
    ranking_sort_ascending,
    rule_preset="",
):
    return {
        "analysis_signature": analysis_signature,
        "rule_preset": rule_preset,
        "rule_config": {
            "min_excess_return": float(rule_config.get("min_excess_return", 0)),
            "min_win_rate": float(rule_config.get("min_win_rate", 0)),
            "min_positive_window_count": int(rule_config.get("min_positive_window_count", 0)),
            "max_drawdown": float(rule_config.get("max_drawdown", 0)),
            "max_rank_position": int(rule_config.get("max_rank_position", 0)),
        },
        "ranking_metric": ranking_metric,
        "ranking_sort_ascending": bool(ranking_sort_ascending),
    }


def build_candidate_replay_signature(candidate_deep_signature, replay_step, max_replay_dates):
    return {
        "candidate_deep_signature": candidate_deep_signature,
        "replay_step": int(replay_step),
        "max_replay_dates": int(max_replay_dates),
    }


def build_model_review_signature(
    candidate_deep_signature,
    primary_model_name,
    replay_step,
    max_replay_dates,
    include_replay_review,
):
    return {
        "candidate_deep_signature": candidate_deep_signature,
        "primary_model_name": primary_model_name,
        "include_replay_review": bool(include_replay_review),
        "replay_signature": (
            build_candidate_replay_signature(
                candidate_deep_signature,
                replay_step,
                max_replay_dates,
            )
            if include_replay_review
            else None
        ),
    }


def build_joint_comparison_signature(
    candidate_deep_signature,
    primary_model_name,
    selected_feature_groups,
    current_rule_preset,
    replay_step,
    max_replay_dates,
    include_replay_review,
):
    return {
        "candidate_deep_signature": candidate_deep_signature,
        "primary_model_name": primary_model_name,
        "selected_feature_groups": tuple(selected_feature_groups),
        "current_rule_preset": current_rule_preset,
        "include_replay_review": bool(include_replay_review),
        "replay_signature": (
            build_candidate_replay_signature(
                candidate_deep_signature,
                replay_step,
                max_replay_dates,
            )
            if include_replay_review
            else None
        ),
    }


def build_broader_coverage_signature(
    candidate_deep_signature,
    selected_feature_groups,
    current_rule_preset,
    replay_step,
    max_replay_dates,
    include_replay_review,
):
    return {
        "candidate_deep_signature": candidate_deep_signature,
        "selected_feature_groups": tuple(selected_feature_groups),
        "current_rule_preset": current_rule_preset,
        "include_replay_review": bool(include_replay_review),
        "replay_signature": (
            build_candidate_replay_signature(
                candidate_deep_signature,
                replay_step,
                max_replay_dates,
            )
            if include_replay_review
            else None
        ),
    }


def build_combination_retention_signature(
    candidate_deep_signature,
    primary_model_name,
    selected_feature_groups,
    current_rule_preset,
    replay_step,
    max_replay_dates,
    include_replay_review,
):
    return {
        "management_version": "v67_champion_challenger",
        "candidate_deep_signature": candidate_deep_signature,
        "primary_model_name": primary_model_name,
        "selected_feature_groups": tuple(selected_feature_groups),
        "current_rule_preset": current_rule_preset,
        "include_replay_review": bool(include_replay_review),
        "replay_signature": (
            build_candidate_replay_signature(
                candidate_deep_signature,
                replay_step,
                max_replay_dates,
            )
            if include_replay_review
            else None
        ),
    }


def build_market_monitor_signature(
    analysis_signature,
    primary_model_name,
    selected_feature_groups,
    current_rule_preset,
    data_source,
    monitoring_source_mode,
    monitoring_refresh_interval_seconds,
    monitoring_refresh_token,
    ticker_list,
    priority_ticker,
    leading_rule="",
    context_label="",
):
    return {
        "analysis_signature": analysis_signature,
        "primary_model_name": primary_model_name,
        "selected_feature_groups": tuple(selected_feature_groups),
        "current_rule_preset": current_rule_preset,
        "data_source": data_source,
        "monitoring_source_mode": monitoring_source_mode,
        "monitoring_refresh_interval_seconds": int(monitoring_refresh_interval_seconds or 0),
        "monitoring_refresh_token": monitoring_refresh_token,
        "ticker_list": tuple(ticker_list),
        "priority_ticker": priority_ticker or "",
        "leading_rule": leading_rule or "",
        "context_label": context_label or "",
    }


def build_market_monitor_refresh_token(
    refresh_interval_seconds,
    refresh_nonce=0,
    now_ts=None,
):
    normalized_interval = normalize_monitor_refresh_interval(refresh_interval_seconds)
    safe_nonce = int(refresh_nonce or 0)
    if normalized_interval <= 0:
        return f"manual:{safe_nonce}"
    current_ts = float(now_ts if now_ts is not None else time.time())
    refresh_bucket = int(current_ts // normalized_interval)
    return f"poll:{normalized_interval}:{refresh_bucket}:{safe_nonce}"


WORKSPACE_LAYER_OPTIONS = [
    "核心分析",
    "模型 / 策略研究",
    "特征 / 因子研究",
    "稳健性 / 实验",
    "横截面研究",
    "结果管理",
]

WORKSPACE_EXTENSION_LAYER_MAP = {
    "模型 / 策略研究": {
        "include_model_research": True,
        "include_feature_research": False,
        "include_experiment_research": False,
    },
    "特征 / 因子研究": {
        "include_model_research": False,
        "include_feature_research": True,
        "include_experiment_research": False,
    },
    "稳健性 / 实验": {
        "include_model_research": False,
        "include_feature_research": False,
        "include_experiment_research": True,
    },
}


def resolve_workspace_extension_flags(active_workspace_layer):
    return dict(
        WORKSPACE_EXTENSION_LAYER_MAP.get(
            active_workspace_layer,
            {
                "include_model_research": False,
                "include_feature_research": False,
                "include_experiment_research": False,
            },
        )
    )


def merge_workspace_extension_bundle(target_bundle, extension_bundle):
    if not isinstance(target_bundle, dict) or not isinstance(extension_bundle, dict):
        return target_bundle

    for key in [
        "model_research_overview_df",
        "feature_research_summary_df",
        "experiment_summary_df",
    ]:
        extension_value = extension_bundle.get(key)
        if isinstance(extension_value, pd.DataFrame) and not extension_value.empty:
            target_bundle[key] = extension_value

    if extension_bundle.get("experiment_meta"):
        target_bundle["experiment_meta"] = extension_bundle["experiment_meta"]

    existing_perf = dict(target_bundle.get("extension_performance", {}))
    existing_perf.update(extension_bundle.get("extension_performance", {}))
    target_bundle["extension_performance"] = existing_perf
    target_bundle["included_layers"] = {
        **dict(target_bundle.get("included_layers", {})),
        **dict(extension_bundle.get("included_layers", {})),
    }
    return target_bundle


def sync_active_workspace_layer_from_widget():
    selected_layer = st.session_state.get("workspace_layer_widget", WORKSPACE_LAYER_OPTIONS[0])
    if selected_layer not in WORKSPACE_LAYER_OPTIONS:
        selected_layer = WORKSPACE_LAYER_OPTIONS[0]
        st.session_state["workspace_layer_widget"] = selected_layer
    st.session_state["active_workspace_layer"] = selected_layer
    st.session_state["active_research_section"] = selected_layer


def render_experiment_checklist(title, options, session_key, key_prefix):
    selected_values = st.session_state.get(session_key, [])
    checkbox_keys = {}

    for option in options:
        checkbox_key = f"{key_prefix}_{str(option).lower().replace('/', '_').replace(' ', '_')}"
        checkbox_keys[option] = checkbox_key

        if checkbox_key not in st.session_state:
            st.session_state[checkbox_key] = option in selected_values

    current_selected = [option for option in options if st.session_state[checkbox_keys[option]]]

    with st.expander(f"{title}（已选 {len(current_selected)} 项）", expanded=False):
        for option in options:
            st.checkbox(str(option), key=checkbox_keys[option])

    selected_items = [option for option in options if st.session_state[checkbox_keys[option]]]
    st.session_state[session_key] = selected_items

    if selected_items:
        st.caption(f"已选：{format_selection_summary(selected_items)}")
    else:
        st.caption("当前未选择，实验比较不会执行。")

    return selected_items


def render_workspace_group_header(anchor_id, kicker, title, desc):
    st.markdown(
        f"""
        <div id="{anchor_id}" class="workspace-anchor"></div>
        <div class="workspace-group">
            <div class="workspace-group-kicker">{kicker}</div>
            <div class="workspace-group-title">{title}</div>
            <div class="workspace-group-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_workspace_stage_card(step_label, title, desc):
    st.markdown(
        f"""
        <div class="workspace-stage-card">
            <div class="workspace-stage-step">{step_label}</div>
            <div class="workspace-stage-title">{title}</div>
            <div class="workspace-stage-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_upload_template_bytes():
    template_df = pd.DataFrame(
        [
            {
                "Ticker": "600519",
                "Date": "2025-01-02",
                "Open": 1680.0,
                "High": 1695.0,
                "Low": 1672.0,
                "Close": 1688.0,
                "Volume": 3250000,
            }
        ]
    )

    return template_df.to_csv(index=False).encode("utf-8-sig")


def normalize_upload_header(value):
    if pd.isna(value):
        return ""

    return str(value).strip().lower()


def detect_upload_header_row(raw_df, required_columns, scan_rows=10):
    required_header_set = {column.lower() for column in required_columns}
    max_scan_rows = min(scan_rows, len(raw_df))

    for row_index in range(max_scan_rows):
        row_values = {
            normalize_upload_header(value)
            for value in raw_df.iloc[row_index].tolist()
        }
        row_values.discard("")

        if required_header_set.issubset(row_values):
            return row_index

    return None


def load_uploaded_data(uploaded_file):
    required_columns = ["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]
    numeric_columns = ["Open", "High", "Low", "Close", "Volume"]

    if uploaded_file is None:
        return None, "请先上传一个 Excel 或 CSV 文件。", None

    file_name = uploaded_file.name.lower()

    try:
        uploaded_file.seek(0)
        if file_name.endswith(".csv"):
            raw_df = pd.read_csv(uploaded_file, header=None)
        elif file_name.endswith(".xlsx") or file_name.endswith(".xls"):
            raw_df = pd.read_excel(uploaded_file, header=None)
        else:
            return None, "仅支持上传 .csv、.xlsx 或 .xls 文件。", None
    except Exception as error:
        return None, f"文件读取失败，请检查文件格式是否正确。错误信息：{error}", None

    if raw_df.empty:
        return None, "上传文件为空，请检查文件内容后重新上传。", None

    header_row_index = detect_upload_header_row(raw_df, required_columns, scan_rows=10)
    if header_row_index is None:
        return (
            None,
            "未能在前 10 行识别到有效表头。请确保文件包含 Ticker, Date, Open, High, Low, Close, Volume，"
            "并尽量把表头放在前 10 行内。",
            None,
        )

    detected_header = [
        "" if pd.isna(value) else str(value).strip()
        for value in raw_df.iloc[header_row_index].tolist()
    ]
    uploaded_df = raw_df.iloc[header_row_index + 1:].copy()
    uploaded_df.columns = detected_header
    uploaded_df.columns = [str(column).strip() for column in uploaded_df.columns]

    column_rename_map = {}
    for column in uploaded_df.columns:
        normalized_column = normalize_upload_header(column)
        for required_column in required_columns:
            if normalized_column == required_column.lower():
                column_rename_map[column] = required_column
                break

    uploaded_df = uploaded_df.rename(columns=column_rename_map)
    missing_columns = [column for column in required_columns if column not in uploaded_df.columns]

    if missing_columns:
        return (
            None,
            f"上传文件缺少必要列：{', '.join(missing_columns)}。"
            f" 必须包含：{', '.join(required_columns)}。",
            None,
        )

    uploaded_df = uploaded_df[required_columns].copy()
    uploaded_df = uploaded_df.replace(r"^\s*$", pd.NA, regex=True).dropna(how="all")

    if uploaded_df.empty:
        return None, "上传文件没有可用数据行，请检查文件内容后重新上传。", None

    raw_ticker = (
        uploaded_df["Ticker"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    invalid_ticker_mask = ~raw_ticker.str.fullmatch(r"\d{1,6}")

    if invalid_ticker_mask.any():
        invalid_examples = ", ".join(raw_ticker[invalid_ticker_mask].head(3).tolist())
        return (
            None,
            f"Ticker 列格式不正确：发现 {invalid_ticker_mask.sum()} 行无法识别为股票代码。"
            f" 示例值：{invalid_examples}。请使用 6 位股票代码，如 600519、000001。",
            None,
        )

    uploaded_df["Ticker"] = raw_ticker.str.zfill(6)

    parsed_date = pd.to_datetime(uploaded_df["Date"], errors="coerce")
    invalid_date_mask = parsed_date.isna()

    if invalid_date_mask.any():
        invalid_date_examples = ", ".join(
            uploaded_df.loc[invalid_date_mask, "Date"].astype(str).head(3).tolist()
        )
        return (
            None,
            f"Date 列无法正确解析：发现 {invalid_date_mask.sum()} 行日期格式有问题。"
            f" 示例值：{invalid_date_examples}。请使用可识别日期格式，如 2025-01-01。",
            None,
        )

    uploaded_df["Date"] = parsed_date

    numeric_issues = []
    for column in numeric_columns:
        parsed_numeric = pd.to_numeric(uploaded_df[column], errors="coerce")
        invalid_numeric_mask = parsed_numeric.isna()
        if invalid_numeric_mask.any():
            numeric_issues.append(f"{column}（{invalid_numeric_mask.sum()}行）")
        uploaded_df[column] = parsed_numeric

    if numeric_issues:
        return (
            None,
            f"以下列存在空值或无法识别的数值：{', '.join(numeric_issues)}。"
            " 请确保 Open、High、Low、Close、Volume 都是数字格式。",
            None,
        )

    success_message = (
        f"文件校验通过：已在第 {header_row_index + 1} 行识别表头；共 {len(uploaded_df)} 行，"
        f"{uploaded_df['Ticker'].nunique()} 个股票代码，"
        f"日期范围 {uploaded_df['Date'].min():%Y-%m-%d} 至 {uploaded_df['Date'].max():%Y-%m-%d}。"
    )

    return uploaded_df, None, success_message


st.set_page_config(page_title="A股股票预测平台原型", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #eef3f7 0%, #f7f9fc 100%);
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.4rem;
        max-width: 1400px;
    }

    h1, h2, h3 {
        color: #102a43;
    }

    h3 {
        margin-top: 0.2rem;
        margin-bottom: 0.55rem;
        font-size: 1.05rem;
        letter-spacing: 0.01em;
    }

    p, label, .stCaption {
        color: #486581;
    }

    .dashboard-kicker {
        color: #7b8794;
        font-size: 0.78rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        font-weight: 700;
        margin-bottom: 0.45rem;
    }

    .dashboard-panel-title {
        color: #102a43;
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .dashboard-panel-desc {
        color: #627d98;
        font-size: 0.88rem;
        margin-bottom: 0.1rem;
        line-height: 1.45;
    }

    .workspace-anchor {
        display: block;
        position: relative;
        top: -10px;
        visibility: hidden;
    }

    .workspace-group {
        margin: 1rem 0 0.9rem;
        padding-bottom: 0.65rem;
        border-bottom: 1px solid rgba(217, 226, 236, 0.9);
    }

    .workspace-group-kicker {
        color: #7b8794;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 0.2rem;
    }

    .workspace-group-title {
        color: #102a43;
        font-size: 1.14rem;
        font-weight: 800;
        margin-bottom: 0.15rem;
    }

    .workspace-group-desc {
        color: #627d98;
        font-size: 0.85rem;
        line-height: 1.45;
    }

    .workspace-map-note {
        color: #52606d;
        font-size: 0.8rem;
        line-height: 1.42;
        margin-bottom: 0.5rem;
    }

    .workspace-stage-card {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.96) 0%, rgba(248, 251, 255, 0.96) 100%);
        border: 1px solid rgba(217, 226, 236, 0.84);
        border-radius: 16px;
        padding: 0.72rem 0.82rem;
        min-height: 106px;
        box-shadow: 0 7px 18px rgba(15, 23, 42, 0.04);
    }

    .workspace-stage-step {
        color: #1d4ed8;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }

    .workspace-stage-title {
        color: #102a43;
        font-size: 0.94rem;
        font-weight: 800;
        margin-bottom: 0.18rem;
    }

    .workspace-stage-desc {
        color: #627d98;
        font-size: 0.76rem;
        line-height: 1.4;
    }

    div[data-testid="stTabs"] [role="tablist"] {
        gap: 0.5rem;
        margin-bottom: 0.4rem;
    }

    div[data-testid="stTabs"] [role="tab"] {
        border-radius: 999px;
        border: 1px solid #d9e2ec;
        background: rgba(255, 255, 255, 0.9);
        color: #486581;
        padding: 0.35rem 0.9rem;
        font-size: 0.84rem;
        font-weight: 600;
    }

    div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        border-color: #1d5fa7;
        background: #eef6ff;
        color: #1d4ed8;
    }

    .st-key-hero_panel,
    .st-key-control_panel,
    .st-key-workspace_navigator_panel,
    .st-key-comparison_workspace_panel,
    .st-key-summary_panel,
    .st-key-market_panel,
    .st-key-model_panel,
    .st-key-model_research_panel,
    .st-key-validation_panel,
    .st-key-backtest_panel,
    .st-key-strategy_compare_panel,
    .st-key-robustness_panel,
    .st-key-experiment_panel,
    .st-key-feature_research_panel,
    .st-key-signal_stats_panel,
    .st-key-cross_sectional_panel,
    .st-key-matrix_panel,
    .st-key-research_history_panel,
    .st-key-export_panel,
    .st-key-interpret_panel {
        border-radius: 22px;
        border: 1px solid rgba(148, 163, 184, 0.18);
        box-shadow: 0 18px 40px rgba(15, 23, 42, 0.06);
        overflow: hidden;
    }

    .st-key-hero_panel {
        background:
            radial-gradient(circle at top right, rgba(110, 231, 255, 0.15), transparent 28%),
            linear-gradient(135deg, #0f172a 0%, #162c46 50%, #1e3a5f 100%);
        border: none;
        box-shadow: 0 24px 48px rgba(15, 23, 42, 0.18);
        padding: 0.4rem 0.2rem;
        margin-bottom: 0.85rem;
    }

    .st-key-hero_panel h1,
    .st-key-hero_panel p {
        color: #f8fafc !important;
    }

    .st-key-hero_panel .stCaption {
        color: #d9e2ec !important;
    }

    .st-key-control_panel,
    .st-key-workspace_navigator_panel,
    .st-key-comparison_workspace_panel,
    .st-key-summary_panel,
    .st-key-market_panel,
    .st-key-model_panel,
    .st-key-model_research_panel,
    .st-key-validation_panel,
    .st-key-backtest_panel,
    .st-key-strategy_compare_panel,
    .st-key-robustness_panel,
    .st-key-experiment_panel,
    .st-key-feature_research_panel,
    .st-key-signal_stats_panel,
    .st-key-cross_sectional_panel,
    .st-key-matrix_panel,
    .st-key-research_history_panel,
    .st-key-export_panel,
    .st-key-interpret_panel {
        background: rgba(255, 255, 255, 0.92);
        backdrop-filter: blur(8px);
        margin-bottom: 1rem;
        padding-top: 0.1rem;
    }

    .st-key-control_panel {
        background:
            linear-gradient(180deg, rgba(248, 251, 255, 0.98) 0%, rgba(255, 255, 255, 0.98) 100%);
        border: 1px solid rgba(29, 95, 167, 0.12);
        box-shadow: 0 14px 32px rgba(15, 23, 42, 0.07);
    }

    .st-key-workspace_navigator_panel {
        background:
            linear-gradient(180deg, rgba(250, 252, 255, 0.98) 0%, rgba(255, 255, 255, 0.98) 100%);
        border: 1px solid rgba(29, 95, 167, 0.1);
    }

    .st-key-control_panel label {
        color: #334e68 !important;
        font-weight: 600 !important;
    }

    .st-key-control_panel [data-baseweb="input"],
    .st-key-control_panel [data-baseweb="base-input"],
    .st-key-control_panel [data-baseweb="select"] {
        border-radius: 14px !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }

    .st-key-control_panel div[data-baseweb="input"] > div,
    .st-key-control_panel div[data-baseweb="base-input"] > div,
    .st-key-control_panel div[data-baseweb="select"] > div {
        background: #ffffff !important;
        border: 1px solid #d9e2ec !important;
        border-radius: 14px !important;
        box-shadow: none !important;
    }

    .st-key-control_panel input {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }

    div[data-testid="stButton"] button {
        width: 100%;
        margin-top: 1.5rem;
        border-radius: 14px;
        border: none;
        background: linear-gradient(135deg, #102A66 0%, #1E40AF 45%, #2F80FF 100%);
        color: #FFFFFF !important;
        font-weight: 700;
        font-size: 1rem;
        letter-spacing: 0.02em;
        min-height: 2.8rem;
        box-shadow:
            0 12px 28px rgba(30, 64, 175, 0.32),
            0 0 0 3px rgba(255, 255, 255, 0.92);
        text-shadow: none !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    div[data-testid="stButton"] button *,
    div[data-testid="stButton"] button span,
    div[data-testid="stButton"] button p {
        color: #FFFFFF !important;
        opacity: 1 !important;
        text-shadow: none !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    div[data-testid="stButton"] button:hover {
        background: linear-gradient(135deg, #0F2558 0%, #1D4ED8 48%, #3B82F6 100%);
        box-shadow:
            0 14px 30px rgba(37, 99, 235, 0.34),
            0 0 0 3px rgba(255, 255, 255, 0.96);
    }

    .st-key-history_clear_action div[data-testid="stButton"],
    [class*="st-key-history_delete_action_"] div[data-testid="stButton"] {
        display: flex;
        justify-content: flex-end;
        align-items: center;
    }

    .st-key-history_clear_action div[data-testid="stButton"] button,
    [class*="st-key-history_delete_action_"] div[data-testid="stButton"] button {
        width: fit-content !important;
        max-width: 100%;
        min-width: 0 !important;
        margin-top: 0.05rem;
        padding: 0.08rem 0.34rem;
        border-radius: 9px;
        border: 1px solid #d9e2ec;
        background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
        color: #52606d !important;
        font-size: 0.68rem;
        font-weight: 500;
        letter-spacing: -0.01em;
        line-height: 1.05;
        min-height: 1.46rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        -webkit-text-fill-color: #52606d !important;
        white-space: nowrap;
    }

    .st-key-history_clear_action div[data-testid="stButton"] button *,
    .st-key-history_clear_action div[data-testid="stButton"] button span,
    .st-key-history_clear_action div[data-testid="stButton"] button p,
    [class*="st-key-history_delete_action_"] div[data-testid="stButton"] button *,
    [class*="st-key-history_delete_action_"] div[data-testid="stButton"] button span,
    [class*="st-key-history_delete_action_"] div[data-testid="stButton"] button p {
        color: #52606d !important;
        -webkit-text-fill-color: #52606d !important;
    }

    .st-key-history_clear_action div[data-testid="stButton"] button:hover,
    [class*="st-key-history_delete_action_"] div[data-testid="stButton"] button:hover {
        background: linear-gradient(180deg, #fbfdff 0%, #f1f5f9 100%);
        border-color: #bcccdc;
        box-shadow: 0 4px 10px rgba(15, 23, 42, 0.06);
    }

    .history-header-cell {
        color: #52606d;
        font-size: 0.84rem;
        font-weight: 700;
        line-height: 1.15;
        white-space: nowrap;
        word-break: keep-all;
        overflow-wrap: normal;
    }

    .history-header-cell--center {
        text-align: center;
    }

    .history-cell {
        color: #334e68;
        font-size: 0.9rem;
        line-height: 1.2;
        word-break: keep-all;
        overflow-wrap: normal;
    }

    .history-cell--nowrap {
        white-space: nowrap;
    }

    .history-cell--compact {
        font-size: inherit;
    }

    @media (max-width: 1200px) {
        .st-key-history_clear_action div[data-testid="stButton"] button,
        [class*="st-key-history_delete_action_"] div[data-testid="stButton"] button {
            padding: 0.08rem 0.3rem;
            font-size: 0.66rem;
            min-height: 1.4rem;
        }
    }

    @media (max-width: 900px) {
        .workspace-group-title {
            font-size: 1.04rem;
        }

        .workspace-group-desc {
            font-size: 0.8rem;
        }

        .workspace-stage-card {
            min-height: 96px;
            padding: 0.66rem 0.72rem;
        }

        .workspace-stage-title {
            font-size: 0.88rem;
        }

        .workspace-stage-desc {
            font-size: 0.72rem;
        }

        .st-key-history_clear_action div[data-testid="stButton"] button,
        [class*="st-key-history_delete_action_"] div[data-testid="stButton"] button {
            padding: 0.06rem 0.26rem;
            font-size: 0.64rem;
            min-height: 1.34rem;
        }
    }

    div[data-testid="stDownloadButton"] button {
        width: 100%;
        border-radius: 14px;
        border: 1px solid #c9d7e6;
        background: linear-gradient(180deg, #ffffff 0%, #f7fbff 100%);
        color: #16324f;
        font-weight: 700;
        min-height: 2.8rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
    }

    div[data-testid="stDownloadButton"] button:hover {
        border-color: #1d5fa7;
        color: #102a43;
        background: linear-gradient(180deg, #f8fbff 0%, #eef5ff 100%);
    }

    div[data-testid="metric-container"] {
        background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
        border: 1px solid #d9e2ec;
        border-top: 4px solid #1d6fa5;
        border-radius: 18px;
        padding: 0.9rem 1rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.06);
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
        color: #627d98 !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.3rem !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
        color: #102a43 !important;
        font-weight: 800 !important;
    }

    div[data-testid="stDataFrame"] {
        font-size: 0.92rem;
        border-radius: 16px;
        overflow: hidden;
    }

    div[data-testid="stTable"] table {
        font-size: 0.9rem;
        border-collapse: collapse;
        border: 1px solid #d9e2ec;
        border-radius: 14px;
        overflow: hidden;
        width: 100%;
    }

    div[data-testid="stTable"] td,
    div[data-testid="stTable"] th {
        padding: 0.5rem 0.7rem;
        white-space: nowrap;
    }

    div[data-testid="stTable"] th {
        background: #f0f4f8;
        color: #243b53;
        font-weight: 700;
    }

    div[data-testid="stTable"] td {
        background: #ffffff;
        color: #243b53;
    }

    .distribution-card {
        background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
        border: 1px solid #d9e2ec;
        border-radius: 18px;
        padding: 1rem 1.05rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.85rem;
    }

    .distribution-label {
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #627d98;
        margin-bottom: 0.35rem;
    }

    .distribution-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #102a43;
        line-height: 1.1;
        margin-bottom: 0.2rem;
    }

    .distribution-share {
        font-size: 0.92rem;
        color: #486581;
    }

    .interpret-card {
        background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
        border: 1px solid #d9e2ec;
        border-radius: 18px;
        padding: 1rem 1.05rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
        min-height: 172px;
        display: flex;
        flex-direction: column;
    }

    .interpret-label {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #627d98;
        margin-bottom: 0.35rem;
    }

    .interpret-value {
        font-size: 1.2rem;
        font-weight: 800;
        color: #102a43;
        margin-bottom: 0.25rem;
    }

    .interpret-text {
        font-size: 0.9rem;
        color: #486581;
        line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True, key="hero_panel"):
    st.markdown('<div class="dashboard-kicker">A-share Analysis Prototype</div>', unsafe_allow_html=True)
    st.title("A股股票预测平台原型")
    st.caption("本地 A 股分析平台原型")

st.markdown('<div id="section-controls" class="workspace-anchor"></div>', unsafe_allow_html=True)
with st.container(border=True, key="control_panel"):
    st.markdown('<div class="dashboard-kicker">Analysis Controls</div>', unsafe_allow_html=True)
    st.markdown('<div class="dashboard-panel-title">输入与控制</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="dashboard-panel-desc">先选择数据源、股票与日期范围，再补充研究设置、稳健性与实验参数，最后统一运行分析。</div>',
        unsafe_allow_html=True,
    )

    research_source_catalog = get_research_data_source_catalog()
    starter_tickers = list(research_source_catalog.get("starter_tickers", ["600519", "000001", "601318"]))
    starter_primary_ticker = research_source_catalog.get(
        "primary_ticker",
        starter_tickers[0] if starter_tickers else "600519",
    )

    st.session_state.setdefault("input_ticker", starter_primary_ticker)
    st.session_state.setdefault("input_multi_tickers", ", ".join(starter_tickers[:6]))
    st.session_state.setdefault("input_primary_display_ticker", starter_primary_ticker)
    st.session_state.setdefault("input_start_date", date(2025, 1, 1))
    st.session_state.setdefault("input_end_date", date(2025, 2, 28))
    st.session_state.setdefault("input_data_source", research_source_catalog.get("default_source", "主数据源"))
    st.session_state.setdefault("research_scope_mode", "单股票研究")
    st.session_state.setdefault("analysis_has_run", False)
    st.session_state.setdefault("research_strategy_mode", "Long/Short")
    st.session_state.setdefault("research_primary_model", MODEL_NAMES[0])
    st.session_state.setdefault("research_feature_groups", list(FEATURE_GROUPS.keys()))
    st.session_state.setdefault("chart_show_ma", True)
    st.session_state.setdefault("chart_show_signals", True)
    st.session_state.setdefault("chart_show_volume", True)
    st.session_state.setdefault("research_trade_cost_pct", 0.10)
    st.session_state.setdefault("research_slippage_pct", 0.05)
    st.session_state.setdefault("robustness_window_count", 3)
    st.session_state.setdefault("robustness_validation_mode", "固定滚动窗口")
    st.session_state.setdefault("experiment_strategy_modes", ["Long/Flat", "Long/Short"])
    st.session_state.setdefault("experiment_model_names", MODEL_NAMES.copy())
    st.session_state.setdefault("experiment_cost_levels", ["中成本"])
    st.session_state.setdefault("experiment_window_counts", [3])
    st.session_state.setdefault("research_history_records", [])
    st.session_state.setdefault("candidate_pool_history_runs", [])
    st.session_state.setdefault("research_snapshot_records", load_research_snapshot_records())
    st.session_state.setdefault("manual_decision_log_records", load_manual_decision_log_records())
    st.session_state.setdefault("analysis_request_snapshot", None)
    st.session_state.setdefault("analysis_signature", None)
    st.session_state.setdefault("analysis_run_cache", None)
    st.session_state.setdefault("analysis_bundle_cache", None)
    st.session_state.setdefault("analysis_perf_metrics", {})
    st.session_state.setdefault("active_workspace_layer", "核心分析")
    st.session_state.setdefault("workspace_layer_widget", st.session_state["active_workspace_layer"])
    st.session_state.setdefault("requested_workspace_layer", None)
    st.session_state.setdefault("active_research_section", "核心分析")
    st.session_state.setdefault("active_result_subpage", "分析摘要")
    st.session_state.setdefault("active_replay_view", "每10个交易日")
    st.session_state.setdefault("candidate_posterior_cache", None)
    st.session_state.setdefault("candidate_posterior_signature", None)
    st.session_state.setdefault("candidate_rule_layers_cache", None)
    st.session_state.setdefault("candidate_rule_layers_signature", None)
    st.session_state.setdefault("candidate_replay_cache", None)
    st.session_state.setdefault("candidate_replay_signature", None)
    st.session_state.setdefault("candidate_rule_review_cache", None)
    st.session_state.setdefault("candidate_rule_review_signature", None)
    st.session_state.setdefault("model_gain_review_cache", None)
    st.session_state.setdefault("model_gain_review_signature", None)
    st.session_state.setdefault("joint_comparison_review_cache", None)
    st.session_state.setdefault("joint_comparison_review_signature", None)
    st.session_state.setdefault("broader_coverage_review_cache", None)
    st.session_state.setdefault("broader_coverage_review_signature", None)
    st.session_state.setdefault("combination_retention_review_cache", None)
    st.session_state.setdefault("combination_retention_review_signature", None)
    monitoring_catalog = get_market_monitoring_catalog()
    st.session_state.setdefault("market_monitor_snapshot_cache", None)
    st.session_state.setdefault("market_monitor_snapshot_signature", None)
    st.session_state.setdefault(
        "market_monitor_source_mode",
        monitoring_catalog.get("default_source", "follow_research"),
    )
    st.session_state.setdefault(
        "market_monitor_refresh_interval_seconds",
        int(monitoring_catalog.get("default_refresh_interval_seconds", 0)),
    )
    st.session_state.setdefault("market_monitor_refresh_nonce", 0)
    upload_preview_df = None
    upload_preview_error = None
    upload_preview_success = None

    source_col1, source_col2, source_col3 = st.columns([1.1, 1.1, 2.2], gap="medium")

    with source_col1:
        data_source = st.radio(
            "数据来源",
            options=["主数据源", "上传文件", "内置样例数据"],
            format_func=lambda value: {
                "主数据源": "主数据源（真实市场主线）",
                "上传文件": "上传数据（自定义研究）",
                "内置样例数据": "内置样例（演示 / 兜底）",
            }.get(value, value),
            horizontal=True,
            key="input_data_source",
        )

    with source_col2:
        research_scope_mode = st.radio(
            "研究模式",
            options=["单股票研究", "多股票研究"],
            horizontal=True,
            key="research_scope_mode",
        )

    with source_col3:
        uploaded_file = st.file_uploader(
            "上传 Excel 或 CSV 文件",
            type=["xlsx", "xls", "csv"],
            help="上传文件需包含 Ticker, Date, Open, High, Low, Close, Volume 这些列。",
        )
        if data_source == "主数据源":
            st.caption("当前默认进入真实市场主线：watchlist、候选监控和近实时快照优先使用 qt.gtimg；历史研究输入会明确回退到上传数据或内置样例。")
        elif data_source == "内置样例数据":
            st.caption("当前使用项目内置样例数据，仅适合演示、测试或最后兜底。")
        else:
            st.caption("推荐使用标准模板上传。系统会在前 10 行内尝试识别表头；文件需包含 Ticker, Date, Open, High, Low, Close, Volume。")
            st.download_button(
                "下载标准上传模板",
                data=get_upload_template_bytes(),
                file_name="stock_upload_template.csv",
                mime="text/csv",
                use_container_width=True,
            )
            if uploaded_file is not None:
                upload_preview_df, upload_preview_error, upload_preview_success = load_uploaded_data(uploaded_file)
                if upload_preview_error:
                    st.error(upload_preview_error)
                elif upload_preview_success:
                    st.success(upload_preview_success)

    current_source_summary = build_workflow_data_source_summary(
        data_source,
        upload_preview_df if data_source == "上传文件" else None,
    )
    st.caption(
        f"{current_source_summary.get('summary_text', '当前数据源说明仍有限。')} "
        f"{current_source_summary.get('historical_text', '')}"
    )

    if research_scope_mode == "单股票研究":
        control_col1, control_col2, control_col3 = st.columns([1.4, 1, 1], gap="medium")

        with control_col1:
            ticker = st.text_input("请输入A股股票代码（6位）", key="input_ticker")

        with control_col2:
            start_date = st.date_input("开始日期", key="input_start_date")

        with control_col3:
            end_date = st.date_input("结束日期", key="input_end_date")

        multi_ticker_input = st.session_state["input_multi_tickers"]
        multi_ticker_candidates = [ticker] if ticker else []
        primary_display_ticker = ticker
    else:
        control_col1, control_col2, control_col3 = st.columns([1.85, 1, 1], gap="medium")

        with control_col1:
            multi_ticker_input = st.text_area(
                "请输入多个A股股票代码（逗号、空格或换行分隔）",
                key="input_multi_tickers",
                height=112,
            )
            multi_ticker_input_count = count_multi_stock_input_items(multi_ticker_input)
            multi_ticker_candidates, invalid_multi_tickers = parse_multi_stock_codes(
                multi_ticker_input
            )
            if invalid_multi_tickers:
                st.warning(
                    f"当前有 {len(invalid_multi_tickers)} 项输入暂时无法识别，将不会参与多股票研究："
                    f"{format_selection_summary(invalid_multi_tickers[:6])}"
                    + (" ..." if len(invalid_multi_tickers) > 6 else "")
                )
            if multi_ticker_candidates:
                st.caption(
                    f"当前共输入 {multi_ticker_input_count} 项，识别出 {len(multi_ticker_candidates)} 只有效股票，"
                    f" 未识别 {len(invalid_multi_tickers)} 项。"
                )
                st.caption(
                    f"当前识别到的股票池预览：{format_selection_summary(multi_ticker_candidates[:10])}"
                    + (" ..." if len(multi_ticker_candidates) > 10 else "")
                )
                if len(multi_ticker_candidates) > MAX_CROSS_SECTIONAL_TICKERS:
                    st.info(
                        f"当前股票池已超过 {MAX_CROSS_SECTIONAL_TICKERS} 只。"
                        f" 主展示股票仍可从全部有效代码中选择，但横截面与批量排序模块会优先纳入前 {MAX_CROSS_SECTIONAL_TICKERS} 只，"
                        " 以保持页面稳定和可读性。"
                    )
                else:
                    st.caption(
                        f"当前股票池会全部纳入横截面与批量排序研究（最多支持前 {MAX_CROSS_SECTIONAL_TICKERS} 只）。"
                    )
            else:
                st.caption("当前还没有识别到有效股票代码。")

        with control_col2:
            start_date = st.date_input("开始日期", key="input_start_date")

        with control_col3:
            end_date = st.date_input("结束日期", key="input_end_date")

        if multi_ticker_candidates:
            if st.session_state["input_primary_display_ticker"] not in multi_ticker_candidates:
                st.session_state["input_primary_display_ticker"] = multi_ticker_candidates[0]
            primary_display_ticker = st.selectbox(
                "主展示股票",
                options=multi_ticker_candidates,
                key="input_primary_display_ticker",
            )
            ticker = primary_display_ticker
            st.caption(
                "多股票模式下，核心分析和策略研究仍围绕“主展示股票”展开；"
                " 横截面比较会在后面的多股票研究模块里统一展示。"
            )
        else:
            primary_display_ticker = st.session_state.get("input_primary_display_ticker", "")
            ticker = primary_display_ticker

    st.markdown("---")
    st.markdown('<div class="dashboard-panel-title">研究设置</div>', unsafe_allow_html=True)
    st.markdown('<div class="dashboard-panel-desc">控制主研究策略、主模型和图表显示项，让当前页面更接近量化研究界面。</div>', unsafe_allow_html=True)

    research_col1, research_col2 = st.columns(2, gap="medium")

    with research_col1:
        research_strategy_mode = st.selectbox(
            "主策略模式",
            options=["Long/Flat", "Long/Short"],
            key="research_strategy_mode",
        )

    with research_col2:
        research_primary_model = st.selectbox(
            "主研究模型",
            options=MODEL_NAMES,
            key="research_primary_model",
        )

    chart_control_col1, chart_control_col2, chart_control_col3 = st.columns(3, gap="medium")
    with chart_control_col1:
        chart_show_ma = st.checkbox("显示均线", key="chart_show_ma")
    with chart_control_col2:
        chart_show_signals = st.checkbox("显示信号标记", key="chart_show_signals")
    with chart_control_col3:
        chart_show_volume = st.checkbox("显示成交量子图", key="chart_show_volume")

    friction_col1, friction_col2 = st.columns(2, gap="medium")
    with friction_col1:
        research_trade_cost_pct = st.number_input(
            "单次交易成本（%）",
            min_value=0.0,
            max_value=5.0,
            value=0.10,
            step=0.05,
            format="%.2f",
            key="research_trade_cost_pct",
        )
    with friction_col2:
        research_slippage_pct = st.number_input(
            "滑点（%）",
            min_value=0.0,
            max_value=5.0,
            value=0.05,
            step=0.05,
            format="%.2f",
            key="research_slippage_pct",
        )

    st.caption(
        f"当前研究设置：主策略为 {research_strategy_mode}，主模型为 {research_primary_model}。"
        f" 交易成本 {research_trade_cost_pct:.2f}% 、滑点 {research_slippage_pct:.2f}%"
        " 会在主回测区按信号变化自动计入。"
    )

    st.markdown("---")
    st.markdown('<div class="dashboard-panel-title">特征 / 因子设置</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="dashboard-panel-desc">选择当前主研究要启用的特征组。主模型训练、回测、稳健性和后续特征研究都会以这里的选择为基础。</div>',
        unsafe_allow_html=True,
    )

    st.session_state["research_feature_groups"] = normalize_feature_group_selection(
        st.session_state.get("research_feature_groups", list(FEATURE_GROUPS.keys()))
    )

    research_feature_groups = render_experiment_checklist(
        "当前启用的特征组",
        list(FEATURE_GROUPS.keys()),
        "research_feature_groups",
        "research_feature_group",
    )
    selected_feature_columns = get_feature_columns_for_groups(research_feature_groups)
    if selected_feature_columns:
        st.caption(
            f"当前启用特征组：{format_selection_summary(research_feature_groups)}。"
            f" 实际建模特征为：{'、'.join(selected_feature_columns)}。"
        )
    else:
        st.caption("当前未选择特征组，分析不会执行。")

    st.markdown("---")
    st.markdown('<div class="dashboard-panel-title">稳健性验证设置</div>', unsafe_allow_html=True)
    st.markdown('<div class="dashboard-panel-desc">用多个时间窗口重复当前验证 / 回测流程，帮助判断结果是否只在单一测试期有效。</div>', unsafe_allow_html=True)

    robustness_col1, robustness_col2 = st.columns(2, gap="medium")
    with robustness_col1:
        robustness_window_count = st.selectbox(
            "验证窗口数",
            options=[3, 5],
            key="robustness_window_count",
        )
    with robustness_col2:
        robustness_validation_mode = st.selectbox(
            "稳健性验证方式",
            options=["固定滚动窗口"],
            key="robustness_validation_mode",
        )

    st.caption(
        f"当前将使用 {robustness_window_count} 个 {robustness_validation_mode}，"
        " 每个窗口都会独立完成训练、测试、回测和成本调整。"
    )

    st.markdown("---")
    st.markdown('<div class="dashboard-panel-title">实验 / 敏感性设置</div>', unsafe_allow_html=True)
    st.markdown('<div class="dashboard-panel-desc">用少量可控组合比较策略、模型、成本和窗口设置，观察结论是否对参数敏感。</div>', unsafe_allow_html=True)

    experiment_col1, experiment_col2 = st.columns(2, gap="medium")
    with experiment_col1:
        experiment_strategy_modes = render_experiment_checklist(
            "实验策略模式",
            ["Long/Flat", "Long/Short"],
            "experiment_strategy_modes",
            "experiment_strategy",
        )
    with experiment_col2:
        experiment_model_names = render_experiment_checklist(
            "实验主模型",
            MODEL_NAMES,
            "experiment_model_names",
            "experiment_model",
        )

    experiment_col3, experiment_col4 = st.columns(2, gap="medium")
    with experiment_col3:
        experiment_cost_levels = render_experiment_checklist(
            "实验成本设定",
            ["低成本", "中成本", "高成本"],
            "experiment_cost_levels",
            "experiment_cost",
        )
    with experiment_col4:
        experiment_window_counts = render_experiment_checklist(
            "实验窗口数",
            [3, 5],
            "experiment_window_counts",
            "experiment_window",
        )

    st.caption(
        "成本设定说明：低成本 = 成本 0.05% + 滑点 0.02%；"
        " 中成本 = 成本 0.10% + 滑点 0.05%；"
        " 高成本 = 成本 0.20% + 滑点 0.10%。"
    )

    action_spacer, action_col = st.columns([4.2, 1.1], gap="medium")
    with action_col:
        start_analysis = st.button("开始分析", use_container_width=True)

active_ticker = None
active_ticker_list = []
active_start_date = None
active_end_date = None
active_data_source = None
active_uploaded_df = None
active_scope_mode = None

if start_analysis:
    active_scope_mode = research_scope_mode

    if research_scope_mode == "单股票研究":
        if not ticker.isdigit() or len(ticker) != 6:
            st.error("请输入正确的6位A股股票代码，例如 600519、000001、601318")
            st.stop()
        active_ticker = ticker
        active_ticker_list = [ticker]
    else:
        parsed_multi_tickers, invalid_multi_tickers = parse_multi_stock_codes(multi_ticker_input)
        if invalid_multi_tickers:
            st.error(
                f"以下代码暂时无法识别：{format_selection_summary(invalid_multi_tickers[:5])}。"
                " 请使用 6 位股票代码，并用逗号、空格或换行分隔。"
            )
            st.stop()
        if not parsed_multi_tickers:
            st.error("请输入至少一个有效的 6 位股票代码后再开始多股票研究。")
            st.stop()
        if primary_display_ticker not in parsed_multi_tickers:
            primary_display_ticker = parsed_multi_tickers[0]
            st.session_state["input_primary_display_ticker"] = primary_display_ticker
        active_ticker = primary_display_ticker
        active_ticker_list = parsed_multi_tickers

    active_data_source = data_source
    active_start_date = start_date
    active_end_date = end_date

    if data_source == "上传文件":
        if uploaded_file is None:
            st.error("你已选择“上传文件”，请先上传一个 Excel 或 CSV 文件。")
            st.stop()
        if upload_preview_error:
            st.error(upload_preview_error)
            st.stop()
        active_uploaded_df = upload_preview_df
elif st.session_state["analysis_has_run"]:
    active_scope_mode = st.session_state.get("analysis_scope_mode", "单股票研究")
    active_data_source = st.session_state["analysis_data_source"]
    active_ticker = st.session_state["analysis_ticker"]
    active_ticker_list = st.session_state.get("analysis_ticker_list", [active_ticker])
    active_start_date = st.session_state["analysis_start_date"]
    active_end_date = st.session_state["analysis_end_date"]
    active_uploaded_df = st.session_state.get("analysis_uploaded_df")

if active_ticker is not None:
    pending_feature_groups = normalize_feature_group_selection(
        st.session_state["research_feature_groups"]
    )
    st.session_state["research_feature_groups"] = pending_feature_groups
    pending_feature_columns = get_feature_columns_for_groups(pending_feature_groups)
    if not pending_feature_columns:
        st.warning("请至少选择一个特征组后再开始分析。")
        st.stop()

    if active_data_source == "上传文件" and active_uploaded_df is None:
        st.error("未找到已上传的数据文件，请重新上传后再开始分析。")
        st.stop()

    pending_analysis_request = {
        "scope_mode": active_scope_mode,
        "data_source": active_data_source,
        "active_ticker": active_ticker,
        "active_ticker_list": active_ticker_list,
        "start_date": active_start_date,
        "end_date": active_end_date,
        "uploaded_df": active_uploaded_df if active_data_source == "上传文件" else None,
        "selected_feature_groups": pending_feature_groups,
        "selected_feature_columns": pending_feature_columns,
        "primary_model_name": st.session_state["research_primary_model"],
        "strategy_label": st.session_state["research_strategy_mode"],
        "trade_cost_pct": st.session_state["research_trade_cost_pct"],
        "slippage_pct": st.session_state["research_slippage_pct"],
        "robustness_window_count": st.session_state["robustness_window_count"],
        "robustness_validation_mode": st.session_state["robustness_validation_mode"],
        "experiment_strategy_modes": st.session_state["experiment_strategy_modes"],
        "experiment_model_names": st.session_state["experiment_model_names"],
        "experiment_cost_levels": st.session_state["experiment_cost_levels"],
        "experiment_window_counts": st.session_state["experiment_window_counts"],
    }

    if start_analysis:
        st.session_state["analysis_request_snapshot"] = pending_analysis_request
        st.session_state["analysis_scope_mode"] = active_scope_mode
        st.session_state["analysis_data_source"] = active_data_source
        st.session_state["analysis_ticker"] = active_ticker
        st.session_state["analysis_ticker_list"] = active_ticker_list
        st.session_state["analysis_start_date"] = active_start_date
        st.session_state["analysis_end_date"] = active_end_date
        st.session_state["analysis_has_run"] = True
        st.session_state["selected_target_group"] = "上涨样本"
        st.session_state["analysis_uploaded_df"] = active_uploaded_df if active_data_source == "上传文件" else None

    analysis_request_snapshot = (
        st.session_state.get("analysis_request_snapshot") or pending_analysis_request
    )
    active_scope_mode = analysis_request_snapshot["scope_mode"]
    active_data_source = analysis_request_snapshot["data_source"]
    active_ticker = analysis_request_snapshot["active_ticker"]
    active_ticker_list = analysis_request_snapshot["active_ticker_list"]
    active_start_date = analysis_request_snapshot["start_date"]
    active_end_date = analysis_request_snapshot["end_date"]
    active_uploaded_df = analysis_request_snapshot.get("uploaded_df")
    selected_feature_groups = normalize_feature_group_selection(
        analysis_request_snapshot["selected_feature_groups"]
    )
    selected_feature_columns = analysis_request_snapshot["selected_feature_columns"]
    primary_model_name = analysis_request_snapshot["primary_model_name"]
    primary_strategy_label = analysis_request_snapshot["strategy_label"]
    primary_strategy_mode = "long_short" if primary_strategy_label == "Long/Short" else "long_flat"
    chart_show_ma = st.session_state["chart_show_ma"]
    chart_show_signals = st.session_state["chart_show_signals"]
    chart_show_volume = st.session_state["chart_show_volume"]
    trade_cost_rate = analysis_request_snapshot["trade_cost_pct"] / 100
    slippage_rate = analysis_request_snapshot["slippage_pct"] / 100
    robustness_window_count = analysis_request_snapshot["robustness_window_count"]
    robustness_validation_mode = analysis_request_snapshot["robustness_validation_mode"]
    experiment_strategy_modes = analysis_request_snapshot["experiment_strategy_modes"]
    experiment_model_names = analysis_request_snapshot["experiment_model_names"]
    experiment_cost_levels = analysis_request_snapshot["experiment_cost_levels"]
    experiment_window_counts = analysis_request_snapshot["experiment_window_counts"]

    analysis_signature = build_analysis_request_signature(analysis_request_snapshot)
    current_workspace_layer_for_loading = st.session_state.get("requested_workspace_layer") or st.session_state.get(
        "active_workspace_layer", WORKSPACE_LAYER_OPTIONS[0]
    )
    if current_workspace_layer_for_loading not in WORKSPACE_LAYER_OPTIONS:
        current_workspace_layer_for_loading = WORKSPACE_LAYER_OPTIONS[0]
    requested_workspace_extension_flags = resolve_workspace_extension_flags(
        current_workspace_layer_for_loading
    )
    can_reuse_cached_analysis = (
        st.session_state.get("analysis_signature") == analysis_signature
        and st.session_state.get("analysis_run_cache") is not None
        and st.session_state.get("analysis_bundle_cache") is not None
    )

    analysis_run = None
    analysis_bundle = None
    analysis_perf_metrics = st.session_state.get("analysis_perf_metrics", {}).copy()

    if can_reuse_cached_analysis:
        analysis_run = st.session_state["analysis_run_cache"]
        analysis_bundle = st.session_state["analysis_bundle_cache"]
        analysis_perf_metrics["core_compute_mode"] = (
            "same_request_reuse" if start_analysis else "session_reuse"
        )
        workspace_research_prepared = st.session_state.get("workspace_research_cache")
    else:
        workspace_research_service_result = run_workspace_research_service(
            build_workspace_research_request(
                {
                    "data_source": active_data_source,
                    "ticker": active_ticker,
                    "start_date": active_start_date,
                    "end_date": active_end_date,
                    "feature_columns": selected_feature_columns,
                    "uploaded_df": active_uploaded_df,
                    "primary_model_name": primary_model_name,
                    "primary_strategy_mode": primary_strategy_mode,
                    "primary_strategy_label": primary_strategy_label,
                    "trade_cost_rate": trade_cost_rate,
                    "slippage_rate": slippage_rate,
                    "robustness_window_count": robustness_window_count,
                    "robustness_validation_mode": robustness_validation_mode,
                    "experiment_strategy_modes": experiment_strategy_modes,
                    "experiment_model_names": experiment_model_names,
                    "experiment_cost_levels": experiment_cost_levels,
                    "experiment_window_counts": experiment_window_counts,
                    "selected_feature_columns": selected_feature_columns,
                    "selected_feature_groups": selected_feature_groups,
                    "ticker_list": active_ticker_list,
                    "include_model_research": False,
                    "include_feature_research": False,
                    "include_experiment_research": False,
                }
            )
        )
        workspace_research_prepared = workspace_research_service_result["raw_result"]
        single_stock_research = workspace_research_prepared["single_stock_research"]
        analysis_run = workspace_research_prepared["analysis_run"]
        analysis_bundle = workspace_research_prepared["workspace_bundle"]
        primary_model_name = single_stock_research["effective_primary_model_name"]
        analysis_request_snapshot["primary_model_name"] = primary_model_name
        analysis_perf_metrics["primary_analysis_seconds"] = workspace_research_prepared.get(
            "performance", {}
        ).get("primary_analysis_seconds", 0.0)
        analysis_perf_metrics["data_loading_seconds"] = workspace_research_prepared.get(
            "performance", {}
        ).get("data_loading_seconds", 0.0)
        analysis_perf_metrics["feature_preparation_seconds"] = workspace_research_prepared.get(
            "performance", {}
        ).get("feature_preparation_seconds", 0.0)
        analysis_perf_metrics["model_preparation_seconds"] = workspace_research_prepared.get(
            "performance", {}
        ).get("model_preparation_seconds", 0.0)
        analysis_perf_metrics["model_execution_seconds"] = workspace_research_prepared.get(
            "performance", {}
        ).get("model_execution_seconds", 0.0)
        analysis_perf_metrics["workspace_bundle_seconds"] = workspace_research_prepared.get(
            "performance", {}
        ).get("workspace_bundle_seconds", 0.0)
        analysis_perf_metrics["cross_sectional_seconds"] = workspace_research_prepared.get(
            "performance", {}
        ).get("cross_sectional_seconds", 0.0)
        analysis_perf_metrics["cross_sectional_avg_ticker_seconds"] = workspace_research_prepared.get(
            "performance", {}
        ).get("cross_sectional_avg_ticker_seconds", 0.0)
        analysis_perf_metrics["core_compute_mode"] = "recomputed"

        if analysis_run["status"] == "empty_data":
            if active_data_source == "上传文件":
                st.error("上传文件中未找到符合当前股票代码和日期范围的数据，请检查文件内容或筛选条件。")
            else:
                st.error("未能加载到股票数据，请检查股票代码、日期范围或本地数据文件")
            st.stop()

        if analysis_run["status"] == "insufficient_samples":
            st.warning("样本数量过少，暂时无法训练模型")
            st.stop()

        if analysis_run["status"] == "training_unavailable":
            st.warning("样本数量或标签分布不足，暂时无法稳定训练模型")
            st.stop()

        available_model_names = [
            model_name for model_name in MODEL_NAMES if model_name in analysis_run["model_results"]
        ]
        if primary_model_name not in available_model_names:
            primary_model_name = available_model_names[0]
            analysis_request_snapshot["primary_model_name"] = primary_model_name

        st.session_state["analysis_request_snapshot"] = analysis_request_snapshot
        st.session_state["analysis_signature"] = analysis_signature
        st.session_state["analysis_run_cache"] = analysis_run
        st.session_state["analysis_bundle_cache"] = analysis_bundle
        st.session_state["workspace_research_cache"] = workspace_research_prepared
        st.session_state["analysis_perf_metrics"] = analysis_perf_metrics

    if workspace_research_prepared is None:
        workspace_research_prepared = {
            "analysis_run": analysis_run,
            "workspace_bundle": analysis_bundle,
            "multi_stock_research": run_multi_stock_research_service(
                build_multi_stock_research_request(
                    {
                        "summary_df": analysis_bundle.get("cross_sectional_summary_df", pd.DataFrame())
                        if isinstance(analysis_bundle, dict)
                        else pd.DataFrame(),
                        "meta": analysis_bundle.get("cross_sectional_meta", {})
                        if isinstance(analysis_bundle, dict)
                        else {},
                        "ticker_list": active_ticker_list,
                    }
                )
            )["raw_result"],
        }
        workspace_research_prepared["workspace_state"] = build_workspace_state_payload(
            analysis_run,
            analysis_bundle,
            multi_stock_research=workspace_research_prepared["multi_stock_research"],
        )
        st.session_state["workspace_research_cache"] = workspace_research_prepared

    if analysis_run["status"] == "empty_data":
        if active_data_source == "上传文件":
            st.error("上传文件中未找到符合当前股票代码和日期范围的数据，请检查文件内容或筛选条件。")
        else:
            st.error("未能加载到股票数据，请检查股票代码、日期范围或本地数据文件")
        st.stop()

    if analysis_run["status"] == "insufficient_samples":
        st.warning("样本数量过少，暂时无法训练模型")
        st.stop()

    if analysis_run["status"] == "training_unavailable":
        st.warning("样本数量或标签分布不足，暂时无法稳定训练模型")
        st.stop()

    if not isinstance(analysis_bundle, dict):
        st.warning("当前工作区分析结果暂不可用，请重新点击“开始分析”后再试。")
        st.stop()

    analysis_bundle_ok = analysis_bundle.get("ok")
    if analysis_bundle_ok is None:
        analysis_bundle_ok = analysis_bundle.get("validation_result") is not None
    if not analysis_bundle_ok:
        st.warning(
            analysis_bundle.get(
                "error_message",
                "当前工作区分析结果暂不可用，请重新点击“开始分析”后再试。",
            )
        )
        st.stop()

    workspace_state = workspace_research_prepared.get("workspace_state", {})
    multi_stock_research_prepared = workspace_research_prepared.get(
        "multi_stock_research", {}
    )

    workspace_extension_cache = st.session_state.get(
        "workspace_extension_cache",
        {
            "analysis_signature": None,
            "bundle": analysis_core.create_empty_workspace_extension_bundle(),
        },
    )
    if workspace_extension_cache.get("analysis_signature") != analysis_signature:
        workspace_extension_cache = {
            "analysis_signature": analysis_signature,
            "bundle": analysis_core.create_empty_workspace_extension_bundle(),
        }

    cached_extension_bundle = workspace_extension_cache.get("bundle", {})
    missing_extension_flags = {
        flag_name: is_required
        for flag_name, is_required in requested_workspace_extension_flags.items()
        if is_required and not cached_extension_bundle.get("included_layers", {}).get(flag_name, False)
    }
    if missing_extension_flags:
        extension_bundle = analysis_core.build_workspace_extension_bundle(
            analysis_run["feature_df"],
            analysis_run["model_df"],
            analysis_run["model_results"],
            analysis_run["split_idx"],
            primary_model_name,
            primary_strategy_mode,
            trade_cost_rate,
            slippage_rate,
            robustness_window_count,
            robustness_validation_mode,
            experiment_strategy_modes,
            experiment_model_names,
            experiment_cost_levels,
            experiment_window_counts,
            selected_feature_columns,
            selected_feature_groups,
            include_model_research=missing_extension_flags.get("include_model_research", False),
            include_feature_research=missing_extension_flags.get("include_feature_research", False),
            include_experiment_research=missing_extension_flags.get("include_experiment_research", False),
        )
        cached_extension_bundle = merge_workspace_extension_bundle(
            cached_extension_bundle,
            extension_bundle,
        )
        workspace_extension_cache = {
            "analysis_signature": analysis_signature,
            "bundle": cached_extension_bundle,
        }
        st.session_state["workspace_extension_cache"] = workspace_extension_cache
        analysis_perf_metrics.update(cached_extension_bundle.get("extension_performance", {}))

    analysis_perf_metrics.update(cached_extension_bundle.get("extension_performance", {}))
    analysis_bundle = merge_workspace_extension_bundle(analysis_bundle, cached_extension_bundle)
    workspace_research_prepared["workspace_bundle"] = analysis_bundle
    workspace_research_prepared["workspace_state"] = build_workspace_state_payload(
        analysis_run,
        analysis_bundle,
        multi_stock_research=multi_stock_research_prepared,
    )
    workspace_state = workspace_research_prepared["workspace_state"]
    st.session_state["analysis_bundle_cache"] = analysis_bundle
    st.session_state["workspace_research_cache"] = workspace_research_prepared

    df = workspace_state.get("feature_df")
    X = workspace_state.get("X")
    y = workspace_state.get("y")
    model_df = workspace_state.get("model_df")
    raw_row_count = workspace_state.get("raw_row_count", 0)
    modeling_row_count = workspace_state.get("modeling_row_count", 0)
    split_idx = workspace_state.get("split_idx")
    train_size = workspace_state.get("train_size", 0)
    test_size = workspace_state.get("test_size", 0)
    up_count = workspace_state.get("up_count", 0)
    down_count = workspace_state.get("down_count", 0)
    total_count = workspace_state.get("total_count", 0)
    model_results = workspace_state.get("model_results", {})

    available_model_names = [
        model_name for model_name in MODEL_NAMES if model_name in model_results
    ]
    if primary_model_name not in available_model_names:
        primary_model_name = available_model_names[0]

    validation_result = workspace_state.get("validation_result")
    if validation_result is None:
        st.warning(
            analysis_bundle.get(
                "error_message",
                "当前验证结果暂不可用，请重新点击“开始分析”后再试。",
            )
        )
        st.stop()
    validation_df = workspace_state.get("validation_df", pd.DataFrame())
    selected_backtest_df = workspace_state.get("selected_backtest_df", pd.DataFrame())
    selected_backtest_metrics = workspace_state.get("selected_backtest_metrics", {})
    long_flat_df = workspace_state.get("long_flat_df", pd.DataFrame())
    long_flat_metrics = workspace_state.get("long_flat_metrics", {})
    long_short_df = workspace_state.get("long_short_df", pd.DataFrame())
    long_short_metrics = workspace_state.get("long_short_metrics", {})
    robustness_summary_df = workspace_state.get("robustness_summary_df", pd.DataFrame())
    robustness_meta = workspace_state.get("robustness_meta", {})
    experiment_summary_df = workspace_state.get("experiment_summary_df", pd.DataFrame())
    experiment_meta = workspace_state.get("experiment_meta", {})
    model_research_overview_df = workspace_state.get("model_research_overview_df", pd.DataFrame())
    feature_research_summary_df = workspace_state.get("feature_research_summary_df", pd.DataFrame())
    cross_sectional_summary_df = workspace_state.get("cross_sectional_summary_df", pd.DataFrame())
    cross_sectional_meta = workspace_state.get("cross_sectional_meta", {})

    management_bundle = prepare_research_management_bundle(
        active_ticker,
        active_start_date,
        active_end_date,
        primary_strategy_label,
        primary_model_name,
        analysis_request_snapshot["trade_cost_pct"],
        analysis_request_snapshot["slippage_pct"],
        robustness_window_count,
        selected_backtest_metrics,
        format_selection_summary(selected_feature_groups),
        model_research_overview_df,
        long_flat_metrics,
        long_short_metrics,
        feature_research_summary_df,
        robustness_summary_df,
        experiment_summary_df,
        cross_sectional_summary_df,
        st.session_state["research_history_records"],
        start_analysis=start_analysis,
        max_history_records=MAX_RESEARCH_HISTORY,
    )
    current_research_record = management_bundle["current_research_record"]
    current_research_summary_export_df = management_bundle[
        "current_research_summary_export_df"
    ]
    if start_analysis:
        st.session_state["research_history_records"] = management_bundle[
            "updated_history_records"
        ]
    recent_research_history_export_df = management_bundle[
        "recent_research_history_export_df"
    ]
    recent_research_history_display_df = management_bundle[
        "recent_research_history_display_df"
    ]
    research_comparison_df = management_bundle["research_comparison_df"]
    st.session_state["analysis_perf_metrics"] = analysis_perf_metrics

    distribution_df = pd.DataFrame(
        [
            {
                "样本类型": "上涨样本",
                "数量": up_count,
                "占比": f"{up_count / total_count:.1%}",
            },
            {
                "样本类型": "下跌样本",
                "数量": down_count,
                "占比": f"{down_count / total_count:.1%}",
            },
        ]
    )

    if st.session_state["analysis_has_run"] and not start_analysis:
        st.caption("当前工作区展示的是最近一次点击“开始分析”时保存的结果。修改研究参数后，请再次点击“开始分析”更新。")

    with st.container(border=True, key="workspace_navigator_panel"):
        st.markdown('<div class="dashboard-kicker">Workspace Navigator</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">研究工作区导航</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="workspace-map-note">先运行分析，再按“核心分析 → 模型 / 策略研究 → 特征 / 因子研究 → 稳健性 / 实验 → 横截面研究 → 结果管理”的顺序推进当前研究。</div>',
            unsafe_allow_html=True,
        )
        workspace_map_row1_col1, workspace_map_row1_col2, workspace_map_row1_col3 = st.columns(3, gap="medium")
        workspace_map_row2_col1, workspace_map_row2_col2, workspace_map_row2_col3 = st.columns(3, gap="medium")

        with workspace_map_row1_col1:
            render_workspace_stage_card(
                "Step 1",
                "核心分析",
                "摘要、图表、模型结果与验证。",
            )
        with workspace_map_row1_col2:
            render_workspace_stage_card(
                "Step 2",
                "模型 / 策略研究",
                "模型总览、回测、策略与信号。",
            )
        with workspace_map_row1_col3:
            render_workspace_stage_card(
                "Step 3",
                "特征 / 因子研究",
                "比较特征组配置的相对价值。",
            )
        with workspace_map_row2_col1:
            render_workspace_stage_card(
                "Step 4",
                "稳健性 / 实验",
                "检查窗口稳定性和参数敏感性。",
            )
        with workspace_map_row2_col2:
            render_workspace_stage_card(
                "Step 5",
                "横截面研究",
                "比较多只股票是否给出相似结论。",
            )
        with workspace_map_row2_col3:
            render_workspace_stage_card(
                "Step 6",
                "结果管理",
                "回看记录并导出当前研究结果。",
            )

        st.caption("下方工作区导航会记住你当前所在的研究层；当页面 rerun 时，会尽量回到刚才正在浏览的层。")
        with st.expander("性能诊断（轻量）", expanded=False):
            perf_metrics = st.session_state.get("analysis_perf_metrics", {})
            st.caption(
                "这里只显示最近一次分析、深层研究刷新和监控快照生成的大致耗时，方便判断当前主要慢点来自数据加载、模型执行、横截面汇总，还是 posterior / replay / 联合比较这些重层。"
            )
            perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4, gap="medium")
            perf_col1.metric("核心计算模式", perf_metrics.get("core_compute_mode", "当前无"))
            perf_col2.metric(
                "数据加载",
                f"{perf_metrics['data_loading_seconds']:.3f}s" if "data_loading_seconds" in perf_metrics else "当前无",
            )
            perf_col3.metric(
                "特征准备",
                f"{perf_metrics['feature_preparation_seconds']:.3f}s" if "feature_preparation_seconds" in perf_metrics else "当前无",
            )
            perf_col4.metric(
                "模型执行",
                f"{perf_metrics['model_execution_seconds']:.3f}s" if "model_execution_seconds" in perf_metrics else "当前无",
            )
            perf_col5, perf_col6, perf_col7, perf_col8 = st.columns(4, gap="medium")
            perf_col5.metric(
                "主分析耗时",
                f"{perf_metrics['primary_analysis_seconds']:.3f}s" if "primary_analysis_seconds" in perf_metrics else "当前无",
            )
            perf_col6.metric(
                "工作区汇总",
                f"{perf_metrics['workspace_bundle_seconds']:.3f}s" if "workspace_bundle_seconds" in perf_metrics else "当前无",
            )
            perf_col7.metric(
                "横截面汇总",
                f"{perf_metrics['cross_sectional_seconds']:.3f}s" if "cross_sectional_seconds" in perf_metrics else "当前无",
            )
            perf_col8.metric(
                "单只股票均时",
                f"{perf_metrics['cross_sectional_avg_ticker_seconds']:.3f}s"
                if "cross_sectional_avg_ticker_seconds" in perf_metrics
                else "当前无",
            )
            perf_col9, perf_col10, perf_col11, perf_col12 = st.columns(4, gap="medium")
            perf_col9.metric(
                "后验层耗时",
                f"{perf_metrics['candidate_posterior_seconds']:.3f}s" if "candidate_posterior_seconds" in perf_metrics else "当前无",
            )
            perf_col10.metric(
                "规则层耗时",
                f"{perf_metrics['candidate_rule_layers_seconds']:.3f}s" if "candidate_rule_layers_seconds" in perf_metrics else "当前无",
            )
            perf_col11.metric(
                "回放层耗时",
                f"{perf_metrics['candidate_replay_seconds']:.3f}s" if "candidate_replay_seconds" in perf_metrics else "当前无",
            )
            perf_col12.metric(
                "监控快照耗时",
                f"{perf_metrics['market_monitor_snapshot_seconds']:.3f}s"
                if "market_monitor_snapshot_seconds" in perf_metrics
                else "当前无",
            )
            perf_col13, perf_col14, perf_col15 = st.columns(3, gap="medium")
            perf_col13.metric(
                "联合比较耗时",
                f"{perf_metrics['joint_comparison_review_seconds']:.3f}s"
                if "joint_comparison_review_seconds" in perf_metrics
                else "当前无",
            )
            perf_col14.metric(
                "广覆盖耗时",
                f"{perf_metrics['broader_coverage_review_seconds']:.3f}s"
                if "broader_coverage_review_seconds" in perf_metrics
                else "当前无",
            )
            perf_col15.metric(
                "组合收口耗时",
                f"{perf_metrics['combination_retention_review_seconds']:.3f}s"
                if "combination_retention_review_seconds" in perf_metrics
                else "当前无",
            )
            perf_col16, perf_col17, perf_col18 = st.columns(3, gap="medium")
            perf_col16.metric(
                "模型研究耗时",
                f"{perf_metrics['model_research_seconds']:.3f}s"
                if "model_research_seconds" in perf_metrics
                else "当前无",
            )
            perf_col17.metric(
                "特征研究耗时",
                f"{perf_metrics['feature_research_seconds']:.3f}s"
                if "feature_research_seconds" in perf_metrics
                else "当前无",
            )
            perf_col18.metric(
                "实验层耗时",
                f"{perf_metrics['experiment_research_seconds']:.3f}s"
                if "experiment_research_seconds" in perf_metrics
                else "当前无",
            )

    requested_workspace_layer = st.session_state.get("requested_workspace_layer")
    if requested_workspace_layer:
        if requested_workspace_layer in WORKSPACE_LAYER_OPTIONS:
            st.session_state["active_workspace_layer"] = requested_workspace_layer
            st.session_state["workspace_layer_widget"] = requested_workspace_layer
        st.session_state["requested_workspace_layer"] = None

    current_workspace_layer = st.session_state.get("active_workspace_layer", WORKSPACE_LAYER_OPTIONS[0])
    if current_workspace_layer not in WORKSPACE_LAYER_OPTIONS:
        current_workspace_layer = WORKSPACE_LAYER_OPTIONS[0]
        st.session_state["active_workspace_layer"] = current_workspace_layer

    current_widget_workspace_layer = st.session_state.get("workspace_layer_widget", current_workspace_layer)
    if current_widget_workspace_layer not in WORKSPACE_LAYER_OPTIONS:
        current_widget_workspace_layer = current_workspace_layer
        st.session_state["workspace_layer_widget"] = current_widget_workspace_layer

    st.markdown('<div class="dashboard-kicker">Workspace Layer</div>', unsafe_allow_html=True)
    st.radio(
        "当前工作区层",
        options=WORKSPACE_LAYER_OPTIONS,
        horizontal=True,
        key="workspace_layer_widget",
        on_change=sync_active_workspace_layer_from_widget,
        label_visibility="collapsed",
    )
    active_workspace_layer = st.session_state.get("active_workspace_layer", current_workspace_layer)
    if not st.session_state.get("active_research_section"):
        st.session_state["active_research_section"] = active_workspace_layer

    st.markdown(
        """
        <style>
        [data-testid="stTabs"]:first-of-type [data-baseweb="tab-list"],
        [data-testid="stTabs"]:first-of-type [data-baseweb="tab-highlight"] {
            display: none;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    workspace_tab_order = [active_workspace_layer] + [
        section_name for section_name in WORKSPACE_LAYER_OPTIONS
        if section_name != active_workspace_layer
    ]
    workspace_tabs = st.tabs(workspace_tab_order)
    workspace_tab_map = dict(zip(workspace_tab_order, workspace_tabs))
    analysis_tab = workspace_tab_map["核心分析"]
    model_strategy_tab = workspace_tab_map["模型 / 策略研究"]
    feature_tab = workspace_tab_map["特征 / 因子研究"]
    robustness_tab = workspace_tab_map["稳健性 / 实验"]
    cross_sectional_tab = workspace_tab_map["横截面研究"]
    management_tab = workspace_tab_map["结果管理"]

    with analysis_tab:
        render_workspace_group_header(
            "section-core-analysis",
            "Core Analysis",
            "核心分析",
            "先查看当前样本概览、研究图表和模型结果，再进入验证与结果解读。",
        )
        st.caption("阅读顺序建议：分析摘要 → 数据与图表 → 模型结果 → 测试期验证 → 混淆矩阵 → 结果解读。")

    with analysis_tab.container(border=True, key="summary_panel"):
        st.markdown('<div class="dashboard-kicker">Overview</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">分析摘要</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-desc">用更像金融仪表盘的方式，快速查看当前分析范围、样本规模和目标分布。</div>', unsafe_allow_html=True)

        summary_col1, summary_col2, summary_col3, summary_col4, summary_col5 = st.columns(5, gap="medium")
        if active_scope_mode == "多股票研究":
            summary_col1.metric("主展示股票", active_ticker)
            summary_col2.metric("研究模式", active_scope_mode)
            summary_col3.metric("研究股票数", len(active_ticker_list))
            summary_col4.metric("开始日期", str(active_start_date))
            summary_col5.metric("结束日期", str(active_end_date))
            st.caption(
                f"当前多股票研究覆盖：{format_selection_summary(active_ticker_list[:10])}"
                + (" ..." if len(active_ticker_list) > 10 else "")
                + "。核心分析区仍围绕主展示股票展开；当股票池较大时，横截面与批量排序模块会优先纳入前 "
                + f"{MAX_CROSS_SECTIONAL_TICKERS} 只做更稳定的比较。"
            )
        else:
            summary_col1.metric("当前股票代码", active_ticker)
            summary_col2.metric("开始日期", str(active_start_date))
            summary_col3.metric("结束日期", str(active_end_date))
            summary_col4.metric("原始数据行数", raw_row_count)
            summary_col5.metric("可建模样本数", modeling_row_count)

        summary_col6, summary_col7, summary_col8, summary_col9 = st.columns(4, gap="medium")
        if active_scope_mode == "多股票研究":
            summary_col6.metric("主展示股票原始行数", raw_row_count)
            summary_col7.metric("主展示股票可建模样本", modeling_row_count)
            summary_col8.metric("训练集大小", train_size)
            summary_col9.metric("测试集大小", test_size)
        else:
            summary_col6.metric("训练集大小", train_size)
            summary_col7.metric("测试集大小", test_size)
            summary_col8.metric("上涨样本数", up_count)
            summary_col9.metric("下跌样本数", down_count)

        if active_scope_mode == "多股票研究":
            summary_col10, summary_col11 = st.columns(2, gap="medium")
            summary_col10.metric("上涨样本数", up_count)
            summary_col11.metric("下跌样本数", down_count)

        st.subheader("目标分布")
        distribution_col1, distribution_col2 = st.columns([1, 1.15], gap="medium")
        st.session_state.setdefault("selected_target_group", "上涨样本")

        with distribution_col1:
            up_ratio = up_count / total_count
            down_ratio = down_count / total_count

            st.markdown(
                f"""
                <div class="distribution-card">
                    <div class="distribution-label">上涨样本</div>
                    <div class="distribution-value">{up_count}</div>
                    <div class="distribution-share">占比 {up_ratio:.1%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="distribution-card">
                    <div class="distribution-label">下跌样本</div>
                    <div class="distribution-value">{down_count}</div>
                    <div class="distribution-share">占比 {down_ratio:.1%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with distribution_col2:
            selected_group = st.radio(
                "查看样本组",
                options=["上涨样本", "下跌样本"],
                horizontal=True,
                key="selected_target_group",
            )

            distribution_fig = px.pie(
                distribution_df,
                names="样本类型",
                values="数量",
                hole=0.68,
                color_discrete_map={
                    "上涨样本": "#1D4ED8",
                    "下跌样本": "#8DA2BF",
                },
            )
            distribution_fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                autosize=False,
                height=320,
                margin=dict(l=16, r=16, t=12, b=56),
                showlegend=True,
                font=dict(color="#243b53"),
                uirevision="target_distribution_chart",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=-0.18,
                    xanchor="center",
                    x=0.5,
                    title_text="",
                ),
                annotations=[
                    dict(
                        text=f"总样本<br><b>{total_count}</b>",
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        font=dict(size=16, color="#102a43"),
                    )
                ],
            )
            distribution_fig.update_traces(
                textinfo="percent",
                textfont_size=13,
                marker=dict(line=dict(color="#ffffff", width=2)),
                sort=False,
                hovertemplate="%{label}<br>数量: %{value}<br>占比: %{percent}<extra></extra>",
            )
            st.plotly_chart(
                distribution_fig,
                use_container_width=True,
                key="target_distribution_chart",
            )

        selected_group = st.session_state["selected_target_group"]

        selected_target_value = 1 if selected_group == "上涨样本" else 0
        selected_samples_df = model_df[model_df["target"] == selected_target_value].copy()
        selected_sample_columns = ["Date", "Close"] + selected_feature_columns
        selected_samples_df = selected_samples_df[selected_sample_columns]

        st.markdown(f"**当前查看：{selected_group}**")
        st.caption(f"下方展示的是“{selected_group}”对应的样本明细。")
        st.dataframe(selected_samples_df, use_container_width=True, height=280)

    with analysis_tab.container(border=True, key="market_panel"):
        st.markdown('<div class="dashboard-kicker">Market Dashboard</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">数据与图表</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="dashboard-panel-desc">当前主图基于 {primary_model_name} + {primary_strategy_label}。'
            " 先查看研究型价格图表、信号位置和成交量，再阅读模型分析结果。</div>",
            unsafe_allow_html=True,
        )

        st.subheader("原始数据预览")
        preview_rows = min(len(df), 20)
        st.dataframe(df.head(preview_rows), use_container_width=True, height=360)

        signal_marker_df = selected_backtest_df.copy()
        long_marker_df = signal_marker_df[signal_marker_df["信号"] == 1]
        short_marker_df = signal_marker_df[signal_marker_df["信号"] == -1]
        volume_colors = ["#D32F2F" if close_price >= open_price else "#16A34A" for open_price, close_price in zip(df["Open"], df["Close"])]

        if chart_show_volume:
            research_fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                row_heights=[0.8, 0.2],
            )
        else:
            research_fig = make_subplots(
                rows=1,
                cols=1,
                shared_xaxes=True,
            )

        research_fig.add_trace(
            go.Candlestick(
                x=df["Date"],
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="K线",
                showlegend=False,
                increasing_line_color="#D32F2F",
                decreasing_line_color="#16A34A",
                increasing_fillcolor="#D32F2F",
                decreasing_fillcolor="#16A34A",
            ),
            row=1,
            col=1,
        )
        if chart_show_ma:
            research_fig.add_trace(
                go.Scatter(x=df["Date"], y=df["ma5"], mode="lines", name="ma5", line=dict(color="#60A5FA", width=1.8)),
                row=1,
                col=1,
            )
            research_fig.add_trace(
                go.Scatter(x=df["Date"], y=df["ma10"], mode="lines", name="ma10", line=dict(color="#2563EB", width=1.8)),
                row=1,
                col=1,
            )
            research_fig.add_trace(
                go.Scatter(x=df["Date"], y=df["ma20"], mode="lines", name="ma20", line=dict(color="#0F172A", width=2)),
                row=1,
                col=1,
            )
        if chart_show_signals and not long_marker_df.empty:
            research_fig.add_trace(
                go.Scatter(
                    x=long_marker_df["Date"],
                    y=long_marker_df["Low"] * 0.987,
                    mode="markers",
                    name="做多信号",
                    marker=dict(symbol="triangle-up", size=14, color="#D32F2F", line=dict(color="#ffffff", width=1.6)),
                    hovertemplate="日期: %{x|%Y-%m-%d}<br>信号: 做多<extra></extra>",
                ),
                row=1,
                col=1,
            )
        if chart_show_signals and not short_marker_df.empty:
            research_fig.add_trace(
                go.Scatter(
                    x=short_marker_df["Date"],
                    y=short_marker_df["High"] * 1.013,
                    mode="markers",
                    name="做空信号",
                    marker=dict(symbol="triangle-down", size=13, color="#16A34A", line=dict(color="#ffffff", width=1.4)),
                    hovertemplate="日期: %{x|%Y-%m-%d}<br>信号: 做空<extra></extra>",
                ),
                row=1,
                col=1,
            )
        if chart_show_volume:
            research_fig.add_trace(
                go.Bar(
                    x=df["Date"],
                    y=df["Volume"],
                    name="成交量",
                    marker_color=volume_colors,
                    opacity=0.85,
                    showlegend=False,
                ),
                row=2,
                col=1,
            )
        research_fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            title=dict(text=""),
            margin=dict(l=20, r=20, t=56, b=20),
            font=dict(color="#243b53"),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="left",
                x=0,
                title_text="",
                bgcolor="rgba(255,255,255,0.82)",
                bordercolor="#d9e2ec",
                borderwidth=1,
            ),
            xaxis_rangeslider_visible=False,
            hovermode="x unified",
            bargap=0.16,
            height=780 if chart_show_volume else 620,
        )
        research_fig.update_xaxes(showgrid=False, linecolor="#d9e2ec", row=1, col=1)
        research_fig.update_yaxes(gridcolor="#e9eff5", zeroline=False, title_text="价格", row=1, col=1)
        if chart_show_volume:
            research_fig.update_xaxes(showgrid=False, linecolor="#d9e2ec", row=2, col=1)
            research_fig.update_yaxes(gridcolor="#e9eff5", zeroline=False, title_text="成交量", row=2, col=1)

        st.subheader("价格研究图表")
        st.plotly_chart(research_fig, use_container_width=True)

    with analysis_tab.container(border=True, key="model_panel"):
        st.markdown('<div class="dashboard-kicker">Model Analysis</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">模型结果</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-desc">在保持当前模型逻辑不变的前提下，以更完整、更专业的分析面板方式展示结果。</div>', unsafe_allow_html=True)
        st.caption(f"当前主研究模型：{primary_model_name}。下方测试期验证、主回测与图表信号标记都会跟随这个选择。")

        model_export_df = build_model_metrics_dataframe(model_results)
        metrics_display_df = model_export_df.drop(columns=["最新预测"]).copy()

        result_col1, result_col2 = st.columns([1.5, 1], gap="medium")

        with result_col1:
            st.subheader("模型对比结果")
            st.table(metrics_display_df.set_index("模型"))

        with result_col2:
            st.subheader("最新预测结果")
            prediction_columns = st.columns(len(model_export_df), gap="small")
            for prediction_column, (_, prediction_row) in zip(
                prediction_columns, model_export_df.iterrows()
            ):
                prediction_column.metric(
                    prediction_row["模型"],
                    prediction_row["最新预测"],
                )

    with model_strategy_tab:
        render_workspace_group_header(
            "section-model-strategy-research",
            "Model & Strategy Research",
            "模型 / 策略研究",
            "把模型研究和策略研究放在同一工作层，先判断模型特征，再看回测、策略差异和信号行为。",
        )
        st.caption("建议阅读顺序：模型研究总览 → 简易策略回测 → 策略对比 → 交易 / 信号统计。")
        model_research_tab, backtest_subtab, strategy_compare_subtab, signal_stats_subtab = st.tabs(
            ["模型研究总览", "简易策略回测", "策略对比", "交易 / 信号统计"]
        )

    with model_research_tab.container(border=True, key="model_research_panel"):
        st.markdown('<div class="dashboard-kicker">Model Research</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">模型研究总览</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dashboard-panel-desc">把分类指标、成本后回测结果和稳健性摘要放到同一层看，帮助判断当前更适合关注哪类模型，而不只看单一分数。</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"以下比较统一基于 {primary_strategy_label}、交易成本 {st.session_state['research_trade_cost_pct']:.2f}%、"
            f"滑点 {st.session_state['research_slippage_pct']:.2f}% 和 {robustness_window_count} 个稳健性窗口。"
        )
        st.caption(f"当前主分析启用的特征组：{format_selection_summary(selected_feature_groups)}。")

        if model_research_overview_df.empty:
            st.info("当前样本暂时不足以形成完整的模型研究总览。")
        else:
            accuracy_leader_df = get_valid_metric_df(model_research_overview_df, ["Accuracy"])
            if not accuracy_leader_df.empty:
                accuracy_best_value = accuracy_leader_df["Accuracy"].max()
                accuracy_leader_df = accuracy_leader_df[
                    accuracy_leader_df["Accuracy"] == accuracy_best_value
                ]
                accuracy_leader_row = accuracy_leader_df.iloc[0]
            else:
                accuracy_best_value = np.nan
                accuracy_leader_row = None

            excess_leader_df = get_valid_metric_df(model_research_overview_df, ["成本后超额收益"])
            if not excess_leader_df.empty:
                excess_best_value = excess_leader_df["成本后超额收益"].max()
                excess_leader_df = excess_leader_df[
                    excess_leader_df["成本后超额收益"] == excess_best_value
                ]
                excess_leader_row = excess_leader_df.iloc[0]
            else:
                excess_best_value = np.nan
                excess_leader_row = None

            drawdown_leader_df = get_valid_metric_df(model_research_overview_df, ["成本后最大回撤"])
            if not drawdown_leader_df.empty:
                drawdown_best_value = drawdown_leader_df["成本后最大回撤"].min()
                drawdown_leader_df = drawdown_leader_df[
                    drawdown_leader_df["成本后最大回撤"] == drawdown_best_value
                ]
                drawdown_leader_row = drawdown_leader_df.iloc[0]
            else:
                drawdown_best_value = np.nan
                drawdown_leader_row = None

            robustness_available = model_research_overview_df["正超额窗口数"].notna().any()
            if robustness_available:
                robustness_sort_df = model_research_overview_df.copy()
                robustness_sort_df["正超额窗口数"] = robustness_sort_df["正超额窗口数"].fillna(-1)
                robustness_sort_df["平均超额收益"] = robustness_sort_df["平均超额收益"].fillna(-999.0)
                robustness_leader_row = robustness_sort_df.sort_values(
                    ["正超额窗口数", "平均超额收益"],
                    ascending=[False, False],
                ).iloc[0]
            else:
                robustness_leader_row = None

            overview_metric_col1, overview_metric_col2, overview_metric_col3, overview_metric_col4 = st.columns(4, gap="medium")
            if accuracy_leader_row is not None:
                overview_metric_col1.metric(
                    "最高准确率模型",
                    accuracy_leader_row["模型"] if len(accuracy_leader_df) == 1 else "并列领先",
                    f'{accuracy_best_value:.2%}' if len(accuracy_leader_df) == 1 else f'{len(accuracy_leader_df)} 个模型同为 {accuracy_best_value:.2%}',
                )
            else:
                overview_metric_col1.metric("最高准确率模型", "样本不足", "当前该指标无可比较值")

            if excess_leader_row is not None:
                overview_metric_col2.metric(
                    "最佳成本后超额收益",
                    excess_leader_row["模型"] if len(excess_leader_df) == 1 else "并列领先",
                    f'{excess_best_value:.2%}' if len(excess_leader_df) == 1 else f'{len(excess_leader_df)} 个模型同为 {excess_best_value:.2%}',
                )
            else:
                overview_metric_col2.metric("最佳成本后超额收益", "样本不足", "当前该指标无可比较值")

            if drawdown_leader_row is not None:
                overview_metric_col3.metric(
                    "最小成本后回撤",
                    drawdown_leader_row["模型"] if len(drawdown_leader_df) == 1 else "并列领先",
                    f'{drawdown_best_value:.2%}' if len(drawdown_leader_df) == 1 else f'{len(drawdown_leader_df)} 个模型同为 {drawdown_best_value:.2%}',
                )
            else:
                overview_metric_col3.metric("最小成本后回撤", "样本不足", "当前该指标无可比较值")
            if robustness_leader_row is not None:
                overview_metric_col4.metric(
                    "稳健性领先模型",
                    robustness_leader_row["模型"],
                    f'{int(robustness_leader_row["正超额窗口数"])} 个正超额窗口',
                )
            else:
                overview_metric_col4.metric(
                    "稳健性领先模型",
                    "样本不足",
                    "暂无可比窗口",
                )

            model_research_display_df = model_research_overview_df.rename(
                columns={
                    "Accuracy": "准确率",
                    "Precision": "精确率",
                    "Recall": "召回率",
                    "F1": "F1",
                }
            ).copy()
            for column in [
                "准确率",
                "精确率",
                "召回率",
                "F1",
                "成本后策略累计收益",
                "成本后超额收益",
                "成本后最大回撤",
                "胜率",
                "平均超额收益",
            ]:
                model_research_display_df[column] = model_research_display_df[column].map(
                    lambda value: "-" if pd.isna(value) else f"{value:.2%}"
                )
            model_research_display_df["正超额窗口数"] = model_research_display_df["正超额窗口数"].map(
                lambda value: "-" if pd.isna(value) else int(value)
            )

            st.subheader("模型研究摘要")
            st.dataframe(
                model_research_display_df,
                use_container_width=True,
                height=240,
            )

            leader_counts = {}
            leader_counts[accuracy_leader_row["模型"]] = leader_counts.get(accuracy_leader_row["模型"], 0) + 1
            leader_counts[excess_leader_row["模型"]] = leader_counts.get(excess_leader_row["模型"], 0) + 1
            leader_counts[drawdown_leader_row["模型"]] = leader_counts.get(drawdown_leader_row["模型"], 0) + 1
            if robustness_leader_row is not None:
                leader_counts[robustness_leader_row["模型"]] = leader_counts.get(robustness_leader_row["模型"], 0) + 1

            dominant_model_name = max(leader_counts, key=leader_counts.get)
            dominant_model_score = leader_counts[dominant_model_name]

            if dominant_model_score >= 3:
                overall_text = (
                    f"{dominant_model_name} 当前在多个维度同时领先，说明它不只是单一指标更高，"
                    "而是在当前样本里呈现出更完整的研究优势。"
                )
            elif accuracy_leader_row["模型"] == excess_leader_row["模型"]:
                overall_text = (
                    f"{accuracy_leader_row['模型']} 同时拿到了准确率和成本后超额收益领先，"
                    "当前更像是分类结果和策略结果都比较一致的模型。"
                )
            else:
                overall_text = (
                    f"准确率领先的是 {accuracy_leader_row['模型']}，但成本后超额收益领先的是 "
                    f"{excess_leader_row['模型']}，说明当前还没有一个绝对统一的“最佳模型”。"
                )

            if accuracy_leader_row["模型"] != excess_leader_row["模型"]:
                cost_view_text = (
                    f"{accuracy_leader_row['模型']} 的分类准确率更高，但 {excess_leader_row['模型']} 的成本后超额收益更好，"
                    "说明更高的分类分数不一定会自然转化成更好的策略表现。"
                )
            elif excess_leader_row["成本后超额收益"] <= 0:
                cost_view_text = (
                    f"{excess_leader_row['模型']} 虽然是当前成本后表现最好的模型，但成本后超额收益仍为 "
                    f"{excess_leader_row['成本后超额收益']:.2%}，说明交易摩擦已经明显压缩了策略优势。"
                )
            else:
                cost_view_text = (
                    f"{excess_leader_row['模型']} 当前在成本后超额收益上最强（{excess_leader_row['成本后超额收益']:.2%}），"
                    "说明它在策略层面的可用性也相对更高。"
                )

            if robustness_leader_row is None:
                robustness_text = "当前样本不足以稳定比较各模型的多窗口稳健性，因此还不能对长期一致性下结论。"
            elif int(robustness_leader_row["正超额窗口数"]) == 0:
                robustness_text = (
                    f"{robustness_leader_row['模型']} 虽然是当前稳健性排序最靠前的模型，"
                    "但仍然没有形成正超额窗口，说明当前稳健性证据偏弱。"
                )
            else:
                robustness_text = (
                    f"{robustness_leader_row['模型']} 在稳健性上更靠前（"
                    f"{int(robustness_leader_row['正超额窗口数'])} 个正超额窗口，平均超额收益 "
                    f"{robustness_leader_row['平均超额收益']:.2%}），"
                    "不过仍然建议结合窗口差异一起理解。"
                )

            st.subheader("模型研究解读")
            model_research_note_col1, model_research_note_col2, model_research_note_col3 = st.columns(3, gap="medium")
            model_research_note_col1.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">Overall Reading</div>
                    <div class="interpret-value">综合表现</div>
                    <div class="interpret-text">{overall_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            model_research_note_col2.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">After Costs</div>
                    <div class="interpret-value">成本后视角</div>
                    <div class="interpret-text">{cost_view_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            model_research_note_col3.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">Robustness</div>
                    <div class="interpret-value">稳健性视角</div>
                    <div class="interpret-text">{robustness_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with analysis_tab.container(border=True, key="validation_panel"):
        st.markdown('<div class="dashboard-kicker">Validation View</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">测试期验证</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-desc">按测试集时间顺序查看预测是否正确，帮助更直观地理解模型在测试期内的表现。</div>', unsafe_allow_html=True)

        st.caption(
            f"当前查看 {primary_model_name} 在测试期内的逐期预测结果。"
        )

        validation_export_df = validation_df[["Date", "真实方向", "预测方向", "结果"]].copy()
        st.dataframe(
            validation_export_df,
            use_container_width=True,
            height=320,
        )

        validation_chart_col1, validation_chart_col2 = st.columns(2, gap="medium")

        correctness_chart = px.scatter(
            validation_df,
            x="Date",
            y="结果",
            color="结果",
            symbol="结果",
            title="测试期逐期正确性",
            category_orders={"结果": ["错误", "正确"]},
            color_discrete_map={"正确": "#1D4ED8", "错误": "#C0565B"},
            symbol_map={"正确": "circle", "错误": "x"},
        )
        correctness_chart.update_layout(
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            margin=dict(l=20, r=20, t=56, b=20),
            title_font=dict(size=18, color="#102a43"),
            font=dict(color="#243b53"),
            legend_title_text="结果",
        )
        correctness_chart.update_xaxes(showgrid=False, linecolor="#d9e2ec")
        correctness_chart.update_yaxes(
            gridcolor="#e9eff5",
            zeroline=False,
            title_text="结果",
            categoryorder="array",
            categoryarray=["错误", "正确"],
        )
        correctness_chart.update_traces(
            marker=dict(size=12, line=dict(width=1.5, color="#ffffff")),
            hovertemplate=(
                "日期: %{x|%Y-%m-%d}<br>"
                "结果: %{y}<br>"
                "真实方向: %{customdata[0]}<br>"
                "预测方向: %{customdata[1]}<extra></extra>"
            ),
            customdata=validation_df[["真实方向", "预测方向"]].to_numpy(),
        )
        validation_chart_col1.plotly_chart(correctness_chart, use_container_width=True)

        cumulative_chart = px.line(
            validation_df,
            x="Date",
            y="累计正确率",
            title="测试期累计正确率",
            markers=True,
            color_discrete_sequence=["#3E7CB1"],
        )
        cumulative_chart.update_layout(
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            margin=dict(l=20, r=20, t=56, b=20),
            title_font=dict(size=18, color="#102a43"),
            font=dict(color="#243b53"),
            yaxis_tickformat=".0%",
        )
        cumulative_chart.update_xaxes(showgrid=False, linecolor="#d9e2ec")
        cumulative_chart.update_yaxes(
            gridcolor="#e9eff5",
            zeroline=False,
            range=[0, 1],
            title_text="累计正确率",
        )
        validation_chart_col2.plotly_chart(cumulative_chart, use_container_width=True)

    with backtest_subtab.container(border=True, key="backtest_panel"):
        st.markdown('<div class="dashboard-kicker">Backtest View</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">简易策略回测</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-desc">基于当前模型在测试期的方向预测，做一个轻量的做多/做空策略模拟，用来观察策略收益与基准收益的差异。</div>', unsafe_allow_html=True)

        backtest_df = selected_backtest_df
        backtest_metrics = selected_backtest_metrics
        strategy_cumulative_return = backtest_metrics["策略累计收益"]
        after_cost_strategy_cumulative_return = backtest_metrics["成本后策略累计收益"]
        benchmark_cumulative_return = backtest_metrics["基准累计收益"]
        excess_return = backtest_metrics["超额收益"]
        after_cost_excess_return = backtest_metrics["成本后超额收益"]
        cost_erosion = backtest_metrics["成本侵蚀"]
        signal_win_rate = backtest_metrics["方向判断胜率"]
        max_drawdown = backtest_metrics["最大回撤"]
        after_cost_max_drawdown = backtest_metrics["成本后最大回撤"]
        test_sample_count = len(backtest_df)
        long_signal_count = backtest_metrics["做多次数"]
        short_signal_count = backtest_metrics["做空次数"]
        flat_signal_count = backtest_metrics["空仓次数"]
        long_ratio = long_signal_count / test_sample_count if test_sample_count else 0
        short_ratio = short_signal_count / test_sample_count if test_sample_count else 0
        flat_ratio = flat_signal_count / test_sample_count if test_sample_count else 0
        friction_switch_count = backtest_metrics["信号切换次数"]
        trade_event_count = backtest_metrics["交易事件次数"]

        st.caption(
            f"当前主回测基于 {primary_model_name} + {primary_strategy_label}："
            + ("预测上涨时做多，预测下跌时空仓。" if primary_strategy_mode == "long_flat" else "预测上涨时做多，预测下跌时做空。")
        )
        st.subheader("回测摘要")

        backtest_metric_col1, backtest_metric_col2, backtest_metric_col3, backtest_metric_col4 = st.columns(4, gap="medium")
        backtest_metric_col1.metric("成本前策略累计收益", f"{strategy_cumulative_return:.2%}")
        backtest_metric_col2.metric("成本后策略累计收益", f"{after_cost_strategy_cumulative_return:.2%}")
        backtest_metric_col3.metric("基准累计收益", f"{benchmark_cumulative_return:.2%}")
        backtest_metric_col4.metric("成本侵蚀", f"{cost_erosion:.2%}")

        backtest_metric_col5, backtest_metric_col6, backtest_metric_col7 = st.columns(3, gap="medium")
        backtest_metric_col5.metric("成本后超额收益", f"{after_cost_excess_return:.2%}")
        backtest_metric_col6.metric("胜率（方向判断）", f"{signal_win_rate:.2%}")
        backtest_metric_col7.metric("成本后最大回撤", f"{after_cost_max_drawdown:.2%}")

        st.caption(
            f"这里的胜率按测试期方向判断是否正确计算；当前回测使用单次交易成本 {st.session_state['research_trade_cost_pct']:.2f}% "
            f"+ 滑点 {st.session_state['research_slippage_pct']:.2f}% 的简化假设，只在信号发生变化时扣减。"
        )

        if primary_strategy_mode == "long_flat":
            if long_ratio <= 0.2:
                signal_text = (
                    f"测试期内只有 {long_signal_count} 次做多信号，占比 {long_ratio:.2%}；"
                    f"另外有 {flat_signal_count} 次空仓，占比 {flat_ratio:.2%}，说明策略大部分时间选择观望。"
                )
            elif long_ratio >= 0.8:
                signal_text = (
                    f"测试期内有 {long_signal_count} 次做多信号，占比 {long_ratio:.2%}；"
                    f"只有 {flat_signal_count} 次空仓，说明策略大部分时间保持多头暴露。"
                )
            else:
                signal_text = (
                    f"测试期内有 {long_signal_count} 次做多、{flat_signal_count} 次空仓，"
                    "说明策略在参与市场和观望之间做了比较明显的切换。"
                )
        else:
            if long_ratio <= 0.2:
                signal_text = (
                    f"测试期内只有 {long_signal_count} 次做多信号，占比 {long_ratio:.2%}；"
                    f"另外 {short_signal_count} 次是做空信号，占比 {short_ratio:.2%}，说明策略大部分时间偏向看空。"
                )
            elif long_ratio >= 0.8:
                signal_text = (
                    f"测试期内有 {long_signal_count} 次做多信号，占比 {long_ratio:.2%}；"
                    f"只有 {short_signal_count} 次做空，说明策略大部分时间偏向看多。"
                )
            else:
                signal_text = (
                    f"测试期内有 {long_signal_count} 次做多、{short_signal_count} 次做空，"
                    "说明策略在测试期内有比较明显的多空切换。"
                )

        if after_cost_excess_return > 0.01:
            relative_text = (
                f"成本后策略累计收益为 {after_cost_strategy_cumulative_return:.2%}，高于基准的 "
                f"{benchmark_cumulative_return:.2%}，成本后超额收益为 {after_cost_excess_return:.2%}。"
                " 说明在计入交易摩擦后，这组测试期信号仍然优于简单持有。"
            )
        elif after_cost_excess_return < -0.01:
            relative_text = (
                f"成本后策略累计收益为 {after_cost_strategy_cumulative_return:.2%}，低于基准的 "
                f"{benchmark_cumulative_return:.2%}，成本后超额收益为 {after_cost_excess_return:.2%}。"
                " 说明在计入交易摩擦后，这组测试期信号暂时跑输基准。"
            )
        else:
            relative_text = (
                f"成本后策略累计收益为 {after_cost_strategy_cumulative_return:.2%}，基准为 "
                f"{benchmark_cumulative_return:.2%}，两者差距只有 {after_cost_excess_return:.2%}。"
                " 说明当前测试期内，计入交易摩擦后策略和基准表现比较接近。"
            )

        if test_sample_count < 20:
            sample_text = (
                f"当前测试期只有 {test_sample_count} 个样本，结果很容易被少数几次预测影响，"
                " 所以更适合当作原型参考，而不是稳定结论。"
            )
        elif test_sample_count < 40:
            sample_text = (
                f"当前测试期共有 {test_sample_count} 个样本，样本量仍然偏小，"
                " 解读时要保留一定谨慎。"
            )
        else:
            sample_text = (
                f"当前测试期共有 {test_sample_count} 个样本，已经能提供初步参考，"
                " 但仍然属于原型阶段的简化回测。"
            )

        if abs(after_cost_strategy_cumulative_return) < 0.01:
            if primary_strategy_mode == "long_flat":
                return_state_text = (
                    "当前策略累计收益接近 0%，通常表示两种情况之一：一是做多机会较少、整体参与度不高，"
                    " 二是虽然有做多信号，但几次盈亏在计入交易摩擦后大致相互抵消。"
                )
            else:
                return_state_text = (
                    "当前策略累计收益接近 0%，通常表示两种情况之一：一是做多和做空信号彼此抵消，"
                    " 二是虽然有交易，但几次盈亏在计入交易摩擦后大致相互抵消。"
                )
        elif after_cost_strategy_cumulative_return > 0:
            if primary_strategy_mode == "long_flat":
                return_state_text = (
                    f"当前成本后策略累计收益为正（{after_cost_strategy_cumulative_return:.2%}），说明在这段测试期里，"
                    " 按预测方向做多、其余时间空仓后，整体仍取得了正向结果。"
                )
            else:
                return_state_text = (
                    f"当前成本后策略累计收益为正（{after_cost_strategy_cumulative_return:.2%}），说明在这段测试期里，"
                    " 按预测方向做多和做空后，整体仍取得了正向结果。"
                )
        else:
            if primary_strategy_mode == "long_flat":
                return_state_text = (
                    f"当前成本后策略累计收益为负（{after_cost_strategy_cumulative_return:.2%}），说明在这段测试期里，"
                    " 按预测方向做多、其余时间空仓后，整体上仍有回撤压力。"
                )
            else:
                return_state_text = (
                    f"当前成本后策略累计收益为负（{after_cost_strategy_cumulative_return:.2%}），说明在这段测试期里，"
                    " 按预测方向做多和做空后，整体上仍有回撤压力。"
                )

        cost_text = (
            f"当前设置下，测试期共发生 {trade_event_count} 次建仓 / 平仓 / 换向事件，"
            f"其中相邻期信号切换 {friction_switch_count} 次。"
            f" 成本前累计收益为 {strategy_cumulative_return:.2%}，成本后为 {after_cost_strategy_cumulative_return:.2%}，"
            f" 成本侵蚀为 {cost_erosion:.2%}。切换越频繁，真实可实现收益越容易被压缩。"
        )

        st.subheader("回测解读")
        backtest_note_col1, backtest_note_col2 = st.columns(2, gap="medium")
        backtest_note_col3, backtest_note_col4 = st.columns(2, gap="medium")

        backtest_note_col1.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">Signal Activity</div>
                <div class="interpret-value">持仓信号</div>
                <div class="interpret-text">{signal_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        backtest_note_col2.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">Benchmark Comparison</div>
                <div class="interpret-value">相对基准</div>
                <div class="interpret-text">{relative_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        backtest_note_col3.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">Sample Impact</div>
                <div class="interpret-value">样本影响</div>
                <div class="interpret-text">{sample_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        backtest_note_col4.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">Cost Impact</div>
                <div class="interpret-value">成本影响</div>
                <div class="interpret-text">{cost_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(return_state_text + " 当前结果仍然属于简化原型回测，不构成真实交易结论。")

        backtest_curve_df = backtest_df[["Date", "策略累计收益", "成本后策略累计收益", "基准累计收益"]].copy()
        backtest_curve_df = backtest_curve_df.rename(
            columns={
                "策略累计收益": "策略（成本前）",
                "成本后策略累计收益": "策略（成本后）",
                "基准累计收益": "基准",
            }
        )
        backtest_curve_df = backtest_curve_df.melt(
            id_vars="Date",
            var_name="收益类型",
            value_name="累计收益",
        )

        st.subheader("累计收益曲线")
        backtest_chart = px.line(
            backtest_curve_df,
            x="Date",
            y="累计收益",
            color="收益类型",
            title="累计收益曲线",
            color_discrete_map={"策略（成本前）": "#1D4ED8", "策略（成本后）": "#0F172A", "基准": "#8DA2BF"},
        )
        backtest_chart.update_layout(
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            margin=dict(l=20, r=20, t=56, b=20),
            title_font=dict(size=18, color="#102a43"),
            font=dict(color="#243b53"),
            yaxis_tickformat=".0%",
            legend_title_text="收益类型",
        )
        backtest_chart.update_xaxes(showgrid=False, linecolor="#d9e2ec")
        backtest_chart.update_yaxes(
            gridcolor="#e9eff5",
            zeroline=False,
            title_text="累计收益",
        )
        st.plotly_chart(backtest_chart, use_container_width=True)

        st.subheader("回测明细")
        backtest_detail_df = backtest_df[
            [
                "Date",
                "预测方向",
                "策略方向",
                "信号",
                "结果",
                "信号变动幅度",
                "总摩擦率",
                "下一期收益率",
                "成本前策略收益率",
                "成本后策略收益率",
                "基准收益率",
            ]
        ].copy()
        backtest_detail_df["Date"] = pd.to_datetime(backtest_detail_df["Date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(backtest_detail_df, use_container_width=True, height=280)

    with strategy_compare_subtab.container(border=True, key="strategy_compare_panel"):
        st.markdown('<div class="dashboard-kicker">Strategy Research</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">策略对比</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-desc">在同一组测试期预测结果上，对比 Long/Flat 和 Long/Short 两种简单策略的表现差异。</div>', unsafe_allow_html=True)
        st.caption(
            f"当前策略对比统一基于 {primary_model_name} 的测试期预测结果。"
            " Long/Flat：预测上涨时做多，预测下跌时空仓。"
            " Long/Short：预测上涨时做多，预测下跌时做空。"
        )

        comparison_metrics_df = pd.DataFrame(
            [
                {
                    "策略": "Long/Flat",
                    "策略累计收益": f'{long_flat_metrics["策略累计收益"]:.2%}',
                    "基准累计收益": f'{long_flat_metrics["基准累计收益"]:.2%}',
                    "超额收益": f'{long_flat_metrics["超额收益"]:.2%}',
                    "最大回撤": f'{long_flat_metrics["最大回撤"]:.2%}',
                    "方向判断胜率": f'{long_flat_metrics["方向判断胜率"]:.2%}',
                    "做多次数": long_flat_metrics["做多次数"],
                    "做空次数": long_flat_metrics["做空次数"],
                    "空仓次数": long_flat_metrics["空仓次数"],
                },
                {
                    "策略": "Long/Short",
                    "策略累计收益": f'{long_short_metrics["策略累计收益"]:.2%}',
                    "基准累计收益": f'{long_short_metrics["基准累计收益"]:.2%}',
                    "超额收益": f'{long_short_metrics["超额收益"]:.2%}',
                    "最大回撤": f'{long_short_metrics["最大回撤"]:.2%}',
                    "方向判断胜率": f'{long_short_metrics["方向判断胜率"]:.2%}',
                    "做多次数": long_short_metrics["做多次数"],
                    "做空次数": long_short_metrics["做空次数"],
                    "空仓次数": long_short_metrics["空仓次数"],
                },
            ]
        )

        st.subheader("策略对比结果")
        st.table(comparison_metrics_df.set_index("策略"))

        comparison_curve_df = pd.DataFrame(
            {
                "Date": long_flat_df["Date"],
                "Long/Flat": long_flat_df["策略累计收益"],
                "Long/Short": long_short_df["策略累计收益"],
                "Benchmark": long_short_df["基准累计收益"],
            }
        )
        comparison_curve_df = comparison_curve_df.melt(
            id_vars="Date",
            var_name="策略类型",
            value_name="累计收益",
        )

        st.subheader("累计收益对比")
        comparison_chart = px.line(
            comparison_curve_df,
            x="Date",
            y="累计收益",
            color="策略类型",
            title="策略累计收益对比",
            color_discrete_map={
                "Long/Flat": "#3E7CB1",
                "Long/Short": "#1D4ED8",
                "Benchmark": "#8DA2BF",
            },
        )
        comparison_chart.update_layout(
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            margin=dict(l=20, r=20, t=56, b=20),
            title_font=dict(size=18, color="#102a43"),
            font=dict(color="#243b53"),
            yaxis_tickformat=".0%",
            legend_title_text="策略类型",
        )
        comparison_chart.update_xaxes(showgrid=False, linecolor="#d9e2ec")
        comparison_chart.update_yaxes(
            gridcolor="#e9eff5",
            zeroline=False,
            title_text="累计收益",
        )
        st.plotly_chart(comparison_chart, use_container_width=True)

    with feature_tab:
        render_workspace_group_header(
            "section-feature-research",
            "Feature Research",
            "特征 / 因子研究",
            "把特征组比较从稳健性层单独拆出来，先判断当前特征证据，再进入更重的稳健性和实验模块。",
        )
        st.caption("这一层聚焦不同特征组配置的相对价值：先看摘要，再看图表，最后阅读结果是否真的拉开差距。")

    robustness_export_df = pd.DataFrame()
    with robustness_tab:
        render_workspace_group_header(
            "section-robustness-experiments",
            "Robustness & Experiments",
            "稳健性 / 实验",
            "把多窗口稳健性和参数敏感性集中在同一工作层，专门用于检查结论是否会随时间窗口或参数变化而明显改变。",
        )
        st.caption("这一层属于更深入的研究检查。建议先完成核心分析和模型 / 策略研究，再回到这里判断结果是否足够稳。")
        robustness_detail_tab, experiment_detail_tab = robustness_tab.tabs(["多窗口稳健性验证", "参数敏感性 / 策略实验"])

    with robustness_detail_tab.container(border=True, key="robustness_panel"):
        st.markdown('<div class="dashboard-kicker">Robustness Research</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">多窗口稳健性验证</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-desc">在多个时间窗口里重复当前模型与策略流程，观察收益、胜率和回撤是否稳定，而不是只依赖单一测试期。</div>', unsafe_allow_html=True)

        if robustness_summary_df.empty:
            st.warning(robustness_meta["message"])
        else:
            st.caption(
                f"当前稳健性验证基于 {primary_model_name} + {primary_strategy_label}，"
                f"采用 {robustness_meta['window_count']} 个 {robustness_validation_mode}。"
                f" 每个窗口长度约为 {robustness_meta['window_size']} 个可建模样本。"
            )

            valid_robustness_excess_df = get_valid_metric_df(robustness_summary_df, ["成本后超额收益"])
            valid_robustness_return_df = get_valid_metric_df(robustness_summary_df, ["成本后策略累计收益"])
            positive_window_count = int((valid_robustness_excess_df["成本后超额收益"] > 0).sum()) if not valid_robustness_excess_df.empty else 0
            negative_window_count = int((valid_robustness_excess_df["成本后超额收益"] < 0).sum()) if not valid_robustness_excess_df.empty else 0
            mean_after_cost_excess = valid_robustness_excess_df["成本后超额收益"].mean() if not valid_robustness_excess_df.empty else np.nan
            after_cost_return_std = valid_robustness_return_df["成本后策略累计收益"].std(ddof=0) if not valid_robustness_return_df.empty else np.nan
            max_after_cost_return = valid_robustness_return_df["成本后策略累计收益"].max() if not valid_robustness_return_df.empty else np.nan
            min_after_cost_return = valid_robustness_return_df["成本后策略累计收益"].min() if not valid_robustness_return_df.empty else np.nan
            best_window_row = safe_metric_row(robustness_summary_df, "成本后超额收益", "max")
            worst_window_row = safe_metric_row(robustness_summary_df, "成本后超额收益", "min")

            summary_metric_col1, summary_metric_col2, summary_metric_col3, summary_metric_col4 = st.columns(4, gap="medium")
            summary_metric_col1.metric("正超额窗口数", f"{positive_window_count} / {len(robustness_summary_df)}")
            summary_metric_col2.metric(
                "平均成本后超额收益",
                format_metric_value_or_fallback(mean_after_cost_excess),
            )
            if best_window_row is not None:
                summary_metric_col3.metric(
                    "最佳窗口",
                    str(best_window_row["窗口编号"]),
                    f'{best_window_row["成本后超额收益"]:.2%}',
                )
            else:
                summary_metric_col3.metric("最佳窗口", "样本不足", "当前该指标无可比较值")
            if worst_window_row is not None:
                summary_metric_col4.metric(
                    "最差窗口",
                    str(worst_window_row["窗口编号"]),
                    f'{worst_window_row["成本后超额收益"]:.2%}',
                )
            else:
                summary_metric_col4.metric("最差窗口", "样本不足", "当前该指标无可比较值")

            robustness_display_df = robustness_summary_df.copy()
            robustness_display_df["开始日期"] = robustness_display_df["开始日期"].dt.strftime("%Y-%m-%d")
            robustness_display_df["结束日期"] = robustness_display_df["结束日期"].dt.strftime("%Y-%m-%d")
            for column in [
                "成本前策略累计收益",
                "成本后策略累计收益",
                "基准累计收益",
                "成本后超额收益",
                "成本后最大回撤",
                "胜率",
            ]:
                robustness_display_df[column] = robustness_display_df[column].map(lambda value: f"{value:.2%}")

            robustness_export_df = robustness_display_df.copy()

            st.subheader("稳健性摘要")
            st.dataframe(
                robustness_display_df,
                use_container_width=True,
                height=280,
            )

            if valid_robustness_return_df.empty:
                st.info("当前样本不足，暂不生成稳健性收益图和稳健性解读。")
            else:
                robustness_chart_df = robustness_summary_df[
                    ["窗口编号", "成本后策略累计收益", "基准累计收益"]
                ].dropna(subset=["成本后策略累计收益", "基准累计收益"], how="all").melt(
                    id_vars="窗口编号",
                    var_name="收益类型",
                    value_name="累计收益",
                )
                robustness_chart = px.bar(
                    robustness_chart_df,
                    x="窗口编号",
                    y="累计收益",
                    color="收益类型",
                    barmode="group",
                    title="多窗口收益对比",
                    color_discrete_map={
                        "成本后策略累计收益": "#1D4ED8",
                        "基准累计收益": "#8DA2BF",
                    },
                )
                robustness_chart.update_layout(
                    template="plotly_white",
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    margin=dict(l=20, r=20, t=56, b=20),
                    title_font=dict(size=18, color="#102a43"),
                    font=dict(color="#243b53"),
                    yaxis_tickformat=".0%",
                    legend_title_text="收益类型",
                )
                robustness_chart.update_xaxes(showgrid=False, linecolor="#d9e2ec")
                robustness_chart.update_yaxes(
                    gridcolor="#e9eff5",
                    zeroline=False,
                    title_text="累计收益",
                )
                st.plotly_chart(robustness_chart, use_container_width=True)

                if after_cost_return_std <= 0.05:
                    stability_text = (
                        f"各窗口成本后策略收益的波动相对较小（标准差 {after_cost_return_std:.2%}），"
                        " 当前结果看起来相对稳定。"
                    )
                elif after_cost_return_std <= 0.12:
                    stability_text = (
                        f"各窗口成本后策略收益有一定起伏（标准差 {after_cost_return_std:.2%}），"
                        " 说明结果并不是完全稳定，但也没有极端分化。"
                    )
                else:
                    stability_text = (
                        f"各窗口成本后策略收益差异较大（标准差 {after_cost_return_std:.2%}），"
                        " 说明当前策略对不同时间阶段比较敏感。"
                    )

                if valid_robustness_excess_df.empty:
                    coverage_text = "当前无有效稳健性结果，暂时无法判断哪些窗口真正跑赢或跑输基准。"
                elif positive_window_count == len(valid_robustness_excess_df):
                    coverage_text = "所有有效窗口的成本后超额收益都为正，说明当前证据里没有出现明显失效窗口。"
                elif positive_window_count == 0:
                    coverage_text = "所有有效窗口的成本后超额收益都不为正，说明当前策略没有表现出稳定跑赢基准的迹象。"
                else:
                    coverage_text = (
                        f"{positive_window_count} 个窗口跑赢基准，{negative_window_count} 个窗口跑输基准，"
                        f" 其中最弱的是 {worst_window_row['窗口编号']}（{worst_window_row['成本后超额收益']:.2%}），"
                        " 说明策略更像是在部分阶段有效，而不是全阶段都稳定占优。"
                    )

                if valid_robustness_excess_df.empty:
                    conclusion_text = "当前样本不足，暂不生成稳健性结论；建议扩大区间或增加可形成窗口的样本后再比较。"
                elif len(robustness_summary_df) < robustness_window_count:
                    conclusion_text = (
                        f"当前只形成了 {len(robustness_summary_df)} 个有效窗口，证据仍然偏弱；"
                        " 如果希望更可靠，最好扩大样本区间后再观察。"
                    )
                elif mean_after_cost_excess > 0 and positive_window_count >= max(2, len(valid_robustness_excess_df) - 1):
                    conclusion_text = (
                        f"当前多窗口平均成本后超额收益为 {mean_after_cost_excess:.2%}，"
                        f"且多数窗口跑赢基准，说明这组结果的稳健性证据相对更强。"
                    )
                elif mean_after_cost_excess > 0:
                    conclusion_text = (
                        f"当前多窗口平均成本后超额收益为 {mean_after_cost_excess:.2%}，"
                        f" 最佳窗口是 {best_window_row['窗口编号']}（{best_window_row['成本后超额收益']:.2%}），"
                        " 但窗口间差异仍然存在，说明策略可能只在部分阶段更有效。"
                    )
                else:
                    conclusion_text = (
                        f"当前多窗口平均成本后超额收益为 {mean_after_cost_excess:.2%}，"
                        f"窗口最好结果为 {max_after_cost_return:.2%}、最差结果为 {min_after_cost_return:.2%}，"
                        " 说明当前稳健性证据偏弱，还不能说明策略具有稳定优势。"
                    )

                st.subheader("稳健性解读")
                robustness_note_col1, robustness_note_col2, robustness_note_col3 = st.columns(3, gap="medium")
                robustness_note_col1.markdown(
                    f"""
                    <div class="interpret-card">
                        <div class="interpret-label">Stability</div>
                        <div class="interpret-value">结果波动</div>
                        <div class="interpret-text">{stability_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                robustness_note_col2.markdown(
                    f"""
                    <div class="interpret-card">
                        <div class="interpret-label">Window Coverage</div>
                        <div class="interpret-value">窗口覆盖情况</div>
                        <div class="interpret-text">{coverage_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                robustness_note_col3.markdown(
                    f"""
                    <div class="interpret-card">
                        <div class="interpret-label">Current Reading</div>
                        <div class="interpret-value">当前结论</div>
                        <div class="interpret-text">{conclusion_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    experiment_export_df = pd.DataFrame()
    with experiment_detail_tab.container(border=True, key="experiment_panel"):
        st.markdown('<div class="dashboard-kicker">Experiment Research</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">参数敏感性 / 策略实验</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-desc">用少量受控参数组合比较结果，观察结论是否会随策略、模型、成本和窗口设定明显变化。</div>', unsafe_allow_html=True)

        if experiment_summary_df.empty:
            st.warning(
                experiment_meta.get(
                    "message",
                    "当前实验层尚未生成。切到“稳健性 / 实验”后会按需构建，避免首屏默认重算这一层。",
                )
            )
        else:
            if experiment_meta.get("truncated"):
                st.info(experiment_meta.get("message", "当前实验组合已被截断。"))

            st.caption(
                f"当前共执行 {experiment_meta.get('executed_count', len(experiment_summary_df))} 个实验组合。"
                " 每个实验都基于同一份当前样本，复用现有验证、成本回测和稳健性逻辑。"
            )

            experiment_display_df = experiment_summary_df.copy()
            for column in [
                "成本后策略累计收益",
                "成本后超额收益",
                "成本后最大回撤",
                "胜率",
                "平均窗口成本后超额收益",
            ]:
                experiment_display_df[column] = experiment_display_df[column].apply(
                    lambda value: f"{value:.2%}" if pd.notna(value) else "不适用"
                )
            experiment_display_df["稳健性正超额窗口数"] = experiment_display_df["稳健性正超额窗口数"].apply(
                lambda value: int(value) if pd.notna(value) else "不适用"
            )
            experiment_export_df = experiment_display_df.copy()

            st.subheader("实验结果摘要")
            st.dataframe(experiment_display_df, use_container_width=True, height=320)

            experiment_chart_df = experiment_summary_df.copy()
            experiment_chart_df["实验标签"] = experiment_chart_df.apply(
                lambda row: (
                    f"{row['实验编号']} · {row['策略模式']} · "
                    f"{get_model_short_name(row['主模型'])} · {row['成本设定']} · {int(row['窗口数'])}窗"
                ),
                axis=1,
            )
            experiment_chart_df["超额收益标签"] = experiment_chart_df["成本后超额收益"].apply(
                lambda value: f"{value:.2%}"
            )
            experiment_chart_df = safe_metric_sorted_df(
                experiment_chart_df,
                "成本后超额收益",
                ascending=True,
            )

            if experiment_chart_df.empty:
                st.info("当前样本不足，暂不生成实验超额收益图。")
            else:
                st.markdown(
                    '<div class="dashboard-panel-desc">按当前实验组合比较成本后超额收益，条形越靠右代表相对基准越占优。</div>',
                    unsafe_allow_html=True,
                )
                experiment_chart = px.bar(
                    experiment_chart_df,
                    x="成本后超额收益",
                    y="实验标签",
                    color="成本设定",
                    orientation="h",
                    text="超额收益标签",
                    hover_data={
                        "实验编号": True,
                        "策略模式": True,
                        "主模型": True,
                        "成本设定": True,
                        "窗口数": True,
                        "成本后策略累计收益": ":.2%",
                        "成本后超额收益": ":.2%",
                        "成本后最大回撤": ":.2%",
                        "胜率": ":.2%",
                        "实验标签": False,
                        "超额收益标签": False,
                    },
                    color_discrete_map={
                        "低成本": "#A8B8CC",
                        "中成本": "#2563EB",
                        "高成本": "#1E293B",
                    },
                )
                experiment_chart.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    marker_line_color="#ffffff",
                    marker_line_width=1.2,
                    opacity=0.92,
                )
                experiment_chart.update_layout(
                    template="plotly_white",
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    margin=dict(l=18, r=24, t=12, b=16),
                    font=dict(color="#243b53"),
                    height=max(420, 110 + len(experiment_chart_df) * 44),
                    bargap=0.22,
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1.0,
                        title_text="",
                        bgcolor="rgba(255,255,255,0.0)",
                    ),
                    xaxis_title="成本后超额收益",
                    yaxis_title="",
                )
                experiment_chart.update_xaxes(
                    tickformat=".0%",
                    gridcolor="#e9eff5",
                    zeroline=True,
                    zerolinecolor="#94a3b8",
                    zerolinewidth=1.2,
                    linecolor="#d9e2ec",
                )
                experiment_chart.update_yaxes(
                    showgrid=False,
                    automargin=True,
                    linecolor="#d9e2ec",
                )
                st.plotly_chart(experiment_chart, use_container_width=True)

            valid_experiment_excess_df = get_valid_metric_df(experiment_summary_df, ["成本后超额收益"])
            best_experiment_row = safe_metric_row(experiment_summary_df, "成本后超额收益", "max")
            worst_experiment_row = safe_metric_row(experiment_summary_df, "成本后超额收益", "min")
            positive_experiment_count = int((valid_experiment_excess_df["成本后超额收益"] > 0).sum()) if not valid_experiment_excess_df.empty else 0
            negative_experiment_count = int((valid_experiment_excess_df["成本后超额收益"] < 0).sum()) if not valid_experiment_excess_df.empty else 0

            sensitivity_groups = []
            for column_name in ["策略模式", "主模型", "成本设定", "窗口数"]:
                if experiment_summary_df[column_name].nunique() > 1:
                    grouped_mean = experiment_summary_df.groupby(column_name)["成本后超额收益"].mean().dropna()
                    if not grouped_mean.empty:
                        sensitivity_groups.append(
                            {
                                "dimension": column_name,
                                "spread": grouped_mean.max() - grouped_mean.min(),
                            }
                        )

            if sensitivity_groups:
                most_sensitive_dimension = max(sensitivity_groups, key=lambda item: item["spread"])
                if most_sensitive_dimension["spread"] >= 0.05:
                    sensitivity_text = (
                        f"当前最敏感的参数维度是“{most_sensitive_dimension['dimension']}”，"
                        f" 平均成本后超额收益的组间差距达到 {most_sensitive_dimension['spread']:.2%}，"
                        " 说明结论会随这个设定明显变化。"
                    )
                elif most_sensitive_dimension["spread"] >= 0.02:
                    sensitivity_text = (
                        f"当前最敏感的参数维度是“{most_sensitive_dimension['dimension']}”，"
                        f" 平均成本后超额收益的组间差距约为 {most_sensitive_dimension['spread']:.2%}，"
                        " 说明结果存在一定参数敏感性。"
                    )
                else:
                    sensitivity_text = (
                        f"当前不同参数维度之间的平均成本后超额收益差距都比较小，"
                        f" 最大组间差距只有 {most_sensitive_dimension['spread']:.2%}，"
                        " 说明结果暂时没有表现出很强的参数敏感性。"
                    )
            else:
                sensitivity_text = "当前只选择了单一设定，实验更像是单点复核，还没有形成真正的参数敏感性比较。"

            if best_experiment_row is None:
                best_text = "当前样本不足，暂不生成实验优劣排序；请扩大样本区间后再比较。"
            else:
                best_text = (
                    f"当前最优实验是 {best_experiment_row['实验编号']}："
                    f"{best_experiment_row['策略模式']} + {best_experiment_row['主模型']} + {best_experiment_row['成本设定']}，"
                    f" 成本后超额收益为 {best_experiment_row['成本后超额收益']:.2%}。"
                )
            if valid_experiment_excess_df.empty:
                conclusion_text = "当前无有效实验超额收益结果，暂时无法判断哪些实验真正占优。"
            elif positive_experiment_count == len(valid_experiment_excess_df):
                conclusion_text = (
                    f"全部 {len(valid_experiment_excess_df)} 个有效实验的成本后超额收益都为正，"
                    " 说明当前结论对这些受控参数变化相对稳一些。"
                )
            elif positive_experiment_count == 0:
                conclusion_text = (
                    f"当前 {len(valid_experiment_excess_df)} 个有效实验都没有得到正的成本后超额收益，"
                    " 说明结论在这些参数设定下并不占优。"
                )
            else:
                conclusion_text = (
                    f"{positive_experiment_count} 个实验跑赢基准，{negative_experiment_count} 个实验跑输基准；"
                    f" 最弱的是 {worst_experiment_row['实验编号']}（{worst_experiment_row['成本后超额收益']:.2%}）。"
                    " 说明当前结论对参数变化比较敏感，不能只看单一设定。"
                )

            st.subheader("实验解读")
            experiment_note_col1, experiment_note_col2, experiment_note_col3 = st.columns(3, gap="medium")
            experiment_note_col1.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">Best Setting</div>
                    <div class="interpret-value">最优组合</div>
                    <div class="interpret-text">{best_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            experiment_note_col2.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">Sensitivity</div>
                    <div class="interpret-value">参数敏感性</div>
                    <div class="interpret-text">{sensitivity_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            experiment_note_col3.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">Current Reading</div>
                    <div class="interpret-value">当前结论</div>
                    <div class="interpret-text">{conclusion_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with signal_stats_subtab.container(border=True, key="signal_stats_panel"):
        st.markdown('<div class="dashboard-kicker">Signal Research</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">交易 / 信号统计</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-desc">从信号行为角度解释策略表现，例如多空分布、空仓比例、切换频率，以及平均连续持仓期。</div>', unsafe_allow_html=True)

        signal_stats_df = pd.DataFrame(
            [
                {
                    "策略": "Long/Flat",
                    "做多次数": long_flat_metrics["做多次数"],
                    "做空次数": long_flat_metrics["做空次数"],
                    "空仓次数": long_flat_metrics["空仓次数"],
                    "做多占比": f'{long_flat_metrics["做多占比"]:.2%}',
                    "做空占比": f'{long_flat_metrics["做空占比"]:.2%}',
                    "空仓占比": f'{long_flat_metrics["空仓占比"]:.2%}',
                    "信号切换次数": long_flat_metrics["信号切换次数"],
                    "平均连续持仓期": f'{long_flat_metrics["平均连续持仓期"]:.2f}',
                },
                {
                    "策略": "Long/Short",
                    "做多次数": long_short_metrics["做多次数"],
                    "做空次数": long_short_metrics["做空次数"],
                    "空仓次数": long_short_metrics["空仓次数"],
                    "做多占比": f'{long_short_metrics["做多占比"]:.2%}',
                    "做空占比": f'{long_short_metrics["做空占比"]:.2%}',
                    "空仓占比": f'{long_short_metrics["空仓占比"]:.2%}',
                    "信号切换次数": long_short_metrics["信号切换次数"],
                    "平均连续持仓期": f'{long_short_metrics["平均连续持仓期"]:.2f}',
                },
            ]
        )

        st.subheader("信号行为对比")
        st.table(signal_stats_df.set_index("策略"))

        if (
            long_flat_metrics["做多次数"] == long_short_metrics["做多次数"]
            and long_flat_metrics["空仓次数"] == 0
            and long_short_metrics["做空次数"] == 0
        ):
            signal_conclusion_text = "当前样本里两种策略几乎都只保留做多信号，行为差异很小，所以收益表现通常也会比较接近。"
        elif long_flat_metrics["空仓次数"] == long_short_metrics["做空次数"] and long_flat_metrics["空仓次数"] > 0:
            signal_conclusion_text = (
                f"当前样本里模型给出了 {long_flat_metrics['空仓次数']} 次下跌预测："
                "Long/Flat 会空仓，Long/Short 会做空，所以两种策略的行为已经明显分化。"
            )
        else:
            signal_conclusion_text = "当前样本里两种策略的信号分布并不完全相同，因此它们的收益和回撤表现也更容易出现差异。"

        st.caption(f"结论：{signal_conclusion_text}")

        if long_flat_metrics["空仓占比"] > 0:
            long_flat_text = (
                f"Long/Flat 有 {long_flat_metrics['空仓次数']} 次空仓，占比 "
                f"{long_flat_metrics['空仓占比']:.2%}，这会让它在部分阶段更保守。"
            )
        else:
            long_flat_text = "Long/Flat 当前没有出现空仓，这在这组样本里比较少见。"

        if long_short_metrics["做空次数"] > 0:
            long_short_text = (
                f"Long/Short 有 {long_short_metrics['做空次数']} 次做空信号，占比 "
                f"{long_short_metrics['做空占比']:.2%}，说明它会更积极地参与下跌阶段。"
            )
        else:
            long_short_text = "Long/Short 当前没有触发做空信号，说明模型在这组样本里几乎一直偏多。"

        if long_short_metrics["信号切换次数"] > long_flat_metrics["信号切换次数"]:
            switch_text = (
                f"Long/Short 的信号切换次数更多（{long_short_metrics['信号切换次数']} 次 vs "
                f"{long_flat_metrics['信号切换次数']} 次），通常意味着它对市场方向变化更敏感。"
            )
        elif long_short_metrics["信号切换次数"] < long_flat_metrics["信号切换次数"]:
            switch_text = (
                f"Long/Flat 的信号切换次数更多（{long_flat_metrics['信号切换次数']} 次 vs "
                f"{long_short_metrics['信号切换次数']} 次），说明它在做多和空仓之间切换得更频繁。"
            )
        else:
            switch_text = (
                f"两种策略的信号切换次数相同（{long_short_metrics['信号切换次数']} 次），"
                " 说明它们在节奏变化上的频率接近。"
            )

        holding_text = (
            f"平均连续持仓期可以帮助理解策略是否偏短线。当前 Long/Flat 为 "
            f"{long_flat_metrics['平均连续持仓期']:.2f} 期，Long/Short 为 "
            f"{long_short_metrics['平均连续持仓期']:.2f} 期。"
        )

        stats_note_col1, stats_note_col2 = st.columns(2, gap="medium")
        stats_note_col3, stats_note_col4 = st.columns(2, gap="medium")

        stats_note_col1.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">Long/Flat</div>
                <div class="interpret-value">Long/Flat 行为特征</div>
                <div class="interpret-text">{long_flat_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        stats_note_col2.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">Long/Short</div>
                <div class="interpret-value">Long/Short 行为特征</div>
                <div class="interpret-text">{long_short_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        stats_note_col3.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">Signal Switching</div>
                <div class="interpret-value">切换频率</div>
                <div class="interpret-text">{switch_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        stats_note_col4.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">Holding Duration</div>
                <div class="interpret-value">持仓持续性</div>
                <div class="interpret-text">{holding_text}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

    with feature_tab.container(border=True, key="feature_research_panel"):
        st.markdown('<div class="dashboard-kicker">Feature Research</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">特征 / 因子研究</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dashboard-panel-desc">围绕当前主模型和主策略，比较不同特征组配置下的分类结果、成本后策略表现和稳健性摘要，观察哪些特征组更有研究价值。</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"当前主模型为 {primary_model_name}，主策略为 {primary_strategy_label}。"
            f" 当前启用特征组：{format_selection_summary(selected_feature_groups)}。"
        )

        if feature_research_summary_df.empty:
            st.info("当前选中的特征组还不足以形成可比较的特征研究结果，请检查样本量或至少保留一个可用特征组。")
        else:
            feature_display_df = feature_research_summary_df[
                [
                    "配置名称",
                    "使用的特征组",
                    "Accuracy",
                    "F1",
                    "成本后策略累计收益",
                    "成本后超额收益",
                    "成本后最大回撤",
                    "胜率",
                    "正超额窗口数",
                    "平均超额收益",
                ]
            ].rename(
                columns={
                    "Accuracy": "准确率",
                    "F1": "F1",
                }
            ).copy()

            for column in [
                "准确率",
                "F1",
                "成本后策略累计收益",
                "成本后超额收益",
                "成本后最大回撤",
                "胜率",
                "平均超额收益",
            ]:
                feature_display_df[column] = feature_display_df[column].map(
                    lambda value: "-" if pd.isna(value) else f"{value:.2%}"
                )
            feature_display_df["正超额窗口数"] = feature_display_df["正超额窗口数"].map(
                lambda value: "-" if pd.isna(value) else int(value)
            )

            best_feature_return_row = safe_metric_row(
                feature_research_summary_df, "成本后超额收益", "max"
            )
            best_feature_f1_row = safe_metric_row(
                feature_research_summary_df, "F1", "max"
            )

            feature_return_rank_df = safe_metric_sorted_df(
                feature_research_summary_df,
                "成本后超额收益",
                ascending=False,
            ).reset_index(drop=True)
            feature_f1_rank_df = safe_metric_sorted_df(
                feature_research_summary_df,
                "F1",
                ascending=False,
            ).reset_index(drop=True)

            feature_excess_spread = safe_metric_spread(
                feature_research_summary_df, "成本后超额收益"
            )
            feature_f1_spread = safe_metric_spread(feature_research_summary_df, "F1")
            feature_accuracy_spread = safe_metric_spread(
                feature_research_summary_df, "Accuracy"
            )
            feature_return_gap = (
                feature_return_rank_df.loc[0, "成本后超额收益"]
                - feature_return_rank_df.loc[1, "成本后超额收益"]
                if len(feature_return_rank_df) > 1
                else 0.0
            )
            feature_f1_gap = (
                feature_f1_rank_df.loc[0, "F1"] - feature_f1_rank_df.loc[1, "F1"]
                if len(feature_f1_rank_df) > 1
                else 0.0
            )

            feature_result_spread_is_tight = feature_excess_spread < 0.005
            feature_metric_spread_is_tight = (
                feature_f1_spread < 0.01 and feature_accuracy_spread < 0.01
            )
            feature_overall_difference_is_weak = (
                feature_result_spread_is_tight and feature_metric_spread_is_tight
            )
            feature_return_lead_is_marginal = feature_return_gap < 0.005
            feature_f1_lead_is_marginal = feature_f1_gap < 0.01

            robustness_feature_available = feature_research_summary_df["正超额窗口数"].notna().any()
            if robustness_feature_available:
                feature_robustness_sort_df = feature_research_summary_df.copy()
                feature_robustness_sort_df["正超额窗口数"] = feature_robustness_sort_df["正超额窗口数"].fillna(-1)
                feature_robustness_sort_df["平均超额收益"] = feature_robustness_sort_df["平均超额收益"].fillna(-999.0)
                best_feature_robustness_row = feature_robustness_sort_df.sort_values(
                    ["正超额窗口数", "平均超额收益"],
                    ascending=[False, False],
                ).iloc[0]
                feature_positive_window_spread = (
                    feature_robustness_sort_df["正超额窗口数"].max()
                    - feature_robustness_sort_df["正超额窗口数"].min()
                )
                feature_robustness_spread = (
                    feature_robustness_sort_df["平均超额收益"].max()
                    - feature_robustness_sort_df["平均超额收益"].min()
                )
                feature_robustness_difference_is_weak = (
                    feature_positive_window_spread == 0 and feature_robustness_spread < 0.005
                )
            else:
                best_feature_robustness_row = None
                feature_positive_window_spread = np.nan
                feature_robustness_spread = np.nan
                feature_robustness_difference_is_weak = True

            if best_feature_return_row is None:
                feature_return_metric_delta = "当前该指标无可比较值"
            elif feature_return_lead_is_marginal:
                feature_return_metric_delta = (
                    f'{best_feature_return_row["成本后超额收益"]:.2%} · 当前样本下略占优'
                )
            elif best_feature_return_row["成本后超额收益"] <= 0:
                feature_return_metric_delta = (
                    f'{best_feature_return_row["成本后超额收益"]:.2%} · 仍未明显跑赢'
                )
            else:
                feature_return_metric_delta = f'{best_feature_return_row["成本后超额收益"]:.2%}'

            if best_feature_f1_row is None:
                feature_f1_metric_delta = "当前该指标无可比较值"
            elif feature_f1_lead_is_marginal:
                feature_f1_metric_delta = f'{best_feature_f1_row["F1"]:.2%} · 差异较小'
            else:
                feature_f1_metric_delta = f'{best_feature_f1_row["F1"]:.2%}'

            feature_metric_col1, feature_metric_col2, feature_metric_col3 = st.columns(3, gap="medium")
            feature_metric_col1.metric(
                "当前相对更优的超额收益配置",
                best_feature_return_row["配置名称"] if best_feature_return_row is not None else "样本不足",
                feature_return_metric_delta,
            )
            feature_metric_col2.metric(
                "当前相对更优的 F1 配置",
                best_feature_f1_row["配置名称"] if best_feature_f1_row is not None else "样本不足",
                feature_f1_metric_delta,
            )
            if best_feature_robustness_row is not None:
                if feature_robustness_difference_is_weak:
                    feature_robustness_delta = (
                        f'{int(best_feature_robustness_row["正超额窗口数"])} 个正超额窗口 · 差异较小'
                    )
                else:
                    feature_robustness_delta = (
                        f'{int(best_feature_robustness_row["正超额窗口数"])} 个正超额窗口'
                    )
                feature_metric_col3.metric(
                    "当前相对更稳配置",
                    best_feature_robustness_row["配置名称"],
                    feature_robustness_delta,
                )
            else:
                feature_metric_col3.metric(
                    "当前相对更稳配置",
                    "样本不足",
                    "暂无稳健性比较",
                )

            st.subheader("特征组对比摘要")
            st.dataframe(feature_display_df, use_container_width=True, height=260)

            feature_chart_df = safe_metric_sorted_df(
                feature_research_summary_df.copy(),
                "成本后超额收益",
                ascending=True,
            )
            if feature_chart_df.empty:
                st.info("当前该指标无可比较值，暂不生成特征超额收益图。")
            else:
                feature_chart_df["超额收益标签"] = feature_chart_df["成本后超额收益"].apply(
                    lambda value: f"{value:.2%}"
                )
                feature_chart = px.bar(
                    feature_chart_df,
                    x="成本后超额收益",
                    y="配置名称",
                    orientation="h",
                    text="超额收益标签",
                    color="配置名称",
                    title="不同特征配置下的成本后超额收益",
                    color_discrete_sequence=["#1D4ED8", "#3E7CB1", "#60A5FA", "#8DA2BF"],
                )
                feature_chart.update_traces(
                    textposition="outside",
                    marker_line_color="#ffffff",
                    marker_line_width=1.2,
                    hovertemplate=(
                        "配置: %{y}<br>"
                        "成本后超额收益: %{x:.2%}<br>"
                        "<extra></extra>"
                    ),
                )
                feature_chart.update_layout(
                    template="plotly_white",
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    margin=dict(l=20, r=24, t=56, b=20),
                    title_font=dict(size=18, color="#102a43"),
                    font=dict(color="#243b53"),
                    showlegend=False,
                    height=max(360, 110 + len(feature_chart_df) * 58),
                )
                feature_chart.update_xaxes(
                    showgrid=True,
                    gridcolor="#e9eff5",
                    zeroline=True,
                    zerolinecolor="#bcccdc",
                    tickformat=".0%",
                    title_text="成本后超额收益",
                )
                feature_chart.update_yaxes(
                    showgrid=False,
                    linecolor="#d9e2ec",
                    title_text="配置名称",
                )
                st.plotly_chart(feature_chart, use_container_width=True)

                if feature_overall_difference_is_weak:
                    st.caption(
                        "当前各特征配置的模型指标和成本后结果都非常接近，图表主要反映的是轻微排序差异，暂时还看不出明显的特征组分化。"
                    )
                elif feature_result_spread_is_tight:
                    st.caption(
                        "当前各特征配置在成本后超额收益上的分化较小，图表更适合用来做相对比较，不宜据此下过强结论。"
                    )

            if best_feature_return_row is None or best_feature_f1_row is None:
                feature_overall_text = "当前样本不足，暂时还无法稳定比较各特征配置之间的高低差异。"
            elif feature_overall_difference_is_weak:
                feature_overall_text = (
                    "当前几组特征配置的分类指标和成本后结果都非常接近。"
                    " 在这个样本下，暂时还没有足够强的证据表明某一组特征明显优于其他配置。"
                )
            elif best_feature_return_row["配置名称"] == best_feature_f1_row["配置名称"]:
                feature_overall_text = (
                    f"{best_feature_return_row['配置名称']} 同时在 F1 和成本后超额收益上相对领先，"
                    "说明这组特征在当前样本里兼顾了分类表现和策略结果，但领先幅度仍需要结合差异大小一起看。"
                )
            else:
                feature_overall_text = (
                    f"{best_feature_f1_row['配置名称']} 的分类表现相对更好，但 {best_feature_return_row['配置名称']} 的成本后超额收益略高，"
                    "说明特征组带来的模型分数改善不一定会同步转化成更强的策略结果。"
                )

            if best_feature_return_row is None:
                feature_return_text = "当前该指标无可比较值，暂时还不能判断哪组特征配置在策略层更占优。"
            elif feature_result_spread_is_tight:
                feature_return_text = (
                    f"当前几组配置在成本后超额收益上的差距只有 {feature_excess_spread:.2%} 左右，"
                    f"{best_feature_return_row['配置名称']} 只是当前比较中相对更优，证据还不够强。"
                )
            elif best_feature_return_row["成本后超额收益"] > 0:
                feature_return_text = (
                    f"{best_feature_return_row['配置名称']} 当前拿到了相对更高的成本后超额收益"
                    f"（{best_feature_return_row['成本后超额收益']:.2%}），"
                    "说明这组特征在当前样本下更有可能把预测优势传导到策略层。"
                )
            else:
                feature_return_text = (
                    f"{best_feature_return_row['配置名称']} 虽然在当前比较中相对更优，但成本后超额收益仍只有 "
                    f"{best_feature_return_row['成本后超额收益']:.2%}，"
                    "说明在计入交易摩擦后，特征层的相对优势仍然有限。"
                )

            if best_feature_robustness_row is None:
                feature_robustness_text = "当前样本不足以稳定比较各特征配置的多窗口稳健性，所以稳健性结论仍然有限。"
            elif feature_robustness_difference_is_weak:
                feature_robustness_text = (
                    "当前各特征配置在正超额窗口数和平均超额收益上的差异都不大，"
                    "说明多窗口稳健性证据暂时也没有明显拉开。"
                )
            elif int(best_feature_robustness_row["正超额窗口数"]) == 0:
                feature_robustness_text = (
                    f"{best_feature_robustness_row['配置名称']} 虽然在稳健性排序里相对靠前，"
                    "但仍然没有形成正超额窗口，说明当前证据还偏弱。"
                )
            else:
                feature_robustness_text = (
                    f"{best_feature_robustness_row['配置名称']} 当前拿到了 "
                    f"{int(best_feature_robustness_row['正超额窗口数'])} 个正超额窗口，平均超额收益 "
                    f"{best_feature_robustness_row['平均超额收益']:.2%}，"
                    "说明这组特征在多窗口上相对更稳一些。"
                )

            st.subheader("特征研究解读")
            feature_note_col1, feature_note_col2, feature_note_col3 = st.columns(3, gap="medium")
            feature_note_col1.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">Overall Reading</div>
                    <div class="interpret-value">综合表现</div>
                    <div class="interpret-text">{feature_overall_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            feature_note_col2.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">After Costs</div>
                    <div class="interpret-value">策略结果</div>
                    <div class="interpret-text">{feature_return_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            feature_note_col3.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">Robustness</div>
                    <div class="interpret-value">稳健性</div>
                    <div class="interpret-text">{feature_robustness_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with cross_sectional_tab:
        render_workspace_group_header(
            "section-cross-sectional-research",
            "Cross-Sectional Research",
            "横截面研究",
            "这一层专门比较多只股票在同一模型、策略和成本设定下的差异，用来判断当前结论更偏个股还是更可泛化。",
        )
        if active_scope_mode == "多股票研究":
            st.caption(
                f"上方核心分析仍围绕主展示股票 {active_ticker} 展开；这里则统一比较 {len(active_ticker_list)} 只股票的横截面结果。"
            )
        else:
            st.caption("当前仍是单股票研究模式。这里的横截面模块会保留位置，但只有在多股票研究模式下才会形成真正的横截面对比结果。")

    cross_sectional_export_df = pd.DataFrame()
    with cross_sectional_tab.container(border=True, key="cross_sectional_panel"):
        st.markdown('<div class="dashboard-kicker">Cross-Sectional Research</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">多股票 / 横截面研究</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dashboard-panel-desc">这一层更偏向股票池分布与广度阅读：在当前主模型、主策略和成本设定下，观察结果是 broadly 分布，还是主要集中在少数股票上。</div>',
            unsafe_allow_html=True,
        )

        if active_scope_mode != "多股票研究":
            st.info("当前处于单股票研究模式。切换到“多股票研究”并输入多只股票后，这里会显示横截面对比结果。")
        elif len(active_ticker_list) < 2:
            st.info("当前多股票模式下的有效股票数不足 2 只，横截面比较还不够充分。")
        elif cross_sectional_summary_df.empty:
            st.warning(cross_sectional_meta["message"])
        else:
            if cross_sectional_meta["message"]:
                st.info(cross_sectional_meta["message"])
            if cross_sectional_meta["skipped_messages"]:
                st.caption(
                    "未纳入比较的股票："
                    + "；".join(cross_sectional_meta["skipped_messages"][:4])
                    + ("；..." if len(cross_sectional_meta["skipped_messages"]) > 4 else "")
                )

            st.caption(
                f"当前横截面研究统一基于 {primary_model_name}、{primary_strategy_label}、"
                f" 交易成本 {st.session_state['research_trade_cost_pct']:.2f}%、"
                f" 滑点 {st.session_state['research_slippage_pct']:.2f}% 和 {robustness_window_count} 个稳健性窗口。"
            )

            cross_sectional_prepared = multi_stock_research_prepared.get(
                "cross_sectional_prepared"
            ) or run_multi_stock_research_service(
                build_multi_stock_research_request(
                    {
                        "summary_df": cross_sectional_summary_df,
                        "meta": cross_sectional_meta,
                        "ticker_list": active_ticker_list,
                    }
                )
            )["raw_result"].get("cross_sectional_prepared", {})
            valid_cross_excess_df = cross_sectional_prepared["valid_excess_df"]
            cross_sectional_result_count = cross_sectional_prepared["result_count"]
            cross_sectional_working_count = cross_sectional_prepared["working_count"]
            cross_sectional_skipped_count = cross_sectional_prepared["skipped_count"]
            positive_cross_stock_count = cross_sectional_prepared["positive_count"]
            mean_cross_stock_excess = cross_sectional_prepared["mean_excess"]
            best_cross_stock_row = cross_sectional_prepared["best_row"]
            worst_cross_stock_row = cross_sectional_prepared["worst_row"]
            sorted_cross_excess_df = cross_sectional_prepared["sorted_excess_df"]
            second_cross_stock_row = cross_sectional_prepared["second_row"]
            cross_leader_gap = cross_sectional_prepared["leader_gap"]

            st.caption("先看股票池覆盖情况，再看当前结果广度与头尾分布。")
            cross_metric_col1, cross_metric_col2, cross_metric_col3, cross_metric_col4 = st.columns(4, gap="medium")
            cross_metric_col5, cross_metric_col6, cross_metric_col7 = st.columns(3, gap="medium")
            cross_metric_col1.metric(
                "纳入研究股票数",
                cross_sectional_working_count,
                (
                    f"股票池共 {cross_sectional_meta.get('requested_count', cross_sectional_working_count)} 只"
                    if cross_sectional_meta.get("requested_count", cross_sectional_working_count)
                    != cross_sectional_working_count
                    else "当前批量研究纳入范围"
                ),
            )
            cross_metric_col2.metric(
                "有效结果股票数",
                cross_sectional_result_count,
                (
                    f"跳过 {cross_sectional_skipped_count} 只"
                    if cross_sectional_skipped_count > 0
                    else "当前全部形成有效结果"
                ),
            )
            cross_metric_col3.metric(
                "被跳过 / 无结果股票",
                cross_sectional_skipped_count,
                (
                    f"无数据 {cross_sectional_meta.get('no_data_count', 0)} / 样本不足 {cross_sectional_meta.get('insufficient_sample_count', 0)} / 无输出 {cross_sectional_meta.get('invalid_output_count', 0)}"
                    if cross_sectional_skipped_count > 0
                    else "当前没有被跳过的股票"
                ),
            )
            cross_metric_col4.metric(
                "正超额股票数",
                (
                    f"{positive_cross_stock_count} / {len(valid_cross_excess_df)}"
                    if not valid_cross_excess_df.empty
                    else "当前该指标无可比较值"
                ),
            )
            cross_metric_col5.metric(
                "平均成本后超额收益",
                format_metric_value_or_fallback(
                    mean_cross_stock_excess,
                    "percent",
                    "当前该指标无可比较值",
                ),
            )
            cross_metric_col6.metric(
                "当前相对领先股票",
                best_cross_stock_row["股票代码"] if best_cross_stock_row is not None else "样本不足",
                (
                    f'{best_cross_stock_row["成本后超额收益"]:.2%}'
                    if best_cross_stock_row is not None
                    else "当前该指标无可比较值"
                ),
            )
            cross_metric_col7.metric(
                "当前相对落后股票",
                worst_cross_stock_row["股票代码"] if worst_cross_stock_row is not None else "样本不足",
                (
                    f'{worst_cross_stock_row["成本后超额收益"]:.2%}'
                    if worst_cross_stock_row is not None
                    else "当前该指标无可比较值"
                ),
            )
            st.caption(
                f"上方核心分析仍以主展示股票 {active_ticker} 为主；这里则统一比较当前股票池中"
                f" 已纳入研究的 {cross_sectional_working_count} 只股票，并重点展示其中 {cross_sectional_result_count} 只形成有效结果的横截面表现。"
            )

            cross_sectional_display_df = (
                cross_sectional_summary_df.sort_values(
                    "成本后超额收益",
                    ascending=False,
                    na_position="last",
                )
                .reset_index(drop=True)
                .copy()
            )
            for column in [
                "Accuracy",
                "F1",
                "成本后策略累计收益",
                "成本后超额收益",
                "成本后最大回撤",
                "胜率",
                "平均超额收益",
            ]:
                cross_sectional_display_df[column] = cross_sectional_display_df[column].map(
                    lambda value: "-" if pd.isna(value) else f"{value:.2%}"
                )
            cross_sectional_display_df["正超额窗口数"] = cross_sectional_display_df["正超额窗口数"].map(
                lambda value: "-" if pd.isna(value) else int(value)
            )
            cross_sectional_export_df = cross_sectional_display_df.copy()
            cross_sectional_table_df = cross_sectional_display_df[
                [
                    "股票代码",
                    "成本后超额收益",
                    "成本后策略累计收益",
                    "胜率",
                    "成本后最大回撤",
                    "Accuracy",
                    "F1",
                    "正超额窗口数",
                    "平均超额收益",
                ]
            ].copy()

            cross_table_col, cross_chart_col = st.columns([1.02, 1.2], gap="medium")

            with cross_table_col:
                st.subheader("股票池摘要表")
                st.caption("表格按成本后超额收益排序；前几列优先保留批量研究最常用的扫描字段，便于快速看股票池分布。")
                st.dataframe(
                    cross_sectional_table_df,
                    use_container_width=True,
                    height=min(max(260, 110 + len(cross_sectional_table_df) * 35), 520),
                    hide_index=True,
                    column_config={
                        "股票代码": st.column_config.TextColumn("股票代码", width="small"),
                        "成本后超额收益": st.column_config.TextColumn("成本后超额收益", width="medium"),
                        "成本后策略累计收益": st.column_config.TextColumn("成本后策略累计收益", width="medium"),
                        "胜率": st.column_config.TextColumn("胜率", width="small"),
                        "成本后最大回撤": st.column_config.TextColumn("成本后最大回撤", width="medium"),
                        "Accuracy": st.column_config.TextColumn("Accuracy", width="small"),
                        "F1": st.column_config.TextColumn("F1", width="small"),
                        "正超额窗口数": st.column_config.TextColumn("正超额窗口数", width="small"),
                        "平均超额收益": st.column_config.TextColumn("平均超额收益", width="medium"),
                    },
                )

            cross_chart_source_df = cross_sectional_prepared["chart_source_df"]
            cross_chart_df = cross_sectional_prepared["chart_df"]

            with cross_chart_col:
                st.subheader("股票池分布图")
                cross_chart_caption = "图里只突出当前最关键的比较维度：成本后超额收益。"
                if (
                    not cross_chart_source_df.empty
                    and len(cross_chart_df) < len(cross_chart_source_df)
                ):
                    cross_chart_caption += " 当前股票池较大，所以图里只保留前后梯队，表格仍保留完整结果。"
                st.caption(cross_chart_caption)
                if cross_chart_df.empty:
                    st.info("当前该指标无可比较值，暂不生成横截面对比图。")
                else:
                    cross_chart_df["超额收益标签"] = cross_chart_df["成本后超额收益"].map(lambda value: f"{value:.2%}")
                    cross_chart_df["表现方向"] = cross_chart_df["成本后超额收益"].apply(
                        lambda value: "跑赢基准" if value > 0 else "落后基准"
                    )
                    cross_chart = px.bar(
                        cross_chart_df,
                        x="成本后超额收益",
                        y="股票代码",
                        orientation="h",
                        text="超额收益标签",
                        color="表现方向",
                        color_discrete_map={
                            "跑赢基准": "#1D4ED8",
                            "落后基准": "#8DA2BF",
                        },
                    )
                    cross_chart.update_traces(
                        textposition="outside",
                        cliponaxis=False,
                        marker_line_color="#ffffff",
                        marker_line_width=1.2,
                        textfont_size=12,
                        hovertemplate=(
                            "股票代码: %{y}<br>"
                            "成本后超额收益: %{x:.2%}<br>"
                            "<extra></extra>"
                        ),
                    )
                    cross_chart.update_layout(
                        template="plotly_white",
                        paper_bgcolor="#ffffff",
                        plot_bgcolor="#ffffff",
                        margin=dict(l=20, r=88, t=8, b=20),
                        font=dict(color="#243b53"),
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.01,
                            xanchor="right",
                            x=1.0,
                            title_text="",
                        ),
                        height=max(360, 110 + len(cross_chart_df) * 48),
                        showlegend=cross_chart_df["表现方向"].nunique() > 1,
                    )
                    cross_axis_min = cross_chart_df["成本后超额收益"].min()
                    cross_axis_max = cross_chart_df["成本后超额收益"].max()
                    cross_axis_span = cross_axis_max - cross_axis_min
                    cross_axis_padding = max(0.01, abs(cross_axis_span) * 0.15)
                    cross_chart.update_xaxes(
                        showgrid=True,
                        gridcolor="#e9eff5",
                        zeroline=True,
                        zerolinecolor="#bcccdc",
                        tickformat=".0%",
                        title_text="成本后超额收益",
                        range=[
                            cross_axis_min - cross_axis_padding,
                            cross_axis_max + cross_axis_padding,
                        ],
                    )
                    cross_chart.update_yaxes(
                        showgrid=False,
                        linecolor="#d9e2ec",
                        title_text="股票代码",
                    )
                    st.plotly_chart(cross_chart, use_container_width=True)

            st.subheader("批量研究排序")
            st.caption("这一层更偏向优先级排序：在同一股票池里，把当前研究设定下更值得进一步跟进的股票放到前面。")

            ranking_metric_options = {
                "成本后超额收益": "成本后超额收益",
                "成本后策略累计收益": "成本后策略累计收益",
                "胜率": "胜率",
                "成本后最大回撤": "成本后最大回撤",
                "正超额窗口数": "正超额窗口数",
                "平均超额收益": "平均超额收益",
            }
            ranking_metric_value_types = {
                "成本后超额收益": "percent",
                "成本后策略累计收益": "percent",
                "胜率": "percent",
                "成本后最大回撤": "percent",
                "正超额窗口数": "integer",
                "平均超额收益": "percent",
            }
            ranking_control_col1, ranking_control_col2, ranking_control_col3 = st.columns(3, gap="medium")
            selected_ranking_metric_label = ranking_control_col1.selectbox(
                "排序指标",
                options=list(ranking_metric_options.keys()),
                index=0,
                key="cross_sectional_ranking_metric",
            )
            selected_ranking_metric = ranking_metric_options[selected_ranking_metric_label]
            ranking_sort_direction = ranking_control_col2.radio(
                "排序方向",
                options=["降序", "升序"],
                horizontal=True,
                key="cross_sectional_ranking_direction",
            )
            ranking_top_n = ranking_control_col3.selectbox(
                "显示范围",
                options=["全部", "Top 5", "Top 8", "Top 10"],
                index=["全部", "Top 5", "Top 8", "Top 10"].index(
                    "Top 8" if len(cross_sectional_summary_df) > 8 else "全部"
                ),
                key="cross_sectional_ranking_top_n",
            )
            selected_ranking_metric_type = ranking_metric_value_types[selected_ranking_metric]
            st.caption(
                f"当前按“{selected_ranking_metric_label}”做{ranking_sort_direction}排序；"
                f" 当前纳入排序的有效股票为 {cross_sectional_result_count} 只，这一层反映的是当前研究设定下的相对优先级，不是绝对结论。"
            )

            ranking_sort_ascending = ranking_sort_direction == "升序"
            ranking_prepared = run_multi_stock_research_service(
                build_multi_stock_research_request(
                    {
                        "summary_df": cross_sectional_summary_df,
                        "meta": cross_sectional_meta,
                        "ticker_list": active_ticker_list,
                        "ranking_metric": selected_ranking_metric,
                        "ranking_top_n": ranking_top_n,
                        "ranking_sort_ascending": ranking_sort_ascending,
                    }
                )
            )["raw_result"].get("ranking_prepared", {})
            ranking_full_df = ranking_prepared["ranking_full_df"]

            if ranking_full_df.empty:
                st.info("当前该指标无可比较值，暂不生成批量研究排序。")
                ranking_overall_text = "当前该指标暂无有效值，所以批量研究排序还不能形成可读的先后关系。"
                ranking_metric_text = "请扩大样本区间，或切换到当前有有效结果的排序指标后再比较。"
                ranking_conclusion_text = "这类排序只用于当前研究设定下的相对优先级；当样本很短或稳健性结果缺失时，应更谨慎解读。"
                st.subheader("候选池 / 决策支持")
                st.caption("候选池层建立在当前横截面结果和批量排序之上；当排序指标没有有效值时，这里会先给出安全降级提示。")
                st.info("当前排序指标暂无有效值，所以候选池也暂时不生成。可以先扩大样本区间，或切换到当前有可比较值的排序指标后再查看。")
            else:
                ranking_display_df_source = ranking_prepared["ranking_display_source_df"].copy()
                ranking_metric_display_column = f"当前排序值（{selected_ranking_metric_label}）"
                ranking_display_df_source[ranking_metric_display_column] = (
                    ranking_display_df_source["排序指标值"]
                )

                ranking_table_columns = [
                    "排名",
                    "股票代码",
                    ranking_metric_display_column,
                    "成本后策略累计收益",
                    "成本后超额收益",
                    "成本后最大回撤",
                    "胜率",
                    "正超额窗口数",
                    "平均超额收益",
                ]
                ranking_display_df = ranking_display_df_source[ranking_table_columns].copy()
                ranking_display_df[ranking_metric_display_column] = ranking_display_df[ranking_metric_display_column].map(
                    lambda value: format_comparison_display_value(value, selected_ranking_metric_type)
                )
                for column in [
                    "成本后策略累计收益",
                    "成本后超额收益",
                    "成本后最大回撤",
                    "胜率",
                    "平均超额收益",
                ]:
                    ranking_display_df[column] = ranking_display_df[column].map(
                        lambda value: "-" if pd.isna(value) else f"{value:.2%}"
                    )
                ranking_display_df["正超额窗口数"] = ranking_display_df["正超额窗口数"].map(
                    lambda value: "-" if pd.isna(value) else int(value)
                )

                ranking_table_col, ranking_chart_col = st.columns([1.02, 1], gap="medium")
                with ranking_table_col:
                    st.subheader("排序摘要表")
                    st.caption(f"表格已把当前排序依据“{selected_ranking_metric_label}”前置显示，便于直接核对当前排名逻辑。")
                    st.dataframe(
                        ranking_display_df,
                        use_container_width=True,
                        height=max(220, 110 + len(ranking_display_df) * 35),
                        hide_index=True,
                    )

                ranking_chart_df = ranking_prepared["ranking_chart_df"].copy()
                ranking_chart_df["排序指标标签"] = ranking_chart_df["排序指标值"].map(
                    lambda value: format_comparison_display_value(value, selected_ranking_metric_type)
                )
                if selected_ranking_metric in ["成本后超额收益", "平均超额收益"]:
                    ranking_chart_df["排序表现"] = ranking_chart_df["排序指标值"].apply(
                        lambda value: "相对更强" if value > 0 else "相对更弱"
                    )
                else:
                    ranking_chart_df["排序表现"] = "当前排序"

                with ranking_chart_col:
                    st.subheader("排序核心图")
                    ranking_chart_caption = (
                        f"这张图只围绕当前选中的排序指标“{selected_ranking_metric_label}”展开，适合快速看出前后梯队。"
                    )
                    if ranking_top_n == "全部" and len(ranking_full_df) > len(ranking_chart_df):
                        ranking_chart_caption += " 为避免图面过密，当前图只显示前 10 只；表格仍保留完整排序。"
                    st.caption(ranking_chart_caption)
                    ranking_chart = px.bar(
                        ranking_chart_df,
                        x="排序指标值",
                        y="股票代码",
                        orientation="h",
                        text="排序指标标签",
                        color="排序表现",
                        color_discrete_map={
                            "相对更强": "#1D4ED8",
                            "相对更弱": "#8DA2BF",
                            "当前排序": "#1D4ED8",
                        },
                    )
                    ranking_chart.update_traces(
                        textposition="outside",
                        cliponaxis=False,
                        marker_line_color="#ffffff",
                        marker_line_width=1.1,
                        textfont_size=12,
                        hovertemplate=(
                            "股票代码: %{y}<br>"
                            f"{selected_ranking_metric_label}: "
                            + "%{customdata[0]}<br>"
                            + "<extra></extra>"
                        ),
                        customdata=ranking_chart_df[["排序指标标签"]].to_numpy(),
                    )
                    ranking_axis_min = ranking_chart_df["排序指标值"].min()
                    ranking_axis_max = ranking_chart_df["排序指标值"].max()
                    ranking_axis_span = ranking_axis_max - ranking_axis_min
                    ranking_axis_padding = max(0.01, abs(ranking_axis_span) * 0.12)
                    ranking_chart.update_layout(
                        template="plotly_white",
                        paper_bgcolor="#ffffff",
                        plot_bgcolor="#ffffff",
                        margin=dict(l=20, r=80, t=8, b=20),
                        font=dict(color="#243b53"),
                        height=max(300, 110 + len(ranking_chart_df) * 46),
                        showlegend=ranking_chart_df["排序表现"].nunique() > 1,
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.01,
                            xanchor="right",
                            x=1.0,
                            title_text="",
                        ),
                    )
                    ranking_chart.update_xaxes(
                        showgrid=True,
                        gridcolor="#e9eff5",
                        zeroline=True,
                        zerolinecolor="#bcccdc",
                        tickformat=".0%" if selected_ranking_metric_type == "percent" else None,
                        title_text=selected_ranking_metric_label,
                        range=[ranking_axis_min - ranking_axis_padding, ranking_axis_max + ranking_axis_padding],
                    )
                    ranking_chart.update_yaxes(
                        showgrid=False,
                        linecolor="#d9e2ec",
                        title_text="股票代码",
                    )
                    st.plotly_chart(ranking_chart, use_container_width=True)
                    st.caption("提示：当前排序只反映这一次研究设定下的相对先后；股票池较小或样本较短时，应更谨慎解读排名差距。")

                ranking_leader_map = {}
                for metric_name in [
                    "成本后超额收益",
                    "成本后策略累计收益",
                    "胜率",
                    "成本后最大回撤",
                    "正超额窗口数",
                    "平均超额收益",
                ]:
                    metric_leader_row = safe_metric_row(
                        cross_sectional_summary_df,
                        metric_name,
                        "min" if metric_name == "成本后最大回撤" else "max",
                    )
                    if metric_leader_row is not None:
                        ranking_leader_map[metric_name] = metric_leader_row["股票代码"]

                ranking_leader_counts = {}
                for leader_ticker in ranking_leader_map.values():
                    ranking_leader_counts[leader_ticker] = ranking_leader_counts.get(leader_ticker, 0) + 1

                dominant_ranking_ticker = (
                    max(ranking_leader_counts, key=ranking_leader_counts.get)
                    if ranking_leader_counts
                    else None
                )
                dominant_ranking_count = (
                    ranking_leader_counts[dominant_ranking_ticker]
                    if dominant_ranking_ticker is not None
                    else 0
                )

                current_ranking_leader_row = ranking_full_df.iloc[0]
                ranking_second_value = (
                    ranking_full_df.iloc[1][selected_ranking_metric]
                    if len(ranking_full_df) > 1
                    else current_ranking_leader_row[selected_ranking_metric]
                )
                ranking_gap = (
                    current_ranking_leader_row[selected_ranking_metric] - ranking_second_value
                    if not ranking_sort_ascending
                    else ranking_second_value - current_ranking_leader_row[selected_ranking_metric]
                )
                ranking_gap_text = format_comparison_display_value(
                    abs(ranking_gap),
                    selected_ranking_metric_type,
                )
                ranking_pool_is_large = len(ranking_full_df) >= 6
                ranking_metric_spread = safe_metric_spread(
                    ranking_full_df,
                    selected_ranking_metric,
                )
                ranking_leader_is_marginal = (
                    not pd.isna(ranking_gap)
                    and (
                        (
                            selected_ranking_metric_type == "percent"
                            and abs(ranking_gap) <= 0.01
                        )
                        or (
                            not pd.isna(ranking_metric_spread)
                            and ranking_metric_spread > 0
                            and abs(ranking_gap) <= ranking_metric_spread * 0.2
                        )
                    )
                )
                ranking_positive_concentrated = (
                    ranking_pool_is_large
                    and not valid_cross_excess_df.empty
                    and 0 < positive_cross_stock_count <= max(2, int(len(valid_cross_excess_df) * 0.35))
                )

                if len(ranking_full_df) < 3:
                    ranking_overall_text = (
                        "当前纳入排序的股票还比较少，这更适合作为初步优先级排序，"
                        " 暂时不宜把它理解为稳定的批量研究结论。"
                    )
                elif ranking_positive_concentrated:
                    ranking_overall_text = (
                        f"当前正向结果主要集中在少数股票上（{positive_cross_stock_count} / {len(valid_cross_excess_df)}），"
                        " 说明这份批量排序更像是在少数相对更强的股票里做优先级筛选。"
                    )
                elif dominant_ranking_count >= 3 and dominant_ranking_ticker is not None:
                    ranking_overall_text = (
                        f"{dominant_ranking_ticker} 在多个关键指标上都更靠前，"
                        "说明它当前不只是某一项略优，而是整体研究表现更强。"
                    )
                else:
                    ranking_overall_text = (
                        "当前不同股票在不同指标上各有领先，说明排序结果仍然会受到你选用的指标影响，"
                        " 更适合拿来做研究优先级参考，而不是直接下统一结论。"
                    )

                if ranking_leader_is_marginal:
                    ranking_metric_text = (
                        f"按“{selected_ranking_metric_label}”排序时，{current_ranking_leader_row['股票代码']} 当前排在最前，"
                        f" 但与下一只股票的差距只有 {ranking_gap_text}，目前更应理解为相对略占优。"
                    )
                else:
                    ranking_metric_text = (
                        f"按“{selected_ranking_metric_label}”排序时，{current_ranking_leader_row['股票代码']} 当前排在最前，"
                        f" 与下一只股票的差距约为 {ranking_gap_text}。"
                    )

                if positive_cross_stock_count == len(valid_cross_excess_df) and not valid_cross_excess_df.empty:
                    ranking_conclusion_text = (
                        "当前纳入排序的有效股票都跑赢了基准，所以这份排名更像是在一组整体较强的候选里做优先级区分。"
                    )
                elif positive_cross_stock_count == 0:
                    ranking_conclusion_text = (
                        "当前纳入排序的股票都没有跑赢基准，所以即使有先后顺序，也更适合理解为相对比较，而不是强结论。"
                    )
                else:
                    ranking_conclusion_text = (
                        f"当前有 {positive_cross_stock_count} 只股票取得了正的成本后超额收益。"
                        " 这说明批量研究排序已经有一定参考价值，但仍应结合稳健性和主展示股票的详细分析一起判断。"
                    )

                st.subheader("批量研究排序解读")
                ranking_note_col1, ranking_note_col2, ranking_note_col3 = st.columns(3, gap="medium")
                ranking_note_col1.markdown(
                    f"""
                    <div class="interpret-card">
                        <div class="interpret-label">Batch Ranking</div>
                        <div class="interpret-value">整体排序</div>
                        <div class="interpret-text">{ranking_overall_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                ranking_note_col2.markdown(
                    f"""
                    <div class="interpret-card">
                        <div class="interpret-label">Metric Reading</div>
                        <div class="interpret-value">当前指标</div>
                        <div class="interpret-text">{ranking_metric_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                ranking_note_col3.markdown(
                    f"""
                    <div class="interpret-card">
                        <div class="interpret-label">Research Caution</div>
                        <div class="interpret-value">研究提示</div>
                        <div class="interpret-text">{ranking_conclusion_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.subheader("候选池 / 决策支持")
                st.caption("这一层把横截面结果和批量排序转成更实用的人工复核分层：候选池更偏优先跟进，观察池更偏持续跟踪，暂不考虑更偏向当前证据不足或风险偏高。")

                candidate_preset_options = list(CANDIDATE_RULE_PRESETS.keys())
                selected_candidate_preset = st.selectbox(
                    "候选规则预设",
                    options=candidate_preset_options,
                    index=candidate_preset_options.index("中性"),
                    key="candidate_rule_preset",
                )
                if st.session_state.get("candidate_rule_preset_applied") != selected_candidate_preset:
                    preset_config = CANDIDATE_RULE_PRESETS[selected_candidate_preset]
                    st.session_state["candidate_min_excess_return"] = float(preset_config["min_excess_return"])
                    st.session_state["candidate_min_win_rate"] = float(preset_config["min_win_rate"])
                    st.session_state["candidate_min_positive_windows"] = int(preset_config["min_positive_window_count"])
                    st.session_state["candidate_max_drawdown"] = float(preset_config["max_drawdown"])
                    st.session_state["candidate_max_rank_position"] = int(
                        max(1, min(len(ranking_full_df), max(2, np.ceil(len(ranking_full_df) * preset_config["rank_ratio"]))))
                    )
                    st.session_state["candidate_rule_preset_applied"] = selected_candidate_preset

                candidate_rule_col1, candidate_rule_col2, candidate_rule_col3 = st.columns(3, gap="medium")
                candidate_rule_col4, candidate_rule_col5 = st.columns(2, gap="medium")
                candidate_min_excess_return = candidate_rule_col1.slider(
                    "最低成本后超额收益阈值",
                    min_value=-0.05,
                    max_value=0.08,
                    step=0.005,
                    key="candidate_min_excess_return",
                    format="%.3f",
                )
                candidate_min_win_rate = candidate_rule_col2.slider(
                    "最低胜率阈值",
                    min_value=0.45,
                    max_value=0.70,
                    step=0.01,
                    key="candidate_min_win_rate",
                    format="%.2f",
                )
                candidate_min_positive_windows = candidate_rule_col3.number_input(
                    "最低正超额窗口数阈值",
                    min_value=0,
                    max_value=max(1, int(robustness_window_count)),
                    step=1,
                    key="candidate_min_positive_windows",
                )
                candidate_max_drawdown = candidate_rule_col4.slider(
                    "最大可接受回撤阈值",
                    min_value=-0.35,
                    max_value=-0.05,
                    step=0.01,
                    key="candidate_max_drawdown",
                    format="%.2f",
                )
                candidate_max_rank_position = candidate_rule_col5.number_input(
                    "排名位置阈值",
                    min_value=1,
                    max_value=max(1, len(ranking_full_df)),
                    step=1,
                    key="candidate_max_rank_position",
                )
                candidate_rule_config = {
                    "min_excess_return": candidate_min_excess_return,
                    "min_win_rate": candidate_min_win_rate,
                    "min_positive_window_count": candidate_min_positive_windows,
                    "max_drawdown": candidate_max_drawdown,
                    "max_rank_position": candidate_max_rank_position,
                }
                selected_candidate_preset_metadata = analysis_core.get_candidate_rule_preset_metadata(
                    selected_candidate_preset
                )
                st.caption(
                    "当前规则阈值："
                    f"成本后超额收益 ≥ {candidate_min_excess_return:.2%}；"
                    f"胜率 ≥ {candidate_min_win_rate:.2%}；"
                    f"正超额窗口数 ≥ {int(candidate_min_positive_windows)}；"
                    f"最大可接受回撤 ≥ {candidate_max_drawdown:.2%}；"
                    f"排名位置 ≤ {int(candidate_max_rank_position)}。"
                )
                st.caption(
                    f"当前预设说明：{selected_candidate_preset_metadata.get('preset_summary', '当前规则用于透明比较候选分层、人工复核门和风险闸门。')}"
                )
                deep_research_control_col1, deep_research_control_col2 = st.columns([1.2, 2.8], gap="medium")
                refresh_candidate_deep_research = deep_research_control_col1.button(
                    "刷新后验与规则研究",
                    key="refresh_candidate_deep_research",
                    use_container_width=True,
                )
                deep_research_control_col2.caption(
                    "候选池分层会直接更新；更深层的后验、规则校准、稳健性和场景分析只会在点击上面的刷新按钮后按需重建，切页和展开模块不会自动重算。"
                )
                candidate_deep_signature = build_candidate_deep_signature(
                    st.session_state.get("analysis_signature"),
                    candidate_rule_config,
                    selected_ranking_metric,
                    ranking_sort_ascending,
                    selected_candidate_preset,
                )
                candidate_stock_pool_context = "、".join(active_ticker_list) if active_ticker_list else active_ticker
                candidate_pipeline_service_result = run_candidate_pipeline_service(
                    build_candidate_pipeline_request(
                        {
                            "summary_df": cross_sectional_summary_df,
                            "ranking_full_df": ranking_full_df,
                            "rule_config": candidate_rule_config,
                            "history_runs": st.session_state["candidate_pool_history_runs"],
                            "record_history": start_analysis,
                            "timestamp_text": current_research_record["timestamp"],
                            "start_date": active_start_date,
                            "end_date": active_end_date,
                            "stock_pool_context": candidate_stock_pool_context,
                            "model_name": primary_model_name,
                            "strategy_mode": primary_strategy_label,
                            "transaction_cost_pct": st.session_state["research_trade_cost_pct"] / 100,
                            "slippage_pct": st.session_state["research_slippage_pct"] / 100,
                            "rule_preset": selected_candidate_preset,
                            "max_history_runs": MAX_CANDIDATE_HISTORY,
                        }
                    )
                )
                candidate_pipeline_prepared = candidate_pipeline_service_result[
                    "raw_result"
                ]
                st.session_state["candidate_pool_history_runs"] = candidate_pipeline_prepared[
                    "updated_history_runs"
                ]
                candidate_pool_prepared = candidate_pipeline_prepared["candidate_prepared"]
                candidate_pool_df = candidate_pool_prepared["candidate_df"]
                candidate_pool_display_df = candidate_pool_prepared["candidate_display_df"]
                candidate_summary = candidate_pool_prepared["summary"]
                candidate_interpretation = candidate_pool_prepared["interpretation"]
                candidate_rules = candidate_pool_prepared["rules"]
                candidate_history_prepared = candidate_pipeline_prepared["history_prepared"]
                candidate_history_summary_raw_df = candidate_history_prepared["summary_df"]
                candidate_history_summary_df = candidate_history_prepared["summary_display_df"]
                candidate_history_chart_df = candidate_history_prepared["chart_df"]
                candidate_history_metrics = candidate_history_prepared["metrics"]
                candidate_history_interpretation = candidate_history_prepared["interpretation"]
                candidate_change_prepared = candidate_pipeline_prepared["change_prepared"]
                candidate_change_summary_raw_df = candidate_change_prepared["summary_df"]
                candidate_change_summary_df = candidate_change_prepared["summary_display_df"]
                candidate_change_metrics = candidate_change_prepared["metrics"]
                candidate_change_interpretation = candidate_change_prepared["interpretation"]
                candidate_change_context = candidate_change_prepared["context"]
                candidate_review_prepared = candidate_pipeline_prepared["review_prepared"]
                candidate_review_summary_raw_df = candidate_review_prepared["summary_df"]
                candidate_review_summary_df = candidate_review_prepared["summary_display_df"]
                candidate_review_metrics = candidate_review_prepared["metrics"]
                candidate_review_interpretation = candidate_review_prepared["interpretation"]
                candidate_posterior_prepared = None
                cached_posterior_signature = st.session_state.get("candidate_posterior_signature")
                if (
                    cached_posterior_signature == candidate_deep_signature
                    and st.session_state.get("candidate_posterior_cache") is not None
                ):
                    candidate_posterior_prepared = st.session_state["candidate_posterior_cache"]
                elif refresh_candidate_deep_research:
                    posterior_compute_start = time.perf_counter()
                    candidate_posterior_service_result = run_posterior_validation_service(
                        build_posterior_validation_request(
                            {
                                "candidate_df": candidate_pool_df,
                                "review_summary_df": candidate_review_summary_raw_df,
                                "data_source": active_data_source,
                                "uploaded_df": active_uploaded_df,
                                "start_date": active_start_date,
                                "end_date": active_end_date,
                                "rule_preset": selected_candidate_preset,
                                "rule_config": candidate_rule_config,
                            }
                        )
                    )
                    candidate_posterior_prepared = candidate_posterior_service_result[
                        "raw_result"
                    ]["posterior_prepared"]
                    analysis_perf_metrics["candidate_posterior_seconds"] = round(
                        time.perf_counter() - posterior_compute_start, 3
                    )
                    st.session_state["candidate_posterior_cache"] = candidate_posterior_prepared
                    st.session_state["candidate_posterior_signature"] = candidate_deep_signature

                candidate_rule_layers_prepared = None
                cached_rule_layer_signature = st.session_state.get("candidate_rule_layers_signature")
                if (
                    cached_rule_layer_signature == candidate_deep_signature
                    and st.session_state.get("candidate_rule_layers_cache") is not None
                ):
                    candidate_rule_layers_prepared = st.session_state["candidate_rule_layers_cache"]
                elif refresh_candidate_deep_research:
                    rule_layer_compute_start = time.perf_counter()
                    candidate_calibration_prepared = build_candidate_rule_calibration(
                        cross_sectional_summary_df,
                        ranking_full_df,
                        active_data_source,
                        active_uploaded_df,
                        active_start_date,
                        active_end_date,
                        candidate_rule_config,
                    )
                    candidate_robustness_prepared = build_candidate_rule_robustness(
                        active_data_source,
                        active_uploaded_df,
                        active_ticker_list,
                        active_start_date,
                        active_end_date,
                        primary_model_name,
                        primary_strategy_mode,
                        primary_strategy_label,
                        trade_cost_rate,
                        slippage_rate,
                        robustness_window_count,
                        robustness_validation_mode,
                        selected_feature_columns,
                        selected_ranking_metric,
                        ranking_sort_ascending,
                        candidate_rule_config,
                    )
                    candidate_context_prepared = build_candidate_rule_context_analysis(
                        active_data_source,
                        active_uploaded_df,
                        active_ticker_list,
                        active_start_date,
                        active_end_date,
                        primary_model_name,
                        primary_strategy_mode,
                        primary_strategy_label,
                        trade_cost_rate,
                        slippage_rate,
                        robustness_window_count,
                        robustness_validation_mode,
                        selected_feature_columns,
                        selected_ranking_metric,
                        ranking_sort_ascending,
                        candidate_rule_config,
                    )
                    candidate_rule_layers_prepared = {
                        "candidate_calibration_prepared": candidate_calibration_prepared,
                        "candidate_robustness_prepared": candidate_robustness_prepared,
                        "candidate_context_prepared": candidate_context_prepared,
                    }
                    analysis_perf_metrics["candidate_rule_layers_seconds"] = round(
                        time.perf_counter() - rule_layer_compute_start, 3
                    )
                    st.session_state["candidate_rule_layers_cache"] = candidate_rule_layers_prepared
                    st.session_state["candidate_rule_layers_signature"] = candidate_deep_signature

                candidate_posterior_stale = (
                    st.session_state.get("candidate_posterior_signature") is not None
                    and st.session_state.get("candidate_posterior_signature") != candidate_deep_signature
                )
                candidate_rule_layers_stale = (
                    st.session_state.get("candidate_rule_layers_signature") is not None
                    and st.session_state.get("candidate_rule_layers_signature") != candidate_deep_signature
                )

                if candidate_posterior_prepared is None:
                    candidate_posterior_summary_df = pd.DataFrame()
                    candidate_posterior_chart_df = pd.DataFrame()
                    candidate_posterior_metrics = {
                        "posterior_stock_count": 0,
                        "selected_horizon": 10,
                        "candidate_gap": pd.NA,
                        "review_gap": pd.NA,
                        "usable_horizon_count": 0,
                    }
                    candidate_posterior_interpretation = {
                        "candidate_text": "当前还没有加载候选池后验验证。",
                        "review_text": "点击“刷新后验与规则研究”后，这里会更新人工复核层后验结果。",
                        "comparison_text": "当前深层后验结果尚未加载。",
                        "horizon_text": "当前还没有加载后验窗口对比。",
                        "summary_text": "当前后验证据尚未刷新。",
                        "boundary_text": "后验验证只用于历史研究比较，不构成投资建议。",
                    }
                else:
                    candidate_posterior_summary_df = candidate_posterior_prepared["summary_display_df"]
                    candidate_posterior_chart_df = candidate_posterior_prepared["chart_df"]
                    candidate_posterior_metrics = candidate_posterior_prepared["metrics"]
                    candidate_posterior_interpretation = candidate_posterior_prepared["interpretation"]

                if candidate_rule_layers_prepared is None:
                    candidate_calibration_summary_df = pd.DataFrame()
                    candidate_calibration_chart_df = pd.DataFrame()
                    candidate_calibration_metrics = {
                        "rule_count": 0,
                        "comparable_rule_count": 0,
                        "leading_rule": None,
                        "leading_value": pd.NA,
                        "chart_metric_label": "10日候选池平均后续收益",
                    }
                    candidate_calibration_interpretation = {
                        "overall_text": "当前规则校准结果尚未刷新。",
                        "strictness_text": "点击“刷新后验与规则研究”后，这里会比较不同透明规则变体。",
                        "caution_text": "规则校准只用于研究比较，不构成投资建议。",
                    }
                    candidate_robustness_summary_df = pd.DataFrame()
                    candidate_robustness_chart_df = pd.DataFrame()
                    candidate_robustness_metrics = {
                        "rule_count": 0,
                        "evaluation_window_count": 0,
                        "leading_rule": None,
                        "leading_value": pd.NA,
                        "chart_metric_label": "候选 vs 暂缓平均后验差值",
                    }
                    candidate_robustness_interpretation = {
                        "overall_text": "当前规则稳健性结果尚未刷新。",
                        "strictness_text": "点击“刷新后验与规则研究”后，这里会更新跨窗口稳健性验证。",
                        "caution_text": "规则稳健性验证只用于研究比较，不构成投资建议。",
                    }
                    candidate_context_summary_df = pd.DataFrame()
                    candidate_context_chart_df = pd.DataFrame()
                    candidate_context_metrics = {
                        "rule_count": 0,
                        "context_count": 0,
                        "leading_rule": None,
                        "leading_context": None,
                        "leading_value": pd.NA,
                        "chart_metric_label": "候选 vs 暂缓平均后验差值",
                    }
                    candidate_context_interpretation = {
                        "overall_text": "当前规则场景结果尚未刷新。",
                        "context_text": "点击“刷新后验与规则研究”后，这里会比较不同场景下的规则差异。",
                        "caution_text": "规则适用场景只用于研究比较，不构成投资建议。",
                    }
                else:
                    candidate_calibration_prepared = candidate_rule_layers_prepared["candidate_calibration_prepared"]
                    candidate_robustness_prepared = candidate_rule_layers_prepared["candidate_robustness_prepared"]
                    candidate_context_prepared = candidate_rule_layers_prepared["candidate_context_prepared"]
                    candidate_calibration_summary_df = candidate_calibration_prepared["summary_display_df"]
                    candidate_calibration_chart_df = candidate_calibration_prepared["chart_df"]
                    candidate_calibration_metrics = candidate_calibration_prepared["metrics"]
                    candidate_calibration_interpretation = candidate_calibration_prepared["interpretation"]
                    candidate_robustness_summary_df = candidate_robustness_prepared["summary_display_df"]
                    candidate_robustness_chart_df = candidate_robustness_prepared["chart_df"]
                    candidate_robustness_metrics = candidate_robustness_prepared["metrics"]
                    candidate_robustness_interpretation = candidate_robustness_prepared["interpretation"]
                    candidate_context_summary_df = candidate_context_prepared["summary_display_df"]
                    candidate_context_chart_df = candidate_context_prepared["chart_df"]
                    candidate_context_metrics = candidate_context_prepared["metrics"]
                    candidate_context_interpretation = candidate_context_prepared["interpretation"]

                st.session_state["analysis_perf_metrics"] = analysis_perf_metrics
                if start_analysis:
                    research_snapshot_record = build_research_snapshot_record(
                        timestamp_text=current_research_record["timestamp"],
                        research_mode=research_scope_mode,
                        primary_ticker=active_ticker,
                        active_ticker_list=active_ticker_list,
                        start_date=active_start_date,
                        end_date=active_end_date,
                        model_name=primary_model_name,
                        strategy_label=primary_strategy_label,
                        rule_preset=selected_candidate_preset,
                        rule_config=candidate_rule_config,
                        candidate_summary=candidate_summary,
                        candidate_pool_df=candidate_pool_df,
                        review_summary_df=candidate_review_summary_raw_df,
                        review_metrics=candidate_review_metrics,
                        review_interpretation=candidate_review_interpretation,
                        posterior_metrics=candidate_posterior_metrics,
                        posterior_interpretation=candidate_posterior_interpretation,
                        context_metrics=candidate_context_metrics,
                        context_interpretation=candidate_context_interpretation,
                        calibration_metrics=candidate_calibration_metrics,
                    )
                    st.session_state["research_snapshot_records"] = [
                        research_snapshot_record
                    ] + st.session_state["research_snapshot_records"]
                    st.session_state["research_snapshot_records"] = st.session_state[
                        "research_snapshot_records"
                    ][:MAX_RESEARCH_SNAPSHOTS]
                    save_research_snapshot_records(
                        st.session_state["research_snapshot_records"],
                        max_records=MAX_RESEARCH_SNAPSHOTS,
                    )
                research_snapshot_service_result = run_snapshot_review_service(
                    build_snapshot_review_request(
                        {
                            "snapshot_records": st.session_state["research_snapshot_records"],
                        }
                    )
                )
                research_snapshot_prepared = research_snapshot_service_result[
                    "raw_result"
                ]
                research_snapshot_history_prepared = research_snapshot_prepared["history_prepared"]
                research_snapshot_summary_df = research_snapshot_history_prepared["summary_display_df"]
                research_snapshot_chart_df = research_snapshot_history_prepared["chart_df"]
                research_snapshot_metrics = research_snapshot_history_prepared["metrics"]
                research_snapshot_interpretation = research_snapshot_history_prepared["interpretation"]
                manual_decision_review_service_result = run_manual_decision_review_service(
                    build_manual_decision_review_request(
                        {
                            "log_records": st.session_state["manual_decision_log_records"],
                            "uploaded_df": active_uploaded_df,
                        }
                    )
                )
                manual_decision_review_prepared = manual_decision_review_service_result[
                    "raw_result"
                ]
                manual_decision_log_prepared = manual_decision_review_prepared[
                    "log_prepared"
                ]
                manual_decision_summary_raw_df = manual_decision_log_prepared["summary_df"]
                manual_decision_summary_df = manual_decision_log_prepared["summary_display_df"]
                manual_decision_metrics = manual_decision_log_prepared["metrics"]
                manual_decision_interpretation = manual_decision_log_prepared["interpretation"]
                manual_decision_followup_prepared = manual_decision_review_prepared[
                    "followup_prepared"
                ]
                manual_decision_followup_summary_df = manual_decision_followup_prepared["summary_display_df"]
                manual_decision_followup_chart_df = manual_decision_followup_prepared["chart_df"]
                manual_decision_followup_metrics = manual_decision_followup_prepared["metrics"]
                manual_decision_followup_interpretation = manual_decision_followup_prepared["interpretation"]
                manual_decision_followup_summary_text = manual_decision_followup_prepared["summary_text"]
                manual_decision_habit_prepared = manual_decision_review_prepared[
                    "habit_review_prepared"
                ]
                manual_decision_habit_summary_df = manual_decision_habit_prepared[
                    "summary_display_df"
                ]
                manual_decision_habit_context_df = manual_decision_habit_prepared[
                    "context_display_df"
                ]
                manual_decision_habit_chart_df = manual_decision_habit_prepared["chart_df"]
                manual_decision_habit_metrics = manual_decision_habit_prepared["metrics"]
                manual_decision_habit_interpretation = manual_decision_habit_prepared[
                    "interpretation"
                ]
                manual_decision_habit_summary_text = manual_decision_habit_prepared[
                    "summary_text"
                ]
                human_vs_system_prepared = manual_decision_review_prepared[
                    "human_vs_system_prepared"
                ]
                human_vs_system_summary_df = human_vs_system_prepared["summary_display_df"]
                human_vs_system_chart_df = human_vs_system_prepared["chart_df"]
                human_vs_system_metrics = human_vs_system_prepared["metrics"]
                human_vs_system_interpretation = human_vs_system_prepared["interpretation"]
                human_vs_system_summary_text = human_vs_system_prepared["summary_text"]
                st.caption(f"当前分层逻辑：{candidate_summary['rule_text']}")
                st.caption(f"{candidate_summary['core_rule_text']} {candidate_summary['aux_rule_text']}")

                candidate_metric_col1, candidate_metric_col2, candidate_metric_col3, candidate_metric_col4 = st.columns(4, gap="medium")
                candidate_metric_col1.metric(
                    "候选池股票数",
                    candidate_summary["candidate_count"],
                    "优先进入下一步人工复核",
                )
                candidate_metric_col2.metric(
                    "观察池股票数",
                    candidate_summary["watch_count"],
                    (
                        f"样本不足 {candidate_summary['insufficient_count']} 只"
                        if candidate_summary["insufficient_count"] > 0
                        else "当前以持续跟踪为主"
                    ),
                )
                candidate_metric_col3.metric(
                    "暂不考虑股票数",
                    candidate_summary["deprioritized_count"],
                    "当前证据偏弱或风险偏高",
                )
                candidate_metric_col4.metric(
                    "当前优先跟进股票",
                    candidate_summary["priority_ticker"] or "样本不足",
                    "候选层当前首位" if candidate_summary["priority_ticker"] else "当前尚未形成完整候选层级",
                )
                st.caption(f"当前优先跟进原因：{candidate_summary['priority_reason']}")
                if candidate_summary["lagging_ticker"]:
                    st.caption(f"当前相对落后股票：{candidate_summary['lagging_ticker']}。这更适合作为低优先级对照，不代表自动剔除结论。")
                st.caption(candidate_summary["tier_balance_text"])

                if candidate_pool_display_df.empty:
                    st.info("当前有效横截面结果不足，暂不生成候选池分层。")
                else:
                    candidate_table_col, candidate_reason_col = st.columns([1.15, 0.95], gap="medium")
                    with candidate_table_col:
                        st.subheader("候选池摘要表")
                        st.caption("表格会先按候选层级，再按当前排序位置展示；“核心条件”说明 4 个核心门槛里哪些已通过，“辅助条件”则补充稳健性支持情况。")
                        st.dataframe(
                            candidate_pool_display_df[
                                [
                                    "候选层级",
                                    "股票代码",
                                    "当前排名",
                                    "分层依据",
                                    "核心条件",
                                    "辅助条件",
                                    "当前证据",
                                    "成本后超额收益",
                                    "胜率",
                                    "正超额窗口数",
                                    "成本后最大回撤",
                                    "主要支持点",
                                    "主要提醒",
                                ]
                            ],
                            use_container_width=True,
                            height=min(max(260, 110 + len(candidate_pool_display_df) * 35), 520),
                            hide_index=True,
                            column_config={
                                "候选层级": st.column_config.TextColumn("候选层级", width="small"),
                                "股票代码": st.column_config.TextColumn("股票代码", width="small"),
                                "当前排名": st.column_config.TextColumn("当前排名", width="small"),
                                "分层依据": st.column_config.TextColumn("分层依据", width="medium"),
                                "核心条件": st.column_config.TextColumn("核心条件", width="large"),
                                "辅助条件": st.column_config.TextColumn("辅助条件", width="medium"),
                                "当前证据": st.column_config.TextColumn("当前证据", width="small"),
                                "成本后超额收益": st.column_config.TextColumn("成本后超额收益", width="medium"),
                                "胜率": st.column_config.TextColumn("胜率", width="small"),
                                "正超额窗口数": st.column_config.TextColumn("正超额窗口数", width="small"),
                                "成本后最大回撤": st.column_config.TextColumn("成本后最大回撤", width="medium"),
                                "主要支持点": st.column_config.TextColumn("主要支持点", width="large"),
                                "主要提醒": st.column_config.TextColumn("主要提醒", width="large"),
                            },
                        )

                    with candidate_reason_col:
                        st.subheader("候选池使用说明")
                        st.caption("候选池层更像 watchlist 分层，不替代上面的横截面和排序研究，而是把它们转成更容易落地的后续跟进清单。")
                        st.caption(
                            "当前核心条件："
                            f"超额收益 {candidate_rules.get('min_excess_return', 0):.2%}、"
                            f"胜率 {candidate_rules.get('min_win_rate', 0):.2%}、"
                            f"回撤 {candidate_rules.get('max_drawdown', 0):.2%}、"
                            f"排名前 {int(candidate_rules.get('max_rank_position', 0))}。"
                        )
                        st.caption(
                            "当前辅助条件："
                            f"正超额窗口数至少 {int(candidate_rules.get('min_positive_window_count', 0))}，"
                            " 用来补充判断稳健性支持是否足够。"
                        )
                        candidate_group_summary_df = (
                            candidate_pool_df.groupby("候选层级")
                            .agg(
                                股票数=("股票代码", "count"),
                                平均成本后超额收益=("成本后超额收益", "mean"),
                                平均胜率=("胜率", "mean"),
                            )
                            .reset_index()
                        )
                        if not candidate_group_summary_df.empty:
                            candidate_group_summary_df["平均成本后超额收益"] = candidate_group_summary_df["平均成本后超额收益"].map(
                                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
                            )
                            candidate_group_summary_df["平均胜率"] = candidate_group_summary_df["平均胜率"].map(
                                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
                            )
                            st.dataframe(
                                candidate_group_summary_df,
                                use_container_width=True,
                                hide_index=True,
                                height=170,
                            )
                        st.caption(candidate_interpretation["tier_text"])

                    st.subheader("候选池解读")
                    candidate_note_col1, candidate_note_col2, candidate_note_col3 = st.columns(3, gap="medium")
                    candidate_note_col1.markdown(
                        f"""
                        <div class="interpret-card">
                            <div class="interpret-label">Candidate Pool</div>
                            <div class="interpret-value">如何使用</div>
                            <div class="interpret-text">{candidate_interpretation["usage_text"]}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    candidate_note_col2.markdown(
                        f"""
                        <div class="interpret-card">
                            <div class="interpret-label">Current Reading</div>
                            <div class="interpret-value">当前分层</div>
                            <div class="interpret-text">{candidate_interpretation["status_text"]}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    candidate_note_col3.markdown(
                        f"""
                        <div class="interpret-card">
                            <div class="interpret-label">Caution</div>
                            <div class="interpret-value">研究边界</div>
                            <div class="interpret-text">{candidate_interpretation["caution_text"]}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.subheader("候选池历史 / 一致性回看")
                    st.caption("这一层回看近期候选池结果，帮助判断哪些股票是反复入池、哪些股票更容易随规则或样本变化而切换层级。")
                    history_metric_col1, history_metric_col2, history_metric_col3, history_metric_col4 = st.columns(4, gap="medium")
                    history_metric_col1.metric("已记录候选运行数", candidate_history_metrics["run_count"])
                    history_metric_col2.metric("重复进入候选池股票数", candidate_history_metrics["repeat_candidate_count"])
                    history_metric_col3.metric("高一致性股票数", candidate_history_metrics["high_consistency_count"])
                    history_metric_col4.metric("层级切换股票数", candidate_history_metrics["switching_stock_count"])

                    if candidate_history_summary_df.empty:
                        st.info("当前还没有足够的候选池历史可回看。完成多次分析后，这里会显示重复入池和层级切换情况。")
                    else:
                        candidate_history_table_col, candidate_history_chart_col = st.columns([1.18, 0.92], gap="medium")
                        with candidate_history_table_col:
                            st.subheader("候选池历史摘要表")
                            st.caption("表格更适合回答：哪些股票是持续候选、哪些只是偶发候选、哪些近期频繁切换，以及它们当前的一致性高低。")
                            st.caption(candidate_history_interpretation["score_text"])
                            st.caption(f'{candidate_history_interpretation["grade_text"]} 一般可把 75 分以上理解为更偏高一致性，55-74 分视为中等一致性，55 分以下更偏弱。')
                            st.dataframe(
                                candidate_history_summary_df[
                                    [
                                        "股票代码",
                                        "最新层级",
                                        "上次层级",
                                        "一致性等级",
                                        "一致性分数",
                                        "候选池出现次数",
                                        "观察池出现次数",
                                        "暂不考虑次数",
                                        "切换次数",
                                        "稳定性",
                                        "最近成本后超额收益",
                                        "最近胜率",
                                        "最近规则预设",
                                        "规则变化提示",
                                    ]
                                ],
                                use_container_width=True,
                                height=min(max(220, 110 + len(candidate_history_summary_df) * 35), 480),
                                hide_index=True,
                            )

                        with candidate_history_chart_col:
                            st.subheader("近期候选层级分布")
                            st.caption("这张图更适合快速看每只股票在近期运行里落入候选池、观察池和暂不考虑的次数分布；重复进入候选池仍放在下方解释里说明。")
                            if candidate_history_chart_df.empty:
                                st.info("当前还没有足够的候选池历史来生成概览图。")
                            else:
                                candidate_history_chart_source_df = candidate_history_chart_df[
                                    [
                                        "股票代码",
                                        "候选池出现次数",
                                        "观察池出现次数",
                                        "暂不考虑次数",
                                    ]
                                ].copy()
                                candidate_history_chart_source_df = candidate_history_chart_source_df.sort_values(
                                    ["候选池出现次数", "观察池出现次数", "股票代码"],
                                    ascending=[False, False, True],
                                )
                                candidate_history_chart_source_df = candidate_history_chart_source_df.head(8)
                                candidate_history_chart_long_df = candidate_history_chart_source_df.melt(
                                    id_vars="股票代码",
                                    value_vars=["候选池出现次数", "观察池出现次数", "暂不考虑次数"],
                                    var_name="层级类型",
                                    value_name="出现次数",
                                )
                                candidate_history_chart_long_df = candidate_history_chart_long_df[
                                    candidate_history_chart_long_df["出现次数"] > 0
                                ].copy()
                                candidate_history_chart = px.bar(
                                    candidate_history_chart_long_df,
                                    x="出现次数",
                                    y="股票代码",
                                    orientation="h",
                                    text="出现次数",
                                    color="层级类型",
                                    color_discrete_map={
                                        "候选池出现次数": "#1D4ED8",
                                        "观察池出现次数": "#6B7280",
                                        "暂不考虑次数": "#B45309",
                                    },
                                )
                                candidate_history_chart.update_traces(
                                    textposition="outside",
                                    cliponaxis=False,
                                    marker_line_color="#ffffff",
                                    marker_line_width=1.1,
                                )
                                candidate_history_chart.update_layout(
                                    template="plotly_white",
                                    paper_bgcolor="#ffffff",
                                    plot_bgcolor="#ffffff",
                                    margin=dict(l=20, r=60, t=8, b=20),
                                    font=dict(color="#243b53"),
                                    legend=dict(
                                        orientation="h",
                                        yanchor="bottom",
                                        y=1.01,
                                        xanchor="right",
                                        x=1.0,
                                        title_text="",
                                    ),
                                    barmode="stack",
                                    height=max(280, 110 + len(candidate_history_chart_source_df) * 42),
                                )
                                candidate_history_chart.update_xaxes(
                                    showgrid=True,
                                    gridcolor="#e9eff5",
                                    zeroline=True,
                                    zerolinecolor="#bcccdc",
                                    title_text="近期层级出现次数",
                                )
                                candidate_history_chart.update_yaxes(showgrid=False, title_text="股票代码")
                                st.plotly_chart(candidate_history_chart, use_container_width=True)

                        candidate_history_note_col1, candidate_history_note_col2, candidate_history_note_col3 = st.columns(3, gap="medium")
                        candidate_history_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Candidate History</div>
                                <div class="interpret-value">重复入池</div>
                                <div class="interpret-text">{candidate_history_interpretation["overall_text"]}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        candidate_history_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Consistency Score</div>
                                <div class="interpret-value">分数怎么读</div>
                                <div class="interpret-text">{candidate_history_interpretation["score_text"]} {candidate_history_interpretation["grade_text"]}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        candidate_history_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Interpretation</div>
                                <div class="interpret-value">重复 vs 高一致性</div>
                                <div class="interpret-text">{candidate_history_interpretation["distinction_text"]} {candidate_history_interpretation["caution_text"]}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        st.subheader("最近一次候选池变动归因")
                        st.caption("这一层只比较最近两次候选池运行，帮助判断层级变化更像来自规则/设定变化，还是更像来自指标本身的走强或走弱。")
                        st.caption("设置变化会尽量细分为规则预设、阈值、模型、策略、股票池、样本区间、交易成本和滑点等维度；如果设置与指标都在动，则会标成偏设置、偏证据或共同驱动。")
                        st.caption(candidate_change_context["latest_run_text"])
                        st.caption(candidate_change_context["previous_run_text"])

                        if candidate_change_summary_df.empty:
                            st.info("当前至少还需要两次候选池运行，才能生成最近一次变动归因。")
                        else:
                            candidate_change_metric_col1, candidate_change_metric_col2, candidate_change_metric_col3, candidate_change_metric_col4 = st.columns(4, gap="medium")
                            candidate_change_metric_col1.metric("最近比较股票数", candidate_change_metrics["compared_stock_count"])
                            candidate_change_metric_col2.metric("层级变化股票数", candidate_change_metrics["tier_changed_count"])
                            candidate_change_metric_col3.metric("进入候选池股票数", candidate_change_metrics["entered_candidate_count"])
                            candidate_change_metric_col4.metric("离开候选池股票数", candidate_change_metrics["dropped_candidate_count"])
                            st.caption(
                                f"最近一次比较中，更像设置驱动的变化有 {candidate_change_metrics['settings_driven_count']} 只，"
                                f"更像证据驱动的变化有 {candidate_change_metrics['evidence_driven_count']} 只，"
                                f"设置与证据共同驱动的变化有 {candidate_change_metrics['mixed_driven_count']} 只。"
                            )
                            st.dataframe(
                                candidate_change_summary_df[
                                    [
                                        "股票代码",
                                        "上次层级",
                                        "最新层级",
                                        "变动状态",
                                        "归因类型",
                                        "最近变动说明",
                                        "设置变化",
                                        "指标变化",
                                    ]
                                ],
                                use_container_width=True,
                                height=min(max(220, 110 + len(candidate_change_summary_df) * 35), 480),
                                hide_index=True,
                                column_config={
                                    "股票代码": st.column_config.TextColumn("股票代码", width="small"),
                                    "上次层级": st.column_config.TextColumn("上次层级", width="small"),
                                    "最新层级": st.column_config.TextColumn("最新层级", width="small"),
                                    "变动状态": st.column_config.TextColumn("变动状态", width="small"),
                                    "归因类型": st.column_config.TextColumn("归因类型", width="medium"),
                                    "最近变动说明": st.column_config.TextColumn("最近变动说明", width="large"),
                                    "设置变化": st.column_config.TextColumn("设置变化", width="large"),
                                    "指标变化": st.column_config.TextColumn("指标变化", width="large"),
                                },
                            )

                            candidate_change_note_col1, candidate_change_note_col2, candidate_change_note_col3 = st.columns(3, gap="medium")
                            candidate_change_note_col1.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Change Summary</div>
                                    <div class="interpret-value">整体变动</div>
                                    <div class="interpret-text">{candidate_change_interpretation["overall_text"]}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            candidate_change_note_col2.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Driver Reading</div>
                                    <div class="interpret-value">设置 vs 证据</div>
                                    <div class="interpret-text">{candidate_change_interpretation["driver_text"]}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            candidate_change_note_col3.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Attribution Boundary</div>
                                    <div class="interpret-value">研究边界</div>
                                    <div class="interpret-text">{candidate_change_interpretation["caution_text"]}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        st.subheader("人工复核门 / 风险闸")
                        st.caption("这一层位于候选池、候选历史和最近变动归因之后，帮助把当前名字进一步整理成“可人工复核 / 需谨慎复核 / 当前暂缓”的人工处理顺序。")
                        candidate_review_metric_col1, candidate_review_metric_col2, candidate_review_metric_col3, candidate_review_metric_col4 = st.columns(4, gap="medium")
                        candidate_review_metric_col1.metric("可复核股票数", candidate_review_metrics["review_ready_count"])
                        candidate_review_metric_col2.metric("需谨慎股票数", candidate_review_metrics["review_cautious_count"])
                        candidate_review_metric_col3.metric("暂缓股票数", candidate_review_metrics["review_defer_count"])
                        candidate_review_metric_col4.metric(
                            "设定敏感 / 近期降级",
                            candidate_review_metrics["settings_sensitive_count"] + candidate_review_metrics["recent_downgrade_count"],
                            f"设定敏感 {candidate_review_metrics['settings_sensitive_count']} ｜ 近期降级 {candidate_review_metrics['recent_downgrade_count']}",
                        )
                        if candidate_review_metrics["review_ready_count"] == 0 and not candidate_review_summary_df.empty:
                            st.caption("当前没有股票进入可人工复核，这通常意味着当前证据和规则下，还没有名字同时满足更强的人工复核门要求，并不代表功能异常。")

                        if candidate_review_summary_df.empty:
                            st.info("当前还没有足够的候选结果来生成人工复核门。")
                        else:
                            candidate_review_table_col, candidate_review_note_col = st.columns([1.2, 0.9], gap="medium")
                            with candidate_review_table_col:
                                st.subheader("人工复核门摘要表")
                                st.caption("表格会先按人工复核门，再按当前层级和排序位置展示；“已通过条件”看当前已具备的支持，“主要缺口”看阻碍它进入更强复核层的关键问题。")
                                st.dataframe(
                                    candidate_review_summary_df[
                                        [
                                            "人工复核门",
                                            "股票代码",
                                            "当前层级",
                                            "当前排名",
                                            "已通过条件",
                                            "主要缺口",
                                            "一致性等级",
                                            "一致性分数",
                                            "最近变动",
                                            "归因类型",
                                            "当前证据",
                                            "成本后超额收益",
                                            "胜率",
                                            "成本后最大回撤",
                                            "复核理由",
                                            "主要风险",
                                        ]
                                    ],
                                    use_container_width=True,
                                    height=min(max(240, 110 + len(candidate_review_summary_df) * 35), 520),
                                    hide_index=True,
                                    column_config={
                                        "人工复核门": st.column_config.TextColumn("人工复核门", width="small"),
                                        "股票代码": st.column_config.TextColumn("股票代码", width="small"),
                                        "当前层级": st.column_config.TextColumn("当前层级", width="small"),
                                        "当前排名": st.column_config.TextColumn("当前排名", width="small"),
                                        "已通过条件": st.column_config.TextColumn("已通过条件", width="large"),
                                        "主要缺口": st.column_config.TextColumn("主要缺口", width="large"),
                                        "一致性等级": st.column_config.TextColumn("一致性等级", width="small"),
                                        "一致性分数": st.column_config.NumberColumn("一致性分数", width="small"),
                                        "最近变动": st.column_config.TextColumn("最近变动", width="medium"),
                                        "归因类型": st.column_config.TextColumn("归因类型", width="medium"),
                                        "当前证据": st.column_config.TextColumn("当前证据", width="small"),
                                        "成本后超额收益": st.column_config.TextColumn("成本后超额收益", width="medium"),
                                        "胜率": st.column_config.TextColumn("胜率", width="small"),
                                        "成本后最大回撤": st.column_config.TextColumn("成本后最大回撤", width="medium"),
                                        "复核理由": st.column_config.TextColumn("复核理由", width="large"),
                                        "主要风险": st.column_config.TextColumn("主要风险", width="large"),
                                    },
                                )

                            with candidate_review_note_col:
                                st.subheader("人工复核门说明")
                                st.caption(candidate_review_interpretation["usage_text"])
                                st.caption(candidate_review_interpretation["category_text"])
                                st.caption("轻量 checklist 当前主要会看：候选层级、超额收益、胜率、回撤、一致性，以及近期是否出现明显降级或更像设定放宽触发的入池。")
                                st.markdown(
                                    f"""
                                    <div class="interpret-card">
                                        <div class="interpret-label">Review Gate</div>
                                        <div class="interpret-value">当前分布</div>
                                        <div class="interpret-text">{candidate_review_interpretation["status_text"]}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                                st.markdown(
                                    f"""
                                    <div class="interpret-card">
                                        <div class="interpret-label">Usage Boundary</div>
                                        <div class="interpret-value">人工复核边界</div>
                                        <div class="interpret-text">{candidate_review_interpretation["caution_text"]}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )

                        st.subheader("人工决策日志 / 纸面跟踪")
                        st.caption("这一层允许你把当前候选名字记成“已跟踪 / 暂不跟踪 / 继续观察”，再回看这些真实人工选择之后的纸面表现。它只服务于人工复盘，不做自动执行。")

                        manual_decision_entry_col, manual_decision_status_col = st.columns([1.05, 0.95], gap="medium")
                        with manual_decision_entry_col:
                            st.subheader("记录当前人工动作")
                            available_decision_tickers = (
                                candidate_review_summary_raw_df["股票代码"].dropna().astype(str).tolist()
                                if not candidate_review_summary_raw_df.empty
                                else []
                            )
                            candidate_row_map = (
                                candidate_pool_df.set_index("股票代码").to_dict("index")
                                if not candidate_pool_df.empty
                                else {}
                            )
                            review_row_map = (
                                candidate_review_summary_raw_df.set_index("股票代码").to_dict("index")
                                if not candidate_review_summary_raw_df.empty
                                else {}
                            )
                            decision_label_map = {}
                            for ticker in available_decision_tickers:
                                review_row = review_row_map.get(ticker, {})
                                candidate_row = candidate_row_map.get(ticker, {})
                                decision_label_map[ticker] = (
                                    f"{ticker} ｜ {review_row.get('人工复核门', candidate_row.get('候选层级', '当前无'))}"
                                    f" ｜ 当前层级 {review_row.get('当前层级', candidate_row.get('候选层级', '当前无'))}"
                                )

                            if not available_decision_tickers:
                                st.info("当前还没有可记录的候选 / 人工复核结果。形成人工复核门后，这里就可以记录真实的人工动作。")
                            else:
                                default_ticker = candidate_summary.get("priority_ticker")
                                default_index = (
                                    available_decision_tickers.index(default_ticker)
                                    if default_ticker in available_decision_tickers
                                    else 0
                                )
                                with st.form("manual_decision_log_form", clear_on_submit=False):
                                    selected_decision_ticker = st.selectbox(
                                        "当前股票",
                                        options=available_decision_tickers,
                                        index=default_index,
                                        format_func=lambda ticker: decision_label_map.get(ticker, ticker),
                                        key="manual_decision_log_ticker",
                                    )
                                    selected_manual_action = st.selectbox(
                                        "人工动作",
                                        options=["已跟踪", "继续观察", "暂不跟踪"],
                                        index=1,
                                        key="manual_decision_log_action",
                                    )
                                    manual_decision_note = st.text_input(
                                        "备注（可选）",
                                        key="manual_decision_log_note",
                                        placeholder="例如：等待确认、样本仍短、先列入重点跟踪等",
                                    )
                                    submitted_manual_decision = st.form_submit_button(
                                        "记录人工决策",
                                        use_container_width=True,
                                    )

                                if submitted_manual_decision:
                                    logged_timestamp = pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M:%S")
                                    manual_decision_record = build_manual_decision_log_record(
                                        logged_timestamp=logged_timestamp,
                                        decision_date=active_end_date,
                                        stock_code=selected_decision_ticker,
                                        manual_action=selected_manual_action,
                                        candidate_row=candidate_row_map.get(selected_decision_ticker, {}),
                                        review_row=review_row_map.get(selected_decision_ticker, {}),
                                        note=manual_decision_note,
                                        research_timestamp=current_research_record["timestamp"],
                                        research_mode=research_scope_mode,
                                        stock_pool_context=candidate_stock_pool_context,
                                        model_name=primary_model_name,
                                        strategy_label=primary_strategy_label,
                                        data_source=active_data_source,
                                        research_start_date=active_start_date,
                                        research_end_date=active_end_date,
                                        rule_preset=selected_candidate_preset,
                                        rule_config=candidate_rule_config,
                                        context_label=(
                                            candidate_context_metrics.get("context_label")
                                            or candidate_context_metrics.get("leading_context")
                                            or ""
                                        ),
                                        leading_rule=candidate_calibration_metrics.get("leading_rule") or "",
                                    )
                                    st.session_state["manual_decision_log_records"] = upsert_manual_decision_log_record(
                                        st.session_state["manual_decision_log_records"],
                                        manual_decision_record,
                                        max_records=MAX_MANUAL_DECISION_LOGS,
                                    )
                                    save_manual_decision_log_records(
                                        st.session_state["manual_decision_log_records"],
                                        max_records=MAX_MANUAL_DECISION_LOGS,
                                    )
                                    st.session_state["requested_workspace_layer"] = "横截面研究"
                                    st.session_state["active_research_section"] = "人工决策日志 / 纸面跟踪"
                                    st.session_state["active_result_subpage"] = "人工决策日志 / 纸面跟踪"
                                    st.rerun()

                        with manual_decision_status_col:
                            st.subheader("日志说明")
                            st.caption("记录时会把当下候选层级、人工复核门、核心指标、当前规则预设和主场景一起存下来，方便后续纸面复盘。")
                            st.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Decision Log</div>
                                    <div class="interpret-value">当前记录状态</div>
                                    <div class="interpret-text">{manual_decision_interpretation.get("overall_text", "当前还没有人工决策日志记录。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            st.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Paper Tracking</div>
                                    <div class="interpret-value">复盘边界</div>
                                    <div class="interpret-text">{manual_decision_interpretation.get("caution_text", "人工决策日志只用于纸面跟踪和复盘，不构成自动执行或投资建议。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        manual_decision_metric_col1, manual_decision_metric_col2, manual_decision_metric_col3, manual_decision_metric_col4 = st.columns(4, gap="medium")
                        manual_decision_metric_col1.metric("日志记录数", manual_decision_metrics["decision_count"])
                        manual_decision_metric_col2.metric("已跟踪记录数", manual_decision_metrics["tracked_count"])
                        manual_decision_metric_col3.metric(
                            "已有后续样本记录数",
                            manual_decision_followup_metrics["effective_decision_count"],
                        )
                        manual_decision_metric_col4.metric(
                            "已跟踪 vs 其他",
                            format_metric_value_or_fallback(
                                manual_decision_followup_metrics["tracked_gap"],
                                "percent",
                                "暂不可比",
                            ),
                            f"{manual_decision_followup_metrics['selected_horizon']} 日平均后续收益差",
                        )
                        st.caption(manual_decision_followup_summary_text)

                        if manual_decision_summary_df.empty:
                            st.info("当前还没有人工决策日志记录。完成一次记录后，这里会展示你的人工动作与后续纸面表现。")
                        else:
                            manual_decision_table_col, manual_decision_followup_col = st.columns([1.18, 0.92], gap="medium")
                            with manual_decision_table_col:
                                st.subheader("人工决策日志摘要表")
                                st.caption("表格会保留当时的候选层级、人工复核门、关键指标和你的人工动作，方便回看“系统建议了什么、你实际怎么选”。")
                                st.dataframe(
                                    manual_decision_summary_df[
                                        [
                                            "时间",
                                            "决策日期",
                                            "股票代码",
                                            "候选层级",
                                            "人工复核门",
                                            "人工动作",
                                            "当前证据",
                                            "成本后超额收益",
                                            "胜率",
                                            "成本后最大回撤",
                                            "一致性等级",
                                            "规则预设",
                                            "主场景",
                                            "记录备注",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(manual_decision_summary_df) * 35), 520),
                                    column_config={
                                        "时间": st.column_config.TextColumn("时间", width="medium"),
                                        "决策日期": st.column_config.TextColumn("决策日期", width="small"),
                                        "股票代码": st.column_config.TextColumn("股票代码", width="small"),
                                        "候选层级": st.column_config.TextColumn("候选层级", width="small"),
                                        "人工复核门": st.column_config.TextColumn("人工复核门", width="small"),
                                        "人工动作": st.column_config.TextColumn("人工动作", width="small"),
                                        "当前证据": st.column_config.TextColumn("当前证据", width="small"),
                                        "成本后超额收益": st.column_config.TextColumn("成本后超额收益", width="medium"),
                                        "胜率": st.column_config.TextColumn("胜率", width="small"),
                                        "成本后最大回撤": st.column_config.TextColumn("成本后最大回撤", width="medium"),
                                        "一致性等级": st.column_config.TextColumn("一致性等级", width="small"),
                                        "规则预设": st.column_config.TextColumn("规则预设", width="small"),
                                        "主场景": st.column_config.TextColumn("主场景", width="medium"),
                                        "记录备注": st.column_config.TextColumn("记录备注", width="large"),
                                    },
                                )

                            with manual_decision_followup_col:
                                st.subheader("人工动作后续表现")
                                st.caption("这一侧只看纸面跟踪后的后续收益表现，用来回看你的“已跟踪 / 继续观察 / 暂不跟踪”到底有没有带来更好的人工筛选效果。")
                                if manual_decision_followup_summary_df.empty:
                                    st.info("当前人工决策日志之后还没有足够的后续样本来生成后续表现汇总。")
                                else:
                                    st.dataframe(
                                        manual_decision_followup_summary_df[
                                            ["人工动作", "后验天数", "决策样本数", "平均后续收益", "正收益比例"]
                                        ],
                                        use_container_width=True,
                                        hide_index=True,
                                        height=min(max(200, 110 + len(manual_decision_followup_summary_df) * 35), 360),
                                        column_config={
                                            "人工动作": st.column_config.TextColumn("人工动作", width="small"),
                                            "后验天数": st.column_config.NumberColumn("后验天数", width="small"),
                                            "决策样本数": st.column_config.NumberColumn("决策样本数", width="small"),
                                            "平均后续收益": st.column_config.TextColumn("平均后续收益", width="medium"),
                                            "正收益比例": st.column_config.TextColumn("正收益比例", width="medium"),
                                        },
                                    )
                                if manual_decision_followup_chart_df.empty:
                                    st.info("当前还没有足够的人工决策后续样本来生成表现图。")
                                else:
                                    manual_followup_chart_source_df = manual_decision_followup_chart_df.copy()
                                    manual_followup_chart_source_df["收益标签"] = manual_followup_chart_source_df["平均后续收益"].map(
                                        lambda value: f"{value:.2%}"
                                    )
                                    manual_followup_chart = px.bar(
                                        manual_followup_chart_source_df,
                                        x="平均后续收益",
                                        y="人工动作",
                                        orientation="h",
                                        color="人工动作",
                                        text="收益标签",
                                        color_discrete_map={
                                            "已跟踪": "#1D4ED8",
                                            "继续观察": "#D97706",
                                            "暂不跟踪": "#6B7280",
                                        },
                                    )
                                    manual_followup_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    manual_followup_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=70, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        showlegend=False,
                                        height=max(280, 110 + len(manual_followup_chart_source_df) * 40),
                                    )
                                    manual_followup_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text=f"{manual_decision_followup_metrics['selected_horizon']} 日平均后续收益",
                                    )
                                    manual_followup_chart.update_yaxes(showgrid=False, title_text="人工动作")
                                    st.plotly_chart(manual_followup_chart, use_container_width=True)

                        manual_decision_note_col1, manual_decision_note_col2, manual_decision_note_col3 = st.columns(3, gap="medium")
                        manual_decision_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Decision Read</div>
                                <div class="interpret-value">整体判断</div>
                                <div class="interpret-text">{manual_decision_followup_interpretation.get("overall_text", "当前还没有足够的人工决策后续结果来判断你的人工筛选是否有增量价值。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        manual_decision_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Selection Style</div>
                                <div class="interpret-value">筛选风格</div>
                                <div class="interpret-text">{manual_decision_followup_interpretation.get("behavior_text", "当前更适合继续记录人工动作，后续再判断自己是偏保守还是偏宽松。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        manual_decision_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Horizon Read</div>
                                <div class="interpret-value">窗口差异</div>
                                <div class="interpret-text">{manual_decision_followup_interpretation.get("horizon_text", "当前还没有足够的人工决策后续结果来比较不同后验窗口。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(manual_decision_interpretation.get("behavior_text", "当前还没有足够的人工决策日志来判断你的筛选习惯。"))
                        st.caption(manual_decision_followup_interpretation.get("caution_text", "人工决策后续回看只用于纸面跟踪和复盘，不构成自动执行或投资建议。"))

                        st.subheader("人机决策对照 / 人工判断增益分析")
                        st.caption("这一层会把系统候选池整体与你真实记录下来的人工动作放在一起比较，帮助判断你的人工筛选到底是在增益、过度过滤，还是只是跟随系统。")
                        human_vs_system_metric_col1, human_vs_system_metric_col2, human_vs_system_metric_col3, human_vs_system_metric_col4 = st.columns(4, gap="medium")
                        human_vs_system_metric_col1.metric(
                            "系统候选记录数",
                            human_vs_system_metrics["candidate_record_count"],
                        )
                        human_vs_system_metric_col2.metric(
                            "已跟踪记录数",
                            human_vs_system_metrics["tracked_count"],
                        )
                        human_vs_system_metric_col3.metric(
                            "人工筛选读数",
                            human_vs_system_metrics["comparison_label"],
                        )
                        human_vs_system_metric_col4.metric(
                            "系统候选但未跟踪",
                            human_vs_system_metrics["candidate_not_tracked_count"],
                            f"非候选仍跟踪 {human_vs_system_metrics['non_candidate_tracked_count']}",
                        )
                        st.caption(human_vs_system_summary_text)

                        if human_vs_system_summary_df.empty:
                            st.info("当前还没有足够的人机对照样本。继续记录人工动作并等待后续样本后，这里会帮助判断人工筛选是否超越系统原始候选。")
                        else:
                            human_vs_system_table_col, human_vs_system_chart_col = st.columns([1.18, 0.92], gap="medium")
                            with human_vs_system_table_col:
                                st.subheader("人机决策对照表")
                                st.caption("表格会把系统候选池整体、你实际已跟踪、未跟踪/继续观察，以及关键交叉分组并排展示，方便直接比较后续表现。")
                                st.dataframe(
                                    human_vs_system_summary_df[
                                        ["对照分组", "后验天数", "样本数", "平均后续收益", "正收益比例"]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(human_vs_system_summary_df) * 35), 420),
                                    column_config={
                                        "对照分组": st.column_config.TextColumn("对照分组", width="large"),
                                        "后验天数": st.column_config.NumberColumn("后验天数", width="small"),
                                        "样本数": st.column_config.NumberColumn("样本数", width="small"),
                                        "平均后续收益": st.column_config.TextColumn("平均后续收益", width="medium"),
                                        "正收益比例": st.column_config.TextColumn("正收益比例", width="medium"),
                                    },
                                )

                            with human_vs_system_chart_col:
                                st.subheader(f"{human_vs_system_metrics['selected_horizon']} 日人机对照")
                                st.caption("图里优先看当前主后验窗口下，不同对照组的平均后续收益，方便判断你的人工筛选有没有明显超出系统 shortlist。")
                                if human_vs_system_chart_df.empty:
                                    st.info("当前还没有足够的人机对照结果来生成图表。")
                                else:
                                    human_vs_system_chart_source_df = human_vs_system_chart_df.copy()
                                    human_vs_system_chart_source_df["收益标签"] = human_vs_system_chart_source_df["平均后续收益"].map(
                                        lambda value: f"{value:.2%}"
                                    )
                                    human_vs_system_chart = px.bar(
                                        human_vs_system_chart_source_df,
                                        x="平均后续收益",
                                        y="对照分组",
                                        orientation="h",
                                        color="对照分组",
                                        text="收益标签",
                                        color_discrete_map={
                                            "系统候选池整体": "#1D4ED8",
                                            "我选择已跟踪": "#0F766E",
                                            "我选择未跟踪/继续观察": "#D97706",
                                            "系统候选但我未跟踪": "#9333EA",
                                            "非候选但我仍跟踪": "#6B7280",
                                        },
                                    )
                                    human_vs_system_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    human_vs_system_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=70, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        showlegend=False,
                                        height=max(300, 110 + len(human_vs_system_chart_source_df) * 40),
                                    )
                                    human_vs_system_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text=f"{human_vs_system_metrics['selected_horizon']} 日平均后续收益",
                                    )
                                    human_vs_system_chart.update_yaxes(showgrid=False, title_text="对照分组")
                                    st.plotly_chart(human_vs_system_chart, use_container_width=True)

                        human_vs_system_note_col1, human_vs_system_note_col2, human_vs_system_note_col3 = st.columns(3, gap="medium")
                        human_vs_system_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Human vs System</div>
                                <div class="interpret-value">整体读法</div>
                                <div class="interpret-text">{human_vs_system_interpretation.get("overall_text", "当前还没有足够的人机对照后续结果来判断人工筛选是否有净增益。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        human_vs_system_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Filter Read</div>
                                <div class="interpret-value">保守 vs 过筛</div>
                                <div class="interpret-text">{human_vs_system_interpretation.get("filter_text", "当前还看不清你是不是筛掉了后续表现不错的系统候选。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        human_vs_system_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Beyond Candidate</div>
                                <div class="interpret-value">系统外补充</div>
                                <div class="interpret-text">{human_vs_system_interpretation.get("beyond_text", "当前还看不清你对系统 shortlist 之外的关注是否带来额外价值。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(human_vs_system_interpretation.get("horizon_text", "当前还没有足够的人机对照后续结果来比较 5 / 10 / 20 日差异。"))
                        st.caption(human_vs_system_interpretation.get("caution_text", "人机决策对照只用于纸面复盘和研究比较，不构成自动执行或投资建议。"))

                        st.subheader("人工决策习惯复盘")
                        st.caption("这一层不再只看“人机谁更强”，而是进一步复盘你自己的人工判断习惯：是否偏保守、是否偏宽松，以及在哪些主场景或规则情境下更容易出现 override。")
                        habit_metric_col1, habit_metric_col2, habit_metric_col3, habit_metric_col4 = st.columns(4, gap="medium")
                        habit_metric_col1.metric(
                            "有后续样本决策数",
                            manual_decision_habit_metrics["effective_decision_count"],
                        )
                        habit_metric_col2.metric(
                            "当前习惯读数",
                            manual_decision_habit_metrics["habit_label"],
                        )
                        habit_metric_col3.metric(
                            "候选保留 vs 放弃",
                            format_metric_value_or_fallback(
                                manual_decision_habit_metrics["candidate_keep_vs_skip_gap"],
                                "percent",
                                "暂不可比",
                            ),
                            f"{manual_decision_habit_metrics['selected_horizon']} 日平均后续收益差",
                        )
                        habit_metric_col4.metric(
                            "低优先级仍关注",
                            format_metric_value_or_fallback(
                                manual_decision_habit_metrics["low_priority_override_gap"],
                                "percent",
                                "暂不可比",
                            ),
                            "相对系统候选且我已跟踪",
                        )
                        st.caption(manual_decision_habit_summary_text)

                        if manual_decision_habit_summary_df.empty:
                            st.info("当前还没有足够的人工习惯分组样本。继续记录真实人工动作并等待后续样本后，这里会帮助判断自己是偏保守、偏宽松，还是在特定情境下已有增益。")
                        else:
                            habit_table_col, habit_chart_col = st.columns([1.2, 0.9], gap="medium")
                            with habit_table_col:
                                st.subheader("人工决策习惯摘要表")
                                st.caption("表格会把几个最实用的习惯分组并排展示：哪些系统候选被你放弃、哪些低优先级名字被你保留，以及这些动作在 5 / 10 / 20 日后的后续表现。")
                                st.dataframe(
                                    manual_decision_habit_summary_df[
                                        [
                                            "习惯分组",
                                            "参考组",
                                            "当前习惯读法",
                                            "主窗口样本数",
                                            "5日平均后续收益",
                                            "10日平均后续收益",
                                            "20日平均后续收益",
                                            "10日正收益率",
                                            f"{manual_decision_habit_metrics['selected_horizon']}日相对参考组差值",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(240, 110 + len(manual_decision_habit_summary_df) * 35), 440),
                                    column_config={
                                        "习惯分组": st.column_config.TextColumn("习惯分组", width="large"),
                                        "参考组": st.column_config.TextColumn("参考组", width="medium"),
                                        "当前习惯读法": st.column_config.TextColumn("当前习惯读法", width="medium"),
                                        "主窗口样本数": st.column_config.NumberColumn("主窗口样本数", width="small"),
                                        "5日平均后续收益": st.column_config.TextColumn("5日平均后续收益", width="small"),
                                        "10日平均后续收益": st.column_config.TextColumn("10日平均后续收益", width="small"),
                                        "20日平均后续收益": st.column_config.TextColumn("20日平均后续收益", width="small"),
                                        "10日正收益率": st.column_config.TextColumn("10日正收益率", width="small"),
                                        f"{manual_decision_habit_metrics['selected_horizon']}日相对参考组差值": st.column_config.TextColumn(
                                            f"{manual_decision_habit_metrics['selected_horizon']}日相对参考组差值",
                                            width="medium",
                                        ),
                                    },
                                )

                            with habit_chart_col:
                                st.subheader(f"{manual_decision_habit_metrics['selected_horizon']} 日习惯差值")
                                st.caption("图里只保留当前主后验窗口下，各习惯分组相对参考组的差值，帮助快速判断哪些人工 override 更像在增益，哪些更像在拖累结果。")
                                if manual_decision_habit_chart_df.empty:
                                    st.info("当前还没有足够的习惯差值结果来生成图表。")
                                else:
                                    habit_chart_source_df = manual_decision_habit_chart_df.copy()
                                    habit_chart_source_df["差值标签"] = habit_chart_source_df["相对参考组差值"].map(
                                        lambda value: f"{value:.2%}"
                                    )
                                    manual_habit_chart = px.bar(
                                        habit_chart_source_df,
                                        x="相对参考组差值",
                                        y="习惯分组",
                                        orientation="h",
                                        text="差值标签",
                                        color="当前习惯读法",
                                        color_discrete_map={
                                            "保留较有支持": "#0F766E",
                                            "override 暂有支持": "#1D4ED8",
                                            "可能偏保守": "#D97706",
                                            "保守迹象": "#F59E0B",
                                            "可能偏宽松": "#D64545",
                                            "宽松迹象": "#DC2626",
                                            "保留增益不明": "#6B7280",
                                            "暂未显示明显问题": "#64748B",
                                            "样本有限": "#94A3B8",
                                            "可继续观察": "#475569",
                                        },
                                    )
                                    manual_habit_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    manual_habit_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=70, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(300, 110 + len(habit_chart_source_df) * 42),
                                    )
                                    manual_habit_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text=f"{manual_decision_habit_metrics['selected_horizon']} 日相对参考组平均后续收益差",
                                    )
                                    manual_habit_chart.update_yaxes(showgrid=False, title_text="习惯分组")
                                    st.plotly_chart(manual_habit_chart, use_container_width=True)

                        st.subheader("情境化习惯提示")
                        st.caption("这一层只抽取最值得优先回看的主场景 / 规则预设组合，帮助判断自己是不是在某些市场背景下更容易偏保守，或者在低证据情境里更容易 override 过多。")
                        if manual_decision_habit_context_df.empty:
                            st.info("当前主场景 / 规则情境样本仍偏少，暂时还看不清人工习惯是否在某些环境里更容易偏离系统。")
                        else:
                            st.dataframe(
                                manual_decision_habit_context_df[
                                    [
                                        "主场景",
                                        "规则预设",
                                        "样本数",
                                        "偏保守动作数",
                                        "偏宽松动作数",
                                        "平均后续收益",
                                        "正收益比例",
                                        "情境读法",
                                    ]
                                ],
                                use_container_width=True,
                                hide_index=True,
                                height=min(max(210, 110 + len(manual_decision_habit_context_df) * 35), 380),
                                column_config={
                                    "主场景": st.column_config.TextColumn("主场景", width="medium"),
                                    "规则预设": st.column_config.TextColumn("规则预设", width="small"),
                                    "样本数": st.column_config.NumberColumn("样本数", width="small"),
                                    "偏保守动作数": st.column_config.NumberColumn("偏保守动作数", width="small"),
                                    "偏宽松动作数": st.column_config.NumberColumn("偏宽松动作数", width="small"),
                                    "平均后续收益": st.column_config.TextColumn("平均后续收益", width="medium"),
                                    "正收益比例": st.column_config.TextColumn("正收益比例", width="medium"),
                                    "情境读法": st.column_config.TextColumn("情境读法", width="large"),
                                },
                            )

                        habit_note_col1, habit_note_col2, habit_note_col3 = st.columns(3, gap="medium")
                        habit_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Habit Review</div>
                                <div class="interpret-value">整体习惯</div>
                                <div class="interpret-text">{manual_decision_habit_interpretation.get("overall_text", "当前还没有足够的人工决策样本来判断你的习惯读法。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        habit_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Override Pattern</div>
                                <div class="interpret-value">保守 / 宽松</div>
                                <div class="interpret-text">{manual_decision_habit_interpretation.get("behavior_text", "当前还看不清你是偏保守还是偏宽松。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        habit_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Context Read</div>
                                <div class="interpret-value">情境差异</div>
                                <div class="interpret-text">{manual_decision_habit_interpretation.get("context_text", "当前还没有足够情境样本来判断你的人工 override 是否在哪些环境里更有效。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(manual_decision_habit_interpretation.get("horizon_text", "当前还没有足够的人工习惯后续结果来比较不同后验窗口。"))
                        st.caption(manual_decision_habit_interpretation.get("caution_text", "人工决策习惯复盘只用于研究支持与自我校准，不构成自动执行或投资建议。"))

                        st.subheader("候选池后验验证")
                        st.caption("这一层回看股票进入当前候选层或人工复核层之后，后续 5 / 10 / 20 个交易日的平均表现，用来检查这些分层是否真的有后验区分度。")
                        if candidate_posterior_stale:
                            st.caption("当前候选规则已经变化，但后验验证仍未按新规则刷新；点击上方“刷新后验与规则研究”后，这里会更新。")
                        posterior_selected_horizon = candidate_posterior_metrics["selected_horizon"]
                        posterior_metric_col1, posterior_metric_col2, posterior_metric_col3, posterior_metric_col4 = st.columns(4, gap="medium")
                        posterior_metric_col1.metric("后验有效股票数", candidate_posterior_metrics["posterior_stock_count"])
                        posterior_metric_col2.metric("后验窗口数", candidate_posterior_metrics["usable_horizon_count"], f"当前主读数 {posterior_selected_horizon} 日")
                        posterior_metric_col3.metric(
                            "候选 vs 暂缓差值",
                            format_metric_value_or_fallback(candidate_posterior_metrics["candidate_gap"], "percent", "暂不可比"),
                            f"{posterior_selected_horizon} 日平均后续收益差"
                        )
                        posterior_metric_col4.metric(
                            "人工复核 vs 暂缓差值",
                            format_metric_value_or_fallback(candidate_posterior_metrics["review_gap"], "percent", "暂不可比"),
                            f"{posterior_selected_horizon} 日平均后续收益差"
                        )
                        st.caption(
                            candidate_posterior_interpretation.get(
                                "comparison_text",
                                "当前该层暂无直接可比较说明。",
                            )
                        )
                        st.caption(
                            candidate_posterior_interpretation.get(
                                "summary_text",
                                "当前后验证据仍有限。",
                            )
                        )

                        if candidate_posterior_summary_df.empty:
                            if candidate_posterior_prepared is None:
                                st.info("当前候选规则下的后验验证还没有刷新。点击上方“刷新后验与规则研究”后，这里会更新。")
                            else:
                                st.info("当前样本末端之后没有足够的后续交易日，暂时无法生成候选池后验验证。")
                        else:
                            posterior_table_col, posterior_chart_col = st.columns([1.18, 0.92], gap="medium")
                            with posterior_table_col:
                                st.subheader("后验验证摘要表")
                                st.caption("表格会同时比较候选池分层和人工复核门在 5 / 10 / 20 个交易日后的平均后续收益与正收益率。")
                                st.dataframe(
                                    candidate_posterior_summary_df,
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(candidate_posterior_summary_df) * 35), 520),
                                )

                            with posterior_chart_col:
                                st.subheader(f"{posterior_selected_horizon} 日后验平均收益对比")
                                st.caption("图里只保留当前主后验窗口的平均后续收益，用来快速看不同层级是否真的拉开。")
                                if candidate_posterior_chart_df.empty:
                                    st.info("当前还没有足够的后验结果来生成比较图。")
                                else:
                                    candidate_posterior_chart_df["后验收益标签"] = candidate_posterior_chart_df["平均后续收益"].map(
                                        lambda value: f"{value:.2%}"
                                    )
                                    posterior_chart = px.bar(
                                        candidate_posterior_chart_df,
                                        x="平均后续收益",
                                        y="层级",
                                        color="分层体系",
                                        orientation="h",
                                        text="后验收益标签",
                                        color_discrete_map={
                                            "候选池分层": "#1D4ED8",
                                            "人工复核门": "#0F766E",
                                        },
                                    )
                                    posterior_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    posterior_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=60, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(280, 110 + len(candidate_posterior_chart_df) * 38),
                                    )
                                    posterior_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text="平均后续收益",
                                    )
                                    posterior_chart.update_yaxes(showgrid=False, title_text="层级")
                                    st.plotly_chart(posterior_chart, use_container_width=True)

                            posterior_note_col1, posterior_note_col2, posterior_note_col3 = st.columns(3, gap="medium")
                            posterior_note_col1.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Posterior Check</div>
                                    <div class="interpret-value">候选层后验</div>
                                    <div class="interpret-text">{candidate_posterior_interpretation.get("candidate_text", "当前候选层后验结果仍有限。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            posterior_note_col2.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Review Gate Check</div>
                                    <div class="interpret-value">人工复核层后验</div>
                                    <div class="interpret-text">{candidate_posterior_interpretation.get("review_text", "当前人工复核层后验结果仍有限。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            posterior_note_col3.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Across Horizons</div>
                                    <div class="interpret-value">跨窗口差异</div>
                                    <div class="interpret-text">{candidate_posterior_interpretation.get("horizon_text", "当前样本不足以形成稳定后验比较。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            st.caption(
                                candidate_posterior_interpretation.get(
                                    "boundary_text",
                                    candidate_posterior_interpretation.get(
                                        "caution_text",
                                        "当前后验证据仍有限，这里仍然只是历史样本下的研究支持层，不构成投资建议。",
                                    ),
                                )
                            )

                        st.subheader("候选池规则校准")
                        st.caption("这一层会把候选分层、人工复核门、风险闸门和持有风格这些透明规则变体拿来做受控比较，检查哪种设定在当前样本下能形成更清楚的后验分层，而不是直接依赖单一阈值。")
                        if candidate_rule_layers_stale:
                            st.caption("当前候选规则已经变化，但规则校准、稳健性和场景层仍未按新规则刷新；点击上方“刷新后验与规则研究”后，这里会更新。")
                        calibration_metric_col1, calibration_metric_col2, calibration_metric_col3, calibration_metric_col4 = st.columns(4, gap="medium")
                        calibration_metric_col1.metric("纳入比较规则数", candidate_calibration_metrics["rule_count"])
                        calibration_metric_col2.metric("有效后验规则数", candidate_calibration_metrics["comparable_rule_count"], "按 10 日候选池后验结果统计")
                        calibration_metric_col3.metric(
                            "当前相对领先规则",
                            candidate_calibration_metrics["leading_rule"] or "当前暂无",
                            candidate_calibration_metrics["chart_metric_label"],
                        )
                        calibration_metric_col4.metric(
                            "当前主比较值",
                            format_metric_value_or_fallback(
                                candidate_calibration_metrics["leading_value"],
                                "percent",
                                "暂不可比",
                            ),
                            candidate_calibration_metrics["chart_metric_label"],
                        )

                        if candidate_calibration_summary_df.empty:
                            if candidate_rule_layers_prepared is None:
                                st.info("当前规则校准还没有刷新。点击上方“刷新后验与规则研究”后，这里会更新。")
                            else:
                                st.info("当前还没有足够的横截面与后验结果来生成规则校准比较。")
                        else:
                            calibration_table_col, calibration_chart_col = st.columns([1.18, 0.92], gap="medium")
                            with calibration_table_col:
                                st.subheader("规则校准摘要表")
                                st.caption("表格会同时比较不同规则设定下的候选池规模、5/10/20 日候选池平均后续收益，以及 10 日候选层相对观察 / 暂缓层的后验差值。")
                                st.dataframe(
                                    candidate_calibration_summary_df[
                                        [
                                            "规则设定",
                                            "规则分组",
                                            "持有/退出风格",
                                            "候选池股票数",
                                            "观察池股票数",
                                            "暂不考虑股票数",
                                            "5日候选池平均后续收益",
                                            "10日候选池平均后续收益",
                                            "20日候选池平均后续收益",
                                            "10日候选池正收益率",
                                            "10日候选 vs 观察差值",
                                            "10日候选 vs 暂缓差值",
                                            "10日人工复核 vs 暂缓差值",
                                            "后验分层读数",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(candidate_calibration_summary_df) * 35), 480),
                                    column_config={
                                        "规则设定": st.column_config.TextColumn("规则设定", width="medium"),
                                        "规则分组": st.column_config.TextColumn("规则分组", width="medium"),
                                        "持有/退出风格": st.column_config.TextColumn("持有/退出风格", width="medium"),
                                        "候选池股票数": st.column_config.NumberColumn("候选池股票数", width="small"),
                                        "观察池股票数": st.column_config.NumberColumn("观察池股票数", width="small"),
                                        "暂不考虑股票数": st.column_config.NumberColumn("暂不考虑股票数", width="small"),
                                        "5日候选池平均后续收益": st.column_config.TextColumn("5日候选池平均后续收益", width="medium"),
                                        "10日候选池平均后续收益": st.column_config.TextColumn("10日候选池平均后续收益", width="medium"),
                                        "20日候选池平均后续收益": st.column_config.TextColumn("20日候选池平均后续收益", width="medium"),
                                        "10日候选池正收益率": st.column_config.TextColumn("10日候选池正收益率", width="medium"),
                                        "10日候选 vs 观察差值": st.column_config.TextColumn("10日候选 vs 观察差值", width="medium"),
                                        "10日候选 vs 暂缓差值": st.column_config.TextColumn("10日候选 vs 暂缓差值", width="medium"),
                                        "10日人工复核 vs 暂缓差值": st.column_config.TextColumn("10日人工复核 vs 暂缓差值", width="medium"),
                                        "后验分层读数": st.column_config.TextColumn("后验分层读数", width="medium"),
                                    },
                                )

                            with calibration_chart_col:
                                st.subheader("规则校准比较图")
                                st.caption(f"图里只保留当前主比较维度：{candidate_calibration_metrics['chart_metric_label']}，用来快速看不同规则设定谁的后验读数更强。")
                                if candidate_calibration_chart_df.empty:
                                    st.info("当前主比较维度还没有形成可绘制结果。")
                                else:
                                    calibration_chart = px.bar(
                                        candidate_calibration_chart_df,
                                        x="图指标",
                                        y="规则设定",
                                        orientation="h",
                                        text="图指标标签",
                                        color="后验分层读数",
                                        color_discrete_sequence=["#1D4ED8", "#0F766E", "#F59E0B", "#D64545", "#829AB1"],
                                    )
                                    calibration_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    calibration_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=60, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(280, 110 + len(candidate_calibration_chart_df) * 42),
                                    )
                                    calibration_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text=candidate_calibration_metrics["chart_metric_label"],
                                    )
                                    calibration_chart.update_yaxes(showgrid=False, title_text="规则设定")
                                    st.plotly_chart(calibration_chart, use_container_width=True)

                            calibration_note_col1, calibration_note_col2, calibration_note_col3 = st.columns(3, gap="medium")
                            calibration_note_col1.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Calibration Read</div>
                                    <div class="interpret-value">当前比较</div>
                                    <div class="interpret-text">{candidate_calibration_interpretation.get("overall_text", "当前规则校准结果仍有限。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            calibration_note_col2.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Rule Variation</div>
                                    <div class="interpret-value">规则差异</div>
                                    <div class="interpret-text">{candidate_calibration_interpretation.get("strictness_text", "当前不同规则变体之间还没有形成稳定差异。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            calibration_note_col3.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Calibration Boundary</div>
                                    <div class="interpret-value">研究边界</div>
                                    <div class="interpret-text">{candidate_calibration_interpretation.get("caution_text", "规则校准只用于研究比较，不构成投资建议。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        st.subheader("候选规则跨股票 / 跨窗口验证")
                        st.caption("这一层会把不同透明规则变体放到当前股票池的多个近期窗口里重复验证，检查哪些设定只在单一样本里看起来更强，哪些设定在跨窗口比较下仍能保持较清楚的后验分层。")
                        robustness_metric_col1, robustness_metric_col2, robustness_metric_col3, robustness_metric_col4 = st.columns(4, gap="medium")
                        robustness_metric_col1.metric("纳入比较规则数", candidate_robustness_metrics["rule_count"])
                        robustness_metric_col2.metric("比较窗口数", candidate_robustness_metrics["evaluation_window_count"], "基于多个近期终点窗口")
                        robustness_metric_col3.metric(
                            "当前相对稳健规则",
                            candidate_robustness_metrics["leading_rule"] or "当前暂无",
                            candidate_robustness_metrics["chart_metric_label"],
                        )
                        robustness_metric_col4.metric(
                            "当前主稳健性值",
                            format_metric_value_or_fallback(
                                candidate_robustness_metrics["leading_value"],
                                "percent",
                                "暂不可比",
                            ),
                            candidate_robustness_metrics["chart_metric_label"],
                        )

                        if candidate_robustness_summary_df.empty:
                            if candidate_rule_layers_prepared is None:
                                st.info("当前规则稳健性验证还没有刷新。点击上方“刷新后验与规则研究”后，这里会更新。")
                            else:
                                st.info("当前还没有足够的多窗口后验结果来生成规则稳健性验证。")
                        else:
                            robustness_table_col, robustness_chart_col = st.columns([1.18, 0.92], gap="medium")
                            with robustness_table_col:
                                st.subheader("规则稳健性摘要表")
                                st.caption("表格会按规则设定并排展示：在多个近期窗口里有多少股票真正形成可比后验、候选层平均后验收益、候选 vs 暂缓平均差值，以及这些差值出现为正的次数。")
                                st.dataframe(
                                    candidate_robustness_summary_df[
                                        [
                                            "规则设定",
                                            "规则分组",
                                            "持有/退出风格",
                                            "纳入比较股票数",
                                            "有效比较窗口数",
                                            "平均候选池股票数",
                                            "候选层平均后验收益",
                                            "候选 vs 暂缓平均后验差值",
                                            "正后验差值次数",
                                            "候选层正收益率",
                                            "人工复核 vs 暂缓平均差值",
                                            "后验稳健性等级",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(candidate_robustness_summary_df) * 35), 480),
                                    column_config={
                                        "规则设定": st.column_config.TextColumn("规则设定", width="medium"),
                                        "规则分组": st.column_config.TextColumn("规则分组", width="medium"),
                                        "持有/退出风格": st.column_config.TextColumn("持有/退出风格", width="medium"),
                                        "纳入比较股票数": st.column_config.NumberColumn("纳入比较股票数", width="small"),
                                        "有效比较窗口数": st.column_config.NumberColumn("有效比较窗口数", width="small"),
                                        "平均候选池股票数": st.column_config.TextColumn("平均候选池股票数", width="small"),
                                        "候选层平均后验收益": st.column_config.TextColumn("候选层平均后验收益", width="medium"),
                                        "候选 vs 暂缓平均后验差值": st.column_config.TextColumn("候选 vs 暂缓平均后验差值", width="medium"),
                                        "正后验差值次数": st.column_config.NumberColumn("正后验差值次数", width="small"),
                                        "候选层正收益率": st.column_config.TextColumn("候选层正收益率", width="medium"),
                                        "人工复核 vs 暂缓平均差值": st.column_config.TextColumn("人工复核 vs 暂缓平均差值", width="medium"),
                                        "后验稳健性等级": st.column_config.TextColumn("后验稳健性等级", width="medium"),
                                    },
                                )

                            with robustness_chart_col:
                                st.subheader("规则稳健性比较图")
                                st.caption(f"图里只保留当前主稳健性维度：{candidate_robustness_metrics['chart_metric_label']}，用来快速看哪组规则在多个窗口下更稳。")
                                if candidate_robustness_chart_df.empty:
                                    st.info("当前主稳健性维度还没有形成可绘制结果。")
                                else:
                                    robustness_chart = px.bar(
                                        candidate_robustness_chart_df,
                                        x="图指标",
                                        y="规则设定",
                                        orientation="h",
                                        text="图指标标签",
                                        color="后验稳健性等级",
                                        color_discrete_sequence=["#1D4ED8", "#0F766E", "#F59E0B", "#D64545", "#829AB1"],
                                    )
                                    robustness_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    robustness_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=60, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(280, 110 + len(candidate_robustness_chart_df) * 42),
                                    )
                                    robustness_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text=candidate_robustness_metrics["chart_metric_label"],
                                    )
                                    robustness_chart.update_yaxes(showgrid=False, title_text="规则设定")
                                    st.plotly_chart(robustness_chart, use_container_width=True)

                            robustness_note_col1, robustness_note_col2, robustness_note_col3 = st.columns(3, gap="medium")
                            robustness_note_col1.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Robustness Read</div>
                                    <div class="interpret-value">当前稳健性</div>
                                    <div class="interpret-text">{candidate_robustness_interpretation.get("overall_text", "当前规则稳健性结果仍有限。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            robustness_note_col2.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Rule Variation</div>
                                    <div class="interpret-value">规则差异</div>
                                    <div class="interpret-text">{candidate_robustness_interpretation.get("strictness_text", "当前不同规则变体之间还没有形成稳定稳健性差异。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            robustness_note_col3.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Robustness Boundary</div>
                                    <div class="interpret-value">研究边界</div>
                                    <div class="interpret-text">{candidate_robustness_interpretation.get("caution_text", "规则稳健性验证只用于研究比较，不构成投资建议。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        st.subheader("规则适用场景")
                        st.caption("这一层会用简单的趋势环境与波动环境标签，帮助判断不同候选规则更像适合什么样的样本条件，而不是只看单一总体领先结果。")
                        context_metric_col1, context_metric_col2, context_metric_col3, context_metric_col4 = st.columns(4, gap="medium")
                        context_metric_col1.metric("纳入比较规则数", candidate_context_metrics["rule_count"])
                        context_metric_col2.metric("已识别场景数", candidate_context_metrics["context_count"], "趋势环境 + 波动环境")
                        context_metric_col3.metric(
                            "当前相对合适规则",
                            candidate_context_metrics["leading_rule"] or "当前暂无",
                            candidate_context_metrics.get("context_label")
                            or candidate_context_metrics["leading_context"]
                            or "当前主场景",
                        )
                        context_metric_col4.metric(
                            "当前主场景读数",
                            format_metric_value_or_fallback(
                                candidate_context_metrics["leading_value"],
                                "percent",
                                "暂不可比",
                            ),
                            candidate_context_metrics["chart_metric_label"],
                        )

                        if candidate_context_summary_df.empty:
                            if candidate_rule_layers_prepared is None:
                                st.info("当前规则适用场景还没有刷新。点击上方“刷新后验与规则研究”后，这里会更新。")
                            else:
                                st.info("当前还没有足够的场景化后验结果来生成规则适用场景比较。")
                        else:
                            context_table_col, context_chart_col = st.columns([1.18, 0.92], gap="medium")
                            with context_table_col:
                                st.subheader("规则场景摘要表")
                                st.caption("表格会同时比较趋势环境（上行 / 震荡 / 下行）和波动环境（高波动 / 低波动）下，不同规则的候选层后验表现与候选 vs 暂缓差值。")
                                st.dataframe(
                                    candidate_context_summary_df[
                                        [
                                            "规则设定",
                                            "规则分组",
                                            "持有/退出风格",
                                            "场景类型",
                                            "场景标签",
                                            "纳入比较股票数",
                                            "有效后验窗口数",
                                            "候选层平均后验收益",
                                            "候选 vs 暂缓平均后验差值",
                                            "正后验差值次数",
                                            "候选层正收益率",
                                            "场景读数",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(candidate_context_summary_df) * 35), 520),
                                    column_config={
                                        "规则设定": st.column_config.TextColumn("规则设定", width="medium"),
                                        "规则分组": st.column_config.TextColumn("规则分组", width="medium"),
                                        "持有/退出风格": st.column_config.TextColumn("持有/退出风格", width="medium"),
                                        "场景类型": st.column_config.TextColumn("场景类型", width="small"),
                                        "场景标签": st.column_config.TextColumn("场景标签", width="small"),
                                        "纳入比较股票数": st.column_config.NumberColumn("纳入比较股票数", width="small"),
                                        "有效后验窗口数": st.column_config.NumberColumn("有效后验窗口数", width="small"),
                                        "候选层平均后验收益": st.column_config.TextColumn("候选层平均后验收益", width="medium"),
                                        "候选 vs 暂缓平均后验差值": st.column_config.TextColumn("候选 vs 暂缓平均后验差值", width="medium"),
                                        "正后验差值次数": st.column_config.NumberColumn("正后验差值次数", width="small"),
                                        "候选层正收益率": st.column_config.TextColumn("候选层正收益率", width="medium"),
                                        "场景读数": st.column_config.TextColumn("场景读数", width="medium"),
                                    },
                                )

                            with context_chart_col:
                                st.subheader("规则场景比较图")
                                st.caption(f"图里优先突出趋势环境下的当前主比较维度：{candidate_context_metrics['chart_metric_label']}；如果趋势环境结果不足，则会退回到可比较的其他场景。")
                                if candidate_context_chart_df.empty:
                                    st.info("当前主场景维度还没有形成可绘制结果。")
                                else:
                                    context_chart = px.bar(
                                        candidate_context_chart_df,
                                        x="图指标",
                                        y="规则设定",
                                        color="场景标签",
                                        orientation="h",
                                        text="图指标标签",
                                        barmode="group",
                                    )
                                    context_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    context_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=70, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(300, 110 + len(candidate_context_chart_df["规则设定"].unique()) * 62),
                                    )
                                    context_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text=candidate_context_metrics["chart_metric_label"],
                                    )
                                    context_chart.update_yaxes(showgrid=False, title_text="规则设定")
                                    st.plotly_chart(context_chart, use_container_width=True)

                            context_note_col1, context_note_col2, context_note_col3 = st.columns(3, gap="medium")
                            context_note_col1.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Context Read</div>
                                    <div class="interpret-value">当前场景</div>
                                    <div class="interpret-text">{candidate_context_interpretation.get("overall_text", "当前规则场景结果仍有限。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            context_note_col2.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Trend vs Volatility</div>
                                    <div class="interpret-value">场景差异</div>
                                    <div class="interpret-text">{candidate_context_interpretation.get("context_text", "当前趋势环境与波动环境之间还没有形成清楚差异。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            context_note_col3.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Context Boundary</div>
                                    <div class="interpret-value">研究边界</div>
                                    <div class="interpret-text">{candidate_context_interpretation.get("caution_text", "规则适用场景只用于研究比较，不构成投资建议。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        st.subheader("滚动研究回放 / 伪实时验证")
                        st.caption("这一层会把当前候选池与人工复核流程放到多个历史研究日上做轻量回放：每到一个研究日，只使用当时可见的数据生成分层，再观察后续 5 / 10 / 20 个交易日发生了什么。")
                        replay_control_col1, replay_control_col2, replay_control_col3, replay_control_col4 = st.columns([1.0, 1.2, 1.0, 2.0], gap="medium")
                        replay_step_options = {
                            "每5个交易日": 5,
                            "每10个交易日": 10,
                            "每20个交易日": 20,
                        }
                        replay_coverage_options = {
                            "标准覆盖（最近8个研究日）": 8,
                            "扩展覆盖（最近16个研究日）": 16,
                            "增强覆盖（最近24个研究日）": 24,
                        }
                        selected_replay_step_label = replay_control_col1.selectbox(
                            "回放步长",
                            options=list(replay_step_options.keys()),
                            index=1,
                            key="candidate_replay_step_label",
                        )
                        selected_replay_coverage_label = replay_control_col2.selectbox(
                            "覆盖范围",
                            options=list(replay_coverage_options.keys()),
                            index=0,
                            key="candidate_replay_coverage_label",
                        )
                        st.session_state["active_replay_view"] = f"{selected_replay_step_label} · {selected_replay_coverage_label}"
                        replay_step = replay_step_options[selected_replay_step_label]
                        replay_max_dates = replay_coverage_options[selected_replay_coverage_label]
                        run_candidate_replay = replay_control_col3.button(
                            "运行滚动回放",
                            key="run_candidate_replay",
                            use_container_width=True,
                        )
                        replay_control_col4.caption(
                            f"当前会按 {selected_replay_step_label} 抽取研究日，并最多回放最近 {replay_max_dates} 个研究日；如果你改了候选规则、排序口径或研究样本，请点击上面的按钮重新运行。"
                        )

                        candidate_replay_signature = build_candidate_replay_signature(
                            candidate_deep_signature,
                            replay_step,
                            replay_max_dates,
                        )
                        candidate_replay_prepared = None
                        cached_replay_signature = st.session_state.get("candidate_replay_signature")
                        if (
                            cached_replay_signature == candidate_replay_signature
                            and st.session_state.get("candidate_replay_cache") is not None
                        ):
                            candidate_replay_prepared = st.session_state["candidate_replay_cache"]
                        elif run_candidate_replay:
                            st.session_state["requested_workspace_layer"] = "横截面研究"
                            st.session_state["active_research_section"] = "滚动研究回放 / 伪实时验证"
                            st.session_state["active_result_subpage"] = "滚动研究回放 / 伪实时验证"
                            st.session_state["active_replay_view"] = f"{selected_replay_step_label} · {selected_replay_coverage_label}"
                            replay_compute_start = time.perf_counter()
                            candidate_replay_service_result = run_replay_workflow_service(
                                build_replay_workflow_request(
                                    {
                                        "data_source": active_data_source,
                                        "uploaded_df": active_uploaded_df,
                                        "ticker_list": active_ticker_list,
                                        "start_date": active_start_date,
                                        "end_date": active_end_date,
                                        "primary_model_name": primary_model_name,
                                        "primary_strategy_mode": primary_strategy_mode,
                                        "primary_strategy_label": primary_strategy_label,
                                        "trade_cost_rate": trade_cost_rate,
                                        "slippage_rate": slippage_rate,
                                        "robustness_window_count": robustness_window_count,
                                        "validation_mode": robustness_validation_mode,
                                        "feature_columns": selected_feature_columns,
                                        "selected_ranking_metric": selected_ranking_metric,
                                        "ranking_sort_ascending": ranking_sort_ascending,
                                        "current_rule_preset": selected_candidate_preset,
                                        "current_rule_config": candidate_rule_config,
                                        "replay_step": replay_step,
                                        "max_replay_dates": replay_max_dates,
                                    }
                                )
                            )
                            candidate_replay_prepared = candidate_replay_service_result[
                                "raw_result"
                            ]["replay_prepared"]
                            analysis_perf_metrics["candidate_replay_seconds"] = round(
                                time.perf_counter() - replay_compute_start, 3
                            )
                            st.session_state["candidate_replay_cache"] = candidate_replay_prepared
                            st.session_state["candidate_replay_signature"] = candidate_replay_signature
                            st.session_state["analysis_perf_metrics"] = analysis_perf_metrics

                        candidate_replay_stale = (
                            st.session_state.get("candidate_replay_signature") is not None
                            and st.session_state.get("candidate_replay_signature") != candidate_replay_signature
                        )
                        if candidate_replay_prepared is None:
                            candidate_replay_timeline_df = pd.DataFrame()
                            candidate_replay_tier_summary_df = pd.DataFrame()
                            candidate_replay_chart_df = pd.DataFrame()
                            candidate_replay_scorecard_df = pd.DataFrame()
                            candidate_replay_scorecard_chart_df = pd.DataFrame()
                            candidate_replay_metrics = {
                                "replay_date_count": 0,
                                "candidate_appearance_count": 0,
                                "review_ready_appearance_count": 0,
                                "repeated_candidate_stock_count": 0,
                                "positive_candidate_gap_count": 0,
                                "selected_horizon": 10,
                                "candidate_gap": pd.NA,
                                "review_gap": pd.NA,
                            }
                            candidate_replay_scorecard_metrics = {
                                "effectiveness_label": "当前工作流后验证据仍有限",
                                "candidate_positive_horizon_count": 0,
                                "review_positive_horizon_count": 0,
                                "best_horizon_label": "当前无可比较窗口",
                                "candidate_best_gap": pd.NA,
                                "review_best_gap": pd.NA,
                            }
                            candidate_replay_evidence_df = pd.DataFrame()
                            candidate_replay_evidence_thickening_df = pd.DataFrame()
                            candidate_replay_evidence_thickening_chart_df = pd.DataFrame()
                            candidate_replay_accumulation_df = pd.DataFrame()
                            candidate_replay_accumulation_chart_df = pd.DataFrame()
                            candidate_replay_evidence_metrics = {
                                "overall_label": "证据偏弱",
                                "strong_system_count": 0,
                                "medium_system_count": 0,
                                "weak_system_count": 0,
                                "limited_sample_system_count": 0,
                            }
                            candidate_replay_evidence_thickening_metrics = {
                                "overall_label": "证据仍薄",
                                "total_replay_dates_used": 0,
                                "valid_posterior_date_count": 0,
                                "candidate_high_tier_sample_count": 0,
                                "review_high_tier_sample_count": 0,
                                "candidate_high_tier_effective_coverage": pd.NA,
                                "review_high_tier_effective_coverage": pd.NA,
                                "candidate_comparable_window_count": 0,
                                "review_comparable_window_count": 0,
                                "candidate_positive_gap_window_ratio": pd.NA,
                                "review_positive_gap_window_ratio": pd.NA,
                            }
                            candidate_replay_accumulation_metrics = {
                                "coverage_label": "覆盖仍少",
                                "effective_posterior_date_count": 0,
                                "candidate_total_samples": 0,
                                "review_total_samples": 0,
                                "candidate_high_tier_sample_count": 0,
                                "review_high_tier_sample_count": 0,
                                "candidate_gap": pd.NA,
                                "review_gap": pd.NA,
                            }
                            candidate_replay_interpretation = {
                                "overall_text": "当前滚动研究回放尚未运行。",
                                "breadth_text": "点击“运行滚动回放”后，这里会回看候选名字是重复出现还是持续切换。",
                                "horizon_text": "运行滚动回放后，这里会比较短期和更长后验窗口是否一致。",
                                "caution_text": "滚动研究回放只用于历史研究验证，不构成投资建议。",
                            }
                            candidate_replay_scorecard_interpretation = {
                                "overall_text": "当前还没有可用于形成工作流总评的回放结果。",
                                "candidate_text": "回放积累起来后，这里会帮助判断候选层是否真的在历史研究日里带来后验区分。",
                                "review_text": "回放积累起来后，这里会帮助判断人工复核门是否带来额外过滤价值。",
                                "horizon_text": "当前还没有足够的回放结果来比较 5 / 10 / 20 日差异。",
                                "caution_text": "回放效果总评只用于历史研究验证，不构成投资建议。",
                            }
                            candidate_replay_scorecard_summary_text = "当前回放样本不足，暂无法生成工作流总评表。"
                            candidate_replay_evidence_interpretation = {
                                "overall_text": "当前回放样本仍不足以支持更强的证据判断。",
                                "candidate_text": "当前还没有足够的候选层高低层样本来判断后验证据是否扎实。",
                                "review_text": "当前还没有足够的人工复核层样本来判断额外过滤价值是否可靠。",
                                "horizon_text": "当前还没有足够的回放结果来比较证据在不同后验窗口中的稳定性。",
                                "caution_text": "证据强弱判断只用于研究支持，不构成投资建议。",
                            }
                            candidate_replay_evidence_summary_text = "当前回放样本不足，暂无法形成稳定的证据强弱判断。"
                            candidate_replay_evidence_thickening_interpretation = {
                                "overall_text": "当前回放覆盖仍薄，证据增厚摘要暂时不可读。",
                                "candidate_text": "当前候选高层样本仍偏少，候选层是否真的在变厚还看不清。",
                                "review_text": "当前人工复核高层样本仍偏少，复核门增益是否真的在变厚还看不清。",
                                "coverage_text": "等更多有效后验日期累积起来后，这里会判断证据是在变厚，还是扩大覆盖后反而转弱。",
                                "caution_text": "证据增厚判断只用于研究支持，不构成投资建议。",
                            }
                            candidate_replay_evidence_thickening_summary_text = "当前回放样本不足，暂无法形成证据增厚摘要表。"
                            candidate_replay_accumulation_interpretation = {
                                "overall_text": "当前回放覆盖仍偏小，暂时还不能从更广历史区间里判断这套流程是否稳定有效。",
                                "candidate_text": "当前还没有足够的候选层累积样本来判断候选层优势是不是只来自少数日期。",
                                "review_text": "当前还没有足够的人工复核层累积样本来判断复核门增益是否持续存在。",
                                "coverage_text": "当前样本仍不足以支持更广的后验证据累积阅读。",
                                "caution_text": "证据累积阅读只用于历史研究验证，不构成投资建议。",
                            }
                            candidate_replay_accumulation_summary_text = "当前回放覆盖仍偏小，暂无法形成更广后验证据累积读法。"
                        else:
                            candidate_replay_payload = (
                                candidate_replay_prepared
                                if isinstance(candidate_replay_prepared, dict)
                                else {}
                            )
                            candidate_replay_timeline_df = candidate_replay_payload.get("timeline_display_df", pd.DataFrame())
                            candidate_replay_tier_summary_df = candidate_replay_payload.get("tier_summary_display_df", pd.DataFrame())
                            candidate_replay_chart_df = candidate_replay_payload.get("chart_df", pd.DataFrame())
                            candidate_replay_scorecard_df = candidate_replay_payload.get("scorecard_display_df", pd.DataFrame())
                            candidate_replay_scorecard_chart_df = candidate_replay_payload.get("scorecard_chart_df", pd.DataFrame())
                            candidate_replay_evidence_df = candidate_replay_payload.get("evidence_display_df", pd.DataFrame())
                            candidate_replay_evidence_thickening_df = candidate_replay_payload.get(
                                "evidence_thickening_display_df", pd.DataFrame()
                            )
                            candidate_replay_evidence_thickening_chart_df = candidate_replay_payload.get(
                                "evidence_thickening_chart_df", pd.DataFrame()
                            )
                            candidate_replay_accumulation_df = candidate_replay_payload.get("accumulation_display_df", pd.DataFrame())
                            candidate_replay_accumulation_chart_df = candidate_replay_payload.get("accumulation_chart_df", pd.DataFrame())
                            candidate_replay_metrics = candidate_replay_payload.get(
                                "metrics",
                                {
                                    "replay_date_count": 0,
                                    "candidate_appearance_count": 0,
                                    "review_ready_appearance_count": 0,
                                    "repeated_candidate_stock_count": 0,
                                    "positive_candidate_gap_count": 0,
                                    "selected_horizon": 10,
                                    "candidate_gap": pd.NA,
                                    "review_gap": pd.NA,
                                    "effective_posterior_date_count": 0,
                                },
                            )
                            candidate_replay_scorecard_metrics = candidate_replay_payload.get(
                                "scorecard_metrics",
                                {
                                    "effectiveness_label": "当前工作流后验证据仍有限",
                                    "candidate_positive_horizon_count": 0,
                                    "review_positive_horizon_count": 0,
                                    "best_horizon_label": "当前无可比较窗口",
                                    "candidate_best_gap": pd.NA,
                                    "review_best_gap": pd.NA,
                                },
                            )
                            candidate_replay_evidence_metrics = candidate_replay_payload.get(
                                "evidence_metrics",
                                {
                                    "overall_label": "证据偏弱",
                                    "strong_system_count": 0,
                                    "medium_system_count": 0,
                                    "weak_system_count": 0,
                                    "limited_sample_system_count": 0,
                                },
                            )
                            candidate_replay_evidence_thickening_metrics = candidate_replay_payload.get(
                                "evidence_thickening_metrics",
                                {
                                    "overall_label": "证据仍薄",
                                    "total_replay_dates_used": 0,
                                    "valid_posterior_date_count": 0,
                                    "candidate_high_tier_sample_count": 0,
                                    "review_high_tier_sample_count": 0,
                                    "candidate_high_tier_effective_coverage": pd.NA,
                                    "review_high_tier_effective_coverage": pd.NA,
                                    "candidate_comparable_window_count": 0,
                                    "review_comparable_window_count": 0,
                                    "candidate_positive_gap_window_ratio": pd.NA,
                                    "review_positive_gap_window_ratio": pd.NA,
                                },
                            )
                            candidate_replay_accumulation_metrics = candidate_replay_payload.get(
                                "accumulation_metrics",
                                {
                                    "coverage_label": "覆盖仍少",
                                    "effective_posterior_date_count": 0,
                                    "candidate_total_samples": 0,
                                    "review_total_samples": 0,
                                    "candidate_high_tier_sample_count": 0,
                                    "review_high_tier_sample_count": 0,
                                    "candidate_gap": pd.NA,
                                    "review_gap": pd.NA,
                                },
                            )
                            candidate_replay_interpretation = candidate_replay_payload.get(
                                "interpretation",
                                {
                                    "overall_text": "当前滚动研究回放结果仍有限。",
                                    "breadth_text": "当前还看不清候选名字是在重复还是持续切换。",
                                    "horizon_text": "当前回放窗口仍不足以形成稳定判断。",
                                    "caution_text": "滚动研究回放只用于历史研究验证，不构成投资建议。",
                                },
                            )
                            candidate_replay_scorecard_interpretation = candidate_replay_payload.get(
                                "scorecard_interpretation",
                                {
                                    "overall_text": "当前工作流后验证据仍有限。",
                                    "candidate_text": "当前无有效后验分层结果。",
                                    "review_text": "当前人工复核层暂无稳定可比较结果。",
                                    "horizon_text": "当前还没有足够的回放结果来比较 5 / 10 / 20 日差异。",
                                    "caution_text": "回放效果总评只用于历史研究验证，不构成投资建议。",
                                },
                            )
                            candidate_replay_scorecard_summary_text = candidate_replay_payload.get(
                                "scorecard_summary_text",
                                "当前工作流后验证据仍有限。",
                            )
                            candidate_replay_evidence_interpretation = candidate_replay_payload.get(
                                "evidence_interpretation",
                                {
                                    "overall_text": "当前工作流后验结果仍偏脆弱，更多只能理解为早期研究线索。",
                                    "candidate_text": "当前还需要更多候选层高低层样本来验证候选层优势是否扎实。",
                                    "review_text": "当前还需要更多人工复核层样本来验证复核门是否真的带来额外过滤价值。",
                                    "horizon_text": "当前还需要更多回放窗口来比较证据在 5 / 10 / 20 日里的稳定性。",
                                    "caution_text": "证据强弱判断只用于研究支持，不构成投资建议。",
                                },
                            )
                            candidate_replay_evidence_summary_text = candidate_replay_payload.get(
                                "evidence_summary_text",
                                "当前工作流后验证据仍有限。",
                            )
                            candidate_replay_evidence_thickening_interpretation = candidate_replay_payload.get(
                                "evidence_thickening_interpretation",
                                {
                                    "overall_text": "当前回放覆盖仍薄，证据增厚摘要暂时不可读。",
                                    "candidate_text": "当前候选高层样本仍偏少，候选层是否真的在变厚还看不清。",
                                    "review_text": "当前人工复核高层样本仍偏少，复核门增益是否真的在变厚还看不清。",
                                    "coverage_text": "等更多有效后验日期累积起来后，这里会判断证据是在变厚，还是扩大覆盖后反而转弱。",
                                    "caution_text": "证据增厚判断只用于研究支持，不构成投资建议。",
                                },
                            )
                            candidate_replay_evidence_thickening_summary_text = candidate_replay_payload.get(
                                "evidence_thickening_summary_text",
                                "当前回放样本不足，暂无法形成证据增厚摘要表。",
                            )
                            candidate_replay_accumulation_interpretation = candidate_replay_payload.get(
                                "accumulation_interpretation",
                                {
                                    "overall_text": "当前回放覆盖仍偏小，暂时还不能从更广历史区间里判断这套流程是否稳定有效。",
                                    "candidate_text": "当前还没有足够的候选层累积样本来判断候选层优势是不是只来自少数日期。",
                                    "review_text": "当前还没有足够的人工复核层累积样本来判断复核门增益是否持续存在。",
                                    "coverage_text": "当前样本仍不足以支持更广的后验证据累积阅读。",
                                    "caution_text": "证据累积阅读只用于历史研究验证，不构成投资建议。",
                                },
                            )
                            candidate_replay_accumulation_summary_text = candidate_replay_payload.get(
                                "accumulation_summary_text",
                                "当前回放覆盖仍偏小，暂无法形成更广后验证据累积读法。",
                            )

                        if candidate_replay_stale:
                            st.caption("当前候选规则或研究样本已经变化，但滚动回放仍未按新设定刷新；点击上方“运行滚动回放”后，这里会更新。")

                        replay_metric_col1, replay_metric_col2, replay_metric_col3, replay_metric_col4 = st.columns(4, gap="medium")
                        replay_metric_col1.metric("回放研究日数", candidate_replay_metrics["replay_date_count"], selected_replay_step_label)
                        replay_metric_col2.metric("候选出现次数", candidate_replay_metrics["candidate_appearance_count"])
                        replay_metric_col3.metric("可人工复核出现次数", candidate_replay_metrics["review_ready_appearance_count"])
                        replay_metric_col4.metric(
                            "重复候选股票数",
                            candidate_replay_metrics["repeated_candidate_stock_count"],
                            f"10日候选优势 {candidate_replay_metrics['positive_candidate_gap_count']} 次",
                        )

                        if candidate_replay_timeline_df.empty:
                            if candidate_replay_prepared is None:
                                st.info("当前滚动研究回放还没有运行。点击上方“运行滚动回放”后，这里会展示多个历史研究日上的候选与人工复核结果。")
                            else:
                                st.info("当前样本区间、股票池或后续交易日不足，暂时还不能形成可读的滚动研究回放。")
                        else:
                            replay_table_col, replay_chart_col = st.columns([1.18, 0.92], gap="medium")
                            with replay_table_col:
                                st.subheader("回放结果表")
                                st.caption("表格会按回放研究日展示：当时形成了多少候选池和人工复核对象，以及它们在 5 / 10 / 20 个交易日后的平均表现。")
                                st.dataframe(
                                    candidate_replay_timeline_df[
                                        [
                                            "回放日期",
                                            "候选池股票数",
                                            "观察池股票数",
                                            "暂不考虑股票数",
                                            "可人工复核数",
                                            "需谨慎复核数",
                                            "当前暂缓数",
                                            "当前优先关注股票",
                                            "5日候选池平均后续收益",
                                            "10日候选池平均后续收益",
                                            "20日候选池平均后续收益",
                                            "10日可人工复核平均后续收益",
                                            "10日候选 vs 暂缓差值",
                                            "10日人工复核 vs 暂缓差值",
                                            "回放后验结论",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(240, 110 + len(candidate_replay_timeline_df) * 35), 520),
                                    column_config={
                                        "回放日期": st.column_config.TextColumn("回放日期", width="small"),
                                        "候选池股票数": st.column_config.NumberColumn("候选池股票数", width="small"),
                                        "观察池股票数": st.column_config.NumberColumn("观察池股票数", width="small"),
                                        "暂不考虑股票数": st.column_config.NumberColumn("暂不考虑股票数", width="small"),
                                        "可人工复核数": st.column_config.NumberColumn("可人工复核数", width="small"),
                                        "需谨慎复核数": st.column_config.NumberColumn("需谨慎复核数", width="small"),
                                        "当前暂缓数": st.column_config.NumberColumn("当前暂缓数", width="small"),
                                        "当前优先关注股票": st.column_config.TextColumn("当前优先关注股票", width="small"),
                                        "5日候选池平均后续收益": st.column_config.TextColumn("5日候选池平均后续收益", width="medium"),
                                        "10日候选池平均后续收益": st.column_config.TextColumn("10日候选池平均后续收益", width="medium"),
                                        "20日候选池平均后续收益": st.column_config.TextColumn("20日候选池平均后续收益", width="medium"),
                                        "10日可人工复核平均后续收益": st.column_config.TextColumn("10日可人工复核平均后续收益", width="medium"),
                                        "10日候选 vs 暂缓差值": st.column_config.TextColumn("10日候选 vs 暂缓差值", width="medium"),
                                        "10日人工复核 vs 暂缓差值": st.column_config.TextColumn("10日人工复核 vs 暂缓差值", width="medium"),
                                        "回放后验结论": st.column_config.TextColumn("回放后验结论", width="large"),
                                    },
                                )

                            with replay_chart_col:
                                replay_selected_horizon = candidate_replay_metrics["selected_horizon"]
                                st.subheader(f"{replay_selected_horizon} 日回放后验层级对比")
                                st.caption("图里把多个回放研究日合在一起，比较候选层和人工复核层在当前主后验窗口下的平均后续收益。")
                                if candidate_replay_chart_df.empty:
                                    st.info("当前还没有足够的回放后验结果来生成层级比较图。")
                                else:
                                    replay_chart_source_df = candidate_replay_chart_df.copy()
                                    replay_chart_source_df["回放收益标签"] = replay_chart_source_df["平均后续收益"].map(
                                        lambda value: f"{value:.2%}"
                                    )
                                    replay_chart = px.bar(
                                        replay_chart_source_df,
                                        x="平均后续收益",
                                        y="层级",
                                        color="分层体系",
                                        orientation="h",
                                        text="回放收益标签",
                                        color_discrete_map={
                                            "候选池分层": "#1D4ED8",
                                            "人工复核门": "#0F766E",
                                        },
                                    )
                                    replay_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    replay_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=70, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(300, 110 + len(replay_chart_source_df) * 38),
                                    )
                                    replay_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text="平均后续收益",
                                    )
                                    replay_chart.update_yaxes(showgrid=False, title_text="层级")
                                    st.plotly_chart(replay_chart, use_container_width=True)

                            if not candidate_replay_tier_summary_df.empty:
                                st.subheader("回放后验层级摘要表")
                                st.caption("这张摘要表更适合看多个回放研究日合并后，不同层级在 5 / 10 / 20 个交易日上的平均后续收益和正收益率。")
                                st.dataframe(
                                    candidate_replay_tier_summary_df[
                                        [
                                            "分层体系",
                                            "层级",
                                            "后验天数",
                                            "回放日期数",
                                            "回放样本数",
                                            "平均后续收益",
                                            "正收益比例",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(candidate_replay_tier_summary_df) * 35), 480),
                                    column_config={
                                        "分层体系": st.column_config.TextColumn("分层体系", width="medium"),
                                        "层级": st.column_config.TextColumn("层级", width="medium"),
                                        "后验天数": st.column_config.NumberColumn("后验天数", width="small"),
                                        "回放日期数": st.column_config.NumberColumn("回放日期数", width="small"),
                                        "回放样本数": st.column_config.NumberColumn("回放样本数", width="small"),
                                        "平均后续收益": st.column_config.TextColumn("平均后续收益", width="medium"),
                                        "正收益比例": st.column_config.TextColumn("正收益比例", width="medium"),
                                    },
                                )

                            replay_note_col1, replay_note_col2, replay_note_col3 = st.columns(3, gap="medium")
                            replay_note_col1.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Replay Read</div>
                                    <div class="interpret-value">当前回放</div>
                                    <div class="interpret-text">{candidate_replay_interpretation.get("overall_text", "当前滚动研究回放结果仍有限。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            replay_note_col2.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Recurring Names</div>
                                    <div class="interpret-value">候选重复性</div>
                                    <div class="interpret-text">{candidate_replay_interpretation.get("breadth_text", "当前还看不清候选名字是在重复还是持续切换。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            replay_note_col3.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Across Horizons</div>
                                    <div class="interpret-value">窗口差异</div>
                                    <div class="interpret-text">{candidate_replay_interpretation.get("horizon_text", "当前回放窗口仍不足以形成稳定判断。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            st.caption(
                                candidate_replay_interpretation.get(
                                    "caution_text",
                                    "滚动研究回放只用于历史研究验证，不构成投资建议。",
                                )
                            )

                        st.subheader("回放效果总评")
                        st.caption("这一层会把多个回放研究日合并起来，直接判断候选池和人工复核门是否真的在历史回放里形成了有用的后验分层。")
                        scorecard_metric_col1, scorecard_metric_col2, scorecard_metric_col3, scorecard_metric_col4 = st.columns(4, gap="medium")
                        scorecard_metric_col1.metric(
                            "工作流总评",
                            candidate_replay_scorecard_metrics["effectiveness_label"],
                        )
                        scorecard_metric_col2.metric(
                            "候选层正向窗口数",
                            candidate_replay_scorecard_metrics["candidate_positive_horizon_count"],
                            "5 / 10 / 20 日里高层领先的窗口数",
                        )
                        scorecard_metric_col3.metric(
                            "人工复核正向窗口数",
                            candidate_replay_scorecard_metrics["review_positive_horizon_count"],
                            "可人工复核相对当前暂缓领先的窗口数",
                        )
                        scorecard_metric_col4.metric(
                            "当前最佳窗口",
                            candidate_replay_scorecard_metrics["best_horizon_label"],
                        )
                        st.caption(candidate_replay_scorecard_summary_text)

                        if candidate_replay_scorecard_df.empty:
                            st.info("当前还没有足够的回放层级结果来形成工作流总评。先运行滚动回放，再看这里的工作流有效性汇总。")
                        else:
                            scorecard_table_col, scorecard_chart_col = st.columns([1.18, 0.92], gap="medium")
                            with scorecard_table_col:
                                st.subheader("工作流有效性摘要表")
                                st.caption("表格会把候选池分层和人工复核门按 5 / 10 / 20 日分别汇总，便于直接比较高层级是否真的跑赢中低层。")
                                st.dataframe(
                                    candidate_replay_scorecard_df[
                                        [
                                            "分层体系",
                                            "后验天数",
                                            "高层级",
                                            "高层样本数",
                                            "高层平均后续收益",
                                            "中间层平均后续收益",
                                            "低层平均后续收益",
                                            "高层正收益比例",
                                            "高层 vs 中间差值",
                                            "高层 vs 低层差值",
                                            "后验分层读数",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(candidate_replay_scorecard_df) * 35), 480),
                                    column_config={
                                        "分层体系": st.column_config.TextColumn("分层体系", width="medium"),
                                        "后验天数": st.column_config.NumberColumn("后验天数", width="small"),
                                        "高层级": st.column_config.TextColumn("高层级", width="medium"),
                                        "高层样本数": st.column_config.NumberColumn("高层样本数", width="small"),
                                        "高层平均后续收益": st.column_config.TextColumn("高层平均后续收益", width="medium"),
                                        "中间层平均后续收益": st.column_config.TextColumn("中间层平均后续收益", width="medium"),
                                        "低层平均后续收益": st.column_config.TextColumn("低层平均后续收益", width="medium"),
                                        "高层正收益比例": st.column_config.TextColumn("高层正收益比例", width="medium"),
                                        "高层 vs 中间差值": st.column_config.TextColumn("高层 vs 中间差值", width="medium"),
                                        "高层 vs 低层差值": st.column_config.TextColumn("高层 vs 低层差值", width="medium"),
                                        "后验分层读数": st.column_config.TextColumn("后验分层读数", width="large"),
                                    },
                                )
                            with scorecard_chart_col:
                                st.subheader("5 / 10 / 20 日工作流差值对比")
                                st.caption("图里优先比较高层级相对低层级的平均后续收益差值，用来判断这套工作流在哪个后验窗口更有用。")
                                if candidate_replay_scorecard_chart_df.empty:
                                    st.info("当前还没有足够的回放后验结果来生成工作流总评图。")
                                else:
                                    scorecard_chart_source_df = candidate_replay_scorecard_chart_df.copy()
                                    scorecard_chart_source_df = scorecard_chart_source_df[
                                        scorecard_chart_source_df["高层 vs 低层差值"].notna()
                                    ].copy()
                                    if scorecard_chart_source_df.empty:
                                        st.info("当前高层 vs 低层差值还没有形成可比较结果。")
                                    else:
                                        scorecard_chart_source_df["差值标签"] = scorecard_chart_source_df["高层 vs 低层差值"].map(
                                            lambda value: f"{value:.2%}"
                                        )
                                        workflow_scorecard_chart = px.bar(
                                            scorecard_chart_source_df,
                                            x="后验天数",
                                            y="高层 vs 低层差值",
                                            color="分层体系",
                                            barmode="group",
                                            text="差值标签",
                                            color_discrete_map={
                                                "候选池分层": "#1D4ED8",
                                                "人工复核门": "#0F766E",
                                            },
                                        )
                                        workflow_scorecard_chart.update_traces(
                                            textposition="outside",
                                            cliponaxis=False,
                                            marker_line_color="#ffffff",
                                            marker_line_width=1.0,
                                        )
                                        workflow_scorecard_chart.update_layout(
                                            template="plotly_white",
                                            paper_bgcolor="#ffffff",
                                            plot_bgcolor="#ffffff",
                                            margin=dict(l=20, r=70, t=8, b=20),
                                            font=dict(color="#243b53"),
                                            legend=dict(
                                                orientation="h",
                                                yanchor="bottom",
                                                y=1.01,
                                                xanchor="right",
                                                x=1.0,
                                                title_text="",
                                            ),
                                            height=320,
                                        )
                                        workflow_scorecard_chart.update_xaxes(
                                            showgrid=False,
                                            title_text="后验天数",
                                        )
                                        workflow_scorecard_chart.update_yaxes(
                                            showgrid=True,
                                            gridcolor="#e9eff5",
                                            zeroline=True,
                                            zerolinecolor="#bcccdc",
                                            title_text="高层 vs 低层平均后续收益差值",
                                        )
                                        st.plotly_chart(workflow_scorecard_chart, use_container_width=True)

                            scorecard_note_col1, scorecard_note_col2, scorecard_note_col3 = st.columns(3, gap="medium")
                            scorecard_note_col1.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Workflow Read</div>
                                    <div class="interpret-value">工作流总评</div>
                                    <div class="interpret-text">{candidate_replay_scorecard_interpretation.get("overall_text", "当前工作流后验证据仍有限。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            scorecard_note_col2.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Candidate Layer</div>
                                    <div class="interpret-value">候选层价值</div>
                                    <div class="interpret-text">{candidate_replay_scorecard_interpretation.get("candidate_text", "当前还看不清候选层是否稳定带来后验价值。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            scorecard_note_col3.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Review Gate</div>
                                    <div class="interpret-value">人工复核增益</div>
                                    <div class="interpret-text">{candidate_replay_scorecard_interpretation.get("review_text", "当前还看不清人工复核门是否带来额外过滤价值。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            st.caption(candidate_replay_scorecard_interpretation.get("horizon_text", "当前还没有足够回放结果来比较 5 / 10 / 20 日窗口差异。"))
                            st.caption(candidate_replay_scorecard_interpretation.get("caution_text", "回放效果总评只用于历史研究验证，不构成投资建议。"))

                        st.subheader("后验证据强弱 / 样本充足性")
                        st.caption("这一层不只看高低层差值是不是为正，还会补充判断当前后验优势是否建立在足够样本和足够窗口之上。")
                        evidence_metric_col1, evidence_metric_col2, evidence_metric_col3, evidence_metric_col4 = st.columns(4, gap="medium")
                        evidence_metric_col1.metric(
                            "当前证据等级",
                            candidate_replay_evidence_metrics["overall_label"],
                        )
                        evidence_metric_col2.metric(
                            "证据较强体系数",
                            candidate_replay_evidence_metrics["strong_system_count"],
                        )
                        evidence_metric_col3.metric(
                            "证据中等体系数",
                            candidate_replay_evidence_metrics["medium_system_count"],
                        )
                        evidence_metric_col4.metric(
                            "样本偏紧体系数",
                            candidate_replay_evidence_metrics["limited_sample_system_count"],
                            "高层或低层最小样本数不足 4",
                        )
                        st.caption(candidate_replay_evidence_summary_text)

                        if candidate_replay_evidence_df.empty:
                            st.info("当前还没有足够的回放样本来判断证据强弱。继续积累回放日期后，这里会显示候选层和人工复核层的样本充足性与证据等级。")
                        else:
                            st.dataframe(
                                candidate_replay_evidence_df[
                                    [
                                        "分层体系",
                                        "高层级",
                                        "低层",
                                        "高层最小样本数",
                                        "低层最小样本数",
                                        "可比较窗口数",
                                        "正差值窗口数",
                                        "连续正差值情况",
                                        "最佳窗口",
                                        "证据等级",
                                        "证据提示",
                                    ]
                                ],
                                use_container_width=True,
                                hide_index=True,
                                height=min(max(210, 110 + len(candidate_replay_evidence_df) * 35), 420),
                                column_config={
                                    "分层体系": st.column_config.TextColumn("分层体系", width="medium"),
                                    "高层级": st.column_config.TextColumn("高层级", width="small"),
                                    "低层": st.column_config.TextColumn("低层", width="small"),
                                    "高层最小样本数": st.column_config.NumberColumn("高层最小样本数", width="small"),
                                    "低层最小样本数": st.column_config.NumberColumn("低层最小样本数", width="small"),
                                    "可比较窗口数": st.column_config.NumberColumn("可比较窗口数", width="small"),
                                    "正差值窗口数": st.column_config.NumberColumn("正差值窗口数", width="small"),
                                    "连续正差值情况": st.column_config.TextColumn("连续正差值情况", width="medium"),
                                    "最佳窗口": st.column_config.TextColumn("最佳窗口", width="medium"),
                                    "证据等级": st.column_config.TextColumn("证据等级", width="small"),
                                    "证据提示": st.column_config.TextColumn("证据提示", width="large"),
                                },
                            )

                        evidence_note_col1, evidence_note_col2, evidence_note_col3 = st.columns(3, gap="medium")
                        evidence_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Evidence Read</div>
                                <div class="interpret-value">整体证据</div>
                                <div class="interpret-text">{candidate_replay_evidence_interpretation.get("overall_text", "当前工作流后验结果仍偏脆弱。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        evidence_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Candidate Evidence</div>
                                <div class="interpret-value">候选层证据</div>
                                <div class="interpret-text">{candidate_replay_evidence_interpretation.get("candidate_text", "当前还需要更多候选层样本来判断证据强弱。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        evidence_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Review Evidence</div>
                                <div class="interpret-value">人工复核证据</div>
                                <div class="interpret-text">{candidate_replay_evidence_interpretation.get("review_text", "当前还需要更多人工复核层样本来判断证据强弱。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(candidate_replay_evidence_interpretation.get("horizon_text", "当前还需要更多回放窗口来比较证据在不同后验窗口中的稳定性。"))
                        st.caption(candidate_replay_evidence_interpretation.get("caution_text", "证据强弱判断只用于研究支持，不构成投资建议。"))

                        st.subheader("证据增厚总览")
                        st.caption("这一层把回放研究日、有效后验日期、高层有效覆盖率、高低层样本数和正差值窗口占比并排放在一起，帮助判断当前证据是在变厚，还是更广覆盖后反而开始转弱。")
                        thickening_metric_col1, thickening_metric_col2, thickening_metric_col3, thickening_metric_col4 = st.columns(4, gap="medium")
                        thickening_metric_col1.metric(
                            "证据增厚状态",
                            candidate_replay_evidence_thickening_metrics["overall_label"],
                        )
                        thickening_metric_col2.metric(
                            "有效后验日期数",
                            candidate_replay_evidence_thickening_metrics["valid_posterior_date_count"],
                            f"总回放 {candidate_replay_evidence_thickening_metrics['total_replay_dates_used']} 个研究日",
                        )
                        thickening_metric_col3.metric(
                            "候选高层样本数",
                            candidate_replay_evidence_thickening_metrics["candidate_high_tier_sample_count"],
                            format_metric_value_or_fallback(
                                candidate_replay_evidence_thickening_metrics["candidate_high_tier_effective_coverage"],
                                "percent",
                                "覆盖暂不可比",
                            ),
                        )
                        thickening_metric_col4.metric(
                            "人工复核高层样本数",
                            candidate_replay_evidence_thickening_metrics["review_high_tier_sample_count"],
                            format_metric_value_or_fallback(
                                candidate_replay_evidence_thickening_metrics["review_high_tier_effective_coverage"],
                                "percent",
                                "覆盖暂不可比",
                            ),
                        )
                        st.caption(candidate_replay_evidence_thickening_summary_text)

                        if candidate_replay_evidence_thickening_df.empty:
                            st.info("当前还没有足够的回放样本来形成证据增厚摘要。继续扩大有效后验日期后，这里会帮助判断证据到底是在变厚，还是更广覆盖后开始转弱。")
                        else:
                            thickening_table_col, thickening_chart_col = st.columns([1.18, 0.92], gap="medium")
                            with thickening_table_col:
                                st.subheader("证据增厚摘要表")
                                st.caption("表格会把高层有效覆盖率、高低层样本数、正差值窗口占比和当前主窗口差值并列展示，便于快速判断候选层和人工复核门各自的证据厚度。")
                                st.dataframe(
                                    candidate_replay_evidence_thickening_df[
                                        [
                                            "分层体系",
                                            "高层级",
                                            "低层",
                                            "总回放研究日数",
                                            "有效后验日期数",
                                            "高层有效日期数",
                                            "高层有效覆盖率",
                                            "高层样本数",
                                            "低层样本数",
                                            "高层唯一股票数",
                                            "可比较窗口数",
                                            "正差值窗口数",
                                            "正差值窗口占比",
                                            "当前主窗口差值",
                                            "证据增厚判断",
                                            "增厚说明",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(candidate_replay_evidence_thickening_df) * 35), 460),
                                    column_config={
                                        "分层体系": st.column_config.TextColumn("分层体系", width="medium"),
                                        "高层级": st.column_config.TextColumn("高层级", width="small"),
                                        "低层": st.column_config.TextColumn("低层", width="small"),
                                        "总回放研究日数": st.column_config.NumberColumn("总回放研究日数", width="small"),
                                        "有效后验日期数": st.column_config.NumberColumn("有效后验日期数", width="small"),
                                        "高层有效日期数": st.column_config.NumberColumn("高层有效日期数", width="small"),
                                        "高层有效覆盖率": st.column_config.TextColumn("高层有效覆盖率", width="small"),
                                        "高层样本数": st.column_config.NumberColumn("高层样本数", width="small"),
                                        "低层样本数": st.column_config.NumberColumn("低层样本数", width="small"),
                                        "高层唯一股票数": st.column_config.NumberColumn("高层唯一股票数", width="small"),
                                        "可比较窗口数": st.column_config.NumberColumn("可比较窗口数", width="small"),
                                        "正差值窗口数": st.column_config.NumberColumn("正差值窗口数", width="small"),
                                        "正差值窗口占比": st.column_config.TextColumn("正差值窗口占比", width="small"),
                                        "当前主窗口差值": st.column_config.TextColumn("当前主窗口差值", width="small"),
                                        "证据增厚判断": st.column_config.TextColumn("证据增厚判断", width="medium"),
                                        "增厚说明": st.column_config.TextColumn("增厚说明", width="large"),
                                    },
                                )
                            with thickening_chart_col:
                                st.subheader("高层有效覆盖率对比")
                                st.caption("图里优先比较候选高层和人工复核高层在有效后验日期里的覆盖率，帮助判断更高层结论是不是已经摆脱极少数日期的支撑。")
                                if candidate_replay_evidence_thickening_chart_df.empty:
                                    st.info("当前还没有足够的证据增厚图表数据。")
                                else:
                                    thickening_chart = px.bar(
                                        candidate_replay_evidence_thickening_chart_df,
                                        x="图指标",
                                        y="分层体系",
                                        orientation="h",
                                        text="图指标标签",
                                        color="证据增厚判断",
                                        color_discrete_sequence=["#1D4ED8", "#0F766E", "#F59E0B", "#D64545"],
                                    )
                                    thickening_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    thickening_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=70, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(280, 110 + len(candidate_replay_evidence_thickening_chart_df) * 42),
                                    )
                                    thickening_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text="高层有效覆盖率",
                                    )
                                    thickening_chart.update_yaxes(showgrid=False, title_text="分层体系")
                                    st.plotly_chart(thickening_chart, use_container_width=True)

                        thickening_note_col1, thickening_note_col2, thickening_note_col3 = st.columns(3, gap="medium")
                        thickening_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Evidence Thickening</div>
                                <div class="interpret-value">整体厚度</div>
                                <div class="interpret-text">{candidate_replay_evidence_thickening_interpretation.get("overall_text", "当前回放覆盖仍薄，证据增厚摘要暂时不可读。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        thickening_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Candidate Thickening</div>
                                <div class="interpret-value">候选层厚度</div>
                                <div class="interpret-text">{candidate_replay_evidence_thickening_interpretation.get("candidate_text", "当前候选高层样本仍偏少，候选层是否真的在变厚还看不清。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        thickening_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Review Thickening</div>
                                <div class="interpret-value">人工复核厚度</div>
                                <div class="interpret-text">{candidate_replay_evidence_thickening_interpretation.get("review_text", "当前人工复核高层样本仍偏少，复核门增益是否真的在变厚还看不清。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(candidate_replay_evidence_thickening_interpretation.get("coverage_text", "等更多有效后验日期累积起来后，这里会判断证据是在变厚，还是扩大覆盖后反而转弱。"))
                        st.caption(candidate_replay_evidence_thickening_interpretation.get("caution_text", "证据增厚判断只用于研究支持，不构成投资建议。"))

                        st.subheader("证据累积 / 回放覆盖扩展")
                        st.caption("这一层会把更广回放覆盖下的后验证据累积起来，帮助判断当前工作流的证据偏弱，到底主要是因为覆盖还小，还是因为扩大覆盖后结果仍然混合。")
                        accumulation_metric_col1, accumulation_metric_col2, accumulation_metric_col3, accumulation_metric_col4 = st.columns(4, gap="medium")
                        accumulation_metric_col1.metric(
                            "当前覆盖读数",
                            candidate_replay_accumulation_metrics["coverage_label"],
                            f"回放研究日 {candidate_replay_metrics['replay_date_count']} 个",
                        )
                        accumulation_metric_col2.metric(
                            "有效后验日期数",
                            candidate_replay_accumulation_metrics["effective_posterior_date_count"],
                        )
                        accumulation_metric_col3.metric(
                            "候选高层累计样本数",
                            candidate_replay_accumulation_metrics["candidate_high_tier_sample_count"],
                        )
                        accumulation_metric_col4.metric(
                            "人工复核高层累计样本数",
                            candidate_replay_accumulation_metrics["review_high_tier_sample_count"],
                        )
                        st.caption(candidate_replay_accumulation_summary_text)

                        if candidate_replay_accumulation_df.empty:
                            st.info("当前还没有足够的扩大回放覆盖结果来形成证据累积阅读。继续扩大回放覆盖后，这里会展示各层在更广历史区间里的总样本数和后验表现。")
                        else:
                            accumulation_table_col, accumulation_chart_col = st.columns([1.18, 0.92], gap="medium")
                            with accumulation_table_col:
                                st.subheader("后验证据覆盖表")
                                st.caption("表格会把更广覆盖下各层的有效后验日期数、总样本数、平均后续收益和正收益率并排列出，便于判断证据是不是仍然过薄。")
                                st.dataframe(
                                    candidate_replay_accumulation_df[
                                        [
                                            "分层体系",
                                            "层级",
                                            "后验天数",
                                            "有效后验日期数",
                                            "总样本数",
                                            "平均后续收益",
                                            "正收益比例",
                                            "覆盖读数",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(candidate_replay_accumulation_df) * 35), 500),
                                    column_config={
                                        "分层体系": st.column_config.TextColumn("分层体系", width="medium"),
                                        "层级": st.column_config.TextColumn("层级", width="medium"),
                                        "后验天数": st.column_config.NumberColumn("后验天数", width="small"),
                                        "有效后验日期数": st.column_config.NumberColumn("有效后验日期数", width="small"),
                                        "总样本数": st.column_config.NumberColumn("总样本数", width="small"),
                                        "平均后续收益": st.column_config.TextColumn("平均后续收益", width="medium"),
                                        "正收益比例": st.column_config.TextColumn("正收益比例", width="medium"),
                                        "覆盖读数": st.column_config.TextColumn("覆盖读数", width="medium"),
                                    },
                                )
                            with accumulation_chart_col:
                                replay_selected_horizon = candidate_replay_metrics["selected_horizon"]
                                st.subheader(f"{replay_selected_horizon} 日样本累积对比")
                                st.caption("图里优先看当前主后验窗口下，各层已经累积了多少后验样本，帮助判断当前证据强弱是不是主要受覆盖不足影响。")
                                accumulation_chart_source_df = candidate_replay_accumulation_chart_df.copy()
                                if accumulation_chart_source_df.empty:
                                    st.info("当前还没有足够的累积样本结果来生成覆盖扩展图。")
                                else:
                                    accumulation_chart_source_df["样本数标签"] = accumulation_chart_source_df["总样本数"].map(lambda value: f"{int(value)}")
                                    accumulation_chart = px.bar(
                                        accumulation_chart_source_df,
                                        x="总样本数",
                                        y="层级",
                                        color="分层体系",
                                        orientation="h",
                                        text="样本数标签",
                                        color_discrete_map={
                                            "候选池分层": "#1D4ED8",
                                            "人工复核门": "#0F766E",
                                        },
                                    )
                                    accumulation_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    accumulation_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=70, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(300, 110 + len(accumulation_chart_source_df) * 38),
                                    )
                                    accumulation_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text="累计后验样本数",
                                    )
                                    accumulation_chart.update_yaxes(showgrid=False, title_text="层级")
                                    st.plotly_chart(accumulation_chart, use_container_width=True)

                        accumulation_note_col1, accumulation_note_col2, accumulation_note_col3 = st.columns(3, gap="medium")
                        accumulation_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Coverage Read</div>
                                <div class="interpret-value">覆盖总评</div>
                                <div class="interpret-text">{candidate_replay_accumulation_interpretation.get("overall_text", "当前回放覆盖仍偏小，暂时还不能从更广历史区间里判断流程稳定性。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        accumulation_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Candidate Coverage</div>
                                <div class="interpret-value">候选层累积</div>
                                <div class="interpret-text">{candidate_replay_accumulation_interpretation.get("candidate_text", "当前还没有足够的候选层累积样本来判断候选层优势是不是只来自少数日期。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        accumulation_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Review Coverage</div>
                                <div class="interpret-value">人工复核累积</div>
                                <div class="interpret-text">{candidate_replay_accumulation_interpretation.get("review_text", "当前还没有足够的人工复核层累积样本来判断复核门增益是否持续存在。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(candidate_replay_accumulation_interpretation.get("coverage_text", "当前样本仍不足以支持更广的后验证据累积阅读。"))
                        st.caption(candidate_replay_accumulation_interpretation.get("caution_text", "证据累积阅读只用于历史研究验证，不构成投资建议。"))

                        candidate_rule_review_prepared = None
                        rule_review_replay_ready = (
                            candidate_replay_prepared is not None and not candidate_replay_stale
                        )
                        candidate_rule_review_signature = {
                            "candidate_deep_signature": candidate_deep_signature,
                            "include_replay_review": bool(rule_review_replay_ready),
                            "replay_signature": (
                                build_candidate_replay_signature(
                                    candidate_deep_signature,
                                    replay_step,
                                    replay_max_dates,
                                )
                                if rule_review_replay_ready
                                else None
                            ),
                        }
                        cached_rule_review_signature = st.session_state.get(
                            "candidate_rule_review_signature"
                        )
                        if (
                            cached_rule_review_signature == candidate_rule_review_signature
                            and st.session_state.get("candidate_rule_review_cache") is not None
                        ):
                            candidate_rule_review_prepared = st.session_state[
                                "candidate_rule_review_cache"
                            ]
                        elif (
                            candidate_rule_layers_prepared is not None
                            and (refresh_candidate_deep_research or run_candidate_replay)
                        ):
                            rule_review_compute_start = time.perf_counter()
                            candidate_rule_review_prepared = (
                                analysis_core.build_candidate_rule_review_validation(
                                    candidate_calibration_prepared["summary_df"],
                                    active_data_source,
                                    active_uploaded_df,
                                    active_ticker_list,
                                    active_start_date,
                                    active_end_date,
                                    primary_model_name,
                                    primary_strategy_mode,
                                    primary_strategy_label,
                                    trade_cost_rate,
                                    slippage_rate,
                                    robustness_window_count,
                                    robustness_validation_mode,
                                    selected_feature_columns,
                                    selected_ranking_metric,
                                    ranking_sort_ascending,
                                    candidate_rule_config,
                                    replay_step=replay_step,
                                    horizons=analysis_core.POSTERIOR_VALIDATION_HORIZONS,
                                    max_replay_dates=replay_max_dates,
                                    include_replay_review=rule_review_replay_ready,
                                )
                            )
                            analysis_perf_metrics["candidate_rule_review_seconds"] = round(
                                time.perf_counter() - rule_review_compute_start,
                                3,
                            )
                            st.session_state["candidate_rule_review_cache"] = (
                                candidate_rule_review_prepared
                            )
                            st.session_state["candidate_rule_review_signature"] = (
                                candidate_rule_review_signature
                            )
                            st.session_state["analysis_perf_metrics"] = analysis_perf_metrics

                        if candidate_rule_review_prepared is None:
                            candidate_rule_review_summary_df = pd.DataFrame()
                            candidate_rule_review_replay_df = pd.DataFrame()
                            candidate_rule_review_chart_df = pd.DataFrame()
                            candidate_rule_review_metrics = {
                                "rule_count": 0,
                                "posterior_supported_rule_count": 0,
                                "replay_supported_rule_count": 0,
                                "leading_rule": None,
                                "leading_label": "当前无可复核结果",
                                "chart_metric_label": "相对中性基线10日候选 vs 暂缓差值变化",
                                "replay_ready": False,
                            }
                            candidate_rule_review_interpretation = {
                                "overall_text": "当前规则增益复核尚未生成。",
                                "posterior_text": "点击“刷新后验与规则研究”后，这里会直接对照基线规则和新增规则的后验差值。",
                                "replay_text": "运行滚动回放后，这里会补充不同规则在多个历史研究日里的复核读法。",
                                "coverage_text": "当前规则复核仍处于样本较少或结果不可比阶段。",
                                "caution_text": "规则复核只用于研究比较，不构成投资建议。",
                            }
                        else:
                            candidate_rule_review_summary_df = candidate_rule_review_prepared.get(
                                "summary_display_df", pd.DataFrame()
                            )
                            candidate_rule_review_replay_df = candidate_rule_review_prepared.get(
                                "replay_summary_display_df", pd.DataFrame()
                            )
                            candidate_rule_review_chart_df = candidate_rule_review_prepared.get(
                                "chart_df", pd.DataFrame()
                            )
                            candidate_rule_review_metrics = candidate_rule_review_prepared.get(
                                "metrics",
                                {
                                    "rule_count": 0,
                                    "posterior_supported_rule_count": 0,
                                    "replay_supported_rule_count": 0,
                                    "leading_rule": None,
                                    "leading_label": "当前无可复核结果",
                                    "chart_metric_label": "相对中性基线10日候选 vs 暂缓差值变化",
                                    "replay_ready": False,
                                },
                            )
                            candidate_rule_review_interpretation = candidate_rule_review_prepared.get(
                                "interpretation",
                                {
                                    "overall_text": "当前规则复核结果仍有限。",
                                    "posterior_text": "当前还没有形成可比的规则后验复核结果。",
                                    "replay_text": "当前还没有形成可比的规则回放复核结果。",
                                    "coverage_text": "当前规则复核仍处于样本较少或结果不可比阶段。",
                                    "caution_text": "规则复核只用于研究比较，不构成投资建议。",
                                },
                            )

                        st.subheader("规则增益复核 / 新规则后验验证")
                        st.caption("这一层会把 V54 新增的透明规则变体直接与中性基线对照，检查它们是否真的改善候选层后验分层和历史回放效果，而不是只把规则系统变得更复杂。")
                        if candidate_rule_layers_stale:
                            st.caption("当前候选规则已经变化，但规则复核仍未按新设定刷新；点击上方“刷新后验与规则研究”后，这里会更新静态后验复核。")
                        if candidate_replay_stale:
                            st.caption("当前规则或样本已经变化，但规则回放复核仍未按新设定刷新；点击上方“运行滚动回放”后，这里会更新跨日期规则复核。")

                        rule_review_metric_col1, rule_review_metric_col2, rule_review_metric_col3, rule_review_metric_col4 = st.columns(4, gap="medium")
                        rule_review_metric_col1.metric(
                            "纳入复核规则数",
                            candidate_rule_review_metrics["rule_count"],
                        )
                        rule_review_metric_col2.metric(
                            "静态后验支持规则数",
                            candidate_rule_review_metrics["posterior_supported_rule_count"],
                            "相对中性基线",
                        )
                        rule_review_metric_col3.metric(
                            "回放支持规则数",
                            candidate_rule_review_metrics["replay_supported_rule_count"],
                            "相对中性基线" if candidate_rule_review_metrics.get("replay_ready") else "先运行滚动回放",
                        )
                        rule_review_metric_col4.metric(
                            "当前相对更值得观察规则",
                            candidate_rule_review_metrics["leading_rule"] or "当前暂无",
                            candidate_rule_review_metrics["leading_label"],
                        )
                        st.caption(candidate_rule_review_interpretation.get("overall_text", "当前规则复核结果仍有限。"))

                        if candidate_rule_review_summary_df.empty:
                            if candidate_rule_layers_prepared is None:
                                st.info("当前规则增益复核还没有刷新。先点击上方“刷新后验与规则研究”，这里会先生成静态后验复核。")
                            else:
                                st.info("当前还没有足够的规则后验结果来形成规则增益复核。")
                        else:
                            rule_review_table_col, rule_review_chart_col = st.columns([1.18, 0.92], gap="medium")
                            with rule_review_table_col:
                                st.subheader("规则增益复核摘要表")
                                st.caption("表格会把候选池规模、人工复核门分布、10 日后验差值，以及相对中性基线的变化放到一起，帮助直接判断新增规则有没有带来实际增益。")
                                st.dataframe(
                                    candidate_rule_review_summary_df[
                                        [
                                            "规则设定",
                                            "规则分组",
                                            "持有/退出风格",
                                            "候选池股票数",
                                            "观察池股票数",
                                            "暂不考虑股票数",
                                            "可人工复核数",
                                            "需谨慎复核数",
                                            "当前暂缓数",
                                            "10日候选池平均后续收益",
                                            "10日候选池正收益率",
                                            "10日候选 vs 暂缓差值",
                                            "10日人工复核 vs 暂缓差值",
                                            "相对中性基线后验变化",
                                            "回放命中率",
                                            "回放平均候选 vs 暂缓差值",
                                            "回放证据等级",
                                            "窗口偏向读法",
                                            "规则增益结论",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(240, 110 + len(candidate_rule_review_summary_df) * 35), 520),
                                    column_config={
                                        "规则设定": st.column_config.TextColumn("规则设定", width="medium"),
                                        "规则分组": st.column_config.TextColumn("规则分组", width="medium"),
                                        "持有/退出风格": st.column_config.TextColumn("持有/退出风格", width="medium"),
                                        "候选池股票数": st.column_config.NumberColumn("候选池股票数", width="small"),
                                        "观察池股票数": st.column_config.NumberColumn("观察池股票数", width="small"),
                                        "暂不考虑股票数": st.column_config.NumberColumn("暂不考虑股票数", width="small"),
                                        "可人工复核数": st.column_config.NumberColumn("可人工复核数", width="small"),
                                        "需谨慎复核数": st.column_config.NumberColumn("需谨慎复核数", width="small"),
                                        "当前暂缓数": st.column_config.NumberColumn("当前暂缓数", width="small"),
                                        "10日候选池平均后续收益": st.column_config.TextColumn("10日候选池平均后续收益", width="medium"),
                                        "10日候选池正收益率": st.column_config.TextColumn("10日候选池正收益率", width="medium"),
                                        "10日候选 vs 暂缓差值": st.column_config.TextColumn("10日候选 vs 暂缓差值", width="medium"),
                                        "10日人工复核 vs 暂缓差值": st.column_config.TextColumn("10日人工复核 vs 暂缓差值", width="medium"),
                                        "相对中性基线后验变化": st.column_config.TextColumn("相对中性基线后验变化", width="medium"),
                                        "回放命中率": st.column_config.TextColumn("回放命中率", width="small"),
                                        "回放平均候选 vs 暂缓差值": st.column_config.TextColumn("回放平均候选 vs 暂缓差值", width="medium"),
                                        "回放证据等级": st.column_config.TextColumn("回放证据等级", width="small"),
                                        "窗口偏向读法": st.column_config.TextColumn("窗口偏向读法", width="medium"),
                                        "规则增益结论": st.column_config.TextColumn("规则增益结论", width="medium"),
                                    },
                                )

                            with rule_review_chart_col:
                                st.subheader("相对基线规则增益图")
                                st.caption(f"图里优先突出当前主比较维度：{candidate_rule_review_metrics['chart_metric_label']}，帮助快速判断哪些新增规则真正改善了后验或回放读数。")
                                if candidate_rule_review_chart_df.empty:
                                    st.info("当前主规则增益维度还没有形成可绘制结果。")
                                else:
                                    rule_review_chart = px.bar(
                                        candidate_rule_review_chart_df,
                                        x="图指标",
                                        y="规则设定",
                                        orientation="h",
                                        text="图指标标签",
                                        color="规则增益结论",
                                        color_discrete_sequence=["#1D4ED8", "#0F766E", "#F59E0B", "#D64545", "#829AB1", "#6B7280"],
                                    )
                                    rule_review_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    rule_review_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=70, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(300, 110 + len(candidate_rule_review_chart_df) * 42),
                                    )
                                    rule_review_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text=candidate_rule_review_metrics["chart_metric_label"],
                                    )
                                    rule_review_chart.update_yaxes(showgrid=False, title_text="规则设定")
                                    st.plotly_chart(rule_review_chart, use_container_width=True)

                        if candidate_rule_review_metrics.get("replay_ready"):
                            if candidate_rule_review_replay_df.empty:
                                st.info("当前还没有足够的回放结果来生成人工规则复核表。继续运行滚动回放后，这里会比较不同规则在多个研究日里的重复有效性。")
                            else:
                                st.subheader("规则回放复核表")
                                st.caption("表格会按规则设定并排展示：有效回放日期数、正后验差值日期数、回放命中率，以及在多个研究日下的平均候选层 / 人工复核层后验差值。")
                                st.dataframe(
                                    candidate_rule_review_replay_df[
                                        [
                                            "规则设定",
                                            "有效回放日期数",
                                            "正后验差值日期数",
                                            "回放命中率",
                                            "回放平均候选池股票数",
                                            "回放平均可人工复核数",
                                            "回放平均10日候选池平均后续收益",
                                            "回放平均候选 vs 暂缓差值",
                                            "回放平均人工复核 vs 暂缓差值",
                                            "回放最佳窗口",
                                            "回放证据等级",
                                            "回放后验读数",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(candidate_rule_review_replay_df) * 35), 460),
                                    column_config={
                                        "规则设定": st.column_config.TextColumn("规则设定", width="medium"),
                                        "有效回放日期数": st.column_config.NumberColumn("有效回放日期数", width="small"),
                                        "正后验差值日期数": st.column_config.NumberColumn("正后验差值日期数", width="small"),
                                        "回放命中率": st.column_config.TextColumn("回放命中率", width="small"),
                                        "回放平均候选池股票数": st.column_config.TextColumn("回放平均候选池股票数", width="small"),
                                        "回放平均可人工复核数": st.column_config.TextColumn("回放平均可人工复核数", width="small"),
                                        "回放平均10日候选池平均后续收益": st.column_config.TextColumn("回放平均10日候选池平均后续收益", width="medium"),
                                        "回放平均候选 vs 暂缓差值": st.column_config.TextColumn("回放平均候选 vs 暂缓差值", width="medium"),
                                        "回放平均人工复核 vs 暂缓差值": st.column_config.TextColumn("回放平均人工复核 vs 暂缓差值", width="medium"),
                                        "回放最佳窗口": st.column_config.TextColumn("回放最佳窗口", width="medium"),
                                        "回放证据等级": st.column_config.TextColumn("回放证据等级", width="small"),
                                        "回放后验读数": st.column_config.TextColumn("回放后验读数", width="medium"),
                                    },
                                )
                        else:
                            st.info("当前还没有运行规则回放复核。先运行上方“滚动研究回放 / 伪实时验证”，这里才会判断新增规则是否在多个历史研究日里也真的有帮助。")

                        rule_review_note_col1, rule_review_note_col2, rule_review_note_col3 = st.columns(3, gap="medium")
                        rule_review_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Rule Review</div>
                                <div class="interpret-value">整体判断</div>
                                <div class="interpret-text">{candidate_rule_review_interpretation.get("overall_text", "当前规则复核结果仍有限。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        rule_review_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Posterior Support</div>
                                <div class="interpret-value">静态后验</div>
                                <div class="interpret-text">{candidate_rule_review_interpretation.get("posterior_text", "当前还没有形成可比的规则后验复核结果。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        rule_review_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Replay Support</div>
                                <div class="interpret-value">跨日期复核</div>
                                <div class="interpret-text">{candidate_rule_review_interpretation.get("replay_text", "当前还没有形成可比的规则回放复核结果。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(candidate_rule_review_interpretation.get("coverage_text", "当前规则复核仍处于样本较少或结果不可比阶段。"))
                        st.caption(candidate_rule_review_interpretation.get("caution_text", "规则复核只用于研究比较，不构成投资建议。"))

                        model_gain_review_prepared = None
                        model_review_replay_ready = (
                            candidate_replay_prepared is not None and not candidate_replay_stale
                        )
                        model_gain_review_signature = build_model_review_signature(
                            candidate_deep_signature,
                            primary_model_name,
                            replay_step,
                            replay_max_dates,
                            model_review_replay_ready,
                        )
                        cached_model_review_signature = st.session_state.get(
                            "model_gain_review_signature"
                        )
                        if (
                            cached_model_review_signature == model_gain_review_signature
                            and st.session_state.get("model_gain_review_cache") is not None
                        ):
                            model_gain_review_prepared = st.session_state[
                                "model_gain_review_cache"
                            ]
                        elif (
                            candidate_rule_layers_prepared is not None
                            and (refresh_candidate_deep_research or run_candidate_replay)
                        ):
                            model_review_compute_start = time.perf_counter()
                            model_gain_review_prepared = (
                                analysis_core.build_model_gain_review_validation(
                                    active_data_source,
                                    active_uploaded_df,
                                    active_ticker_list,
                                    active_start_date,
                                    active_end_date,
                                    primary_model_name,
                                    primary_strategy_mode,
                                    primary_strategy_label,
                                    trade_cost_rate,
                                    slippage_rate,
                                    robustness_window_count,
                                    robustness_validation_mode,
                                    selected_feature_columns,
                                    selected_ranking_metric,
                                    ranking_sort_ascending,
                                    selected_candidate_preset,
                                    candidate_rule_config,
                                    replay_step=replay_step,
                                    horizons=analysis_core.POSTERIOR_VALIDATION_HORIZONS,
                                    max_replay_dates=replay_max_dates,
                                    include_replay_review=model_review_replay_ready,
                                )
                            )
                            analysis_perf_metrics["model_gain_review_seconds"] = round(
                                time.perf_counter() - model_review_compute_start,
                                3,
                            )
                            st.session_state["model_gain_review_cache"] = (
                                model_gain_review_prepared
                            )
                            st.session_state["model_gain_review_signature"] = (
                                model_gain_review_signature
                            )
                            st.session_state["analysis_perf_metrics"] = analysis_perf_metrics

                        if model_gain_review_prepared is None:
                            model_gain_review_summary_df = pd.DataFrame()
                            model_gain_review_replay_df = pd.DataFrame()
                            model_gain_review_chart_df = pd.DataFrame()
                            model_gain_review_metrics = {
                                "model_count": 0,
                                "posterior_supported_model_count": 0,
                                "replay_supported_model_count": 0,
                                "baseline_model": None,
                                "leading_model": None,
                                "leading_label": "当前无可复核结果",
                                "xgboost_label": "样本有限 / 暂不可比",
                                "xgboost_keep_label": "样本不足",
                                "chart_metric_label": "相对基线10日候选 vs 暂缓差值变化",
                                "replay_ready": False,
                            }
                            model_gain_review_interpretation = {
                                "overall_text": "当前 XGBoost 模型复核尚未生成。",
                                "posterior_text": "点击“刷新后验与规则研究”后，这里会对照当前基线模型与 XGBoost 的候选层后验差值。",
                                "replay_text": "运行滚动回放后，这里会补充不同模型在多个历史研究日里的复核读法。",
                                "coverage_text": "当前模型复核仍处于样本较少或结果不可比阶段。",
                                "caution_text": "模型复核只用于研究比较，不构成投资建议。",
                            }
                        else:
                            model_gain_review_summary_df = model_gain_review_prepared.get(
                                "summary_display_df", pd.DataFrame()
                            )
                            model_gain_review_replay_df = model_gain_review_prepared.get(
                                "replay_summary_display_df", pd.DataFrame()
                            )
                            model_gain_review_chart_df = model_gain_review_prepared.get(
                                "chart_df", pd.DataFrame()
                            )
                            model_gain_review_metrics = model_gain_review_prepared.get(
                                "metrics",
                                {
                                    "model_count": 0,
                                    "posterior_supported_model_count": 0,
                                    "replay_supported_model_count": 0,
                                    "baseline_model": None,
                                    "leading_model": None,
                                    "leading_label": "当前无可复核结果",
                                    "xgboost_label": "样本有限 / 暂不可比",
                                    "xgboost_keep_label": "样本不足",
                                    "chart_metric_label": "相对基线10日候选 vs 暂缓差值变化",
                                    "replay_ready": False,
                                },
                            )
                            model_gain_review_interpretation = model_gain_review_prepared.get(
                                "interpretation",
                                {
                                    "overall_text": "当前模型复核结果仍有限。",
                                    "posterior_text": "当前还没有形成可比的模型后验复核结果。",
                                    "replay_text": "当前还没有形成可比的模型回放复核结果。",
                                    "coverage_text": "当前模型复核仍处于样本较少或结果不可比阶段。",
                                    "caution_text": "模型复核只用于研究比较，不构成投资建议。",
                                },
                            )

                        st.subheader("XGBoost 模型复核 / 新模型后验验证")
                        st.caption("这一层会把 XGBoost 放到与现有模型相同的候选池、人工复核门、后验验证与滚动回放链里，检查它是否真的带来更好的实用研究价值，而不是只多了一个模型名字。")
                        if candidate_rule_layers_stale:
                            st.caption("当前样本、特征或规则已经变化，但模型复核仍未按新设定刷新；点击上方“刷新后验与规则研究”后，这里会更新静态模型复核。")
                        if candidate_replay_stale:
                            st.caption("当前样本、特征或规则已经变化，但模型回放复核仍未按新设定刷新；点击上方“运行滚动回放”后，这里会更新跨日期模型复核。")

                        model_review_metric_col1, model_review_metric_col2, model_review_metric_col3, model_review_metric_col4, model_review_metric_col5 = st.columns(5, gap="medium")
                        model_review_metric_col1.metric(
                            "纳入复核模型数",
                            model_gain_review_metrics["model_count"],
                        )
                        model_review_metric_col2.metric(
                            "静态后验支持模型数",
                            model_gain_review_metrics["posterior_supported_model_count"],
                            f"相对 {model_gain_review_metrics['baseline_model'] or '基线'}",
                        )
                        model_review_metric_col3.metric(
                            "回放支持模型数",
                            model_gain_review_metrics["replay_supported_model_count"],
                            (
                                f"相对 {model_gain_review_metrics['baseline_model'] or '基线'}"
                                if model_gain_review_metrics.get("replay_ready")
                                else "先运行滚动回放"
                            ),
                        )
                        model_review_metric_col4.metric(
                            "当前基线模型",
                            model_gain_review_metrics["baseline_model"] or "当前暂无",
                            model_gain_review_metrics["leading_label"],
                        )
                        model_review_metric_col5.metric(
                            "XGBoost 当前判断",
                            model_gain_review_metrics["xgboost_keep_label"],
                            model_gain_review_metrics["xgboost_label"],
                        )
                        st.caption(model_gain_review_interpretation.get("overall_text", "当前模型复核结果仍有限。"))

                        if model_gain_review_summary_df.empty:
                            if candidate_rule_layers_prepared is None:
                                st.info("当前 XGBoost 模型复核还没有刷新。先点击上方“刷新后验与规则研究”，这里会先生成静态模型复核。")
                            else:
                                st.info("当前还没有足够的模型后验结果来形成 XGBoost 模型复核。")
                        else:
                            model_review_table_col, model_review_chart_col = st.columns([1.2, 0.9], gap="medium")
                            with model_review_table_col:
                                st.subheader("模型增益复核摘要表")
                                st.caption("表格会把各模型的候选池规模、人工复核门分布、10 日后验差值，以及相对当前基线的变化放到一起，帮助直接判断 XGBoost 是否真的改善了实用分层质量。")
                                st.dataframe(
                                    model_gain_review_summary_df[
                                        [
                                            "模型",
                                            "模型简称",
                                            "横截面纳入股票数",
                                            "候选池股票数",
                                            "观察池股票数",
                                            "暂不考虑股票数",
                                            "可人工复核数",
                                            "需谨慎复核数",
                                            "当前暂缓数",
                                            "10日候选池平均后续收益",
                                            "10日候选池正收益率",
                                            "10日候选 vs 暂缓差值",
                                            "10日人工复核 vs 暂缓差值",
                                            "相对基线后验变化",
                                            "相对基线回放变化",
                                            "模型增益结论",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(260, 110 + len(model_gain_review_summary_df) * 35), 500),
                                    column_config={
                                        "模型": st.column_config.TextColumn("模型", width="medium"),
                                        "模型简称": st.column_config.TextColumn("简称", width="small"),
                                        "横截面纳入股票数": st.column_config.NumberColumn("横截面纳入股票数", width="small"),
                                        "候选池股票数": st.column_config.NumberColumn("候选池股票数", width="small"),
                                        "观察池股票数": st.column_config.NumberColumn("观察池股票数", width="small"),
                                        "暂不考虑股票数": st.column_config.NumberColumn("暂不考虑股票数", width="small"),
                                        "可人工复核数": st.column_config.NumberColumn("可人工复核数", width="small"),
                                        "需谨慎复核数": st.column_config.NumberColumn("需谨慎复核数", width="small"),
                                        "当前暂缓数": st.column_config.NumberColumn("当前暂缓数", width="small"),
                                        "10日候选池平均后续收益": st.column_config.TextColumn("10日候选池平均后续收益", width="medium"),
                                        "10日候选池正收益率": st.column_config.TextColumn("10日候选池正收益率", width="small"),
                                        "10日候选 vs 暂缓差值": st.column_config.TextColumn("10日候选 vs 暂缓差值", width="medium"),
                                        "10日人工复核 vs 暂缓差值": st.column_config.TextColumn("10日人工复核 vs 暂缓差值", width="medium"),
                                        "相对基线后验变化": st.column_config.TextColumn("相对基线后验变化", width="medium"),
                                        "相对基线回放变化": st.column_config.TextColumn("相对基线回放变化", width="medium"),
                                        "模型增益结论": st.column_config.TextColumn("模型增益结论", width="medium"),
                                    },
                                )
                            with model_review_chart_col:
                                if model_gain_review_chart_df.empty:
                                    st.info("当前还没有足够的模型复核图表数据。")
                                else:
                                    st.caption(f"图里优先突出当前主比较维度：{model_gain_review_metrics['chart_metric_label']}，帮助快速判断 XGBoost 是否真的优于当前基线。")
                                    model_review_chart = px.bar(
                                        model_gain_review_chart_df,
                                        x="图指标",
                                        y="模型",
                                        orientation="h",
                                        text="图指标标签",
                                        color="模型增益结论",
                                        color_discrete_sequence=["#1D4ED8", "#0F766E", "#F59E0B", "#D64545", "#829AB1", "#6B7280"],
                                    )
                                    model_review_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    model_review_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=70, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(280, 100 + len(model_gain_review_chart_df) * 42),
                                    )
                                    model_review_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text=model_gain_review_metrics["chart_metric_label"],
                                    )
                                    model_review_chart.update_yaxes(showgrid=False, title_text="模型")
                                    st.plotly_chart(model_review_chart, use_container_width=True)

                        if model_gain_review_metrics.get("replay_ready"):
                            if model_gain_review_replay_df.empty:
                                st.info("当前还没有足够的回放结果来生成模型回放复核表。继续运行滚动回放后，这里会比较不同模型在多个研究日里的重复有效性。")
                            else:
                                st.subheader("模型回放复核表")
                                st.caption("表格会按模型并排展示：有效回放日期数、正后验差值日期数、回放命中率，以及在多个研究日下的平均候选层 / 人工复核层后验差值。")
                                st.dataframe(
                                    model_gain_review_replay_df[
                                        [
                                            "模型",
                                            "有效回放日期数",
                                            "正后验差值日期数",
                                            "回放命中率",
                                            "回放平均候选池股票数",
                                            "回放平均可人工复核数",
                                            "回放平均10日候选池平均后续收益",
                                            "回放平均候选 vs 暂缓差值",
                                            "回放平均人工复核 vs 暂缓差值",
                                            "回放最佳窗口",
                                            "回放证据等级",
                                            "回放后验读数",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(model_gain_review_replay_df) * 35), 460),
                                    column_config={
                                        "模型": st.column_config.TextColumn("模型", width="medium"),
                                        "有效回放日期数": st.column_config.NumberColumn("有效回放日期数", width="small"),
                                        "正后验差值日期数": st.column_config.NumberColumn("正后验差值日期数", width="small"),
                                        "回放命中率": st.column_config.TextColumn("回放命中率", width="small"),
                                        "回放平均候选池股票数": st.column_config.TextColumn("回放平均候选池股票数", width="small"),
                                        "回放平均可人工复核数": st.column_config.TextColumn("回放平均可人工复核数", width="small"),
                                        "回放平均10日候选池平均后续收益": st.column_config.TextColumn("回放平均10日候选池平均后续收益", width="medium"),
                                        "回放平均候选 vs 暂缓差值": st.column_config.TextColumn("回放平均候选 vs 暂缓差值", width="medium"),
                                        "回放平均人工复核 vs 暂缓差值": st.column_config.TextColumn("回放平均人工复核 vs 暂缓差值", width="medium"),
                                        "回放最佳窗口": st.column_config.TextColumn("回放最佳窗口", width="medium"),
                                        "回放证据等级": st.column_config.TextColumn("回放证据等级", width="small"),
                                        "回放后验读数": st.column_config.TextColumn("回放后验读数", width="medium"),
                                    },
                                )
                        else:
                            st.info("当前还没有运行模型回放复核。先运行上方“滚动研究回放 / 伪实时验证”，这里才会判断 XGBoost 是否在多个历史研究日里也真的有帮助。")

                        model_review_note_col1, model_review_note_col2, model_review_note_col3 = st.columns(3, gap="medium")
                        model_review_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Model Review</div>
                                <div class="interpret-value">整体判断</div>
                                <div class="interpret-text">{model_gain_review_interpretation.get("overall_text", "当前模型复核结果仍有限。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        model_review_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Posterior Support</div>
                                <div class="interpret-value">静态后验</div>
                                <div class="interpret-text">{model_gain_review_interpretation.get("posterior_text", "当前还没有形成可比的模型后验复核结果。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        model_review_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Replay Support</div>
                                <div class="interpret-value">跨日期复核</div>
                                <div class="interpret-text">{model_gain_review_interpretation.get("replay_text", "当前还没有形成可比的模型回放复核结果。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(model_gain_review_interpretation.get("coverage_text", "当前模型复核仍处于样本较少或结果不可比阶段。"))
                        st.caption(model_gain_review_interpretation.get("caution_text", "模型复核只用于研究比较，不构成投资建议。"))

                        joint_comparison_prepared = None
                        joint_comparison_replay_ready = (
                            candidate_replay_prepared is not None and not candidate_replay_stale
                        )
                        joint_comparison_signature = build_joint_comparison_signature(
                            candidate_deep_signature,
                            primary_model_name,
                            selected_feature_groups,
                            selected_candidate_preset,
                            replay_step,
                            replay_max_dates,
                            joint_comparison_replay_ready,
                        )
                        cached_joint_comparison_signature = st.session_state.get(
                            "joint_comparison_review_signature"
                        )
                        if (
                            cached_joint_comparison_signature == joint_comparison_signature
                            and st.session_state.get("joint_comparison_review_cache") is not None
                        ):
                            joint_comparison_prepared = st.session_state[
                                "joint_comparison_review_cache"
                            ]
                        elif (
                            candidate_rule_layers_prepared is not None
                            and (refresh_candidate_deep_research or run_candidate_replay)
                        ):
                            joint_comparison_compute_start = time.perf_counter()
                            joint_comparison_prepared = (
                                analysis_core.build_joint_combination_review(
                                    active_data_source,
                                    active_uploaded_df,
                                    active_ticker_list,
                                    active_start_date,
                                    active_end_date,
                                    primary_model_name,
                                    primary_strategy_mode,
                                    primary_strategy_label,
                                    trade_cost_rate,
                                    slippage_rate,
                                    robustness_window_count,
                                    robustness_validation_mode,
                                    selected_feature_groups,
                                    selected_feature_columns,
                                    model_research_overview_df,
                                    feature_research_summary_df,
                                    (
                                        candidate_rule_review_prepared.get("summary_df", pd.DataFrame())
                                        if candidate_rule_review_prepared is not None
                                        else pd.DataFrame()
                                    ),
                                    (
                                        model_gain_review_prepared.get("summary_df", pd.DataFrame())
                                        if model_gain_review_prepared is not None
                                        else pd.DataFrame()
                                    ),
                                    selected_ranking_metric,
                                    ranking_sort_ascending,
                                    selected_candidate_preset,
                                    candidate_rule_config,
                                    replay_step=replay_step,
                                    horizons=analysis_core.POSTERIOR_VALIDATION_HORIZONS,
                                    max_replay_dates=replay_max_dates,
                                    include_replay_review=joint_comparison_replay_ready,
                                )
                            )
                            analysis_perf_metrics["joint_comparison_review_seconds"] = round(
                                time.perf_counter() - joint_comparison_compute_start,
                                3,
                            )
                            st.session_state["joint_comparison_review_cache"] = (
                                joint_comparison_prepared
                            )
                            st.session_state["joint_comparison_review_signature"] = (
                                joint_comparison_signature
                            )
                            st.session_state["analysis_perf_metrics"] = analysis_perf_metrics

                        if joint_comparison_prepared is None:
                            joint_comparison_summary_df = pd.DataFrame()
                            joint_comparison_replay_df = pd.DataFrame()
                            joint_comparison_chart_df = pd.DataFrame()
                            joint_comparison_metrics = {
                                "combo_count": 0,
                                "posterior_supported_combo_count": 0,
                                "replay_supported_combo_count": 0,
                                "baseline_combo": None,
                                "leading_combo": None,
                                "leading_label": "当前无可比较组合",
                                "chart_metric_label": "相对基线10日候选 vs 暂缓差值变化",
                                "replay_ready": False,
                            }
                            joint_comparison_interpretation = {
                                "overall_text": "当前联合比较尚未生成。",
                                "posterior_text": "点击“刷新后验与规则研究”后，这里会对照少量代表性模型 × 特征组 × 规则组合的静态后验表现。",
                                "replay_text": "运行滚动回放后，这里会补充这些组合在多个历史研究日里的复核读法。",
                                "coverage_text": "当前联合比较仍处于样本较少、组合有限或结果不可比阶段。",
                                "caution_text": "联合比较只用于研究比较，不构成投资建议。",
                            }
                        else:
                            joint_comparison_summary_df = joint_comparison_prepared.get(
                                "summary_display_df", pd.DataFrame()
                            )
                            joint_comparison_replay_df = joint_comparison_prepared.get(
                                "replay_summary_display_df", pd.DataFrame()
                            )
                            joint_comparison_chart_df = joint_comparison_prepared.get(
                                "chart_df", pd.DataFrame()
                            )
                            joint_comparison_metrics = joint_comparison_prepared.get(
                                "metrics",
                                {
                                    "combo_count": 0,
                                    "posterior_supported_combo_count": 0,
                                    "replay_supported_combo_count": 0,
                                    "baseline_combo": None,
                                    "leading_combo": None,
                                    "leading_label": "当前无可比较组合",
                                    "chart_metric_label": "相对基线10日候选 vs 暂缓差值变化",
                                    "replay_ready": False,
                                },
                            )
                            joint_comparison_interpretation = joint_comparison_prepared.get(
                                "interpretation",
                                {
                                    "overall_text": "当前联合比较结果仍有限。",
                                    "posterior_text": "当前还没有形成可比的联合组合后验结果。",
                                    "replay_text": "当前还没有形成可比的联合组合回放结果。",
                                    "coverage_text": "当前联合比较仍处于样本较少、组合有限或结果不可比阶段。",
                                    "caution_text": "联合比较只用于研究比较，不构成投资建议。",
                                },
                            )

                        st.subheader("联合比较 / 模型 × 因子 × 规则比较")
                        st.caption("这一层会从当前平台里挑出少量有代表性的组合：基线组合、当前工作区组合，以及模型 / 特征 / 规则的挑战者组合，直接比较它们在候选池、人工复核门、后验分层和滚动回放上的实际差异。")
                        if candidate_rule_layers_stale:
                            st.caption("当前样本、特征或规则已经变化，但联合比较仍未按新设定刷新；点击上方“刷新后验与规则研究”后，这里会更新静态联合比较。")
                        if candidate_replay_stale:
                            st.caption("当前样本、特征或规则已经变化，但联合组合回放复核仍未按新设定刷新；点击上方“运行滚动回放”后，这里会更新跨日期联合比较。")

                        joint_metric_col1, joint_metric_col2, joint_metric_col3, joint_metric_col4 = st.columns(4, gap="medium")
                        joint_metric_col1.metric(
                            "纳入比较组合数",
                            joint_comparison_metrics["combo_count"],
                        )
                        joint_metric_col2.metric(
                            "静态后验支持组合数",
                            joint_comparison_metrics["posterior_supported_combo_count"],
                            "相对基线组合",
                        )
                        joint_metric_col3.metric(
                            "回放支持组合数",
                            joint_comparison_metrics["replay_supported_combo_count"],
                            (
                                "相对基线组合"
                                if joint_comparison_metrics.get("replay_ready")
                                else "先运行滚动回放"
                            ),
                        )
                        joint_metric_col4.metric(
                            "当前相对更值得观察组合",
                            joint_comparison_metrics["leading_combo"] or "当前暂无",
                            joint_comparison_metrics["leading_label"],
                        )
                        st.caption(joint_comparison_interpretation.get("overall_text", "当前联合比较结果仍有限。"))

                        if joint_comparison_summary_df.empty:
                            if candidate_rule_layers_prepared is None:
                                st.info("当前联合比较还没有刷新。先点击上方“刷新后验与规则研究”，这里会先生成静态组合比较。")
                            else:
                                st.info("当前还没有足够的候选层 / 后验结果来形成联合比较。")
                        else:
                            joint_table_col, joint_chart_col = st.columns([1.2, 0.9], gap="medium")
                            with joint_table_col:
                                st.subheader("联合比较摘要表")
                                st.caption("表格会把组合名称、模型、特征组、规则设定，以及候选池规模、人工复核门分布、10 日后验差值和相对基线变化放到一起，帮助直接判断哪种组合当前更有研究价值。")
                                st.dataframe(
                                    joint_comparison_summary_df[
                                        [
                                            "组合名称",
                                            "组合类型",
                                            "模型",
                                            "特征配置",
                                            "使用的特征组",
                                            "规则设定",
                                            "规则分组",
                                            "候选池股票数",
                                            "可人工复核数",
                                            "10日候选池平均后续收益",
                                            "10日候选 vs 暂缓差值",
                                            "10日人工复核 vs 暂缓差值",
                                            "相对基线后验变化",
                                            "相对基线回放变化",
                                            "回放证据等级",
                                            "窗口偏向读法",
                                            "联合结论",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(260, 110 + len(joint_comparison_summary_df) * 35), 520),
                                    column_config={
                                        "组合名称": st.column_config.TextColumn("组合名称", width="medium"),
                                        "组合类型": st.column_config.TextColumn("组合类型", width="small"),
                                        "模型": st.column_config.TextColumn("模型", width="medium"),
                                        "特征配置": st.column_config.TextColumn("特征配置", width="medium"),
                                        "使用的特征组": st.column_config.TextColumn("使用的特征组", width="medium"),
                                        "规则设定": st.column_config.TextColumn("规则设定", width="medium"),
                                        "规则分组": st.column_config.TextColumn("规则分组", width="medium"),
                                        "候选池股票数": st.column_config.NumberColumn("候选池股票数", width="small"),
                                        "可人工复核数": st.column_config.NumberColumn("可人工复核数", width="small"),
                                        "10日候选池平均后续收益": st.column_config.TextColumn("10日候选池平均后续收益", width="medium"),
                                        "10日候选 vs 暂缓差值": st.column_config.TextColumn("10日候选 vs 暂缓差值", width="medium"),
                                        "10日人工复核 vs 暂缓差值": st.column_config.TextColumn("10日人工复核 vs 暂缓差值", width="medium"),
                                        "相对基线后验变化": st.column_config.TextColumn("相对基线后验变化", width="medium"),
                                        "相对基线回放变化": st.column_config.TextColumn("相对基线回放变化", width="medium"),
                                        "回放证据等级": st.column_config.TextColumn("回放证据等级", width="small"),
                                        "窗口偏向读法": st.column_config.TextColumn("窗口偏向读法", width="medium"),
                                        "联合结论": st.column_config.TextColumn("联合结论", width="medium"),
                                    },
                                )
                            with joint_chart_col:
                                st.subheader("相对基线组合增益图")
                                st.caption(f"图里优先突出当前主比较维度：{joint_comparison_metrics['chart_metric_label']}，帮助快速判断是模型、特征、规则中的哪类变化更像真正带来了增益。")
                                if joint_comparison_chart_df.empty:
                                    st.info("当前还没有足够的联合比较图表数据。")
                                else:
                                    joint_chart = px.bar(
                                        joint_comparison_chart_df,
                                        x="图指标",
                                        y="组合名称",
                                        orientation="h",
                                        text="图指标标签",
                                        color="联合结论",
                                        color_discrete_sequence=["#1D4ED8", "#0F766E", "#F59E0B", "#D64545", "#829AB1", "#6B7280"],
                                    )
                                    joint_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    joint_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=70, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(300, 110 + len(joint_comparison_chart_df) * 42),
                                    )
                                    joint_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text=joint_comparison_metrics["chart_metric_label"],
                                    )
                                    joint_chart.update_yaxes(showgrid=False, title_text="组合名称")
                                    st.plotly_chart(joint_chart, use_container_width=True)

                        if joint_comparison_metrics.get("replay_ready"):
                            if joint_comparison_replay_df.empty:
                                st.info("当前还没有足够的回放结果来生成联合组合回放复核表。继续运行滚动回放后，这里会比较不同组合在多个研究日里的重复有效性。")
                            else:
                                st.subheader("联合组合回放复核表")
                                st.caption("表格会按组合并排展示：有效回放日期数、正后验差值日期数、回放命中率，以及在多个研究日下的平均候选层 / 人工复核层后验差值。")
                                st.dataframe(
                                    joint_comparison_replay_df[
                                        [
                                            "组合名称",
                                            "有效回放日期数",
                                            "正后验差值日期数",
                                            "回放命中率",
                                            "回放平均候选池股票数",
                                            "回放平均可人工复核数",
                                            "回放平均10日候选池平均后续收益",
                                            "回放平均候选 vs 暂缓差值",
                                            "回放平均人工复核 vs 暂缓差值",
                                            "回放最佳窗口",
                                            "回放证据等级",
                                            "回放后验读数",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(joint_comparison_replay_df) * 35), 460),
                                    column_config={
                                        "组合名称": st.column_config.TextColumn("组合名称", width="medium"),
                                        "有效回放日期数": st.column_config.NumberColumn("有效回放日期数", width="small"),
                                        "正后验差值日期数": st.column_config.NumberColumn("正后验差值日期数", width="small"),
                                        "回放命中率": st.column_config.TextColumn("回放命中率", width="small"),
                                        "回放平均候选池股票数": st.column_config.TextColumn("回放平均候选池股票数", width="small"),
                                        "回放平均可人工复核数": st.column_config.TextColumn("回放平均可人工复核数", width="small"),
                                        "回放平均10日候选池平均后续收益": st.column_config.TextColumn("回放平均10日候选池平均后续收益", width="medium"),
                                        "回放平均候选 vs 暂缓差值": st.column_config.TextColumn("回放平均候选 vs 暂缓差值", width="medium"),
                                        "回放平均人工复核 vs 暂缓差值": st.column_config.TextColumn("回放平均人工复核 vs 暂缓差值", width="medium"),
                                        "回放最佳窗口": st.column_config.TextColumn("回放最佳窗口", width="medium"),
                                        "回放证据等级": st.column_config.TextColumn("回放证据等级", width="small"),
                                        "回放后验读数": st.column_config.TextColumn("回放后验读数", width="medium"),
                                    },
                                )
                        else:
                            st.info("当前还没有运行联合组合回放复核。先运行上方“滚动研究回放 / 伪实时验证”，这里才会判断哪组模型 × 特征 × 规则组合在多个历史研究日里也真的更有帮助。")

                        joint_note_col1, joint_note_col2, joint_note_col3 = st.columns(3, gap="medium")
                        joint_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Joint Comparison</div>
                                <div class="interpret-value">整体判断</div>
                                <div class="interpret-text">{joint_comparison_interpretation.get("overall_text", "当前联合比较结果仍有限。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        joint_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Posterior Support</div>
                                <div class="interpret-value">静态后验</div>
                                <div class="interpret-text">{joint_comparison_interpretation.get("posterior_text", "当前还没有形成可比的联合组合后验结果。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        joint_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Replay Support</div>
                                <div class="interpret-value">跨日期复核</div>
                                <div class="interpret-text">{joint_comparison_interpretation.get("replay_text", "当前还没有形成可比的联合组合回放结果。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(joint_comparison_interpretation.get("coverage_text", "当前联合比较仍处于样本较少、组合有限或结果不可比阶段。"))
                        st.caption(joint_comparison_interpretation.get("caution_text", "联合比较只用于研究比较，不构成投资建议。"))

                        broader_coverage_prepared = None
                        broader_coverage_replay_ready = (
                            candidate_replay_prepared is not None and not candidate_replay_stale
                        )
                        broader_coverage_signature = build_broader_coverage_signature(
                            candidate_deep_signature,
                            selected_feature_groups,
                            selected_candidate_preset,
                            replay_step,
                            replay_max_dates,
                            broader_coverage_replay_ready,
                        )
                        cached_broader_coverage_signature = st.session_state.get(
                            "broader_coverage_review_signature"
                        )
                        if (
                            cached_broader_coverage_signature == broader_coverage_signature
                            and st.session_state.get("broader_coverage_review_cache") is not None
                        ):
                            broader_coverage_prepared = st.session_state[
                                "broader_coverage_review_cache"
                            ]
                        elif (
                            joint_comparison_prepared is not None
                            and (refresh_candidate_deep_research or run_candidate_replay)
                        ):
                            broader_coverage_compute_start = time.perf_counter()
                            broader_coverage_prepared = (
                                analysis_core.build_broader_coverage_validation(
                                    active_data_source,
                                    active_uploaded_df,
                                    active_ticker_list,
                                    active_start_date,
                                    active_end_date,
                                    joint_comparison_prepared.get("summary_df", pd.DataFrame()),
                                    primary_strategy_mode,
                                    primary_strategy_label,
                                    trade_cost_rate,
                                    slippage_rate,
                                    robustness_window_count,
                                    robustness_validation_mode,
                                    selected_ranking_metric,
                                    ranking_sort_ascending,
                                    selected_candidate_preset,
                                    candidate_rule_config,
                                    replay_step=replay_step,
                                    horizons=analysis_core.POSTERIOR_VALIDATION_HORIZONS,
                                    max_replay_dates=replay_max_dates,
                                    include_replay_review=broader_coverage_replay_ready,
                                )
                            )
                            analysis_perf_metrics["broader_coverage_review_seconds"] = round(
                                time.perf_counter() - broader_coverage_compute_start,
                                3,
                            )
                            st.session_state["broader_coverage_review_cache"] = (
                                broader_coverage_prepared
                            )
                            st.session_state["broader_coverage_review_signature"] = (
                                broader_coverage_signature
                            )
                            st.session_state["analysis_perf_metrics"] = analysis_perf_metrics

                        if broader_coverage_prepared is None:
                            broader_coverage_summary_df = pd.DataFrame()
                            broader_coverage_chart_df = pd.DataFrame()
                            broader_coverage_metrics = {
                                "combo_count": 0,
                                "supported_combo_count": 0,
                                "weakened_combo_count": 0,
                                "leading_combo": None,
                                "leading_label": "当前无可比较组合",
                                "expanded_ticker_limit": 0,
                                "expanded_replay_dates": 0,
                                "chart_metric_label": "相对广覆盖基线候选 vs 暂缓差值变化",
                                "replay_ready": False,
                            }
                            broader_coverage_interpretation = {
                                "overall_text": "当前广覆盖验证尚未生成。",
                                "posterior_text": "完成联合比较后，这里会把代表性组合放进更大股票池里继续检验。",
                                "replay_text": "运行滚动回放后，这里会把代表性组合放进更广回放覆盖里继续检验。",
                                "coverage_text": "当前广覆盖验证仍处于样本较少、组合有限或结果不可比阶段。",
                                "caution_text": "广覆盖验证只用于研究比较，不构成投资建议。",
                            }
                        else:
                            broader_coverage_summary_df = broader_coverage_prepared.get(
                                "summary_display_df", pd.DataFrame()
                            )
                            broader_coverage_chart_df = broader_coverage_prepared.get(
                                "chart_df", pd.DataFrame()
                            )
                            broader_coverage_metrics = broader_coverage_prepared.get(
                                "metrics",
                                {
                                    "combo_count": 0,
                                    "supported_combo_count": 0,
                                    "weakened_combo_count": 0,
                                    "leading_combo": None,
                                    "leading_label": "当前无可比较组合",
                                    "expanded_ticker_limit": 0,
                                    "expanded_replay_dates": 0,
                                    "chart_metric_label": "相对广覆盖基线候选 vs 暂缓差值变化",
                                    "replay_ready": False,
                                },
                            )
                            broader_coverage_interpretation = broader_coverage_prepared.get(
                                "interpretation",
                                {
                                    "overall_text": "当前广覆盖验证结果仍有限。",
                                    "posterior_text": "当前还没有形成可比的更大股票池后验结果。",
                                    "replay_text": "当前还没有形成可比的更广回放覆盖结果。",
                                    "coverage_text": "当前广覆盖验证仍处于样本较少、组合有限或结果不可比阶段。",
                                    "caution_text": "广覆盖验证只用于研究比较，不构成投资建议。",
                                },
                            )

                        st.subheader("广覆盖验证 / 更大股票池与回放覆盖增强")
                        st.caption("这一层会把联合比较里更值得观察的少量代表性组合，继续放进更大的股票池和更广的滚动回放覆盖里复核，检查它们的优势在扩大样本后是否仍然成立。")
                        if candidate_rule_layers_stale:
                            st.caption("当前样本、特征或规则已经变化，但广覆盖验证仍未按新设定刷新；点击上方“刷新后验与规则研究”后，这里会更新更大股票池比较。")
                        if candidate_replay_stale:
                            st.caption("当前样本、特征或规则已经变化，但广覆盖回放复核仍未按新设定刷新；点击上方“运行滚动回放”后，这里会更新更广回放覆盖判断。")

                        broader_metric_col1, broader_metric_col2, broader_metric_col3, broader_metric_col4 = st.columns(4, gap="medium")
                        broader_metric_col1.metric(
                            "纳入广覆盖组合数",
                            broader_coverage_metrics["combo_count"],
                            f"股票池上限 {broader_coverage_metrics['expanded_ticker_limit']}",
                        )
                        broader_metric_col2.metric(
                            "扩大覆盖后仍较强组合数",
                            broader_coverage_metrics["supported_combo_count"],
                        )
                        broader_metric_col3.metric(
                            "扩大覆盖后减弱组合数",
                            broader_coverage_metrics["weakened_combo_count"],
                            (
                                f"至少回放 {broader_coverage_metrics['expanded_replay_dates']} 个研究日"
                                if broader_coverage_metrics.get("replay_ready")
                                else "先运行滚动回放"
                            ),
                        )
                        broader_metric_col4.metric(
                            "当前相对更稳组合",
                            broader_coverage_metrics["leading_combo"] or "当前暂无",
                            broader_coverage_metrics["leading_label"],
                        )
                        st.caption(broader_coverage_interpretation.get("overall_text", "当前广覆盖验证结果仍有限。"))

                        if broader_coverage_summary_df.empty:
                            if joint_comparison_prepared is None:
                                st.info("当前广覆盖验证还没有刷新。先生成上方“联合比较”结果后，这里才会继续做更大股票池和更广回放覆盖复核。")
                            else:
                                st.info("当前还没有足够的联合组合结果来形成广覆盖验证。")
                        else:
                            broader_table_col, broader_chart_col = st.columns([1.18, 0.92], gap="medium")
                            with broader_table_col:
                                st.subheader("广覆盖验证摘要表")
                                st.caption("表格会把纳入比较股票数、有效回放日期数、高层样本、高层有效覆盖率、可比较窗口数，以及广覆盖后的候选层 / 人工复核层后验差值放到一起，帮助判断组合在扩大覆盖后是增强、减弱，还是开始转弱。")
                                st.dataframe(
                                    broader_coverage_summary_df[
                                        [
                                            "组合名称",
                                            "模型",
                                            "特征配置",
                                            "规则设定",
                                            "纳入比较股票数",
                                            "有效回放日期数",
                                            "高层样本总数",
                                            "人工复核层样本总数",
                                            "候选高层有效覆盖率",
                                            "人工复核高层有效覆盖率",
                                            "候选可比较窗口数",
                                            "人工复核可比较窗口数",
                                            "候选正差值窗口占比",
                                            "候选层平均后续收益",
                                            "人工复核层平均后续收益",
                                            "广覆盖候选 vs 暂缓差值",
                                            "广覆盖人工复核 vs 暂缓差值",
                                            "正差值日期数",
                                            "正差值日期占比",
                                            "广覆盖证据等级",
                                            "广覆盖证据增厚判断",
                                            "相对原联合层后验变化",
                                            "相对原联合层回放变化",
                                            "广覆盖结论",
                                        ]
                                    ],
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(250, 110 + len(broader_coverage_summary_df) * 35), 520),
                                    column_config={
                                        "组合名称": st.column_config.TextColumn("组合名称", width="medium"),
                                        "模型": st.column_config.TextColumn("模型", width="medium"),
                                        "特征配置": st.column_config.TextColumn("特征配置", width="medium"),
                                        "规则设定": st.column_config.TextColumn("规则设定", width="medium"),
                                        "纳入比较股票数": st.column_config.NumberColumn("纳入比较股票数", width="small"),
                                        "有效回放日期数": st.column_config.NumberColumn("有效回放日期数", width="small"),
                                        "高层样本总数": st.column_config.NumberColumn("高层样本总数", width="small"),
                                        "人工复核层样本总数": st.column_config.NumberColumn("人工复核层样本总数", width="small"),
                                        "候选高层有效覆盖率": st.column_config.TextColumn("候选高层有效覆盖率", width="small"),
                                        "人工复核高层有效覆盖率": st.column_config.TextColumn("人工复核高层有效覆盖率", width="small"),
                                        "候选可比较窗口数": st.column_config.NumberColumn("候选可比较窗口数", width="small"),
                                        "人工复核可比较窗口数": st.column_config.NumberColumn("人工复核可比较窗口数", width="small"),
                                        "候选正差值窗口占比": st.column_config.TextColumn("候选正差值窗口占比", width="small"),
                                        "候选层平均后续收益": st.column_config.TextColumn("候选层平均后续收益", width="medium"),
                                        "人工复核层平均后续收益": st.column_config.TextColumn("人工复核层平均后续收益", width="medium"),
                                        "广覆盖候选 vs 暂缓差值": st.column_config.TextColumn("广覆盖候选 vs 暂缓差值", width="medium"),
                                        "广覆盖人工复核 vs 暂缓差值": st.column_config.TextColumn("广覆盖人工复核 vs 暂缓差值", width="medium"),
                                        "正差值日期数": st.column_config.NumberColumn("正差值日期数", width="small"),
                                        "正差值日期占比": st.column_config.TextColumn("正差值日期占比", width="small"),
                                        "广覆盖证据等级": st.column_config.TextColumn("广覆盖证据等级", width="small"),
                                        "广覆盖证据增厚判断": st.column_config.TextColumn("广覆盖证据增厚判断", width="medium"),
                                        "相对原联合层后验变化": st.column_config.TextColumn("相对原联合层后验变化", width="medium"),
                                        "相对原联合层回放变化": st.column_config.TextColumn("相对原联合层回放变化", width="medium"),
                                        "广覆盖结论": st.column_config.TextColumn("广覆盖结论", width="medium"),
                                    },
                                )
                            with broader_chart_col:
                                st.subheader("广覆盖相对基线增益图")
                                st.caption(f"图里优先突出当前主比较维度：{broader_coverage_metrics['chart_metric_label']}，帮助判断哪些组合在扩大样本后仍能保持相对优势。")
                                if broader_coverage_chart_df.empty:
                                    st.info("当前还没有足够的广覆盖图表数据。")
                                else:
                                    broader_chart = px.bar(
                                        broader_coverage_chart_df,
                                        x="图指标",
                                        y="组合名称",
                                        orientation="h",
                                        text="图指标标签",
                                        color="广覆盖结论",
                                        color_discrete_sequence=["#1D4ED8", "#0F766E", "#F59E0B", "#D64545", "#829AB1", "#6B7280"],
                                    )
                                    broader_chart.update_traces(
                                        textposition="outside",
                                        cliponaxis=False,
                                        marker_line_color="#ffffff",
                                        marker_line_width=1.0,
                                    )
                                    broader_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=70, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=max(300, 110 + len(broader_coverage_chart_df) * 42),
                                    )
                                    broader_chart.update_xaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=True,
                                        zerolinecolor="#bcccdc",
                                        title_text=broader_coverage_metrics["chart_metric_label"],
                                    )
                                    broader_chart.update_yaxes(showgrid=False, title_text="组合名称")
                                    st.plotly_chart(broader_chart, use_container_width=True)

                        broader_note_col1, broader_note_col2, broader_note_col3 = st.columns(3, gap="medium")
                        broader_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Coverage Read</div>
                                <div class="interpret-value">整体判断</div>
                                <div class="interpret-text">{broader_coverage_interpretation.get("overall_text", "当前广覆盖验证结果仍有限。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        broader_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Broader Pool</div>
                                <div class="interpret-value">扩大股票池</div>
                                <div class="interpret-text">{broader_coverage_interpretation.get("posterior_text", "当前还没有形成可比的更大股票池后验结果。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        broader_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Replay Expansion</div>
                                <div class="interpret-value">更广回放</div>
                                <div class="interpret-text">{broader_coverage_interpretation.get("replay_text", "当前还没有形成可比的更广回放覆盖结果。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(broader_coverage_interpretation.get("coverage_text", "当前广覆盖验证仍处于样本较少、组合有限或结果不可比阶段。"))
                        st.caption(broader_coverage_interpretation.get("caution_text", "广覆盖验证只用于研究比较，不构成投资建议。"))

                        combination_retention_prepared = None
                        combination_retention_replay_ready = (
                            candidate_replay_prepared is not None and not candidate_replay_stale
                        )
                        combination_retention_signature = build_combination_retention_signature(
                            candidate_deep_signature,
                            primary_model_name,
                            selected_feature_groups,
                            selected_candidate_preset,
                            replay_step,
                            replay_max_dates,
                            combination_retention_replay_ready,
                        )
                        cached_combination_retention_signature = st.session_state.get(
                            "combination_retention_review_signature"
                        )
                        if (
                            cached_combination_retention_signature
                            == combination_retention_signature
                            and st.session_state.get("combination_retention_review_cache")
                            is not None
                        ):
                            combination_retention_prepared = st.session_state[
                                "combination_retention_review_cache"
                            ]
                        elif (
                            joint_comparison_prepared is not None
                            and (refresh_candidate_deep_research or run_candidate_replay)
                        ):
                            combination_retention_compute_start = time.perf_counter()
                            combination_retention_prepared = (
                                analysis_core.build_combination_retention_review(
                                    joint_comparison_prepared.get(
                                        "summary_df", pd.DataFrame()
                                    ),
                                    (
                                        broader_coverage_prepared.get("summary_df", pd.DataFrame())
                                        if broader_coverage_prepared is not None
                                        else pd.DataFrame()
                                    ),
                                    primary_model_name,
                                    selected_feature_groups,
                                    selected_candidate_preset,
                                    include_replay_review=combination_retention_replay_ready,
                                )
                            )
                            analysis_perf_metrics["combination_retention_review_seconds"] = round(
                                time.perf_counter() - combination_retention_compute_start,
                                3,
                            )
                            st.session_state["combination_retention_review_cache"] = (
                                combination_retention_prepared
                            )
                            st.session_state["combination_retention_review_signature"] = (
                                combination_retention_signature
                            )
                            st.session_state["analysis_perf_metrics"] = analysis_perf_metrics

                        if combination_retention_prepared is None:
                            combination_retention_summary_df = pd.DataFrame()
                            combination_retention_metrics = {
                                "combo_count": 0,
                                "primary_count": 0,
                                "observe_count": 0,
                                "downgraded_count": 0,
                                "leading_primary_combo": None,
                                "leading_primary_status": "当前暂无主线",
                                "monitor_ready_count": 0,
                                "champion_count": 0,
                                "challenger_count": 0,
                                "experimental_count": 0,
                                "leading_champion_combo": None,
                                "leading_champion_status": "当前暂无 Champion",
                                "leading_challenger_combo": None,
                                "future_live_focus_count": 0,
                                "workflow_clarity_label": "主线仍待定",
                            }
                            combination_retention_interpretation = {
                                "overall_text": "当前组合收口尚未生成。",
                                "path_text": "完成联合比较和广覆盖验证后，这里会判断哪些组合应继续留在主线。",
                                "evidence_text": "当前还没有足够证据判断哪些组合值得主线保留。",
                                "champion_text": "完成联合比较、广覆盖验证和证据增厚后，这里会判断哪组组合足以成为 Champion。",
                                "challenger_text": "当前还没有形成可读的 Challenger 队列。",
                                "downgraded_text": "当前还没有形成可读的 Experimental / 降级组合判断。",
                                "clarity_text": "当前主线组合管理仍待生成。",
                                "monitoring_text": "当前还没有形成可直接用于未来监控优先级的组合分层结果。",
                                "coverage_text": "当前组合收口仍处于可比结果较少、证据仍有限的阶段。",
                                "caution_text": "组合收口只用于研究比较，不构成投资建议。",
                            }
                        else:
                            combination_retention_summary_df = combination_retention_prepared.get(
                                "management_display_df",
                                combination_retention_prepared.get(
                                    "summary_display_df", pd.DataFrame()
                                ),
                            )
                            combination_retention_metrics = combination_retention_prepared.get(
                                "metrics",
                                {
                                    "combo_count": 0,
                                    "primary_count": 0,
                                    "observe_count": 0,
                                    "downgraded_count": 0,
                                    "leading_primary_combo": None,
                                    "leading_primary_status": "当前暂无主线",
                                    "monitor_ready_count": 0,
                                    "champion_count": 0,
                                    "challenger_count": 0,
                                    "experimental_count": 0,
                                    "leading_champion_combo": None,
                                    "leading_champion_status": "当前暂无 Champion",
                                    "leading_challenger_combo": None,
                                    "future_live_focus_count": 0,
                                    "workflow_clarity_label": "主线仍待定",
                                },
                            )
                            combination_retention_interpretation = (
                                combination_retention_prepared.get(
                                    "interpretation",
                                    {
                                        "overall_text": "当前组合收口结果仍有限。",
                                        "path_text": "当前还没有形成足够清晰的主线路径。",
                                        "evidence_text": "当前还没有足够证据判断哪些组合应升级或降级。",
                                        "champion_text": "当前还没有形成足够清晰的 Champion。",
                                        "challenger_text": "当前还没有形成足够清晰的 Challenger。",
                                        "downgraded_text": "当前还没有形成足够清晰的降级组合判断。",
                                        "clarity_text": "当前主线组合管理仍不够清晰。",
                                        "monitoring_text": "当前还没有形成可直接用于未来监控优先级的组合分层结果。",
                                        "coverage_text": "当前组合收口仍处于可比结果较少、证据仍有限的阶段。",
                                        "caution_text": "组合收口只用于研究比较，不构成投资建议。",
                                    },
                                )
                            )

                        st.subheader("Champion vs Challenger / 组合分层管理")
                        st.caption("这一层会把联合比较、广覆盖验证与证据增厚已经形成的证据收口成更直接的组合管理判断：哪组组合应保留为 Champion 主线，哪几组更适合作为 Challenger，哪些应降级为 Experimental / 降级组合。")
                        if candidate_rule_layers_stale:
                            st.caption("当前样本、特征或规则已经变化，但组合管理层仍未按新设定刷新；点击上方“刷新后验与规则研究”后，这里会更新 Champion / Challenger 判断。")
                        if candidate_replay_stale:
                            st.caption("当前样本、特征或规则已经变化，但组合管理层的回放证据仍未按新设定刷新；点击上方“运行滚动回放”后，这里会更新 Champion / Challenger / Experimental 判断。")

                        retention_metric_col1, retention_metric_col2, retention_metric_col3, retention_metric_col4 = st.columns(4, gap="medium")
                        retention_metric_col1.metric(
                            "Champion 数",
                            combination_retention_metrics["champion_count"],
                            f"纳入管理 {combination_retention_metrics['combo_count']} 组",
                        )
                        retention_metric_col2.metric(
                            "Challenger 数",
                            combination_retention_metrics["challenger_count"],
                            f"未来监控候选 {combination_retention_metrics['future_live_focus_count']} 组",
                        )
                        retention_metric_col3.metric(
                            "Experimental / 降级数",
                            combination_retention_metrics["experimental_count"],
                            combination_retention_metrics["workflow_clarity_label"],
                        )
                        retention_metric_col4.metric(
                            "当前 Champion",
                            combination_retention_metrics["leading_champion_combo"] or "当前未定",
                            combination_retention_metrics["leading_champion_status"],
                        )
                        st.caption(
                            combination_retention_interpretation.get(
                                "overall_text", "当前组合收口结果仍有限。"
                            )
                        )

                        if combination_retention_summary_df.empty:
                            if broader_coverage_prepared is None:
                                st.info("当前组合管理层还没有刷新。先生成上方“联合比较”和“广覆盖验证”结果后，这里才会判断哪些组合值得保留为 Champion 或 Challenger。")
                            else:
                                st.info("当前还没有足够的组合证据来形成 Champion vs Challenger 判断。")
                        else:
                            st.subheader("组合管理摘要表")
                            st.caption("表格会把模型、因子、规则组合的 posterior / replay 摘要、当前证据强度、组合管理状态与简要理由放到一起，帮助你快速判断哪些组合适合留作 Champion，哪些继续作为 Challenger，哪些应降级。")
                            st.dataframe(
                                combination_retention_summary_df[
                                    [
                                        "组合管理排序",
                                        "组合名称",
                                        "模型",
                                        "特征配置",
                                        "规则设定",
                                        "后验 / 回放摘要",
                                        "证据强度",
                                        "组合管理状态",
                                        "未来监控优先级",
                                        "组合管理理由",
                                    ]
                                ],
                                use_container_width=True,
                                hide_index=True,
                                height=min(
                                    max(240, 110 + len(combination_retention_summary_df) * 35),
                                    500,
                                ),
                                column_config={
                                    "组合管理排序": st.column_config.TextColumn("排序", width="small"),
                                    "组合名称": st.column_config.TextColumn("组合名称", width="medium"),
                                    "模型": st.column_config.TextColumn("模型", width="medium"),
                                    "特征配置": st.column_config.TextColumn("特征配置", width="medium"),
                                    "规则设定": st.column_config.TextColumn("规则设定", width="medium"),
                                    "后验 / 回放摘要": st.column_config.TextColumn("后验 / 回放摘要", width="large"),
                                    "证据强度": st.column_config.TextColumn("证据强度", width="small"),
                                    "组合管理状态": st.column_config.TextColumn("组合管理状态", width="medium"),
                                    "未来监控优先级": st.column_config.TextColumn("未来监控优先级", width="medium"),
                                    "组合管理理由": st.column_config.TextColumn("组合管理理由", width="large"),
                                },
                            )

                        retention_note_col1, retention_note_col2, retention_note_col3, retention_note_col4 = st.columns(4, gap="medium")
                        retention_note_col1.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Champion Read</div>
                                <div class="interpret-value">主线组合</div>
                                <div class="interpret-text">{combination_retention_interpretation.get("champion_text", "当前还没有形成足够清晰的 Champion。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        retention_note_col2.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Challenger Read</div>
                                <div class="interpret-value">挑战组合</div>
                                <div class="interpret-text">{combination_retention_interpretation.get("challenger_text", "当前还没有形成足够清晰的 Challenger。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        retention_note_col3.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Downgrade Read</div>
                                <div class="interpret-value">降级判断</div>
                                <div class="interpret-text">{combination_retention_interpretation.get("downgraded_text", "当前还没有形成足够清晰的降级组合判断。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        retention_note_col4.markdown(
                            f"""
                            <div class="interpret-card">
                                <div class="interpret-label">Workflow Clarity</div>
                                <div class="interpret-value">路径清晰度</div>
                                <div class="interpret-text">{combination_retention_interpretation.get("overall_text", "当前组合收口结果仍有限。")}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.caption(combination_retention_interpretation.get("clarity_text", "当前主线组合管理仍不够清晰。"))
                        st.caption(combination_retention_interpretation.get("monitoring_text", "当前还没有形成可直接用于未来监控优先级的组合分层结果。"))
                        st.caption(combination_retention_interpretation.get("coverage_text", "当前组合收口仍处于可比结果较少、证据仍有限的阶段。"))
                        st.caption(combination_retention_interpretation.get("caution_text", "组合收口只用于研究比较，不构成投资建议。"))

                        st.subheader("近实时监控 / 当前候选与优先股票")
                        st.caption("这一层只负责当前候选池、观察池、人工复核门和优先关注股票的近实时监控：看最新价格、涨跌幅、更新时间和当前层级状态，但不会改写 posterior、replay 或规则校准这些历史研究结论。")
                        if candidate_rule_layers_stale:
                            st.caption("当前样本、特征或规则已经变化，但监控层仍沿用上一轮结果；点击上方“刷新后验与规则研究”后，这里会同步更新。")

                        monitoring_catalog = get_market_monitoring_catalog()
                        monitoring_source_options = monitoring_catalog.get("sources", [])
                        monitoring_refresh_options = monitoring_catalog.get(
                            "refresh_intervals", []
                        )
                        monitoring_source_labels = {
                            option.get("value"): option.get("label", option.get("value"))
                            for option in monitoring_source_options
                        }
                        monitoring_refresh_labels = {
                            int(option.get("seconds", 0)): option.get(
                                "label", f"每 {int(option.get('seconds', 0))} 秒"
                            )
                            for option in monitoring_refresh_options
                        }
                        monitoring_source_values = list(monitoring_source_labels.keys()) or [
                            "follow_research",
                            "sample_local",
                        ]
                        monitoring_refresh_values = list(monitoring_refresh_labels.keys()) or [
                            0,
                            5,
                            10,
                            30,
                        ]
                        source_widget_key = "market_monitor_source_mode_widget"
                        refresh_widget_key = "market_monitor_refresh_interval_widget"
                        if source_widget_key not in st.session_state:
                            st.session_state[source_widget_key] = st.session_state.get(
                                "market_monitor_source_mode", "follow_research"
                            )
                        if refresh_widget_key not in st.session_state:
                            st.session_state[refresh_widget_key] = int(
                                st.session_state.get(
                                    "market_monitor_refresh_interval_seconds", 0
                                )
                            )

                        monitor_control_col1, monitor_control_col2, monitor_control_col3 = st.columns(
                            [0.42, 0.28, 0.3], gap="medium"
                        )
                        with monitor_control_col1:
                            selected_monitoring_source_raw = st.selectbox(
                                "监控数据源",
                                monitoring_source_values,
                                index=max(
                                    0,
                                    monitoring_source_values.index(
                                        st.session_state.get(source_widget_key, "follow_research")
                                    ),
                                )
                                if st.session_state.get(source_widget_key, "follow_research")
                                in monitoring_source_values
                                else 0,
                                format_func=lambda value: monitoring_source_labels.get(
                                    value, value
                                ),
                                key=source_widget_key,
                                help="跟随研究数据源更稳；近实时监控会优先使用 qt.gtimg，失败时会先回退最近成功缓存，再回退上传数据或本地样例。",
                            )
                        with monitor_control_col2:
                            selected_monitor_refresh_seconds = st.selectbox(
                                "自动刷新",
                                monitoring_refresh_values,
                                index=max(
                                    0,
                                    monitoring_refresh_values.index(
                                        int(st.session_state.get(refresh_widget_key, 0))
                                    ),
                                )
                                if int(st.session_state.get(refresh_widget_key, 0))
                                in monitoring_refresh_values
                                else 0,
                                format_func=lambda value: monitoring_refresh_labels.get(
                                    int(value), f"每 {int(value)} 秒"
                                ),
                                key=refresh_widget_key,
                                help="手动刷新最稳；自动刷新目前是轻量轮询，不会改写历史研究结论。",
                            )
                        with monitor_control_col3:
                            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
                            if st.button(
                                "手动刷新监控",
                                key="market_monitor_manual_refresh_button",
                                use_container_width=True,
                            ):
                                st.session_state["market_monitor_refresh_nonce"] = int(
                                    st.session_state.get("market_monitor_refresh_nonce", 0)
                                ) + 1

                        monitoring_source_mode = (
                            selected_monitoring_source_raw
                            if selected_monitoring_source_raw == "follow_research"
                            else normalize_market_data_source(selected_monitoring_source_raw)
                        )
                        monitoring_refresh_interval_seconds = normalize_monitor_refresh_interval(
                            selected_monitor_refresh_seconds
                        )
                        st.session_state["market_monitor_source_mode"] = (
                            monitoring_source_mode
                        )
                        st.session_state[
                            "market_monitor_refresh_interval_seconds"
                        ] = monitoring_refresh_interval_seconds

                        st.caption(
                            f"当前监控源：{monitoring_source_labels.get(selected_monitoring_source_raw, selected_monitoring_source_raw)}；"
                            f" 刷新方式：{monitoring_refresh_labels.get(monitoring_refresh_interval_seconds, '手动刷新')}。"
                            " 这层只用于当前 watchlist / 优先股票监控，不构成自动执行。"
                        )

                        @st.fragment(
                            run_every=(
                                monitoring_refresh_interval_seconds
                                if monitoring_refresh_interval_seconds > 0
                                else None
                            )
                        )
                        def render_market_monitoring_fragment(
                            candidate_snapshot_df=(
                                candidate_pool_df
                                if "candidate_pool_df" in locals()
                                else pd.DataFrame()
                            ),
                            candidate_snapshot_summary=(
                                candidate_summary
                                if "candidate_summary" in locals()
                                else {}
                            ),
                            review_snapshot_df=(
                                candidate_review_prepared.get("summary_df", pd.DataFrame())
                                if "candidate_review_prepared" in locals()
                                else pd.DataFrame()
                            ),
                            retention_snapshot_df=(
                                combination_retention_prepared.get("summary_df", pd.DataFrame())
                                if combination_retention_prepared is not None
                                else pd.DataFrame()
                            ),
                            calibration_snapshot_metrics=(
                                candidate_calibration_metrics
                                if "candidate_calibration_metrics" in locals()
                                else {}
                            ),
                            context_snapshot_metrics=(
                                candidate_context_metrics
                                if "candidate_context_metrics" in locals()
                                else {}
                            ),
                        ):
                            current_monitoring_source_mode = st.session_state.get(
                                "market_monitor_source_mode", "follow_research"
                            )
                            current_monitoring_refresh_interval_seconds = normalize_monitor_refresh_interval(
                                st.session_state.get(
                                    "market_monitor_refresh_interval_seconds", 0
                                )
                            )
                            current_refresh_token = build_market_monitor_refresh_token(
                                current_monitoring_refresh_interval_seconds,
                                st.session_state.get(
                                    "market_monitor_refresh_nonce", 0
                                ),
                            )
                            current_leading_rule = (
                                calibration_snapshot_metrics.get("leading_rule") or ""
                            )
                            current_context_label = (
                                context_snapshot_metrics.get("context_label")
                                or context_snapshot_metrics.get("leading_context")
                                or ""
                            )

                            market_monitor_prepared = None
                            market_monitor_signature = build_market_monitor_signature(
                                analysis_signature,
                                primary_model_name,
                                selected_feature_groups,
                                selected_candidate_preset,
                                active_data_source,
                                current_monitoring_source_mode,
                                current_monitoring_refresh_interval_seconds,
                                current_refresh_token,
                                active_ticker_list,
                                candidate_snapshot_summary.get("priority_ticker"),
                                current_leading_rule,
                                current_context_label,
                            )
                            cached_market_monitor_signature = st.session_state.get(
                                "market_monitor_snapshot_signature"
                            )
                            if (
                                cached_market_monitor_signature
                                == market_monitor_signature
                                and st.session_state.get("market_monitor_snapshot_cache")
                                is not None
                            ):
                                market_monitor_prepared = st.session_state[
                                    "market_monitor_snapshot_cache"
                                ]
                            else:
                                previous_market_monitor_prepared = st.session_state.get(
                                    "market_monitor_snapshot_cache"
                                ) or {}
                                market_monitor_compute_start = time.perf_counter()
                                market_monitor_prepared = (
                                    analysis_core.build_market_monitor_snapshot(
                                        active_data_source,
                                        active_uploaded_df,
                                        active_ticker_list,
                                        candidate_df=candidate_snapshot_df,
                                        candidate_summary=candidate_snapshot_summary,
                                        review_summary_df=review_snapshot_df,
                                        retention_summary_df=retention_snapshot_df,
                                        monitoring_data_source=current_monitoring_source_mode,
                                        refresh_interval_seconds=current_monitoring_refresh_interval_seconds,
                                        refresh_token=current_refresh_token,
                                        previous_monitor_state=dict(
                                            previous_market_monitor_prepared.get("records", {}).get(
                                                "alert_state", {}
                                            )
                                            if isinstance(previous_market_monitor_prepared, dict)
                                            else {}
                                        ),
                                        previous_alert_log=list(
                                            previous_market_monitor_prepared.get("records", {}).get(
                                                "alert_log", []
                                            )
                                            if isinstance(previous_market_monitor_prepared, dict)
                                            else []
                                        ),
                                        leading_rule=current_leading_rule,
                                        context_label=current_context_label,
                                    )
                                )
                                current_perf_metrics = dict(
                                    st.session_state.get(
                                        "analysis_perf_metrics",
                                        analysis_perf_metrics,
                                    )
                                    or {}
                                )
                                current_perf_metrics[
                                    "market_monitor_snapshot_seconds"
                                ] = round(
                                    time.perf_counter() - market_monitor_compute_start,
                                    3,
                                )
                                st.session_state["market_monitor_snapshot_cache"] = (
                                    market_monitor_prepared
                                )
                                st.session_state[
                                    "market_monitor_snapshot_signature"
                                ] = market_monitor_signature
                                st.session_state[
                                    "analysis_perf_metrics"
                                ] = current_perf_metrics

                            market_monitor_metric_defaults = {
                                "watchlist_count": 0,
                                "valid_quote_count": 0,
                                "candidate_count": 0,
                                "watch_count": 0,
                                "review_ready_count": 0,
                                "review_cautious_count": 0,
                                "review_defer_count": 0,
                                "priority_ticker": "",
                                "priority_change_pct": pd.NA,
                                "priority_candidate_tier": "当前无",
                                "priority_review_status": "当前无",
                                "priority_last_price": pd.NA,
                                "priority_reason_summary": "当前优先原因仍有限。",
                                "priority_risk_summary": "当前风险提示仍有限。",
                                "last_update_text": "当前无更新",
                                "source_label": "当前无可用数据源",
                                "requested_source_label": "当前无",
                                "requested_source_role_label": "当前无",
                                "requested_source_detail_text": "当前无",
                                "active_source_label": "当前无可用数据源",
                                "active_source_role_label": "当前无",
                                "active_source_detail_text": "当前无",
                                "provider_status": "empty",
                                "provider_issue_label": "当前无 provider 读数",
                                "source_quality_status": "empty",
                                "source_quality_label": "当前无可用快照",
                                "fallback_state_label": "当前无回退",
                                "fallback_summary_text": "当前无回退",
                                "source_semantics_text": "当前监控源语义仍有限。",
                                "primary_provider_label": "当前无",
                                "secondary_provider_label": "当前无",
                                "provider_chain_text": "当前无 provider 链路",
                                "provider_switch_count": 0,
                                "recent_provider_event": "当前无 provider 事件",
                                "cache_age_text": "当前无缓存年龄",
                                "freshness_status": "empty",
                                "freshness_label": "当前无可用快照",
                                "fallback_active": False,
                                "fallback_reason": "",
                                "fetched_at_text": "当前无更新",
                                "refresh_interval_seconds": current_monitoring_refresh_interval_seconds,
                                "primary_combo_name": None,
                                "primary_combo_status": "当前暂无主线",
                                "primary_combo_text": "当前还没有明确主线组合",
                                "alert_count": 0,
                                "new_alert_count": 0,
                                "high_priority_alert_count": 0,
                                "warning_alert_count": 0,
                                "attention_alert_count": 0,
                                "info_alert_count": 0,
                                "data_quality_alert_count": 0,
                                "suppressed_alert_count": 0,
                                "latest_alert_title": "当前无提醒",
                                "latest_alert_level": "当前无",
                                "latest_alert_group": "当前无",
                                "notification_center_status": "当前平稳",
                            }
                            market_monitor_interpretation_defaults = {
                                "overall_text": "当前市场快照准备层尚未生成。",
                                "source_text": "完成候选池和主线路径研究后，这里会生成 watchlist / 优先股票的近实时快照。",
                                "priority_text": "当前优先关注股票快照仍有限。",
                                "watchlist_text": "当前 watchlist 监控快照仍有限。",
                                "freshness_text": "当前还没有可用于近实时监控的最新更新时间。",
                                "resilience_text": "当前还没有形成可读的监控源韧性摘要。",
                                "alerts_text": "当前还没有形成需要特别提示的盘中提醒。",
                                "notification_center_text": "当前通知中心还没有形成需要单独聚焦的提醒。",
                                "dedupe_text": "当前提醒治理层还没有形成需要去重或冷却抑制的记录。",
                                "data_quality_text": "当前没有额外的数据质量提醒。",
                                "boundary_text": "这层只用于当前候选 / watchlist 的近实时监控，不会改写 posterior、replay 或规则校准这些历史研究结论。",
                                "caution_text": "市场快照层只用于近实时监控准备，不构成自动执行或投资建议。",
                            }

                            if market_monitor_prepared is None:
                                market_monitor_watchlist_df = pd.DataFrame()
                                market_monitor_priority_df = pd.DataFrame()
                                market_monitor_source_resilience_df = pd.DataFrame()
                                market_monitor_source_event_log_df = pd.DataFrame()
                                market_monitor_provider_attempts_df = pd.DataFrame()
                                market_monitor_group_summary_df = pd.DataFrame()
                                market_monitor_review_focus_df = pd.DataFrame()
                                market_monitor_alert_group_df = pd.DataFrame()
                                market_monitor_notification_center_df = pd.DataFrame()
                                market_monitor_current_alerts_df = pd.DataFrame()
                                market_monitor_recent_alert_log_df = pd.DataFrame()
                                market_monitor_chart_df = pd.DataFrame()
                                market_monitor_metrics = dict(market_monitor_metric_defaults)
                                market_monitor_priority_card = {}
                                market_monitor_interpretation = dict(
                                    market_monitor_interpretation_defaults
                                )
                            else:
                                market_monitor_watchlist_df = market_monitor_prepared.get(
                                    "watchlist_display_df", pd.DataFrame()
                                )
                                market_monitor_priority_df = market_monitor_prepared.get(
                                    "priority_display_df",
                                    market_monitor_prepared.get(
                                        "priority_snapshot_df", pd.DataFrame()
                                    ),
                                )
                                market_monitor_source_resilience_df = market_monitor_prepared.get(
                                    "source_resilience_display_df", pd.DataFrame()
                                )
                                market_monitor_source_event_log_df = market_monitor_prepared.get(
                                    "source_event_log_display_df", pd.DataFrame()
                                )
                                market_monitor_provider_attempts_df = market_monitor_prepared.get(
                                    "provider_attempts_display_df", pd.DataFrame()
                                )
                                market_monitor_group_summary_df = market_monitor_prepared.get(
                                    "monitor_group_display_df", pd.DataFrame()
                                )
                                market_monitor_review_focus_df = market_monitor_prepared.get(
                                    "review_focus_display_df", pd.DataFrame()
                                )
                                market_monitor_alert_group_df = market_monitor_prepared.get(
                                    "alert_group_display_df", pd.DataFrame()
                                )
                                market_monitor_notification_center_df = market_monitor_prepared.get(
                                    "notification_center_display_df", pd.DataFrame()
                                )
                                market_monitor_current_alerts_df = market_monitor_prepared.get(
                                    "current_alerts_display_df", pd.DataFrame()
                                )
                                market_monitor_recent_alert_log_df = market_monitor_prepared.get(
                                    "recent_alert_log_display_df", pd.DataFrame()
                                )
                                market_monitor_chart_df = market_monitor_prepared.get(
                                    "chart_df", pd.DataFrame()
                                )
                                market_monitor_metrics = {
                                    **market_monitor_metric_defaults,
                                    **dict(market_monitor_prepared.get("metrics", {})),
                                }
                                market_monitor_priority_card = market_monitor_prepared.get(
                                    "records", {}
                                ).get("priority_card", {})
                                market_monitor_interpretation = {
                                    **market_monitor_interpretation_defaults,
                                    **dict(market_monitor_prepared.get("interpretation", {})),
                                }

                            market_metric_col1, market_metric_col2, market_metric_col3, market_metric_col4, market_metric_col5, market_metric_col6 = st.columns(
                                6, gap="medium"
                            )
                            market_metric_col1.metric(
                                "watchlist 快照覆盖数",
                                market_monitor_metrics["watchlist_count"],
                                market_monitor_metrics.get(
                                    "active_source_detail_text",
                                    market_monitor_metrics.get(
                                        "active_source_label",
                                        market_monitor_metrics.get("source_label", "当前无"),
                                    ),
                                ),
                            )
                            market_metric_col2.metric(
                                "数据时效",
                                market_monitor_metrics.get("freshness_label", "当前无"),
                                market_monitor_metrics.get("fetched_at_text", "当前无更新"),
                            )
                            market_metric_col3.metric(
                                "当前候选池",
                                market_monitor_metrics["candidate_count"],
                                f"观察池 {market_monitor_metrics['watch_count']}",
                            )
                            market_metric_col4.metric(
                                "人工复核层",
                                market_monitor_metrics["review_ready_count"],
                                f"谨慎复核 {market_monitor_metrics['review_cautious_count']}",
                            )
                            market_metric_col5.metric(
                                "当前优先关注股票",
                                market_monitor_metrics["priority_ticker"] or "当前无",
                                (
                                    "-"
                                    if pd.isna(
                                        market_monitor_metrics.get(
                                            "priority_change_pct", pd.NA
                                        )
                                    )
                                    else f"{market_monitor_metrics.get('priority_change_pct'):.2%}"
                                ),
                            )
                            market_metric_col6.metric(
                                "当前主线路径",
                                market_monitor_metrics["primary_combo_name"] or "当前未定",
                                f"{market_monitor_metrics['primary_combo_status']} ｜ {market_monitor_metrics['last_update_text']}",
                            )
                            if market_monitor_metrics.get("fallback_active"):
                                st.caption(
                                    market_monitor_metrics.get(
                                        "fallback_summary_text",
                                        f"当前 live 快照已进入 {market_monitor_metrics.get('fallback_state_label', '回退状态')}：{market_monitor_metrics.get('fallback_reason') or market_monitor_metrics.get('recent_provider_event', '当前 live provider 暂不可用')}。"
                                    )
                                )
                            st.caption(
                                market_monitor_interpretation.get(
                                    "overall_text", "当前市场快照准备结果仍有限。"
                                )
                            )
                            source_metric_col1, source_metric_col2, source_metric_col3, source_metric_col4 = st.columns(
                                4, gap="medium"
                            )
                            source_metric_col1.metric(
                                "请求源 / 实际输出源",
                                market_monitor_metrics.get("requested_source_detail_text", market_monitor_metrics.get("requested_source_label", "当前无")),
                                market_monitor_metrics.get("active_source_detail_text", market_monitor_metrics.get("active_source_label", "当前无")),
                            )
                            source_metric_col2.metric(
                                "监控质量",
                                market_monitor_metrics.get("source_quality_label", "当前无"),
                                market_monitor_metrics.get("freshness_label", "当前无"),
                            )
                            source_metric_col3.metric(
                                "回退状态",
                                market_monitor_metrics.get("fallback_state_label", "当前无回退"),
                                market_monitor_metrics.get("provider_issue_label", "当前无 provider 读数"),
                            )
                            source_metric_col4.metric(
                                "provider 切换次数",
                                market_monitor_metrics.get("provider_switch_count", 0),
                                market_monitor_metrics.get("cache_age_text", "当前无缓存年龄"),
                            )
                            st.caption(
                                market_monitor_metrics.get(
                                    "source_semantics_text",
                                    market_monitor_interpretation.get(
                                        "resilience_text",
                                        "当前还没有形成可读的监控源韧性摘要。",
                                    ),
                                )
                            )
                            source_panel_col1, source_panel_col2 = st.columns([1.05, 0.95], gap="medium")
                            with source_panel_col1:
                                st.subheader("监控源韧性摘要")
                                st.caption(
                                    market_monitor_interpretation.get(
                                        "source_text",
                                        "当前还没有形成可读的市场快照来源信息。",
                                    )
                                )
                                if market_monitor_source_resilience_df.empty:
                                    st.info("当前还没有形成可读的监控源韧性摘要。开始一次近实时监控抓取后，这里会显示请求源、激活源、provider 状态、source quality 和回退状态。")
                                else:
                                    st.dataframe(
                                        market_monitor_source_resilience_df[
                                            [
                                                "请求源",
                                                "激活源",
                                                "主 provider",
                                                "次 provider",
                                                "provider 状态",
                                                "provider 读法",
                                                "source quality",
                                                "回退状态",
                                                "数据时效",
                                                "最近 provider 事件",
                                                "provider 切换次数",
                                                "缓存年龄",
                                            ]
                                        ],
                                        use_container_width=True,
                                        hide_index=True,
                                        height=min(
                                            max(
                                                150,
                                                90 + len(market_monitor_source_resilience_df) * 35,
                                            ),
                                            240,
                                        ),
                                    )
                            with source_panel_col2:
                                st.subheader("最近 provider 事件")
                                st.caption(
                                    market_monitor_interpretation.get(
                                        "freshness_text",
                                        "当前还没有可用于近实时监控的最新更新时间。",
                                    )
                                )
                                if market_monitor_source_event_log_df.empty:
                                    st.info("当前还没有 provider 切换、回退或恢复事件。后续刷新发现状态变化时，这里会累积最近事件。")
                                else:
                                    st.dataframe(
                                        market_monitor_source_event_log_df[
                                            [
                                                "事件时间",
                                                "事件类型",
                                                "请求源",
                                                "激活源",
                                                "provider 状态",
                                                "source quality",
                                                "回退状态",
                                                "事件说明",
                                            ]
                                        ],
                                        use_container_width=True,
                                        hide_index=True,
                                        height=min(
                                            max(
                                                170,
                                                90 + len(market_monitor_source_event_log_df) * 35,
                                            ),
                                            300,
                                        ),
                                    )
                                if not market_monitor_provider_attempts_df.empty:
                                    st.caption("本轮 provider 尝试记录")
                                    st.dataframe(
                                        market_monitor_provider_attempts_df[
                                            [
                                                "provider",
                                                "角色",
                                                "阶段",
                                                "provider 状态",
                                                "结果",
                                                "实际输出源",
                                                "回退状态",
                                                "说明",
                                            ]
                                        ],
                                        use_container_width=True,
                                        hide_index=True,
                                        height=min(
                                            max(
                                                140,
                                                90 + len(market_monitor_provider_attempts_df) * 35,
                                            ),
                                            240,
                                        ),
                                    )
                            alert_metric_col1, alert_metric_col2, alert_metric_col3, alert_metric_col4 = st.columns(
                                4, gap="medium"
                            )
                            alert_metric_col1.metric(
                                "通知中心状态",
                                market_monitor_metrics.get("notification_center_status", "当前平稳"),
                                market_monitor_metrics.get("latest_alert_group", "当前无"),
                            )
                            alert_metric_col2.metric(
                                "新提醒",
                                market_monitor_metrics.get("new_alert_count", 0),
                                market_monitor_metrics.get("latest_alert_title", "当前无提醒"),
                            )
                            alert_metric_col3.metric(
                                "警示 / 关注 / 信息",
                                market_monitor_metrics.get("warning_alert_count", 0),
                                f"{market_monitor_metrics.get('attention_alert_count', 0)} / {market_monitor_metrics.get('info_alert_count', 0)}",
                            )
                            alert_metric_col4.metric(
                                "去重抑制",
                                market_monitor_metrics.get("suppressed_alert_count", 0),
                                market_monitor_metrics.get("fetched_at_text", "当前无更新"),
                            )
                            st.caption(
                                market_monitor_interpretation.get(
                                    "notification_summary",
                                    market_monitor_interpretation.get(
                                    "notification_center_text",
                                    "当前通知中心还没有形成需要单独聚焦的提醒。",
                                    ),
                                )
                            )
                            st.caption(
                                market_monitor_interpretation.get(
                                    "dedupe_text",
                                    "当前提醒治理层还没有形成需要去重或冷却抑制的记录。",
                                )
                            )
                            alert_panel_col1, alert_panel_col2 = st.columns([1.05, 0.95], gap="medium")
                            with alert_panel_col1:
                                st.subheader("通知中心 / 当前提醒")
                                st.caption(
                                    market_monitor_interpretation.get(
                                        "alerts_text",
                                        "当前还没有形成需要特别提示的盘中提醒。",
                                    )
                                )
                                if market_monitor_notification_center_df.empty:
                                    st.info("当前还没有形成新的盘中提醒。这里会按级别和分组整理候选层变化、人工复核门变化、优先股票变化和数据质量提醒。")
                                else:
                                    st.dataframe(
                                        market_monitor_notification_center_df[
                                            [
                                                "新状态",
                                                "级别",
                                                "分组",
                                                "提醒摘要",
                                                "关注对象",
                                                "当前状态",
                                                "触发时间",
                                            ]
                                        ],
                                        use_container_width=True,
                                        hide_index=True,
                                        height=min(
                                            max(
                                                170,
                                                90 + len(market_monitor_notification_center_df) * 35,
                                            ),
                                            320,
                                        ),
                                        column_config={
                                            "新状态": st.column_config.TextColumn("新状态", width="small"),
                                            "级别": st.column_config.TextColumn("级别", width="small"),
                                            "分组": st.column_config.TextColumn("分组", width="medium"),
                                            "提醒摘要": st.column_config.TextColumn("提醒摘要", width="large"),
                                            "关注对象": st.column_config.TextColumn("关注对象", width="small"),
                                            "当前状态": st.column_config.TextColumn("当前状态", width="small"),
                                            "触发时间": st.column_config.TextColumn("触发时间", width="small"),
                                        },
                                    )
                            with alert_panel_col2:
                                st.subheader("提醒分组与最近记录")
                                st.caption(
                                    market_monitor_interpretation.get(
                                        "data_quality_text",
                                        "当前没有额外的数据质量提醒。",
                                    )
                                )
                                if market_monitor_alert_group_df.empty:
                                    st.info("当前还没有足够的提醒来形成通知中心分组。")
                                else:
                                    st.dataframe(
                                        market_monitor_alert_group_df[
                                            [
                                                "提醒分组",
                                                "当前提醒数",
                                                "新提醒数",
                                                "警示",
                                                "关注",
                                                "信息",
                                                "最新提醒",
                                            ]
                                        ],
                                        use_container_width=True,
                                        hide_index=True,
                                        height=min(max(150, 90 + len(market_monitor_alert_group_df) * 35), 260),
                                        column_config={
                                            "提醒分组": st.column_config.TextColumn("提醒分组", width="medium"),
                                            "当前提醒数": st.column_config.NumberColumn("当前提醒数", width="small"),
                                            "新提醒数": st.column_config.NumberColumn("新提醒数", width="small"),
                                            "警示": st.column_config.NumberColumn("警示", width="small"),
                                            "关注": st.column_config.NumberColumn("关注", width="small"),
                                            "信息": st.column_config.NumberColumn("信息", width="small"),
                                            "最新提醒": st.column_config.TextColumn("最新提醒", width="large"),
                                        },
                                    )
                                if market_monitor_recent_alert_log_df.empty:
                                    st.info("当前还没有可回看的提醒记录。后续刷新或自动轮询发现变化时，这里会累积最近触发列表。")
                                else:
                                    st.dataframe(
                                        market_monitor_recent_alert_log_df[
                                            [
                                                "最近触发时间",
                                                "级别",
                                                "分组",
                                                "提醒摘要",
                                                "重复次数",
                                                "新状态",
                                            ]
                                        ],
                                        use_container_width=True,
                                        hide_index=True,
                                        height=min(
                                            max(
                                                170,
                                                90 + len(market_monitor_recent_alert_log_df) * 35,
                                            ),
                                            320,
                                        ),
                                        column_config={
                                            "最近触发时间": st.column_config.TextColumn("最近触发", width="small"),
                                            "级别": st.column_config.TextColumn("级别", width="small"),
                                            "分组": st.column_config.TextColumn("分组", width="medium"),
                                            "提醒摘要": st.column_config.TextColumn("提醒摘要", width="large"),
                                            "重复次数": st.column_config.NumberColumn("重复次数", width="small"),
                                            "新状态": st.column_config.TextColumn("通知状态", width="small"),
                                        },
                                    )

                            if market_monitor_watchlist_df.empty:
                                st.info("当前还没有足够的候选/watchlist 结果来形成近实时监控层。完成上方候选池与主线路径研究后，这里会生成优先股票和 watchlist 的当前状态监控。")
                            else:
                                market_table_col, market_side_col = st.columns(
                                    [1.18, 0.82], gap="medium"
                                )
                                with market_table_col:
                                    st.subheader("当前 watchlist 监控摘要")
                                    st.caption("先看当前候选池、观察池和人工复核门在近实时快照里的分布，再看具体名单的最新价格、涨跌幅和当前层级状态。")
                                    if market_monitor_group_summary_df.empty:
                                        st.info("当前还没有足够的候选 / 复核结果来生成监控摘要分组。")
                                    else:
                                        st.dataframe(
                                            market_monitor_group_summary_df,
                                            use_container_width=True,
                                            hide_index=True,
                                            height=min(
                                                max(
                                                    170,
                                                    90
                                                    + len(market_monitor_group_summary_df)
                                                    * 35,
                                                ),
                                                320,
                                            ),
                                            column_config={
                                                "监控分组": st.column_config.TextColumn(
                                                    "监控分组", width="small"
                                                ),
                                                "股票数": st.column_config.NumberColumn(
                                                    "股票数", width="small"
                                                ),
                                                "有效行情数": st.column_config.NumberColumn(
                                                    "有效行情数", width="small"
                                                ),
                                                "上涨数": st.column_config.NumberColumn(
                                                    "上涨数", width="small"
                                                ),
                                                "下跌数": st.column_config.NumberColumn(
                                                    "下跌数", width="small"
                                                ),
                                                "平均涨跌幅": st.column_config.TextColumn(
                                                    "平均涨跌幅", width="small"
                                                ),
                                                "最新更新": st.column_config.TextColumn(
                                                    "最新更新", width="small"
                                                ),
                                                "当前监控说明": st.column_config.TextColumn(
                                                    "当前监控说明", width="large"
                                                ),
                                            },
                                        )

                                    st.caption("当前关注清单")
                                    st.dataframe(
                                        market_monitor_watchlist_df[
                                            [
                                                "股票代码",
                                                "候选层级",
                                                "人工复核门",
                                                "当前排名",
                                                "最新日期",
                                                "最新价",
                                                "涨跌幅",
                                                "日内振幅",
                                                "相对20日均量",
                                                "数据状态",
                                                "当前证据",
                                                "复核理由",
                                                "主要风险",
                                            ]
                                        ],
                                        use_container_width=True,
                                        hide_index=True,
                                        height=min(
                                            max(
                                                220,
                                                110
                                                + len(market_monitor_watchlist_df) * 35,
                                            ),
                                            460,
                                        ),
                                        column_config={
                                            "股票代码": st.column_config.TextColumn(
                                                "股票代码", width="small"
                                            ),
                                            "候选层级": st.column_config.TextColumn(
                                                "候选层级", width="small"
                                            ),
                                            "人工复核门": st.column_config.TextColumn(
                                                "人工复核门", width="small"
                                            ),
                                            "当前排名": st.column_config.TextColumn(
                                                "当前排名", width="small"
                                            ),
                                            "最新日期": st.column_config.TextColumn(
                                                "最新日期", width="small"
                                            ),
                                            "最新价": st.column_config.TextColumn(
                                                "最新价", width="small"
                                            ),
                                            "涨跌幅": st.column_config.TextColumn(
                                                "涨跌幅", width="small"
                                            ),
                                            "日内振幅": st.column_config.TextColumn(
                                                "日内振幅", width="small"
                                            ),
                                            "相对20日均量": st.column_config.TextColumn(
                                                "相对20日均量", width="small"
                                            ),
                                            "数据状态": st.column_config.TextColumn(
                                                "数据状态", width="small"
                                            ),
                                            "当前证据": st.column_config.TextColumn(
                                                "当前证据", width="small"
                                            ),
                                            "复核理由": st.column_config.TextColumn(
                                                "复核理由", width="large"
                                            ),
                                            "主要风险": st.column_config.TextColumn(
                                                "主要风险", width="large"
                                            ),
                                        },
                                    )

                                with market_side_col:
                                    st.subheader("优先股票监控卡")
                                    priority_ticker_text = (
                                        market_monitor_priority_card.get("ticker")
                                        or market_monitor_metrics.get("priority_ticker")
                                        or "当前无"
                                    )
                                    priority_price_text = (
                                        market_monitor_priority_card.get("last_price_text")
                                        or (
                                            "-"
                                            if pd.isna(
                                                market_monitor_metrics.get(
                                                    "priority_last_price", pd.NA
                                                )
                                            )
                                            else f"{market_monitor_metrics.get('priority_last_price'):.2f}"
                                        )
                                    )
                                    priority_change_text = (
                                        market_monitor_priority_card.get("change_text")
                                        or (
                                            "-"
                                            if pd.isna(
                                                market_monitor_metrics.get(
                                                    "priority_change_pct", pd.NA
                                                )
                                            )
                                            else f"{market_monitor_metrics.get('priority_change_pct'):.2%}"
                                        )
                                    )
                                    st.markdown(
                                        f"""
                                        <div class="metric-grid compact-grid">
                                            <div class="metric-card">
                                                <div class="metric-label">当前优先关注股票</div>
                                                <div class="metric-value">{priority_ticker_text}</div>
                                                <div class="metric-help">{market_monitor_metrics.get("primary_combo_text", "当前还没有明确主线组合")}</div>
                                            </div>
                                            <div class="metric-card">
                                                <div class="metric-label">最新价 / 涨跌幅</div>
                                                <div class="metric-value">{priority_price_text}</div>
                                                <div class="metric-help">{priority_change_text} ｜ {market_monitor_metrics.get("last_update_text", "当前无更新")}</div>
                                            </div>
                                                <div class="metric-card">
                                                    <div class="metric-label">当前层级 / 人工复核门</div>
                                                <div class="metric-value">{market_monitor_metrics.get("priority_candidate_tier", "当前无")} / {market_monitor_metrics.get("priority_review_status", "当前无")}</div>
                                                <div class="metric-help">{market_monitor_metrics.get("priority_reason", market_monitor_metrics.get("priority_reason_summary", "只用于当前人工决策支持，不代表自动执行。"))}</div>
                                            </div>
                                            <div class="metric-card">
                                                <div class="metric-label">数据源 / 时效</div>
                                                <div class="metric-value">{market_monitor_metrics.get("active_source_detail_text", market_monitor_metrics.get("active_source_label", market_monitor_metrics.get("source_label", "当前无")))}</div>
                                                <div class="metric-help">{market_monitor_metrics.get("source_semantics_text", market_monitor_metrics.get("freshness_label", "当前无"))} ｜ {market_monitor_metrics.get("risk_note", market_monitor_metrics.get("priority_risk_summary", "当前风险提示仍有限。"))}</div>
                                            </div>
                                        </div>
                                        """,
                                        unsafe_allow_html=True,
                                    )

                                    if not market_monitor_priority_df.empty:
                                        st.caption("当前优先股票快照")
                                        st.dataframe(
                                            market_monitor_priority_df,
                                            use_container_width=True,
                                            hide_index=True,
                                            height=min(
                                                max(
                                                    110,
                                                    70 + len(market_monitor_priority_df) * 35,
                                                ),
                                                180,
                                            ),
                                        )

                                    st.caption("当前可人工复核 / 需谨慎复核名单")
                                    if market_monitor_review_focus_df.empty:
                                        st.info("当前还没有进入可人工复核或需谨慎复核的名字。")
                                    else:
                                        st.dataframe(
                                            market_monitor_review_focus_df[
                                                [
                                                    "股票代码",
                                                    "候选层级",
                                                    "人工复核门",
                                                    "最新日期",
                                                    "最新价",
                                                    "涨跌幅",
                                                    "复核理由",
                                                    "主要风险",
                                                ]
                                            ],
                                            use_container_width=True,
                                            hide_index=True,
                                            height=min(
                                                max(
                                                    170,
                                                    90
                                                    + len(market_monitor_review_focus_df)
                                                    * 35,
                                                ),
                                                280,
                                            ),
                                        )

                                    st.subheader("watchlist 涨跌幅快照图")
                                    st.caption("图表更适合快速扫读：当前 shortlist 里哪些名字相对更强、哪些名字出现明显回撤。")
                                    if market_monitor_chart_df.empty:
                                        st.info("当前还没有足够的 market snapshot 图表数据。")
                                    else:
                                        market_chart = px.bar(
                                            market_monitor_chart_df,
                                            x="涨跌幅",
                                            y="股票代码",
                                            orientation="h",
                                            text="涨跌幅标签",
                                            color="涨跌幅",
                                            color_continuous_scale=[
                                                "#0F8C4A",
                                                "#BCCCDC",
                                                "#D64545",
                                            ],
                                        )
                                        market_chart.update_traces(
                                            textposition="outside",
                                            cliponaxis=False,
                                            marker_line_color="#ffffff",
                                            marker_line_width=1.0,
                                        )
                                        market_chart.update_layout(
                                            template="plotly_white",
                                            paper_bgcolor="#ffffff",
                                            plot_bgcolor="#ffffff",
                                            margin=dict(l=20, r=65, t=8, b=20),
                                            font=dict(color="#243b53"),
                                            coloraxis_showscale=False,
                                            height=max(
                                                280,
                                                100 + len(market_monitor_chart_df) * 40,
                                            ),
                                        )
                                        market_chart.update_xaxes(
                                            showgrid=True,
                                            gridcolor="#e9eff5",
                                            zeroline=True,
                                            zerolinecolor="#bcccdc",
                                            title_text="当前涨跌幅",
                                        )
                                        market_chart.update_yaxes(
                                            showgrid=False, title_text="股票代码"
                                        )
                                        st.plotly_chart(
                                            market_chart, use_container_width=True
                                        )

                            market_note_col1, market_note_col2, market_note_col3 = st.columns(
                                3, gap="medium"
                            )
                            market_note_col1.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Market Snapshot</div>
                                    <div class="interpret-value">整体判断</div>
                                    <div class="interpret-text">{market_monitor_interpretation.get("overall_text", "当前市场快照准备结果仍有限。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            market_note_col2.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Source Boundary</div>
                                    <div class="interpret-value">时效与边界</div>
                                    <div class="interpret-text">{market_monitor_interpretation.get("freshness_summary", market_monitor_interpretation.get("freshness_text", market_monitor_interpretation.get("source_text", "当前还没有形成可读的市场快照来源信息。")))}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            market_note_col3.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Priority Focus</div>
                                    <div class="interpret-value">优先跟进</div>
                                    <div class="interpret-text">{market_monitor_interpretation.get("priority_text", "当前优先关注股票快照仍有限。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            st.caption(
                                market_monitor_interpretation.get(
                                    "watchlist_text", "当前 watchlist 监控快照仍有限。"
                                )
                            )
                            st.caption(
                                market_monitor_interpretation.get(
                                    "monitoring_boundary_text",
                                    market_monitor_interpretation.get(
                                    "boundary_text",
                                    "这层只用于当前候选 / watchlist 的近实时监控，不会改写 posterior、replay 或规则校准这些历史研究结论。",
                                    ),
                                )
                            )
                            st.caption(
                                market_monitor_interpretation.get(
                                    "caution_text",
                                    "市场快照层只用于近实时监控准备，不构成自动执行或投资建议。",
                                )
                            )

                        render_market_monitoring_fragment()

                        st.subheader("研究快照回看")
                        st.caption("这一层会把当前研究结论保存成时间快照，帮助你在后续运行里回看候选池、领先规则、主场景和后验判断是延续、变化还是切换。")
                        snapshot_metric_col1, snapshot_metric_col2, snapshot_metric_col3, snapshot_metric_col4 = st.columns(4, gap="medium")
                        snapshot_metric_col1.metric("已保存快照数", research_snapshot_metrics["snapshot_count"])
                        snapshot_metric_col2.metric(
                            "重复出现候选股票数",
                            research_snapshot_metrics["recurring_candidate_count"],
                            "跨快照重复进入候选池",
                        )
                        snapshot_metric_col3.metric(
                            "当前重复候选数",
                            research_snapshot_metrics["current_recurring_count"],
                            "当前候选里在近期重复出现的名字",
                        )
                        snapshot_metric_col4.metric(
                            "领先规则切换次数",
                            research_snapshot_metrics["rule_shift_count"],
                            f"主场景切换 {research_snapshot_metrics['context_shift_count']} 次",
                        )

                        if research_snapshot_summary_df.empty:
                            st.info("当前还没有已保存的研究快照。完成一次分析后，这里会自动记录当前结论。")
                        else:
                            snapshot_table_col, snapshot_chart_col = st.columns([1.2, 0.9], gap="medium")
                            with snapshot_table_col:
                                st.subheader("历史研究快照")
                                st.caption("表格更适合做周期复盘：看候选池数量、优先关注股票、领先规则、主场景和主要后验结论是如何随时间变化的。")
                                st.dataframe(
                                    research_snapshot_summary_df,
                                    use_container_width=True,
                                    hide_index=True,
                                    height=min(max(220, 110 + len(research_snapshot_summary_df) * 35), 520),
                                    column_config={
                                        "时间": st.column_config.TextColumn("时间", width="medium"),
                                        "研究模式": st.column_config.TextColumn("研究模式", width="small"),
                                        "股票范围": st.column_config.TextColumn("股票范围", width="large"),
                                        "当前候选池数量": st.column_config.NumberColumn("当前候选池数量", width="small"),
                                        "可人工复核数量": st.column_config.NumberColumn("可人工复核数量", width="small"),
                                        "当前优先关注股票": st.column_config.TextColumn("当前优先关注股票", width="small"),
                                        "当前相对领先规则": st.column_config.TextColumn("当前相对领先规则", width="small"),
                                        "当前主场景": st.column_config.TextColumn("当前主场景", width="medium"),
                                        "主要后验结论": st.column_config.TextColumn("主要后验结论", width="large"),
                                        "当前风险提示": st.column_config.TextColumn("当前风险提示", width="large"),
                                    },
                                )

                            with snapshot_chart_col:
                                st.subheader("近期快照变化")
                                st.caption("图里只保留最关键的两个量：候选池数量和可人工复核数量，用来快速看当前研究结论是在扩张、收缩，还是保持平稳。")
                                if research_snapshot_chart_df.empty:
                                    st.info("当前快照数量不足，暂不生成变化图。")
                                else:
                                    snapshot_chart_source_df = research_snapshot_chart_df.copy()
                                    snapshot_chart_source_df = snapshot_chart_source_df.sort_values("时间")
                                    snapshot_chart = px.line(
                                        snapshot_chart_source_df,
                                        x="时间",
                                        y=["当前候选池数量", "可人工复核数量"],
                                        markers=True,
                                    )
                                    snapshot_chart.update_layout(
                                        template="plotly_white",
                                        paper_bgcolor="#ffffff",
                                        plot_bgcolor="#ffffff",
                                        margin=dict(l=20, r=20, t=8, b=20),
                                        font=dict(color="#243b53"),
                                        legend=dict(
                                            orientation="h",
                                            yanchor="bottom",
                                            y=1.01,
                                            xanchor="right",
                                            x=1.0,
                                            title_text="",
                                        ),
                                        height=320,
                                    )
                                    snapshot_chart.update_xaxes(showgrid=False, title_text="快照时间")
                                    snapshot_chart.update_yaxes(
                                        showgrid=True,
                                        gridcolor="#e9eff5",
                                        zeroline=False,
                                        title_text="数量",
                                    )
                                    st.plotly_chart(snapshot_chart, use_container_width=True)

                            snapshot_note_col1, snapshot_note_col2, snapshot_note_col3 = st.columns(3, gap="medium")
                            snapshot_note_col1.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Snapshot Review</div>
                                    <div class="interpret-value">当前复盘</div>
                                    <div class="interpret-text">{research_snapshot_interpretation.get("overall_text", "当前快照回看结果仍有限。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            snapshot_note_col2.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Recurring Names</div>
                                    <div class="interpret-value">候选重复性</div>
                                    <div class="interpret-text">{research_snapshot_interpretation.get("candidate_text", "当前还无法判断候选名字是在重复还是切换。")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            snapshot_note_col3.markdown(
                                f"""
                                <div class="interpret-card">
                                    <div class="interpret-label">Rule & Context</div>
                                    <div class="interpret-value">规则与场景</div>
                                    <div class="interpret-text">{research_snapshot_interpretation.get("rule_text", "当前还无法判断规则和主场景是否稳定。")} {research_snapshot_interpretation.get("caution_text", "")}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                            st.subheader("快照差异钻取")
                            st.caption("这里会直接比较两条快照，帮助判断最近一次研究变化是集中在少数名字，还是已经扩散到候选层、人工复核门、领先规则和主场景。")
                            snapshot_option_records = st.session_state["research_snapshot_records"][:MAX_RESEARCH_SNAPSHOTS]
                            if len(snapshot_option_records) < 2:
                                st.info("当前快照数量还不足 2 条，暂不生成快照差异对比。")
                            else:
                                snapshot_option_labels = [
                                    (
                                        f"{record.get('timestamp', '当前无时间')}｜"
                                        f"{record.get('research_mode', '当前无模式')}｜"
                                        f"优先 {record.get('priority_ticker') or '当前无'}｜"
                                        f"规则 {record.get('leading_rule') or '当前无'}"
                                    )
                                    for record in snapshot_option_records
                                ]
                                compare_control_col1, compare_control_col2 = st.columns(2, gap="medium")
                                selected_latest_snapshot_idx = compare_control_col1.selectbox(
                                    "当前快照",
                                    options=list(range(len(snapshot_option_records))),
                                    index=0,
                                    format_func=lambda idx: snapshot_option_labels[idx],
                                    key="snapshot_diff_latest_idx",
                                )
                                selected_previous_snapshot_idx = compare_control_col2.selectbox(
                                    "对比基准快照",
                                    options=list(range(len(snapshot_option_records))),
                                    index=1 if len(snapshot_option_records) > 1 else 0,
                                    format_func=lambda idx: snapshot_option_labels[idx],
                                    key="snapshot_diff_previous_idx",
                                )
                                snapshot_difference_service_result = run_snapshot_review_service(
                                    build_snapshot_review_request(
                                        {
                                            "snapshot_records": snapshot_option_records,
                                            "latest_snapshot": snapshot_option_records[
                                                selected_latest_snapshot_idx
                                            ],
                                            "previous_snapshot": snapshot_option_records[
                                                selected_previous_snapshot_idx
                                            ],
                                        }
                                    )
                                )
                                snapshot_difference_prepared = snapshot_difference_service_result[
                                    "raw_result"
                                ]["difference_prepared"]
                                snapshot_difference_summary_df = snapshot_difference_prepared["summary_display_df"]
                                snapshot_difference_metrics = snapshot_difference_prepared["metrics"]
                                snapshot_difference_summary = snapshot_difference_prepared["summary"]
                                snapshot_difference_interpretation = snapshot_difference_prepared["interpretation"]

                                st.caption(snapshot_difference_summary.get("comparison_label", "当前快照差异说明仍有限。"))
                                if selected_latest_snapshot_idx == selected_previous_snapshot_idx:
                                    st.caption("当前选中了同一条快照作为对比基准，因此这里更像在查看同一研究快照的静态摘要。")

                                snapshot_diff_metric_col1, snapshot_diff_metric_col2, snapshot_diff_metric_col3, snapshot_diff_metric_col4 = st.columns(4, gap="medium")
                                latest_snapshot_for_compare = snapshot_option_records[selected_latest_snapshot_idx]
                                snapshot_diff_metric_col1.metric(
                                    "当前候选池数量",
                                    int(latest_snapshot_for_compare.get("candidate_count", 0) or 0),
                                    f"{snapshot_difference_metrics['candidate_delta']:+d}",
                                )
                                snapshot_diff_metric_col2.metric(
                                    "当前可人工复核数量",
                                    int(latest_snapshot_for_compare.get("review_ready_count", 0) or 0),
                                    f"{snapshot_difference_metrics['review_ready_delta']:+d}",
                                )
                                snapshot_diff_metric_col3.metric(
                                    "当前优先关注股票",
                                    latest_snapshot_for_compare.get("priority_ticker") or "当前无",
                                    "已变化" if snapshot_difference_metrics["priority_changed"] else "未变化",
                                )
                                snapshot_diff_metric_col4.metric(
                                    "当前领先规则",
                                    latest_snapshot_for_compare.get("leading_rule") or "当前无",
                                    "已变化" if snapshot_difference_metrics["rule_changed"] else "未变化",
                                )

                                snapshot_diff_metric_col5, snapshot_diff_metric_col6, snapshot_diff_metric_col7, snapshot_diff_metric_col8 = st.columns(4, gap="medium")
                                snapshot_diff_metric_col5.metric(
                                    "当前主场景",
                                    latest_snapshot_for_compare.get("context_label") or "当前无",
                                    "已变化" if snapshot_difference_metrics["context_changed"] else "未变化",
                                )
                                snapshot_diff_metric_col6.metric(
                                    "候选池新增股票数",
                                    snapshot_difference_metrics["added_candidate_count"],
                                    "相对基准快照",
                                )
                                snapshot_diff_metric_col7.metric(
                                    "候选池移出股票数",
                                    snapshot_difference_metrics["removed_candidate_count"],
                                    "相对基准快照",
                                )
                                snapshot_diff_metric_col8.metric(
                                    "变化股票数",
                                    snapshot_difference_metrics["changed_stock_count"],
                                    (
                                        f"候选层 {snapshot_difference_metrics['tier_changed_count']} 只 / "
                                        f"人工复核 {snapshot_difference_metrics['review_changed_count']} 只"
                                    ),
                                )

                                st.caption(snapshot_difference_summary.get("priority_text", "当前优先关注股票变化说明仍有限。"))
                                st.caption(snapshot_difference_summary.get("rule_text", "当前领先规则和主场景变化说明仍有限。"))
                                st.caption(snapshot_difference_summary.get("candidate_text", "当前候选池新增或移出说明仍有限。"))

                                if snapshot_difference_summary_df.empty:
                                    st.info("当前选中快照之间没有识别到候选层或人工复核门的逐股票变化。")
                                else:
                                    st.subheader("逐股票快照变化")
                                    st.caption("表格更适合快速看：哪些股票新进入候选池、哪些名字移出候选池、哪些股票的候选层或人工复核门发生了变化。")
                                    st.dataframe(
                                        snapshot_difference_summary_df[
                                            [
                                                "股票代码",
                                                "候选层变化",
                                                "人工复核变化",
                                                "当前候选层",
                                                "当前人工复核门",
                                                "变化归类",
                                            ]
                                        ],
                                        use_container_width=True,
                                        hide_index=True,
                                        height=min(max(220, 110 + len(snapshot_difference_summary_df) * 35), 460),
                                        column_config={
                                            "股票代码": st.column_config.TextColumn("股票代码", width="small"),
                                            "候选层变化": st.column_config.TextColumn("候选层变化", width="medium"),
                                            "人工复核变化": st.column_config.TextColumn("人工复核变化", width="medium"),
                                            "当前候选层": st.column_config.TextColumn("当前候选层", width="small"),
                                            "当前人工复核门": st.column_config.TextColumn("当前人工复核门", width="small"),
                                            "变化归类": st.column_config.TextColumn("变化归类", width="medium"),
                                        },
                                    )

                                snapshot_diff_note_col1, snapshot_diff_note_col2, snapshot_diff_note_col3 = st.columns(3, gap="medium")
                                snapshot_diff_note_col1.markdown(
                                    f"""
                                    <div class="interpret-card">
                                        <div class="interpret-label">Snapshot Difference</div>
                                        <div class="interpret-value">整体变化</div>
                                        <div class="interpret-text">{snapshot_difference_interpretation.get("overall_text", "当前快照差异结果仍有限。")}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                                snapshot_diff_note_col2.markdown(
                                    f"""
                                    <div class="interpret-card">
                                        <div class="interpret-label">Change Breadth</div>
                                        <div class="interpret-value">变化范围</div>
                                        <div class="interpret-text">{snapshot_difference_interpretation.get("breadth_text", "当前还无法判断变化是集中还是扩散。")}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                                snapshot_diff_note_col3.markdown(
                                    f"""
                                    <div class="interpret-card">
                                        <div class="interpret-label">Possible Drivers</div>
                                        <div class="interpret-value">规则与场景</div>
                                        <div class="interpret-text">{snapshot_difference_interpretation.get("driver_text", "当前还无法判断规则或主场景是否解释了快照差异。")} {snapshot_difference_interpretation.get("caution_text", "")}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )

            cross_excess_spread = safe_metric_spread(
                cross_sectional_summary_df, "成本后超额收益"
            )
            cross_accuracy_spread = safe_metric_spread(
                cross_sectional_summary_df, "Accuracy"
            )
            cross_median_excess = (
                valid_cross_excess_df["成本后超额收益"].median()
                if not valid_cross_excess_df.empty
                else np.nan
            )
            cross_deviation_df = valid_cross_excess_df.copy()
            if not cross_deviation_df.empty:
                cross_deviation_df["相对中位数偏离"] = (
                    cross_deviation_df["成本后超额收益"] - cross_median_excess
                ).abs()
                cross_outlier_row = safe_metric_row(
                    cross_deviation_df,
                    "相对中位数偏离",
                    "max",
                )
            else:
                cross_outlier_row = None
            cross_has_clear_outlier = (
                len(valid_cross_excess_df) >= 3
                and cross_outlier_row is not None
                and cross_outlier_row["相对中位数偏离"] >= max(0.05, cross_excess_spread * 0.6)
            )
            cross_positive_ratio = (
                positive_cross_stock_count / len(valid_cross_excess_df)
                if not valid_cross_excess_df.empty
                else 0
            )
            cross_pool_is_large = len(valid_cross_excess_df) >= 6
            cross_positive_concentrated = (
                cross_pool_is_large
                and 0 < positive_cross_stock_count <= max(2, int(len(valid_cross_excess_df) * 0.35))
            )
            cross_leader_is_marginal = (
                not pd.isna(cross_leader_gap)
                and (
                    abs(cross_leader_gap) <= 0.01
                    or (
                        not pd.isna(cross_excess_spread)
                        and cross_excess_spread > 0
                        and abs(cross_leader_gap) <= cross_excess_spread * 0.2
                    )
                )
            )

            if valid_cross_excess_df.empty:
                cross_overall_text = "当前该指标无可比较值，暂时还无法判断不同股票之间是否存在稳定分化。"
            elif len(cross_sectional_summary_df) < 3:
                cross_overall_text = (
                    "当前纳入比较的股票还比较少，横截面结论更适合作为初步观察，"
                    " 暂时不宜把它理解为稳定的普遍规律。"
                )
            elif cross_excess_spread <= 0.03 and cross_accuracy_spread <= 0.05:
                cross_overall_text = (
                    f"当前几只股票之间的结果比较接近，成本后超额收益总体分布在 {cross_excess_spread:.2%} 的窄区间内。"
                    " 这说明当前结论暂时没有表现出很强的个股分化。"
                )
            elif cross_excess_spread <= 0.08:
                cross_overall_text = (
                    f"当前不同股票之间已经出现一定分化，成本后超额收益的跨度约为 {cross_excess_spread:.2%}。"
                    " 说明结论对个股仍有一定敏感性，但还没有完全失去可比性。"
                )
            elif cross_pool_is_large and cross_positive_concentrated:
                cross_overall_text = (
                    f"当前股票池里只有少数股票取得了正的成本后超额收益（{positive_cross_stock_count} / {len(valid_cross_excess_df)}），"
                    " 说明结果更多集中在个别名字上，而不是广泛分布在整个股票池里。"
                )
            else:
                cross_overall_text = (
                    f"当前不同股票之间的差异较大，成本后超额收益跨度达到 {cross_excess_spread:.2%}。"
                    " 说明这套结论目前仍然比较依赖具体股票，不宜直接视为普遍适用。"
                )

            if best_cross_stock_row is None or worst_cross_stock_row is None:
                cross_difference_text = "当前该指标无可比较值，暂时还不能判断哪些股票表现出更明显的横截面差异。"
            elif best_cross_stock_row["股票代码"] == worst_cross_stock_row["股票代码"]:
                cross_difference_text = "当前只有一只股票形成有效结果，所以还看不出明显的股票间差异。"
            elif cross_has_clear_outlier:
                cross_difference_text = (
                    f"{cross_outlier_row['股票代码']} 相对当前股票组的中位水平偏离更明显，"
                    f" 成本后超额收益与中位数的差距约为 {cross_outlier_row['相对中位数偏离']:.2%}。"
                    " 这说明当前至少有一只股票的行为明显不同于其他样本。"
                )
            elif cross_leader_is_marginal:
                cross_difference_text = (
                    f"{best_cross_stock_row['股票代码']} 当前仍排在前面，"
                    f" 但与下一只股票的差距只有 {cross_leader_gap:.2%}，更适合理解为相对略占优。"
                )
            else:
                cross_difference_text = (
                    f"{best_cross_stock_row['股票代码']} 当前相对更强（{best_cross_stock_row['成本后超额收益']:.2%}），"
                    f" 而 {worst_cross_stock_row['股票代码']} 相对更弱（{worst_cross_stock_row['成本后超额收益']:.2%}）。"
                )
                if cross_excess_spread > 0.08:
                    cross_difference_text += " 但当前差异更像是整体分化加大，而不一定只是单一异常股票造成。"
                else:
                    cross_difference_text += " 这说明股票之间已有差异，但暂时还没有明显的单一异常点。"

            if valid_cross_excess_df.empty:
                cross_conclusion_text = "当前无有效横截面超额收益结果，暂时还不能判断这套结论更偏普适还是更偏个股。"
            elif positive_cross_stock_count == len(valid_cross_excess_df):
                cross_conclusion_text = (
                    "当前纳入比较的有效股票都取得了正的成本后超额收益，"
                    " 说明这组结论在当前样本下具备一定的跨股票一致性。"
                )
            elif positive_cross_stock_count == 0:
                cross_conclusion_text = (
                    "当前纳入比较的有效股票都没有形成正的成本后超额收益，"
                    " 说明这套结论还没有表现出稳定的跨股票优势。"
                )
            elif cross_positive_ratio >= 0.7 and cross_excess_spread <= 0.05:
                cross_conclusion_text = (
                    f"当前大多数股票（{positive_cross_stock_count} / {len(valid_cross_excess_df)}）都跑赢了基准，"
                    " 而且横截面差异不算大，说明这套结论在当前样本下相对更有可泛化性。"
                )
            elif cross_positive_concentrated:
                cross_conclusion_text = (
                    f"当前只有 {positive_cross_stock_count} 只股票跑赢基准，"
                    " 而且正向结果主要集中在少数名字上，所以这套结论更适合当作局部有效的研究线索。"
                )
            else:
                cross_conclusion_text = (
                    f"当前有 {positive_cross_stock_count} 只股票跑赢基准，"
                    f"{len(valid_cross_excess_df) - positive_cross_stock_count} 只股票未跑赢。"
                    " 说明当前结论更像是部分股票有效，而不是已经稳定泛化到全部样本。"
                )

            st.subheader("横截面研究解读")
            cross_note_col1, cross_note_col2, cross_note_col3 = st.columns(3, gap="medium")
            cross_note_col1.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">Cross-Section</div>
                    <div class="interpret-value">整体分化</div>
                    <div class="interpret-text">{cross_overall_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            cross_note_col2.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">Relative Difference</div>
                    <div class="interpret-value">个股差异</div>
                    <div class="interpret-text">{cross_difference_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            cross_note_col3.markdown(
                f"""
                <div class="interpret-card">
                    <div class="interpret-label">Current Reading</div>
                    <div class="interpret-value">当前结论</div>
                    <div class="interpret-text">{cross_conclusion_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with analysis_tab.container(border=True, key="matrix_panel"):
        st.markdown('<div class="dashboard-kicker">Diagnostic View</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">混淆矩阵</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-desc">从分类结果角度查看当前多个模型的判断分布，便于快速比较稳定性与偏差。</div>', unsafe_allow_html=True)

        confusion_matrix_columns = st.columns(len(available_model_names), gap="medium")
        for matrix_column, model_name in zip(confusion_matrix_columns, available_model_names):
            model_confusion_matrix = pd.DataFrame(
                model_results[model_name]["confusion_matrix"],
                index=["实际下跌", "实际上涨"],
                columns=["预测下跌", "预测上涨"],
            )
            matrix_column.write(f"{model_name} 混淆矩阵")
            matrix_column.table(model_confusion_matrix)

    with analysis_tab.container(border=True, key="interpret_panel"):
        st.markdown('<div class="dashboard-kicker">Result Guide</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">结果解读</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-desc">结合当前测试结果，快速看出当前哪类模型更稳、哪个判断更积极，以及这些差异意味着什么。</div>', unsafe_allow_html=True)

        accuracy_values = {
            model_name: model_results[model_name]["accuracy"]
            for model_name in available_model_names
        }
        sorted_accuracy_values = sorted(
            accuracy_values.items(), key=lambda item: item[1], reverse=True
        )
        best_accuracy = sorted_accuracy_values[0][1]
        best_accuracy_models = [
            model_name
            for model_name, metric_value in sorted_accuracy_values
            if metric_value == best_accuracy
        ]
        second_accuracy = next(
            (
                metric_value
                for _, metric_value in sorted_accuracy_values
                if metric_value < best_accuracy
            ),
            best_accuracy,
        )
        accuracy_gap = best_accuracy - second_accuracy

        if len(best_accuracy_models) == len(sorted_accuracy_values):
            better_model_name = "多个模型并列"
            better_model_text = (
                f"当前 {format_model_name_list(best_accuracy_models)} 的准确率完全相同，"
                f"都为 {best_accuracy:.2%}。"
            )
        elif len(best_accuracy_models) == 1:
            better_model_name = best_accuracy_models[0]
            better_model_text = (
                f"当前准确率最高的模型是 {best_accuracy_models[0]}（{best_accuracy:.2%}），"
                f"领先下一档 {accuracy_gap:.2%}。"
            )
        else:
            better_model_name = "并列领先"
            better_model_text = (
                f"{format_model_name_list(best_accuracy_models)} 当前并列拥有最高准确率"
                f"（{best_accuracy:.2%}），整体领先下一档 {accuracy_gap:.2%}。"
            )

        precision_text = summarize_metric_leader(
            model_results,
            "precision",
            "精确率",
            "说明它在发出“上涨”判断时更不容易误报。",
        )
        recall_text = summarize_metric_leader(
            model_results,
            "recall",
            "召回率",
            "说明它更容易抓到真实上涨样本。",
        )
        f1_text = summarize_metric_leader(
            model_results,
            "f1",
            "F1",
            "说明它当前在准确性与覆盖率之间的整体平衡更好。",
        )

        st.info(
            f"{better_model_text} 这类比较只基于当前样本和当前测试期，"
            " 更适合做研究判断，不适合直接当成稳定结论。"
        )

        interpret_row1_col1, interpret_row1_col2 = st.columns(2, gap="medium")
        interpret_row2_col1, interpret_row2_col2 = st.columns(2, gap="medium")

        interpret_row1_col1.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">Accuracy Leader</div>
                <div class="interpret-value">{better_model_name}</div>
                <div class="interpret-text">
                    {better_model_text} 当前准确率差距为 {accuracy_gap:.2%}，可以先把它看作这一次测试里的领先模型。
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        interpret_row1_col2.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">Precision Insight</div>
                <div class="interpret-value">上涨判断质量</div>
                <div class="interpret-text">{precision_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        interpret_row2_col1.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">Recall Insight</div>
                <div class="interpret-value">上涨识别能力</div>
                <div class="interpret-text">{recall_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        interpret_row2_col2.markdown(
            f"""
            <div class="interpret-card">
                <div class="interpret-label">F1 Insight</div>
                <div class="interpret-value">综合平衡表现</div>
                <div class="interpret-text">{f1_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("提醒：当前结果仅用于原型演示与学习理解，不构成真实交易或投资决策建议。")

    with management_tab:
        render_workspace_group_header(
            "section-results-management",
            "Results Management",
            "结果管理",
            "把研究对比、最近研究记录和导出结果收在同一层，便于回看近期结论并继续整理输出。",
        )
        st.caption("这一层不再推进新的分析判断，而是把当前研究结果整理成可对比、可回看、可导出的工作流产出。")
        comparison_management_tab, history_management_tab, export_management_tab = management_tab.tabs(
            ["研究对比", "最近研究记录", "导出结果"]
        )

    comparison_export_df = pd.DataFrame()
    with comparison_management_tab.container(border=True, key="comparison_workspace_panel"):
        st.markdown('<div class="dashboard-kicker">Comparison Workspace</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">研究对比</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dashboard-panel-desc">把模型研究、策略比较、特征研究、稳健性、实验、多股票和最近研究记录收进同一层，便于按当前关心的维度快速筛选和横向比较。</div>',
            unsafe_allow_html=True,
        )

        if research_comparison_df.empty:
            st.info("当前还没有可用于对比的研究结果。完成一次分析后，这里会自动汇总可比较结果。")
        else:
            source_priority = [
                "模型研究",
                "策略比较",
                "特征研究",
                "稳健性验证",
                "参数实验",
                "横截面研究",
                "研究记录",
            ]
            source_options = [
                source_name for source_name in source_priority
                if source_name in research_comparison_df["来源"].dropna().unique().tolist()
            ]
            model_options = sorted(research_comparison_df["模型"].dropna().unique().tolist())
            strategy_options = sorted(research_comparison_df["策略"].dropna().unique().tolist())
            feature_options = sorted(research_comparison_df["特征配置"].dropna().unique().tolist())
            stock_options = sorted(research_comparison_df["股票代码"].dropna().unique().tolist())

            if "comparison_sources_selected" not in st.session_state:
                st.session_state["comparison_sources_selected"] = source_options
            if "comparison_models_selected" not in st.session_state:
                st.session_state["comparison_models_selected"] = model_options
            if "comparison_strategies_selected" not in st.session_state:
                st.session_state["comparison_strategies_selected"] = strategy_options
            if "comparison_features_selected" not in st.session_state:
                st.session_state["comparison_features_selected"] = feature_options
            if "comparison_stocks_selected" not in st.session_state:
                st.session_state["comparison_stocks_selected"] = stock_options
            if "comparison_history_scope" not in st.session_state:
                st.session_state["comparison_history_scope"] = "全部记录"

            compare_filter_col1, compare_filter_col2, compare_filter_col3 = st.columns(3, gap="medium")
            compare_filter_col4, compare_filter_col5, compare_filter_col6 = st.columns(3, gap="medium")

            with compare_filter_col1:
                selected_compare_sources = render_experiment_checklist(
                    "按研究来源筛选",
                    source_options,
                    "comparison_sources_selected",
                    "comparison_source",
                )
            with compare_filter_col2:
                selected_compare_models = render_experiment_checklist(
                    "按模型筛选",
                    model_options,
                    "comparison_models_selected",
                    "comparison_model",
                )
            with compare_filter_col3:
                selected_compare_strategies = render_experiment_checklist(
                    "按策略筛选",
                    strategy_options,
                    "comparison_strategies_selected",
                    "comparison_strategy",
                )
            with compare_filter_col4:
                selected_compare_features = render_experiment_checklist(
                    "按特征配置筛选",
                    feature_options,
                    "comparison_features_selected",
                    "comparison_feature",
                )
            with compare_filter_col5:
                selected_compare_stocks = render_experiment_checklist(
                    "按股票筛选",
                    stock_options,
                    "comparison_stocks_selected",
                    "comparison_stock",
                )
            with compare_filter_col6:
                with st.expander("研究记录范围", expanded=False):
                    history_scope = st.radio(
                        "研究记录范围",
                        options=["全部记录", "最近 3 条", "最近 5 条", "最近 10 条"],
                        key="comparison_history_scope",
                        label_visibility="collapsed",
                    )
                st.caption(f"当前范围：{history_scope}")

            comparison_filtered_df = research_comparison_df.copy()
            comparison_filtered_df = comparison_filtered_df[
                comparison_filtered_df["来源"].isin(selected_compare_sources)
                & comparison_filtered_df["模型"].isin(selected_compare_models)
                & comparison_filtered_df["策略"].isin(selected_compare_strategies)
                & comparison_filtered_df["特征配置"].isin(selected_compare_features)
                & comparison_filtered_df["股票代码"].isin(selected_compare_stocks)
            ].copy()

            if history_scope != "全部记录" and not comparison_filtered_df.empty:
                history_keep_count = int(history_scope.replace("最近 ", "").replace(" 条", ""))
                allowed_history_timestamps = {
                    record["timestamp"] for record in st.session_state["research_history_records"][:history_keep_count]
                }
                comparison_filtered_df = comparison_filtered_df[
                    (comparison_filtered_df["来源"] != "研究记录")
                    | (comparison_filtered_df["研究时间"].isin(allowed_history_timestamps))
                ].copy()

            if comparison_filtered_df.empty:
                st.info("当前筛选条件下没有可对比的结果。请放宽筛选范围后再查看。")
            else:
                comparison_filtered_df["对比标签"] = comparison_filtered_df.apply(
                    lambda row: f'{row["来源"]} · {row["比较对象"]}',
                    axis=1,
                )
                selected_comparison_count = len(comparison_filtered_df)
                valid_comparison_excess_df = get_valid_metric_df(
                    comparison_filtered_df,
                    ["成本后超额收益"],
                )
                positive_comparison_count = (
                    int((valid_comparison_excess_df["成本后超额收益"] > 0).sum())
                    if not valid_comparison_excess_df.empty
                    else 0
                )
                average_comparison_excess = (
                    valid_comparison_excess_df["成本后超额收益"].mean()
                    if not valid_comparison_excess_df.empty
                    else np.nan
                )
                best_comparison_row = safe_metric_row(
                    comparison_filtered_df, "成本后超额收益", "max"
                )

                compare_metric_col1, compare_metric_col2, compare_metric_col3, compare_metric_col4 = st.columns(4, gap="medium")
                compare_metric_col1.metric("纳入对比结果数", selected_comparison_count)
                compare_metric_col2.metric(
                    "正超额结果数",
                    f"{positive_comparison_count} / {len(valid_comparison_excess_df)}" if not valid_comparison_excess_df.empty else "当前该指标无可比较值",
                )
                compare_metric_col3.metric(
                    "平均成本后超额收益",
                    format_metric_value_or_fallback(
                        average_comparison_excess,
                        "percent",
                        "当前该指标无可比较值",
                    ),
                )
                compare_metric_col4.metric(
                    "当前相对领先项",
                    best_comparison_row["比较对象"] if best_comparison_row is not None else "样本不足",
                    (
                        f'{best_comparison_row["成本后超额收益"]:.2%}'
                        if best_comparison_row is not None
                        else "当前该指标无可比较值"
                    ),
                )

                st.caption("左侧表格保留当前筛选后的完整对比字段；右侧图表只提炼最关键的一项，用来快速看清相对强弱。")

                comparison_display_df = comparison_filtered_df[
                    [
                        "来源",
                        "比较对象",
                        "股票代码",
                        "模型",
                        "策略",
                        "特征配置",
                        "Accuracy",
                        "F1",
                        "成本后策略累计收益",
                        "成本后超额收益",
                        "成本后最大回撤",
                        "胜率",
                        "正超额窗口数",
                        "平均超额收益",
                    ]
                ].copy()
                comparison_display_df = comparison_display_df.rename(
                    columns={
                        "比较对象": "对比对象",
                        "成本后策略累计收益": "策略累计收益",
                    }
                )
                for column in [
                    "Accuracy",
                    "F1",
                    "策略累计收益",
                    "成本后超额收益",
                    "成本后最大回撤",
                    "胜率",
                    "平均超额收益",
                ]:
                    comparison_display_df[column] = comparison_display_df[column].map(
                        lambda value: format_comparison_display_value(value, "percent")
                    )
                comparison_display_df["正超额窗口数"] = comparison_display_df["正超额窗口数"].map(
                    lambda value: format_comparison_display_value(value, "integer")
                )
                for column in ["股票代码", "模型", "策略", "特征配置"]:
                    comparison_display_df[column] = comparison_display_df[column].map(
                        lambda value: format_comparison_display_value(value)
                    )
                comparison_export_df = comparison_display_df.copy()

                comparison_table_col, comparison_chart_col = st.columns([1.12, 1], gap="medium")
                with comparison_table_col:
                    st.subheader("完整对比表")
                    st.caption("这里保留更完整的字段，适合逐项横向比对。")
                    st.dataframe(
                        comparison_display_df,
                        use_container_width=True,
                        height=min(420, 120 + len(comparison_display_df) * 35),
                        column_config={
                            "来源": st.column_config.TextColumn("来源", width="small"),
                            "对比对象": st.column_config.TextColumn("对比对象", width="medium"),
                            "股票代码": st.column_config.TextColumn("股票代码", width="small"),
                            "模型": st.column_config.TextColumn("模型", width="medium"),
                            "策略": st.column_config.TextColumn("策略", width="small"),
                            "特征配置": st.column_config.TextColumn("特征配置", width="medium"),
                            "Accuracy": st.column_config.TextColumn("Accuracy", width="small"),
                            "F1": st.column_config.TextColumn("F1", width="small"),
                            "策略累计收益": st.column_config.TextColumn("策略累计收益", width="small"),
                            "成本后超额收益": st.column_config.TextColumn("成本后超额收益", width="small"),
                            "成本后最大回撤": st.column_config.TextColumn("成本后最大回撤", width="small"),
                            "胜率": st.column_config.TextColumn("胜率", width="small"),
                            "正超额窗口数": st.column_config.TextColumn("正超额窗口数", width="small"),
                            "平均超额收益": st.column_config.TextColumn("平均超额收益", width="small"),
                        },
                        hide_index=True,
                    )

                comparison_chart_source_df = safe_metric_sorted_df(
                    comparison_filtered_df,
                    "成本后超额收益",
                    ascending=False,
                ).copy()
                chart_truncated = False
                if len(comparison_chart_source_df) > 12:
                    comparison_chart_source_df = comparison_chart_source_df.head(12).copy()
                    chart_truncated = True
                comparison_chart_source_df = safe_metric_sorted_df(
                    comparison_chart_source_df,
                    "成本后超额收益",
                    ascending=True,
                ).copy()

                with comparison_chart_col:
                    st.subheader("关键差异图")
                    st.caption("这张图是摘要视图，只突出当前最关键的一项：成本后超额收益。")
                    if comparison_chart_source_df.empty:
                        st.info("当前该指标无可比较值，暂不生成研究对比差异图。")
                    else:
                        comparison_chart_source_df["超额收益标签"] = comparison_chart_source_df["成本后超额收益"].map(
                            lambda value: f"{value:.2%}"
                        )
                        comparison_chart_source_df["表现方向"] = comparison_chart_source_df["成本后超额收益"].apply(
                            lambda value: "相对更强" if value > 0 else "相对更弱"
                        )
                        comparison_chart = px.bar(
                            comparison_chart_source_df,
                            x="成本后超额收益",
                            y="对比标签",
                            orientation="h",
                            text="超额收益标签",
                            color="表现方向",
                            color_discrete_map={
                                "相对更强": "#1D4ED8",
                                "相对更弱": "#8DA2BF",
                            },
                        )
                        comparison_chart.update_traces(
                            textposition="outside",
                            marker_line_color="#ffffff",
                            marker_line_width=1.1,
                            hovertemplate=(
                                "来源: %{customdata[0]}<br>"
                                "比较对象: %{customdata[1]}<br>"
                                "成本后超额收益: %{x:.2%}<br>"
                                "<extra></extra>"
                            ),
                            customdata=comparison_chart_source_df[["来源", "比较对象"]].to_numpy(),
                        )
                        comparison_chart.update_layout(
                            template="plotly_white",
                            paper_bgcolor="#ffffff",
                            plot_bgcolor="#ffffff",
                            margin=dict(l=18, r=24, t=8, b=20),
                            font=dict(color="#243b53"),
                            height=max(360, 110 + len(comparison_chart_source_df) * 40),
                            showlegend=comparison_chart_source_df["表现方向"].nunique() > 1,
                            legend=dict(
                                orientation="h",
                                yanchor="bottom",
                                y=1.01,
                                xanchor="right",
                                x=1.0,
                                title_text="",
                            ),
                        )
                        comparison_chart.update_xaxes(
                            tickformat=".0%",
                            gridcolor="#e9eff5",
                            zeroline=True,
                            zerolinecolor="#94a3b8",
                            zerolinewidth=1.2,
                            linecolor="#d9e2ec",
                            title_text="成本后超额收益",
                        )
                        comparison_chart.update_yaxes(
                            showgrid=False,
                            linecolor="#d9e2ec",
                            title_text="",
                        )
                        st.plotly_chart(comparison_chart, use_container_width=True)
                        if chart_truncated:
                            st.caption("当前筛选结果较多，图表只展示成本后超额收益相对更靠前的前 12 项；完整结果请看左侧摘要表。")

                best_excess_row = safe_metric_row(
                    comparison_filtered_df, "成本后超额收益", "max"
                )
                best_drawdown_row = safe_metric_row(
                    comparison_filtered_df, "成本后最大回撤", "min"
                )
                best_win_rate_row = safe_metric_row(
                    comparison_filtered_df, "胜率", "max"
                )
                leader_counts = {}
                for leader_row in [best_excess_row, best_drawdown_row, best_win_rate_row]:
                    if leader_row is None:
                        continue
                    leader_key = leader_row["对比标签"]
                    leader_counts[leader_key] = leader_counts.get(leader_key, 0) + 1

                available_accuracy_df = comparison_filtered_df.dropna(subset=["Accuracy"])
                if not available_accuracy_df.empty:
                    best_accuracy_row = available_accuracy_df.loc[
                        available_accuracy_df["Accuracy"].idxmax()
                    ]
                    leader_key = best_accuracy_row["对比标签"]
                    leader_counts[leader_key] = leader_counts.get(leader_key, 0) + 1
                else:
                    best_accuracy_row = None

                available_f1_df = comparison_filtered_df.dropna(subset=["F1"])
                if not available_f1_df.empty:
                    best_f1_row = available_f1_df.loc[
                        available_f1_df["F1"].idxmax()
                    ]
                    leader_key = best_f1_row["对比标签"]
                    leader_counts[leader_key] = leader_counts.get(leader_key, 0) + 1
                else:
                    best_f1_row = None

                dominant_comparison_label = (
                    max(leader_counts, key=leader_counts.get)
                    if leader_counts
                    else None
                )
                dominant_comparison_score = (
                    leader_counts[dominant_comparison_label]
                    if dominant_comparison_label is not None
                    else 0
                )
                comparison_excess_spread = safe_metric_spread(
                    comparison_filtered_df, "成本后超额收益"
                )
                sorted_excess_df = safe_metric_sorted_df(
                    comparison_filtered_df,
                    "成本后超额收益",
                    ascending=False,
                ).reset_index(drop=True)
                comparison_excess_gap = (
                    sorted_excess_df.loc[0, "成本后超额收益"] - sorted_excess_df.loc[1, "成本后超额收益"]
                    if len(sorted_excess_df) > 1
                    else 0.0
                )

                if valid_comparison_excess_df.empty:
                    comparison_overall_text = "当前筛选结果里没有有效的超额收益可比较值，暂时还无法形成稳定的横向判断。"
                elif selected_comparison_count < 2:
                    comparison_overall_text = "当前筛选后只剩 1 条结果，更适合作为单点复核，还不足以形成真正的横向对比。"
                elif comparison_excess_spread <= 0.02:
                    comparison_overall_text = (
                        f"当前筛选结果的成本后超额收益总跨度只有 {comparison_excess_spread:.2%}，"
                        "整体差异较小，更像是轻微排序而不是明显分层。"
                    )
                elif dominant_comparison_score >= 3 and dominant_comparison_label is not None:
                    comparison_overall_text = (
                        f"{dominant_comparison_label} 当前在多个维度同时更靠前，"
                        "说明它不只是单点领先，而是表现出更完整的相对优势。"
                    )
                else:
                    comparison_overall_text = (
                        "当前不同结果在不同指标上各有领先，说明这组筛选结果更像是多维度拉扯，"
                        "而不是已经出现了非常明确的单一赢家。"
                    )

                if best_excess_row is None:
                    comparison_difference_text = "当前该指标无可比较值，暂时还不能判断谁在这组筛选结果里更占优。"
                elif comparison_excess_gap <= 0.01:
                    comparison_difference_text = (
                        f"{best_excess_row['对比标签']} 当前成本后超额收益最高（{best_excess_row['成本后超额收益']:.2%}），"
                        f" 但领先下一项的差距只有 {comparison_excess_gap:.2%}，目前仍应理解为相对略优。"
                    )
                elif best_drawdown_row is not None and best_excess_row["对比标签"] == best_drawdown_row["对比标签"]:
                    comparison_difference_text = (
                        f"{best_excess_row['对比标签']} 同时拿到了更高的成本后超额收益"
                        f"（{best_excess_row['成本后超额收益']:.2%}）和更轻的回撤"
                        f"（{best_drawdown_row['成本后最大回撤']:.2%}），"
                        "说明它在收益和风险两端都更均衡。"
                    )
                elif best_drawdown_row is None:
                    comparison_difference_text = (
                        f"{best_excess_row['对比标签']} 的成本后超额收益当前更高，"
                        " 但当前筛选结果里没有足够的有效回撤值，所以暂时还不能从风险侧做稳定比较。"
                    )
                else:
                    comparison_difference_text = (
                        f"{best_excess_row['对比标签']} 的成本后超额收益更高，"
                        f"但 {best_drawdown_row['对比标签']} 的回撤更轻。"
                        " 说明当前更像是收益与回撤之间的取舍，而不是单一方向全面占优。"
                    )

                if valid_comparison_excess_df.empty:
                    comparison_conclusion_text = "当前筛选范围里没有有效超额收益结果，所以这次比较更适合作为结果整理，而不是结论判断。"
                elif positive_comparison_count == len(valid_comparison_excess_df):
                    comparison_conclusion_text = (
                        f"当前筛选出来的 {len(valid_comparison_excess_df)} 项有效结果都形成了正的成本后超额收益，"
                        "说明在这组比较范围里，结论整体偏积极。"
                    )
                elif positive_comparison_count == 0:
                    comparison_conclusion_text = (
                        f"当前筛选出来的 {len(valid_comparison_excess_df)} 项有效结果都没有形成正的成本后超额收益，"
                        "说明这组比较里还没有看到明显占优的研究结果。"
                    )
                elif comparison_excess_spread <= 0.02:
                    comparison_conclusion_text = (
                        f"当前有 {positive_comparison_count} 项结果为正，"
                        f"{len(valid_comparison_excess_df) - positive_comparison_count} 项未跑赢，但总体差距并不大。"
                        " 现阶段更适合把它理解为证据偏混合，而不是结论已经明确。"
                    )
                else:
                    comparison_conclusion_text = (
                        f"当前有 {positive_comparison_count} 项结果跑赢基准，"
                        f"{len(valid_comparison_excess_df) - positive_comparison_count} 项未跑赢。"
                        " 说明这组筛选下的研究证据仍然是分化的，需要结合你的重点指标继续判断。"
                    )

                st.subheader("对比解读")
                comparison_note_col1, comparison_note_col2, comparison_note_col3 = st.columns(3, gap="medium")
                comparison_note_col1.markdown(
                    f"""
                    <div class="interpret-card">
                        <div class="interpret-label">Overall Comparison</div>
                        <div class="interpret-value">整体比较</div>
                        <div class="interpret-text">{comparison_overall_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                comparison_note_col2.markdown(
                    f"""
                    <div class="interpret-card">
                        <div class="interpret-label">Relative Difference</div>
                        <div class="interpret-value">关键差异</div>
                        <div class="interpret-text">{comparison_difference_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                comparison_note_col3.markdown(
                    f"""
                    <div class="interpret-card">
                        <div class="interpret-label">Current Reading</div>
                        <div class="interpret-value">当前结论</div>
                        <div class="interpret-text">{comparison_conclusion_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with history_management_tab.container(border=True, key="research_history_panel"):
        st.markdown('<div class="dashboard-kicker">Research Workflow</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">最近研究记录</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dashboard-panel-desc">在当前会话里保留最近几次成功分析，帮助回看参数变化、比较近期结论，并减少有价值结果在刷新后被忽略。</div>',
            unsafe_allow_html=True,
        )

        history_metric_col1, history_metric_col2, history_metric_col3 = st.columns(3, gap="medium")
        history_metric_col1.metric("已记录研究次数", len(st.session_state["research_history_records"]))
        history_metric_col2.metric("当前主策略", primary_strategy_label)
        history_metric_col3.metric("当前主模型", primary_model_name)

        if recent_research_history_display_df.empty:
            st.info("当前会话里还没有可展示的研究记录。完成一次成功分析后，这里会自动保留最近结果。")
        else:
            history_toolbar_col1, history_toolbar_col2 = st.columns([6.0, 0.65], gap="small")
            with history_toolbar_col2:
                with st.container(key="history_clear_action"):
                    if st.button("清空全部记录", key="clear_all_research_history"):
                        st.session_state["research_history_records"] = []
                        st.rerun()

            header_columns = st.columns([1.7, 0.82, 0.95, 1.2, 0.72, 0.66, 0.88, 0.88, 0.9, 0.72, 0.56], gap="small")
            header_labels = ["时间戳", "股票代码", "策略", "模型", "成本", "滑点", "策略收益", "超额收益", "最大回撤", "胜率", "操作"]
            for header_column, header_label in zip(header_columns[:-1], header_labels[:-1]):
                header_column.markdown(
                    f"<div class='history-header-cell'>{header_label}</div>",
                    unsafe_allow_html=True,
                )
            header_columns[-1].markdown(
                "<div class='history-header-cell history-header-cell--center'>操作</div>",
                unsafe_allow_html=True,
            )

            for record in st.session_state["research_history_records"][:MAX_RESEARCH_HISTORY]:
                history_row = build_research_history_row_display(record)
                row_columns = st.columns([1.7, 0.82, 0.95, 1.2, 0.72, 0.66, 0.88, 0.88, 0.9, 0.72, 0.56], gap="small")
                row_columns[0].markdown(
                    f"<div class='history-cell history-cell--compact history-cell--nowrap'>{history_row['时间戳']}</div>",
                    unsafe_allow_html=True,
                )
                row_columns[1].markdown(
                    f"<div class='history-cell history-cell--compact history-cell--nowrap'>{history_row['股票代码']}</div>",
                    unsafe_allow_html=True,
                )
                row_columns[2].markdown(
                    f"<div class='history-cell history-cell--compact history-cell--nowrap'>{history_row['策略']}</div>",
                    unsafe_allow_html=True,
                )
                row_columns[3].markdown(
                    f"<div class='history-cell history-cell--compact history-cell--nowrap'>{history_row['模型']}</div>",
                    unsafe_allow_html=True,
                )
                row_columns[4].markdown(
                    f"<div class='history-cell history-cell--nowrap'>{history_row['成本']}</div>",
                    unsafe_allow_html=True,
                )
                row_columns[5].markdown(
                    f"<div class='history-cell history-cell--nowrap'>{history_row['滑点']}</div>",
                    unsafe_allow_html=True,
                )
                row_columns[6].markdown(
                    f"<div class='history-cell history-cell--nowrap'>{history_row['策略累计收益']:.2%}</div>",
                    unsafe_allow_html=True,
                )
                row_columns[7].markdown(
                    f"<div class='history-cell history-cell--nowrap'>{history_row['超额收益']:.2%}</div>",
                    unsafe_allow_html=True,
                )
                row_columns[8].markdown(
                    f"<div class='history-cell history-cell--nowrap'>{history_row['最大回撤']:.2%}</div>",
                    unsafe_allow_html=True,
                )
                row_columns[9].markdown(
                    f"<div class='history-cell history-cell--nowrap'>{history_row['胜率']:.2%}</div>",
                    unsafe_allow_html=True,
                )
                with row_columns[10]:
                    with st.container(key=f"history_delete_action_{record['result_id']}"):
                        if st.button("删除", key=f"delete_record_{record['result_id']}"):
                            st.session_state["research_history_records"] = [
                                history_record
                                for history_record in st.session_state["research_history_records"]
                                if history_record["result_id"] != record["result_id"]
                            ]
                            st.rerun()

            st.caption("删除或清空只影响当前会话里的轻量研究记录，不会影响原始数据、回测结果或导出的文件。")
            st.caption("当前为会话级轻量记录：默认仅保留最近 10 次成功分析，按时间倒序显示。")

    with export_management_tab.container(border=True, key="export_panel"):
        st.markdown('<div class="dashboard-kicker">Export Center</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-title">导出结果</div>', unsafe_allow_html=True)
        st.markdown('<div class="dashboard-panel-desc">将当前筛选数据、模型结果、测试期验证结果、稳健性摘要、实验摘要、多股票研究摘要、研究摘要和最近研究记录下载为 CSV，便于保存和继续分析。</div>', unsafe_allow_html=True)

        export_group_col1, export_group_col2 = st.columns(2, gap="medium")

        with export_group_col1:
            with st.container(border=True):
                st.markdown('<div class="dashboard-panel-title">当前分析结果</div>', unsafe_allow_html=True)
                st.markdown('<div class="dashboard-panel-desc">导出当前页面对应的数据、模型结果、测试期验证和样本明细。</div>', unsafe_allow_html=True)
                current_export_row1_col1, current_export_row1_col2 = st.columns(2, gap="medium")
                current_export_row2_col1, current_export_row2_col2 = st.columns(2, gap="medium")

                current_export_row1_col1.download_button(
                    "下载当前筛选数据",
                    data=dataframe_to_csv_bytes(df),
                    file_name="filtered_stock_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                current_export_row1_col2.download_button(
                    "下载模型对比结果",
                    data=dataframe_to_csv_bytes(model_export_df),
                    file_name="model_comparison_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                current_export_row2_col1.download_button(
                    "下载测试期验证结果",
                    data=dataframe_to_csv_bytes(validation_export_df),
                    file_name="validation_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                current_export_row2_col2.download_button(
                    "下载当前样本组明细",
                    data=dataframe_to_csv_bytes(selected_samples_df),
                    file_name="selected_sample_group_details.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        with export_group_col2:
            with st.container(border=True):
                st.markdown('<div class="dashboard-panel-title">研究摘要</div>', unsafe_allow_html=True)
                st.markdown('<div class="dashboard-panel-desc">导出当前稳健性、实验组合和主研究配置对应的摘要结果。</div>', unsafe_allow_html=True)
                research_export_row1_col1, research_export_row1_col2 = st.columns(2, gap="medium")
                research_export_row2_col1, research_export_row2_col2 = st.columns(2, gap="medium")
                research_export_row3_col1, research_export_row3_col2 = st.columns(2, gap="medium")

                if not robustness_export_df.empty:
                    research_export_row1_col1.download_button(
                        "下载稳健性验证摘要",
                        data=dataframe_to_csv_bytes(robustness_export_df),
                        file_name="robustness_validation_summary.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                else:
                    research_export_row1_col1.info("当前稳健性结果不足，暂不提供导出。")
                if not experiment_export_df.empty:
                    research_export_row1_col2.download_button(
                        "下载实验摘要",
                        data=dataframe_to_csv_bytes(experiment_export_df),
                        file_name="experiment_summary.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                else:
                    research_export_row1_col2.info("当前实验结果不足，暂不提供导出。")

                research_export_row2_col1.download_button(
                    "导出当前研究摘要",
                    data=dataframe_to_csv_bytes(current_research_summary_export_df),
                    file_name="current_research_summary.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                if not cross_sectional_export_df.empty:
                    research_export_row2_col2.download_button(
                        "下载多股票研究摘要",
                        data=dataframe_to_csv_bytes(cross_sectional_export_df),
                        file_name="cross_sectional_research_summary.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                else:
                    research_export_row2_col2.info("当前没有可导出的多股票横截面摘要。")

                if not comparison_export_df.empty:
                    research_export_row3_col1.download_button(
                        "导出研究对比摘要",
                        data=dataframe_to_csv_bytes(comparison_export_df),
                        file_name="research_comparison_summary.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                else:
                    research_export_row3_col1.info("当前研究对比区没有可导出的筛选结果。")
                research_export_row3_col2.info("多股票研究摘要会跟随当前主模型、主策略、成本与稳健性设置一起变化。")

        with st.container(border=True):
            st.markdown('<div class="dashboard-panel-title">研究记录</div>', unsafe_allow_html=True)
            st.markdown('<div class="dashboard-panel-desc">导出当前会话中的轻量研究历史，便于后续回看近期实验结论。</div>', unsafe_allow_html=True)

            if not recent_research_history_export_df.empty:
                st.download_button(
                    "导出最近研究记录",
                    data=dataframe_to_csv_bytes(recent_research_history_export_df),
                    file_name="recent_research_history.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.info("当前会话里还没有研究记录可导出。")
