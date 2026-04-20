import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import streamlit as st

STANDARD_RESULT_RECORD_FIELDS = [
    "result_id",
    "result_source",
    "display_name",
    "comparison_target",
    "timestamp",
    "ticker",
    "ticker_group",
    "stock_pool_context",
    "model_name",
    "strategy_mode",
    "feature_config",
    "cost_setting",
    "transaction_cost_pct",
    "slippage_pct",
    "window_count",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "cost_adjusted_strategy_return",
    "cost_adjusted_excess_return",
    "max_drawdown",
    "win_rate",
    "positive_window_count",
    "avg_excess_return",
    "notes",
]

COMPARISON_WORKSPACE_COLUMNS = [
    "来源",
    "比较对象",
    "股票代码",
    "模型",
    "策略",
    "特征配置",
    "研究时间",
    "Accuracy",
    "F1",
    "成本后策略累计收益",
    "成本后超额收益",
    "成本后最大回撤",
    "胜率",
    "正超额窗口数",
    "平均超额收益",
]

RESEARCH_HISTORY_PERCENT_COLUMNS = [
    "策略累计收益",
    "超额收益",
    "最大回撤",
    "胜率",
]

__all__ = [
    "build_snapshot_review_request",
    "build_candidate_manual_review_gate",
    "build_candidate_pool_change_attribution_summary",
    "build_candidate_pool_history_run",
    "build_candidate_pool_history_summary",
    "build_monitoring_semantic_summary",
    "build_manual_decision_log_history_summary",
    "build_manual_decision_log_record",
    "build_research_semantic_summary",
    "build_research_snapshot_difference_summary",
    "build_research_snapshot_history_summary",
    "build_research_snapshot_record",
    "build_research_history_row_display",
    "create_pipeline_result_contract",
    "dataframe_to_csv_bytes",
    "format_comparison_display_value",
    "load_manual_decision_log_records",
    "load_research_snapshot_records",
    "merge_semantic_summary_fields",
    "prepare_research_management_bundle",
    "run_snapshot_review",
    "save_manual_decision_log_records",
    "save_research_snapshot_records",
    "upsert_manual_decision_log_record",
]

RESEARCH_SNAPSHOT_STORAGE_PATH = Path(__file__).resolve().parent / "research_snapshots.json"
MAX_PERSISTED_RESEARCH_SNAPSHOTS = 40
MANUAL_DECISION_LOG_STORAGE_PATH = Path(__file__).resolve().parent / "manual_decision_logs.json"
MAX_PERSISTED_MANUAL_DECISION_LOGS = 300
SEMANTIC_SUMMARY_DEFAULTS = {
    "priority_reason": "当前优先关注理由仍有限。",
    "candidate_summary": "当前候选层摘要仍有限。",
    "review_summary": "当前人工复核门摘要仍有限。",
    "posterior_summary": "当前后验摘要仍有限。",
    "posterior_horizon_text": "当前跨窗口后验判断仍有限。",
    "posterior_comparison_text": "当前该层暂无直接可比较值。",
    "posterior_boundary_text": "后验验证只用于历史研究比较，不构成投资建议。",
    "context_label": "当前无明确主场景",
    "context_text": "当前主场景解读仍有限。",
    "leading_rule": "当前无明确领先规则",
    "leading_rule_text": "当前领先规则说明仍有限。",
    "risk_note": "当前仍需结合样本、规则和监控变化谨慎复核。",
    "priority_summary": "当前优先股票监控摘要仍有限。",
    "notification_summary": "当前通知中心摘要仍有限。",
    "freshness_summary": "当前数据时效说明仍有限。",
    "monitoring_boundary_text": "监控提醒只用于当前状态跟踪，不改写历史研究验证结论。",
}

RESEARCH_SEMANTIC_FIELDS = [
    "semantic_version",
    "priority_ticker",
    "priority_reason",
    "candidate_summary",
    "review_summary",
    "posterior_summary",
    "posterior_horizon_text",
    "posterior_comparison_text",
    "posterior_boundary_text",
    "context_label",
    "context_text",
    "leading_rule",
    "leading_rule_text",
    "leading_rule_value",
    "risk_note",
]

MONITORING_SEMANTIC_FIELDS = [
    "semantic_version",
    "priority_ticker",
    "priority_reason",
    "priority_summary",
    "risk_note",
    "notification_summary",
    "freshness_summary",
    "leading_rule",
    "context_label",
    "monitoring_boundary_text",
]


@dataclass
class SnapshotReviewConfig:
    snapshot_records: list = field(default_factory=list)
    latest_snapshot: object = None
    previous_snapshot: object = None


@dataclass
class PipelineResultContract:
    ok: bool = True
    status: str = "ok"
    error_message: str = ""
    state: dict = field(default_factory=dict)
    payload_meta: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    chart_data: dict = field(default_factory=dict)
    interpretation: dict = field(default_factory=dict)
    records: dict = field(default_factory=dict)


CONTRACT_STATE_LABELS = {
    "ok": "已加载",
    "partial": "部分可用",
    "empty": "结果有限",
    "error": "加载失败",
    "idle": "待生成",
    "unknown": "状态未知",
}


def _normalize_contract_status(status):
    status_text = str(status or "unknown").strip().lower()
    if status_text in ["ok", "ready", "success"]:
        return "ok"
    if status_text in ["partial", "warning"]:
        return "partial"
    if status_text in ["empty", "no_data"]:
        return "empty"
    if status_text in ["error", "failed", "failure"]:
        return "error"
    if status_text in ["idle", "waiting"]:
        return "idle"
    return status_text or "unknown"


def _contract_has_meaningful_content(value):
    if value is None:
        return False
    if isinstance(value, pd.DataFrame):
        return not value.empty
    if isinstance(value, pd.Series):
        return not value.empty
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return any(_contract_has_meaningful_content(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_contract_has_meaningful_content(item) for item in value)
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return True


def build_payload_meta_contract(
    summary=None,
    tables=None,
    chart_data=None,
    interpretation=None,
    records=None,
):
    summary = dict(summary or {})
    tables = dict(tables or {})
    chart_data = dict(chart_data or {})
    interpretation = dict(interpretation or {})
    records = dict(records or {})

    non_empty_table_names = [
        key for key, value in tables.items() if _contract_has_meaningful_content(value)
    ]
    non_empty_chart_names = [
        key for key, value in chart_data.items() if _contract_has_meaningful_content(value)
    ]

    has_summary = _contract_has_meaningful_content(summary)
    has_interpretation = _contract_has_meaningful_content(interpretation)
    has_records = _contract_has_meaningful_content(records)
    has_tables = bool(non_empty_table_names)
    has_chart_data = bool(non_empty_chart_names)

    return {
        "summary_keys": list(summary.keys()),
        "table_names": list(tables.keys()),
        "non_empty_table_names": non_empty_table_names,
        "chart_names": list(chart_data.keys()),
        "non_empty_chart_names": non_empty_chart_names,
        "interpretation_keys": list(interpretation.keys()),
        "record_keys": list(records.keys()),
        "table_count": len(tables),
        "non_empty_table_count": len(non_empty_table_names),
        "chart_count": len(chart_data),
        "non_empty_chart_count": len(non_empty_chart_names),
        "has_summary": has_summary,
        "has_tables": has_tables,
        "has_chart_data": has_chart_data,
        "has_interpretation": has_interpretation,
        "has_records": has_records,
        "has_data": any(
            [has_summary, has_tables, has_chart_data, has_interpretation, has_records]
        ),
    }


def build_result_state_contract(status, error_message="", payload_meta=None):
    normalized_status = _normalize_contract_status(status)
    payload_meta = dict(payload_meta or {})
    has_data = bool(payload_meta.get("has_data"))

    state_code = normalized_status
    if state_code == "ok" and not has_data:
        state_code = "empty"
    if state_code not in CONTRACT_STATE_LABELS:
        state_code = "unknown"

    default_message_map = {
        "ok": "当前结果已准备完成。",
        "partial": "当前结果已部分可用。",
        "empty": "当前结果仍有限。",
        "error": "当前结果加载失败。",
        "idle": "当前结果尚未生成。",
        "unknown": "当前结果状态仍有限。",
    }

    return {
        "code": state_code,
        "label": CONTRACT_STATE_LABELS.get(state_code, "状态未知"),
        "message": str(error_message or default_message_map.get(state_code, "")),
        "has_data": has_data,
        "has_summary": bool(payload_meta.get("has_summary")),
        "has_tables": bool(payload_meta.get("has_tables")),
        "has_chart_data": bool(payload_meta.get("has_chart_data")),
        "has_interpretation": bool(payload_meta.get("has_interpretation")),
        "has_records": bool(payload_meta.get("has_records")),
        "is_partial": state_code == "partial",
        "is_empty": state_code == "empty",
        "is_error": state_code == "error",
        "is_ready": state_code == "ok",
    }


def create_pipeline_result_contract(
    status="ok",
    error_message="",
    config=None,
    summary=None,
    tables=None,
    chart_data=None,
    interpretation=None,
    records=None,
    ok=None,
    **extra_fields,
):
    normalized_status = _normalize_contract_status(status)
    if ok is None:
        ok = normalized_status != "error"

    config = dict(config or {})
    summary = dict(summary or {})
    tables = dict(tables or {})
    chart_data = dict(chart_data or {})
    interpretation = dict(interpretation or {})
    records = dict(records or {})

    payload_meta = dict(
        extra_fields.pop(
            "payload_meta",
            build_payload_meta_contract(
                summary=summary,
                tables=tables,
                chart_data=chart_data,
                interpretation=interpretation,
                records=records,
            ),
        )
    )
    state = dict(
        extra_fields.pop(
            "state",
            build_result_state_contract(
                normalized_status,
                error_message=error_message,
                payload_meta=payload_meta,
            ),
        )
    )

    result = asdict(
        PipelineResultContract(
            ok=bool(ok),
            status=str(normalized_status),
            error_message=str(error_message or ""),
            state=state,
            payload_meta=payload_meta,
            config=config,
            summary=summary,
            tables=tables,
            chart_data=chart_data,
            interpretation=interpretation,
            records=records,
        )
    )
    result.update(extra_fields)
    return result


def not_applicable():
    return pd.NA


def _normalize_semantic_text(value, fallback):
    if value is None:
        return str(fallback or "")
    try:
        if pd.isna(value):
            return str(fallback or "")
    except Exception:
        pass
    safe_text = str(value).strip()
    if not safe_text or safe_text.lower() in {"nan", "none"}:
        return str(fallback or "")
    return safe_text


def _pick_semantic_text(*values, fallback):
    for value in values:
        normalized_value = _normalize_semantic_text(value, "")
        if normalized_value:
            return normalized_value
    return _normalize_semantic_text(fallback, "")


def merge_semantic_summary_fields(summary=None, semantic_summary=None, preferred_keys=None):
    merged_summary = dict(summary or {})
    semantic_summary = dict(semantic_summary or {})
    if not semantic_summary:
        return merged_summary

    merged_summary["semantic_summary"] = semantic_summary
    keys_to_merge = preferred_keys or [
        key_name for key_name in semantic_summary.keys() if key_name != "semantic_version"
    ]
    for key_name in keys_to_merge:
        if key_name not in semantic_summary or key_name in merged_summary:
            continue
        merged_summary[key_name] = semantic_summary.get(key_name)
    return merged_summary


def _build_snapshot_semantic_summary(snapshot_record):
    snapshot_record = dict(snapshot_record or {})
    nested_semantic_summary = (
        dict(snapshot_record.get("semantic_summary", {}))
        if isinstance(snapshot_record.get("semantic_summary"), dict)
        else {}
    )

    semantic_summary = {
        "semantic_version": _pick_semantic_text(
            nested_semantic_summary.get("semantic_version"),
            snapshot_record.get("semantic_version"),
            fallback="v65",
        ),
        "priority_ticker": _pick_semantic_text(
            nested_semantic_summary.get("priority_ticker"),
            snapshot_record.get("priority_ticker"),
            fallback="",
        ),
        "priority_reason": _pick_semantic_text(
            nested_semantic_summary.get("priority_reason"),
            snapshot_record.get("priority_reason"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["priority_reason"],
        ),
        "candidate_summary": _pick_semantic_text(
            nested_semantic_summary.get("candidate_summary"),
            snapshot_record.get("candidate_summary"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["candidate_summary"],
        ),
        "review_summary": _pick_semantic_text(
            nested_semantic_summary.get("review_summary"),
            snapshot_record.get("review_summary"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["review_summary"],
        ),
        "posterior_summary": _pick_semantic_text(
            nested_semantic_summary.get("posterior_summary"),
            snapshot_record.get("posterior_summary"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["posterior_summary"],
        ),
        "posterior_horizon_text": _pick_semantic_text(
            nested_semantic_summary.get("posterior_horizon_text"),
            snapshot_record.get("posterior_horizon_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["posterior_horizon_text"],
        ),
        "posterior_comparison_text": _pick_semantic_text(
            nested_semantic_summary.get("posterior_comparison_text"),
            snapshot_record.get("posterior_comparison_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["posterior_comparison_text"],
        ),
        "posterior_boundary_text": _pick_semantic_text(
            nested_semantic_summary.get("posterior_boundary_text"),
            snapshot_record.get("posterior_boundary_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["posterior_boundary_text"],
        ),
        "context_label": _pick_semantic_text(
            nested_semantic_summary.get("context_label"),
            snapshot_record.get("context_label"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["context_label"],
        ),
        "context_text": _pick_semantic_text(
            nested_semantic_summary.get("context_text"),
            snapshot_record.get("context_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["context_text"],
        ),
        "leading_rule": _pick_semantic_text(
            nested_semantic_summary.get("leading_rule"),
            snapshot_record.get("leading_rule"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["leading_rule"],
        ),
        "leading_rule_text": _pick_semantic_text(
            nested_semantic_summary.get("leading_rule_text"),
            snapshot_record.get("leading_rule_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["leading_rule_text"],
        ),
        "leading_rule_value": snapshot_safe_value(
            nested_semantic_summary.get(
                "leading_rule_value",
                snapshot_record.get("leading_rule_value"),
            )
        ),
        "risk_note": _pick_semantic_text(
            nested_semantic_summary.get("risk_note"),
            snapshot_record.get("risk_note"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["risk_note"],
        ),
    }
    return semantic_summary


def create_standard_result_record(**kwargs):
    record = {field_name: pd.NA for field_name in STANDARD_RESULT_RECORD_FIELDS}
    for key, value in kwargs.items():
        if key in record:
            record[key] = value
    return record


def dataframe_to_csv_bytes(dataframe):
    export_df = dataframe.copy()

    if "Date" in export_df.columns:
        export_df["Date"] = pd.to_datetime(export_df["Date"]).dt.strftime("%Y-%m-%d")

    return export_df.to_csv(index=False).encode("utf-8-sig")


def normalize_history_result(
    ticker,
    start_date,
    end_date,
    strategy_mode,
    model_name,
    trade_cost_pct,
    slippage_pct,
    window_count,
    backtest_metrics,
):
    record_timestamp = pd.Timestamp.now(tz="Asia/Shanghai")
    timestamp_text = record_timestamp.strftime("%Y-%m-%d %H:%M:%S")

    return create_standard_result_record(
        result_id=record_timestamp.strftime("%Y%m%d%H%M%S%f"),
        result_source="研究记录",
        display_name=f"{ticker} · {timestamp_text}",
        comparison_target=timestamp_text,
        timestamp=timestamp_text,
        ticker=ticker,
        ticker_group=ticker,
        stock_pool_context=ticker,
        model_name=model_name,
        strategy_mode=strategy_mode,
        feature_config=not_applicable(),
        cost_setting=not_applicable(),
        transaction_cost_pct=trade_cost_pct,
        slippage_pct=slippage_pct,
        window_count=int(window_count),
        cost_adjusted_strategy_return=backtest_metrics["成本后策略累计收益"],
        cost_adjusted_excess_return=backtest_metrics["成本后超额收益"],
        max_drawdown=backtest_metrics["成本后最大回撤"],
        win_rate=backtest_metrics["方向判断胜率"],
        notes=f"{start_date} 至 {end_date}",
    )


def normalize_model_result(
    row,
    ticker,
    strategy_mode,
    feature_config,
    trade_cost_pct=pd.NA,
    slippage_pct=pd.NA,
    window_count=pd.NA,
):
    return create_standard_result_record(
        result_source="模型研究",
        display_name=row["模型"],
        comparison_target=row["模型"],
        ticker=ticker,
        ticker_group=ticker,
        stock_pool_context=ticker,
        model_name=row["模型"],
        strategy_mode=strategy_mode,
        feature_config=feature_config,
        transaction_cost_pct=trade_cost_pct,
        slippage_pct=slippage_pct,
        window_count=window_count,
        accuracy=row.get("Accuracy", pd.NA),
        precision=row.get("Precision", pd.NA),
        recall=row.get("Recall", pd.NA),
        f1=row.get("F1", pd.NA),
        cost_adjusted_strategy_return=row.get("成本后策略累计收益", pd.NA),
        cost_adjusted_excess_return=row.get("成本后超额收益", pd.NA),
        max_drawdown=row.get("成本后最大回撤", pd.NA),
        win_rate=row.get("胜率", pd.NA),
        positive_window_count=row.get("正超额窗口数", pd.NA),
        avg_excess_return=row.get("平均超额收益", pd.NA),
    )


def normalize_strategy_result(
    strategy_name,
    strategy_metrics,
    ticker,
    model_name,
    feature_config,
    trade_cost_pct=pd.NA,
    slippage_pct=pd.NA,
):
    return create_standard_result_record(
        result_source="策略比较",
        display_name=strategy_name,
        comparison_target=strategy_name,
        ticker=ticker,
        ticker_group=ticker,
        stock_pool_context=ticker,
        model_name=model_name,
        strategy_mode=strategy_name,
        feature_config=feature_config,
        transaction_cost_pct=trade_cost_pct,
        slippage_pct=slippage_pct,
        cost_adjusted_strategy_return=strategy_metrics["成本后策略累计收益"],
        cost_adjusted_excess_return=strategy_metrics["成本后超额收益"],
        max_drawdown=strategy_metrics["成本后最大回撤"],
        win_rate=strategy_metrics["方向判断胜率"],
    )


def normalize_feature_result(
    row,
    ticker,
    model_name,
    strategy_mode,
    trade_cost_pct=pd.NA,
    slippage_pct=pd.NA,
    window_count=pd.NA,
):
    return create_standard_result_record(
        result_source="特征研究",
        display_name=row["配置名称"],
        comparison_target=row["配置名称"],
        ticker=ticker,
        ticker_group=ticker,
        stock_pool_context=ticker,
        model_name=model_name,
        strategy_mode=strategy_mode,
        feature_config=row["配置名称"],
        transaction_cost_pct=trade_cost_pct,
        slippage_pct=slippage_pct,
        window_count=window_count,
        accuracy=row.get("Accuracy", pd.NA),
        f1=row.get("F1", pd.NA),
        cost_adjusted_strategy_return=row.get("成本后策略累计收益", pd.NA),
        cost_adjusted_excess_return=row.get("成本后超额收益", pd.NA),
        max_drawdown=row.get("成本后最大回撤", pd.NA),
        win_rate=row.get("胜率", pd.NA),
        positive_window_count=row.get("正超额窗口数", pd.NA),
        avg_excess_return=row.get("平均超额收益", pd.NA),
        notes=row.get("使用的特征组", pd.NA),
    )


def normalize_robustness_result(
    row,
    ticker,
    model_name,
    strategy_mode,
    feature_config,
    trade_cost_pct=pd.NA,
    slippage_pct=pd.NA,
    window_count=pd.NA,
):
    return create_standard_result_record(
        result_source="稳健性验证",
        display_name=row["窗口编号"],
        comparison_target=row["窗口编号"],
        ticker=ticker,
        ticker_group=ticker,
        stock_pool_context=ticker,
        model_name=model_name,
        strategy_mode=strategy_mode,
        feature_config=feature_config,
        transaction_cost_pct=trade_cost_pct,
        slippage_pct=slippage_pct,
        window_count=window_count,
        cost_adjusted_strategy_return=row.get("成本后策略累计收益", pd.NA),
        cost_adjusted_excess_return=row.get("成本后超额收益", pd.NA),
        max_drawdown=row.get("成本后最大回撤", pd.NA),
        win_rate=row.get("胜率", pd.NA),
    )


def normalize_experiment_result(
    row,
    ticker,
    feature_config,
    trade_cost_pct=pd.NA,
    slippage_pct=pd.NA,
):
    return create_standard_result_record(
        result_source="参数实验",
        display_name=row["实验编号"],
        comparison_target=row["实验编号"],
        ticker=ticker,
        ticker_group=ticker,
        stock_pool_context=ticker,
        model_name=row["主模型"],
        strategy_mode=row["策略模式"],
        feature_config=feature_config,
        cost_setting=row.get("成本设定", pd.NA),
        transaction_cost_pct=trade_cost_pct,
        slippage_pct=slippage_pct,
        window_count=row.get("窗口数", pd.NA),
        cost_adjusted_strategy_return=row.get("成本后策略累计收益", pd.NA),
        cost_adjusted_excess_return=row.get("成本后超额收益", pd.NA),
        max_drawdown=row.get("成本后最大回撤", pd.NA),
        win_rate=row.get("胜率", pd.NA),
        positive_window_count=row.get("稳健性正超额窗口数", pd.NA),
        avg_excess_return=row.get("平均窗口成本后超额收益", pd.NA),
    )


def normalize_cross_section_result(
    row,
    stock_pool_context,
    trade_cost_pct=pd.NA,
    slippage_pct=pd.NA,
    window_count=pd.NA,
):
    return create_standard_result_record(
        result_source="横截面研究",
        display_name=row["股票代码"],
        comparison_target=row["股票代码"],
        ticker=row["股票代码"],
        ticker_group=stock_pool_context,
        stock_pool_context=stock_pool_context,
        model_name=row.get("模型", pd.NA),
        strategy_mode=row.get("策略", pd.NA),
        feature_config=row.get("特征配置", pd.NA),
        transaction_cost_pct=trade_cost_pct,
        slippage_pct=slippage_pct,
        window_count=window_count,
        accuracy=row.get("Accuracy", pd.NA),
        f1=row.get("F1", pd.NA),
        cost_adjusted_strategy_return=row.get("成本后策略累计收益", pd.NA),
        cost_adjusted_excess_return=row.get("成本后超额收益", pd.NA),
        max_drawdown=row.get("成本后最大回撤", pd.NA),
        win_rate=row.get("胜率", pd.NA),
        positive_window_count=row.get("正超额窗口数", pd.NA),
        avg_excess_return=row.get("平均超额收益", pd.NA),
    )


def normalize_batch_ranking_result(
    row,
    ranking_metric,
    model_name,
    strategy_mode,
    feature_config,
    stock_pool_context,
    trade_cost_pct=pd.NA,
    slippage_pct=pd.NA,
    window_count=pd.NA,
):
    return create_standard_result_record(
        result_source="批量研究排序",
        display_name=row["股票代码"],
        comparison_target=row["股票代码"],
        ticker=row["股票代码"],
        ticker_group=stock_pool_context,
        stock_pool_context=stock_pool_context,
        model_name=model_name,
        strategy_mode=strategy_mode,
        feature_config=feature_config,
        transaction_cost_pct=trade_cost_pct,
        slippage_pct=slippage_pct,
        window_count=window_count,
        accuracy=row.get("Accuracy", pd.NA),
        f1=row.get("F1", pd.NA),
        cost_adjusted_strategy_return=row.get("成本后策略累计收益", pd.NA),
        cost_adjusted_excess_return=row.get("成本后超额收益", pd.NA),
        max_drawdown=row.get("成本后最大回撤", pd.NA),
        win_rate=row.get("胜率", pd.NA),
        positive_window_count=row.get("正超额窗口数", pd.NA),
        avg_excess_return=row.get("平均超额收益", pd.NA),
        notes=f"当前排序指标：{ranking_metric}",
    )


def format_comparison_display_value(value, value_type="text"):
    if pd.isna(value):
        return "不适用"

    if value_type == "percent":
        return f"{value:.2%}"

    if value_type == "integer":
        return int(value)

    return value


def format_not_applicable_context(value):
    return "不适用" if pd.isna(value) else value


def build_research_record(
    ticker,
    start_date,
    end_date,
    strategy_label,
    model_name,
    trade_cost_pct,
    slippage_pct,
    robustness_window_count,
    backtest_metrics,
):
    return normalize_history_result(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        strategy_mode=strategy_label,
        model_name=model_name,
        trade_cost_pct=trade_cost_pct,
        slippage_pct=slippage_pct,
        window_count=robustness_window_count,
        backtest_metrics=backtest_metrics,
    )


def build_current_research_summary_export_df(research_record):
    if not research_record:
        return pd.DataFrame()

    return pd.DataFrame(
        [
            {
                "时间戳": research_record["timestamp"],
                "股票代码": research_record["ticker"],
                "主策略模式": research_record["strategy_mode"],
                "主模型": research_record["model_name"],
                "单次交易成本": f'{research_record["transaction_cost_pct"]:.2f}%',
                "滑点": f'{research_record["slippage_pct"]:.2f}%',
                "稳健性窗口数": research_record["window_count"],
                "成本后策略累计收益": research_record["cost_adjusted_strategy_return"],
                "成本后超额收益": research_record["cost_adjusted_excess_return"],
                "成本后最大回撤": research_record["max_drawdown"],
                "胜率": research_record["win_rate"],
                "日期范围说明": research_record["notes"],
            }
        ]
    )


def build_research_history_row_display(record):
    date_range_text = record["notes"] if pd.notna(record["notes"]) else "不适用"
    return {
        "记录ID": record["result_id"],
        "时间戳": record["timestamp"],
        "股票代码": record["ticker"],
        "日期范围": date_range_text,
        "策略": record["strategy_mode"],
        "模型": record["model_name"],
        "成本": f'{record["transaction_cost_pct"]:.2f}%' if pd.notna(record["transaction_cost_pct"]) else "不适用",
        "滑点": f'{record["slippage_pct"]:.2f}%' if pd.notna(record["slippage_pct"]) else "不适用",
        "稳健性窗口数": record["window_count"] if pd.notna(record["window_count"]) else "不适用",
        "策略累计收益": record["cost_adjusted_strategy_return"],
        "超额收益": record["cost_adjusted_excess_return"],
        "最大回撤": record["max_drawdown"],
        "胜率": record["win_rate"],
    }


def build_research_history_export_df(history_records):
    if not history_records:
        return pd.DataFrame()

    export_rows = []
    for record in history_records:
        display_row = build_research_history_row_display(record)
        export_rows.append(
            {
                "时间戳": display_row["时间戳"],
                "股票代码": display_row["股票代码"],
                "日期范围": display_row["日期范围"],
                "策略": display_row["策略"],
                "模型": display_row["模型"],
                "成本": display_row["成本"],
                "滑点": display_row["滑点"],
                "稳健性窗口数": display_row["稳健性窗口数"],
                "策略累计收益": display_row["策略累计收益"],
                "超额收益": display_row["超额收益"],
                "最大回撤": display_row["最大回撤"],
                "胜率": display_row["胜率"],
            }
        )
    return pd.DataFrame(export_rows)


def build_research_history_display_df(history_records):
    history_df = build_research_history_export_df(history_records)
    if history_df.empty:
        return history_df

    for column in RESEARCH_HISTORY_PERCENT_COLUMNS:
        history_df[column] = history_df[column].apply(
            lambda value: f"{value:.2%}" if pd.notna(value) else "不适用"
        )

    return history_df


def build_candidate_pool_history_run(
    timestamp_text,
    start_date,
    end_date,
    stock_pool_context,
    model_name,
    strategy_mode,
    transaction_cost_pct,
    slippage_pct,
    rule_preset,
    rule_config,
    candidate_df,
):
    if candidate_df.empty:
        candidate_rows = []
    else:
        candidate_rows = (
            candidate_df[
                [
                    "股票代码",
                    "候选层级",
                    "当前排名",
                    "成本后超额收益",
                    "胜率",
                    "成本后最大回撤",
                    "正超额窗口数",
                    "平均超额收益",
                    "当前证据",
                    "分层依据",
                    "核心条件",
                    "辅助条件",
                    "主要支持点",
                    "主要提醒",
                ]
            ]
            .copy()
            .to_dict("records")
        )

    return {
        "run_id": f"candidate_{str(timestamp_text).replace('-', '').replace(':', '').replace(' ', '')}",
        "timestamp": timestamp_text,
        "date_range": f"{start_date} 至 {end_date}",
        "stock_pool_context": stock_pool_context,
        "model_name": model_name,
        "strategy_mode": strategy_mode,
        "transaction_cost_pct": float(transaction_cost_pct),
        "slippage_pct": float(slippage_pct),
        "rule_preset": rule_preset,
        "rule_config": {
            "min_excess_return": float(rule_config.get("min_excess_return", 0)),
            "min_win_rate": float(rule_config.get("min_win_rate", 0)),
            "min_positive_window_count": int(rule_config.get("min_positive_window_count", 0)),
            "max_drawdown": float(rule_config.get("max_drawdown", 0)),
            "max_rank_position": int(rule_config.get("max_rank_position", 0)),
        },
        "candidate_rows": candidate_rows,
    }


def build_candidate_pool_history_flat_df(history_runs):
    flat_rows = []
    for run in history_runs:
        for row in run.get("candidate_rows", []):
            flat_rows.append(
                {
                    "运行ID": run["run_id"],
                    "时间戳": run["timestamp"],
                    "日期范围": run["date_range"],
                    "股票池": run["stock_pool_context"],
                    "模型": run["model_name"],
                    "策略": run["strategy_mode"],
                    "交易成本": run.get("transaction_cost_pct", pd.NA),
                    "滑点": run.get("slippage_pct", pd.NA),
                    "规则预设": run["rule_preset"],
                    "最低超额收益阈值": run["rule_config"].get("min_excess_return", pd.NA),
                    "最低胜率阈值": run["rule_config"].get("min_win_rate", pd.NA),
                    "最低正超额窗口数阈值": run["rule_config"].get("min_positive_window_count", pd.NA),
                    "最大可接受回撤阈值": run["rule_config"].get("max_drawdown", pd.NA),
                    "排名位置阈值": run["rule_config"].get("max_rank_position", pd.NA),
                    **row,
                }
            )
    return pd.DataFrame(flat_rows)


def _build_candidate_rule_change_text(latest_row, previous_row):
    if previous_row is None:
        return "仅有 1 次候选记录"

    change_parts = []
    if latest_row["规则预设"] != previous_row["规则预设"]:
        change_parts.append("规则预设变化")
    if latest_row["股票池"] != previous_row["股票池"]:
        change_parts.append("股票池变化")
    if latest_row["日期范围"] != previous_row["日期范围"]:
        change_parts.append("样本区间变化")
    if latest_row["模型"] != previous_row["模型"]:
        change_parts.append("模型变化")
    if latest_row["策略"] != previous_row["策略"]:
        change_parts.append("策略变化")
    if latest_row["交易成本"] != previous_row["交易成本"]:
        change_parts.append("交易成本变化")
    if latest_row["滑点"] != previous_row["滑点"]:
        change_parts.append("滑点变化")

    threshold_changed = any(
        latest_row[column] != previous_row[column]
        for column in [
            "最低超额收益阈值",
            "最低胜率阈值",
            "最低正超额窗口数阈值",
            "最大可接受回撤阈值",
            "排名位置阈值",
        ]
    )
    if threshold_changed and "规则预设变化" not in change_parts:
        change_parts.append("阈值微调")

    return "；".join(change_parts) if change_parts else "与上次候选设定一致"


def _candidate_condition_status(row):
    if row is None:
        return {}

    positive_window_count = row.get("正超额窗口数", pd.NA)
    avg_excess_return = row.get("平均超额收益", pd.NA)
    robustness_missing = pd.isna(positive_window_count) and pd.isna(avg_excess_return)
    robustness_support = (
        (
            not pd.isna(positive_window_count)
            and positive_window_count >= row.get("最低正超额窗口数阈值", 0)
        )
        or (not pd.isna(avg_excess_return) and avg_excess_return > 0)
        or robustness_missing
    )

    return {
        "超额收益": (
            not pd.isna(row.get("成本后超额收益", pd.NA))
            and row.get("成本后超额收益", pd.NA) >= row.get("最低超额收益阈值", 0)
        ),
        "胜率": (
            not pd.isna(row.get("胜率", pd.NA))
            and row.get("胜率", pd.NA) >= row.get("最低胜率阈值", 0)
        ),
        "回撤控制": (
            not pd.isna(row.get("成本后最大回撤", pd.NA))
            and row.get("成本后最大回撤", pd.NA) >= row.get("最大可接受回撤阈值", 0)
        ),
        "排名位置": (
            not pd.isna(row.get("当前排名", pd.NA))
            and row.get("当前排名", pd.NA) <= row.get("排名位置阈值", 0)
        ),
        "稳健性支持": robustness_support,
    }


def _build_candidate_threshold_change_parts(latest_run, previous_run):
    if previous_run is None:
        return []

    change_parts = []
    if latest_run["rule_config"].get("min_excess_return", 0) > previous_run["rule_config"].get("min_excess_return", 0):
        change_parts.append("超额收益阈值上调")
    elif latest_run["rule_config"].get("min_excess_return", 0) < previous_run["rule_config"].get("min_excess_return", 0):
        change_parts.append("超额收益阈值下调")

    if latest_run["rule_config"].get("min_win_rate", 0) > previous_run["rule_config"].get("min_win_rate", 0):
        change_parts.append("胜率阈值上调")
    elif latest_run["rule_config"].get("min_win_rate", 0) < previous_run["rule_config"].get("min_win_rate", 0):
        change_parts.append("胜率阈值下调")

    if latest_run["rule_config"].get("min_positive_window_count", 0) > previous_run["rule_config"].get("min_positive_window_count", 0):
        change_parts.append("正超额窗口阈值上调")
    elif latest_run["rule_config"].get("min_positive_window_count", 0) < previous_run["rule_config"].get("min_positive_window_count", 0):
        change_parts.append("正超额窗口阈值下调")

    if latest_run["rule_config"].get("max_drawdown", 0) > previous_run["rule_config"].get("max_drawdown", 0):
        change_parts.append("最大回撤阈值收紧")
    elif latest_run["rule_config"].get("max_drawdown", 0) < previous_run["rule_config"].get("max_drawdown", 0):
        change_parts.append("最大回撤阈值放宽")

    if latest_run["rule_config"].get("max_rank_position", 0) < previous_run["rule_config"].get("max_rank_position", 0):
        change_parts.append("排名阈值收紧")
    elif latest_run["rule_config"].get("max_rank_position", 0) > previous_run["rule_config"].get("max_rank_position", 0):
        change_parts.append("排名阈值放宽")

    return change_parts


def _build_candidate_setting_change_parts(latest_run, previous_run):
    if previous_run is None:
        return []

    change_parts = []
    if latest_run.get("rule_preset") != previous_run.get("rule_preset"):
        change_parts.append(f"规则预设 {previous_run.get('rule_preset')} -> {latest_run.get('rule_preset')}")
    change_parts.extend(_build_candidate_threshold_change_parts(latest_run, previous_run))
    if latest_run.get("model_name") != previous_run.get("model_name"):
        change_parts.append(f"模型 {previous_run.get('model_name')} -> {latest_run.get('model_name')}")
    if latest_run.get("strategy_mode") != previous_run.get("strategy_mode"):
        change_parts.append(f"策略 {previous_run.get('strategy_mode')} -> {latest_run.get('strategy_mode')}")
    if latest_run.get("stock_pool_context") != previous_run.get("stock_pool_context"):
        change_parts.append("股票池变化")
    if latest_run.get("date_range") != previous_run.get("date_range"):
        change_parts.append("样本区间变化")
    if latest_run.get("transaction_cost_pct") != previous_run.get("transaction_cost_pct"):
        change_parts.append("交易成本变化")
    if latest_run.get("slippage_pct") != previous_run.get("slippage_pct"):
        change_parts.append("滑点变化")
    return change_parts


def _build_candidate_evidence_change_parts(latest_row, previous_row):
    if latest_row is None or previous_row is None:
        return []

    latest_conditions = _candidate_condition_status(latest_row)
    previous_conditions = _candidate_condition_status(previous_row)
    gained_conditions = [
        name for name, passed in latest_conditions.items() if passed and not previous_conditions.get(name, False)
    ]
    lost_conditions = [
        name for name, passed in previous_conditions.items() if passed and not latest_conditions.get(name, False)
    ]

    evidence_parts = []
    if gained_conditions:
        evidence_parts.append("新增满足：" + "、".join(gained_conditions[:3]))
    if lost_conditions:
        evidence_parts.append("不再满足：" + "、".join(lost_conditions[:3]))

    metric_shifts = []
    latest_excess = latest_row.get("成本后超额收益", pd.NA)
    previous_excess = previous_row.get("成本后超额收益", pd.NA)
    if not pd.isna(latest_excess) and not pd.isna(previous_excess) and abs(latest_excess - previous_excess) >= 0.01:
        metric_shifts.append(
            f"超额收益{'改善' if latest_excess > previous_excess else '走弱'}至 {latest_excess:.2%}"
        )

    latest_win_rate = latest_row.get("胜率", pd.NA)
    previous_win_rate = previous_row.get("胜率", pd.NA)
    if not pd.isna(latest_win_rate) and not pd.isna(previous_win_rate) and abs(latest_win_rate - previous_win_rate) >= 0.03:
        metric_shifts.append(
            f"胜率{'改善' if latest_win_rate > previous_win_rate else '回落'}至 {latest_win_rate:.2%}"
        )

    latest_drawdown = latest_row.get("成本后最大回撤", pd.NA)
    previous_drawdown = previous_row.get("成本后最大回撤", pd.NA)
    if not pd.isna(latest_drawdown) and not pd.isna(previous_drawdown) and abs(latest_drawdown - previous_drawdown) >= 0.03:
        metric_shifts.append(
            f"回撤{'改善' if latest_drawdown > previous_drawdown else '走弱'}至 {latest_drawdown:.2%}"
        )

    latest_positive_windows = latest_row.get("正超额窗口数", pd.NA)
    previous_positive_windows = previous_row.get("正超额窗口数", pd.NA)
    if (
        not pd.isna(latest_positive_windows)
        and not pd.isna(previous_positive_windows)
        and latest_positive_windows != previous_positive_windows
    ):
        metric_shifts.append(f"正超额窗口数变为 {int(latest_positive_windows)}")

    if not evidence_parts and metric_shifts:
        evidence_parts.append(metric_shifts[0])
    elif metric_shifts:
        evidence_parts.append(metric_shifts[0])

    return evidence_parts[:2]


def _build_candidate_change_status_text(latest_tier, previous_tier):
    if latest_tier == previous_tier == "候选池":
        return "候选维持"
    if latest_tier == previous_tier == "观察池":
        return "观察维持"
    if latest_tier == previous_tier == "暂不考虑":
        return "暂不考虑维持"
    if latest_tier == previous_tier:
        return "层级维持"
    if previous_tier in ["上次未纳入", "本次未纳入"] and latest_tier == "候选池":
        return "转入候选池"
    if previous_tier in ["上次未纳入", "本次未纳入"] and latest_tier == "观察池":
        return "转入观察池"
    if previous_tier in ["上次未纳入", "本次未纳入"] and latest_tier == "暂不考虑":
        return "转入暂不考虑"
    if latest_tier == "本次未纳入":
        return "本次未纳入"
    if previous_tier == "上次未纳入":
        return "本次新纳入"
    if previous_tier == "观察池" and latest_tier == "候选池":
        return "观察升级为候选"
    if previous_tier == "暂不考虑" and latest_tier == "候选池":
        return "低优先级升级为候选"
    if previous_tier == "候选池" and latest_tier == "观察池":
        return "候选降级为观察"
    if previous_tier == "候选池" and latest_tier == "暂不考虑":
        return "候选转入暂不考虑"
    if previous_tier == "暂不考虑" and latest_tier == "观察池":
        return "转入观察池"
    if previous_tier == "观察池" and latest_tier == "暂不考虑":
        return "观察转入暂不考虑"
    return f"{previous_tier} -> {latest_tier}"


def build_candidate_pool_history_summary(history_runs):
    history_flat_df = build_candidate_pool_history_flat_df(history_runs)
    if history_flat_df.empty:
        return {
            "history_flat_df": history_flat_df,
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "run_count": 0,
                "repeat_candidate_count": 0,
                "switching_stock_count": 0,
                "current_candidate_repeat_count": 0,
                "high_consistency_count": 0,
            },
            "interpretation": {
                "overall_text": "当前还没有可回看的候选池历史结果。",
                "stability_text": "完成多次分析后，这里会显示哪些股票重复进入候选池、哪些股票层级波动较大。",
                "caution_text": "候选池历史仍然只是研究支持工具，反映的是当前会话里的近期结果，不构成投资建议。",
                "score_text": "一致性分数会综合近期重复入池、当前层级、层级切换次数和持续低优先级情况，只是透明的研究辅助读数。",
                "grade_text": "一般来说，高一致性代表近期表现更稳定；中一致性代表有一定支持但仍需观察；低一致性代表波动更大或长期偏弱。",
                "distinction_text": "重复进入候选池通常是积极信号，但如果近期频繁切换层级、当前已不在候选池，或长期偏弱，仍然不一定属于高一致性。",
            },
        }

    history_flat_df["时间戳_dt"] = pd.to_datetime(history_flat_df["时间戳"], errors="coerce")
    history_flat_df = history_flat_df.sort_values(
        ["股票代码", "时间戳_dt"],
        ascending=[True, False],
    ).reset_index(drop=True)

    summary_rows = []
    repeat_candidate_count = 0
    switching_stock_count = 0
    current_candidate_repeat_count = 0
    high_consistency_count = 0

    for ticker, group_df in history_flat_df.groupby("股票代码", sort=False):
        latest_row = group_df.iloc[0]
        previous_row = group_df.iloc[1] if len(group_df) > 1 else None
        candidate_count = int((group_df["候选层级"] == "候选池").sum())
        watch_count = int((group_df["候选层级"] == "观察池").sum())
        deprioritized_count = int((group_df["候选层级"] == "暂不考虑").sum())
        distinct_tier_count = int(group_df["候选层级"].nunique())
        switch_count = int(group_df["候选层级"].ne(group_df["候选层级"].shift()).sum() - 1)

        if candidate_count >= 2:
            repeat_candidate_count += 1
        if distinct_tier_count >= 2:
            switching_stock_count += 1
        if latest_row["候选层级"] == "候选池" and candidate_count >= 2:
            current_candidate_repeat_count += 1

        if candidate_count >= 2 and latest_row["候选层级"] == "候选池" and switch_count == 0:
            stability_text = "持续候选"
            candidate_signal = "重复候选"
        elif latest_row["候选层级"] == "候选池" and candidate_count >= 2:
            stability_text = "重复候选"
            candidate_signal = "重复候选"
        elif switch_count >= 2 or distinct_tier_count >= 3:
            stability_text = "频繁切换"
            candidate_signal = "候选不稳定"
        elif candidate_count == 1 and latest_row["候选层级"] == "候选池":
            stability_text = "偶发候选"
            candidate_signal = "单次候选"
        elif candidate_count == 0 and deprioritized_count == len(group_df):
            stability_text = "持续低优先级"
            candidate_signal = "未进入候选池"
        elif latest_row["候选层级"] == "观察池" and watch_count >= 2:
            stability_text = "持续观察"
            candidate_signal = "未进入候选池"
        elif previous_row is not None and latest_row["候选层级"] != previous_row["候选层级"]:
            stability_text = "近期层级变化"
            candidate_signal = "候选不稳定" if candidate_count >= 1 else "未进入候选池"
        else:
            stability_text = "近期层级较稳定"
            candidate_signal = "未进入候选池" if candidate_count == 0 else "单次候选"

        consistency_score = 50
        consistency_score += min(candidate_count, 3) * 10
        consistency_score += min(watch_count, 2) * 3
        consistency_score -= min(deprioritized_count, 3) * 6
        consistency_score -= switch_count * 8
        if latest_row["候选层级"] == "候选池":
            consistency_score += 12
        elif latest_row["候选层级"] == "观察池":
            consistency_score += 4
        else:
            consistency_score -= 10
        if candidate_count >= 2:
            consistency_score += 8
        if candidate_count == 0 and deprioritized_count >= 2:
            consistency_score -= 8
        consistency_score = int(max(0, min(100, consistency_score)))

        if consistency_score >= 75:
            consistency_grade = "高"
            high_consistency_count += 1
        elif consistency_score >= 55:
            consistency_grade = "中"
        else:
            consistency_grade = "低"

        summary_rows.append(
            {
                "股票代码": ticker,
                "最新层级": latest_row["候选层级"],
                "上次层级": previous_row["候选层级"] if previous_row is not None else "无上次记录",
                "候选池出现次数": candidate_count,
                "观察池出现次数": watch_count,
                "暂不考虑次数": deprioritized_count,
                "切换次数": max(0, switch_count),
                "稳定性": stability_text,
                "一致性等级": consistency_grade,
                "一致性分数": consistency_score,
                "候选信号": candidate_signal,
                "最近成本后超额收益": latest_row["成本后超额收益"],
                "最近胜率": latest_row["胜率"],
                "最近最大回撤": latest_row["成本后最大回撤"],
                "最近规则预设": latest_row["规则预设"],
                "规则变化提示": _build_candidate_rule_change_text(latest_row, previous_row),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["一致性分数", "候选池出现次数", "最近成本后超额收益"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)

    summary_display_df = summary_df.copy()
    for column in ["最近成本后超额收益", "最近胜率", "最近最大回撤"]:
        summary_display_df[column] = summary_display_df[column].map(
            lambda value: "-" if pd.isna(value) else f"{value:.2%}"
        )

    chart_df = summary_df.sort_values(
        ["一致性分数", "候选池出现次数", "股票代码"],
        ascending=[False, False, True],
    ).head(8).copy()

    if repeat_candidate_count == 0:
        overall_text = "当前候选池历史里还没有明显重复进入候选池的股票，现阶段更多是在做一次性筛选。"
    else:
        overall_text = (
            f"当前有 {repeat_candidate_count} 只股票在近期多次进入候选池，"
            f" 其中 {high_consistency_count} 只已经表现出更高的一致性，通常比一次性入池的股票更值得继续人工复核。"
        )

    if switching_stock_count >= max(2, len(summary_df) // 2):
        stability_text = "当前不少股票出现层级切换，说明候选结果对样本、规则或股票池变化仍较敏感；持续候选会比单次候选更有参考价值。"
    else:
        stability_text = "当前大部分股票的层级变化还比较有限；持续候选更偏稳定，单次候选和近期切换则更适合继续观察。"

    caution_text = (
        "重复进入候选池通常比一次性入池更有研究参考价值；"
        " 但频繁切换层级仍说明结果依赖当前样本、规则设定和股票池范围，不构成投资建议。"
    )
    score_text = (
        "一致性分数会同时参考重复进入候选池、当前最新层级、层级切换次数，"
        " 以及持续低优先级的扣减影响，所以它比单纯统计入池次数更严格。"
    )
    grade_text = (
        "一般可把高一致性理解为近期候选信号更稳定；"
        " 中一致性代表有一定支持但还不够稳；低一致性则更像样本依赖或波动较大。"
    )
    distinction_text = (
        "重复进入候选池通常是积极信号，但如果同时存在频繁切换、当前层级回落，"
        " 或长期多次落入低优先级，仍然不一定会进入高一致性。"
    )

    return {
        "history_flat_df": history_flat_df.drop(columns=["时间戳_dt"]),
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "run_count": len(history_runs),
            "repeat_candidate_count": repeat_candidate_count,
            "switching_stock_count": switching_stock_count,
            "current_candidate_repeat_count": current_candidate_repeat_count,
            "high_consistency_count": high_consistency_count,
        },
        "interpretation": {
            "overall_text": overall_text,
            "stability_text": stability_text,
            "caution_text": caution_text,
            "score_text": score_text,
            "grade_text": grade_text,
            "distinction_text": distinction_text,
        },
    }


def build_candidate_pool_change_attribution_summary(history_runs):
    if len(history_runs) < 2:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "metrics": {
                "compared_stock_count": 0,
                "tier_changed_count": 0,
                "entered_candidate_count": 0,
                "dropped_candidate_count": 0,
                "settings_driven_count": 0,
                "evidence_driven_count": 0,
                "mixed_driven_count": 0,
            },
            "context": {
                "latest_run_text": "当前还没有足够的候选池运行可比较。",
                "previous_run_text": "至少需要最近两次候选池运行后，才会生成变动归因。",
            },
            "interpretation": {
                "overall_text": "当前还没有足够的候选池历史来解释最近一次层级变化。",
                "driver_text": "完成至少两次候选池运行后，这里会区分哪些变化更像设置驱动、哪些更像证据驱动。",
                "caution_text": "候选池变动归因是实用型 heuristic，不是严格因果识别，也不构成投资建议。",
            },
        }

    latest_run = history_runs[0]
    previous_run = history_runs[1]
    latest_map = {row["股票代码"]: row for row in latest_run.get("candidate_rows", [])}
    previous_map = {row["股票代码"]: row for row in previous_run.get("candidate_rows", [])}
    all_tickers = sorted(
        set(latest_map.keys()) | set(previous_map.keys()),
        key=lambda ticker: (
            latest_map.get(ticker, {}).get("当前排名", 9999),
            previous_map.get(ticker, {}).get("当前排名", 9999),
            ticker,
        ),
    )

    global_setting_change_parts = _build_candidate_setting_change_parts(latest_run, previous_run)
    summary_rows = []
    tier_changed_count = 0
    entered_candidate_count = 0
    dropped_candidate_count = 0
    settings_driven_count = 0
    evidence_driven_count = 0
    mixed_driven_count = 0

    for ticker in all_tickers:
        latest_row = latest_map.get(ticker)
        previous_row = previous_map.get(ticker)
        latest_tier = latest_row["候选层级"] if latest_row is not None else "本次未纳入"
        previous_tier = previous_row["候选层级"] if previous_row is not None else "上次未纳入"
        change_status = _build_candidate_change_status_text(latest_tier, previous_tier)
        tier_changed = latest_tier != previous_tier
        if tier_changed:
            tier_changed_count += 1
        if latest_tier == "候选池" and previous_tier != "候选池":
            entered_candidate_count += 1
        if latest_tier != "候选池" and previous_tier == "候选池":
            dropped_candidate_count += 1

        stock_setting_parts = list(global_setting_change_parts)
        evidence_parts = []
        if latest_row is None and previous_row is not None:
            evidence_parts.append("本次未形成有效候选结果")
        elif latest_row is not None and previous_row is None:
            evidence_parts.append("本次新纳入当前股票池")
        else:
            evidence_parts = _build_candidate_evidence_change_parts(latest_row, previous_row)

        setting_part_count = len(stock_setting_parts)
        evidence_part_count = len(evidence_parts)
        if not tier_changed:
            attribution_type = "层级未变"
        elif setting_part_count > 0 and evidence_part_count > 0:
            if setting_part_count >= evidence_part_count + 1:
                attribution_type = "更偏设置驱动"
                settings_driven_count += 1
            elif evidence_part_count >= setting_part_count + 1:
                attribution_type = "更偏证据驱动"
                evidence_driven_count += 1
            else:
                attribution_type = "设置与证据共同驱动"
                mixed_driven_count += 1
        elif stock_setting_parts:
            attribution_type = "设置驱动"
            settings_driven_count += 1
        elif evidence_parts:
            attribution_type = "证据驱动"
            evidence_driven_count += 1
        else:
            attribution_type = "暂难明确归因"

        if tier_changed:
            reason_parts = [change_status]
            if attribution_type in ["设置驱动", "更偏设置驱动"]:
                reason_parts.append("主要受候选设定变化影响")
            elif attribution_type in ["证据驱动", "更偏证据驱动"]:
                reason_parts.append("主要由近期指标变化触发")
            elif attribution_type == "设置与证据共同驱动":
                reason_parts.append("设置变化与指标变化共同作用")
            change_reason = "；".join(reason_parts) + "。"
        else:
            change_reason = "层级未变，当前更多是在已有结论上做持续验证。"

        summary_rows.append(
            {
                "股票代码": ticker,
                "上次层级": previous_tier,
                "最新层级": latest_tier,
                "变动状态": change_status,
                "归因类型": attribution_type,
                "最近变动说明": change_reason,
                "设置变化": "；".join(stock_setting_parts[:3]) if stock_setting_parts else "最近两次候选设定基本一致",
                "指标变化": "；".join(evidence_parts[:3]) if evidence_parts else "当前没有明显指标跨阈值变化",
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["归因类型", "变动状态", "股票代码"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    attribution_order = {
        "证据驱动": 0,
        "更偏证据驱动": 1,
        "设置驱动": 2,
        "更偏设置驱动": 3,
        "设置与证据共同驱动": 4,
        "暂难明确归因": 5,
        "层级未变": 6,
    }
    if not summary_df.empty:
        summary_df["_排序"] = summary_df["归因类型"].map(attribution_order).fillna(99)
        summary_df = summary_df.sort_values(
            ["_排序", "变动状态", "股票代码"],
            ascending=[True, True, True],
        ).drop(columns=["_排序"]).reset_index(drop=True)

    if tier_changed_count == 0:
        overall_text = "最近两次候选池运行里，股票层级整体没有明显变化，当前更像是在验证已有候选结论。"
    else:
        overall_text = (
            f"最近两次候选池运行里有 {tier_changed_count} 只股票发生层级变化，"
            f"其中 {entered_candidate_count} 只升入候选池，{dropped_candidate_count} 只离开候选池。"
        )

    if mixed_driven_count > 0:
        driver_text = (
            f"当前归因里有 {settings_driven_count} 只设置侧线索更强，"
            f"{evidence_driven_count} 只证据侧线索更强，另有 {mixed_driven_count} 只同时受到设定和指标变化影响。"
        )
    else:
        driver_text = (
            f"当前归因里有 {settings_driven_count} 只更偏设置侧变化，"
            f"{evidence_driven_count} 只更偏证据侧变化；当小幅调参就带来较多层级变化时，通常也意味着候选结果还不够稳。"
        )

    caution_text = (
        "这里的变动归因是基于最近两次运行的实用型 heuristic，"
        " 更适合帮助判断变化更像来自规则调整还是指标走强/走弱；它不是严格因果分析，也不构成投资建议。"
    )

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_df.copy(),
        "metrics": {
            "compared_stock_count": len(all_tickers),
            "tier_changed_count": tier_changed_count,
            "entered_candidate_count": entered_candidate_count,
            "dropped_candidate_count": dropped_candidate_count,
            "settings_driven_count": settings_driven_count,
            "evidence_driven_count": evidence_driven_count,
            "mixed_driven_count": mixed_driven_count,
        },
        "context": {
            "latest_run_text": (
                f"当前运行：{latest_run.get('timestamp')} ｜ {latest_run.get('model_name')} ｜ "
                f"{latest_run.get('strategy_mode')} ｜ 规则 {latest_run.get('rule_preset')} ｜ "
                f"{latest_run.get('date_range')}"
            ),
            "previous_run_text": (
                f"上次运行：{previous_run.get('timestamp')} ｜ {previous_run.get('model_name')} ｜ "
                f"{previous_run.get('strategy_mode')} ｜ 规则 {previous_run.get('rule_preset')} ｜ "
                f"{previous_run.get('date_range')}"
            ),
        },
        "interpretation": {
            "overall_text": overall_text,
            "driver_text": driver_text,
            "caution_text": caution_text,
        },
    }


def build_candidate_manual_review_gate(
    candidate_df,
    history_summary_df,
    change_summary_df,
    rule_config=None,
):
    rule_config = dict(rule_config or {})
    if candidate_df.empty:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "metrics": {
                "review_ready_count": 0,
                "review_cautious_count": 0,
                "review_defer_count": 0,
                "settings_sensitive_count": 0,
                "recent_downgrade_count": 0,
            },
            "interpretation": {
                "usage_text": "当前还没有可用于人工复核门的候选结果。",
                "status_text": "当候选池形成有效分层后，这里会把当前名字进一步整理成可复核、需谨慎和暂缓三类。",
                "caution_text": "人工复核门只是帮助安排后续人工注意力，不是自动执行或投资建议。",
            },
        }

    history_map = (
        history_summary_df.set_index("股票代码").to_dict("index")
        if history_summary_df is not None and not history_summary_df.empty
        else {}
    )
    change_map = (
        change_summary_df.set_index("股票代码").to_dict("index")
        if change_summary_df is not None and not change_summary_df.empty
        else {}
    )

    rows = []
    review_ready_count = 0
    review_cautious_count = 0
    review_defer_count = 0
    settings_sensitive_count = 0
    recent_downgrade_count = 0
    review_min_consistency_score = max(
        0, int(rule_config.get("review_min_consistency_score", 55))
    )
    review_require_positive_window_support = bool(
        rule_config.get("review_require_positive_window_support", False)
    )
    review_defer_on_recent_downgrade = bool(
        rule_config.get("review_defer_on_recent_downgrade", False)
    )
    review_settings_sensitive_penalty = bool(
        rule_config.get("review_settings_sensitive_penalty", True)
    )
    review_drawdown_caution_threshold = float(
        rule_config.get("review_drawdown_caution_threshold", -0.18)
    )
    review_rule_label = str(rule_config.get("review_rule_label", "平衡复核"))
    risk_rule_label = str(rule_config.get("risk_rule_label", "标准风险闸"))
    holding_rule_label = str(rule_config.get("holding_rule_label", "平衡持有"))

    for _, row in candidate_df.iterrows():
        ticker = row["股票代码"]
        history_row = history_map.get(ticker, {})
        change_row = change_map.get(ticker, {})

        current_tier = row.get("候选层级", "暂不考虑")
        current_rank = row.get("当前排名", pd.NA)
        excess_return = row.get("成本后超额收益", pd.NA)
        win_rate = row.get("胜率", pd.NA)
        max_drawdown = row.get("成本后最大回撤", pd.NA)
        positive_window_count = row.get("正超额窗口数", pd.NA)
        consistency_score = history_row.get("一致性分数", pd.NA)
        consistency_grade = history_row.get("一致性等级", "当前无历史")
        stability_text = history_row.get("稳定性", "当前无历史")
        change_status = change_row.get("变动状态", "当前无最近对比")
        attribution_type = change_row.get("归因类型", "当前无最近对比")

        current_candidate = current_tier == "候选池"
        positive_excess = not pd.isna(excess_return) and excess_return > 0
        acceptable_win_rate = not pd.isna(win_rate) and win_rate >= 0.55
        controlled_drawdown = (
            not pd.isna(max_drawdown)
            and max_drawdown >= review_drawdown_caution_threshold
        )
        positive_window_support = (
            pd.isna(positive_window_count) or positive_window_count >= 1
        )
        consistency_ready = (
            pd.isna(consistency_score)
            or consistency_score >= review_min_consistency_score
        )
        downgrade_like = change_status in [
            "候选降级为观察",
            "候选转入暂不考虑",
            "观察转入暂不考虑",
        ]
        settings_sensitive_entry = (
            change_status in ["转入候选池", "观察升级为候选", "低优先级升级为候选"]
            and attribution_type in ["设置驱动", "更偏设置驱动"]
        )
        downgrade_requires_defer = downgrade_like and review_defer_on_recent_downgrade
        settings_sensitive_block = (
            settings_sensitive_entry and review_settings_sensitive_penalty
        )
        positive_window_gate = (
            positive_window_support or not review_require_positive_window_support
        )

        passed_checks = []
        failed_checks = []
        for pass_label, fail_label, passed in [
            ("已在候选层", "尚未在候选层", current_candidate),
            ("超额已转正", "超额未转正", positive_excess),
            ("胜率不弱", "胜率偏弱", acceptable_win_rate),
            ("回撤可控", "回撤偏大", controlled_drawdown),
            ("一致性不弱", "一致性偏弱", consistency_ready),
            ("近期未降级", "近期有降级", not downgrade_like),
        ]:
            if passed:
                passed_checks.append(pass_label)
            else:
                failed_checks.append(fail_label)

        if not positive_window_support:
            failed_checks.append("稳健性支持不足")
        else:
            passed_checks.append("稳健性有支持")

        if settings_sensitive_block:
            failed_checks.append("入池偏设定驱动")
            settings_sensitive_count += 1
        else:
            passed_checks.append("入池非设定放宽")

        if downgrade_like:
            recent_downgrade_count += 1

        strong_core_ready = (
            current_candidate
            and positive_excess
            and acceptable_win_rate
            and controlled_drawdown
        )
        review_ready = (
            strong_core_ready
            and consistency_ready
            and positive_window_gate
            and not downgrade_like
            and not settings_sensitive_block
        )
        defer_now = (
            current_tier == "暂不考虑"
            or (
                (not positive_excess and not acceptable_win_rate)
                or (not controlled_drawdown and not consistency_ready)
                or downgrade_requires_defer
            )
        )

        if review_ready:
            review_gate = "可人工复核"
            review_reason = "当前候选层级、核心收益/胜率/回撤条件和一致性读数都相对更完整。"
            major_risk = (
                f"当前仍需留意 {stability_text}。"
                if stability_text not in ["持续候选", "重复候选", "近期层级较稳定"]
                else "当前更适合进入下一步人工细看，而不是直接执行。"
            )
            review_ready_count += 1
        elif defer_now:
            review_gate = "当前暂缓"
            review_reason = "当前核心证据仍偏弱，或层级已经回落到更低优先级。"
            risk_parts = []
            if not positive_excess and not pd.isna(excess_return):
                risk_parts.append(f"超额收益 {excess_return:.2%}")
            if not acceptable_win_rate and not pd.isna(win_rate):
                risk_parts.append(f"胜率 {win_rate:.2%}")
            if not controlled_drawdown and not pd.isna(max_drawdown):
                risk_parts.append(f"回撤 {max_drawdown:.2%}")
            if downgrade_like:
                risk_parts.append(change_status)
            major_risk = "；".join(risk_parts[:3]) + "。" if risk_parts else "当前更适合先暂缓，再等待后续证据。"
            review_defer_count += 1
        else:
            review_gate = "需谨慎复核"
            review_reason = "当前仍有部分支持证据，但一致性、近期变动或稳健性支持还不够充分。"
            risk_parts = []
            if settings_sensitive_block:
                risk_parts.append("最近入池更像受设定变化推动")
            if downgrade_like:
                risk_parts.append("近期层级已有回落")
            if not consistency_ready:
                risk_parts.append(f"一致性{consistency_grade}")
            if not positive_window_gate:
                risk_parts.append("正超额窗口支持不足")
            major_risk = "；".join(risk_parts[:3]) + "。" if risk_parts else "当前仍需结合主展示股票细节进一步判断。"
            review_cautious_count += 1

        if review_gate == "可人工复核":
            passed_priority = passed_checks[:3]
            failed_priority = failed_checks[:2]
        elif review_gate == "需谨慎复核":
            passed_priority = passed_checks[:2]
            failed_priority = failed_checks[:3]
        else:
            passed_priority = passed_checks[:2]
            failed_priority = failed_checks[:3]

        passed_summary = "、".join(passed_priority) if passed_priority else "暂无明显支持"
        failed_summary = "、".join(failed_priority) if failed_priority else "当前没有明显缺口"

        rows.append(
            {
                "人工复核门": review_gate,
                "股票代码": ticker,
                "当前层级": current_tier,
                "当前排名": current_rank,
                "一致性等级": consistency_grade,
                "一致性分数": consistency_score,
                "最近变动": change_status,
                "归因类型": attribution_type,
                "已通过条件": passed_summary,
                "主要缺口": failed_summary,
                "当前证据": row.get("当前证据", "当前无结果"),
                "成本后超额收益": excess_return,
                "胜率": win_rate,
                "成本后最大回撤": max_drawdown,
                "复核理由": review_reason,
                "主要风险": major_risk,
            }
        )

    review_order = {
        "可人工复核": 0,
        "需谨慎复核": 1,
        "当前暂缓": 2,
    }
    summary_df = pd.DataFrame(rows)
    summary_df["_排序"] = summary_df["人工复核门"].map(review_order).fillna(99)
    summary_df = summary_df.sort_values(
        ["_排序", "当前层级", "当前排名", "股票代码"],
        ascending=[True, True, True, True],
        na_position="last",
    ).drop(columns=["_排序"]).reset_index(drop=True)

    summary_display_df = summary_df.copy()
    for column in ["成本后超额收益", "胜率", "成本后最大回撤"]:
        summary_display_df[column] = summary_display_df[column].map(
            lambda value: "-" if pd.isna(value) else f"{value:.2%}"
        )
    summary_display_df["一致性分数"] = summary_display_df["一致性分数"].map(
        lambda value: "-" if pd.isna(value) else int(value)
    )

    usage_text = (
        "这一层更像候选池之后的最后一道人工复核门：可人工复核代表值得优先细看，"
        "需谨慎复核代表仍有支持但要先看风险，当前暂缓代表当前更适合先放低优先级。"
    )
    if review_ready_count == 0:
        status_text = (
            f"当前没有股票进入可人工复核，这不代表功能异常；"
            f"而是当前规则和证据下，还没有名字同时满足更强的人工复核门要求。当前有 {review_cautious_count} 只需谨慎复核，"
            f"{review_defer_count} 只更适合暂缓。"
        )
    else:
        status_text = (
            f"当前共有 {review_ready_count} 只可人工复核，"
            f"{review_cautious_count} 只需谨慎复核，{review_defer_count} 只更适合暂缓。"
        )
    category_text = (
        "可人工复核：当前支持证据相对更完整；"
        " 需谨慎复核：仍有支持，但还存在明显缺口或风险；"
        " 当前暂缓：当前证据不足以支撑更高的人工复核优先级。"
    )
    caution_text = (
        "人工复核门会综合当前层级、关键指标、一致性和最近变动来帮助安排后续人工注意力；"
        " 它不是自动执行信号，也不构成投资建议。"
    )
    rule_text = (
        f"当前人工复核风格为“{review_rule_label}”，风险闸门为“{risk_rule_label}”，"
        f"持有风格为“{holding_rule_label}”；一致性阈值为 {review_min_consistency_score} 分。"
    )

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "metrics": {
            "review_ready_count": review_ready_count,
            "review_cautious_count": review_cautious_count,
            "review_defer_count": review_defer_count,
            "settings_sensitive_count": settings_sensitive_count,
            "recent_downgrade_count": recent_downgrade_count,
        },
        "interpretation": {
            "usage_text": usage_text,
            "status_text": status_text,
            "category_text": category_text,
            "rule_text": rule_text,
            "caution_text": caution_text,
        },
    }


def convert_standard_record_to_comparison_row(record):
    return {
        "来源": record["result_source"],
        "比较对象": record["comparison_target"],
        "股票代码": format_not_applicable_context(record["ticker"]),
        "模型": format_not_applicable_context(record["model_name"]),
        "策略": format_not_applicable_context(record["strategy_mode"]),
        "特征配置": format_not_applicable_context(record["feature_config"]),
        "研究时间": record["timestamp"],
        "Accuracy": record["accuracy"],
        "F1": record["f1"],
        "成本后策略累计收益": record["cost_adjusted_strategy_return"],
        "成本后超额收益": record["cost_adjusted_excess_return"],
        "成本后最大回撤": record["max_drawdown"],
        "胜率": record["win_rate"],
        "正超额窗口数": record["positive_window_count"],
        "平均超额收益": record["avg_excess_return"],
    }


def snapshot_safe_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _normalize_rule_signature(value):
    if value is None:
        return None
    if isinstance(value, str):
        cleaned_value = value.strip()
        return cleaned_value or None
    if isinstance(value, dict):
        normalized_dict = {
            str(key): _normalize_rule_signature(nested_value)
            for key, nested_value in sorted(value.items(), key=lambda item: str(item[0]))
            if _normalize_rule_signature(nested_value) is not None
        }
        return json.dumps(normalized_dict, ensure_ascii=False, sort_keys=True) if normalized_dict else None
    if isinstance(value, (list, tuple, set)):
        normalized_items = [
            _normalize_rule_signature(item)
            for item in value
        ]
        normalized_items = [item for item in normalized_items if item is not None]
        return json.dumps(normalized_items, ensure_ascii=False) if normalized_items else None
    if pd.isna(value):
        return None
    return str(value)


def _normalize_snapshot_text(value, fallback="当前无"):
    normalized_value = _normalize_rule_signature(value)
    return normalized_value if normalized_value is not None else fallback


def _build_snapshot_tier_map(snapshot_record):
    tier_map = snapshot_record.get("candidate_tier_map", {})
    if isinstance(tier_map, dict) and tier_map:
        return {
            str(ticker): _normalize_snapshot_text(tier, "当前无")
            for ticker, tier in tier_map.items()
            if _normalize_rule_signature(ticker) is not None
        }

    fallback_tickers = snapshot_record.get("candidate_tickers", [])
    if isinstance(fallback_tickers, list):
        return {
            str(ticker): "候选池"
            for ticker in fallback_tickers
            if _normalize_rule_signature(ticker) is not None
        }
    return {}


def _build_snapshot_review_map(snapshot_record):
    review_map = snapshot_record.get("review_gate_map", {})
    if isinstance(review_map, dict) and review_map:
        return {
            str(ticker): _normalize_snapshot_text(review_gate, "当前无")
            for ticker, review_gate in review_map.items()
            if _normalize_rule_signature(ticker) is not None
        }

    fallback_tickers = snapshot_record.get("manual_review_tickers", [])
    if isinstance(fallback_tickers, list):
        return {
            str(ticker): "可人工复核"
            for ticker in fallback_tickers
            if _normalize_rule_signature(ticker) is not None
        }
    return {}


def load_research_snapshot_records(snapshot_path=RESEARCH_SNAPSHOT_STORAGE_PATH):
    snapshot_file = Path(snapshot_path)
    if not snapshot_file.exists():
        return []

    try:
        with snapshot_file.open("r", encoding="utf-8") as file:
            loaded_records = json.load(file)
    except (json.JSONDecodeError, OSError, ValueError):
        return []

    if not isinstance(loaded_records, list):
        return []
    return loaded_records


def save_research_snapshot_records(
    snapshot_records,
    snapshot_path=RESEARCH_SNAPSHOT_STORAGE_PATH,
    max_records=MAX_PERSISTED_RESEARCH_SNAPSHOTS,
):
    snapshot_file = Path(snapshot_path)
    safe_records = list(snapshot_records)[:max_records]
    try:
        with snapshot_file.open("w", encoding="utf-8") as file:
            json.dump(safe_records, file, ensure_ascii=False, indent=2)
    except OSError:
        return False
    return True


def load_manual_decision_log_records(log_path=MANUAL_DECISION_LOG_STORAGE_PATH):
    log_file = Path(log_path)
    if not log_file.exists():
        return []

    try:
        with log_file.open("r", encoding="utf-8") as file:
            loaded_records = json.load(file)
    except (json.JSONDecodeError, OSError, ValueError):
        return []

    if not isinstance(loaded_records, list):
        return []
    return loaded_records


def save_manual_decision_log_records(
    log_records,
    log_path=MANUAL_DECISION_LOG_STORAGE_PATH,
    max_records=MAX_PERSISTED_MANUAL_DECISION_LOGS,
):
    log_file = Path(log_path)
    safe_records = list(log_records)[:max_records]
    try:
        with log_file.open("w", encoding="utf-8") as file:
            json.dump(safe_records, file, ensure_ascii=False, indent=2)
    except OSError:
        return False
    return True


def build_manual_decision_log_record(
    logged_timestamp,
    decision_date,
    stock_code,
    manual_action,
    candidate_row,
    review_row=None,
    note="",
    research_timestamp="",
    research_mode="多股票研究",
    stock_pool_context="",
    model_name="",
    strategy_label="",
    data_source="",
    research_start_date=None,
    research_end_date=None,
    rule_preset="",
    rule_config=None,
    context_label="",
    leading_rule="",
):
    rule_config = rule_config or {}
    candidate_row = candidate_row or {}
    review_row = review_row or {}

    stock_code_text = str(stock_code).strip()
    decision_date_text = str(pd.to_datetime(decision_date).date())
    research_timestamp_text = str(research_timestamp or logged_timestamp)
    decision_key = f"{research_timestamp_text}|{decision_date_text}|{stock_code_text}"

    return {
        "decision_key": decision_key,
        "logged_timestamp": str(logged_timestamp),
        "decision_date": decision_date_text,
        "research_timestamp": research_timestamp_text,
        "stock_code": stock_code_text,
        "candidate_tier": _normalize_snapshot_text(candidate_row.get("候选层级"), "当前无"),
        "manual_review_gate": _normalize_snapshot_text(review_row.get("人工复核门"), "当前无"),
        "manual_action": _normalize_snapshot_text(manual_action, "继续观察"),
        "note": str(note).strip(),
        "current_evidence": _normalize_snapshot_text(candidate_row.get("当前证据"), "当前无"),
        "current_rank": snapshot_safe_value(candidate_row.get("当前排名")),
        "cost_adjusted_excess_return": snapshot_safe_value(candidate_row.get("成本后超额收益")),
        "win_rate": snapshot_safe_value(candidate_row.get("胜率")),
        "positive_window_count": snapshot_safe_value(candidate_row.get("正超额窗口数")),
        "max_drawdown": snapshot_safe_value(candidate_row.get("成本后最大回撤")),
        "consistency_grade": _normalize_snapshot_text(review_row.get("一致性等级"), "当前无"),
        "consistency_score": snapshot_safe_value(review_row.get("一致性分数")),
        "recent_change": _normalize_snapshot_text(review_row.get("最近变动"), "当前无"),
        "attribution_type": _normalize_snapshot_text(review_row.get("归因类型"), "当前无"),
        "research_mode": _normalize_snapshot_text(research_mode, "当前无"),
        "stock_pool_context": _normalize_snapshot_text(stock_pool_context, "当前无"),
        "model_name": _normalize_snapshot_text(model_name, "当前无"),
        "strategy_mode": _normalize_snapshot_text(strategy_label, "当前无"),
        "data_source": _normalize_snapshot_text(data_source, "当前无"),
        "research_start_date": str(research_start_date) if research_start_date else "",
        "research_end_date": str(research_end_date) if research_end_date else decision_date_text,
        "rule_preset": _normalize_snapshot_text(rule_preset, "当前无"),
        "rule_config": {
            str(key): snapshot_safe_value(value)
            for key, value in rule_config.items()
        },
        "context_label": _normalize_snapshot_text(context_label, "当前无"),
        "leading_rule": _normalize_snapshot_text(leading_rule, "当前无"),
    }


def upsert_manual_decision_log_record(
    existing_records,
    new_record,
    max_records=MAX_PERSISTED_MANUAL_DECISION_LOGS,
):
    decision_key = new_record.get("decision_key")
    updated_records = [
        record
        for record in list(existing_records or [])
        if record.get("decision_key") != decision_key
    ]
    return [new_record] + updated_records[: max_records - 1]


@st.cache_data(show_spinner=False)
def build_manual_decision_log_history_summary(log_records):
    if not log_records:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "metrics": {
                "decision_count": 0,
                "tracked_count": 0,
                "ignored_count": 0,
                "observe_count": 0,
                "repeated_tracked_count": 0,
            },
            "interpretation": {
                "overall_text": "当前还没有人工决策日志记录。",
                "behavior_text": "当你开始记录“已跟踪 / 暂不跟踪 / 继续观察”后，这里会帮助回看你的人工筛选习惯。",
                "caution_text": "人工决策日志只用于纸面跟踪和复盘，不构成自动执行或投资建议。",
            },
        }

    summary_df = pd.DataFrame(log_records).copy()
    def _text_series(column_name, fallback):
        column_series = summary_df.get(column_name)
        if column_series is None:
            column_series = pd.Series([fallback] * len(summary_df), index=summary_df.index, dtype="object")
        else:
            column_series = column_series.astype("object").fillna(fallback)
            column_series = column_series.mask(
                column_series.astype(str).str.strip().isin(["", "nan", "None"]),
                fallback,
            )
        return column_series

    summary_df["时间"] = _text_series("logged_timestamp", "当前无").astype(str)
    summary_df["决策日期"] = _text_series("decision_date", "当前无").astype(str)
    summary_df["股票代码"] = _text_series("stock_code", "当前无")
    summary_df["候选层级"] = _text_series("candidate_tier", "当前无")
    summary_df["人工复核门"] = _text_series("manual_review_gate", "当前无")
    summary_df["人工动作"] = _text_series("manual_action", "继续观察")
    summary_df["记录备注"] = _text_series("note", "-")
    summary_df["当前证据"] = _text_series("current_evidence", "当前无")
    summary_df["一致性等级"] = _text_series("consistency_grade", "当前无")
    summary_df["主场景"] = _text_series("context_label", "当前无")
    summary_df["规则预设"] = _text_series("rule_preset", "当前无")
    summary_df["领先规则"] = _text_series("leading_rule", "当前无")
    summary_df["股票范围"] = _text_series("stock_pool_context", "当前无")
    summary_df["模型"] = _text_series("model_name", "当前无")
    summary_df["策略"] = _text_series("strategy_mode", "当前无")
    summary_df["成本后超额收益"] = pd.to_numeric(
        summary_df.get("cost_adjusted_excess_return", pd.Series(dtype="float64")),
        errors="coerce",
    )
    summary_df["胜率"] = pd.to_numeric(
        summary_df.get("win_rate", pd.Series(dtype="float64")),
        errors="coerce",
    )
    summary_df["成本后最大回撤"] = pd.to_numeric(
        summary_df.get("max_drawdown", pd.Series(dtype="float64")),
        errors="coerce",
    )
    summary_df["正超额窗口数"] = pd.to_numeric(
        summary_df.get("positive_window_count", pd.Series(dtype="float64")),
        errors="coerce",
    )
    summary_df["一致性分数"] = pd.to_numeric(
        summary_df.get("consistency_score", pd.Series(dtype="float64")),
        errors="coerce",
    )
    summary_df = summary_df.sort_values("时间", ascending=False).reset_index(drop=True)

    tracked_df = summary_df[summary_df["人工动作"] == "已跟踪"].copy()
    repeated_tracked_count = (
        int(tracked_df["股票代码"].value_counts().ge(2).sum())
        if not tracked_df.empty
        else 0
    )

    summary_display_df = summary_df.copy()
    for column in ["成本后超额收益", "胜率", "成本后最大回撤"]:
        summary_display_df[column] = summary_display_df[column].map(
            lambda value: "-" if pd.isna(value) else f"{value:.2%}"
        )
    for column in ["正超额窗口数", "一致性分数"]:
        summary_display_df[column] = summary_display_df[column].map(
            lambda value: "-" if pd.isna(value) else int(value)
        )

    tracked_count = int((summary_df["人工动作"] == "已跟踪").sum())
    ignored_count = int((summary_df["人工动作"] == "暂不跟踪").sum())
    observe_count = int((summary_df["人工动作"] == "继续观察").sum())

    if tracked_count == 0:
        overall_text = "当前日志里还没有“已跟踪”记录，更适合先把候选名字的实际人工动作持续记下来。"
    elif tracked_count >= max(2, int(len(summary_df) * 0.45)):
        overall_text = "当前人工决策日志里已经形成一批“已跟踪”记录，适合继续回看这些名字后续是否真的更值得跟。"
    else:
        overall_text = "当前人工决策日志更像谨慎筛选风格，“已跟踪”只集中在少数名字上。"

    if repeated_tracked_count >= 2:
        behavior_text = f"当前已有 {repeated_tracked_count} 只股票在多次决策里被重复标记为“已跟踪”，说明你已经开始形成相对稳定的人工关注名单。"
    elif observe_count > tracked_count:
        behavior_text = "当前更多名字仍停留在“继续观察”，说明你的人工筛选更偏保守，倾向先保留观察而不是立即跟踪。"
    else:
        behavior_text = "当前人工动作在“已跟踪 / 暂不跟踪 / 继续观察”之间仍比较分散，后续更适合结合后验表现继续校准自己的筛选节奏。"

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "metrics": {
            "decision_count": int(len(summary_df)),
            "tracked_count": tracked_count,
            "ignored_count": ignored_count,
            "observe_count": observe_count,
            "repeated_tracked_count": repeated_tracked_count,
        },
        "interpretation": {
            "overall_text": overall_text,
            "behavior_text": behavior_text,
            "caution_text": "人工决策日志只用于纸面跟踪和复盘，不构成自动执行或投资建议。",
        },
    }


# Keep these high-level fields stable across layers:
# - leading_rule: current relative leader among comparable rule variants.
# - context_label/context_text: dominant scenario label and its explanation.
# - posterior_summary: research-oriented posterior takeaway.
# - priority_reason: why the current priority ticker is ranked first.
# - risk_note: the main caution that should follow the takeaway above.
def build_research_semantic_summary(
    candidate_summary=None,
    candidate_interpretation=None,
    review_interpretation=None,
    posterior_interpretation=None,
    context_metrics=None,
    context_interpretation=None,
    calibration_metrics=None,
    calibration_interpretation=None,
):
    candidate_summary = candidate_summary or {}
    candidate_interpretation = candidate_interpretation or {}
    review_interpretation = review_interpretation or {}
    posterior_interpretation = posterior_interpretation or {}
    context_metrics = context_metrics or {}
    context_interpretation = context_interpretation or {}
    calibration_metrics = calibration_metrics or {}
    calibration_interpretation = calibration_interpretation or {}

    return {
        "semantic_version": "v65",
        "priority_ticker": candidate_summary.get("priority_ticker") or "",
        "priority_reason": _pick_semantic_text(
            candidate_summary.get("priority_reason"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["priority_reason"],
        ),
        "candidate_summary": _pick_semantic_text(
            candidate_interpretation.get("status_text"),
            candidate_interpretation.get("tier_text"),
            candidate_summary.get("tier_balance_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["candidate_summary"],
        ),
        "review_summary": _pick_semantic_text(
            review_interpretation.get("status_text"),
            review_interpretation.get("usage_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["review_summary"],
        ),
        "posterior_summary": _pick_semantic_text(
            posterior_interpretation.get("summary_text"),
            posterior_interpretation.get("overall_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["posterior_summary"],
        ),
        "posterior_horizon_text": _pick_semantic_text(
            posterior_interpretation.get("horizon_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["posterior_horizon_text"],
        ),
        "posterior_comparison_text": _pick_semantic_text(
            posterior_interpretation.get("comparison_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["posterior_comparison_text"],
        ),
        "posterior_boundary_text": _pick_semantic_text(
            posterior_interpretation.get("boundary_text"),
            posterior_interpretation.get("caution_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["posterior_boundary_text"],
        ),
        "context_label": _pick_semantic_text(
            context_metrics.get("leading_context"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["context_label"],
        ),
        "context_text": _pick_semantic_text(
            context_interpretation.get("context_text"),
            context_interpretation.get("overall_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["context_text"],
        ),
        "leading_rule": _pick_semantic_text(
            calibration_metrics.get("leading_rule"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["leading_rule"],
        ),
        "leading_rule_text": _pick_semantic_text(
            calibration_interpretation.get("overall_text"),
            calibration_interpretation.get("strictness_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["leading_rule_text"],
        ),
        "leading_rule_value": snapshot_safe_value(
            calibration_metrics.get("leading_value")
        ),
        "risk_note": _pick_semantic_text(
            candidate_summary.get("risk_note"),
            candidate_interpretation.get("caution_text"),
            review_interpretation.get("caution_text"),
            posterior_interpretation.get("caution_text"),
            posterior_interpretation.get("boundary_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["risk_note"],
        ),
    }


def build_monitoring_semantic_summary(
    monitoring_metrics,
    monitoring_interpretation,
    leading_rule="",
    context_label="",
):
    monitoring_metrics = monitoring_metrics or {}
    monitoring_interpretation = monitoring_interpretation or {}
    return {
        "semantic_version": "v65",
        "priority_ticker": _normalize_semantic_text(
            monitoring_metrics.get("priority_ticker"),
            "",
        ),
        "priority_reason": _pick_semantic_text(
            monitoring_metrics.get("priority_reason"),
            monitoring_metrics.get("priority_reason_summary"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["priority_reason"],
        ),
        "priority_summary": _pick_semantic_text(
            monitoring_interpretation.get("priority_summary"),
            monitoring_interpretation.get("priority_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["priority_summary"],
        ),
        "risk_note": _pick_semantic_text(
            monitoring_metrics.get("risk_note"),
            monitoring_metrics.get("priority_risk_summary"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["risk_note"],
        ),
        "notification_summary": _pick_semantic_text(
            monitoring_interpretation.get("notification_summary"),
            monitoring_interpretation.get("notification_center_text"),
            monitoring_interpretation.get("alerts_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["notification_summary"],
        ),
        "freshness_summary": _pick_semantic_text(
            monitoring_interpretation.get("freshness_summary"),
            monitoring_interpretation.get("freshness_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["freshness_summary"],
        ),
        "leading_rule": _pick_semantic_text(
            leading_rule,
            fallback=SEMANTIC_SUMMARY_DEFAULTS["leading_rule"],
        ),
        "context_label": _pick_semantic_text(
            context_label,
            fallback=SEMANTIC_SUMMARY_DEFAULTS["context_label"],
        ),
        "monitoring_boundary_text": _pick_semantic_text(
            monitoring_interpretation.get("monitoring_boundary_text"),
            monitoring_interpretation.get("boundary_text"),
            fallback=SEMANTIC_SUMMARY_DEFAULTS["monitoring_boundary_text"],
        ),
    }


def build_research_snapshot_record(
    timestamp_text,
    research_mode,
    primary_ticker,
    active_ticker_list,
    start_date,
    end_date,
    model_name,
    strategy_label,
    rule_preset,
    rule_config,
    candidate_summary,
    candidate_pool_df,
    review_summary_df,
    review_metrics,
    review_interpretation,
    posterior_metrics,
    posterior_interpretation,
    context_metrics,
    context_interpretation,
    calibration_metrics,
):
    candidate_tickers = []
    candidate_tier_map = {}
    if candidate_pool_df is not None and not candidate_pool_df.empty:
        candidate_tickers = (
            candidate_pool_df.loc[
                candidate_pool_df["候选层级"] == "候选池", "股票代码"
            ]
            .dropna()
            .astype(str)
            .tolist()
        )
        candidate_tier_map = {
            str(row["股票代码"]): _normalize_snapshot_text(row.get("候选层级"), "当前无")
            for _, row in candidate_pool_df.iterrows()
            if _normalize_rule_signature(row.get("股票代码")) is not None
        }

    manual_review_tickers = []
    review_gate_map = {}
    if review_summary_df is not None and not review_summary_df.empty:
        manual_review_tickers = (
            review_summary_df.loc[
                review_summary_df["人工复核门"] == "可人工复核", "股票代码"
            ]
            .dropna()
            .astype(str)
            .tolist()
        )
        review_gate_map = {
            str(row["股票代码"]): _normalize_snapshot_text(row.get("人工复核门"), "当前无")
            for _, row in review_summary_df.iterrows()
            if _normalize_rule_signature(row.get("股票代码")) is not None
        }

    active_tickers = [str(ticker) for ticker in active_ticker_list if str(ticker).strip()]
    stock_scope_text = "、".join(active_tickers) if active_tickers else str(primary_ticker)
    stock_scope_text = stock_scope_text[:120]
    semantic_summary = build_research_semantic_summary(
        candidate_summary,
        {},
        review_interpretation,
        posterior_interpretation,
        context_metrics,
        context_interpretation,
        calibration_metrics,
        {},
    )

    return {
        "timestamp": timestamp_text,
        "research_mode": research_mode,
        "primary_ticker": str(primary_ticker),
        "stock_pool": stock_scope_text,
        "stock_pool_size": len(active_tickers) if active_tickers else 1,
        "date_range": f"{start_date} 至 {end_date}",
        "model_name": model_name,
        "strategy_mode": strategy_label,
        "rule_preset": rule_preset,
        "rule_config": {
            key: snapshot_safe_value(value) for key, value in rule_config.items()
        },
        "candidate_count": int(candidate_summary.get("candidate_count", 0)),
        "watch_count": int(candidate_summary.get("watch_count", 0)),
        "deprioritized_count": int(candidate_summary.get("deprioritized_count", 0)),
        "priority_ticker": semantic_summary["priority_ticker"],
        "priority_reason": semantic_summary["priority_reason"],
        "candidate_summary": semantic_summary["candidate_summary"],
        "candidate_tickers": candidate_tickers,
        "candidate_tier_map": candidate_tier_map,
        "review_ready_count": int(review_metrics.get("review_ready_count", 0)),
        "review_cautious_count": int(review_metrics.get("review_cautious_count", 0)),
        "review_defer_count": int(review_metrics.get("review_defer_count", 0)),
        "manual_review_tickers": manual_review_tickers,
        "review_gate_map": review_gate_map,
        "review_summary": semantic_summary["review_summary"],
        "posterior_summary": semantic_summary["posterior_summary"],
        "posterior_horizon_text": semantic_summary["posterior_horizon_text"],
        "posterior_comparison_text": semantic_summary["posterior_comparison_text"],
        "posterior_boundary_text": semantic_summary["posterior_boundary_text"],
        "context_label": semantic_summary["context_label"],
        "context_text": semantic_summary["context_text"],
        "leading_rule": semantic_summary["leading_rule"],
        "leading_rule_text": semantic_summary["leading_rule_text"],
        "leading_rule_value": semantic_summary["leading_rule_value"],
        "risk_note": semantic_summary["risk_note"],
        "semantic_version": semantic_summary["semantic_version"],
        "semantic_summary": semantic_summary,
    }


@st.cache_data(show_spinner=False)
def build_research_snapshot_history_summary(snapshot_records):
    if not snapshot_records:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "snapshot_count": 0,
                "recurring_candidate_count": 0,
                "current_recurring_count": 0,
                "rule_shift_count": 0,
                "context_shift_count": 0,
            },
            "interpretation": {
                "overall_text": "当前还没有已保存的研究快照。",
                "candidate_text": "完成多次分析后，这里会帮助回看哪些候选名字在近期反复出现。",
                "rule_text": "当前还无法判断领先规则和主场景是否稳定。",
                "caution_text": "快照回看更适合做周期复盘和研究对照，不构成投资建议。",
            },
        }

    summary_df = pd.DataFrame(snapshot_records).copy()
    summary_df["timestamp"] = summary_df["timestamp"].astype(str)
    summary_df["当前候选池数量"] = pd.to_numeric(summary_df.get("candidate_count", 0), errors="coerce").fillna(0).astype(int)
    summary_df["可人工复核数量"] = pd.to_numeric(summary_df.get("review_ready_count", 0), errors="coerce").fillna(0).astype(int)
    summary_df["当前优先关注股票"] = summary_df.get("priority_ticker", "").replace("", "当前无")
    summary_df["当前相对领先规则"] = summary_df.get("leading_rule", "").replace("", "当前无")
    summary_df["当前主场景"] = summary_df.get("context_label", "").replace("", "当前无")
    summary_df["主要后验结论"] = summary_df.get("posterior_summary", "").replace("", "当前后验证据仍有限。")
    summary_df["当前风险提示"] = summary_df.get("risk_note", "").replace("", "当前仍需谨慎复核。")
    stock_pool_series = summary_df.get("stock_pool")
    if stock_pool_series is None:
        stock_pool_series = pd.Series(pd.NA, index=summary_df.index, dtype="object")
    else:
        stock_pool_series = stock_pool_series.astype("object")
    stock_pool_series = stock_pool_series.mask(
        stock_pool_series.astype(str).str.strip().isin(["", "nan", "None"])
    )

    primary_ticker_series = summary_df.get("primary_ticker")
    if primary_ticker_series is None:
        primary_ticker_series = pd.Series(pd.NA, index=summary_df.index, dtype="object")
    else:
        primary_ticker_series = primary_ticker_series.astype("object")
    primary_ticker_series = primary_ticker_series.mask(
        primary_ticker_series.astype(str).str.strip().isin(["", "nan", "None"])
    )

    summary_df["股票范围"] = stock_pool_series.combine_first(primary_ticker_series).fillna("不适用")
    summary_df["时间"] = summary_df["timestamp"]
    summary_df["研究模式"] = summary_df.get("research_mode", "当前无")
    summary_df = summary_df.sort_values("时间", ascending=False).reset_index(drop=True)

    candidate_frequency = {}
    for candidate_list in summary_df.get("candidate_tickers", []):
        if not isinstance(candidate_list, list):
            continue
        for ticker in candidate_list:
            candidate_frequency[str(ticker)] = candidate_frequency.get(str(ticker), 0) + 1

    recurring_candidate_count = sum(
        1 for count in candidate_frequency.values() if count >= 2
    )
    latest_snapshot = summary_df.iloc[0].to_dict()
    latest_candidates = latest_snapshot.get("candidate_tickers", [])
    current_recurring_count = sum(
        1 for ticker in latest_candidates if candidate_frequency.get(str(ticker), 0) >= 2
    ) if isinstance(latest_candidates, list) else 0

    unique_rules = [
        rule for rule in summary_df["当前相对领先规则"].tolist()
        if _normalize_rule_signature(rule) not in [None, "当前无"]
    ]
    unique_contexts = [
        context for context in summary_df["当前主场景"].tolist()
        if _normalize_rule_signature(context) not in [None, "当前无"]
    ]
    normalized_rules = [
        signature for signature in (_normalize_rule_signature(rule) for rule in unique_rules)
        if signature not in [None, "当前无"]
    ]
    normalized_contexts = [
        signature for signature in (_normalize_rule_signature(context) for context in unique_contexts)
        if signature not in [None, "当前无"]
    ]
    rule_shift_count = max(
        0,
        pd.Series(normalized_rules, dtype="object").nunique() - 1,
    )
    context_shift_count = max(
        0,
        pd.Series(normalized_contexts, dtype="object").nunique() - 1,
    )

    if len(summary_df) >= 2:
        previous_snapshot = summary_df.iloc[1].to_dict()
        candidate_delta = int(latest_snapshot["当前候选池数量"]) - int(previous_snapshot["当前候选池数量"])
    else:
        candidate_delta = 0

    if current_recurring_count >= max(1, int(max(1, latest_snapshot["当前候选池数量"]) * 0.5)):
        candidate_text = (
            f"当前候选池里有 {current_recurring_count} 只名字在近期快照中重复出现，说明当前重点候选并不完全是一次性结果。"
        )
    elif latest_snapshot["当前候选池数量"] == 0:
        candidate_text = "当前快照里没有形成候选池，近期研究重点仍偏保守。"
    else:
        candidate_text = "当前候选池里多数名字更像新出现的研究对象，近期候选结论仍有一定变动。"

    if rule_shift_count == 0 and normalized_rules:
        rule_text = f"近期领先规则主要保持在 {normalized_rules[0]}，规则偏好相对更稳定。"
    elif rule_shift_count > 0 and context_shift_count > 0:
        rule_text = "近期领先规则和主场景都出现切换，说明规则偏好和环境读数仍在波动。"
    elif rule_shift_count > 0:
        rule_text = "近期领先规则有切换，但主场景变化相对有限，说明规则偏好还没有完全稳定。"
    else:
        rule_text = "当前主场景有变化，但领先规则还没有形成持续切换。"

    if len(summary_df) == 1:
        overall_text = "当前只有 1 条研究快照，暂时更适合先把它作为后续周期复盘的起点。"
    elif candidate_delta > 0 and current_recurring_count > 0:
        overall_text = "近期候选池数量略有扩张，同时当前候选里也保留了一部分重复出现名字，整体画面略偏延续。"
    elif candidate_delta < 0:
        overall_text = "近期候选池数量有所收缩，说明当前研究结论比上一轮更谨慎。"
    else:
        overall_text = "近期快照显示候选规模没有明显单边变化，当前研究结论更像在细微调整而不是完全重置。"

    caution_text = (
        "研究快照回看更适合帮助判断结论是在重复、扩散还是切换；"
        " 它仍然依赖当前样本、规则和环境标签，不构成投资建议。"
    )

    summary_display_df = summary_df[
        [
            "时间",
            "研究模式",
            "股票范围",
            "当前候选池数量",
            "可人工复核数量",
            "当前优先关注股票",
            "当前相对领先规则",
            "当前主场景",
            "主要后验结论",
            "当前风险提示",
        ]
    ].copy()

    chart_df = summary_df[
        ["时间", "当前候选池数量", "可人工复核数量", "当前相对领先规则"]
    ].copy()

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "snapshot_count": len(summary_df),
            "recurring_candidate_count": recurring_candidate_count,
            "current_recurring_count": current_recurring_count,
            "rule_shift_count": rule_shift_count,
            "context_shift_count": context_shift_count,
        },
        "interpretation": {
            "overall_text": overall_text,
            "candidate_text": candidate_text,
            "rule_text": rule_text,
            "caution_text": caution_text,
        },
    }


@st.cache_data(show_spinner=False)
def build_research_snapshot_difference_summary(latest_snapshot, previous_snapshot):
    if not latest_snapshot or not previous_snapshot:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "metrics": {
                "candidate_delta": 0,
                "review_ready_delta": 0,
                "added_candidate_count": 0,
                "removed_candidate_count": 0,
                "tier_changed_count": 0,
                "review_changed_count": 0,
                "changed_stock_count": 0,
                "priority_changed": False,
                "rule_changed": False,
                "context_changed": False,
            },
            "summary": {
                "comparison_label": "当前快照不足，暂不生成快照差异对比。",
                "priority_text": "当前还没有足够的快照来比较优先关注股票变化。",
                "rule_text": "当前还没有足够的快照来比较领先规则和主场景变化。",
                "candidate_text": "当前还没有足够的快照来比较候选池新增或移出情况。",
            },
            "interpretation": {
                "overall_text": "当前快照数量不足，暂时还不能形成直接的快照差异复盘。",
                "breadth_text": "当至少有两条快照时，这里会判断变化是集中在少数名字还是更广泛扩散。",
                "driver_text": "当规则或主场景发生切换时，这里也会提示它们是否可能与快照差异同时出现。",
                "caution_text": "快照差异层只用于周期复盘和研究对照，不构成投资建议。",
            },
        }

    latest_tier_map = _build_snapshot_tier_map(latest_snapshot)
    previous_tier_map = _build_snapshot_tier_map(previous_snapshot)
    latest_review_map = _build_snapshot_review_map(latest_snapshot)
    previous_review_map = _build_snapshot_review_map(previous_snapshot)

    latest_candidates = {
        ticker for ticker, tier in latest_tier_map.items() if tier == "候选池"
    }
    previous_candidates = {
        ticker for ticker, tier in previous_tier_map.items() if tier == "候选池"
    }

    added_candidates = sorted(latest_candidates - previous_candidates)
    removed_candidates = sorted(previous_candidates - latest_candidates)

    all_change_tickers = sorted(
        set(latest_tier_map.keys())
        | set(previous_tier_map.keys())
        | set(latest_review_map.keys())
        | set(previous_review_map.keys())
        | set(added_candidates)
        | set(removed_candidates)
    )

    change_rows = []
    tier_changed_count = 0
    review_changed_count = 0
    changed_stock_count = 0

    for ticker in all_change_tickers:
        previous_tier = previous_tier_map.get(ticker, "当前无")
        latest_tier = latest_tier_map.get(ticker, "当前无")
        previous_review = previous_review_map.get(ticker, "当前无")
        latest_review = latest_review_map.get(ticker, "当前无")

        if previous_tier == latest_tier and previous_review == latest_review:
            continue

        if previous_tier != latest_tier:
            tier_changed_count += 1
            if previous_tier == "当前无":
                tier_change_text = f"新进入 {latest_tier}"
            elif latest_tier == "当前无":
                tier_change_text = f"移出 {previous_tier}"
            elif previous_tier == "候选池" and latest_tier == "观察池":
                tier_change_text = "候选降级为观察"
            elif previous_tier == "观察池" and latest_tier == "候选池":
                tier_change_text = "观察升级为候选"
            else:
                tier_change_text = f"{previous_tier} -> {latest_tier}"
        else:
            tier_change_text = "候选层未变"

        if previous_review != latest_review:
            review_changed_count += 1
            if previous_review == "当前无":
                review_change_text = f"新进入 {latest_review}"
            elif latest_review == "当前无":
                review_change_text = f"移出 {previous_review}"
            else:
                review_change_text = f"{previous_review} -> {latest_review}"
        else:
            review_change_text = "人工复核未变"

        if tier_change_text != "候选层未变" and review_change_text != "人工复核未变":
            change_type = "候选层与人工复核都变化"
        elif tier_change_text != "候选层未变":
            change_type = "候选层变化"
        else:
            change_type = "人工复核变化"

        changed_stock_count += 1
        change_rows.append(
            {
                "股票代码": ticker,
                "候选层变化": tier_change_text,
                "人工复核变化": review_change_text,
                "当前候选层": latest_tier,
                "当前人工复核门": latest_review,
                "变化归类": change_type,
            }
        )

    summary_df = pd.DataFrame(change_rows)
    if not summary_df.empty:
        change_priority = {
            "候选层与人工复核都变化": 0,
            "候选层变化": 1,
            "人工复核变化": 2,
        }
        summary_df["_排序"] = summary_df["变化归类"].map(change_priority).fillna(99)
        summary_df = summary_df.sort_values(
            ["_排序", "股票代码"],
            ascending=[True, True],
        ).drop(columns="_排序").reset_index(drop=True)

    candidate_delta = int(latest_snapshot.get("candidate_count", 0) or 0) - int(previous_snapshot.get("candidate_count", 0) or 0)
    review_ready_delta = int(latest_snapshot.get("review_ready_count", 0) or 0) - int(previous_snapshot.get("review_ready_count", 0) or 0)
    latest_priority = _normalize_snapshot_text(latest_snapshot.get("priority_ticker"), "当前无")
    previous_priority = _normalize_snapshot_text(previous_snapshot.get("priority_ticker"), "当前无")
    latest_rule = _normalize_snapshot_text(latest_snapshot.get("leading_rule"), "当前无")
    previous_rule = _normalize_snapshot_text(previous_snapshot.get("leading_rule"), "当前无")
    latest_context = _normalize_snapshot_text(latest_snapshot.get("context_label"), "当前无")
    previous_context = _normalize_snapshot_text(previous_snapshot.get("context_label"), "当前无")

    priority_changed = latest_priority != previous_priority
    rule_changed = latest_rule != previous_rule
    context_changed = latest_context != previous_context

    if priority_changed:
        priority_text = f"当前优先关注股票由 {previous_priority} 变为 {latest_priority}。"
    else:
        priority_text = f"当前优先关注股票仍是 {latest_priority}，近期优先关注对象没有变化。"

    rule_text_parts = []
    if rule_changed:
        rule_text_parts.append(f"领先规则由 {previous_rule} 切换到 {latest_rule}")
    else:
        rule_text_parts.append(f"领先规则仍保持在 {latest_rule}")
    if context_changed:
        rule_text_parts.append(f"主场景由 {previous_context} 变为 {latest_context}")
    else:
        rule_text_parts.append(f"主场景仍为 {latest_context}")
    rule_text = "；".join(rule_text_parts) + "。"

    if added_candidates or removed_candidates:
        candidate_text = (
            f"候选池新增 {len(added_candidates)} 只、移出 {len(removed_candidates)} 只；"
            f"新增：{'、'.join(added_candidates[:4]) if added_candidates else '无'}；"
            f"移出：{'、'.join(removed_candidates[:4]) if removed_candidates else '无'}。"
        )
    elif candidate_delta != 0:
        candidate_text = f"候选池数量变化 {candidate_delta:+d}，但当前没有识别到清楚的逐股票新增/移出记录。"
    else:
        candidate_text = "候选池名单与上一条快照基本一致，当前没有明显新增或移出名字。"

    comparison_label = (
        f"对比快照：{latest_snapshot.get('timestamp', '当前')} vs {previous_snapshot.get('timestamp', '上一条')}。"
    )

    if changed_stock_count == 0 and not rule_changed and not context_changed:
        overall_text = "最近两条快照之间整体较稳定，候选层、人工复核门和规则场景都没有明显变化。"
    elif candidate_delta > 0 and review_ready_delta >= 0:
        overall_text = "最近快照更像在扩张当前关注范围，同时没有明显削弱人工复核层。"
    elif candidate_delta < 0 and review_ready_delta <= 0:
        overall_text = "最近快照显示关注范围有所收缩，整体结论比上一轮更谨慎。"
    else:
        overall_text = "最近快照出现了增减并存的调整，当前研究画面更像在重新排序而不是单边强化。"

    if changed_stock_count <= 2:
        breadth_text = "当前变化更集中在少数名字上，说明快照差异还不算广泛扩散。"
    else:
        breadth_text = f"当前共有 {changed_stock_count} 只股票出现候选层或人工复核变化，变化已不只是个别名字。"

    if rule_changed and context_changed:
        driver_text = "最近领先规则和主场景同时切换，说明快照差异可能既与规则偏好变化有关，也与当前环境读数变化有关。"
    elif rule_changed:
        driver_text = "最近领先规则发生切换，规则偏好变化可能是这次快照差异的重要背景。"
    elif context_changed:
        driver_text = "最近主场景发生变化，环境标签切换可能解释了部分候选层差异。"
    else:
        driver_text = "最近规则和主场景都没有明显切换，当前差异更像主要来自个股层面的研究结果变化。"

    caution_text = (
        "快照差异层更适合帮助做周期复盘，判断变化是集中、扩散还是切换；"
        " 它不是自动执行信号，也不构成投资建议。"
    )

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_df.copy(),
        "metrics": {
            "candidate_delta": candidate_delta,
            "review_ready_delta": review_ready_delta,
            "added_candidate_count": len(added_candidates),
            "removed_candidate_count": len(removed_candidates),
            "tier_changed_count": tier_changed_count,
            "review_changed_count": review_changed_count,
            "changed_stock_count": changed_stock_count,
            "priority_changed": priority_changed,
            "rule_changed": rule_changed,
            "context_changed": context_changed,
        },
        "summary": {
            "comparison_label": comparison_label,
            "priority_text": priority_text,
            "rule_text": rule_text,
            "candidate_text": candidate_text,
        },
        "interpretation": {
            "overall_text": overall_text,
            "breadth_text": breadth_text,
            "driver_text": driver_text,
            "caution_text": caution_text,
        },
    }


def build_snapshot_review_request(review_config=None, **kwargs):
    review_config = dict(review_config or {})
    review_config.update(kwargs)

    snapshot_records = list(review_config.get("snapshot_records", []))
    latest_snapshot = review_config.get("latest_snapshot")
    previous_snapshot = review_config.get("previous_snapshot")

    if latest_snapshot is None and snapshot_records:
        latest_snapshot = snapshot_records[0]
    if previous_snapshot is None and len(snapshot_records) >= 2:
        previous_snapshot = snapshot_records[1]

    return asdict(
        SnapshotReviewConfig(
            snapshot_records=snapshot_records,
            latest_snapshot=latest_snapshot,
            previous_snapshot=previous_snapshot,
        )
    )


def run_snapshot_review(review_config):
    config = build_snapshot_review_request(review_config)
    history_prepared = build_research_snapshot_history_summary(
        config["snapshot_records"]
    )
    difference_prepared = build_research_snapshot_difference_summary(
        config["latest_snapshot"],
        config["previous_snapshot"],
    )

    snapshot_count = int(
        history_prepared.get("metrics", {}).get("snapshot_count", 0)
    )
    changed_stock_count = int(
        difference_prepared.get("metrics", {}).get("changed_stock_count", 0)
    )
    latest_snapshot_semantic_summary = _build_snapshot_semantic_summary(
        config["latest_snapshot"] or {}
    )
    selected_snapshot_pair = {
        "latest_snapshot": config["latest_snapshot"] or {},
        "previous_snapshot": config["previous_snapshot"] or {},
    }

    return create_pipeline_result_contract(
        status="ok" if snapshot_count > 0 else "empty",
        error_message=""
        if snapshot_count > 0
        else "当前还没有可用于回看的研究快照。",
        config=config,
        summary=merge_semantic_summary_fields(
            {
                "snapshot_count": snapshot_count,
                "changed_stock_count": changed_stock_count,
                "comparison_label": difference_prepared.get("summary", {}).get(
                    "comparison_label",
                    "当前快照差异说明仍有限。",
                ),
                "latest_priority_ticker": latest_snapshot_semantic_summary.get(
                    "priority_ticker", ""
                ),
                "latest_leading_rule": latest_snapshot_semantic_summary.get(
                    "leading_rule",
                    SEMANTIC_SUMMARY_DEFAULTS["leading_rule"],
                ),
                "latest_context_label": latest_snapshot_semantic_summary.get(
                    "context_label",
                    SEMANTIC_SUMMARY_DEFAULTS["context_label"],
                ),
                "latest_posterior_summary": latest_snapshot_semantic_summary.get(
                    "posterior_summary",
                    SEMANTIC_SUMMARY_DEFAULTS["posterior_summary"],
                ),
                "latest_risk_note": latest_snapshot_semantic_summary.get(
                    "risk_note",
                    SEMANTIC_SUMMARY_DEFAULTS["risk_note"],
                ),
            },
            latest_snapshot_semantic_summary,
            preferred_keys=[
                key_name
                for key_name in RESEARCH_SEMANTIC_FIELDS
                if key_name != "semantic_version"
            ],
        ),
        tables={
            "history_summary_df": history_prepared.get("summary_df", pd.DataFrame()),
            "history_display_df": history_prepared.get(
                "summary_display_df", pd.DataFrame()
            ),
            "difference_summary_df": difference_prepared.get(
                "summary_df", pd.DataFrame()
            ),
            "difference_display_df": difference_prepared.get(
                "summary_display_df", pd.DataFrame()
            ),
        },
        chart_data={
            "history_chart_df": history_prepared.get("chart_df", pd.DataFrame()),
        },
        interpretation={
            "history": history_prepared.get("interpretation", {}),
            "difference": difference_prepared.get("interpretation", {}),
        },
        records={
            "selected_snapshot_pair": selected_snapshot_pair,
        },
        history_prepared=history_prepared,
        difference_prepared=difference_prepared,
        selected_snapshot_pair=selected_snapshot_pair,
    )


def build_research_comparison_workspace_df(
    primary_ticker,
    primary_model_name,
    primary_strategy_label,
    current_feature_label,
    model_research_overview_df,
    long_flat_metrics,
    long_short_metrics,
    feature_research_summary_df,
    robustness_summary_df,
    experiment_summary_df,
    cross_sectional_summary_df,
    history_records,
    trade_cost_pct=pd.NA,
    slippage_pct=pd.NA,
    robustness_window_count=pd.NA,
):
    standardized_records = []

    for _, row in model_research_overview_df.iterrows():
        standardized_records.append(
            normalize_model_result(
                row=row,
                ticker=primary_ticker,
                strategy_mode=primary_strategy_label,
                feature_config=current_feature_label,
                trade_cost_pct=trade_cost_pct,
                slippage_pct=slippage_pct,
                window_count=robustness_window_count,
            )
        )

    for strategy_name, strategy_metrics in [
        ("Long/Flat", long_flat_metrics),
        ("Long/Short", long_short_metrics),
    ]:
        standardized_records.append(
            normalize_strategy_result(
                strategy_name=strategy_name,
                strategy_metrics=strategy_metrics,
                ticker=primary_ticker,
                model_name=primary_model_name,
                feature_config=current_feature_label,
                trade_cost_pct=trade_cost_pct,
                slippage_pct=slippage_pct,
            )
        )

    for _, row in feature_research_summary_df.iterrows():
        standardized_records.append(
            normalize_feature_result(
                row=row,
                ticker=primary_ticker,
                model_name=primary_model_name,
                strategy_mode=primary_strategy_label,
                trade_cost_pct=trade_cost_pct,
                slippage_pct=slippage_pct,
                window_count=robustness_window_count,
            )
        )

    for _, row in robustness_summary_df.iterrows():
        standardized_records.append(
            normalize_robustness_result(
                row=row,
                ticker=primary_ticker,
                model_name=primary_model_name,
                strategy_mode=primary_strategy_label,
                feature_config=current_feature_label,
                trade_cost_pct=trade_cost_pct,
                slippage_pct=slippage_pct,
                window_count=robustness_window_count,
            )
        )

    for _, row in experiment_summary_df.iterrows():
        standardized_records.append(
            normalize_experiment_result(
                row=row,
                ticker=primary_ticker,
                feature_config=current_feature_label,
                trade_cost_pct=trade_cost_pct,
                slippage_pct=slippage_pct,
            )
        )

    stock_pool_context = "、".join(
        cross_sectional_summary_df["股票代码"].dropna().astype(str).tolist()
    ) if not cross_sectional_summary_df.empty else primary_ticker

    for _, row in cross_sectional_summary_df.iterrows():
        standardized_records.append(
            normalize_cross_section_result(
                row=row,
                stock_pool_context=stock_pool_context,
                trade_cost_pct=trade_cost_pct,
                slippage_pct=slippage_pct,
                window_count=robustness_window_count,
            )
        )

    standardized_records.extend(history_records)

    comparison_rows = [
        convert_standard_record_to_comparison_row(record)
        for record in standardized_records
    ]
    return pd.DataFrame(comparison_rows, columns=COMPARISON_WORKSPACE_COLUMNS)


def prepare_research_management_bundle(
    active_ticker,
    active_start_date,
    active_end_date,
    primary_strategy_label,
    primary_model_name,
    trade_cost_pct,
    slippage_pct,
    robustness_window_count,
    selected_backtest_metrics,
    selected_feature_group_label,
    model_research_overview_df,
    long_flat_metrics,
    long_short_metrics,
    feature_research_summary_df,
    robustness_summary_df,
    experiment_summary_df,
    cross_sectional_summary_df,
    history_records,
    start_analysis=False,
    max_history_records=10,
):
    current_research_record = build_research_record(
        active_ticker,
        active_start_date,
        active_end_date,
        primary_strategy_label,
        primary_model_name,
        trade_cost_pct,
        slippage_pct,
        robustness_window_count,
        selected_backtest_metrics,
    )
    current_research_summary_export_df = build_current_research_summary_export_df(
        current_research_record
    )

    updated_history_records = history_records
    if start_analysis:
        updated_history_records = [current_research_record] + history_records
        updated_history_records = updated_history_records[:max_history_records]

    recent_research_history_export_df = build_research_history_export_df(
        updated_history_records
    )
    recent_research_history_display_df = build_research_history_display_df(
        updated_history_records
    )
    research_comparison_df = build_research_comparison_workspace_df(
        active_ticker,
        primary_model_name,
        primary_strategy_label,
        selected_feature_group_label,
        model_research_overview_df,
        long_flat_metrics,
        long_short_metrics,
        feature_research_summary_df,
        robustness_summary_df,
        experiment_summary_df,
        cross_sectional_summary_df,
        updated_history_records,
        trade_cost_pct,
        slippage_pct,
        robustness_window_count,
    )

    return {
        "current_research_record": current_research_record,
        "current_research_summary_export_df": current_research_summary_export_df,
        "updated_history_records": updated_history_records,
        "recent_research_history_export_df": recent_research_history_export_df,
        "recent_research_history_display_df": recent_research_history_display_df,
        "research_comparison_df": research_comparison_df,
    }
