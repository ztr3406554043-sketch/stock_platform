from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date, datetime
import time
from typing import Any

import numpy as np
import pandas as pd

from analysis_utils import (
    build_candidate_pipeline_request,
    build_candidate_rule_config,
    build_market_monitor_snapshot,
    build_manual_decision_review_request,
    build_multi_stock_research_request,
    build_posterior_validation_request,
    build_replay_workflow_request,
    build_workspace_research_request,
    build_candidate_rule_calibration,
    build_candidate_rule_context_analysis,
    run_candidate_pipeline,
    run_manual_decision_review,
    run_multi_stock_research,
    run_posterior_validation,
    run_replay_workflow,
    run_single_stock_research,
    run_workspace_research,
)
from research_utils import (
    build_monitoring_semantic_summary,
    build_research_semantic_summary,
    build_snapshot_review_request,
    merge_semantic_summary_fields,
    run_snapshot_review,
)

__all__ = [
    "run_candidate_pipeline_service",
    "run_candidate_rule_calibration_service",
    "run_candidate_rule_context_service",
    "run_market_snapshot_service",
    "run_manual_decision_review_service",
    "run_multi_stock_research_service",
    "run_posterior_validation_service",
    "run_replay_workflow_service",
    "run_single_stock_research_service",
    "run_snapshot_review_service",
    "run_workspace_research_service",
]


@dataclass
class ServiceResultContract:
    ok: bool = True
    status: str = "ok"
    error_message: str = ""
    service_name: str = ""
    state: dict = field(default_factory=dict)
    payload_meta: dict = field(default_factory=dict)
    request: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    chart_data: dict = field(default_factory=dict)
    interpretation: dict = field(default_factory=dict)
    records: dict = field(default_factory=dict)


def _normalize_service_status(status: Any) -> str:
    status_text = str(status or "unknown").strip().lower()
    if status_text in ["ok", "ready"]:
        return "ok"
    if status_text in ["empty", "no_data"]:
        return "empty"
    if status_text in ["partial", "warning"]:
        return "partial"
    if status_text in ["error", "failed", "failure"]:
        return "error"
    return status_text or "unknown"


def _service_state_label(status: str) -> str:
    return {
        "ok": "已加载",
        "partial": "部分可用",
        "empty": "结果有限",
        "error": "加载失败",
        "idle": "待生成",
        "unknown": "状态未知",
    }.get(status, "状态未知")


def _json_ready_scalar(value: Any):
    if value is None:
        return None
    if isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and pd.isna(value):
            return None
        return value
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.isoformat()
    if is_dataclass(value):
        return _json_ready_value(asdict(value))
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return _json_ready_scalar(value.item())
        except Exception:
            pass
    return str(value)


def _json_ready_value(value: Any):
    if isinstance(value, pd.DataFrame):
        return _serialize_frame_payload(value)
    if isinstance(value, pd.Series):
        return {
            "kind": "series",
            "name": str(value.name) if value.name is not None else "",
            "values": [_json_ready_value(item) for item in value.tolist()],
            "row_count": int(len(value)),
        }
    if isinstance(value, (np.ndarray, pd.Index)):
        return [_json_ready_value(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _json_ready_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_ready_value(item) for item in value]
    return _json_ready_scalar(value)


def _serialize_frame_payload(frame: pd.DataFrame, payload_kind: str = "table"):
    if frame is None:
        frame = pd.DataFrame()

    safe_frame = frame.copy()
    for column_name in safe_frame.columns:
        column_series = safe_frame[column_name]
        if pd.api.types.is_datetime64_any_dtype(column_series):
            safe_frame[column_name] = pd.to_datetime(
                column_series, errors="coerce"
            ).dt.strftime("%Y-%m-%d %H:%M:%S")

    safe_frame = safe_frame.where(pd.notna(safe_frame), None)
    rows = [
        {str(key): _json_ready_value(item) for key, item in record.items()}
        for record in safe_frame.to_dict("records")
    ]
    return {
        "kind": payload_kind,
        "columns": [str(column_name) for column_name in safe_frame.columns.tolist()],
        "rows": rows,
        "row_count": int(len(safe_frame)),
    }


def _serialize_named_frames(frame_map: dict, payload_kind: str):
    serialized = {}
    for key, value in dict(frame_map or {}).items():
        if isinstance(value, pd.DataFrame):
            serialized[str(key)] = _serialize_frame_payload(value, payload_kind)
        else:
            serialized[str(key)] = _json_ready_value(value)
    return serialized


def _serialized_payload_has_content(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, dict) and value.get("kind") in ["table", "chart"]:
        return int(value.get("row_count", 0) or 0) > 0
    if isinstance(value, dict) and value.get("kind") == "series":
        return int(value.get("row_count", 0) or 0) > 0
    if isinstance(value, dict):
        return any(_serialized_payload_has_content(item) for item in value.values())
    if isinstance(value, list):
        return any(_serialized_payload_has_content(item) for item in value)
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _build_service_payload_meta(summary, tables, chart_data, interpretation, records, pipeline_meta=None):
    pipeline_meta = dict(pipeline_meta or {})
    non_empty_table_names = [
        key for key, value in dict(tables or {}).items() if _serialized_payload_has_content(value)
    ]
    non_empty_chart_names = [
        key for key, value in dict(chart_data or {}).items() if _serialized_payload_has_content(value)
    ]
    has_summary = _serialized_payload_has_content(summary)
    has_interpretation = _serialized_payload_has_content(interpretation)
    has_records = _serialized_payload_has_content(records)
    has_tables = bool(non_empty_table_names)
    has_chart_data = bool(non_empty_chart_names)

    return {
        **pipeline_meta,
        "summary_keys": list(dict(summary or {}).keys()),
        "table_names": list(dict(tables or {}).keys()),
        "non_empty_table_names": non_empty_table_names,
        "chart_names": list(dict(chart_data or {}).keys()),
        "non_empty_chart_names": non_empty_chart_names,
        "interpretation_keys": list(dict(interpretation or {}).keys()),
        "record_keys": list(dict(records or {}).keys()),
        "table_count": len(dict(tables or {})),
        "non_empty_table_count": len(non_empty_table_names),
        "chart_count": len(dict(chart_data or {})),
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


def _build_service_state(status, error_message, payload_meta, pipeline_state=None):
    pipeline_state = dict(pipeline_state or {})
    normalized_status = _normalize_service_status(status)
    has_data = bool(dict(payload_meta or {}).get("has_data"))
    state_code = normalized_status
    if state_code == "ok" and not has_data:
        state_code = "empty"
    default_message_map = {
        "ok": "当前结果已准备完成。",
        "partial": "当前结果已部分可用。",
        "empty": "当前结果仍有限。",
        "error": "当前结果加载失败。",
        "idle": "当前结果尚未生成。",
        "unknown": "当前结果状态仍有限。",
    }
    return {
        **pipeline_state,
        "code": state_code,
        "label": pipeline_state.get("label") or _service_state_label(state_code),
        "message": str(
            pipeline_state.get("message") or error_message or default_message_map.get(state_code, "")
        ),
        "has_data": has_data,
        "has_summary": bool(dict(payload_meta or {}).get("has_summary")),
        "has_tables": bool(dict(payload_meta or {}).get("has_tables")),
        "has_chart_data": bool(dict(payload_meta or {}).get("has_chart_data")),
        "has_interpretation": bool(dict(payload_meta or {}).get("has_interpretation")),
        "has_records": bool(dict(payload_meta or {}).get("has_records")),
        "is_partial": state_code == "partial",
        "is_empty": state_code == "empty",
        "is_error": state_code == "error",
        "is_ready": state_code == "ok",
    }


def create_service_result_contract(service_name: str, request: dict, pipeline_result: dict):
    contract_build_start = time.perf_counter()
    pipeline_result = dict(pipeline_result or {})
    status = _normalize_service_status(pipeline_result.get("status", "unknown"))
    error_message = str(pipeline_result.get("error_message", "") or "")
    raw_ok = pipeline_result.get("ok")
    ok = bool(raw_ok) if raw_ok is not None else status != "error"
    serialized_performance = _json_ready_value(pipeline_result.get("performance", {}))
    serialized_tables = _serialize_named_frames(pipeline_result.get("tables", {}), "table")
    serialized_chart_data = _serialize_named_frames(
        pipeline_result.get("chart_data", {}), "chart"
    )
    serialized_summary = _json_ready_value(pipeline_result.get("summary", {}))
    serialized_interpretation = _json_ready_value(pipeline_result.get("interpretation", {}))
    serialized_records = _json_ready_value(pipeline_result.get("records", {}))
    payload_meta = _build_service_payload_meta(
        serialized_summary,
        serialized_tables,
        serialized_chart_data,
        serialized_interpretation,
        serialized_records,
        pipeline_meta={
            **dict(pipeline_result.get("payload_meta", {})),
            "performance": serialized_performance,
            "performance_keys": list(dict(serialized_performance or {}).keys())
            if isinstance(serialized_performance, dict)
            else [],
        },
    )
    state_contract = _build_service_state(
        status,
        error_message,
        payload_meta,
        pipeline_state={
            **dict(pipeline_result.get("state", {})),
            "performance": serialized_performance,
        },
    )
    contract_build_seconds = round(time.perf_counter() - contract_build_start, 4)
    payload_meta["service_contract_seconds"] = contract_build_seconds
    state_contract["service_contract_seconds"] = contract_build_seconds

    service_result = asdict(
        ServiceResultContract(
            ok=ok,
            status=status,
            error_message=error_message,
            service_name=str(service_name),
            state=state_contract,
            payload_meta=payload_meta,
            request=_json_ready_value(request or pipeline_result.get("config", {})),
            summary=serialized_summary,
            tables=serialized_tables,
            chart_data=serialized_chart_data,
            interpretation=serialized_interpretation,
            records=serialized_records,
        )
    )
    service_result["raw_result"] = pipeline_result
    return service_result


def run_single_stock_research_service(research_config=None):
    request_payload = dict(research_config or {})
    extension_flag_names = [
        "include_model_research",
        "include_feature_research",
        "include_experiment_research",
    ]
    if not any(flag_name in request_payload for flag_name in extension_flag_names):
        request_payload.update(
            {
                "include_model_research": True,
                "include_feature_research": True,
                "include_experiment_research": True,
            }
        )
    request = build_workspace_research_request(request_payload)
    pipeline_result = run_single_stock_research(request)
    return create_service_result_contract(
        "single_stock_research", request, pipeline_result
    )


def run_multi_stock_research_service(research_config=None):
    request = build_multi_stock_research_request(research_config or {})
    pipeline_result = run_multi_stock_research(request)
    return create_service_result_contract(
        "multi_stock_research", request, pipeline_result
    )


def run_workspace_research_service(workspace_config=None):
    request = build_workspace_research_request(workspace_config or {})
    pipeline_result = run_workspace_research(request)
    return create_service_result_contract("workspace_research", request, pipeline_result)


def run_candidate_pipeline_service(pipeline_config=None):
    request = build_candidate_pipeline_request(pipeline_config or {})
    pipeline_result = run_candidate_pipeline(request)
    return create_service_result_contract("candidate_pipeline", request, pipeline_result)


def _build_rule_research_request(rule_config=None):
    rule_config = dict(rule_config or {})
    return {
        "summary_df": rule_config.get("summary_df", pd.DataFrame()),
        "ranking_full_df": rule_config.get("ranking_full_df", pd.DataFrame()),
        "data_source": rule_config.get("data_source", "主数据源"),
        "uploaded_df": rule_config.get("uploaded_df"),
        "start_date": rule_config.get("start_date"),
        "end_date": rule_config.get("end_date"),
        "ticker_list": list(rule_config.get("ticker_list", [])),
        "primary_model_name": rule_config.get("primary_model_name", ""),
        "primary_strategy_mode": rule_config.get("primary_strategy_mode", "long_short"),
        "primary_strategy_label": rule_config.get("primary_strategy_label", "Long/Short"),
        "trade_cost_rate": float(rule_config.get("trade_cost_rate", 0)),
        "slippage_rate": float(rule_config.get("slippage_rate", 0)),
        "robustness_window_count": int(rule_config.get("robustness_window_count", 3)),
        "validation_mode": rule_config.get("validation_mode", "固定滚动窗口"),
        "feature_columns": list(rule_config.get("feature_columns", [])),
        "selected_ranking_metric": rule_config.get("selected_ranking_metric", "成本后超额收益"),
        "ranking_sort_ascending": bool(rule_config.get("ranking_sort_ascending", False)),
        "current_rule_config": build_candidate_rule_config(
            rule_config.get("current_rule_config", rule_config.get("rule_config", {}))
        ),
    }


def run_candidate_rule_calibration_service(rule_config=None):
    request = _build_rule_research_request(rule_config)
    calibration_prepared = build_candidate_rule_calibration(
        request["summary_df"],
        request["ranking_full_df"],
        request["data_source"],
        request["uploaded_df"],
        request["start_date"],
        request["end_date"],
        current_rule_config=request["current_rule_config"],
    )
    semantic_summary = build_research_semantic_summary(
        calibration_metrics=calibration_prepared.get("metrics", {}),
        calibration_interpretation=calibration_prepared.get("interpretation", {}),
    )
    pipeline_result = {
        "ok": not calibration_prepared.get("summary_display_df", pd.DataFrame()).empty,
        "status": "ok"
        if not calibration_prepared.get("summary_display_df", pd.DataFrame()).empty
        else "empty",
        "error_message": ""
        if not calibration_prepared.get("summary_display_df", pd.DataFrame()).empty
        else "当前规则校准结果仍有限。",
        "summary": merge_semantic_summary_fields(
            {
                "rule_count": int(calibration_prepared.get("metrics", {}).get("rule_count", 0)),
                "comparable_rule_count": int(
                    calibration_prepared.get("metrics", {}).get("comparable_rule_count", 0)
                ),
                "chart_metric_label": calibration_prepared.get("metrics", {}).get(
                    "chart_metric_label", "10日候选池平均后续收益"
                ),
            },
            semantic_summary,
            preferred_keys=["leading_rule", "leading_rule_text", "risk_note"],
        ),
        "tables": {
            "summary_df": calibration_prepared.get("summary_df", pd.DataFrame()),
            "summary_display_df": calibration_prepared.get(
                "summary_display_df", pd.DataFrame()
            ),
        },
        "chart_data": {
            "chart_df": calibration_prepared.get("chart_df", pd.DataFrame()),
        },
        "interpretation": calibration_prepared.get("interpretation", {}),
        "records": {
            "leading_rule": calibration_prepared.get("metrics", {}).get("leading_rule"),
            "semantic_summary": semantic_summary,
        },
        "calibration_prepared": calibration_prepared,
    }
    return create_service_result_contract(
        "candidate_rule_calibration", request, pipeline_result
    )


def run_candidate_rule_context_service(rule_config=None):
    request = _build_rule_research_request(rule_config)
    context_prepared = build_candidate_rule_context_analysis(
        request["data_source"],
        request["uploaded_df"],
        request["ticker_list"],
        request["start_date"],
        request["end_date"],
        request["primary_model_name"],
        request["primary_strategy_mode"],
        request["primary_strategy_label"],
        request["trade_cost_rate"],
        request["slippage_rate"],
        request["robustness_window_count"],
        request["validation_mode"],
        request["feature_columns"],
        request["selected_ranking_metric"],
        request["ranking_sort_ascending"],
        current_rule_config=request["current_rule_config"],
    )
    semantic_summary = build_research_semantic_summary(
        context_metrics={
            "leading_context": context_prepared.get("metrics", {}).get("leading_context")
        },
        context_interpretation=context_prepared.get("interpretation", {}),
        calibration_metrics={
            "leading_rule": context_prepared.get("metrics", {}).get("leading_rule")
        },
    )
    pipeline_result = {
        "ok": not context_prepared.get("summary_display_df", pd.DataFrame()).empty,
        "status": "ok"
        if not context_prepared.get("summary_display_df", pd.DataFrame()).empty
        else "empty",
        "error_message": ""
        if not context_prepared.get("summary_display_df", pd.DataFrame()).empty
        else "当前规则适用场景结果仍有限。",
        "summary": merge_semantic_summary_fields(
            {
                "rule_count": int(context_prepared.get("metrics", {}).get("rule_count", 0)),
                "context_count": int(context_prepared.get("metrics", {}).get("context_count", 0)),
                "leading_context": context_prepared.get("metrics", {}).get("leading_context"),
                "chart_metric_label": context_prepared.get("metrics", {}).get(
                    "chart_metric_label", "候选 vs 暂缓平均后验差值"
                ),
            },
            semantic_summary,
            preferred_keys=[
                "leading_rule",
                "context_label",
                "context_text",
                "risk_note",
            ],
        ),
        "tables": {
            "summary_df": context_prepared.get("summary_df", pd.DataFrame()),
            "summary_display_df": context_prepared.get(
                "summary_display_df", pd.DataFrame()
            ),
        },
        "chart_data": {
            "chart_df": context_prepared.get("chart_df", pd.DataFrame()),
        },
        "interpretation": context_prepared.get("interpretation", {}),
        "records": {
            "leading_rule": context_prepared.get("metrics", {}).get("leading_rule"),
            "leading_context": context_prepared.get("metrics", {}).get("leading_context"),
            "semantic_summary": semantic_summary,
        },
        "context_prepared": context_prepared,
    }
    return create_service_result_contract("candidate_rule_context", request, pipeline_result)


def run_posterior_validation_service(validation_config=None):
    request = build_posterior_validation_request(validation_config or {})
    pipeline_result = run_posterior_validation(request)
    return create_service_result_contract(
        "posterior_validation", request, pipeline_result
    )


def run_replay_workflow_service(replay_config=None):
    request = build_replay_workflow_request(replay_config or {})
    pipeline_result = run_replay_workflow(request)
    return create_service_result_contract("replay_workflow", request, pipeline_result)


def run_snapshot_review_service(review_config=None):
    request = build_snapshot_review_request(review_config or {})
    pipeline_result = run_snapshot_review(request)
    return create_service_result_contract("snapshot_review", request, pipeline_result)


def run_manual_decision_review_service(review_config=None):
    request = build_manual_decision_review_request(review_config or {})
    pipeline_result = run_manual_decision_review(request)
    return create_service_result_contract(
        "manual_decision_review", request, pipeline_result
    )


def run_market_snapshot_service(snapshot_config=None):
    request = dict(snapshot_config or {})
    snapshot_compute_start = time.perf_counter()
    market_prepared = build_market_monitor_snapshot(
        request.get("data_source", "主数据源"),
        request.get("uploaded_df"),
        request.get("ticker_list", []),
        candidate_df=request.get("candidate_df", pd.DataFrame()),
        candidate_summary=request.get("candidate_summary", {}),
        review_summary_df=request.get("review_summary_df", pd.DataFrame()),
        retention_summary_df=request.get("retention_summary_df", pd.DataFrame()),
        max_watchlist_size=request.get("max_watchlist_size", 8),
        monitoring_data_source=request.get("monitoring_data_source"),
        refresh_interval_seconds=request.get("refresh_interval_seconds", 0),
        refresh_token=request.get("refresh_token"),
        previous_monitor_state=request.get("previous_monitor_state", {}),
        previous_alert_log=request.get("previous_alert_log", []),
        leading_rule=request.get("leading_rule"),
        context_label=request.get("context_label"),
    )
    watchlist_df = market_prepared.get("watchlist_snapshot_df", pd.DataFrame())
    priority_df = market_prepared.get("priority_snapshot_df", pd.DataFrame())
    valid_quote_count = int(market_prepared.get("metrics", {}).get("valid_quote_count", 0))
    monitoring_semantic_summary = dict(
        market_prepared.get("records", {}).get("semantic_summary", {})
    )
    if not monitoring_semantic_summary:
        monitoring_semantic_summary = build_monitoring_semantic_summary(
            market_prepared.get("metrics", {}),
            market_prepared.get("interpretation", {}),
            leading_rule=request.get("leading_rule"),
            context_label=request.get("context_label"),
        )

    pipeline_result = {
        "ok": bool(valid_quote_count > 0),
        "status": "ok" if valid_quote_count > 0 else "empty",
        "error_message": ""
        if valid_quote_count > 0
        else "当前市场快照结果仍有限。",
        "summary": merge_semantic_summary_fields(
            {
                "watchlist_count": int(market_prepared.get("metrics", {}).get("watchlist_count", 0)),
                "valid_quote_count": valid_quote_count,
                "candidate_count": int(market_prepared.get("metrics", {}).get("candidate_count", 0)),
                "watch_count": int(market_prepared.get("metrics", {}).get("watch_count", 0)),
                "review_ready_count": int(market_prepared.get("metrics", {}).get("review_ready_count", 0)),
                "review_cautious_count": int(
                    market_prepared.get("metrics", {}).get("review_cautious_count", 0)
                ),
                "review_defer_count": int(market_prepared.get("metrics", {}).get("review_defer_count", 0)),
                "priority_ticker": market_prepared.get("metrics", {}).get("priority_ticker", ""),
                "priority_change_pct": market_prepared.get("metrics", {}).get(
                    "priority_change_pct", pd.NA
                ),
                "priority_candidate_tier": market_prepared.get("metrics", {}).get(
                    "priority_candidate_tier", "当前无"
                ),
                "priority_review_status": market_prepared.get("metrics", {}).get(
                    "priority_review_status", "当前无"
                ),
                "priority_last_price": market_prepared.get("metrics", {}).get(
                    "priority_last_price", pd.NA
                ),
                "priority_reason_summary": market_prepared.get("metrics", {}).get(
                    "priority_reason_summary", "当前优先原因仍有限。"
                ),
                "priority_risk_summary": market_prepared.get("metrics", {}).get(
                    "priority_risk_summary", "当前风险提示仍有限。"
                ),
                "last_update_text": market_prepared.get("metrics", {}).get(
                    "last_update_text", "当前无更新"
                ),
                "source_label": market_prepared.get("metrics", {}).get(
                    "source_label", "当前无可用数据源"
                ),
                "primary_combo_name": market_prepared.get("metrics", {}).get(
                    "primary_combo_name"
                ),
                "primary_combo_status": market_prepared.get("metrics", {}).get(
                    "primary_combo_status", "当前暂无主线"
                ),
                "requested_source_mode": market_prepared.get("metrics", {}).get(
                    "requested_source_mode"
                ),
                "requested_source_label": market_prepared.get("metrics", {}).get(
                    "requested_source_label", "当前无"
                ),
                "requested_source_role_label": market_prepared.get("metrics", {}).get(
                    "requested_source_role_label", "当前无"
                ),
                "requested_source_detail_text": market_prepared.get("metrics", {}).get(
                    "requested_source_detail_text", "当前无"
                ),
                "active_source_mode": market_prepared.get("metrics", {}).get(
                    "active_source_mode"
                ),
                "active_source_label": market_prepared.get("metrics", {}).get(
                    "active_source_label", "当前无可用数据源"
                ),
                "active_source_role_label": market_prepared.get("metrics", {}).get(
                    "active_source_role_label", "当前无"
                ),
                "active_source_detail_text": market_prepared.get("metrics", {}).get(
                    "active_source_detail_text", "当前无"
                ),
                "provider_status": market_prepared.get("metrics", {}).get(
                    "provider_status", "empty"
                ),
                "provider_issue_label": market_prepared.get("metrics", {}).get(
                    "provider_issue_label", "当前无 provider 读数"
                ),
                "source_quality_status": market_prepared.get("metrics", {}).get(
                    "source_quality_status", "empty"
                ),
                "source_quality_label": market_prepared.get("metrics", {}).get(
                    "source_quality_label", "当前无可用快照"
                ),
                "fallback_state_label": market_prepared.get("metrics", {}).get(
                    "fallback_state_label", "当前无回退"
                ),
                "fallback_summary_text": market_prepared.get("metrics", {}).get(
                    "fallback_summary_text", "当前无回退"
                ),
                "source_semantics_text": market_prepared.get("metrics", {}).get(
                    "source_semantics_text", "当前监控源语义仍有限。"
                ),
                "primary_provider_label": market_prepared.get("metrics", {}).get(
                    "primary_provider_label", "当前无"
                ),
                "secondary_provider_label": market_prepared.get("metrics", {}).get(
                    "secondary_provider_label", "当前无"
                ),
                "provider_chain_text": market_prepared.get("metrics", {}).get(
                    "provider_chain_text", "当前无 provider 链路"
                ),
                "provider_switch_count": int(
                    market_prepared.get("metrics", {}).get("provider_switch_count", 0)
                ),
                "recent_provider_event": market_prepared.get("metrics", {}).get(
                    "recent_provider_event", "当前无 provider 事件"
                ),
                "cache_age_text": market_prepared.get("metrics", {}).get(
                    "cache_age_text", "当前无缓存年龄"
                ),
                "freshness_status": market_prepared.get("metrics", {}).get(
                    "freshness_status", "static"
                ),
                "freshness_label": market_prepared.get("metrics", {}).get(
                    "freshness_label", "静态快照"
                ),
                "fallback_active": bool(
                    market_prepared.get("metrics", {}).get("fallback_active", False)
                ),
                "fallback_reason": market_prepared.get("metrics", {}).get(
                    "fallback_reason", ""
                ),
                "fetched_at_text": market_prepared.get("metrics", {}).get(
                    "fetched_at_text", "当前无更新"
                ),
                "refresh_interval_seconds": int(
                    market_prepared.get("metrics", {}).get("refresh_interval_seconds", 0)
                ),
                "alert_count": int(market_prepared.get("metrics", {}).get("alert_count", 0)),
                "new_alert_count": int(
                    market_prepared.get("metrics", {}).get("new_alert_count", 0)
                ),
                "high_priority_alert_count": int(
                    market_prepared.get("metrics", {}).get("high_priority_alert_count", 0)
                ),
                "warning_alert_count": int(
                    market_prepared.get("metrics", {}).get("warning_alert_count", 0)
                ),
                "attention_alert_count": int(
                    market_prepared.get("metrics", {}).get("attention_alert_count", 0)
                ),
                "info_alert_count": int(
                    market_prepared.get("metrics", {}).get("info_alert_count", 0)
                ),
                "data_quality_alert_count": int(
                    market_prepared.get("metrics", {}).get("data_quality_alert_count", 0)
                ),
                "suppressed_alert_count": int(
                    market_prepared.get("metrics", {}).get("suppressed_alert_count", 0)
                ),
                "latest_alert_title": market_prepared.get("metrics", {}).get(
                    "latest_alert_title", "当前无提醒"
                ),
                "latest_alert_level": market_prepared.get("metrics", {}).get(
                    "latest_alert_level", "当前无"
                ),
                "latest_alert_group": market_prepared.get("metrics", {}).get(
                    "latest_alert_group", "当前无"
                ),
                "notification_center_status": market_prepared.get("metrics", {}).get(
                    "notification_center_status", "当前平稳"
                ),
            },
            monitoring_semantic_summary,
            preferred_keys=[
                "priority_reason",
                "priority_summary",
                "risk_note",
                "notification_summary",
                "freshness_summary",
                "leading_rule",
                "context_label",
                "monitoring_boundary_text",
            ],
        ),
        "tables": {
            "watchlist_snapshot_df": watchlist_df,
            "watchlist_display_df": market_prepared.get("watchlist_display_df", pd.DataFrame()),
            "priority_snapshot_df": priority_df,
            "priority_display_df": market_prepared.get("priority_display_df", pd.DataFrame()),
            "source_resilience_display_df": market_prepared.get(
                "source_resilience_display_df", pd.DataFrame()
            ),
            "source_event_log_display_df": market_prepared.get(
                "source_event_log_display_df", pd.DataFrame()
            ),
            "provider_attempts_display_df": market_prepared.get(
                "provider_attempts_display_df", pd.DataFrame()
            ),
            "monitor_group_summary_df": market_prepared.get(
                "monitor_group_summary_df", pd.DataFrame()
            ),
            "monitor_group_display_df": market_prepared.get(
                "monitor_group_display_df", pd.DataFrame()
            ),
            "alert_group_display_df": market_prepared.get(
                "alert_group_display_df", pd.DataFrame()
            ),
            "notification_center_display_df": market_prepared.get(
                "notification_center_display_df", pd.DataFrame()
            ),
            "review_focus_display_df": market_prepared.get(
                "review_focus_display_df", pd.DataFrame()
            ),
            "current_alerts_display_df": market_prepared.get(
                "current_alerts_display_df", pd.DataFrame()
            ),
            "recent_alert_log_display_df": market_prepared.get(
                "recent_alert_log_display_df", pd.DataFrame()
            ),
        },
        "chart_data": {
            "watchlist_chart_df": market_prepared.get("chart_df", pd.DataFrame()),
        },
        "interpretation": market_prepared.get("interpretation", {}),
        "records": market_prepared.get("records", {}),
        "performance": {
            "monitoring_snapshot_seconds": round(
                time.perf_counter() - snapshot_compute_start, 3
            )
        },
        "market_prepared": market_prepared,
    }
    return create_service_result_contract("market_snapshot", request, pipeline_result)
