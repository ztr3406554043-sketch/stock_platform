from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any

import pandas as pd

from analysis_utils import CANDIDATE_RULE_PRESETS
from features import (
    FEATURE_GROUPS,
    get_feature_columns_for_groups,
    normalize_feature_group_selection,
)
from market_data import (
    build_workflow_data_source_summary,
    get_market_monitoring_catalog,
    get_research_data_source_catalog,
    load_market_dataset,
)
from model import MODEL_NAMES
from service_facade import (
    run_candidate_pipeline_service,
    run_candidate_rule_calibration_service,
    run_candidate_rule_context_service,
    run_market_snapshot_service,
    run_manual_decision_review_service,
    run_multi_stock_research_service,
    run_posterior_validation_service,
    run_replay_workflow_service,
    run_single_stock_research_service,
    run_snapshot_review_service,
    run_workspace_research_service,
)

__all__ = [
    "API_ROUTE_SPECS",
    "create_api_app",
    "get_frontend_options",
    "get_api_workflow_specs",
    "run_market_snapshot_api",
    "run_saved_snapshot_review_api",
    "run_candidate_pipeline_api",
    "run_candidate_rule_calibration_api",
    "run_candidate_rule_context_api",
    "run_manual_decision_review_api",
    "run_multi_stock_research_api",
    "run_posterior_validation_api",
    "run_replay_workflow_api",
    "run_saved_manual_decision_review_api",
    "run_single_stock_research_api",
    "run_snapshot_review_api",
    "run_workspace_research_api",
]


@dataclass
class ApiResponseContract:
    ok: bool = True
    status: str = "ok"
    error_message: str = ""
    endpoint: str = ""
    service_name: str = ""
    state: dict = field(default_factory=dict)
    payload_meta: dict = field(default_factory=dict)
    request: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    chart_data: dict = field(default_factory=dict)
    interpretation: dict = field(default_factory=dict)
    records: dict = field(default_factory=dict)


API_ROUTE_SPECS = [
    {
        "method": "GET",
        "path": "/api/health",
        "name": "health",
        "description": "检查轻量后端 facade 是否可用。",
    },
    {
        "method": "GET",
        "path": "/api/workflows",
        "name": "workflow_specs",
        "description": "查看当前已暴露的研究工作流接口。",
    },
    {
        "method": "GET",
        "path": "/api/frontend/options",
        "name": "frontend_options",
        "description": "查看前端表单常用选项与默认配置。",
    },
    {
        "method": "POST",
        "path": "/api/market/snapshot",
        "name": "market_snapshot",
        "description": "读取当前 watchlist、优先关注股票与近实时市场快照，用于监控准备。",
    },
    {
        "method": "POST",
        "path": "/api/research/workspace",
        "name": "workspace_research",
        "description": "运行当前工作区级研究主流程。",
    },
    {
        "method": "POST",
        "path": "/api/research/single-stock",
        "name": "single_stock_research",
        "description": "运行单股票研究核心流程。",
    },
    {
        "method": "POST",
        "path": "/api/research/multi-stock",
        "name": "multi_stock_research",
        "description": "运行多股票横截面与排序研究。",
    },
    {
        "method": "POST",
        "path": "/api/research/candidate-pipeline",
        "name": "candidate_pipeline",
        "description": "运行候选池、历史、变动与人工复核门流程。",
    },
    {
        "method": "POST",
        "path": "/api/research/posterior-validation",
        "name": "posterior_validation",
        "description": "运行候选后验验证流程。",
    },
    {
        "method": "POST",
        "path": "/api/research/rule-calibration",
        "name": "rule_calibration",
        "description": "运行候选规则校准比较流程。",
    },
    {
        "method": "POST",
        "path": "/api/research/rule-context",
        "name": "rule_context",
        "description": "运行规则适用场景比较流程。",
    },
    {
        "method": "POST",
        "path": "/api/research/replay",
        "name": "replay_workflow",
        "description": "运行滚动研究回放与回放评分流程。",
    },
    {
        "method": "GET",
        "path": "/api/research/snapshots",
        "name": "saved_snapshot_review",
        "description": "读取本地已保存的研究快照并返回快照回看结果。",
    },
    {
        "method": "POST",
        "path": "/api/research/snapshot-review",
        "name": "snapshot_review",
        "description": "运行快照历史与差异回看流程。",
    },
    {
        "method": "POST",
        "path": "/api/research/manual-decision-review",
        "name": "manual_decision_review",
        "description": "运行人工决策日志回看与人机对照流程。",
    },
    {
        "method": "GET",
        "path": "/api/research/manual-decisions",
        "name": "saved_manual_decision_review",
        "description": "读取本地已保存的人工决策日志并返回人工回看结果。",
    },
]


def _coerce_dataframe_input(value: Any):
    if value is None:
        return None
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, dict) and isinstance(value.get("rows"), list):
        return pd.DataFrame(value.get("rows", []))
    if isinstance(value, list):
        return pd.DataFrame(value)
    return value


def _normalize_ticker_list(value: Any):
    if value is None:
        return []
    if isinstance(value, str):
        raw_tokens = value.replace("，", ",").replace("\n", ",").split(",")
        return [token.strip().upper() for token in raw_tokens if token.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(token).strip().upper() for token in value if str(token).strip()]
    return [str(value).strip().upper()] if str(value).strip() else []


def _apply_common_research_defaults(payload: dict):
    normalized_payload = dict(payload or {})
    ticker_list = _normalize_ticker_list(normalized_payload.get("ticker_list"))
    if not ticker_list:
        ticker_list = _normalize_ticker_list(normalized_payload.get("ticker"))
    if ticker_list:
        normalized_payload["ticker_list"] = ticker_list
        normalized_payload.setdefault("ticker", ticker_list[0])
    else:
        normalized_payload["ticker_list"] = []
        normalized_payload.setdefault("ticker", "")

    selected_feature_groups = normalize_feature_group_selection(
        normalized_payload.get("selected_feature_groups") or FEATURE_GROUPS.keys()
    )
    feature_columns = normalized_payload.get("feature_columns") or get_feature_columns_for_groups(
        selected_feature_groups
    )
    normalized_payload["selected_feature_groups"] = selected_feature_groups
    normalized_payload["selected_feature_columns"] = list(
        normalized_payload.get("selected_feature_columns") or feature_columns
    )
    normalized_payload["feature_columns"] = list(feature_columns)
    normalized_payload.setdefault("data_source", "主数据源")
    normalized_payload.setdefault("primary_model_name", MODEL_NAMES[0])
    normalized_payload.setdefault("primary_strategy_label", "Long/Short")
    normalized_payload.setdefault("primary_strategy_mode", "long_short")
    return normalized_payload


def _apply_dataframe_aliases(payload: dict, alias_map: dict):
    normalized_payload = dict(payload or {})
    for target_key, candidate_keys in dict(alias_map or {}).items():
        for candidate_key in candidate_keys:
            if candidate_key not in normalized_payload:
                continue
            frame_value = _coerce_dataframe_input(normalized_payload.get(candidate_key))
            if frame_value is not None:
                normalized_payload[target_key] = frame_value
                break
    return normalized_payload


def _build_backend_response(endpoint_name: str, service_result: dict):
    response_build_start = time.perf_counter()
    service_result = dict(service_result or {})
    response = asdict(
        ApiResponseContract(
            ok=bool(service_result.get("ok", False)),
            status=str(service_result.get("status", "unknown")),
            error_message=str(service_result.get("error_message", "") or ""),
            endpoint=str(endpoint_name),
            service_name=str(service_result.get("service_name", endpoint_name)),
            state=dict(service_result.get("state", {})),
            payload_meta=dict(service_result.get("payload_meta", {})),
            request=dict(service_result.get("request", {})),
            summary=dict(service_result.get("summary", {})),
            tables=dict(service_result.get("tables", {})),
            chart_data=dict(service_result.get("chart_data", {})),
            interpretation=dict(service_result.get("interpretation", {})),
            records=dict(service_result.get("records", {})),
        )
    )
    response_build_seconds = round(time.perf_counter() - response_build_start, 4)
    response.setdefault("state", {})
    response["state"]["api_response_seconds"] = response_build_seconds
    response.setdefault("payload_meta", {})
    response["payload_meta"]["api_response_seconds"] = response_build_seconds
    return response


def get_api_workflow_specs():
    return {
        "ok": True,
        "status": "ok",
        "error_message": "",
        "workflows": list(API_ROUTE_SPECS),
    }


def _get_builtin_sample_overview():
    research_source_catalog = get_research_data_source_catalog()
    starter_tickers = list(
        research_source_catalog.get(
            "starter_tickers",
            ["600519", "000001", "601318", "600036", "002594"],
        )
    )
    default_result = {
        "sample_tickers": starter_tickers,
        "primary_ticker": starter_tickers[0] if starter_tickers else "600519",
        "ticker_pool": starter_tickers[: min(3, len(starter_tickers))] or ["600519", "000001", "601318"],
        "start_date": "2024-01-02",
        "end_date": "2025-06-30",
    }

    sample_df, _ = load_market_dataset("内置样例数据", None)
    if sample_df.empty:
        return default_result

    sample_tickers = sorted(sample_df["Ticker"].dropna().astype(str).unique().tolist())
    start_date = sample_df["Date"].min()
    end_date = sample_df["Date"].max()
    preferred_pool = starter_tickers or ["600519", "000001", "601318", "600036", "002594"]
    ticker_pool = [ticker for ticker in preferred_pool if ticker in sample_tickers]
    if not ticker_pool:
        ticker_pool = sample_tickers[: min(3, len(sample_tickers))]

    return {
        "sample_tickers": sample_tickers,
        "primary_ticker": ticker_pool[0] if ticker_pool else default_result["primary_ticker"],
        "ticker_pool": ticker_pool,
        "start_date": str(start_date.date()) if not pd.isna(start_date) else default_result["start_date"],
        "end_date": str(end_date.date()) if not pd.isna(end_date) else default_result["end_date"],
    }


def get_frontend_options():
    default_feature_groups = list(FEATURE_GROUPS.keys())
    sample_overview = _get_builtin_sample_overview()
    monitoring_catalog = get_market_monitoring_catalog()
    research_source_catalog = get_research_data_source_catalog()
    default_source_value = research_source_catalog.get("default_source", "主数据源")
    default_source_summary = build_workflow_data_source_summary(default_source_value, None)
    starter_tickers = list(
        research_source_catalog.get("starter_tickers", sample_overview["ticker_pool"])
    )
    primary_ticker = research_source_catalog.get(
        "primary_ticker",
        starter_tickers[0] if starter_tickers else sample_overview["primary_ticker"],
    )
    return {
        "ok": True,
        "status": "ok",
        "error_message": "",
        "defaults": {
            "data_source": default_source_value,
            "primary_ticker": primary_ticker,
            "ticker_pool": starter_tickers,
            "start_date": sample_overview["start_date"],
            "end_date": sample_overview["end_date"],
            "primary_model_name": MODEL_NAMES[0],
            "primary_strategy_label": "Long/Short",
            "primary_strategy_mode": "long_short",
            "selected_feature_groups": default_feature_groups,
            "feature_columns": get_feature_columns_for_groups(default_feature_groups),
            "candidate_rule_preset": "中性",
            "ranking_metric": "成本后超额收益",
            "ranking_top_n": "全部",
        },
        "options": {
            "models": list(MODEL_NAMES),
            "strategies": [
                {"label": "Long/Short", "mode": "long_short"},
                {"label": "Long Only", "mode": "long_flat"},
            ],
            "feature_groups": list(FEATURE_GROUPS.keys()),
            "candidate_rule_presets": list(CANDIDATE_RULE_PRESETS.keys()),
            "sample_tickers": sample_overview["sample_tickers"],
            "starter_tickers": starter_tickers,
            "data_sources": research_source_catalog.get("sources", []),
            "ranking_metrics": [
                "成本后超额收益",
                "胜率",
                "最大回撤",
                "正超额窗口数",
            ],
            "data_source_roles": {
                "default_source": default_source_value,
                "default_mode_label": default_source_summary.get("workflow_mode_label", "运营主线"),
                "default_role_label": default_source_summary.get("workflow_role_label", "主数据源"),
                "default_summary_text": default_source_summary.get("summary_text", "当前默认数据源说明仍有限。"),
                "default_historical_text": default_source_summary.get("historical_text", "当前历史输入说明仍有限。"),
            },
            "monitoring": {
                "supports_market_snapshot": True,
                "snapshot_mode": "near_live_snapshot",
                "default_watchlist_limit": 8,
                "default_source": monitoring_catalog.get("default_source"),
                "default_refresh_interval_seconds": monitoring_catalog.get(
                    "default_refresh_interval_seconds", 0
                ),
                "sources": monitoring_catalog.get("sources", []),
                "refresh_intervals": monitoring_catalog.get("refresh_intervals", []),
                "live_provider": monitoring_catalog.get("live_provider"),
                "primary_provider_mode": monitoring_catalog.get("primary_provider_mode"),
                "primary_provider_label": monitoring_catalog.get("primary_provider_label"),
                "focus_groups": [
                    "当前候选池",
                    "当前观察池",
                    "当前可人工复核",
                    "当前需谨慎复核",
                ],
                "alert_severity_levels": ["信息", "关注", "警示"],
                "alert_groups": [
                    "候选层变化",
                    "人工复核门变化",
                    "优先股票变化",
                    "风险 / 规则 / 场景变化",
                    "数据质量 / freshness / fallback 变化",
                ],
                "snapshot_fields": [
                    "最新价",
                    "涨跌幅",
                    "最新日期",
                    "候选层级",
                    "人工复核门",
                    "复核理由",
                    "主要风险",
                ],
                "trigger_types": [
                    "进入/离开候选池",
                    "观察池 ↔ 候选池变化",
                    "人工复核门转强/转弱",
                    "优先关注股票变化",
                    "价格波动超过阈值",
                    "数据时效/回退提醒",
                ],
                "alert_thresholds": {
                    "priority_move_pct": 0.03,
                    "watchlist_move_pct": 0.05,
                },
                "webhook_payload_fields": [
                    "alert_id",
                    "dedupe_key",
                    "alert_type",
                    "severity",
                    "timestamp",
                    "symbol_list",
                    "summary_text",
                    "context",
                    "source_status",
                ],
                "provider_readiness": monitoring_catalog.get("provider_readiness", []),
                "future_provider_status": "已接入 qt.gtimg 近实时监控主线：会优先尝试 qt.gtimg，必要时先回退最近成功缓存，再回退上传数据或本地样例快照。",
            },
        },
    }


def run_market_snapshot_api(payload=None):
    normalized_payload = _apply_common_research_defaults(
        _apply_dataframe_aliases(
            payload,
            {
                "uploaded_df": ["uploaded_df", "uploaded_rows", "uploaded_table"],
                "candidate_df": ["candidate_df", "candidate_rows", "candidate_table"],
                "review_summary_df": ["review_summary_df", "review_rows", "review_table"],
                "retention_summary_df": [
                    "retention_summary_df",
                    "retention_rows",
                    "retention_table",
                ],
            },
        )
    )
    service_result = run_market_snapshot_service(normalized_payload)
    return _build_backend_response("market_snapshot", service_result)


def run_workspace_research_api(payload=None):
    normalized_payload = _apply_common_research_defaults(_apply_dataframe_aliases(
        payload,
        {
            "uploaded_df": ["uploaded_df", "uploaded_rows", "uploaded_table"],
        },
    ))
    service_result = run_workspace_research_service(normalized_payload)
    return _build_backend_response("workspace_research", service_result)


def run_single_stock_research_api(payload=None):
    normalized_payload = _apply_common_research_defaults(_apply_dataframe_aliases(
        payload,
        {
            "uploaded_df": ["uploaded_df", "uploaded_rows", "uploaded_table"],
        },
    ))
    service_result = run_single_stock_research_service(normalized_payload)
    return _build_backend_response("single_stock_research", service_result)


def run_multi_stock_research_api(payload=None):
    normalized_payload = _apply_common_research_defaults(_apply_dataframe_aliases(
        payload,
        {
            "uploaded_df": ["uploaded_df", "uploaded_rows", "uploaded_table"],
            "summary_df": ["summary_df", "summary_rows", "summary_table"],
        },
    ))
    service_result = run_multi_stock_research_service(normalized_payload)
    return _build_backend_response("multi_stock_research", service_result)


def run_candidate_pipeline_api(payload=None):
    normalized_payload = _apply_dataframe_aliases(
        payload,
        {
            "summary_df": ["summary_df", "summary_rows", "summary_table"],
            "ranking_full_df": [
                "ranking_full_df",
                "ranking_rows",
                "ranking_table",
            ],
        },
    )
    service_result = run_candidate_pipeline_service(normalized_payload)
    return _build_backend_response("candidate_pipeline", service_result)


def run_candidate_rule_calibration_api(payload=None):
    normalized_payload = _apply_common_research_defaults(
        _apply_dataframe_aliases(
            payload,
            {
                "summary_df": ["summary_df", "summary_rows", "summary_table"],
                "ranking_full_df": ["ranking_full_df", "ranking_rows", "ranking_table"],
                "uploaded_df": ["uploaded_df", "uploaded_rows", "uploaded_table"],
            },
        )
    )
    service_result = run_candidate_rule_calibration_service(normalized_payload)
    return _build_backend_response("rule_calibration", service_result)


def run_candidate_rule_context_api(payload=None):
    normalized_payload = _apply_common_research_defaults(
        _apply_dataframe_aliases(
            payload,
            {
                "summary_df": ["summary_df", "summary_rows", "summary_table"],
                "ranking_full_df": ["ranking_full_df", "ranking_rows", "ranking_table"],
                "uploaded_df": ["uploaded_df", "uploaded_rows", "uploaded_table"],
            },
        )
    )
    service_result = run_candidate_rule_context_service(normalized_payload)
    return _build_backend_response("rule_context", service_result)


def run_posterior_validation_api(payload=None):
    normalized_payload = _apply_dataframe_aliases(
        payload,
        {
            "candidate_df": ["candidate_df", "candidate_rows", "candidate_table"],
            "review_summary_df": [
                "review_summary_df",
                "review_rows",
                "review_table",
            ],
            "uploaded_df": ["uploaded_df", "uploaded_rows", "uploaded_table"],
        },
    )
    service_result = run_posterior_validation_service(normalized_payload)
    return _build_backend_response("posterior_validation", service_result)


def run_replay_workflow_api(payload=None):
    normalized_payload = _apply_common_research_defaults(_apply_dataframe_aliases(
        payload,
        {
            "uploaded_df": ["uploaded_df", "uploaded_rows", "uploaded_table"],
        },
    ))
    service_result = run_replay_workflow_service(normalized_payload)
    return _build_backend_response("replay_workflow", service_result)


def run_saved_snapshot_review_api(limit: int = 20):
    from research_utils import load_research_snapshot_records

    snapshot_records = load_research_snapshot_records()[: max(1, int(limit))]
    service_result = run_snapshot_review_service({"snapshot_records": snapshot_records})
    response = _build_backend_response("saved_snapshot_review", service_result)
    raw_result = dict(service_result.get("raw_result", {}))
    history_metrics = (
        raw_result.get("history_prepared", {}).get("metrics", {})
        if isinstance(raw_result.get("history_prepared"), dict)
        else {}
    )
    response["summary"].update(
        {
            "recurring_candidate_count": int(
                history_metrics.get("recurring_candidate_count", 0)
            ),
            "current_recurring_count": int(
                history_metrics.get("current_recurring_count", 0)
            ),
            "rule_shift_count": int(history_metrics.get("rule_shift_count", 0)),
            "context_shift_count": int(history_metrics.get("context_shift_count", 0)),
        }
    )
    return response


def run_snapshot_review_api(payload=None):
    service_result = run_snapshot_review_service(dict(payload or {}))
    return _build_backend_response("snapshot_review", service_result)


def run_manual_decision_review_api(payload=None):
    normalized_payload = _apply_dataframe_aliases(
        payload,
        {
            "uploaded_df": ["uploaded_df", "uploaded_rows", "uploaded_table"],
        },
    )
    service_result = run_manual_decision_review_service(normalized_payload)
    return _build_backend_response("manual_decision_review", service_result)


def run_saved_manual_decision_review_api(limit: int = 100):
    from research_utils import load_manual_decision_log_records

    log_records = load_manual_decision_log_records()[: max(1, int(limit))]
    service_result = run_manual_decision_review_service({"log_records": log_records})
    return _build_backend_response("saved_manual_decision_review", service_result)


def create_api_app():
    try:
        from fastapi import Body, FastAPI
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:
        raise ImportError(
            "FastAPI 未安装。若要启动轻量 API facade，请先安装 fastapi 和 uvicorn。"
        ) from exc

    api_app = FastAPI(
        title="Stock Platform Research API",
        version="0.1.0",
        description="当前量化研究核心的轻量后端 facade，用于未来自定义前端接入验证。",
    )
    api_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api_app.get("/api/health")
    def api_health():
        return {
            "ok": True,
            "status": "ok",
            "error_message": "",
            "message": "research backend facade ready",
        }

    @api_app.get("/api/workflows")
    def api_workflow_specs():
        return get_api_workflow_specs()

    @api_app.get("/api/frontend/options")
    def api_frontend_options():
        return get_frontend_options()

    @api_app.post("/api/market/snapshot")
    def api_market_snapshot(payload: dict = Body(default_factory=dict)):
        return run_market_snapshot_api(payload)

    @api_app.post("/api/research/workspace")
    def api_workspace_research(payload: dict = Body(default_factory=dict)):
        return run_workspace_research_api(payload)

    @api_app.post("/api/research/single-stock")
    def api_single_stock_research(payload: dict = Body(default_factory=dict)):
        return run_single_stock_research_api(payload)

    @api_app.post("/api/research/multi-stock")
    def api_multi_stock_research(payload: dict = Body(default_factory=dict)):
        return run_multi_stock_research_api(payload)

    @api_app.post("/api/research/candidate-pipeline")
    def api_candidate_pipeline(payload: dict = Body(default_factory=dict)):
        return run_candidate_pipeline_api(payload)

    @api_app.post("/api/research/posterior-validation")
    def api_posterior_validation(payload: dict = Body(default_factory=dict)):
        return run_posterior_validation_api(payload)

    @api_app.post("/api/research/rule-calibration")
    def api_rule_calibration(payload: dict = Body(default_factory=dict)):
        return run_candidate_rule_calibration_api(payload)

    @api_app.post("/api/research/rule-context")
    def api_rule_context(payload: dict = Body(default_factory=dict)):
        return run_candidate_rule_context_api(payload)

    @api_app.post("/api/research/replay")
    def api_replay_workflow(payload: dict = Body(default_factory=dict)):
        return run_replay_workflow_api(payload)

    @api_app.get("/api/research/snapshots")
    def api_saved_snapshot_review(limit: int = 20):
        return run_saved_snapshot_review_api(limit)

    @api_app.post("/api/research/snapshot-review")
    def api_snapshot_review(payload: dict = Body(default_factory=dict)):
        return run_snapshot_review_api(payload)

    @api_app.post("/api/research/manual-decision-review")
    def api_manual_decision_review(payload: dict = Body(default_factory=dict)):
        return run_manual_decision_review_api(payload)

    @api_app.get("/api/research/manual-decisions")
    def api_saved_manual_decision_review(limit: int = 100):
        return run_saved_manual_decision_review_api(limit)

    frontend_poc_dir = Path(__file__).resolve().parent / "frontend_poc"
    if frontend_poc_dir.exists():
        # 把 frontend POC 直接挂到根路径，避免本地 IAB 误打开 8000 后只看到 API 空页。
        api_app.mount(
            "/",
            StaticFiles(directory=str(frontend_poc_dir), html=True),
            name="frontend_poc",
        )

    return api_app


if __name__ == "__main__":
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit(
            "uvicorn 未安装。若要本地启动 API，请先安装 fastapi 和 uvicorn。"
        ) from exc

    uvicorn.run("api_backend:create_api_app", factory=True, host="127.0.0.1", port=8000)
