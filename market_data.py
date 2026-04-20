from __future__ import annotations

import time
import urllib.parse
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import pandas as pd


REQUIRED_MARKET_COLUMNS = ["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]
DEFAULT_SAMPLE_DATA_PATH = "sample_data.xlsx"
PRIMARY_WORKFLOW_SOURCE = "real_market_primary"
PRIMARY_WORKFLOW_SOURCE_LABEL = "主数据源（真实市场主线）"
RESILIENT_LIVE_MONITOR_SOURCE = "resilient_live_monitor"
TENCENT_QUOTE_LIVE_SOURCE = "qt_gtimg_live"
LIVE_FALLBACK_CACHE_MAX_AGE_SECONDS = 15 * 60
LIVE_PROVIDER_SOURCE_MODES = [TENCENT_QUOTE_LIVE_SOURCE]
DEFAULT_REAL_MARKET_STARTER_TICKERS = [
    "600519",
    "000001",
    "601318",
    "600036",
    "000333",
    "002594",
    "300750",
    "601899",
]
MARKET_SOURCE_LABELS = {
    PRIMARY_WORKFLOW_SOURCE: PRIMARY_WORKFLOW_SOURCE_LABEL,
    "follow_research": "跟随研究数据源",
    "sample_local": "内置样例快照（演示/兜底）",
    "uploaded": "上传数据快照",
    RESILIENT_LIVE_MONITOR_SOURCE: "自动近实时监控",
    TENCENT_QUOTE_LIVE_SOURCE: "qt.gtimg 近实时",
    "live_cache": "最近成功缓存",
    "future_network_placeholder": "未来实时数据接口（未配置）",
}

# 正式保留的数据源别名。
MARKET_SOURCE_ALIASES = {
    "": PRIMARY_WORKFLOW_SOURCE,
    "主数据源": PRIMARY_WORKFLOW_SOURCE,
    "主数据源（真实市场主线）": PRIMARY_WORKFLOW_SOURCE,
    "真实市场数据": PRIMARY_WORKFLOW_SOURCE,
    "真实市场主线": PRIMARY_WORKFLOW_SOURCE,
    "real_market_primary": PRIMARY_WORKFLOW_SOURCE,
    "follow_research": "follow_research",
    "内置样例数据": "sample_local",
    "sample_local": "sample_local",
    "local_sample": "sample_local",
    "上传文件": "uploaded",
    "uploaded": "uploaded",
    "uploaded_file": "uploaded",
    "自动多源近实时": RESILIENT_LIVE_MONITOR_SOURCE,
    "多源近实时": RESILIENT_LIVE_MONITOR_SOURCE,
    "自动近实时监控": RESILIENT_LIVE_MONITOR_SOURCE,
    "resilient_live_monitor": RESILIENT_LIVE_MONITOR_SOURCE,
    "resilient_live": RESILIENT_LIVE_MONITOR_SOURCE,
    "multi_source_live": RESILIENT_LIVE_MONITOR_SOURCE,
    "near_live_resilient": RESILIENT_LIVE_MONITOR_SOURCE,
    "qt.gtimg 近实时": TENCENT_QUOTE_LIVE_SOURCE,
    "qt_gtimg_live": TENCENT_QUOTE_LIVE_SOURCE,
    "tencent_quote_live": TENCENT_QUOTE_LIVE_SOURCE,
    "tencent_live": TENCENT_QUOTE_LIVE_SOURCE,
    "qq_quote_live": TENCENT_QUOTE_LIVE_SOURCE,
}

# 旧 provider/source id 兼容映射：
# 这些值只用于吸收老 localStorage、旧 API payload 或历史配置，
# 实际运行时都会收口到当前正式主线 qt.gtimg。
LEGACY_MARKET_SOURCE_ALIASES = {
    "akshare_cn_live": TENCENT_QUOTE_LIVE_SOURCE,
    "akshare_live": TENCENT_QUOTE_LIVE_SOURCE,
    "yahoo_finance_live": TENCENT_QUOTE_LIVE_SOURCE,
    "yahoo_finance": TENCENT_QUOTE_LIVE_SOURCE,
    "live_yahoo": TENCENT_QUOTE_LIVE_SOURCE,
    "near_live_yahoo": TENCENT_QUOTE_LIVE_SOURCE,
}
MARKET_SOURCE_ALIASES = {
    **MARKET_SOURCE_ALIASES,
    **LEGACY_MARKET_SOURCE_ALIASES,
}
MARKET_MONITORING_SOURCE_OPTIONS = [
    {"label": "跟随研究数据源", "value": "follow_research"},
    {"label": "自动近实时监控", "value": RESILIENT_LIVE_MONITOR_SOURCE},
    {"label": "qt.gtimg 近实时", "value": TENCENT_QUOTE_LIVE_SOURCE},
    {"label": "内置样例快照（演示/兜底）", "value": "sample_local"},
]
MARKET_MONITORING_REFRESH_OPTIONS = [
    {"label": "手动刷新", "seconds": 0},
    {"label": "每 5 秒", "seconds": 5},
    {"label": "每 10 秒", "seconds": 10},
    {"label": "每 30 秒", "seconds": 30},
]
_LIVE_SNAPSHOT_REQUEST_CACHE: dict[tuple, dict] = {}
_LIVE_SNAPSHOT_SUCCESS_CACHE: dict[tuple, dict] = {}
_LIVE_HISTORY_REQUEST_CACHE: dict[tuple, dict] = {}
_LIVE_HISTORY_SUCCESS_CACHE: dict[tuple, dict] = {}


def normalize_market_symbols(symbols) -> list[str]:
    if symbols is None:
        return []
    if isinstance(symbols, str):
        raw_tokens = symbols.replace("，", ",").replace("\n", ",").split(",")
        return [token.strip().upper().zfill(6) for token in raw_tokens if token.strip()]
    if isinstance(symbols, Iterable):
        normalized = []
        for token in symbols:
            token_text = str(token).strip()
            if token_text:
                normalized.append(token_text.upper().zfill(6))
        return normalized
    token_text = str(symbols).strip()
    return [token_text.upper().zfill(6)] if token_text else []


def normalize_market_data_source(data_source: str | None) -> str:
    source_text = str(data_source or "").strip()
    return MARKET_SOURCE_ALIASES.get(source_text, source_text or PRIMARY_WORKFLOW_SOURCE)


def normalize_monitor_refresh_interval(interval_seconds) -> int:
    try:
        seconds = int(interval_seconds or 0)
    except Exception:
        seconds = 0
    valid_seconds = {option["seconds"] for option in MARKET_MONITORING_REFRESH_OPTIONS}
    return seconds if seconds in valid_seconds else 0


def get_market_monitoring_catalog():
    live_provider_readiness = [
        {
            "mode": PRIMARY_WORKFLOW_SOURCE,
            "label": MARKET_SOURCE_LABELS[PRIMARY_WORKFLOW_SOURCE],
            "configured": True,
            "role": "workflow_primary",
        },
        {
            "mode": RESILIENT_LIVE_MONITOR_SOURCE,
            "label": MARKET_SOURCE_LABELS[RESILIENT_LIVE_MONITOR_SOURCE],
            "configured": True,
            "role": "monitoring_policy",
        },
        {
            "mode": TENCENT_QUOTE_LIVE_SOURCE,
            "label": MARKET_SOURCE_LABELS[TENCENT_QUOTE_LIVE_SOURCE],
            "configured": True,
            "role": "provider",
        },
    ]
    return {
        "sources": list(MARKET_MONITORING_SOURCE_OPTIONS),
        "refresh_intervals": list(MARKET_MONITORING_REFRESH_OPTIONS),
        "default_source": "follow_research",
        "default_refresh_interval_seconds": 0,
        "live_provider": TENCENT_QUOTE_LIVE_SOURCE,
        "workflow_primary_source": PRIMARY_WORKFLOW_SOURCE,
        "workflow_primary_label": MARKET_SOURCE_LABELS[PRIMARY_WORKFLOW_SOURCE],
        "primary_provider_mode": TENCENT_QUOTE_LIVE_SOURCE,
        "primary_provider_label": MARKET_SOURCE_LABELS[TENCENT_QUOTE_LIVE_SOURCE],
        "provider_readiness": live_provider_readiness,
    }


def get_research_data_source_catalog():
    return {
        "default_source": "主数据源",
        "sources": [
            {
                "label": PRIMARY_WORKFLOW_SOURCE_LABEL,
                "value": "主数据源",
                "role": "primary",
                "description": "当前日常研究、股票池、候选与监控的主工作流入口；近实时部分优先使用 qt.gtimg，历史研究输入会明确回退到上传数据或内置样例。",
            },
            {
                "label": "上传数据（自定义研究）",
                "value": "上传文件",
                "role": "uploaded",
                "description": "当你明确提供自定义研究数据时使用，适合专题研究、内部回放和自定义验证。",
            },
            {
                "label": "内置样例（演示 / 兜底）",
                "value": "内置样例数据",
                "role": "sample",
                "description": "仅用于演示、测试或最后兜底，不再作为默认主工作流数据源。",
            },
        ],
        "starter_tickers": list(DEFAULT_REAL_MARKET_STARTER_TICKERS),
        "primary_ticker": DEFAULT_REAL_MARKET_STARTER_TICKERS[0],
    }


def normalize_market_dataframe(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return pd.DataFrame(columns=REQUIRED_MARKET_COLUMNS)

    normalized = frame.copy()
    missing_columns = [
        column_name
        for column_name in REQUIRED_MARKET_COLUMNS
        if column_name not in normalized.columns
    ]
    for column_name in missing_columns:
        normalized[column_name] = pd.NA

    normalized = normalized[REQUIRED_MARKET_COLUMNS].copy()
    normalized["Ticker"] = (
        normalized["Ticker"]
        .astype(str)
        .str.strip()
        .str.replace(".0", "", regex=False)
        .str.zfill(6)
    )
    normalized["Date"] = pd.to_datetime(normalized["Date"], errors="coerce")

    for column_name in ["Open", "High", "Low", "Close", "Volume"]:
        normalized[column_name] = pd.to_numeric(normalized[column_name], errors="coerce")

    normalized = normalized.dropna(subset=["Ticker", "Date", "Close"]).copy()
    if normalized.empty:
        return pd.DataFrame(columns=REQUIRED_MARKET_COLUMNS)

    normalized = normalized.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    return normalized


@lru_cache(maxsize=2)
def _load_local_market_dataframe_cached(file_path_text: str) -> pd.DataFrame:
    file_path = Path(file_path_text)
    if not file_path.exists():
        return pd.DataFrame(columns=REQUIRED_MARKET_COLUMNS)

    try:
        raw = pd.read_excel(file_path, sheet_name="stock_data", header=None)
    except Exception:
        return pd.DataFrame(columns=REQUIRED_MARKET_COLUMNS)

    header_row = 3
    if raw.empty or len(raw) <= header_row + 1:
        return pd.DataFrame(columns=REQUIRED_MARKET_COLUMNS)

    sample_df = raw.iloc[header_row + 1 :].copy()
    sample_df.columns = raw.iloc[header_row].tolist()
    return normalize_market_dataframe(sample_df)


def get_market_source_label(source_mode: str | None) -> str:
    normalized_source = normalize_market_data_source(source_mode)
    return MARKET_SOURCE_LABELS.get(normalized_source, str(source_mode or "当前无可用数据源"))


def _get_market_source_role(source_mode: str | None) -> str:
    normalized_source = normalize_market_data_source(source_mode)
    if normalized_source == PRIMARY_WORKFLOW_SOURCE:
        return "workflow_primary"
    if normalized_source == "follow_research":
        return "selection_policy"
    if normalized_source == RESILIENT_LIVE_MONITOR_SOURCE:
        return "monitoring_policy"
    if normalized_source in LIVE_PROVIDER_SOURCE_MODES:
        return "provider"
    if normalized_source == "live_cache":
        return "cache_fallback"
    if normalized_source == "uploaded":
        return "uploaded_fallback"
    if normalized_source == "sample_local":
        return "sample_fallback"
    return "data_source"


def _get_market_source_role_label(source_mode: str | None) -> str:
    role_label_map = {
        "workflow_primary": "主工作流数据源",
        "selection_policy": "选择策略",
        "monitoring_policy": "监控策略",
        "provider": "正式监控 provider",
        "cache_fallback": "缓存回退",
        "uploaded_fallback": "上传快照回退",
        "sample_fallback": "本地样例回退",
        "data_source": "数据来源",
    }
    return role_label_map.get(_get_market_source_role(source_mode), "数据来源")


def _build_live_provider_chain(symbols, requested_source_mode: str):
    requested_mode = normalize_market_data_source(requested_source_mode)
    if requested_mode not in [RESILIENT_LIVE_MONITOR_SOURCE, TENCENT_QUOTE_LIVE_SOURCE]:
        return []
    return [TENCENT_QUOTE_LIVE_SOURCE]


def _classify_provider_error(error) -> tuple[str, str, str]:
    error_text = str(error or "").strip()
    normalized_text = error_text.lower()
    if any(
        keyword in normalized_text
        for keyword in ["429", "rate limit", "too many requests", "频率", "限流"]
    ):
        return "rate_limited", "rate_limited", "触发 provider 限流"
    if any(
        keyword in normalized_text
        for keyword in [
            "timed out",
            "timeout",
            "temporarily unavailable",
            "temporarily",
            "connection",
            "proxy",
            "network",
            "ssl",
            "chunked",
        ]
    ):
        return "degraded", "degraded", "provider 临时降级"
    if any(
        keyword in normalized_text
        for keyword in ["未安装", "not installed", "not configure", "尚未安装"]
    ):
        return "not_configured", "not_configured", "provider 尚未配置"
    return "error", "error", "provider 返回错误"


def _build_source_meta(
    source_mode: str,
    source_label: str,
    provider_status: str,
    message: str = "",
    *,
    supports_live: bool = False,
    supports_history: bool = True,
    is_snapshot_only: bool = True,
    requested_source_mode: str | None = None,
    active_source_mode: str | None = None,
    active_source_label: str | None = None,
    fallback_active: bool = False,
    fallback_reason: str = "",
    fallback_source_mode: str = "",
    freshness_status: str = "static",
    freshness_label: str = "静态快照",
    latest_available_date=pd.NaT,
    latest_available_datetime=pd.NaT,
    fetched_at_ts=None,
    provider_issue_type: str = "",
    provider_issue_label: str = "",
    source_quality_status: str = "",
    source_quality_label: str = "",
    fallback_state_label: str = "",
    provider_chain=None,
    provider_chain_text: str = "",
    provider_attempts=None,
    provider_switch_count: int = 0,
    primary_provider_mode: str = "",
    primary_provider_label: str = "",
    secondary_provider_mode: str = "",
    secondary_provider_label: str = "",
    recent_provider_event: str = "",
    cache_age_seconds=pd.NA,
):
    fetched_at = pd.to_datetime(fetched_at_ts, unit="s", errors="coerce")
    latest_date_ts = pd.to_datetime(latest_available_date, errors="coerce")
    latest_datetime_ts = pd.to_datetime(latest_available_datetime, errors="coerce")
    effective_requested_source_mode = normalize_market_data_source(
        requested_source_mode or source_mode
    )
    effective_active_source_mode = normalize_market_data_source(active_source_mode or source_mode)
    effective_requested_source_label = get_market_source_label(
        requested_source_mode or source_mode
    )
    effective_active_source_label = active_source_label or source_label
    freshness_label_map = {
        "fresh": "近实时可用",
        "delayed": "存在延迟",
        "fallback_cache": "回退到缓存快照",
        "fallback_sample": "回退到本地样例",
        "fallback_uploaded": "回退到上传数据",
        "static": "静态快照",
        "empty": "当前无可用快照",
        "error": "当前不可用",
    }
    effective_freshness_label = freshness_label_map.get(
        freshness_status, freshness_label or "当前无更新"
    )
    if not source_quality_status:
        if fallback_active and fallback_source_mode == "live_cache":
            source_quality_status = "cached_snapshot"
        elif fallback_active and fallback_source_mode == "sample_local":
            source_quality_status = "fallback_local_sample"
        elif fallback_active and fallback_source_mode == "uploaded":
            source_quality_status = "fallback_uploaded_snapshot"
        elif effective_active_source_mode in LIVE_PROVIDER_SOURCE_MODES and effective_requested_source_mode not in [
            "follow_research",
            RESILIENT_LIVE_MONITOR_SOURCE,
            effective_active_source_mode,
        ]:
            source_quality_status = "secondary_provider_live"
        elif effective_active_source_mode in LIVE_PROVIDER_SOURCE_MODES:
            source_quality_status = "primary_provider_live"
        elif freshness_status == "delayed":
            source_quality_status = "delayed_snapshot"
        elif freshness_status in ["empty", "error"]:
            source_quality_status = freshness_status
        else:
            source_quality_status = "static_snapshot"
    if not source_quality_label:
        source_quality_label_map = {
            "primary_provider_live": f"{effective_active_source_label} 主源可用"
            if effective_active_source_mode in LIVE_PROVIDER_SOURCE_MODES
            else "主源近实时",
            "secondary_provider_live": "备援 provider 接管",
            "cached_snapshot": "缓存回退",
            "fallback_local_sample": "本地样例回退",
            "fallback_uploaded_snapshot": "上传快照回退",
            "delayed_snapshot": "延迟快照",
            "static_snapshot": "静态快照",
            "empty": "当前无可用快照",
            "error": "当前不可用",
        }
        source_quality_label = source_quality_label_map.get(
            source_quality_status, "当前监控质量状态仍有限"
        )
    if not fallback_state_label:
        if fallback_active and fallback_source_mode == "live_cache":
            fallback_state_label = "已回退最近成功缓存"
        elif fallback_active and fallback_source_mode == "sample_local":
            fallback_state_label = "已回退本地样例"
        elif fallback_active and fallback_source_mode == "uploaded":
            fallback_state_label = "已回退上传快照"
        elif (
            fallback_active
            and effective_active_source_mode in LIVE_PROVIDER_SOURCE_MODES
            and primary_provider_mode
            and effective_active_source_mode != primary_provider_mode
        ):
            fallback_state_label = "已切换备援 provider"
        else:
            fallback_state_label = "当前无回退"

    provider_attempts = list(provider_attempts or [])
    provider_chain = list(provider_chain or [])
    effective_provider_chain_text = (
        provider_chain_text
        or " -> ".join(get_market_source_label(item) for item in provider_chain)
    )
    if pd.isna(cache_age_seconds):
        cache_age_seconds = pd.NA
    fallback_summary_text = (
        f"{fallback_state_label}：{fallback_reason or recent_provider_event or '当前仍以回退链维持监控输出。'}"
        if bool(fallback_active)
        else "当前无回退"
    )
    source_semantics_text = (
        f"请求源为 {effective_requested_source_label}，实际输出源为 {effective_active_source_label}，"
        f" 当前监控质量为 {source_quality_label}，{fallback_summary_text}。"
    )
    return {
        "source_mode": source_mode,
        "source_label": source_label,
        "provider_status": provider_status,
        "provider_issue_type": provider_issue_type,
        "provider_issue_label": provider_issue_label,
        "supports_live": supports_live,
        "supports_history": supports_history,
        "is_snapshot_only": is_snapshot_only,
        "message": message,
        "requested_source_mode": requested_source_mode or source_mode,
        "requested_source_label": effective_requested_source_label,
        "requested_source_role": _get_market_source_role(requested_source_mode or source_mode),
        "requested_source_role_label": _get_market_source_role_label(
            requested_source_mode or source_mode
        ),
        "active_source_mode": active_source_mode or source_mode,
        "active_source_label": effective_active_source_label,
        "active_source_role": _get_market_source_role(active_source_mode or source_mode),
        "active_source_role_label": _get_market_source_role_label(
            active_source_mode or source_mode
        ),
        "fallback_active": bool(fallback_active),
        "fallback_reason": fallback_reason,
        "fallback_source_mode": fallback_source_mode,
        "fallback_state_label": fallback_state_label,
        "fallback_summary_text": fallback_summary_text,
        "freshness_status": freshness_status,
        "freshness_label": effective_freshness_label,
        "source_quality_status": source_quality_status,
        "source_quality_label": source_quality_label,
        "source_semantics_text": source_semantics_text,
        "provider_chain": provider_chain,
        "provider_chain_text": effective_provider_chain_text,
        "provider_attempts": provider_attempts,
        "provider_switch_count": int(provider_switch_count or 0),
        "primary_provider_mode": primary_provider_mode,
        "primary_provider_label": primary_provider_label,
        "secondary_provider_mode": secondary_provider_mode,
        "secondary_provider_label": secondary_provider_label,
        "recent_provider_event": recent_provider_event,
        "cache_age_seconds": cache_age_seconds,
        "latest_available_date": latest_date_ts.isoformat()
        if not pd.isna(latest_date_ts)
        else "",
        "latest_available_date_text": latest_date_ts.strftime("%Y-%m-%d")
        if not pd.isna(latest_date_ts)
        else "当前无更新",
        "latest_available_datetime": latest_datetime_ts.isoformat()
        if not pd.isna(latest_datetime_ts)
        else "",
        "latest_available_datetime_text": latest_datetime_ts.strftime("%Y-%m-%d %H:%M:%S")
        if not pd.isna(latest_datetime_ts)
        else "当前无更新",
        "fetched_at": fetched_at.isoformat() if not pd.isna(fetched_at) else "",
        "fetched_at_text": fetched_at.strftime("%Y-%m-%d %H:%M:%S")
        if not pd.isna(fetched_at)
        else "当前无更新",
    }


def _clone_live_response(response: dict) -> dict:
    cloned = dict(response or {})
    if "snapshot_df" in cloned and isinstance(cloned["snapshot_df"], pd.DataFrame):
        cloned["snapshot_df"] = cloned["snapshot_df"].copy()
    if "history_df" in cloned and isinstance(cloned["history_df"], pd.DataFrame):
        cloned["history_df"] = cloned["history_df"].copy()
    cloned["meta"] = dict(cloned.get("meta", {}))
    return cloned


def _read_live_success_cache(cache_store: dict, cache_key: tuple):
    cached_payload = cache_store.get(cache_key)
    if not cached_payload:
        return None
    cache_age_seconds = time.time() - cached_payload.get("saved_at", 0)
    if cache_age_seconds > LIVE_FALLBACK_CACHE_MAX_AGE_SECONDS:
        cache_store.pop(cache_key, None)
        return None
    return _clone_live_response(cached_payload.get("response", {}))


def _store_live_success_cache(cache_store: dict, cache_key: tuple, response: dict):
    cache_store[cache_key] = {
        "saved_at": time.time(),
        "response": _clone_live_response(response),
    }


def _get_live_cache_age_seconds(cache_store: dict, cache_key: tuple):
    cached_payload = cache_store.get(cache_key)
    if not cached_payload:
        return pd.NA
    return max(0.0, time.time() - cached_payload.get("saved_at", 0))


def _build_cache_age_text(cache_age_seconds):
    if pd.isna(cache_age_seconds):
        return "当前无缓存年龄"
    if float(cache_age_seconds) < 60:
        return f"{int(round(float(cache_age_seconds)))} 秒"
    return f"{int(round(float(cache_age_seconds) / 60.0))} 分钟"


def _get_first_matching_column(source_df: pd.DataFrame, candidates):
    candidate_map = {str(column_name).strip(): column_name for column_name in source_df.columns}
    for candidate_name in candidates:
        if candidate_name in candidate_map:
            return candidate_map[candidate_name]
    return None


def _normalize_provider_symbol_value(value) -> str:
    token_text = str(value or "").strip().replace(".0", "")
    if not token_text:
        return ""
    digit_text = "".join(character for character in token_text if character.isdigit())
    if len(digit_text) >= 6:
        return digit_text[-6:]
    return token_text.upper().zfill(6)


def _resolve_live_fallback_source(uploaded_df: pd.DataFrame | None) -> str:
    normalized_uploaded = normalize_market_dataframe(uploaded_df)
    return "uploaded" if not normalized_uploaded.empty else "sample_local"


def resolve_research_history_source(data_source: str | None, uploaded_df: pd.DataFrame | None = None) -> str:
    normalized_source = normalize_market_data_source(data_source)
    if normalized_source == PRIMARY_WORKFLOW_SOURCE:
        return _resolve_live_fallback_source(uploaded_df)
    if normalized_source in [RESILIENT_LIVE_MONITOR_SOURCE, TENCENT_QUOTE_LIVE_SOURCE]:
        return _resolve_live_fallback_source(uploaded_df)
    return normalized_source


def build_workflow_data_source_summary(data_source: str | None, uploaded_df: pd.DataFrame | None = None):
    normalized_source = normalize_market_data_source(data_source)
    active_historical_source = resolve_research_history_source(normalized_source, uploaded_df)
    active_historical_label = get_market_source_label(active_historical_source)

    if normalized_source == PRIMARY_WORKFLOW_SOURCE:
        fallback_active = active_historical_source != PRIMARY_WORKFLOW_SOURCE
        fallback_reason = (
            "主数据源当前以 qt.gtimg 近实时承担股票池、watchlist 和监控主线；历史研究输入当前回退到上传数据。"
            if active_historical_source == "uploaded"
            else "主数据源当前以 qt.gtimg 近实时承担股票池、watchlist 和监控主线；历史研究输入当前回退到内置样例。"
        )
        return {
            "requested_source_mode": normalized_source,
            "requested_source_label": get_market_source_label(normalized_source),
            "workflow_mode": "operational_primary",
            "workflow_mode_label": "运营主线",
            "workflow_role_label": "主数据源",
            "active_historical_source_mode": active_historical_source,
            "active_historical_source_label": active_historical_label,
            "fallback_active": fallback_active,
            "fallback_reason": fallback_reason,
            "is_demo_mode": active_historical_source == "sample_local",
            "is_uploaded_mode": False,
            "is_operational_mode": True,
            "summary_text": (
                f"当前运行以 {PRIMARY_WORKFLOW_SOURCE_LABEL} 作为主工作流入口；"
                f"近实时监控优先使用 qt.gtimg，历史研究输入当前使用 {active_historical_label}。"
            ),
            "operational_text": "当前更适合用于日常 watchlist、候选跟踪和近实时监控。",
            "historical_text": f"当前历史研究输入：{active_historical_label}",
            "transparency_text": (
                f"请求源为 {get_market_source_label(normalized_source)}；"
                f" 当前历史研究输入为 {active_historical_label}；"
                f" {'已触发历史回退。' if fallback_active else '当前无历史回退。'}"
            ),
        }

    if normalized_source == "uploaded":
        return {
            "requested_source_mode": normalized_source,
            "requested_source_label": get_market_source_label(normalized_source),
            "workflow_mode": "uploaded_research",
            "workflow_mode_label": "自定义研究",
            "workflow_role_label": "上传数据",
            "active_historical_source_mode": "uploaded",
            "active_historical_source_label": get_market_source_label("uploaded"),
            "fallback_active": False,
            "fallback_reason": "",
            "is_demo_mode": False,
            "is_uploaded_mode": True,
            "is_operational_mode": False,
            "summary_text": "当前运行使用上传数据，适合自定义研究、专题验证和内部回放。",
            "operational_text": "当前不是默认运营主线，而是自定义研究输入。",
            "historical_text": "当前历史研究输入：上传数据快照",
            "transparency_text": "请求源和历史研究输入均为上传数据。",
        }

    return {
        "requested_source_mode": normalized_source,
        "requested_source_label": get_market_source_label(normalized_source),
        "workflow_mode": "sample_demo",
        "workflow_mode_label": "演示 / 兜底",
        "workflow_role_label": "内置样例",
        "active_historical_source_mode": "sample_local",
        "active_historical_source_label": get_market_source_label("sample_local"),
        "fallback_active": False,
        "fallback_reason": "",
        "is_demo_mode": True,
        "is_uploaded_mode": False,
        "is_operational_mode": False,
        "summary_text": "当前运行使用内置样例，适合演示、测试或最后兜底。",
        "operational_text": "当前不是默认运营主线，而是演示 / 兜底路径。",
        "historical_text": "当前历史研究输入：内置样例快照（演示/兜底）",
        "transparency_text": "当前运行基于内置样例，应理解为演示 / 测试风格结果。",
    }


def get_filtered_market_dataframe(
    data_source,
    ticker,
    start_date,
    end_date,
    uploaded_df=None,
):
    effective_source = resolve_research_history_source(data_source, uploaded_df)
    normalized_ticker = normalize_market_symbols([ticker])
    normalized_ticker = normalized_ticker[0] if normalized_ticker else ""
    if not normalized_ticker:
        return pd.DataFrame(columns=REQUIRED_MARKET_COLUMNS)

    dataset_df, _ = load_market_dataset(
        effective_source,
        uploaded_df=uploaded_df,
        sample_path=DEFAULT_SAMPLE_DATA_PATH,
    )
    if dataset_df.empty:
        return pd.DataFrame(columns=REQUIRED_MARKET_COLUMNS)

    start_ts = pd.to_datetime(start_date, errors="coerce")
    end_ts = pd.to_datetime(end_date, errors="coerce")
    filtered_df = dataset_df[dataset_df["Ticker"] == normalized_ticker].copy()
    if not pd.isna(start_ts):
        filtered_df = filtered_df[filtered_df["Date"] >= start_ts]
    if not pd.isna(end_ts):
        filtered_df = filtered_df[filtered_df["Date"] <= end_ts]
    return filtered_df[REQUIRED_MARKET_COLUMNS].sort_values("Date").reset_index(drop=True)


def _normalize_quote_history_frame(history_df: pd.DataFrame) -> pd.DataFrame:
    if history_df is None or history_df.empty:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])

    working_df = history_df.copy()
    rename_map = {}
    column_candidates = {
        "Date": ["日期", "date", "Date"],
        "Open": ["开盘", "open", "Open"],
        "High": ["最高", "high", "High"],
        "Low": ["最低", "low", "Low"],
        "Close": ["收盘", "close", "Close"],
        "Volume": ["成交量", "volume", "Volume"],
    }
    for target_name, candidates in column_candidates.items():
        matched_column = _get_first_matching_column(working_df, candidates)
        if matched_column is not None:
            rename_map[matched_column] = target_name
    working_df = working_df.rename(columns=rename_map)
    selected_columns = [
        column_name
        for column_name in ["Date", "Open", "High", "Low", "Close", "Volume"]
        if column_name in working_df.columns
    ]
    if "Date" not in selected_columns or "Close" not in selected_columns:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])

    normalized = working_df[selected_columns].copy()
    for column_name in ["Open", "High", "Low", "Close", "Volume"]:
        if column_name not in normalized.columns:
            normalized[column_name] = pd.NA
    normalized["Date"] = pd.to_datetime(normalized["Date"], errors="coerce")
    for column_name in ["Open", "High", "Low", "Close", "Volume"]:
        normalized[column_name] = pd.to_numeric(normalized[column_name], errors="coerce")
    normalized = normalized.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    return normalized[["Date", "Open", "High", "Low", "Close", "Volume"]]


def _to_tencent_symbol(symbol: str) -> str:
    normalized = normalize_market_symbols([symbol])
    if not normalized:
        return ""
    ticker = normalized[0]
    if ticker.startswith(("600", "601", "603", "605", "688", "689", "900")):
        return f"sh{ticker}"
    if ticker.startswith(("000", "001", "002", "003", "300", "301", "200")):
        return f"sz{ticker}"
    if ticker.startswith(
        (
            "430",
            "830",
            "831",
            "832",
            "833",
            "834",
            "835",
            "836",
            "837",
            "838",
            "839",
            "870",
            "871",
            "872",
            "873",
            "874",
            "875",
            "876",
            "877",
            "878",
            "879",
            "920",
        )
    ):
        return f"bj{ticker}"
    return ticker.lower()


def _download_tencent_snapshot(symbols: list[str]) -> dict[str, pd.DataFrame]:
    import requests

    requested_symbols = normalize_market_symbols(symbols)
    query_symbols = [_to_tencent_symbol(symbol) for symbol in requested_symbols]
    query_symbols = [symbol for symbol in query_symbols if symbol]
    if not query_symbols:
        return {}

    url = "https://qt.gtimg.cn/q=" + urllib.parse.quote(",".join(query_symbols), safe=",=")
    response = requests.get(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://gu.qq.com/",
        },
        timeout=10,
    )
    response.raise_for_status()
    raw_text = response.content.decode("gbk", errors="ignore")

    quote_time = pd.Timestamp.now().floor("s")
    normalized_frames = {}
    line_map = {}
    for raw_line in raw_text.split(";"):
        line_text = raw_line.strip()
        if not line_text or "=" not in line_text:
            continue
        prefix_text, payload_text = line_text.split("=", 1)
        payload = payload_text.strip().strip('"')
        fields = payload.split("~")
        if len(fields) < 37:
            continue
        code_text = _normalize_provider_symbol_value(fields[2])
        if code_text:
            line_map[code_text] = fields

    for symbol in requested_symbols:
        fields = line_map.get(symbol)
        if not fields:
            normalized_frames[symbol] = pd.DataFrame(
                columns=["Date", "Open", "High", "Low", "Close", "Volume"]
            )
            continue
        latest_price = pd.to_numeric(fields[3], errors="coerce")
        previous_close = pd.to_numeric(fields[4], errors="coerce")
        open_price = pd.to_numeric(fields[5], errors="coerce")
        volume_value = pd.to_numeric(fields[36], errors="coerce")
        high_price = pd.to_numeric(fields[33], errors="coerce")
        low_price = pd.to_numeric(fields[34], errors="coerce")
        timestamp_text = str(fields[30]).strip()
        quote_timestamp = pd.to_datetime(timestamp_text, format="%Y%m%d%H%M%S", errors="coerce")
        if pd.isna(quote_timestamp):
            quote_timestamp = quote_time
        frame_row = {
            "Date": quote_timestamp,
            "Open": open_price if not pd.isna(open_price) else latest_price,
            "High": high_price if not pd.isna(high_price) else latest_price,
            "Low": low_price if not pd.isna(low_price) else latest_price,
            "Close": latest_price,
            "Volume": volume_value,
        }
        normalized_frame = _normalize_quote_history_frame(pd.DataFrame([frame_row]))
        normalized_frame["PreviousClose"] = previous_close
        normalized_frames[symbol] = normalized_frame
    return normalized_frames


def _download_live_provider_snapshot(provider_mode: str, symbols: list[str]):
    normalized_mode = normalize_market_data_source(provider_mode)
    if normalized_mode == TENCENT_QUOTE_LIVE_SOURCE:
        return _download_tencent_snapshot(symbols)
    raise RuntimeError(f"当前还不支持 {normalized_mode} 的 live 快照接口。")


def _build_live_snapshot_meta(
    provider_status: str,
    *,
    message: str = "",
    source_mode: str = TENCENT_QUOTE_LIVE_SOURCE,
    source_label: str = "qt.gtimg 近实时",
    requested_source_mode: str = TENCENT_QUOTE_LIVE_SOURCE,
    active_source_mode: str = TENCENT_QUOTE_LIVE_SOURCE,
    active_source_label: str = "qt.gtimg 近实时",
    fallback_active: bool = False,
    fallback_reason: str = "",
    fallback_source_mode: str = "",
    latest_available_date=pd.NaT,
    latest_available_datetime=pd.NaT,
    fetched_at_ts=None,
    provider_issue_type: str = "",
    provider_issue_label: str = "",
    source_quality_status: str = "",
    source_quality_label: str = "",
    fallback_state_label: str = "",
    provider_chain=None,
    provider_chain_text: str = "",
    provider_attempts=None,
    provider_switch_count: int = 0,
    primary_provider_mode: str = "",
    primary_provider_label: str = "",
    secondary_provider_mode: str = "",
    secondary_provider_label: str = "",
    recent_provider_event: str = "",
    cache_age_seconds=pd.NA,
):
    latest_date_ts = pd.to_datetime(latest_available_date, errors="coerce")
    today_ts = pd.Timestamp.now().normalize()
    if provider_status == "empty":
        freshness_status = "empty"
    elif provider_status == "error":
        freshness_status = "error"
    elif fallback_active and fallback_source_mode == "live_cache":
        freshness_status = "fallback_cache"
    elif fallback_active and fallback_source_mode == "sample_local":
        freshness_status = "fallback_sample"
    elif fallback_active and fallback_source_mode == "uploaded":
        freshness_status = "fallback_uploaded"
    elif not pd.isna(latest_date_ts) and latest_date_ts.normalize() == today_ts:
        freshness_status = "fresh"
    else:
        freshness_status = "delayed"

    return _build_source_meta(
        source_mode=source_mode,
        source_label=source_label,
        provider_status=provider_status,
        message=message,
        supports_live=True,
        supports_history=False,
        is_snapshot_only=True,
        requested_source_mode=requested_source_mode,
        active_source_mode=active_source_mode,
        active_source_label=active_source_label,
        fallback_active=fallback_active,
        fallback_reason=fallback_reason,
        fallback_source_mode=fallback_source_mode,
        freshness_status=freshness_status,
        latest_available_date=latest_available_date,
        latest_available_datetime=latest_available_datetime,
        fetched_at_ts=fetched_at_ts or time.time(),
        provider_issue_type=provider_issue_type,
        provider_issue_label=provider_issue_label,
        source_quality_status=source_quality_status,
        source_quality_label=source_quality_label,
        fallback_state_label=fallback_state_label,
        provider_chain=provider_chain,
        provider_chain_text=provider_chain_text,
        provider_attempts=provider_attempts,
        provider_switch_count=provider_switch_count,
        primary_provider_mode=primary_provider_mode,
        primary_provider_label=primary_provider_label,
        secondary_provider_mode=secondary_provider_mode,
        secondary_provider_label=secondary_provider_label,
        recent_provider_event=recent_provider_event,
        cache_age_seconds=cache_age_seconds,
    )


def _build_snapshot_rows_from_history_map(history_map: dict[str, pd.DataFrame], symbols: list[str]):
    snapshot_rows = []
    for symbol in symbols:
        ticker_df = history_map.get(symbol, pd.DataFrame())
        if ticker_df is None or ticker_df.empty:
            snapshot_rows.append(
                {
                    "股票代码": symbol,
                    "最新日期": pd.NA,
                    "最新价": pd.NA,
                    "前收": pd.NA,
                    "涨跌幅": pd.NA,
                    "日内振幅": pd.NA,
                    "成交量": pd.NA,
                    "相对20日均量": pd.NA,
                    "数据状态": "无有效行情",
                }
            )
            continue

        latest_row = ticker_df.iloc[-1]
        previous_close = latest_row.get("PreviousClose", pd.NA)
        if pd.isna(previous_close) and len(ticker_df) >= 2:
            previous_close = ticker_df.iloc[-2]["Close"]
        if pd.isna(previous_close):
            previous_close = latest_row.get("Open", pd.NA)
        volume_avg_20 = ticker_df["Volume"].tail(20).mean()

        if pd.isna(previous_close) or previous_close == 0:
            change_pct = pd.NA
        else:
            change_pct = latest_row["Close"] / previous_close - 1

        if pd.isna(latest_row["Low"]) or latest_row["Low"] == 0 or pd.isna(latest_row["High"]):
            intraday_range_pct = pd.NA
        else:
            intraday_range_pct = latest_row["High"] / latest_row["Low"] - 1

        if pd.isna(volume_avg_20) or volume_avg_20 == 0 or pd.isna(latest_row["Volume"]):
            volume_ratio_20 = pd.NA
        else:
            volume_ratio_20 = latest_row["Volume"] / volume_avg_20 - 1

        snapshot_rows.append(
            {
                "股票代码": symbol,
                "最新日期": latest_row["Date"],
                "最新价": latest_row["Close"],
                "前收": previous_close,
                "涨跌幅": change_pct,
                "日内振幅": intraday_range_pct,
                "成交量": latest_row["Volume"],
                "相对20日均量": volume_ratio_20,
                "数据状态": "样本有限" if len(ticker_df) < 2 else "可用",
            }
        )
    return pd.DataFrame(snapshot_rows)


def _execute_live_snapshot_provider(
    provider_mode: str,
    symbols,
    *,
    as_of_date=None,
    refresh_token=None,
    requested_source_mode: str | None = None,
    allow_cached_fallback: bool = True,
):
    normalized_symbols = normalize_market_symbols(symbols)
    normalized_provider_mode = normalize_market_data_source(provider_mode)
    provider_label = get_market_source_label(normalized_provider_mode)
    empty_df = pd.DataFrame(
        columns=[
            "股票代码",
            "最新日期",
            "最新价",
            "前收",
            "涨跌幅",
            "日内振幅",
            "成交量",
            "相对20日均量",
            "数据状态",
        ]
    )
    request_cache_key = (
        normalized_provider_mode,
        tuple(normalized_symbols),
        str(as_of_date or ""),
        str(refresh_token or ""),
        "provider_snapshot",
        allow_cached_fallback,
    )
    if request_cache_key in _LIVE_SNAPSHOT_REQUEST_CACHE:
        return _clone_live_response(_LIVE_SNAPSHOT_REQUEST_CACHE[request_cache_key])

    live_cache_key = (
        normalized_provider_mode,
        tuple(normalized_symbols),
        str(as_of_date or ""),
        "provider_snapshot",
    )
    try:
        history_map = _download_live_provider_snapshot(normalized_provider_mode, normalized_symbols)
        snapshot_df = _build_snapshot_rows_from_history_map(history_map, normalized_symbols)
        valid_snapshot_df = snapshot_df[snapshot_df["数据状态"] != "无有效行情"].copy()
        if valid_snapshot_df.empty:
            raise RuntimeError("当前 live provider 没有返回可用快照。")
        latest_available_date = valid_snapshot_df["最新日期"].max()
        provider_status = (
            "degraded"
            if int((snapshot_df["数据状态"] == "无有效行情").sum()) > 0
            else "ok"
        )
        response = {
            "ok": True,
            "status": "ok",
            "error_message": "",
            "snapshot_df": snapshot_df,
            "meta": {
                **_build_live_snapshot_meta(
                    provider_status,
                    source_mode=normalized_provider_mode,
                    source_label=provider_label,
                    requested_source_mode=requested_source_mode or normalized_provider_mode,
                    active_source_mode=normalized_provider_mode,
                    active_source_label=provider_label,
                    primary_provider_mode=normalized_provider_mode,
                    primary_provider_label=provider_label,
                    recent_provider_event=(
                        "provider 返回部分缺失快照，当前按降级可用处理。"
                        if provider_status == "degraded"
                        else "主 provider 当前可用。"
                    ),
                    latest_available_date=latest_available_date,
                    latest_available_datetime=latest_available_date,
                ),
                "requested_count": len(normalized_symbols),
                "valid_symbol_count": int(len(valid_snapshot_df)),
                "invalid_symbol_count": int((snapshot_df["数据状态"] == "无有效行情").sum()),
            },
        }
        _LIVE_SNAPSHOT_REQUEST_CACHE[request_cache_key] = _clone_live_response(response)
        _store_live_success_cache(_LIVE_SNAPSHOT_SUCCESS_CACHE, live_cache_key, response)
        return response
    except Exception as error:
        provider_status, provider_issue_type, provider_issue_label = _classify_provider_error(error)
        if allow_cached_fallback:
            cached_response = _read_live_success_cache(_LIVE_SNAPSHOT_SUCCESS_CACHE, live_cache_key)
            if cached_response:
                latest_available_date = (
                    cached_response["snapshot_df"]["最新日期"].max()
                    if not cached_response["snapshot_df"].empty
                    else pd.NaT
                )
                cache_age_seconds = _get_live_cache_age_seconds(
                    _LIVE_SNAPSHOT_SUCCESS_CACHE, live_cache_key
                )
                cached_response["meta"] = {
                    **cached_response.get("meta", {}),
                    **_build_live_snapshot_meta(
                        "ok",
                        source_mode=normalized_provider_mode,
                        source_label=provider_label,
                        message=f"{provider_label} 当前不可用，已回退到最近一次成功缓存。",
                        requested_source_mode=requested_source_mode or normalized_provider_mode,
                        active_source_mode=normalized_provider_mode,
                        active_source_label=provider_label,
                        fallback_active=True,
                        fallback_reason=str(error),
                        fallback_source_mode="live_cache",
                        fallback_state_label=f"已回退 {provider_label} 最近成功缓存",
                        source_quality_status="cached_snapshot",
                        source_quality_label="缓存回退",
                        provider_issue_type=provider_issue_type,
                        provider_issue_label=provider_issue_label,
                        primary_provider_mode=normalized_provider_mode,
                        primary_provider_label=provider_label,
                        recent_provider_event=(
                            f"{provider_label} 当前不可用，已接管最近成功缓存（缓存年龄 {_build_cache_age_text(cache_age_seconds)}）。"
                        ),
                        latest_available_date=latest_available_date,
                        latest_available_datetime=latest_available_date,
                        cache_age_seconds=cache_age_seconds,
                    ),
                    "requested_count": len(normalized_symbols),
                    "valid_symbol_count": int(
                        len(
                            cached_response["snapshot_df"][
                                cached_response["snapshot_df"]["数据状态"] != "无有效行情"
                            ]
                        )
                    ),
                    "invalid_symbol_count": int(
                        (cached_response["snapshot_df"]["数据状态"] == "无有效行情").sum()
                    ),
                }
                return cached_response

        return {
            "ok": False,
            "status": "error",
            "error_message": str(error),
            "snapshot_df": empty_df,
            "meta": _build_live_snapshot_meta(
                provider_status,
                source_mode=normalized_provider_mode,
                source_label=provider_label,
                message=f"{provider_label} 当前不可用：{error}",
                requested_source_mode=requested_source_mode or normalized_provider_mode,
                active_source_mode=normalized_provider_mode,
                active_source_label=provider_label,
                provider_issue_type=provider_issue_type,
                provider_issue_label=provider_issue_label,
                primary_provider_mode=normalized_provider_mode,
                primary_provider_label=provider_label,
                recent_provider_event=f"{provider_label} 当前不可用：{provider_issue_label}。",
            ),
        }


def _build_provider_attempt_entry(provider_mode: str, provider_response: dict, attempt_role: str, attempt_stage: str):
    provider_meta = dict(provider_response.get("meta", {}))
    return {
        "provider_mode": provider_mode,
        "provider_label": get_market_source_label(provider_mode),
        "attempt_role": attempt_role,
        "attempt_stage": attempt_stage,
        "provider_status": provider_meta.get("provider_status", "unknown"),
        "result_status": provider_response.get("status", "unknown"),
        "ok": bool(provider_response.get("ok", False)),
        "active_source_mode": provider_meta.get("active_source_mode", provider_mode),
        "active_source_label": provider_meta.get(
            "active_source_label", get_market_source_label(provider_mode)
        ),
        "fallback_active": bool(provider_meta.get("fallback_active", False)),
        "fallback_state_label": provider_meta.get("fallback_state_label", "当前无回退"),
        "message": provider_meta.get("message") or provider_response.get("error_message", ""),
        "latest_available_text": provider_meta.get(
            "latest_available_datetime_text",
            provider_meta.get("latest_available_date_text", "当前无更新"),
        ),
    }


def _compose_resilient_live_meta(
    base_meta: dict,
    *,
    requested_source_mode: str,
    provider_chain,
    provider_attempts,
    used_provider_index: int,
    fallback_reason: str = "",
):
    requested_mode = normalize_market_data_source(requested_source_mode)
    provider_chain = list(provider_chain or [])
    provider_attempts = list(provider_attempts or [])
    primary_provider_mode = provider_chain[0] if provider_chain else requested_mode
    secondary_provider_mode = provider_chain[1] if len(provider_chain) > 1 else ""
    active_source_mode = base_meta.get("active_source_mode", primary_provider_mode)
    active_source_label = base_meta.get(
        "active_source_label", get_market_source_label(active_source_mode)
    )
    provider_status = base_meta.get("provider_status", "ok")
    latest_available_date = pd.to_datetime(
        base_meta.get("latest_available_date"), errors="coerce"
    )
    latest_available_datetime = pd.to_datetime(
        base_meta.get("latest_available_datetime"), errors="coerce"
    )
    cache_age_seconds = pd.to_numeric(
        base_meta.get("cache_age_seconds"), errors="coerce"
    )

    used_secondary_provider = bool(
        secondary_provider_mode
        and active_source_mode in LIVE_PROVIDER_SOURCE_MODES
        and active_source_mode != primary_provider_mode
    )
    non_live_fallback_active = active_source_mode in ["live_cache", "sample_local", "uploaded"]
    fallback_active = bool(
        base_meta.get("fallback_active", False)
        or used_secondary_provider
        or non_live_fallback_active
    )
    fallback_source_mode = base_meta.get("fallback_source_mode", "")
    if non_live_fallback_active and not fallback_source_mode:
        fallback_source_mode = active_source_mode
    if used_secondary_provider and not fallback_source_mode:
        fallback_source_mode = active_source_mode

    source_quality_status = base_meta.get("source_quality_status", "")
    source_quality_label = base_meta.get("source_quality_label", "")
    fallback_state_label = base_meta.get("fallback_state_label", "")
    recent_provider_event = base_meta.get("recent_provider_event", "")
    message_text = base_meta.get("message", "")
    provider_issue_label = base_meta.get("provider_issue_label", "")
    provider_issue_type = base_meta.get("provider_issue_type", "")

    if (
        fallback_source_mode in ["live_cache", "sample_local", "uploaded"]
        and provider_status == "ok"
    ):
        provider_status = "degraded"
        provider_issue_type = provider_issue_type or "degraded"
        provider_issue_label = provider_issue_label or "主 provider 当前不可用，已启用回退"
    if fallback_source_mode in ["live_cache", "sample_local", "uploaded"] and fallback_state_label in [
        "",
        "当前无回退",
    ]:
        fallback_state_label = ""

    if used_secondary_provider and not base_meta.get("fallback_active", False):
        source_quality_status = "secondary_provider_live"
        source_quality_label = "备援 provider 接管"
        fallback_state_label = "已切换备援 provider"
        recent_provider_event = (
            f"主 provider 当前不可用，已切换到 {active_source_label} 继续维持 near-live 监控。"
        )
        if not message_text:
            message_text = recent_provider_event
    elif fallback_source_mode == "live_cache":
        source_quality_status = "cached_snapshot"
        source_quality_label = "缓存回退"
        fallback_state_label = fallback_state_label or "已回退最近成功缓存"
        recent_provider_event = recent_provider_event or "当前已回退最近成功缓存。"
    elif fallback_source_mode == "sample_local":
        source_quality_status = "fallback_local_sample"
        source_quality_label = "本地样例回退"
        fallback_state_label = fallback_state_label or "已回退本地样例"
        recent_provider_event = recent_provider_event or "当前已回退本地样例快照。"
    elif fallback_source_mode == "uploaded":
        source_quality_status = "fallback_uploaded_snapshot"
        source_quality_label = "上传快照回退"
        fallback_state_label = fallback_state_label or "已回退上传快照"
        recent_provider_event = recent_provider_event or "当前已回退上传快照。"
    else:
        source_quality_status = source_quality_status or "primary_provider_live"
        source_quality_label = source_quality_label or f"{get_market_source_label(primary_provider_mode)} 主源可用"
        fallback_state_label = fallback_state_label or "当前无回退"
        recent_provider_event = recent_provider_event or f"{get_market_source_label(primary_provider_mode)} 当前可用。"

    if fallback_reason and not message_text:
        message_text = fallback_reason

    return _build_live_snapshot_meta(
        provider_status,
        source_mode=requested_mode,
        source_label=get_market_source_label(requested_mode),
        message=message_text,
        requested_source_mode=requested_mode,
        active_source_mode=active_source_mode,
        active_source_label=active_source_label,
        fallback_active=fallback_active,
        fallback_reason=fallback_reason or base_meta.get("fallback_reason", ""),
        fallback_source_mode=fallback_source_mode,
        latest_available_date=latest_available_date,
        latest_available_datetime=latest_available_datetime,
        fetched_at_ts=time.time(),
        provider_issue_type=provider_issue_type,
        provider_issue_label=provider_issue_label,
        source_quality_status=source_quality_status,
        source_quality_label=source_quality_label,
        fallback_state_label=fallback_state_label,
        provider_chain=provider_chain,
        provider_attempts=provider_attempts,
        provider_switch_count=max(0, int(used_provider_index)),
        primary_provider_mode=primary_provider_mode,
        primary_provider_label=get_market_source_label(primary_provider_mode),
        secondary_provider_mode=secondary_provider_mode,
        secondary_provider_label=get_market_source_label(secondary_provider_mode)
        if secondary_provider_mode
        else "",
        recent_provider_event=recent_provider_event,
        cache_age_seconds=cache_age_seconds if not pd.isna(cache_age_seconds) else pd.NA,
    )


def load_market_dataset(
    data_source: str = "主数据源",
    uploaded_df: pd.DataFrame | None = None,
    sample_path: str = DEFAULT_SAMPLE_DATA_PATH,
):
    canonical_source = normalize_market_data_source(data_source)
    if canonical_source == PRIMARY_WORKFLOW_SOURCE:
        fallback_source = _resolve_live_fallback_source(uploaded_df)
        dataset_df, dataset_meta = load_market_dataset(
            fallback_source,
            uploaded_df=uploaded_df,
            sample_path=sample_path,
        )
        return dataset_df, _build_source_meta(
            source_mode=PRIMARY_WORKFLOW_SOURCE,
            source_label=PRIMARY_WORKFLOW_SOURCE_LABEL,
            provider_status="ok" if not dataset_df.empty else "empty",
            message=(
                "当前真实市场主线已启用：近实时监控优先使用 qt.gtimg；历史研究输入当前回退到上传数据。"
                if fallback_source == "uploaded"
                else "当前真实市场主线已启用：近实时监控优先使用 qt.gtimg；历史研究输入当前回退到内置样例。"
            ),
            supports_live=True,
            supports_history=True,
            is_snapshot_only=False,
            requested_source_mode=PRIMARY_WORKFLOW_SOURCE,
            active_source_mode=dataset_meta.get("source_mode", fallback_source),
            active_source_label=dataset_meta.get("source_label", get_market_source_label(fallback_source)),
            fallback_active=True,
            fallback_reason=(
                "主数据源当前仅把 qt.gtimg 用于近实时运营路径；历史研究输入回退到上传数据。"
                if fallback_source == "uploaded"
                else "主数据源当前仅把 qt.gtimg 用于近实时运营路径；历史研究输入回退到内置样例。"
            ),
            fallback_source_mode=dataset_meta.get("source_mode", fallback_source),
            freshness_status="fallback_uploaded" if fallback_source == "uploaded" else "fallback_sample",
            latest_available_date=dataset_df["Date"].max() if not dataset_df.empty else pd.NaT,
            latest_available_datetime=dataset_df["Date"].max() if not dataset_df.empty else pd.NaT,
            fetched_at_ts=time.time(),
            source_quality_status=(
                "fallback_uploaded_snapshot" if fallback_source == "uploaded" else "fallback_local_sample"
            ),
            source_quality_label=(
                "主数据源运行中（历史输入回退到上传数据）"
                if fallback_source == "uploaded"
                else "主数据源运行中（历史输入回退到内置样例）"
            ),
            fallback_state_label=(
                "已回退上传数据" if fallback_source == "uploaded" else "已回退内置样例"
            ),
            primary_provider_mode=TENCENT_QUOTE_LIVE_SOURCE,
            primary_provider_label=get_market_source_label(TENCENT_QUOTE_LIVE_SOURCE),
            provider_chain=[TENCENT_QUOTE_LIVE_SOURCE, fallback_source],
            recent_provider_event="当前真实市场主线已经启用：qt.gtimg 用于近实时快照，上传数据或内置样例承担历史研究输入。",
        )

    if canonical_source == "uploaded":
        normalized_df = normalize_market_dataframe(uploaded_df)
        return normalized_df, _build_source_meta(
            source_mode="uploaded",
            source_label="上传数据快照",
            provider_status="ok" if not normalized_df.empty else "empty",
            message=""
            if not normalized_df.empty
            else "当前上传文件还没有可用于市场快照的有效行情数据。",
            supports_live=False,
            supports_history=True,
            is_snapshot_only=True,
            freshness_status="fallback_uploaded",
            latest_available_date=normalized_df["Date"].max() if not normalized_df.empty else pd.NaT,
            latest_available_datetime=normalized_df["Date"].max() if not normalized_df.empty else pd.NaT,
            fetched_at_ts=time.time(),
        )

    if canonical_source == "sample_local":
        normalized_df = _load_local_market_dataframe_cached(sample_path).copy()
        return normalized_df, _build_source_meta(
            source_mode="sample_local",
            source_label="内置样例快照（演示/兜底）",
            provider_status="ok" if not normalized_df.empty else "empty",
            message=""
            if not normalized_df.empty
            else "当前本地样例数据还没有可用于市场快照的有效行情数据。",
            supports_live=False,
            supports_history=True,
            is_snapshot_only=True,
            freshness_status="fallback_sample",
            latest_available_date=normalized_df["Date"].max() if not normalized_df.empty else pd.NaT,
            latest_available_datetime=normalized_df["Date"].max() if not normalized_df.empty else pd.NaT,
            fetched_at_ts=time.time(),
        )

    if canonical_source in [RESILIENT_LIVE_MONITOR_SOURCE, TENCENT_QUOTE_LIVE_SOURCE]:
        provider_chain = _build_live_provider_chain([], canonical_source)
        return (
            pd.DataFrame(columns=REQUIRED_MARKET_COLUMNS),
            _build_live_snapshot_meta(
                "ready",
                source_mode=canonical_source,
                source_label=get_market_source_label(canonical_source),
                active_source_mode=provider_chain[0] if provider_chain else canonical_source,
                active_source_label=get_market_source_label(
                    provider_chain[0] if provider_chain else canonical_source
                ),
                primary_provider_mode=provider_chain[0] if provider_chain else canonical_source,
                primary_provider_label=get_market_source_label(
                    provider_chain[0] if provider_chain else canonical_source
                ),
                secondary_provider_mode=provider_chain[1] if len(provider_chain) > 1 else "",
                secondary_provider_label=get_market_source_label(provider_chain[1]) if len(provider_chain) > 1 else "",
                provider_chain=provider_chain,
                recent_provider_event=(
                    "当前将优先尝试 qt.gtimg 近实时快照；若主源不可用，会先回退最近成功缓存，再回退上传数据或本地样例。"
                    if canonical_source == RESILIENT_LIVE_MONITOR_SOURCE
                    else f"当前将优先尝试从 {get_market_source_label(canonical_source)} 拉取近实时快照；失败时会回退缓存、上传数据或本地样例。"
                ),
                message=(
                    "当前将优先尝试 qt.gtimg 近实时快照；若主源不可用，会先回退最近成功缓存，再回退上传数据或本地样例。"
                    if canonical_source == RESILIENT_LIVE_MONITOR_SOURCE
                    else f"当前将优先尝试从 {get_market_source_label(canonical_source)} 拉取近实时快照；失败时会回退缓存、上传数据或本地样例。"
                ),
            ),
        )

    return pd.DataFrame(columns=REQUIRED_MARKET_COLUMNS), _build_source_meta(
        source_mode="future_network_placeholder",
        source_label="未来实时数据接口（未配置）",
        provider_status="not_configured",
        supports_live=False,
        supports_history=False,
        is_snapshot_only=True,
        message="当前未来实时/网络行情提供器尚未配置；现阶段仍会优先使用本地样例数据、上传文件或 qt.gtimg 近实时快照。",
        freshness_status="error",
        fetched_at_ts=time.time(),
    )


def _fallback_snapshot_response(
    symbols,
    *,
    fallback_source: str,
    uploaded_df: pd.DataFrame | None,
    sample_path: str,
    fallback_reason: str,
    requested_source_mode: str,
):
    requested_mode = normalize_market_data_source(requested_source_mode)
    dataset_df, dataset_meta = load_market_dataset(
        fallback_source,
        uploaded_df=uploaded_df,
        sample_path=sample_path,
    )
    if dataset_df.empty:
        empty_df = pd.DataFrame(
            columns=[
                "股票代码",
                "最新日期",
                "最新价",
                "前收",
                "涨跌幅",
                "日内振幅",
                "成交量",
                "相对20日均量",
                "数据状态",
            ]
        )
        meta = _build_live_snapshot_meta(
            "error",
            source_mode=requested_mode,
            source_label=get_market_source_label(requested_mode),
            message=fallback_reason,
            requested_source_mode=requested_mode,
            active_source_mode=dataset_meta.get("source_mode", fallback_source),
            active_source_label=dataset_meta.get("source_label", "当前无可用数据源"),
            fallback_active=True,
            fallback_reason=fallback_reason,
            fallback_source_mode=dataset_meta.get("source_mode", fallback_source),
            fallback_state_label=f"已回退 {dataset_meta.get('source_label', '可用快照')}",
            source_quality_status=(
                "fallback_uploaded_snapshot"
                if dataset_meta.get("source_mode") == "uploaded"
                else "fallback_local_sample"
            ),
            source_quality_label=(
                "上传快照回退"
                if dataset_meta.get("source_mode") == "uploaded"
                else "本地样例回退"
            ),
            primary_provider_mode=(
                _build_live_provider_chain([], requested_mode)[0]
                if _build_live_provider_chain([], requested_mode)
                else requested_mode
            ),
            primary_provider_label=get_market_source_label(
                _build_live_provider_chain([], requested_mode)[0]
                if _build_live_provider_chain([], requested_mode)
                else requested_mode
            ),
            latest_available_date=pd.NaT,
            latest_available_datetime=pd.NaT,
            fetched_at_ts=time.time(),
        )
        return {
            "ok": False,
            "status": "empty",
            "error_message": fallback_reason,
            "snapshot_df": empty_df,
            "meta": {
                **meta,
                "requested_count": len(normalize_market_symbols(symbols)),
                "valid_symbol_count": 0,
                "invalid_symbol_count": len(normalize_market_symbols(symbols)),
            },
        }
    return get_market_snapshot(
        symbols,
        data_source=fallback_source,
        uploaded_df=uploaded_df,
        sample_path=sample_path,
        fallback_reason=fallback_reason,
        requested_source_mode=requested_source_mode,
    )


def _fallback_history_response(
    symbol,
    start,
    end,
    interval: str,
    *,
    fallback_source: str,
    uploaded_df: pd.DataFrame | None,
    sample_path: str,
    fallback_reason: str,
    requested_source_mode: str,
):
    requested_mode = normalize_market_data_source(requested_source_mode)
    history_response = get_market_history(
        symbol,
        start,
        end,
        interval=interval,
        data_source=fallback_source,
        uploaded_df=uploaded_df,
        sample_path=sample_path,
    )
    history_meta = dict(history_response.get("meta", {}))
    history_df = history_response.get(
        "history_df", pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    )
    latest_ts = history_df["Date"].max() if not history_df.empty else pd.NaT
    fallback_meta = _build_live_snapshot_meta(
        "ok" if not history_df.empty else "error",
        source_mode=requested_mode,
        source_label=get_market_source_label(requested_mode),
        message=fallback_reason,
        requested_source_mode=requested_mode,
        active_source_mode=history_meta.get("source_mode", fallback_source),
        active_source_label=history_meta.get("source_label", "当前无可用数据源"),
        fallback_active=True,
        fallback_reason=fallback_reason,
        fallback_source_mode=history_meta.get("source_mode", fallback_source),
        fallback_state_label=f"已回退 {history_meta.get('source_label', '可用历史快照')}",
        source_quality_status=(
            "fallback_uploaded_snapshot"
            if history_meta.get("source_mode") == "uploaded"
            else "fallback_local_sample"
        ),
        source_quality_label=(
            "上传快照回退"
            if history_meta.get("source_mode") == "uploaded"
            else "本地样例回退"
        ),
        primary_provider_mode=(
            _build_live_provider_chain([], requested_mode)[0]
            if _build_live_provider_chain([], requested_mode)
            else requested_mode
        ),
        primary_provider_label=get_market_source_label(
            _build_live_provider_chain([], requested_mode)[0]
            if _build_live_provider_chain([], requested_mode)
            else requested_mode
        ),
        latest_available_date=latest_ts,
        latest_available_datetime=latest_ts,
        fetched_at_ts=time.time(),
    )
    return {
        "ok": bool(history_response.get("ok")) and not history_df.empty,
        "status": "ok" if not history_df.empty else "empty",
        "error_message": "" if not history_df.empty else fallback_reason,
        "history_df": history_df.copy(),
        "meta": {
            **history_meta,
            **fallback_meta,
            "ticker": normalize_market_symbols([symbol])[0] if normalize_market_symbols([symbol]) else "",
            "interval": interval,
            "row_count": int(len(history_df)),
        },
    }


def get_market_history(
    symbol,
    start,
    end,
    interval: str = "1d",
    data_source: str = "主数据源",
    uploaded_df: pd.DataFrame | None = None,
    *,
    sample_path: str = DEFAULT_SAMPLE_DATA_PATH,
    refresh_token=None,
):
    canonical_source = normalize_market_data_source(data_source)
    normalized_symbol = normalize_market_symbols([symbol])
    normalized_symbol = normalized_symbol[0] if normalized_symbol else ""
    empty_df = pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])

    if canonical_source == PRIMARY_WORKFLOW_SOURCE:
        fallback_source = _resolve_live_fallback_source(uploaded_df)
        return _fallback_history_response(
            normalized_symbol,
            start,
            end,
            interval,
            fallback_source=fallback_source,
            uploaded_df=uploaded_df,
            sample_path=sample_path,
            fallback_reason=(
                "主数据源当前以 qt.gtimg 近实时承担运营主线；历史研究输入将回退到上传数据。"
                if fallback_source == "uploaded"
                else "主数据源当前以 qt.gtimg 近实时承担运营主线；历史研究输入将回退到内置样例。"
            ),
            requested_source_mode=canonical_source,
        )

    if canonical_source in [RESILIENT_LIVE_MONITOR_SOURCE, TENCENT_QUOTE_LIVE_SOURCE]:
        history_cache_key = (
            canonical_source,
            normalized_symbol,
            str(start or ""),
            str(end or ""),
            interval,
            str(refresh_token or ""),
            "history_request",
        )
        if history_cache_key in _LIVE_HISTORY_REQUEST_CACHE:
            return _clone_live_response(_LIVE_HISTORY_REQUEST_CACHE[history_cache_key])

        provider_chain = _build_live_provider_chain([normalized_symbol], canonical_source)
        provider_attempts = [
            {
                "provider_mode": TENCENT_QUOTE_LIVE_SOURCE,
                "provider_label": get_market_source_label(TENCENT_QUOTE_LIVE_SOURCE),
                "attempt_role": "主源",
                "attempt_stage": "快照主源不提供历史",
                "provider_status": "snapshot_only",
                "result_status": "error",
                "ok": False,
                "active_source_mode": TENCENT_QUOTE_LIVE_SOURCE,
                "active_source_label": get_market_source_label(TENCENT_QUOTE_LIVE_SOURCE),
                "fallback_active": False,
                "fallback_state_label": "当前无回退",
                "message": "qt.gtimg 当前仅提供近实时快照，不提供历史行情。",
                "latest_available_text": "当前无更新",
            }
        ]
        fallback_reason = "qt.gtimg 当前仅提供近实时快照，历史行情将回退到上传数据或本地样例。"

        fallback_source = _resolve_live_fallback_source(uploaded_df)
        fallback_history = _fallback_history_response(
            normalized_symbol,
            start,
            end,
            interval,
            fallback_source=fallback_source,
            uploaded_df=uploaded_df,
            sample_path=sample_path,
            fallback_reason=(
                fallback_reason
                or f"{get_market_source_label(canonical_source)} 历史数据当前不可用。"
            ),
            requested_source_mode=canonical_source,
        )
        fallback_meta = dict(fallback_history.get("meta", {}))
        response = {
            "ok": bool(fallback_history.get("ok")),
            "status": fallback_history.get("status", "empty"),
            "error_message": fallback_history.get(
                "error_message", fallback_reason or "当前多源历史 provider 都不可用。"
            ),
            "history_df": fallback_history.get("history_df", empty_df).copy(),
            "meta": {
                **fallback_meta,
                **_compose_resilient_live_meta(
                    fallback_meta,
                    requested_source_mode=canonical_source,
                    provider_chain=provider_chain,
                    provider_attempts=provider_attempts,
                    used_provider_index=0,
                    fallback_reason=fallback_reason,
                ),
                "ticker": normalized_symbol,
                "interval": interval,
                "row_count": int(
                    len(fallback_history.get("history_df", empty_df))
                ),
            },
        }
        _LIVE_HISTORY_REQUEST_CACHE[history_cache_key] = _clone_live_response(response)
        return response

    dataset_df, dataset_meta = load_market_dataset(
        canonical_source,
        uploaded_df,
        sample_path=sample_path,
    )

    if dataset_df.empty:
        return {
            "ok": False,
            "status": "empty"
            if dataset_meta.get("provider_status") != "not_configured"
            else "error",
            "error_message": dataset_meta.get("message", "当前没有可用的市场历史数据。"),
            "history_df": empty_df,
            "meta": {**dataset_meta, "ticker": normalized_symbol, "interval": interval},
        }

    start_ts = pd.to_datetime(start, errors="coerce")
    end_ts = pd.to_datetime(end, errors="coerce")
    if not normalized_symbol:
        return {
            "ok": False,
            "status": "empty",
            "error_message": "当前还没有提供有效股票代码。",
            "history_df": empty_df,
            "meta": {**dataset_meta, "ticker": normalized_symbol, "interval": interval},
        }

    filtered_df = dataset_df[dataset_df["Ticker"] == normalized_symbol].copy()
    if not pd.isna(start_ts):
        filtered_df = filtered_df[filtered_df["Date"] >= start_ts]
    if not pd.isna(end_ts):
        filtered_df = filtered_df[filtered_df["Date"] <= end_ts]

    if filtered_df.empty:
        return {
            "ok": False,
            "status": "empty",
            "error_message": "当前股票在选定日期区间内没有可用历史数据。",
            "history_df": empty_df,
            "meta": {
                **dataset_meta,
                "ticker": normalized_symbol,
                "interval": interval,
                "row_count": 0,
            },
        }

    history_df = filtered_df[["Date", "Open", "High", "Low", "Close", "Volume"]].reset_index(drop=True)
    return {
        "ok": True,
        "status": "ok",
        "error_message": "",
        "history_df": history_df,
        "meta": {
            **dataset_meta,
            "ticker": normalized_symbol,
            "interval": interval,
            "row_count": int(len(history_df)),
            "latest_date": history_df["Date"].max().isoformat(),
        },
    }


def get_market_snapshot(
    symbols,
    data_source: str = "主数据源",
    uploaded_df: pd.DataFrame | None = None,
    as_of_date=None,
    *,
    sample_path: str = DEFAULT_SAMPLE_DATA_PATH,
    refresh_token=None,
    fallback_reason: str = "",
    requested_source_mode: str | None = None,
):
    normalized_symbols = normalize_market_symbols(symbols)
    canonical_source = normalize_market_data_source(data_source)
    empty_df = pd.DataFrame(
        columns=[
            "股票代码",
            "最新日期",
            "最新价",
            "前收",
            "涨跌幅",
            "日内振幅",
            "成交量",
            "相对20日均量",
            "数据状态",
        ]
    )

    if not normalized_symbols:
        return {
            "ok": False,
            "status": "empty",
            "error_message": "当前还没有提供可用于快照的股票代码。",
            "snapshot_df": empty_df,
            "meta": _build_source_meta(
                source_mode=canonical_source,
                source_label="当前无可用数据源",
                provider_status="empty",
                message="当前还没有提供可用于快照的股票代码。",
                fetched_at_ts=time.time(),
            ),
        }

    if canonical_source == PRIMARY_WORKFLOW_SOURCE:
        return get_market_snapshot(
            normalized_symbols,
            data_source=RESILIENT_LIVE_MONITOR_SOURCE,
            uploaded_df=uploaded_df,
            as_of_date=as_of_date,
            sample_path=sample_path,
            refresh_token=refresh_token,
            fallback_reason=fallback_reason,
            requested_source_mode=PRIMARY_WORKFLOW_SOURCE,
        )

    if canonical_source in [RESILIENT_LIVE_MONITOR_SOURCE, TENCENT_QUOTE_LIVE_SOURCE]:
        request_cache_key = (
            canonical_source,
            tuple(normalized_symbols),
            str(as_of_date or ""),
            str(refresh_token or ""),
            "snapshot_request",
        )
        if request_cache_key in _LIVE_SNAPSHOT_REQUEST_CACHE:
            return _clone_live_response(_LIVE_SNAPSHOT_REQUEST_CACHE[request_cache_key])

        provider_chain = _build_live_provider_chain(normalized_symbols, canonical_source)
        provider_attempts = []
        direct_success_response = None
        direct_success_provider_index = 0
        fallback_reason_text = str(fallback_reason or "").strip()

        for provider_index, provider_mode in enumerate(provider_chain):
            provider_response = _execute_live_snapshot_provider(
                provider_mode,
                normalized_symbols,
                as_of_date=as_of_date,
                refresh_token=refresh_token,
                requested_source_mode=requested_source_mode or canonical_source,
                allow_cached_fallback=False,
            )
            provider_attempts.append(
                _build_provider_attempt_entry(
                    provider_mode,
                    provider_response,
                    "主源" if provider_index == 0 else "次源",
                    "直连尝试",
                )
            )
            if provider_response.get("ok") and not provider_response.get("snapshot_df", empty_df).empty:
                direct_success_response = provider_response
                direct_success_provider_index = provider_index
                break
            if not fallback_reason_text:
                fallback_reason_text = (
                    provider_response.get("error_message")
                    or provider_response.get("meta", {}).get("message", "")
                )

        if direct_success_response is not None:
            direct_success_response["meta"] = {
                **direct_success_response.get("meta", {}),
                **_compose_resilient_live_meta(
                    direct_success_response.get("meta", {}),
                    requested_source_mode=requested_source_mode or canonical_source,
                    provider_chain=provider_chain,
                    provider_attempts=provider_attempts,
                    used_provider_index=direct_success_provider_index,
                    fallback_reason=fallback_reason_text,
                ),
                "requested_count": len(normalized_symbols),
                "valid_symbol_count": int(
                    len(
                        direct_success_response["snapshot_df"][
                            direct_success_response["snapshot_df"]["数据状态"] != "无有效行情"
                        ]
                    )
                ),
                "invalid_symbol_count": int(
                    (direct_success_response["snapshot_df"]["数据状态"] == "无有效行情").sum()
                ),
            }
            _LIVE_SNAPSHOT_REQUEST_CACHE[request_cache_key] = _clone_live_response(
                direct_success_response
            )
            return direct_success_response

        cached_success_response = None
        cached_success_provider_index = 0
        for provider_index, provider_mode in enumerate(provider_chain):
            provider_response = _execute_live_snapshot_provider(
                provider_mode,
                normalized_symbols,
                as_of_date=as_of_date,
                refresh_token=refresh_token,
                requested_source_mode=requested_source_mode or canonical_source,
                allow_cached_fallback=True,
            )
            provider_attempts.append(
                _build_provider_attempt_entry(
                    provider_mode,
                    provider_response,
                    "主源" if provider_index == 0 else "次源",
                    "缓存回退",
                )
            )
            if (
                provider_response.get("ok")
                and not provider_response.get("snapshot_df", empty_df).empty
                and bool(provider_response.get("meta", {}).get("fallback_active", False))
            ):
                cached_success_response = provider_response
                cached_success_provider_index = provider_index
                break
            if not fallback_reason_text:
                fallback_reason_text = (
                    provider_response.get("error_message")
                    or provider_response.get("meta", {}).get("message", "")
                )

        if cached_success_response is not None:
            cached_success_response["meta"] = {
                **cached_success_response.get("meta", {}),
                **_compose_resilient_live_meta(
                    cached_success_response.get("meta", {}),
                    requested_source_mode=requested_source_mode or canonical_source,
                    provider_chain=provider_chain,
                    provider_attempts=provider_attempts,
                    used_provider_index=cached_success_provider_index,
                    fallback_reason=fallback_reason_text,
                ),
                "requested_count": len(normalized_symbols),
                "valid_symbol_count": int(
                    len(
                        cached_success_response["snapshot_df"][
                            cached_success_response["snapshot_df"]["数据状态"] != "无有效行情"
                        ]
                    )
                ),
                "invalid_symbol_count": int(
                    (cached_success_response["snapshot_df"]["数据状态"] == "无有效行情").sum()
                ),
            }
            _LIVE_SNAPSHOT_REQUEST_CACHE[request_cache_key] = _clone_live_response(
                cached_success_response
            )
            return cached_success_response

        fallback_source = _resolve_live_fallback_source(uploaded_df)
        fallback_response = _fallback_snapshot_response(
            normalized_symbols,
            fallback_source=fallback_source,
            uploaded_df=uploaded_df,
            sample_path=sample_path,
            fallback_reason=(
                fallback_reason_text
                or f"{get_market_source_label(canonical_source)} 当前不可用。"
            ),
            requested_source_mode=requested_source_mode or canonical_source,
        )
        fallback_meta = dict(fallback_response.get("meta", {}))
        fallback_response["meta"] = {
            **fallback_meta,
            **_compose_resilient_live_meta(
                fallback_meta,
                requested_source_mode=requested_source_mode or canonical_source,
                provider_chain=provider_chain,
                provider_attempts=provider_attempts,
                used_provider_index=len(provider_chain) - 1,
                fallback_reason=fallback_reason_text,
            ),
        }
        fallback_response["error_message"] = fallback_reason_text
        _LIVE_SNAPSHOT_REQUEST_CACHE[request_cache_key] = _clone_live_response(
            fallback_response
        )
        return fallback_response

    dataset_df, dataset_meta = load_market_dataset(
        canonical_source,
        uploaded_df,
        sample_path=sample_path,
    )

    if dataset_df.empty:
        return {
            "ok": False,
            "status": "empty"
            if dataset_meta.get("provider_status") != "not_configured"
            else "error",
            "error_message": dataset_meta.get("message", "当前没有可用于快照的市场数据。"),
            "snapshot_df": empty_df,
            "meta": {**dataset_meta, "requested_count": len(normalized_symbols)},
        }

    as_of_ts = pd.to_datetime(as_of_date, errors="coerce")
    if not pd.isna(as_of_ts):
        working_df = dataset_df[dataset_df["Date"] <= as_of_ts].copy()
    else:
        working_df = dataset_df.copy()

    source_latest_date = working_df["Date"].max() if not working_df.empty else pd.NaT
    snapshot_rows = []

    for symbol in normalized_symbols:
        ticker_df = working_df[working_df["Ticker"] == symbol].copy()
        if ticker_df.empty:
            snapshot_rows.append(
                {
                    "股票代码": symbol,
                    "最新日期": pd.NA,
                    "最新价": pd.NA,
                    "前收": pd.NA,
                    "涨跌幅": pd.NA,
                    "日内振幅": pd.NA,
                    "成交量": pd.NA,
                    "相对20日均量": pd.NA,
                    "数据状态": "无有效行情",
                }
            )
            continue

        latest_row = ticker_df.iloc[-1]
        previous_close = ticker_df.iloc[-2]["Close"] if len(ticker_df) >= 2 else pd.NA
        volume_avg_20 = ticker_df["Volume"].tail(20).mean() if "Volume" in ticker_df else pd.NA

        if pd.isna(previous_close) or previous_close == 0:
            change_pct = pd.NA
        else:
            change_pct = latest_row["Close"] / previous_close - 1

        if pd.isna(latest_row["Low"]) or latest_row["Low"] == 0 or pd.isna(latest_row["High"]):
            intraday_range_pct = pd.NA
        else:
            intraday_range_pct = latest_row["High"] / latest_row["Low"] - 1

        if pd.isna(volume_avg_20) or volume_avg_20 == 0 or pd.isna(latest_row["Volume"]):
            volume_ratio_20 = pd.NA
        else:
            volume_ratio_20 = latest_row["Volume"] / volume_avg_20 - 1

        snapshot_rows.append(
            {
                "股票代码": symbol,
                "最新日期": latest_row["Date"],
                "最新价": latest_row["Close"],
                "前收": previous_close,
                "涨跌幅": change_pct,
                "日内振幅": intraday_range_pct,
                "成交量": latest_row["Volume"],
                "相对20日均量": volume_ratio_20,
                "数据状态": "样本有限" if len(ticker_df) < 2 else "可用",
            }
        )

    snapshot_df = pd.DataFrame(snapshot_rows)
    valid_snapshot_df = snapshot_df[snapshot_df["数据状态"] != "无有效行情"].copy()
    latest_available_date = (
        valid_snapshot_df["最新日期"].max()
        if not valid_snapshot_df.empty and "最新日期" in valid_snapshot_df.columns
        else source_latest_date
    )

    return {
        "ok": not valid_snapshot_df.empty,
        "status": "ok" if not valid_snapshot_df.empty else "empty",
        "error_message": ""
        if not valid_snapshot_df.empty
        else "当前请求股票里还没有形成可用的市场快照。",
        "snapshot_df": snapshot_df,
        "meta": {
            **dataset_meta,
            "requested_count": len(normalized_symbols),
            "valid_symbol_count": int(len(valid_snapshot_df)),
            "invalid_symbol_count": int((snapshot_df["数据状态"] == "无有效行情").sum()),
            "latest_available_date": latest_available_date.isoformat()
            if not pd.isna(latest_available_date)
            else "",
            "latest_available_date_text": latest_available_date.strftime("%Y-%m-%d")
            if not pd.isna(latest_available_date)
            else "当前无更新",
        },
    }


def get_watchlist_quotes(
    symbols,
    data_source: str = "主数据源",
    uploaded_df: pd.DataFrame | None = None,
    as_of_date=None,
    *,
    sample_path: str = DEFAULT_SAMPLE_DATA_PATH,
    refresh_token=None,
    requested_source_mode: str | None = None,
):
    return get_market_snapshot(
        symbols=symbols,
        data_source=data_source,
        uploaded_df=uploaded_df,
        as_of_date=as_of_date,
        sample_path=sample_path,
        refresh_token=refresh_token,
        requested_source_mode=requested_source_mode,
    )
