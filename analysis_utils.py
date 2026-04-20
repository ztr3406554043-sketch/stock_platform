import math
import time
from dataclasses import asdict, dataclass, field
import pandas as pd
from itertools import product
import re
import streamlit as st
from features import (
    FEATURE_COLUMNS,
    FEATURE_GROUPS,
    add_features,
    get_feature_columns_for_groups,
    normalize_feature_group_selection,
    prepare_model_data,
)
from market_data import (
    PRIMARY_WORKFLOW_SOURCE,
    PRIMARY_WORKFLOW_SOURCE_LABEL,
    build_workflow_data_source_summary,
    get_filtered_market_dataframe,
    RESILIENT_LIVE_MONITOR_SOURCE,
    TENCENT_QUOTE_LIVE_SOURCE,
    get_market_source_label,
    get_market_snapshot,
    get_watchlist_quotes,
    normalize_market_data_source,
    normalize_market_symbols,
    normalize_monitor_refresh_interval,
)
from model import MODEL_NAMES, train_model
from research_utils import (
    build_candidate_manual_review_gate,
    build_candidate_pool_change_attribution_summary,
    build_candidate_pool_history_run,
    build_candidate_pool_history_summary,
    build_monitoring_semantic_summary,
    build_research_semantic_summary,
    build_manual_decision_log_history_summary,
    create_pipeline_result_contract,
    merge_semantic_summary_fields,
)

EXPERIMENT_COST_PRESETS = {
    "低成本": {"trade_cost_pct": 0.05, "slippage_pct": 0.02},
    "中成本": {"trade_cost_pct": 0.10, "slippage_pct": 0.05},
    "高成本": {"trade_cost_pct": 0.20, "slippage_pct": 0.10},
}
MAX_EXPERIMENTS = 12
MAX_CROSS_SECTIONAL_TICKERS = 15
BROAD_VALIDATION_TICKER_LIMIT = 30
POSTERIOR_VALIDATION_HORIZONS = [5, 10, 20]
MAX_WORKFLOW_REPLAY_DATES = 8
MONITOR_PRIORITY_MOVE_ALERT_THRESHOLD = 0.03
MONITOR_WATCHLIST_MOVE_ALERT_THRESHOLD = 0.05
MAX_MONITOR_ALERT_LOGS = 20
MAX_NOTIFICATION_CENTER_FEED = 8
ALERT_SEVERITY_LABELS = {
    "高优先级": "警示",
    "warning": "警示",
    "警示": "警示",
    "关注": "关注",
    "attention": "关注",
    "提示": "信息",
    "info": "信息",
    "信息": "信息",
}
ALERT_SEVERITY_RANK = {"警示": 0, "关注": 1, "信息": 2}
ALERT_DEFAULT_COOLDOWN_SECONDS = {"警示": 60, "关注": 180, "信息": 300}
ALERT_TYPE_GROUP_LABELS = {
    "新进候选池": "候选层变化",
    "新进观察池": "候选层变化",
    "观察 → 候选": "候选层变化",
    "候选 → 观察": "候选层变化",
    "离开监控主层": "候选层变化",
    "离开当前 watchlist": "候选层变化",
    "进入可人工复核": "人工复核门变化",
    "人工复核门转弱": "人工复核门变化",
    "谨慎复核 → 暂缓": "人工复核门变化",
    "优先关注股票变化": "优先股票变化",
    "优先股票波动放大": "优先股票变化",
    "watchlist 波动放大": "风险 / 规则 / 场景变化",
    "风险提示增强": "风险 / 规则 / 场景变化",
    "领先规则变化": "风险 / 规则 / 场景变化",
    "当前场景变化": "风险 / 规则 / 场景变化",
    "数据时效变化": "数据质量 / freshness / fallback 变化",
    "监控源触发回退": "数据质量 / freshness / fallback 变化",
    "监控源恢复可用": "数据质量 / freshness / fallback 变化",
    "监控源切换": "数据质量 / freshness / fallback 变化",
    "provider 状态变化": "数据质量 / freshness / fallback 变化",
    "provider 恢复": "数据质量 / freshness / fallback 变化",
    "最新更新偏旧": "数据质量 / freshness / fallback 变化",
}
ALERT_TYPE_COOLDOWN_SECONDS = {
    "watchlist 波动放大": 300,
    "优先股票波动放大": 180,
    "监控源触发回退": 300,
    "监控源恢复可用": 180,
    "监控源切换": 180,
    "provider 状态变化": 180,
    "provider 恢复": 180,
    "数据时效变化": 180,
    "最新更新偏旧": 300,
}
CANDIDATE_RULE_PRESETS = {
    "严格": {
        "min_excess_return": 0.03,
        "min_win_rate": 0.58,
        "min_positive_window_count": 2,
        "max_drawdown": -0.12,
        "rank_ratio": 0.2,
        "candidate_min_core_pass_count": 4,
        "watch_min_core_pass_count": 2,
        "require_positive_robustness_for_candidate": True,
        "allow_watch_on_near_flat_excess": False,
        "block_severe_drawdown": True,
        "review_min_consistency_score": 58,
        "review_require_positive_window_support": True,
        "review_defer_on_recent_downgrade": True,
        "review_settings_sensitive_penalty": True,
        "review_drawdown_caution_threshold": -0.15,
        "preferred_holding_horizon": 5,
        "holding_rule_label": "短持确认",
        "review_rule_label": "偏严格复核",
        "risk_rule_label": "回撤约束较强",
        "rule_group_label": "候选池分层规则",
        "preset_summary": "偏严格地收紧候选层门槛，更重视短期确认、稳健性支持和回撤约束。",
    },
    "中性": {
        "min_excess_return": 0.00,
        "min_win_rate": 0.55,
        "min_positive_window_count": 1,
        "max_drawdown": -0.18,
        "rank_ratio": 0.3,
        "candidate_min_core_pass_count": 4,
        "watch_min_core_pass_count": 2,
        "require_positive_robustness_for_candidate": False,
        "allow_watch_on_near_flat_excess": True,
        "block_severe_drawdown": True,
        "review_min_consistency_score": 55,
        "review_require_positive_window_support": False,
        "review_defer_on_recent_downgrade": False,
        "review_settings_sensitive_penalty": True,
        "review_drawdown_caution_threshold": -0.18,
        "preferred_holding_horizon": 10,
        "holding_rule_label": "平衡持有",
        "review_rule_label": "平衡复核",
        "risk_rule_label": "标准风险闸",
        "rule_group_label": "候选池分层规则",
        "preset_summary": "作为基线规则，在候选覆盖、人工复核要求和风险闸门之间保持中间平衡。",
    },
    "宽松": {
        "min_excess_return": -0.01,
        "min_win_rate": 0.50,
        "min_positive_window_count": 0,
        "max_drawdown": -0.25,
        "rank_ratio": 0.5,
        "candidate_min_core_pass_count": 3,
        "watch_min_core_pass_count": 2,
        "require_positive_robustness_for_candidate": False,
        "allow_watch_on_near_flat_excess": True,
        "block_severe_drawdown": False,
        "review_min_consistency_score": 50,
        "review_require_positive_window_support": False,
        "review_defer_on_recent_downgrade": False,
        "review_settings_sensitive_penalty": False,
        "review_drawdown_caution_threshold": -0.22,
        "preferred_holding_horizon": 10,
        "holding_rule_label": "平衡持有",
        "review_rule_label": "偏宽松复核",
        "risk_rule_label": "宽松风险闸",
        "rule_group_label": "候选池分层规则",
        "preset_summary": "更重视覆盖范围，候选池和观察池通常都会更宽，需要后续人工复核承担更多筛选责任。",
    },
    "一致性优先": {
        "min_excess_return": 0.00,
        "min_win_rate": 0.55,
        "min_positive_window_count": 1,
        "max_drawdown": -0.18,
        "rank_ratio": 0.28,
        "candidate_min_core_pass_count": 4,
        "watch_min_core_pass_count": 2,
        "require_positive_robustness_for_candidate": True,
        "allow_watch_on_near_flat_excess": True,
        "block_severe_drawdown": True,
        "review_min_consistency_score": 65,
        "review_require_positive_window_support": True,
        "review_defer_on_recent_downgrade": True,
        "review_settings_sensitive_penalty": True,
        "review_drawdown_caution_threshold": -0.16,
        "preferred_holding_horizon": 10,
        "holding_rule_label": "平衡持有",
        "review_rule_label": "一致性优先",
        "risk_rule_label": "降级惩罚更强",
        "rule_group_label": "人工复核门规则",
        "preset_summary": "更强调历史一致性、近期未降级和稳健性支持，适合把人工注意力集中在更稳定的名字上。",
    },
    "风险优先": {
        "min_excess_return": 0.00,
        "min_win_rate": 0.56,
        "min_positive_window_count": 1,
        "max_drawdown": -0.12,
        "rank_ratio": 0.28,
        "candidate_min_core_pass_count": 4,
        "watch_min_core_pass_count": 2,
        "require_positive_robustness_for_candidate": True,
        "allow_watch_on_near_flat_excess": False,
        "block_severe_drawdown": True,
        "review_min_consistency_score": 58,
        "review_require_positive_window_support": True,
        "review_defer_on_recent_downgrade": True,
        "review_settings_sensitive_penalty": True,
        "review_drawdown_caution_threshold": -0.12,
        "preferred_holding_horizon": 5,
        "holding_rule_label": "短持风控",
        "review_rule_label": "风险优先复核",
        "risk_rule_label": "强回撤闸门",
        "rule_group_label": "风险闸门规则",
        "preset_summary": "更强调回撤控制、近期降级惩罚和更快确认，适合偏防守的候选筛查与复核。",
    },
    "延伸持有": {
        "min_excess_return": 0.01,
        "min_win_rate": 0.55,
        "min_positive_window_count": 2,
        "max_drawdown": -0.16,
        "rank_ratio": 0.3,
        "candidate_min_core_pass_count": 4,
        "watch_min_core_pass_count": 2,
        "require_positive_robustness_for_candidate": True,
        "allow_watch_on_near_flat_excess": False,
        "block_severe_drawdown": True,
        "review_min_consistency_score": 60,
        "review_require_positive_window_support": True,
        "review_defer_on_recent_downgrade": False,
        "review_settings_sensitive_penalty": True,
        "review_drawdown_caution_threshold": -0.18,
        "preferred_holding_horizon": 20,
        "holding_rule_label": "延伸持有",
        "review_rule_label": "延伸确认复核",
        "risk_rule_label": "证据优先风险闸",
        "rule_group_label": "持有/退出规则",
        "preset_summary": "更强调多窗口持续正向支持，倾向比较 20 日后验表现，适合观察较长一点的持有延续性。",
    },
}
DEFAULT_CANDIDATE_RULE_PRESET = "中性"
RULE_PRESET_COMPARISON_ORDER = [
    "严格",
    "中性",
    "宽松",
    "一致性优先",
    "风险优先",
    "延伸持有",
]

__all__ = [
    "build_candidate_pipeline_request",
    "build_manual_decision_review_request",
    "build_multi_stock_research_request",
    "build_posterior_validation_request",
    "build_replay_workflow_request",
    "build_workspace_research_request",
    "run_candidate_pipeline",
    "run_manual_decision_review",
    "run_multi_stock_research",
    "run_posterior_validation",
    "run_replay_workflow",
    "run_single_stock_research",
    "run_workspace_research",
]


@dataclass
class ResearchRequest:
    data_source: str = "主数据源"
    ticker: str = ""
    ticker_list: list = field(default_factory=list)
    start_date: object = None
    end_date: object = None
    feature_columns: list = field(default_factory=list)
    selected_feature_columns: list = field(default_factory=list)
    selected_feature_groups: list = field(default_factory=list)
    uploaded_df: object = None
    summary_df: object = None
    meta: dict = field(default_factory=dict)
    primary_model_name: str = ""
    primary_strategy_mode: str = "long_short"
    primary_strategy_label: str = "Long/Short"
    trade_cost_rate: float = 0.0
    slippage_rate: float = 0.0
    robustness_window_count: int = 3
    robustness_validation_mode: str = "固定滚动窗口"
    validation_mode: str = "固定滚动窗口"
    experiment_strategy_modes: list = field(default_factory=list)
    experiment_model_names: list = field(default_factory=list)
    experiment_cost_levels: list = field(default_factory=list)
    experiment_window_counts: list = field(default_factory=list)
    include_model_research: bool = False
    include_feature_research: bool = False
    include_experiment_research: bool = False
    ranking_metric: object = None
    ranking_top_n: object = "全部"
    ranking_sort_ascending: bool = False


@dataclass
class CandidateRuleConfig:
    min_excess_return: float = 0.0
    min_win_rate: float = 0.55
    min_positive_window_count: int = 1
    max_drawdown: float = -0.18
    max_rank_position: int = 1
    candidate_min_core_pass_count: int = 4
    watch_min_core_pass_count: int = 2
    require_positive_robustness_for_candidate: bool = False
    allow_watch_on_near_flat_excess: bool = True
    block_severe_drawdown: bool = True
    review_min_consistency_score: int = 55
    review_require_positive_window_support: bool = False
    review_defer_on_recent_downgrade: bool = False
    review_settings_sensitive_penalty: bool = True
    review_drawdown_caution_threshold: float = -0.18
    preferred_holding_horizon: int = 10
    holding_rule_label: str = "平衡持有"
    review_rule_label: str = "平衡复核"
    risk_rule_label: str = "标准风险闸"
    rule_group_label: str = "候选池分层规则"
    preset_summary: str = ""


@dataclass
class ReplayConfig:
    data_source: str = "主数据源"
    uploaded_df: object = None
    ticker_list: list = field(default_factory=list)
    start_date: object = None
    end_date: object = None
    primary_model_name: str = ""
    primary_strategy_mode: str = "long_short"
    primary_strategy_label: str = "Long/Short"
    trade_cost_rate: float = 0.0
    slippage_rate: float = 0.0
    robustness_window_count: int = 3
    validation_mode: str = "固定滚动窗口"
    feature_columns: list = field(default_factory=list)
    selected_ranking_metric: str = "成本后超额收益"
    ranking_sort_ascending: bool = False
    current_rule_preset: str = "中性"
    current_rule_config: dict = field(default_factory=dict)
    replay_step: int = 10
    max_replay_dates: int = MAX_WORKFLOW_REPLAY_DATES
    horizons: list = field(default_factory=lambda: list(POSTERIOR_VALIDATION_HORIZONS))


RULE_CONFIG_FLOAT_KEYS = [
    "min_excess_return",
    "min_win_rate",
    "max_drawdown",
    "review_drawdown_caution_threshold",
]
RULE_CONFIG_INT_KEYS = [
    "min_positive_window_count",
    "max_rank_position",
    "candidate_min_core_pass_count",
    "watch_min_core_pass_count",
    "review_min_consistency_score",
    "preferred_holding_horizon",
]
RULE_CONFIG_BOOL_KEYS = [
    "require_positive_robustness_for_candidate",
    "allow_watch_on_near_flat_excess",
    "block_severe_drawdown",
    "review_require_positive_window_support",
    "review_defer_on_recent_downgrade",
    "review_settings_sensitive_penalty",
]
RULE_CONFIG_MATCH_KEYS = RULE_CONFIG_FLOAT_KEYS + RULE_CONFIG_INT_KEYS + RULE_CONFIG_BOOL_KEYS


def get_candidate_rule_preset_metadata(preset_name):
    preset = CANDIDATE_RULE_PRESETS.get(preset_name, {})
    return {
        "holding_rule_label": str(preset.get("holding_rule_label", "平衡持有")),
        "review_rule_label": str(preset.get("review_rule_label", "平衡复核")),
        "risk_rule_label": str(preset.get("risk_rule_label", "标准风险闸")),
        "rule_group_label": str(preset.get("rule_group_label", "候选池分层规则")),
        "preset_summary": str(
            preset.get("preset_summary", "当前规则用于透明比较候选分层、人工复核门和风险闸门。")
        ),
    }


def _merge_candidate_rule_config(rule_preset=None, rule_config=None, total_count=None):
    effective_preset = (
        rule_preset
        or (dict(rule_config or {}).get("rule_preset") if isinstance(rule_config, dict) else None)
        or DEFAULT_CANDIDATE_RULE_PRESET
    )
    preset_config = dict(CANDIDATE_RULE_PRESETS.get(effective_preset, CANDIDATE_RULE_PRESETS[DEFAULT_CANDIDATE_RULE_PRESET]))
    merged_config = {key: value for key, value in preset_config.items() if key != "rank_ratio"}
    merged_config.update(dict(rule_config or {}))

    if total_count is not None and "max_rank_position" not in merged_config:
        rank_ratio = float(preset_config.get("rank_ratio", 0.3))
        merged_config["max_rank_position"] = int(
            max(1, min(total_count, max(2, math.ceil(total_count * rank_ratio))))
        )

    return effective_preset, merged_config


def build_candidate_rule_config(rule_config=None, rule_preset=None, total_count=None, **kwargs):
    rule_config = dict(rule_config or {})
    rule_config.update(kwargs)
    _, merged_config = _merge_candidate_rule_config(
        rule_preset=rule_preset,
        rule_config=rule_config,
        total_count=total_count,
    )
    return asdict(
        CandidateRuleConfig(
            min_excess_return=float(merged_config.get("min_excess_return", 0)),
            min_win_rate=float(merged_config.get("min_win_rate", 0.55)),
            min_positive_window_count=int(
                merged_config.get("min_positive_window_count", 1)
            ),
            max_drawdown=float(merged_config.get("max_drawdown", -0.18)),
            max_rank_position=max(1, int(merged_config.get("max_rank_position", 1))),
            candidate_min_core_pass_count=max(
                1, int(merged_config.get("candidate_min_core_pass_count", 4))
            ),
            watch_min_core_pass_count=max(
                1, int(merged_config.get("watch_min_core_pass_count", 2))
            ),
            require_positive_robustness_for_candidate=bool(
                merged_config.get("require_positive_robustness_for_candidate", False)
            ),
            allow_watch_on_near_flat_excess=bool(
                merged_config.get("allow_watch_on_near_flat_excess", True)
            ),
            block_severe_drawdown=bool(
                merged_config.get("block_severe_drawdown", True)
            ),
            review_min_consistency_score=max(
                0, int(merged_config.get("review_min_consistency_score", 55))
            ),
            review_require_positive_window_support=bool(
                merged_config.get("review_require_positive_window_support", False)
            ),
            review_defer_on_recent_downgrade=bool(
                merged_config.get("review_defer_on_recent_downgrade", False)
            ),
            review_settings_sensitive_penalty=bool(
                merged_config.get("review_settings_sensitive_penalty", True)
            ),
            review_drawdown_caution_threshold=float(
                merged_config.get("review_drawdown_caution_threshold", -0.18)
            ),
            preferred_holding_horizon=int(
                merged_config.get("preferred_holding_horizon", 10)
            ),
            holding_rule_label=str(
                merged_config.get("holding_rule_label", "平衡持有")
            ),
            review_rule_label=str(
                merged_config.get("review_rule_label", "平衡复核")
            ),
            risk_rule_label=str(
                merged_config.get("risk_rule_label", "标准风险闸")
            ),
            rule_group_label=str(
                merged_config.get("rule_group_label", "候选池分层规则")
            ),
            preset_summary=str(merged_config.get("preset_summary", "")),
        )
    )


def _safe_get_posterior_summary_value(source_df, system_label, tier_name, horizon, column_name):
    if not isinstance(source_df, pd.DataFrame) or source_df.empty:
        return pd.NA

    required_columns = {"分层体系", "层级", "后验天数", column_name}
    if not required_columns.issubset(set(source_df.columns)):
        return pd.NA

    matched_df = source_df[
        (source_df["分层体系"] == system_label)
        & (source_df["层级"] == tier_name)
        & (source_df["后验天数"] == horizon)
    ]
    if matched_df.empty:
        return pd.NA
    return matched_df.iloc[0][column_name]


def build_workspace_research_request(request_config=None, **kwargs):
    request_config = dict(request_config or {})
    request_config.update(kwargs)
    normalized_feature_groups = normalize_feature_group_selection(
        request_config.get("selected_feature_groups", [])
    )
    derived_feature_columns = list(
        request_config.get("feature_columns")
        or get_feature_columns_for_groups(normalized_feature_groups)
    )
    return asdict(
        ResearchRequest(
            data_source=request_config.get("data_source", "主数据源"),
            ticker=str(request_config.get("ticker", "")).strip(),
            ticker_list=list(request_config.get("ticker_list", [])),
            start_date=request_config.get("start_date"),
            end_date=request_config.get("end_date"),
            feature_columns=derived_feature_columns,
            selected_feature_columns=list(
                request_config.get(
                    "selected_feature_columns",
                    derived_feature_columns,
                )
            ),
            selected_feature_groups=normalized_feature_groups,
            uploaded_df=request_config.get("uploaded_df"),
            primary_model_name=request_config.get(
                "primary_model_name", MODEL_NAMES[0]
            ),
            primary_strategy_mode=request_config.get(
                "primary_strategy_mode", "long_short"
            ),
            primary_strategy_label=request_config.get(
                "primary_strategy_label", "Long/Short"
            ),
            trade_cost_rate=float(request_config.get("trade_cost_rate", 0)),
            slippage_rate=float(request_config.get("slippage_rate", 0)),
            robustness_window_count=int(
                request_config.get("robustness_window_count", 3)
            ),
            robustness_validation_mode=request_config.get(
                "robustness_validation_mode", "固定滚动窗口"
            ),
            experiment_strategy_modes=list(
                request_config.get("experiment_strategy_modes", [])
            ),
            experiment_model_names=list(
                request_config.get("experiment_model_names", [])
            ),
            experiment_cost_levels=list(
                request_config.get("experiment_cost_levels", [])
            ),
            experiment_window_counts=list(
                request_config.get("experiment_window_counts", [])
            ),
            include_model_research=bool(
                request_config.get("include_model_research", False)
            ),
            include_feature_research=bool(
                request_config.get("include_feature_research", False)
            ),
            include_experiment_research=bool(
                request_config.get("include_experiment_research", False)
            ),
        )
    )


def build_multi_stock_research_request(request_config=None, **kwargs):
    request_config = dict(request_config or {})
    request_config.update(kwargs)
    return asdict(
        ResearchRequest(
            data_source=request_config.get("data_source", "主数据源"),
            ticker_list=list(request_config.get("ticker_list", [])),
            summary_df=request_config.get("summary_df"),
            meta=dict(request_config.get("meta", {})),
            start_date=request_config.get("start_date"),
            end_date=request_config.get("end_date"),
            feature_columns=list(request_config.get("feature_columns", [])),
            primary_model_name=request_config.get(
                "primary_model_name", MODEL_NAMES[0]
            ),
            primary_strategy_mode=request_config.get(
                "primary_strategy_mode", "long_short"
            ),
            primary_strategy_label=request_config.get(
                "primary_strategy_label", "Long/Short"
            ),
            uploaded_df=request_config.get("uploaded_df"),
            trade_cost_rate=float(request_config.get("trade_cost_rate", 0)),
            slippage_rate=float(request_config.get("slippage_rate", 0)),
            robustness_window_count=int(
                request_config.get("robustness_window_count", 3)
            ),
            validation_mode=request_config.get("validation_mode", "固定滚动窗口"),
            ranking_metric=request_config.get("ranking_metric"),
            ranking_top_n=request_config.get("ranking_top_n", "全部"),
            ranking_sort_ascending=bool(
                request_config.get("ranking_sort_ascending", False)
            ),
        )
    )


def build_candidate_pipeline_request(pipeline_config=None, **kwargs):
    pipeline_config = dict(pipeline_config or {})
    pipeline_config.update(kwargs)
    ranking_full_df = pipeline_config.get("ranking_full_df", pd.DataFrame())
    total_count = len(ranking_full_df) if isinstance(ranking_full_df, pd.DataFrame) else None
    return {
        "summary_df": pipeline_config.get("summary_df", pd.DataFrame()),
        "ranking_full_df": ranking_full_df,
        "data_source": pipeline_config.get("data_source", "主数据源"),
        "uploaded_df": pipeline_config.get("uploaded_df"),
        "rule_config": build_candidate_rule_config(
            pipeline_config.get("rule_config", {}),
            rule_preset=pipeline_config.get("rule_preset"),
            total_count=total_count,
        ),
        "history_runs": list(pipeline_config.get("history_runs", [])),
        "record_history": bool(pipeline_config.get("record_history", False)),
        "timestamp_text": pipeline_config.get("timestamp_text", ""),
        "start_date": pipeline_config.get("start_date"),
        "end_date": pipeline_config.get("end_date"),
        "stock_pool_context": pipeline_config.get("stock_pool_context", ""),
        "model_name": pipeline_config.get("model_name", ""),
        "strategy_mode": pipeline_config.get("strategy_mode", ""),
        "transaction_cost_pct": float(pipeline_config.get("transaction_cost_pct", 0)),
        "slippage_pct": float(pipeline_config.get("slippage_pct", 0)),
        "rule_preset": pipeline_config.get("rule_preset", "当前无"),
        "max_history_runs": int(pipeline_config.get("max_history_runs", 10)),
    }


def build_posterior_validation_request(validation_config=None, **kwargs):
    validation_config = dict(validation_config or {})
    validation_config.update(kwargs)
    return {
        "candidate_df": validation_config.get("candidate_df", pd.DataFrame()),
        "review_summary_df": validation_config.get(
            "review_summary_df", pd.DataFrame()
        ),
        "data_source": validation_config.get("data_source", "主数据源"),
        "uploaded_df": validation_config.get("uploaded_df"),
        "start_date": validation_config.get("start_date"),
        "end_date": validation_config.get("end_date"),
        "horizons": list(
            validation_config.get("horizons", POSTERIOR_VALIDATION_HORIZONS)
        ),
        "rule_config": build_candidate_rule_config(
            validation_config.get("rule_config", {}),
            rule_preset=validation_config.get("rule_preset"),
        ),
    }


def build_replay_workflow_request(replay_config=None, **kwargs):
    replay_config = dict(replay_config or {})
    replay_config.update(kwargs)
    return asdict(
        ReplayConfig(
            data_source=replay_config.get("data_source", "主数据源"),
            uploaded_df=replay_config.get("uploaded_df"),
            ticker_list=list(replay_config.get("ticker_list", [])),
            start_date=replay_config.get("start_date"),
            end_date=replay_config.get("end_date"),
            primary_model_name=replay_config.get(
                "primary_model_name", MODEL_NAMES[0]
            ),
            primary_strategy_mode=replay_config.get(
                "primary_strategy_mode", "long_short"
            ),
            primary_strategy_label=replay_config.get(
                "primary_strategy_label", "Long/Short"
            ),
            trade_cost_rate=float(replay_config.get("trade_cost_rate", 0)),
            slippage_rate=float(replay_config.get("slippage_rate", 0)),
            robustness_window_count=int(
                replay_config.get("robustness_window_count", 3)
            ),
            validation_mode=replay_config.get("validation_mode", "固定滚动窗口"),
            feature_columns=list(replay_config.get("feature_columns", [])),
            selected_ranking_metric=replay_config.get(
                "selected_ranking_metric", "成本后超额收益"
            ),
            ranking_sort_ascending=bool(
                replay_config.get("ranking_sort_ascending", False)
            ),
            current_rule_preset=replay_config.get("current_rule_preset", "中性"),
            current_rule_config=build_candidate_rule_config(
                replay_config.get("current_rule_config", {}),
                rule_preset=replay_config.get("current_rule_preset", DEFAULT_CANDIDATE_RULE_PRESET),
                total_count=len(list(replay_config.get("ticker_list", []))) or None,
            ),
            replay_step=int(replay_config.get("replay_step", 10)),
            max_replay_dates=int(
                replay_config.get("max_replay_dates", MAX_WORKFLOW_REPLAY_DATES)
            ),
            horizons=list(
                replay_config.get("horizons", POSTERIOR_VALIDATION_HORIZONS)
            ),
        )
    )


def build_manual_decision_review_request(review_config=None, **kwargs):
    review_config = dict(review_config or {})
    review_config.update(kwargs)
    return {
        "log_records": list(review_config.get("log_records", [])),
        "uploaded_df": review_config.get("uploaded_df"),
        "horizons": list(review_config.get("horizons", POSTERIOR_VALIDATION_HORIZONS)),
    }


def _build_research_source_summary(data_source, uploaded_df=None):
    source_summary = build_workflow_data_source_summary(data_source, uploaded_df)
    return {
        "data_source": data_source,
        "data_source_label": source_summary.get("requested_source_label", PRIMARY_WORKFLOW_SOURCE_LABEL),
        "data_source_role_label": source_summary.get("workflow_role_label", "当前无"),
        "data_source_mode_label": source_summary.get("workflow_mode_label", "当前无"),
        "historical_input_label": source_summary.get("active_historical_source_label", "当前无"),
        "data_source_fallback_active": bool(source_summary.get("fallback_active", False)),
        "data_source_fallback_reason": source_summary.get("fallback_reason", ""),
        "data_source_summary_text": source_summary.get("summary_text", "当前数据源摘要仍有限。"),
        "data_source_operational_text": source_summary.get("operational_text", "当前运营读法仍有限。"),
        "data_source_historical_text": source_summary.get("historical_text", "当前历史输入读法仍有限。"),
        "data_source_transparency_text": source_summary.get(
            "transparency_text",
            "当前数据源透明说明仍有限。",
        ),
        "is_operational_mode": bool(source_summary.get("is_operational_mode", False)),
        "is_demo_mode": bool(source_summary.get("is_demo_mode", False)),
    }


def format_metric_value_or_fallback(value, format_type="percent", fallback="当前无有效值"):
    if pd.isna(value):
        return fallback

    if format_type == "percent":
        return f"{value:.2%}"
    if format_type == "integer":
        return str(int(value))

    return str(value)


def count_multi_stock_input_items(raw_text):
    if not raw_text:
        return 0

    return len(
        [item.strip() for item in re.split(r"[\s,，;；]+", str(raw_text)) if item.strip()]
    )


def parse_multi_stock_codes(raw_text):
    if not raw_text:
        return [], []

    raw_items = re.split(r"[\s,，;；]+", str(raw_text))
    valid_tickers = []
    invalid_tickers = []
    seen_tickers = set()

    for raw_item in raw_items:
        ticker_text = raw_item.strip().replace(".0", "")
        if not ticker_text:
            continue

        if ticker_text.isdigit() and 1 <= len(ticker_text) <= 6:
            normalized_ticker = ticker_text.zfill(6)
            if normalized_ticker not in seen_tickers:
                seen_tickers.add(normalized_ticker)
                valid_tickers.append(normalized_ticker)
        else:
            invalid_tickers.append(raw_item.strip())

    return valid_tickers, invalid_tickers


def get_valid_metric_df(dataframe, required_columns):
    valid_df = dataframe.copy()

    for column_name in required_columns:
        if column_name not in valid_df.columns:
            return valid_df.iloc[0:0].copy()
        valid_df = valid_df[valid_df[column_name].notna()]

    return valid_df.copy()


def safe_metric_row(dataframe, column_name, how="max"):
    valid_df = get_valid_metric_df(dataframe, [column_name])
    if valid_df.empty:
        return None

    row_index = valid_df[column_name].idxmax() if how == "max" else valid_df[column_name].idxmin()
    return valid_df.loc[row_index]


def safe_metric_sorted_df(dataframe, columns, ascending):
    if isinstance(columns, str):
        columns = [columns]

    valid_df = get_valid_metric_df(dataframe, columns)
    if valid_df.empty:
        return valid_df

    return valid_df.sort_values(columns, ascending=ascending).copy()


def safe_metric_spread(dataframe, column_name):
    valid_df = get_valid_metric_df(dataframe, [column_name])
    if valid_df.empty:
        return pd.NA

    return valid_df[column_name].max() - valid_df[column_name].min()


def build_focus_metric_slice(dataframe, metric_name, top_n_each_side=5):
    sorted_df = safe_metric_sorted_df(dataframe, metric_name, ascending=True)
    if sorted_df.empty or len(sorted_df) <= top_n_each_side * 2:
        return sorted_df

    bottom_slice = sorted_df.head(top_n_each_side)
    top_slice = sorted_df.tail(top_n_each_side)
    return (
        pd.concat([bottom_slice, top_slice])
        .drop_duplicates(subset=["股票代码"], keep="first")
        .copy()
    )


def get_model_short_name(model_name):
    if model_name == "Logistic Regression":
        return "LR"
    if model_name == "Random Forest":
        return "RF"
    if model_name == "Gradient Boosting":
        return "GB"
    if model_name == "Histogram Gradient Boosting":
        return "HGB"
    if model_name == "XGBoost":
        return "XGB"
    return model_name


def get_prediction_label(prediction_value):
    return "上涨" if int(prediction_value) == 1 else "下跌"


def format_model_name_list(model_names):
    if len(model_names) == 1:
        return model_names[0]
    if len(model_names) == 2:
        return f"{model_names[0]} 和 {model_names[1]}"
    return f"{'、'.join(model_names[:-1])} 和 {model_names[-1]}"


def build_model_metrics_dataframe(model_results):
    rows = []
    for model_name in MODEL_NAMES:
        if model_name not in model_results:
            continue
        result = model_results[model_name]
        rows.append(
            {
                "模型": model_name,
                "准确率": f'{result["accuracy"]:.2%}',
                "精确率": f'{result["precision"]:.2%}',
                "召回率": f'{result["recall"]:.2%}',
                "F1": f'{result["f1"]:.2%}',
                "最新预测": get_prediction_label(result["latest_prediction"]),
            }
        )
    return pd.DataFrame(rows)


def summarize_metric_leader(model_results, metric_key, metric_label, explanation_suffix):
    metric_values = {
        model_name: model_results[model_name][metric_key]
        for model_name in MODEL_NAMES
        if model_name in model_results
    }
    sorted_values = sorted(metric_values.items(), key=lambda item: item[1], reverse=True)

    best_value = sorted_values[0][1]
    best_models = [
        model_name
        for model_name, metric_value in sorted_values
        if metric_value == best_value
    ]

    if len(best_models) == len(sorted_values):
        return (
            f"当前 {format_model_name_list(best_models)} 的{metric_label}完全相同"
            f"（{best_value:.2%}），{explanation_suffix}"
        )

    leader_text = format_model_name_list(best_models)
    second_best_value = next(
        metric_value for _, metric_value in sorted_values if metric_value < best_value
    )
    gap_text = best_value - second_best_value

    if len(best_models) == 1:
        return (
            f"{leader_text} 的{metric_label}最高（{best_value:.2%}），"
            f"领先下一档 {gap_text:.2%}，{explanation_suffix}"
        )

    return (
        f"{leader_text} 目前并列拥有最高{metric_label}（{best_value:.2%}），"
        f"整体领先下一档 {gap_text:.2%}，{explanation_suffix}"
    )


def prepare_cross_sectional_summary_data(summary_df, meta):
    valid_excess_df = get_valid_metric_df(summary_df, ["成本后超额收益"])
    result_count = len(summary_df)
    working_count = meta.get("working_count", result_count)
    skipped_count = meta.get("skipped_count", 0)
    positive_count = (
        int((valid_excess_df["成本后超额收益"] > 0).sum())
        if not valid_excess_df.empty
        else 0
    )
    mean_excess = (
        valid_excess_df["成本后超额收益"].mean()
        if not valid_excess_df.empty
        else pd.NA
    )
    best_row = safe_metric_row(summary_df, "成本后超额收益", "max")
    worst_row = safe_metric_row(summary_df, "成本后超额收益", "min")
    sorted_excess_df = safe_metric_sorted_df(
        summary_df,
        "成本后超额收益",
        ascending=False,
    )
    second_row = sorted_excess_df.iloc[1] if len(sorted_excess_df) > 1 else None
    leader_gap = (
        best_row["成本后超额收益"] - second_row["成本后超额收益"]
        if best_row is not None and second_row is not None
        else pd.NA
    )
    chart_source_df = safe_metric_sorted_df(
        summary_df.copy(),
        "成本后超额收益",
        ascending=True,
    )
    chart_df = build_focus_metric_slice(
        summary_df.copy(),
        "成本后超额收益",
        top_n_each_side=4 if len(chart_source_df) > 12 else 5,
    )

    return {
        "valid_excess_df": valid_excess_df,
        "result_count": result_count,
        "working_count": working_count,
        "skipped_count": skipped_count,
        "positive_count": positive_count,
        "mean_excess": mean_excess,
        "best_row": best_row,
        "worst_row": worst_row,
        "sorted_excess_df": sorted_excess_df,
        "second_row": second_row,
        "leader_gap": leader_gap,
        "chart_source_df": chart_source_df,
        "chart_df": chart_df,
    }


def prepare_batch_ranking_data(summary_df, selected_metric, ranking_top_n, ranking_sort_ascending):
    ranking_full_df = safe_metric_sorted_df(
        summary_df,
        selected_metric,
        ascending=ranking_sort_ascending,
    ).reset_index(drop=True)

    if ranking_full_df.empty:
        return {
            "ranking_full_df": ranking_full_df,
            "ranking_display_source_df": ranking_full_df,
            "ranking_chart_df": ranking_full_df,
        }

    ranking_display_source_df = ranking_full_df.copy()
    ranking_top_n_limit = None
    if ranking_top_n == "Top 5":
        ranking_top_n_limit = 5
    elif ranking_top_n == "Top 8":
        ranking_top_n_limit = 8
    elif ranking_top_n == "Top 10":
        ranking_top_n_limit = 10

    if ranking_top_n_limit is not None:
        ranking_display_source_df = ranking_display_source_df.head(
            ranking_top_n_limit
        ).copy()

    ranking_display_source_df["排名"] = range(
        1, len(ranking_display_source_df) + 1
    )
    ranking_display_source_df["排序指标值"] = ranking_display_source_df[
        selected_metric
    ]

    ranking_chart_df = ranking_display_source_df.copy()
    if ranking_top_n == "全部" and len(ranking_chart_df) > 10:
        ranking_chart_df = ranking_chart_df.head(10).copy()
    ranking_chart_df = ranking_chart_df.sort_values(
        "排序指标值",
        ascending=True,
    ).copy()

    return {
        "ranking_full_df": ranking_full_df,
        "ranking_display_source_df": ranking_display_source_df,
        "ranking_chart_df": ranking_chart_df,
        "ranking_top_n_limit": ranking_top_n_limit,
    }


def prepare_candidate_pool_data(summary_df, ranking_full_df, rule_config=None):
    rule_config = rule_config or {}
    if summary_df.empty or ranking_full_df.empty:
        empty_df = pd.DataFrame()
        return {
            "candidate_df": empty_df,
            "candidate_display_df": empty_df,
            "summary": {
                "candidate_count": 0,
                "watch_count": 0,
                "deprioritized_count": 0,
                "leading_ticker": None,
                "lagging_ticker": None,
                "priority_ticker": None,
                "priority_reason": "当前没有形成可解释的优先跟进股票。",
                "risk_note": "当前风险提示仍有限。",
                "insufficient_count": 0,
                "tier_balance_text": "当前还没有形成可读的候选层级分布。",
                "rule_text": (
                    "核心条件看超额收益、胜率、回撤控制和排名位置；辅助条件看稳健性支持。"
                ),
                "core_rule_text": "核心条件：超额收益、胜率、回撤控制、排名位置。",
                "aux_rule_text": "辅助条件：正超额窗口数或平均超额收益带来的稳健性支持。",
            },
            "rules": {},
            "interpretation": {
                "usage_text": "当前股票池还没有形成可用的候选分层，暂时更适合先补足有效研究结果。",
                "status_text": "当前样本不足，候选池不会生成稳定的优先级分层。",
                "caution_text": "候选分层只服务于后续人工复核；当横截面结果不足时，应先扩大样本或补足有效股票。",
                "tier_text": "当前还没有形成可读的候选层级分布。",
            },
        }

    ranking_position_map = {
        row["股票代码"]: index + 1
        for index, (_, row) in enumerate(ranking_full_df.iterrows())
    }
    total_count = len(ranking_full_df)
    min_excess_return = rule_config.get("min_excess_return", 0.0)
    min_win_rate = rule_config.get("min_win_rate", 0.55)
    min_positive_window_count = int(rule_config.get("min_positive_window_count", 1))
    max_drawdown_threshold = rule_config.get("max_drawdown", -0.18)
    candidate_min_core_pass_count = max(
        1, int(rule_config.get("candidate_min_core_pass_count", 4))
    )
    watch_min_core_pass_count = max(
        1, int(rule_config.get("watch_min_core_pass_count", 2))
    )
    require_positive_robustness_for_candidate = bool(
        rule_config.get("require_positive_robustness_for_candidate", False)
    )
    allow_watch_on_near_flat_excess = bool(
        rule_config.get("allow_watch_on_near_flat_excess", True)
    )
    block_severe_drawdown = bool(rule_config.get("block_severe_drawdown", True))
    review_rule_label = str(rule_config.get("review_rule_label", "平衡复核"))
    risk_rule_label = str(rule_config.get("risk_rule_label", "标准风险闸"))
    holding_rule_label = str(rule_config.get("holding_rule_label", "平衡持有"))
    preset_summary = str(
        rule_config.get(
            "preset_summary",
            "当前规则会同时约束候选层、人工复核门和风险闸门，用于透明比较。",
        )
    )
    top_rank_limit = int(
        max(
            1,
            min(
                total_count,
                rule_config.get("max_rank_position", max(2, math.ceil(total_count * 0.3))),
            ),
        )
    )
    bottom_rank_limit = max(2, math.ceil(total_count * 0.3))

    candidate_rows = []
    insufficient_count = 0

    for _, row in summary_df.iterrows():
        ticker = row["股票代码"]
        rank_position = ranking_position_map.get(ticker, pd.NA)
        excess_return = row.get("成本后超额收益", pd.NA)
        strategy_return = row.get("成本后策略累计收益", pd.NA)
        win_rate = row.get("胜率", pd.NA)
        max_drawdown = row.get("成本后最大回撤", pd.NA)
        positive_window_count = row.get("正超额窗口数", pd.NA)
        avg_excess_return = row.get("平均超额收益", pd.NA)

        missing_core_count = sum(
            pd.isna(metric_value)
            for metric_value in [excess_return, win_rate, max_drawdown]
        )
        positive_excess = not pd.isna(excess_return) and excess_return > 0
        near_flat_excess = not pd.isna(excess_return) and excess_return > min_excess_return - 0.02
        strong_win_rate = not pd.isna(win_rate) and win_rate >= min_win_rate
        acceptable_win_rate = not pd.isna(win_rate) and win_rate >= 0.5
        controlled_drawdown = not pd.isna(max_drawdown) and max_drawdown >= max_drawdown_threshold
        severe_drawdown = not pd.isna(max_drawdown) and max_drawdown < -0.25
        top_rank = not pd.isna(rank_position) and rank_position <= top_rank_limit
        bottom_rank = not pd.isna(rank_position) and rank_position > total_count - bottom_rank_limit
        positive_robustness = (
            not pd.isna(positive_window_count)
            and positive_window_count >= min_positive_window_count
        )
        avg_excess_support = not pd.isna(avg_excess_return) and avg_excess_return > 0
        robustness_missing = pd.isna(positive_window_count) and pd.isna(avg_excess_return)
        robustness_support = positive_robustness or avg_excess_support or robustness_missing
        passes_excess = not pd.isna(excess_return) and excess_return >= min_excess_return
        passes_win_rate = not pd.isna(win_rate) and win_rate >= min_win_rate
        passes_drawdown = not pd.isna(max_drawdown) and max_drawdown >= max_drawdown_threshold
        passes_rank = top_rank

        passed_conditions = []
        failed_conditions = []
        for condition_name, passed in [
            ("超额收益", passes_excess),
            ("胜率", passes_win_rate),
            ("回撤控制", passes_drawdown),
            ("排名位置", passes_rank),
        ]:
            if passed:
                passed_conditions.append(condition_name)
            else:
                failed_conditions.append(condition_name)
        if positive_robustness:
            auxiliary_status = "稳健性支持：通过"
        elif avg_excess_support:
            auxiliary_status = "稳健性支持：平均超额收益为正"
        elif robustness_missing:
            auxiliary_status = "稳健性支持：当前无结果"
        else:
            auxiliary_status = "稳健性支持：未达"

        passed_condition_count = sum([passes_excess, passes_win_rate, passes_drawdown, passes_rank])
        candidate_robustness_ready = (
            robustness_support
            and (
                not require_positive_robustness_for_candidate
                or positive_robustness
                or avg_excess_support
            )
        )
        candidate_ready = (
            passed_condition_count >= candidate_min_core_pass_count
            and candidate_robustness_ready
            and (not block_severe_drawdown or not severe_drawdown)
        )
        watch_ready = (
            passed_condition_count >= watch_min_core_pass_count
            and (
                positive_robustness
                or avg_excess_support
                or (allow_watch_on_near_flat_excess and near_flat_excess)
                or top_rank
            )
            and (not block_severe_drawdown or not severe_drawdown or passed_condition_count >= candidate_min_core_pass_count)
        )

        if missing_core_count >= 2:
            category = "暂不考虑"
            evidence_level = "样本不足"
            rule_summary = "核心指标不足"
            support_reason = "当前可用于候选分层的核心指标仍然不足。"
            warning_reason = "请先扩大样本区间或补足有效横截面结果后再判断。"
            insufficient_count += 1
        elif candidate_ready:
            category = "候选池"
            evidence_level = "偏强"
            rule_summary = (
                f"核心条件通过 {passed_condition_count} 项，"
                f"达到当前规则要求（至少 {candidate_min_core_pass_count} 项）并进入优先跟进层"
            )
            support_parts = []
            if top_rank:
                support_parts.append(f"当前排序位于前 {top_rank_limit} 名内")
            support_parts.append(f"成本后超额收益 {excess_return:.2%}")
            support_parts.append(f"胜率 {win_rate:.2%}")
            if positive_robustness:
                support_parts.append(f"正超额窗口数 {int(positive_window_count)}")
            elif avg_excess_support:
                support_parts.append(f"平均超额收益 {avg_excess_return:.2%}")
            support_reason = "；".join(support_parts[:3]) + "。"

            warning_parts = []
            if not pd.isna(max_drawdown):
                warning_parts.append(f"当前最大回撤 {max_drawdown:.2%}")
            if block_severe_drawdown and severe_drawdown:
                warning_parts.append("当前规则会把更深回撤视为明显风险")
            if robustness_missing:
                warning_parts.append("稳健性证据仍较有限")
            elif require_positive_robustness_for_candidate and not (positive_robustness or avg_excess_support):
                warning_parts.append("当前规则更强调多窗口正向支持")
            elif not positive_robustness and not avg_excess_support:
                warning_parts.append("稳健性支持仍不充分")
            warning_reason = "；".join(warning_parts[:2]) + "。" if warning_parts else "当前仍需结合主展示股票细节进一步复核。"
        elif watch_ready:
            category = "观察池"
            evidence_level = "偏混合"
            rule_summary = (
                f"核心条件通过 {passed_condition_count} 项，"
                f"达到观察层要求（至少 {watch_min_core_pass_count} 项），当前仍需观察"
            )
            support_parts = []
            if not pd.isna(rank_position):
                support_parts.append(f"当前排序第 {int(rank_position)} 位")
            if not pd.isna(excess_return):
                support_parts.append(f"成本后超额收益 {excess_return:.2%}")
            if not pd.isna(win_rate):
                support_parts.append(f"胜率 {win_rate:.2%}")
            if positive_robustness:
                support_parts.append(f"正超额窗口数 {int(positive_window_count)}")
            support_reason = "；".join(support_parts[:3]) + "。"

            warning_parts = []
            if not positive_excess:
                warning_parts.append("当前成本后超额收益仍未明显转正")
            if not strong_win_rate and not pd.isna(win_rate):
                warning_parts.append("胜率还没有明显拉开")
            if not controlled_drawdown and not pd.isna(max_drawdown):
                warning_parts.append(f"当前回撤 {max_drawdown:.2%}")
            if block_severe_drawdown and severe_drawdown:
                warning_parts.append("当前规则对更深回撤会明显降权")
            if bottom_rank:
                warning_parts.append("当前排序仍偏后")
            warning_reason = "；".join(warning_parts[:2]) + "。" if warning_parts else "当前证据仍偏混合，适合继续观察。"
        else:
            category = "暂不考虑"
            evidence_level = "偏弱"
            rule_summary = f"核心条件仅通过 {passed_condition_count} 项"
            support_parts = []
            if not pd.isna(rank_position):
                support_parts.append(f"当前排序第 {int(rank_position)} 位")
            if not pd.isna(strategy_return):
                support_parts.append(f"策略累计收益 {strategy_return:.2%}")
            if not pd.isna(avg_excess_return) and avg_excess_return > 0:
                support_parts.append(f"平均超额收益 {avg_excess_return:.2%}")
            support_reason = "；".join(support_parts[:2]) + "。" if support_parts else "当前没有形成足够清晰的支持证据。"

            warning_parts = []
            if not pd.isna(excess_return):
                warning_parts.append(f"成本后超额收益 {excess_return:.2%}")
            if not pd.isna(win_rate) and win_rate < 0.5:
                warning_parts.append(f"胜率 {win_rate:.2%}")
            if severe_drawdown:
                warning_parts.append(f"最大回撤 {max_drawdown:.2%}")
            if not pd.isna(positive_window_count) and positive_window_count == 0:
                warning_parts.append("正超额窗口数为 0")
            warning_reason = "；".join(warning_parts[:3]) + "。" if warning_parts else "当前证据偏弱，暂时不适合优先跟进。"

        candidate_rows.append(
            {
                "股票代码": ticker,
                "候选层级": category,
                "当前排名": rank_position,
                "成本后策略累计收益": strategy_return,
                "成本后超额收益": excess_return,
                "成本后最大回撤": max_drawdown,
                "胜率": win_rate,
                "正超额窗口数": positive_window_count,
                "平均超额收益": avg_excess_return,
                "当前证据": evidence_level,
                "分层依据": rule_summary,
                "核心条件": (
                    "通过："
                    + ("、".join(passed_conditions) if passed_conditions else "暂无")
                    + "；未达："
                    + ("、".join(failed_conditions) if failed_conditions else "暂无")
                ),
                "辅助条件": auxiliary_status,
                "主要支持点": support_reason,
                "主要提醒": warning_reason,
            }
        )

    candidate_df = pd.DataFrame(candidate_rows)
    if candidate_df.empty:
        return {
            "candidate_df": candidate_df,
            "candidate_display_df": candidate_df,
            "summary": {
                "candidate_count": 0,
                "watch_count": 0,
                "deprioritized_count": 0,
                "leading_ticker": None,
                "lagging_ticker": None,
                "priority_ticker": None,
                "priority_reason": "当前没有形成可解释的优先跟进股票。",
                "risk_note": "当前风险提示仍有限。",
                "insufficient_count": insufficient_count,
                "tier_balance_text": "当前股票池不足以支撑候选分层。",
                "rule_text": "核心条件决定基础分层，辅助条件与风险闸门帮助增强或削弱当前结论。",
                "core_rule_text": (
                    f"核心条件：超额收益、胜率、回撤控制、排名位置；"
                    f" 候选层至少通过 {candidate_min_core_pass_count} 项，观察层至少通过 {watch_min_core_pass_count} 项。"
                ),
                "aux_rule_text": (
                    f"辅助条件：正超额窗口数或平均超额收益带来的稳健性支持；"
                    f" 当前人工复核风格为“{review_rule_label}”，风险闸门为“{risk_rule_label}”，持有风格为“{holding_rule_label}”。"
                ),
                "preset_summary": preset_summary,
            },
            "rules": {
                "min_excess_return": min_excess_return,
                "min_win_rate": min_win_rate,
                "min_positive_window_count": min_positive_window_count,
                "max_drawdown": max_drawdown_threshold,
                "max_rank_position": top_rank_limit,
                "candidate_min_core_pass_count": candidate_min_core_pass_count,
                "watch_min_core_pass_count": watch_min_core_pass_count,
                "require_positive_robustness_for_candidate": require_positive_robustness_for_candidate,
                "allow_watch_on_near_flat_excess": allow_watch_on_near_flat_excess,
                "block_severe_drawdown": block_severe_drawdown,
                "review_rule_label": review_rule_label,
                "risk_rule_label": risk_rule_label,
                "holding_rule_label": holding_rule_label,
                "preset_summary": preset_summary,
            },
            "interpretation": {
                "usage_text": "当前候选池还没有形成有效结果。",
                "status_text": "当前股票池不足以支撑候选分层。",
                "caution_text": "候选池分层依赖当前样本、规则设定和风险闸门，请先补足有效结果。",
                "tier_text": "当前股票池不足以支撑候选分层。",
            },
        }

    category_order = {"候选池": 0, "观察池": 1, "暂不考虑": 2}
    candidate_df["排序辅助"] = candidate_df["候选层级"].map(category_order)
    candidate_df["当前排名辅助"] = candidate_df["当前排名"].fillna(total_count + 1)
    candidate_df = candidate_df.sort_values(
        ["排序辅助", "当前排名辅助", "股票代码"],
        ascending=[True, True, True],
    ).drop(columns=["排序辅助", "当前排名辅助"]).reset_index(drop=True)

    candidate_display_df = candidate_df.copy()
    candidate_display_df["当前排名"] = candidate_display_df["当前排名"].map(
        lambda value: "-" if pd.isna(value) else int(value)
    )
    for column in [
        "成本后策略累计收益",
        "成本后超额收益",
        "成本后最大回撤",
        "胜率",
        "平均超额收益",
    ]:
        candidate_display_df[column] = candidate_display_df[column].map(
            lambda value: "-" if pd.isna(value) else f"{value:.2%}"
        )
    candidate_display_df["正超额窗口数"] = candidate_display_df["正超额窗口数"].map(
        lambda value: "-" if pd.isna(value) else int(value)
    )

    candidate_count = int((candidate_df["候选层级"] == "候选池").sum())
    watch_count = int((candidate_df["候选层级"] == "观察池").sum())
    deprioritized_count = int((candidate_df["候选层级"] == "暂不考虑").sum())
    leading_ticker = candidate_df.iloc[0]["股票代码"] if not candidate_df.empty else None
    lagging_ticker = candidate_df.iloc[-1]["股票代码"] if not candidate_df.empty else None
    priority_row = (
        candidate_df[candidate_df["候选层级"] == "候选池"].iloc[0]
        if candidate_count > 0
        else candidate_df.iloc[0]
    )
    priority_reason = (
        f"{priority_row['分层依据']}；{priority_row['主要支持点']}"
        if priority_row is not None
        else "当前没有形成可解释的优先跟进股票。"
    )
    priority_risk_note = (
        str(priority_row.get("主要提醒", "")).strip()
        if priority_row is not None
        else ""
    )
    if not priority_risk_note or priority_risk_note.lower() in {"nan", "none"}:
        priority_risk_note = "当前风险提示仍有限。"
    if watch_count == 0 and candidate_count > 0 and deprioritized_count > 0:
        tier_balance_text = "当前观察池为空，说明结果更像是相对更强与相对更弱股票之间的直接分化，而不是留下明显的中间层。"
    elif watch_count == 0 and candidate_count > 0:
        tier_balance_text = "当前观察池为空，说明当前股票池里的有效结果大多直接进入了优先跟进层。"
    elif candidate_count == 0 and watch_count > 0:
        tier_balance_text = "当前没有股票直接进入候选池，说明结果更多停留在观察层，还不足以形成更强优先级。"
    elif deprioritized_count == 0 and candidate_count + watch_count > 0:
        tier_balance_text = "当前暂不考虑层为空，说明这批股票里暂时还没有明显需要剔除的名字。"
    else:
        tier_balance_text = "当前三层分布都已形成，说明股票池里既有优先跟进对象，也有中间观察层和较弱样本。"

    if candidate_count == 0 and watch_count == 0:
        status_text = "当前股票池里还没有形成值得优先跟进的候选，现阶段更像是在识别暂不考虑的股票。"
    elif candidate_count <= max(1, math.ceil(total_count * 0.25)):
        status_text = (
            f"当前候选池只集中在少数股票上（{candidate_count} / {total_count}），"
            "说明相对更强的证据暂时只出现在少数名字里。"
        )
    elif candidate_count >= max(2, math.ceil(total_count * 0.4)):
        status_text = (
            f"当前有 {candidate_count} 只股票进入候选池，"
            "说明在当前研究设定下，股票池里已经出现了一批相对更值得继续复核的名字。"
        )
    else:
        status_text = (
            "当前候选池、观察池和暂不考虑之间仍然同时存在，"
            "说明股票池结果并不是单边一致，而是偏向分层分化。"
        )

    usage_text = (
        "候选池更适合作为下一步人工复核清单；观察池适合继续跟踪；暂不考虑更偏向当前证据不足或风险偏高。"
    )
    caution_text = (
        "这些分层完全基于当前模型、策略、成本、样本与稳健性结果，"
        " 只用于研究优先级支持，不构成自动执行或投资建议。"
    )

    return {
        "candidate_df": candidate_df,
        "candidate_display_df": candidate_display_df,
        "summary": {
            "candidate_count": candidate_count,
            "watch_count": watch_count,
            "deprioritized_count": deprioritized_count,
            "leading_ticker": leading_ticker,
            "lagging_ticker": lagging_ticker,
            "priority_ticker": priority_row["股票代码"] if priority_row is not None else None,
            "priority_reason": priority_reason,
            "risk_note": priority_risk_note,
            "insufficient_count": insufficient_count,
            "tier_balance_text": tier_balance_text,
            "rule_text": "核心条件决定基础分层，辅助条件和风险闸门帮助增强或削弱当前结论。",
            "core_rule_text": (
                f"核心条件：超额收益、胜率、回撤控制、排名位置；"
                f" 候选层至少通过 {candidate_min_core_pass_count} 项，观察层至少通过 {watch_min_core_pass_count} 项。"
            ),
            "aux_rule_text": (
                f"辅助条件：正超额窗口数或平均超额收益带来的稳健性支持；"
                f" 当前人工复核风格为“{review_rule_label}”，风险闸门为“{risk_rule_label}”，持有风格为“{holding_rule_label}”。"
            ),
            "preset_summary": preset_summary,
        },
        "rules": {
            "min_excess_return": min_excess_return,
            "min_win_rate": min_win_rate,
            "min_positive_window_count": min_positive_window_count,
            "max_drawdown": max_drawdown_threshold,
            "max_rank_position": top_rank_limit,
            "candidate_min_core_pass_count": candidate_min_core_pass_count,
            "watch_min_core_pass_count": watch_min_core_pass_count,
            "require_positive_robustness_for_candidate": require_positive_robustness_for_candidate,
            "allow_watch_on_near_flat_excess": allow_watch_on_near_flat_excess,
            "block_severe_drawdown": block_severe_drawdown,
            "review_rule_label": review_rule_label,
            "risk_rule_label": risk_rule_label,
            "holding_rule_label": holding_rule_label,
            "preset_summary": preset_summary,
        },
        "interpretation": {
            "usage_text": usage_text,
            "status_text": status_text,
            "caution_text": caution_text,
            "tier_text": tier_balance_text,
        },
    }


def get_candidate_rule_config_from_preset(preset_name, total_count):
    return build_candidate_rule_config(
        {},
        rule_preset=preset_name,
        total_count=total_count,
    )


def build_candidate_rule_settings(total_count, current_rule_config=None):
    rule_settings = [
        {
            "规则设定": preset_name,
            "规则配置": get_candidate_rule_config_from_preset(preset_name, total_count),
        }
        for preset_name in RULE_PRESET_COMPARISON_ORDER
        if preset_name in CANDIDATE_RULE_PRESETS
    ]

    if current_rule_config:
        normalized_current_rule = build_candidate_rule_config(current_rule_config)
        if not any(
            candidate_rule_configs_match(
                normalized_current_rule,
                setting["规则配置"],
            )
            for setting in rule_settings
        ):
            normalized_current_rule["rule_group_label"] = str(
                current_rule_config.get("rule_group_label", "当前设置")
            )
            normalized_current_rule["holding_rule_label"] = str(
                current_rule_config.get("holding_rule_label", "当前设置")
            )
            normalized_current_rule["review_rule_label"] = str(
                current_rule_config.get("review_rule_label", "当前设置")
            )
            normalized_current_rule["risk_rule_label"] = str(
                current_rule_config.get("risk_rule_label", "当前设置")
            )
            rule_settings.append(
                {
                    "规则设定": "当前自定义规则",
                    "规则配置": normalized_current_rule,
                }
            )

    return rule_settings


def candidate_rule_configs_match(left_config, right_config, tolerance=1e-9):
    if not left_config or not right_config:
        return False

    for float_key in RULE_CONFIG_FLOAT_KEYS:
        if abs(float(left_config.get(float_key, 0)) - float(right_config.get(float_key, 0))) > tolerance:
            return False

    for int_key in RULE_CONFIG_INT_KEYS:
        if int(left_config.get(int_key, 0)) != int(right_config.get(int_key, 0)):
            return False

    for bool_key in RULE_CONFIG_BOOL_KEYS:
        if bool(left_config.get(bool_key, False)) != bool(right_config.get(bool_key, False)):
            return False

    return True


def get_stock_dataframe_with_future_window(
    data_source,
    ticker,
    start_date,
    end_date,
    max_horizon,
    uploaded_df=None,
):
    extended_end_date = pd.to_datetime(end_date) + pd.Timedelta(days=max(40, max_horizon * 6))
    filtered_df = get_filtered_market_dataframe(
        data_source,
        ticker,
        start_date,
        extended_end_date,
        uploaded_df=uploaded_df,
    )
    if filtered_df.empty:
        return pd.DataFrame()
    return filtered_df[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()


@st.cache_data(show_spinner=False)
def build_candidate_posterior_validation(
    candidate_df,
    review_summary_df,
    data_source,
    uploaded_df,
    start_date,
    end_date,
    horizons=None,
    rule_config=None,
):
    horizons = horizons or POSTERIOR_VALIDATION_HORIZONS
    rule_config = build_candidate_rule_config(rule_config or {})
    preferred_holding_horizon = int(rule_config.get("preferred_holding_horizon", 10))
    holding_rule_label = str(rule_config.get("holding_rule_label", "平衡持有"))

    def _safe_ratio(numerator, denominator):
        if denominator in [None, 0] or pd.isna(denominator):
            return pd.NA
        if pd.isna(numerator):
            return pd.NA
        return numerator / denominator

    def _safe_int(value):
        if value is None:
            return 0
        try:
            if pd.isna(value):
                return 0
        except Exception:
            pass
        return int(value)

    def _build_empty_posterior_result(candidate_text, review_text, caution_text, comparison_text, horizon_text, summary_text):
        selected_horizon = (
            preferred_holding_horizon
            if preferred_holding_horizon in horizons
            else (horizons[1] if len(horizons) > 1 else horizons[0])
        )
        return {
            "detail_df": pd.DataFrame(),
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "posterior_stock_count": 0,
                "selected_horizon": selected_horizon,
                "preferred_holding_horizon": selected_horizon,
                "holding_rule_label": holding_rule_label,
                "candidate_gap": pd.NA,
                "review_gap": pd.NA,
                "usable_horizon_count": 0,
                "selected_horizon_stock_count": 0,
                "candidate_high_tier_sample_count": 0,
                "candidate_low_tier_sample_count": 0,
                "review_high_tier_sample_count": 0,
                "review_low_tier_sample_count": 0,
                "candidate_comparable_window_count": 0,
                "review_comparable_window_count": 0,
                "candidate_positive_gap_window_count": 0,
                "review_positive_gap_window_count": 0,
                "candidate_positive_gap_window_ratio": pd.NA,
                "review_positive_gap_window_ratio": pd.NA,
                "candidate_high_tier_effective_coverage": pd.NA,
                "review_high_tier_effective_coverage": pd.NA,
                "candidate_gap_reason": "当前候选池分层还没有形成可比的后验差值。",
                "review_gap_reason": "当前人工复核门还没有形成可比的后验差值。",
            },
            "interpretation": {
                "candidate_text": candidate_text,
                "review_text": review_text,
                "comparison_text": comparison_text,
                "horizon_text": horizon_text,
                "coverage_text": "当前主后验窗口下还没有形成可读的高层样本覆盖。",
                "summary_text": summary_text,
                "holding_text": f"当前持有/退出风格设为“{holding_rule_label}”，但样本仍不足以验证对应后验窗口。",
                "caution_text": caution_text,
                "boundary_text": caution_text,
            },
        }

    def _compute_gap_with_reason(system_df, top_tier, bottom_tier, system_name):
        if system_df.empty:
            return pd.NA, f"当前{system_name}没有有效后验样本，暂无法形成直接后验比较。"

        top_df = system_df[system_df["层级"] == top_tier]
        bottom_df = system_df[system_df["层级"] == bottom_tier]

        if top_df.empty and bottom_df.empty:
            return pd.NA, f"当前{system_name}中的高低层级都没有有效样本，后验差值暂不可计算。"
        if top_df.empty:
            return pd.NA, f"当前{system_name}中的 {top_tier} 层为空，后验差值暂不可计算。"
        if bottom_df.empty:
            return pd.NA, f"当前{system_name}中的 {bottom_tier} 层为空，后验差值暂不可计算。"

        gap_value = top_df["平均后续收益"].iloc[0] - bottom_df["平均后续收益"].iloc[0]
        return gap_value, f"当前{system_name}已形成 {top_tier} 与 {bottom_tier} 的直接后验比较。"

    def _build_horizon_gap_map(summary_source_df, system_label, top_tier, bottom_tier):
        gap_map = {}
        for horizon in horizons:
            horizon_df = summary_source_df[
                (summary_source_df["分层体系"] == system_label) & (summary_source_df["后验天数"] == horizon)
            ].copy()
            gap_value, _ = _compute_gap_with_reason(horizon_df, top_tier, bottom_tier, system_label)
            gap_map[horizon] = gap_value
        return gap_map

    def _describe_gap_strength(gap_value, system_name):
        if pd.isna(gap_value):
            return f"当前 {system_name} 还没有形成稳定的直接后验差值。"
        if gap_value > 0.02:
            return f"当前 {system_name} 的高层级平均后续收益相对更高，后验提示相对更明显。"
        if gap_value > 0:
            return f"当前 {system_name} 只显示出轻微正向差值，后验提示仍偏弱。"
        if gap_value > -0.01:
            return f"当前 {system_name} 的高低层级后续表现接近，后验区分度仍有限。"
        return f"当前 {system_name} 的高层级并未表现出更好后验结果，后验支持偏弱。"

    def _describe_horizon_pattern(candidate_gap_map, review_gap_map):
        candidate_valid = {h: v for h, v in candidate_gap_map.items() if not pd.isna(v)}
        review_valid = {h: v for h, v in review_gap_map.items() if not pd.isna(v)}

        all_valid_values = list(candidate_valid.values()) + list(review_valid.values())
        if len(all_valid_values) < 2:
            return "当前可比的后验窗口还不够多，暂时看不出短期与较长窗口是否一致。"

        short_positive = any(
            not pd.isna(gap_map.get(5)) and gap_map.get(5) > 0
            for gap_map in [candidate_gap_map, review_gap_map]
        )
        later_values = []
        for gap_map in [candidate_gap_map, review_gap_map]:
            for horizon in [10, 20]:
                if horizon in gap_map and not pd.isna(gap_map[horizon]):
                    later_values.append(gap_map[horizon])

        if short_positive and later_values and all(value <= 0 for value in later_values):
            return "当前只在更短期出现一定提示迹象，但 10/20 日窗口未稳定支持同样的层级优势。"

        if short_positive and later_values and any(value > 0 for value in later_values) and any(value <= 0 for value in later_values):
            return "当前短期窗口略有正向提示，但不同后验窗口给出的方向并不一致，说明分层稳定性仍偏弱。"

        if all(value > 0 for value in all_valid_values):
            return "当前较短与较长后验窗口都出现正向差值，说明分层后验上有一定延续性，但仍需结合样本数谨慎理解。"

        if any(value > 0 for value in all_valid_values) and any(value <= 0 for value in all_valid_values):
            return "当前不同后验窗口之间存在明显分化，说明分层效果更像阶段性提示，而不是稳定优势。"

        return "当前各后验窗口没有形成稳定正向差值，说明分层后验解释力仍然有限。"

    if candidate_df.empty:
        return _build_empty_posterior_result(
            "当前还没有可用于后验验证的候选分层结果。",
            "形成人工复核门后，这里会比较不同层级在后续 5/10/20 个交易日里的平均表现。",
            "后验验证仍然只是历史样本上的轻量检查，不构成投资建议。",
            "当前还没有候选分层结果，因此上方不会形成后验差值。",
            "当候选层级形成并且样本末端之后还有足够交易日时，这里才会比较短期与较长后验窗口。",
            "当前后验证据仍为空，暂时无法判断分层是否具有实际后验价值。",
        )

    review_map = (
        review_summary_df.set_index("股票代码")["人工复核门"].to_dict()
        if review_summary_df is not None and not review_summary_df.empty
        else {}
    )

    detail_rows = []
    max_horizon = max(horizons)
    end_timestamp = pd.to_datetime(end_date)

    for _, row in candidate_df.iterrows():
        ticker = row["股票代码"]
        stock_df = get_stock_dataframe_with_future_window(
            data_source,
            ticker,
            start_date,
            end_date,
            max_horizon,
            uploaded_df,
        )
        if stock_df.empty:
            continue

        stock_df["Date"] = pd.to_datetime(stock_df["Date"])
        in_sample_df = stock_df[stock_df["Date"] <= end_timestamp].copy()
        if in_sample_df.empty:
            continue

        entry_row = in_sample_df.iloc[-1]
        future_df = stock_df[stock_df["Date"] > entry_row["Date"]].reset_index(drop=True)
        if future_df.empty:
            continue

        entry_close = pd.to_numeric(entry_row["Close"], errors="coerce")
        if pd.isna(entry_close) or entry_close <= 0:
            continue

        for horizon in horizons:
            if len(future_df) < horizon:
                continue

            future_row = future_df.iloc[horizon - 1]
            future_close = pd.to_numeric(future_row["Close"], errors="coerce")
            if pd.isna(future_close) or future_close <= 0:
                continue

            future_return = future_close / entry_close - 1
            detail_rows.append(
                {
                    "股票代码": ticker,
                    "候选层级": row["候选层级"],
                    "人工复核门": review_map.get(ticker, pd.NA),
                    "入层日期": entry_row["Date"],
                    "后验天数": horizon,
                    "后续收益": future_return,
                    "是否正收益": 1 if future_return > 0 else 0,
                }
            )

    detail_df = pd.DataFrame(detail_rows)
    if detail_df.empty:
        return _build_empty_posterior_result(
            "当前样本末端之后没有足够的后续交易日，所以暂时无法做候选池后验验证。",
            "当结束日期之后还有更多交易日可供观察时，这里会比较不同层级的后续表现。",
            "后验验证只基于当前样本之后的有限历史窗口，不构成投资建议。",
            "当前样本末端之后没有足够的后续交易日，因此上方差值会显示为暂不可比。",
            "当前没有形成任何后验窗口结果，所以暂时无法比较短期与较长窗口。",
            "当前后验样本不足，暂时还不能判断候选层或人工复核门是否具有后验区分度。",
        )

    summary_rows = []
    for system_label, group_column in [("候选池分层", "候选层级"), ("人工复核门", "人工复核门")]:
        valid_system_df = detail_df[detail_df[group_column].notna()].copy()
        if valid_system_df.empty:
            continue
        grouped_df = (
            valid_system_df.groupby([group_column, "后验天数"])
            .agg(
                样本数=("股票代码", "count"),
                平均后续收益=("后续收益", "mean"),
                正收益比例=("是否正收益", "mean"),
            )
            .reset_index()
            .rename(columns={group_column: "层级"})
        )
        grouped_df["分层体系"] = system_label
        summary_rows.extend(grouped_df.to_dict("records"))

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        return _build_empty_posterior_result(
            "当前后验样本不足以形成可读的候选层比较。",
            "当前人工复核门层级还没有形成可比较的后续收益结果。",
            "后验验证仍然只是当前样本下的轻量历史检查，不构成投资建议。",
            "当前只有零散后验记录，还没有形成稳定层级对比，因此差值暂不可比。",
            "当前可用后验窗口过少，暂时看不出短期与较长窗口是否一致。",
            "当前后验证据偏弱，分层是否具有实际后验解释力仍待观察。",
        )

    summary_display_rows = []
    for system_label, system_df in summary_df.groupby("分层体系", sort=False):
        for tier_name, tier_df in system_df.groupby("层级", sort=False):
            display_row = {"分层体系": system_label, "层级": tier_name}
            for horizon in horizons:
                horizon_df = tier_df[tier_df["后验天数"] == horizon]
                if horizon_df.empty:
                    display_row[f"{horizon}日样本数"] = "-"
                    display_row[f"{horizon}日平均后续收益"] = "-"
                    display_row[f"{horizon}日正收益率"] = "-"
                else:
                    horizon_row = horizon_df.iloc[0]
                    display_row[f"{horizon}日样本数"] = int(horizon_row["样本数"])
                    display_row[f"{horizon}日平均后续收益"] = f"{horizon_row['平均后续收益']:.2%}"
                    display_row[f"{horizon}日正收益率"] = f"{horizon_row['正收益比例']:.2%}"
            summary_display_rows.append(display_row)

    summary_display_df = pd.DataFrame(summary_display_rows)
    fallback_horizon = 10 if 10 in horizons else horizons[0]
    selected_horizon = (
        preferred_holding_horizon
        if preferred_holding_horizon in summary_df["后验天数"].tolist()
        else fallback_horizon
    )
    if selected_horizon not in summary_df["后验天数"].tolist():
        selected_horizon = int(summary_df["后验天数"].iloc[0])

    chart_df = summary_df[summary_df["后验天数"] == selected_horizon].copy()
    chart_df = chart_df.sort_values(
        ["分层体系", "平均后续收益", "层级"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    candidate_selected_df = summary_df[
        (summary_df["分层体系"] == "候选池分层") & (summary_df["后验天数"] == selected_horizon)
    ].copy()
    review_selected_df = summary_df[
        (summary_df["分层体系"] == "人工复核门") & (summary_df["后验天数"] == selected_horizon)
    ].copy()

    candidate_gap, candidate_gap_reason = _compute_gap_with_reason(
        candidate_selected_df, "候选池", "暂不考虑", "候选池分层"
    )
    review_gap, review_gap_reason = _compute_gap_with_reason(
        review_selected_df, "可人工复核", "当前暂缓", "人工复核门"
    )
    candidate_horizon_gap_map = _build_horizon_gap_map(summary_df, "候选池分层", "候选池", "暂不考虑")
    review_horizon_gap_map = _build_horizon_gap_map(summary_df, "人工复核门", "可人工复核", "当前暂缓")
    selected_horizon_stock_count = int(
        detail_df[detail_df["后验天数"] == selected_horizon]["股票代码"].nunique()
    )
    candidate_high_tier_sample_count = _safe_int(
        _safe_get_posterior_summary_value(
            summary_df, "候选池分层", "候选池", selected_horizon, "样本数"
        )
    )
    candidate_low_tier_sample_count = _safe_int(
        _safe_get_posterior_summary_value(
            summary_df, "候选池分层", "暂不考虑", selected_horizon, "样本数"
        )
    )
    review_high_tier_sample_count = _safe_int(
        _safe_get_posterior_summary_value(
            summary_df, "人工复核门", "可人工复核", selected_horizon, "样本数"
        )
    )
    review_low_tier_sample_count = _safe_int(
        _safe_get_posterior_summary_value(
            summary_df, "人工复核门", "当前暂缓", selected_horizon, "样本数"
        )
    )
    candidate_comparable_window_count = sum(
        int(not pd.isna(gap_value)) for gap_value in candidate_horizon_gap_map.values()
    )
    review_comparable_window_count = sum(
        int(not pd.isna(gap_value)) for gap_value in review_horizon_gap_map.values()
    )
    candidate_positive_gap_window_count = sum(
        int(not pd.isna(gap_value) and gap_value > 0)
        for gap_value in candidate_horizon_gap_map.values()
    )
    review_positive_gap_window_count = sum(
        int(not pd.isna(gap_value) and gap_value > 0)
        for gap_value in review_horizon_gap_map.values()
    )
    candidate_high_tier_effective_coverage = _safe_ratio(
        int(
            detail_df[
                (detail_df["后验天数"] == selected_horizon)
                & (detail_df["候选层级"] == "候选池")
            ]["股票代码"].nunique()
        ),
        selected_horizon_stock_count,
    )
    review_high_tier_effective_coverage = _safe_ratio(
        int(
            detail_df[
                (detail_df["后验天数"] == selected_horizon)
                & (detail_df["人工复核门"] == "可人工复核")
            ]["股票代码"].nunique()
        ),
        selected_horizon_stock_count,
    )

    if candidate_selected_df.empty:
        candidate_text = "当前候选池后验验证还没有形成可比较结果。"
    elif pd.isna(candidate_gap):
        candidate_text = f"{candidate_gap_reason} 当前 {selected_horizon} 日后验还不能稳定支持候选层优势。"
    else:
        candidate_text = (
            f"{_describe_gap_strength(candidate_gap, f'{selected_horizon} 日候选池分层')} "
            f"候选池相对暂不考虑的平均后续收益差为 {candidate_gap:.2%}。"
        )

    if review_selected_df.empty:
        review_text = "当前人工复核门还没有形成足够的后验比较样本。"
    elif pd.isna(review_gap):
        review_text = f"{review_gap_reason} 当前人工复核门的后验增量价值还不能稳定确认。"
    else:
        review_text = (
            f"{_describe_gap_strength(review_gap, f'{selected_horizon} 日人工复核门')} "
            f"可人工复核相对当前暂缓的平均后续收益差为 {review_gap:.2%}。"
        )

    if pd.isna(candidate_gap) and pd.isna(review_gap):
        comparison_text = (
            f"上方出现“暂不可比”并不表示功能异常。{candidate_gap_reason} {review_gap_reason}"
        )
    elif pd.isna(candidate_gap):
        comparison_text = (
            f"候选 vs 暂缓目前显示“暂不可比”，主要因为：{candidate_gap_reason} "
            "人工复核门差值已形成可读结果。"
        )
    elif pd.isna(review_gap):
        comparison_text = (
            f"人工复核 vs 暂缓目前显示“暂不可比”，主要因为：{review_gap_reason} "
            "候选池分层差值已形成可读结果。"
        )
    else:
        comparison_text = (
            "上方两个差值都已形成直接后验比较；如果后续某次出现“暂不可比”，通常意味着高层级为空、低层级为空，"
            "或当前样本不足以形成稳定层级对比。"
        )

    horizon_pattern_text = _describe_horizon_pattern(candidate_horizon_gap_map, review_horizon_gap_map)
    if selected_horizon == 5:
        holding_text = (
            f"当前规则更偏向“{holding_rule_label}”，会优先阅读 5 日后验窗口；"
            " 这更像是在检查短期确认是否足够清楚。"
        )
    elif selected_horizon == 20:
        holding_text = (
            f"当前规则更偏向“{holding_rule_label}”，会优先阅读 20 日后验窗口；"
            " 这更像是在检查层级优势是否具备更长一点的延续性。"
        )
    else:
        holding_text = (
            f"当前规则更偏向“{holding_rule_label}”，会优先阅读 {selected_horizon} 日后验窗口；"
            " 这更像在短期确认与延伸持有之间保持平衡。"
        )
    horizon_text = f"{holding_text} {horizon_pattern_text}"

    if not pd.isna(candidate_gap) and not pd.isna(review_gap):
        if candidate_gap > 0 and review_gap > 0:
            summary_text = (
                f"当前 {selected_horizon} 日后验对候选层和人工复核层都给出一定正向提示，"
                "但仍需结合样本数和跨窗口稳定性谨慎理解。"
            )
        elif candidate_gap > 0 and review_gap <= 0:
            summary_text = (
                f"当前 {selected_horizon} 日后验只对候选层给出一定提示，人工复核门尚未显示更稳定的额外筛选价值。"
            )
        elif candidate_gap <= 0 and review_gap > 0:
            summary_text = (
                f"当前 {selected_horizon} 日后验更像是人工复核门有一定区分度，但候选层整体优势仍不稳定。"
            )
        else:
            summary_text = (
                f"当前 {selected_horizon} 日后验证据未能稳定支持更高层级优势，当前分层解释力仍有限。"
            )
    elif not pd.isna(candidate_gap) or not pd.isna(review_gap):
        valid_gap = candidate_gap if not pd.isna(candidate_gap) else review_gap
        valid_label = "候选层" if not pd.isna(candidate_gap) else "人工复核层"
        if valid_gap > 0:
            summary_text = (
                f"当前只有 {valid_label} 形成了一定正向后验提示，但另一侧仍缺少可比结果，整体证据仍偏有限。"
            )
        else:
            summary_text = (
                f"当前只有 {valid_label} 形成可比后验结果，而且优势并不明显，整体后验证据仍偏弱。"
            )
    else:
        summary_text = "当前高层级为空或样本不足，后验差值暂不可比，当前后验证据偏弱。"

    if selected_horizon_stock_count == 0:
        coverage_text = "当前主后验窗口还没有形成有效股票覆盖，高层样本厚度暂时不可读。"
    else:
        coverage_parts = [
            f"当前主后验窗口共覆盖 {selected_horizon_stock_count} 只有效股票。"
        ]
        if candidate_high_tier_sample_count > 0:
            coverage_parts.append(
                f"候选高层样本为 {candidate_high_tier_sample_count} 个，覆盖约 "
                f"{candidate_high_tier_effective_coverage:.0%}"
                if not pd.isna(candidate_high_tier_effective_coverage)
                else f"候选高层样本为 {candidate_high_tier_sample_count} 个。"
            )
        else:
            coverage_parts.append("候选高层当前仍未形成有效样本。")
        if review_high_tier_sample_count > 0:
            coverage_parts.append(
                f"人工复核高层样本为 {review_high_tier_sample_count} 个，覆盖约 "
                f"{review_high_tier_effective_coverage:.0%}"
                if not pd.isna(review_high_tier_effective_coverage)
                else f"人工复核高层样本为 {review_high_tier_sample_count} 个。"
            )
        else:
            coverage_parts.append("人工复核高层当前仍未形成有效样本。")
        coverage_text = " ".join(coverage_parts)

    caution_text = (
        "这里的后验验证只是当前分层之后的历史表现回看，用来检查候选池和人工复核门是否具有一定区分度；"
        " 如果各层后续收益差异很小或样本数偏少，应如实理解为后验解释力有限，不构成投资建议。"
    )

    return {
        "detail_df": detail_df,
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "posterior_stock_count": int(detail_df["股票代码"].nunique()),
            "selected_horizon": selected_horizon,
            "preferred_holding_horizon": selected_horizon,
            "holding_rule_label": holding_rule_label,
            "candidate_gap": candidate_gap,
            "review_gap": review_gap,
            "usable_horizon_count": int(detail_df["后验天数"].nunique()),
            "selected_horizon_stock_count": selected_horizon_stock_count,
            "candidate_high_tier_sample_count": candidate_high_tier_sample_count,
            "candidate_low_tier_sample_count": candidate_low_tier_sample_count,
            "review_high_tier_sample_count": review_high_tier_sample_count,
            "review_low_tier_sample_count": review_low_tier_sample_count,
            "candidate_comparable_window_count": candidate_comparable_window_count,
            "review_comparable_window_count": review_comparable_window_count,
            "candidate_positive_gap_window_count": candidate_positive_gap_window_count,
            "review_positive_gap_window_count": review_positive_gap_window_count,
            "candidate_positive_gap_window_ratio": _safe_ratio(
                candidate_positive_gap_window_count,
                candidate_comparable_window_count,
            ),
            "review_positive_gap_window_ratio": _safe_ratio(
                review_positive_gap_window_count,
                review_comparable_window_count,
            ),
            "candidate_high_tier_effective_coverage": candidate_high_tier_effective_coverage,
            "review_high_tier_effective_coverage": review_high_tier_effective_coverage,
            "candidate_gap_reason": candidate_gap_reason,
            "review_gap_reason": review_gap_reason,
        },
        "interpretation": {
            "candidate_text": candidate_text,
            "review_text": review_text,
            "comparison_text": comparison_text,
            "horizon_text": horizon_text,
            "coverage_text": coverage_text,
            "summary_text": summary_text,
            "holding_text": holding_text,
            "caution_text": caution_text,
            "boundary_text": caution_text,
        },
    }


def _build_candidate_rule_usefulness_label(
    candidate_count,
    candidate_gap_watch_10,
    candidate_gap_defer_10,
    candidate_avg_10,
):
    if candidate_count == 0:
        return "候选池为空"
    if not pd.isna(candidate_gap_defer_10):
        if candidate_gap_defer_10 > 0.02:
            return "后验分层较清楚"
        if candidate_gap_defer_10 > 0:
            return "后验略有提示"
        if candidate_gap_defer_10 > -0.01:
            return "后验区分有限"
        return "后验偏弱"
    if not pd.isna(candidate_gap_watch_10):
        if candidate_gap_watch_10 > 0:
            return "仅部分层级有提示"
        return "观察层与候选层未拉开"
    if not pd.isna(candidate_avg_10):
        if candidate_avg_10 > 0:
            return "候选后验略正向"
        return "候选后验偏弱"
    return "暂不可比"


def _build_model_review_baseline_name(primary_model_name, available_model_names):
    available_model_names = list(available_model_names or [])
    if (
        primary_model_name
        and primary_model_name != "XGBoost"
        and primary_model_name in available_model_names
    ):
        return primary_model_name

    preferred_baseline_order = [
        "Histogram Gradient Boosting",
        "Gradient Boosting",
        "Random Forest",
        "Logistic Regression",
    ]
    for model_name in preferred_baseline_order:
        if model_name in available_model_names:
            return model_name

    for model_name in available_model_names:
        if model_name != "XGBoost":
            return model_name

    return available_model_names[0] if available_model_names else None


def _build_model_window_bias_label(summary_row):
    horizon_pairs = [
        (5, summary_row.get("5日候选池平均后续收益", pd.NA)),
        (10, summary_row.get("10日候选池平均后续收益", pd.NA)),
        (20, summary_row.get("20日候选池平均后续收益", pd.NA)),
    ]
    valid_pairs = [
        (horizon, value)
        for horizon, value in horizon_pairs
        if not pd.isna(value)
    ]
    if len(valid_pairs) < 2:
        return "窗口证据不足"

    best_horizon, best_value = max(valid_pairs, key=lambda item: item[1])
    worst_horizon, _ = min(valid_pairs, key=lambda item: item[1])

    if best_horizon == 5 and best_value > 0 and worst_horizon == 20:
        return "更偏短期窗口"
    if best_horizon == 20 and best_value > 0:
        return "更偏延伸窗口"
    if any(value > 0 for _, value in valid_pairs) and any(
        value <= 0 for _, value in valid_pairs
    ):
        return "窗口读数分化"
    return "窗口表现相近"


def _build_model_review_label(row, baseline_model_name):
    if row.get("模型") == baseline_model_name:
        return "当前基线"

    posterior_gain = row.get("相对基线后验变化", pd.NA)
    replay_gain = row.get("相对基线回放变化", pd.NA)
    replay_hit_gain = row.get("相对基线命中率变化", pd.NA)
    coverage_delta = row.get("相对基线有效回放日期变化", pd.NA)

    posterior_supported = not pd.isna(posterior_gain) and posterior_gain > 0.01
    replay_supported = (
        not pd.isna(replay_gain)
        and replay_gain > 0.005
        and (pd.isna(replay_hit_gain) or replay_hit_gain >= -0.05)
    )
    coverage_dropped = not pd.isna(coverage_delta) and coverage_delta <= -2

    if posterior_supported and replay_supported and not coverage_dropped:
        return "后验与回放双重支持"
    if posterior_supported and not replay_supported:
        return "仅静态后验支持"
    if replay_supported and not posterior_supported:
        return "仅回放局部支持"
    if coverage_dropped and not posterior_supported and not replay_supported:
        return "覆盖下降但质量未提升"
    if pd.isna(posterior_gain) and pd.isna(replay_gain):
        return "样本有限 / 暂不可比"
    return "未显示明显增益"


def _build_model_review_keep_label(xgboost_label):
    if xgboost_label == "后验与回放双重支持":
        return "继续保留"
    if xgboost_label in ["仅静态后验支持", "仅回放局部支持"]:
        return "可继续观察"
    if xgboost_label == "样本有限 / 暂不可比":
        return "样本不足"
    return "暂不优先"


def _build_model_variant_posterior_row(
    model_name,
    data_source,
    uploaded_df,
    ticker_list,
    start_date,
    end_date,
    primary_strategy_mode,
    primary_strategy_label,
    trade_cost_rate,
    slippage_rate,
    robustness_window_count,
    validation_mode,
    feature_columns,
    selected_ranking_metric,
    ranking_sort_ascending,
    current_rule_config=None,
):
    current_rule_config = current_rule_config or {}

    def _empty_row(model_comment):
        return {
            "row": {
                "模型": model_name,
                "模型简称": get_model_short_name(model_name),
                "横截面纳入股票数": 0,
                "横截面平均Accuracy": pd.NA,
                "横截面平均F1": pd.NA,
                "横截面平均成本后超额收益": pd.NA,
                "候选池股票数": 0,
                "观察池股票数": 0,
                "暂不考虑股票数": 0,
                "可人工复核数": 0,
                "需谨慎复核数": 0,
                "当前暂缓数": 0,
                "5日候选池平均后续收益": pd.NA,
                "10日候选池平均后续收益": pd.NA,
                "20日候选池平均后续收益": pd.NA,
                "5日候选池正收益率": pd.NA,
                "10日候选池正收益率": pd.NA,
                "20日候选池正收益率": pd.NA,
                "10日可人工复核平均后续收益": pd.NA,
                "10日可人工复核正收益率": pd.NA,
                "10日候选 vs 观察差值": pd.NA,
                "10日候选 vs 暂缓差值": pd.NA,
                "10日人工复核 vs 暂缓差值": pd.NA,
                "后验分层读数": "当前模型未形成有效结果",
                "后验主结论": model_comment,
            },
            "summary_df": pd.DataFrame(),
            "ranking_full_df": pd.DataFrame(),
            "candidate_prepared": prepare_candidate_pool_data(
                pd.DataFrame(), pd.DataFrame(), current_rule_config
            ),
            "review_prepared": build_candidate_manual_review_gate(
                pd.DataFrame(),
                pd.DataFrame(),
                pd.DataFrame(),
                current_rule_config,
            ),
            "posterior_prepared": {
                "summary_df": pd.DataFrame(),
                "summary_display_df": pd.DataFrame(),
                "chart_df": pd.DataFrame(),
                "metrics": {},
                "interpretation": {
                    "summary_text": model_comment,
                },
            },
        }

    def _get_summary_value(source_df, system_label, tier_name, horizon, column_name):
        return _safe_get_posterior_summary_value(
            source_df,
            system_label,
            tier_name,
            horizon,
            column_name,
        )

    def _build_gap(top_value, bottom_value):
        if pd.isna(top_value) or pd.isna(bottom_value):
            return pd.NA
        return top_value - bottom_value

    summary_df, summary_meta = build_cross_sectional_summary(
        data_source,
        uploaded_df,
        ticker_list,
        start_date,
        end_date,
        model_name,
        primary_strategy_mode,
        primary_strategy_label,
        trade_cost_rate,
        slippage_rate,
        robustness_window_count,
        validation_mode,
        feature_columns,
    )
    if summary_df.empty:
        return _empty_row(
            summary_meta.get("message", "当前模型还没有形成可用于比较的横截面结果。")
        )

    ranking_prepared = prepare_batch_ranking_data(
        summary_df,
        selected_ranking_metric,
        "全部",
        ranking_sort_ascending,
    )
    ranking_full_df = ranking_prepared["ranking_full_df"]
    if ranking_full_df.empty:
        return _empty_row("当前模型没有形成可用于候选池排序的横截面结果。")

    candidate_prepared = prepare_candidate_pool_data(
        summary_df,
        ranking_full_df,
        current_rule_config,
    )
    candidate_df = candidate_prepared["candidate_df"]
    candidate_summary = candidate_prepared["summary"]
    review_prepared = build_candidate_manual_review_gate(
        candidate_df,
        pd.DataFrame(),
        pd.DataFrame(),
        current_rule_config,
    )
    posterior_prepared = build_candidate_posterior_validation(
        candidate_df,
        review_prepared["summary_df"],
        data_source,
        uploaded_df,
        start_date,
        end_date,
        rule_config=current_rule_config,
    )
    posterior_summary_df = posterior_prepared["summary_df"]

    candidate_avg_5 = _get_summary_value(
        posterior_summary_df, "候选池分层", "候选池", 5, "平均后续收益"
    )
    candidate_avg_10 = _get_summary_value(
        posterior_summary_df, "候选池分层", "候选池", 10, "平均后续收益"
    )
    candidate_avg_20 = _get_summary_value(
        posterior_summary_df, "候选池分层", "候选池", 20, "平均后续收益"
    )
    candidate_hit_5 = _get_summary_value(
        posterior_summary_df, "候选池分层", "候选池", 5, "正收益比例"
    )
    candidate_hit_10 = _get_summary_value(
        posterior_summary_df, "候选池分层", "候选池", 10, "正收益比例"
    )
    candidate_hit_20 = _get_summary_value(
        posterior_summary_df, "候选池分层", "候选池", 20, "正收益比例"
    )
    watch_avg_10 = _get_summary_value(
        posterior_summary_df, "候选池分层", "观察池", 10, "平均后续收益"
    )
    defer_avg_10 = _get_summary_value(
        posterior_summary_df, "候选池分层", "暂不考虑", 10, "平均后续收益"
    )
    review_ready_avg_10 = _get_summary_value(
        posterior_summary_df, "人工复核门", "可人工复核", 10, "平均后续收益"
    )
    review_ready_hit_10 = _get_summary_value(
        posterior_summary_df, "人工复核门", "可人工复核", 10, "正收益比例"
    )
    review_defer_avg_10 = _get_summary_value(
        posterior_summary_df, "人工复核门", "当前暂缓", 10, "平均后续收益"
    )

    candidate_vs_watch_gap_10 = _build_gap(candidate_avg_10, watch_avg_10)
    candidate_vs_defer_gap_10 = _build_gap(candidate_avg_10, defer_avg_10)
    review_gate_gap_10 = _build_gap(review_ready_avg_10, review_defer_avg_10)

    row = {
        "模型": model_name,
        "模型简称": get_model_short_name(model_name),
        "横截面纳入股票数": int(summary_meta.get("executed_count", len(summary_df))),
        "横截面平均Accuracy": summary_df["Accuracy"].mean()
        if "Accuracy" in summary_df.columns and not summary_df.empty
        else pd.NA,
        "横截面平均F1": summary_df["F1"].mean()
        if "F1" in summary_df.columns and not summary_df.empty
        else pd.NA,
        "横截面平均成本后超额收益": summary_df["成本后超额收益"].mean()
        if "成本后超额收益" in summary_df.columns and not summary_df.empty
        else pd.NA,
        "候选池股票数": candidate_summary["candidate_count"],
        "观察池股票数": candidate_summary["watch_count"],
        "暂不考虑股票数": candidate_summary["deprioritized_count"],
        "可人工复核数": review_prepared["metrics"].get("review_ready_count", 0),
        "需谨慎复核数": review_prepared["metrics"].get("review_cautious_count", 0),
        "当前暂缓数": review_prepared["metrics"].get("review_defer_count", 0),
        "5日候选池平均后续收益": candidate_avg_5,
        "10日候选池平均后续收益": candidate_avg_10,
        "20日候选池平均后续收益": candidate_avg_20,
        "5日候选池正收益率": candidate_hit_5,
        "10日候选池正收益率": candidate_hit_10,
        "20日候选池正收益率": candidate_hit_20,
        "10日可人工复核平均后续收益": review_ready_avg_10,
        "10日可人工复核正收益率": review_ready_hit_10,
        "10日候选 vs 观察差值": candidate_vs_watch_gap_10,
        "10日候选 vs 暂缓差值": candidate_vs_defer_gap_10,
        "10日人工复核 vs 暂缓差值": review_gate_gap_10,
        "后验分层读数": _build_candidate_rule_usefulness_label(
            candidate_summary["candidate_count"],
            candidate_vs_watch_gap_10,
            candidate_vs_defer_gap_10,
            candidate_avg_10,
        ),
        "后验主结论": posterior_prepared.get("interpretation", {}).get(
            "summary_text",
            "当前后验证据仍有限。",
        ),
    }
    return {
        "row": row,
        "summary_df": summary_df,
        "ranking_full_df": ranking_full_df,
        "candidate_prepared": candidate_prepared,
        "review_prepared": review_prepared,
        "posterior_prepared": posterior_prepared,
    }


@st.cache_data(show_spinner=False)
def build_model_gain_review_validation(
    data_source,
    uploaded_df,
    ticker_list,
    start_date,
    end_date,
    primary_model_name,
    primary_strategy_mode,
    primary_strategy_label,
    trade_cost_rate,
    slippage_rate,
    robustness_window_count,
    validation_mode,
    feature_columns,
    selected_ranking_metric,
    ranking_sort_ascending,
    current_rule_preset,
    current_rule_config=None,
    replay_step=10,
    horizons=None,
    max_replay_dates=MAX_WORKFLOW_REPLAY_DATES,
    include_replay_review=False,
):
    horizons = horizons or POSTERIOR_VALIDATION_HORIZONS
    current_rule_config = current_rule_config or {}

    def _empty_result(overall_text, posterior_text, replay_text):
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "replay_summary_df": pd.DataFrame(),
            "replay_summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "model_count": 0,
                "posterior_supported_model_count": 0,
                "replay_supported_model_count": 0,
                "baseline_model": None,
                "leading_model": None,
                "leading_label": "当前无可复核结果",
                "xgboost_label": "样本有限 / 暂不可比",
                "xgboost_keep_label": "样本不足",
                "chart_metric_label": "相对基线回放平均候选 vs 暂缓差值变化",
                "replay_ready": bool(include_replay_review),
            },
            "interpretation": {
                "overall_text": overall_text,
                "posterior_text": posterior_text,
                "replay_text": replay_text,
                "coverage_text": "当前模型复核仍处于样本较少或结果不可比阶段。",
                "caution_text": "模型复核只用于检查 XGBoost 是否真的改善候选质量、人工复核价值和回放后验支持；如果证据弱、混合或样本有限，就应如实理解为“当前没有证明它更好”，不构成投资建议。",
            },
        }

    def _safe_delta(current_value, baseline_value):
        if pd.isna(current_value) or pd.isna(baseline_value):
            return pd.NA
        return current_value - baseline_value

    def _safe_ratio(numerator, denominator):
        if denominator is None or denominator == 0 or pd.isna(denominator):
            return pd.NA
        return numerator / denominator

    if not ticker_list:
        return _empty_result(
            "当前还没有可用于模型复核的股票池。",
            "完成多股票研究并形成候选池后，这里会比较 XGBoost 与现有模型在候选层、人工复核门和后验差值上的差异。",
            "运行滚动回放后，这里会补充不同模型在多个历史研究日里的复核读法。",
        )

    model_rows = []
    replay_rows = []
    model_variant_map = {}

    for model_name in MODEL_NAMES:
        variant_prepared = _build_model_variant_posterior_row(
            model_name,
            data_source,
            uploaded_df,
            ticker_list,
            start_date,
            end_date,
            primary_strategy_mode,
            primary_strategy_label,
            trade_cost_rate,
            slippage_rate,
            robustness_window_count,
            validation_mode,
            feature_columns,
            selected_ranking_metric,
            ranking_sort_ascending,
            current_rule_config,
        )
        model_variant_map[model_name] = variant_prepared
        model_rows.append(variant_prepared["row"])

        if include_replay_review:
            replay_prepared = build_candidate_workflow_replay(
                data_source,
                uploaded_df,
                ticker_list,
                start_date,
                end_date,
                model_name,
                primary_strategy_mode,
                primary_strategy_label,
                trade_cost_rate,
                slippage_rate,
                robustness_window_count,
                validation_mode,
                feature_columns,
                selected_ranking_metric,
                ranking_sort_ascending,
                current_rule_preset,
                current_rule_config=current_rule_config,
                replay_step=replay_step,
                horizons=horizons,
                max_replay_dates=max_replay_dates,
            )
            timeline_df = replay_prepared.get("timeline_df", pd.DataFrame())
            evidence_metrics = replay_prepared.get("evidence_metrics", {})
            scorecard_metrics = replay_prepared.get("scorecard_metrics", {})
            scorecard_interpretation = replay_prepared.get(
                "scorecard_interpretation", {}
            )

            effective_posterior_date_count = int(
                replay_prepared.get("metrics", {}).get(
                    "effective_posterior_date_count", 0
                )
            )
            positive_gap_date_count = (
                int((timeline_df["10日候选 vs 暂缓差值"] > 0).sum())
                if not timeline_df.empty
                and "10日候选 vs 暂缓差值" in timeline_df.columns
                else 0
            )
            replay_rows.append(
                {
                    "模型": model_name,
                    "有效回放日期数": effective_posterior_date_count,
                    "正后验差值日期数": positive_gap_date_count,
                    "回放命中率": _safe_ratio(
                        positive_gap_date_count, effective_posterior_date_count
                    ),
                    "回放平均候选池股票数": (
                        timeline_df["候选池股票数"].mean()
                        if not timeline_df.empty
                        and "候选池股票数" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均可人工复核数": (
                        timeline_df["可人工复核数"].mean()
                        if not timeline_df.empty
                        and "可人工复核数" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均10日候选池平均后续收益": (
                        timeline_df["10日候选池平均后续收益"].mean()
                        if not timeline_df.empty
                        and "10日候选池平均后续收益" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均候选 vs 暂缓差值": (
                        timeline_df["10日候选 vs 暂缓差值"].mean()
                        if not timeline_df.empty
                        and "10日候选 vs 暂缓差值" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均人工复核 vs 暂缓差值": (
                        timeline_df["10日人工复核 vs 暂缓差值"].mean()
                        if not timeline_df.empty
                        and "10日人工复核 vs 暂缓差值" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放最佳窗口": scorecard_metrics.get(
                        "best_horizon_label", "当前无可比较窗口"
                    ),
                    "回放证据等级": evidence_metrics.get("overall_label", "证据偏弱"),
                    "回放后验读数": scorecard_metrics.get(
                        "effectiveness_label", "当前工作流后验证据仍有限"
                    ),
                    "回放复核说明": scorecard_interpretation.get(
                        "overall_text",
                        "当前模型回放复核结果仍有限。",
                    ),
                }
            )

    summary_df = pd.DataFrame(model_rows)
    if summary_df.empty:
        return _empty_result(
            "当前还没有形成可用的模型复核结果。",
            "完成多股票研究后，这里会比较不同模型的候选层与人工复核后验差值。",
            "运行滚动回放后，这里会补充不同模型在多个历史研究日里的复核读法。",
        )

    summary_df["窗口偏向读法"] = summary_df.apply(_build_model_window_bias_label, axis=1)

    replay_summary_df = pd.DataFrame(replay_rows)
    if replay_summary_df.empty:
        for column_name in [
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
            "回放复核说明",
        ]:
            summary_df[column_name] = pd.NA
    else:
        summary_df = summary_df.merge(replay_summary_df, on="模型", how="left")

    available_model_names = summary_df["模型"].tolist()
    baseline_model_name = _build_model_review_baseline_name(
        primary_model_name,
        available_model_names,
    )
    baseline_row = summary_df[summary_df["模型"] == baseline_model_name]
    baseline_candidate_gap = (
        baseline_row["10日候选 vs 暂缓差值"].iloc[0]
        if not baseline_row.empty
        else pd.NA
    )
    baseline_review_gap = (
        baseline_row["10日人工复核 vs 暂缓差值"].iloc[0]
        if not baseline_row.empty
        else pd.NA
    )
    baseline_replay_gap = (
        baseline_row["回放平均候选 vs 暂缓差值"].iloc[0]
        if not baseline_row.empty
        and "回放平均候选 vs 暂缓差值" in baseline_row.columns
        else pd.NA
    )
    baseline_replay_hit_ratio = (
        baseline_row["回放命中率"].iloc[0]
        if not baseline_row.empty and "回放命中率" in baseline_row.columns
        else pd.NA
    )
    baseline_replay_date_count = (
        baseline_row["有效回放日期数"].iloc[0]
        if not baseline_row.empty and "有效回放日期数" in baseline_row.columns
        else pd.NA
    )
    baseline_candidate_count = (
        baseline_row["候选池股票数"].iloc[0]
        if not baseline_row.empty
        else pd.NA
    )

    summary_df["相对基线后验变化"] = summary_df["10日候选 vs 暂缓差值"].map(
        lambda value: _safe_delta(value, baseline_candidate_gap)
    )
    summary_df["相对基线人工复核变化"] = summary_df["10日人工复核 vs 暂缓差值"].map(
        lambda value: _safe_delta(value, baseline_review_gap)
    )
    summary_df["相对基线回放变化"] = summary_df["回放平均候选 vs 暂缓差值"].map(
        lambda value: _safe_delta(value, baseline_replay_gap)
    )
    summary_df["相对基线命中率变化"] = summary_df["回放命中率"].map(
        lambda value: _safe_delta(value, baseline_replay_hit_ratio)
    )
    summary_df["相对基线有效回放日期变化"] = summary_df["有效回放日期数"].map(
        lambda value: _safe_delta(value, baseline_replay_date_count)
    )
    summary_df["相对基线候选覆盖变化"] = summary_df["候选池股票数"].map(
        lambda value: _safe_delta(value, baseline_candidate_count)
    )
    summary_df["模型增益结论"] = summary_df.apply(
        lambda row: _build_model_review_label(row, baseline_model_name),
        axis=1,
    )

    posterior_supported_model_count = int(
        (
            (summary_df["模型"] != baseline_model_name)
            & (summary_df["相对基线后验变化"].fillna(-999) > 0.01)
        ).sum()
    )
    replay_supported_model_count = int(
        (
            (summary_df["模型"] != baseline_model_name)
            & (summary_df["相对基线回放变化"].fillna(-999) > 0.005)
        ).sum()
    )

    prioritized_labels = [
        "后验与回放双重支持",
        "仅静态后验支持",
        "仅回放局部支持",
        "未显示明显增益",
        "覆盖下降但质量未提升",
        "样本有限 / 暂不可比",
        "当前基线",
    ]
    label_rank_map = {label: index for index, label in enumerate(prioritized_labels)}
    summary_df["_gain_rank"] = summary_df["模型增益结论"].map(
        lambda label: label_rank_map.get(label, len(label_rank_map))
    )
    summary_df["_posterior_rank"] = summary_df["相对基线后验变化"].fillna(-999.0)
    summary_df["_replay_rank"] = summary_df["相对基线回放变化"].fillna(-999.0)
    summary_df["_hit_rank"] = summary_df["相对基线命中率变化"].fillna(-999.0)
    leading_df = summary_df.sort_values(
        ["_gain_rank", "_replay_rank", "_posterior_rank", "_hit_rank"],
        ascending=[True, False, False, False],
    ).copy()
    leading_model = leading_df.iloc[0]["模型"] if not leading_df.empty else None
    leading_label = (
        leading_df.iloc[0]["模型增益结论"]
        if not leading_df.empty
        else "当前无可复核结果"
    )
    chart_metric_label = (
        "相对基线回放平均候选 vs 暂缓差值变化"
        if include_replay_review and summary_df["相对基线回放变化"].notna().any()
        else "相对基线10日候选 vs 暂缓差值变化"
    )
    chart_metric_key = (
        "相对基线回放变化"
        if chart_metric_label == "相对基线回放平均候选 vs 暂缓差值变化"
        else "相对基线后验变化"
    )
    chart_df = summary_df[summary_df[chart_metric_key].notna()].copy()
    chart_df["图指标"] = chart_df[chart_metric_key]
    chart_df["图指标标签"] = chart_df["图指标"].map(
        lambda value: f"{value:.2%}"
    )
    chart_df = chart_df.sort_values("图指标", ascending=True).reset_index(drop=True)

    summary_display_df = summary_df.copy()
    for column in [
        "横截面平均Accuracy",
        "横截面平均F1",
        "横截面平均成本后超额收益",
        "5日候选池平均后续收益",
        "10日候选池平均后续收益",
        "20日候选池平均后续收益",
        "5日候选池正收益率",
        "10日候选池正收益率",
        "20日候选池正收益率",
        "10日可人工复核平均后续收益",
        "10日可人工复核正收益率",
        "10日候选 vs 观察差值",
        "10日候选 vs 暂缓差值",
        "10日人工复核 vs 暂缓差值",
        "回放命中率",
        "回放平均10日候选池平均后续收益",
        "回放平均候选 vs 暂缓差值",
        "回放平均人工复核 vs 暂缓差值",
        "相对基线后验变化",
        "相对基线人工复核变化",
        "相对基线回放变化",
        "相对基线命中率变化",
    ]:
        if column in summary_display_df.columns:
            summary_display_df[column] = summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )
    for column in [
        "回放平均候选池股票数",
        "回放平均可人工复核数",
    ]:
        if column in summary_display_df.columns:
            summary_display_df[column] = summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.1f}"
            )
    for column in [
        "横截面纳入股票数",
        "候选池股票数",
        "观察池股票数",
        "暂不考虑股票数",
        "可人工复核数",
        "需谨慎复核数",
        "当前暂缓数",
        "有效回放日期数",
        "正后验差值日期数",
        "相对基线有效回放日期变化",
        "相对基线候选覆盖变化",
    ]:
        if column in summary_display_df.columns:
            summary_display_df[column] = summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else int(value)
            )

    replay_summary_display_df = replay_summary_df.copy()
    if not replay_summary_display_df.empty:
        for column in [
            "回放命中率",
            "回放平均10日候选池平均后续收益",
            "回放平均候选 vs 暂缓差值",
            "回放平均人工复核 vs 暂缓差值",
        ]:
            replay_summary_display_df[column] = replay_summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )
        for column in ["回放平均候选池股票数", "回放平均可人工复核数"]:
            replay_summary_display_df[column] = replay_summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.1f}"
            )

    xgboost_row = summary_df[summary_df["模型"] == "XGBoost"]
    xgboost_summary_row = xgboost_row.iloc[0] if not xgboost_row.empty else None
    xgboost_label = (
        xgboost_summary_row["模型增益结论"]
        if xgboost_summary_row is not None
        else "样本有限 / 暂不可比"
    )
    xgboost_keep_label = _build_model_review_keep_label(xgboost_label)

    if xgboost_summary_row is None:
        overall_text = "当前 XGBoost 还没有形成可用于复核的候选后验结果，暂时无法判断它是否值得继续保留。"
        posterior_text = "当前 XGBoost 尚未形成可比候选层 / 暂缓层后验结果。"
        replay_text = (
            "当前 XGBoost 尚未形成可比的回放复核结果。"
            if include_replay_review
            else "当前还没有运行模型回放复核；先运行滚动回放后，这里才会判断 XGBoost 是否在多个历史研究日里也真的有帮助。"
        )
        coverage_text = "当前 XGBoost 还没有形成足够的候选覆盖与后验样本。"
    else:
        xgboost_posterior_gain = xgboost_summary_row.get("相对基线后验变化", pd.NA)
        xgboost_review_gain = xgboost_summary_row.get("相对基线人工复核变化", pd.NA)
        xgboost_replay_gain = xgboost_summary_row.get("相对基线回放变化", pd.NA)
        xgboost_coverage_delta = xgboost_summary_row.get("相对基线候选覆盖变化", pd.NA)
        xgboost_window_bias = xgboost_summary_row.get("窗口偏向读法", "窗口证据不足")

        if xgboost_label == "后验与回放双重支持":
            overall_text = (
                f"相对当前基线 {baseline_model_name}，XGBoost 同时显示出更好的后验分层和回放支持，"
                " 当前更像是值得继续保留并进一步观察的新模型。"
            )
        elif xgboost_label == "仅静态后验支持":
            overall_text = (
                f"相对当前基线 {baseline_model_name}，XGBoost 只在静态后验层面显示出一定改善，"
                " 但回放支持仍不足，现阶段更适合作为可继续观察的候选模型，而不是直接替代基线。"
            )
        elif xgboost_label == "仅回放局部支持":
            overall_text = (
                f"相对当前基线 {baseline_model_name}，XGBoost 只在部分回放窗口里显示出一定支持，"
                " 但静态后验分层尚未明确改善，当前证据仍偏局部。"
            )
        elif xgboost_label == "覆盖下降但质量未提升":
            overall_text = (
                "当前 XGBoost 更像是缩小了候选覆盖，却没有换来更清楚的后验或回放改善，"
                " 说明新增模型复杂度并没有自动转化为更高质量。"
            )
        elif xgboost_label == "样本有限 / 暂不可比":
            overall_text = (
                "当前 XGBoost 的候选后验或回放样本仍偏有限，暂时还不能判断它是否真的优于现有模型。"
            )
        else:
            overall_text = (
                f"相对当前基线 {baseline_model_name}，当前没有足够证据表明 XGBoost 带来了实质性增益；"
                " 这意味着它可以保留在研究层，但暂不应默认视为更优主模型。"
            )

        if pd.isna(xgboost_posterior_gain):
            posterior_text = (
                "当前 XGBoost 还没有形成稳定可比的候选层 vs 暂缓层后验差值。"
            )
        elif xgboost_posterior_gain > 0.01:
            posterior_text = (
                f"静态后验层面，XGBoost 相对 {baseline_model_name} 的候选层差值提升约 {xgboost_posterior_gain:.2%}；"
                f" 如果同时看到人工复核变化 {('-' if pd.isna(xgboost_review_gain) else f'{xgboost_review_gain:.2%}')},"
                " 说明这次增益更可能来自候选层本身，还是人工复核门也有同步改善。"
            )
        else:
            posterior_text = (
                f"静态后验层面，XGBoost 相对 {baseline_model_name} 没有拉开更清楚的候选层差值"
                f"（变化 {xgboost_posterior_gain:.2%}），说明新增模型未必真的改善了当前样本下的分层质量。"
            )

        if include_replay_review:
            if pd.isna(xgboost_replay_gain):
                replay_text = "当前 XGBoost 还没有形成可比的回放后验差值。"
            elif xgboost_replay_gain > 0.005:
                replay_text = (
                    f"回放复核层面，XGBoost 相对 {baseline_model_name} 的平均候选 vs 暂缓差值提升约 {xgboost_replay_gain:.2%}，"
                    " 说明它并不只是静态样本上看起来更强。"
                )
            else:
                replay_text = (
                    f"回放复核层面，XGBoost 相对 {baseline_model_name} 没有显示出稳定更好的跨日期差值"
                    f"（变化 {xgboost_replay_gain if not pd.isna(xgboost_replay_gain) else 0:.2%}），"
                    " 说明它的改善仍可能偏样本依赖。"
                )
        else:
            replay_text = "当前还没有运行模型回放复核；先运行滚动回放后，这里才会判断 XGBoost 是否在多个历史研究日里也真的有帮助。"

        coverage_parts = [
            f"当前 XGBoost 的窗口读法更偏向：{xgboost_window_bias}。"
        ]
        if not pd.isna(xgboost_coverage_delta):
            if xgboost_coverage_delta <= -2:
                coverage_parts.append(
                    f"相对 {baseline_model_name}，XGBoost 的候选覆盖减少了约 {int(abs(xgboost_coverage_delta))} 只股票。"
                )
            elif xgboost_coverage_delta >= 2:
                coverage_parts.append(
                    f"相对 {baseline_model_name}，XGBoost 的候选覆盖增加了约 {int(xgboost_coverage_delta)} 只股票。"
                )
        coverage_text = " ".join(coverage_parts)

    summary_df = summary_df.drop(
        columns=["_gain_rank", "_posterior_rank", "_replay_rank", "_hit_rank"]
    )

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "replay_summary_df": replay_summary_df,
        "replay_summary_display_df": replay_summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "model_count": int(summary_df["模型"].nunique()),
            "posterior_supported_model_count": posterior_supported_model_count,
            "replay_supported_model_count": replay_supported_model_count,
            "baseline_model": baseline_model_name,
            "leading_model": leading_model,
            "leading_label": leading_label,
            "xgboost_label": xgboost_label,
            "xgboost_keep_label": xgboost_keep_label,
            "chart_metric_label": chart_metric_label,
            "replay_ready": bool(include_replay_review),
        },
        "interpretation": {
            "overall_text": overall_text,
            "posterior_text": posterior_text,
            "replay_text": replay_text,
            "coverage_text": coverage_text,
            "caution_text": "模型复核只用于检查 XGBoost 是否真的改善候选质量、人工复核价值和回放后验支持；如果证据弱、混合或样本有限，就应如实理解为“当前没有证明它更好”，不构成投资建议。",
        },
    }


@st.cache_data(show_spinner=False)
def build_joint_combination_review(
    data_source,
    uploaded_df,
    ticker_list,
    start_date,
    end_date,
    primary_model_name,
    primary_strategy_mode,
    primary_strategy_label,
    trade_cost_rate,
    slippage_rate,
    robustness_window_count,
    validation_mode,
    selected_feature_groups,
    current_feature_columns,
    model_research_overview_df,
    feature_research_summary_df,
    rule_review_summary_df,
    model_review_summary_df,
    selected_ranking_metric,
    ranking_sort_ascending,
    current_rule_preset,
    current_rule_config=None,
    replay_step=10,
    horizons=None,
    max_replay_dates=MAX_WORKFLOW_REPLAY_DATES,
    include_replay_review=False,
):
    horizons = horizons or POSTERIOR_VALIDATION_HORIZONS
    current_rule_config = current_rule_config or {}

    def _empty_result(overall_text, posterior_text, replay_text):
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "replay_summary_df": pd.DataFrame(),
            "replay_summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "combo_count": 0,
                "posterior_supported_combo_count": 0,
                "replay_supported_combo_count": 0,
                "baseline_combo": None,
                "leading_combo": None,
                "leading_label": "当前无可比较组合",
                "chart_metric_label": "相对基线回放平均候选 vs 暂缓差值变化",
                "replay_ready": bool(include_replay_review),
            },
            "interpretation": {
                "overall_text": overall_text,
                "posterior_text": posterior_text,
                "replay_text": replay_text,
                "coverage_text": "当前联合比较仍处于样本较少、组合有限或结果不可比阶段。",
                "caution_text": "联合比较只用于帮助理解模型、特征组和规则预设在当前样本下的相对研究价值；它不是参数优化器，也不构成投资建议。",
            },
        }

    def _safe_delta(current_value, baseline_value):
        if pd.isna(current_value) or pd.isna(baseline_value):
            return pd.NA
        return current_value - baseline_value

    def _safe_ratio(numerator, denominator):
        if denominator is None or denominator == 0 or pd.isna(denominator):
            return pd.NA
        return numerator / denominator

    def _resolve_display_rule_label(rule_name):
        if rule_name == current_rule_preset:
            return f"{rule_name}（当前）"
        return rule_name

    def _build_joint_combo_label(row, baseline_combo_name):
        if row.get("组合名称") == baseline_combo_name:
            return "当前基线"

        posterior_gain = row.get("相对基线后验变化", pd.NA)
        replay_gain = row.get("相对基线回放变化", pd.NA)
        coverage_delta = row.get("相对基线候选覆盖变化", pd.NA)

        posterior_supported = not pd.isna(posterior_gain) and posterior_gain > 0.01
        replay_supported = not pd.isna(replay_gain) and replay_gain > 0.005
        coverage_lower = not pd.isna(coverage_delta) and coverage_delta <= -2

        if posterior_supported and replay_supported:
            return "后验与回放双重支持"
        if posterior_supported:
            return "仅静态后验支持"
        if replay_supported:
            return "仅回放局部支持"
        if coverage_lower and (
            (pd.isna(posterior_gain) or posterior_gain <= 0)
            and (pd.isna(replay_gain) or replay_gain <= 0)
        ):
            return "覆盖下降但质量未提升"
        if (
            pd.isna(row.get("10日候选 vs 暂缓差值", pd.NA))
            and pd.isna(row.get("回放平均候选 vs 暂缓差值", pd.NA))
        ):
            return "样本有限 / 暂不可比"
        return "未显示明显增益"

    def _build_combo_metric_reading(summary_row):
        horizon_pairs = [
            (5, summary_row.get("5日候选池平均后续收益", pd.NA)),
            (10, summary_row.get("10日候选池平均后续收益", pd.NA)),
            (20, summary_row.get("20日候选池平均后续收益", pd.NA)),
        ]
        valid_pairs = [(horizon, value) for horizon, value in horizon_pairs if not pd.isna(value)]
        if len(valid_pairs) < 2:
            return "窗口证据不足"
        best_horizon, best_value = max(valid_pairs, key=lambda item: item[1])
        worst_horizon, worst_value = min(valid_pairs, key=lambda item: item[1])
        if best_horizon == 5 and best_value > 0 and worst_horizon == 20:
            return "更偏短期窗口"
        if best_horizon == 20 and best_value > 0:
            return "更偏延伸窗口"
        if any(value > 0 for _, value in valid_pairs) and any(value <= 0 for _, value in valid_pairs):
            return "窗口读数分化"
        return "窗口表现相近"

    def _build_feature_option_map():
        normalized_groups = normalize_feature_group_selection(selected_feature_groups)
        feature_option_map = {}
        if normalized_groups:
            feature_option_map["当前启用特征组"] = normalized_groups
        for config_name, group_list in build_feature_research_configurations(normalized_groups):
            feature_option_map[config_name] = group_list
        return feature_option_map

    def _select_model_scope():
        available_models = []
        if model_research_overview_df is not None and not model_research_overview_df.empty:
            available_models.extend(model_research_overview_df["模型"].tolist())
        if model_review_summary_df is not None and not model_review_summary_df.empty:
            available_models.extend(model_review_summary_df["模型"].tolist())
        available_models = [model_name for model_name in MODEL_NAMES if model_name in available_models]

        baseline_model = _build_model_review_baseline_name(primary_model_name, available_models or MODEL_NAMES)
        current_model = primary_model_name if primary_model_name in (available_models or MODEL_NAMES) else baseline_model

        challenger_model = None
        if model_review_summary_df is not None and not model_review_summary_df.empty:
            non_baseline_df = model_review_summary_df[
                model_review_summary_df["模型"] != baseline_model
            ].copy()
            if not non_baseline_df.empty:
                prioritized_labels = {
                    "后验与回放双重支持": 0,
                    "仅静态后验支持": 1,
                    "仅回放局部支持": 2,
                    "未显示明显增益": 3,
                    "覆盖下降但质量未提升": 4,
                    "样本有限 / 暂不可比": 5,
                }
                non_baseline_df["_gain_rank"] = non_baseline_df["模型增益结论"].map(
                    lambda label: prioritized_labels.get(label, len(prioritized_labels))
                )
                non_baseline_df["_replay_rank"] = non_baseline_df["相对基线回放变化"].fillna(-999.0)
                non_baseline_df["_posterior_rank"] = non_baseline_df["相对基线后验变化"].fillna(-999.0)
                non_baseline_df = non_baseline_df.sort_values(
                    ["_gain_rank", "_replay_rank", "_posterior_rank"],
                    ascending=[True, False, False],
                )
                challenger_model = non_baseline_df.iloc[0]["模型"]

        if "XGBoost" in (available_models or MODEL_NAMES) and "XGBoost" != baseline_model:
            challenger_model = "XGBoost"

        return {
            "baseline": baseline_model,
            "current": current_model,
            "challenger": challenger_model if challenger_model else current_model,
        }

    def _select_feature_scope(feature_option_map):
        normalized_groups = normalize_feature_group_selection(selected_feature_groups)
        current_feature_name = "当前启用特征组"
        challenger_name = current_feature_name

        if feature_research_summary_df is not None and not feature_research_summary_df.empty:
            sorted_feature_df = feature_research_summary_df.copy()
            sorted_feature_df["_return_rank"] = sorted_feature_df["成本后超额收益"].fillna(-999.0)
            sorted_feature_df["_f1_rank"] = sorted_feature_df["F1"].fillna(-999.0)
            sorted_feature_df = sorted_feature_df.sort_values(
                ["_return_rank", "_f1_rank"],
                ascending=[False, False],
            )
            for _, row in sorted_feature_df.iterrows():
                candidate_name = row["配置名称"]
                candidate_groups = feature_option_map.get(candidate_name)
                if candidate_groups and tuple(candidate_groups) != tuple(normalized_groups):
                    challenger_name = candidate_name
                    break
        elif "全部特征" in feature_option_map and tuple(feature_option_map["全部特征"]) != tuple(normalized_groups):
            challenger_name = "全部特征"

        return {
            "current": current_feature_name,
            "challenger": challenger_name,
        }

    def _select_rule_scope():
        baseline_rule = DEFAULT_CANDIDATE_RULE_PRESET
        current_rule = current_rule_preset or DEFAULT_CANDIDATE_RULE_PRESET
        challenger_rule = current_rule

        if rule_review_summary_df is not None and not rule_review_summary_df.empty:
            non_baseline_df = rule_review_summary_df[
                rule_review_summary_df["规则设定"] != baseline_rule
            ].copy()
            if not non_baseline_df.empty:
                prioritized_labels = {
                    "后验与回放双重支持": 0,
                    "仅静态后验支持": 1,
                    "仅回放局部支持": 2,
                    "未显示明显增益": 3,
                    "覆盖下降但质量未提升": 4,
                    "样本有限 / 暂不可比": 5,
                }
                non_baseline_df["_gain_rank"] = non_baseline_df["规则增益结论"].map(
                    lambda label: prioritized_labels.get(label, len(prioritized_labels))
                )
                non_baseline_df["_replay_rank"] = non_baseline_df["相对中性基线回放变化"].fillna(-999.0)
                non_baseline_df["_posterior_rank"] = non_baseline_df["相对中性基线后验变化"].fillna(-999.0)
                non_baseline_df = non_baseline_df.sort_values(
                    ["_gain_rank", "_replay_rank", "_posterior_rank"],
                    ascending=[True, False, False],
                )
                challenger_rule = non_baseline_df.iloc[0]["规则设定"]

        return {
            "baseline": baseline_rule,
            "current": current_rule,
            "challenger": challenger_rule,
        }

    def _build_combo_specs(model_scope, feature_scope, rule_scope):
        feature_option_map = _build_feature_option_map()
        current_feature_groups = feature_option_map.get(feature_scope["current"], normalize_feature_group_selection(selected_feature_groups))
        challenger_feature_groups = feature_option_map.get(feature_scope["challenger"], current_feature_groups)

        combo_specs = [
            {
                "combo_name": "基线组合",
                "combo_type": "基线参考",
                "model_name": model_scope["baseline"],
                "feature_name": feature_scope["current"],
                "feature_groups": current_feature_groups,
                "rule_preset": rule_scope["baseline"],
                "rule_source": "preset",
            },
            {
                "combo_name": "当前工作区组合",
                "combo_type": "当前设定",
                "model_name": model_scope["current"],
                "feature_name": feature_scope["current"],
                "feature_groups": current_feature_groups,
                "rule_preset": rule_scope["current"],
                "rule_source": "current",
            },
        ]

        if model_scope["challenger"] != model_scope["current"]:
            combo_specs.append(
                {
                    "combo_name": "模型挑战者",
                    "combo_type": "仅替换模型",
                    "model_name": model_scope["challenger"],
                    "feature_name": feature_scope["current"],
                    "feature_groups": current_feature_groups,
                    "rule_preset": rule_scope["current"],
                    "rule_source": "current",
                }
            )

        if tuple(challenger_feature_groups) != tuple(current_feature_groups):
            combo_specs.append(
                {
                    "combo_name": "特征挑战者",
                    "combo_type": "仅替换特征组",
                    "model_name": model_scope["current"],
                    "feature_name": feature_scope["challenger"],
                    "feature_groups": challenger_feature_groups,
                    "rule_preset": rule_scope["current"],
                    "rule_source": "current",
                }
            )

        if rule_scope["challenger"] != rule_scope["current"]:
            combo_specs.append(
                {
                    "combo_name": "规则挑战者",
                    "combo_type": "仅替换规则",
                    "model_name": model_scope["current"],
                    "feature_name": feature_scope["current"],
                    "feature_groups": current_feature_groups,
                    "rule_preset": rule_scope["challenger"],
                    "rule_source": "preset",
                }
            )

        if (
            model_scope["challenger"] != model_scope["current"]
            or tuple(challenger_feature_groups) != tuple(current_feature_groups)
            or rule_scope["challenger"] != rule_scope["current"]
        ):
            combo_specs.append(
                {
                    "combo_name": "联合挑战者",
                    "combo_type": "联合替换",
                    "model_name": model_scope["challenger"],
                    "feature_name": feature_scope["challenger"],
                    "feature_groups": challenger_feature_groups,
                    "rule_preset": rule_scope["challenger"],
                    "rule_source": "preset" if rule_scope["challenger"] != rule_scope["current"] else "current",
                }
            )

        deduped_spec_map = {}
        for combo_spec in combo_specs:
            feature_groups = normalize_feature_group_selection(combo_spec["feature_groups"])
            feature_columns = get_feature_columns_for_groups(feature_groups)
            if not feature_columns:
                continue
            combo_key = (
                combo_spec["model_name"],
                tuple(feature_groups),
                combo_spec["rule_preset"],
            )
            combo_spec["feature_groups"] = feature_groups
            combo_spec["feature_columns"] = feature_columns
            existing_spec = deduped_spec_map.get(combo_key)
            if existing_spec is None:
                deduped_spec_map[combo_key] = combo_spec
            elif combo_spec["combo_name"] == "当前工作区组合":
                deduped_spec_map[combo_key] = combo_spec
        return list(deduped_spec_map.values())

    def _build_combo_variant_row(combo_spec):
        def _empty_combo_row(model_comment, resolved_rule_config):
            return {
                "row": {
                    "组合名称": combo_spec["combo_name"],
                    "组合类型": combo_spec["combo_type"],
                    "模型": combo_spec["model_name"],
                    "模型简称": get_model_short_name(combo_spec["model_name"]),
                    "特征配置": combo_spec["feature_name"],
                    "使用的特征组": " + ".join(combo_spec["feature_groups"]),
                    "规则设定": _resolve_display_rule_label(combo_spec["rule_preset"]),
                    "规则分组": resolved_rule_config.get("rule_group_label", "当前无"),
                    "持有/退出风格": resolved_rule_config.get("holding_rule_label", "当前无"),
                    "横截面纳入股票数": 0,
                    "候选池股票数": 0,
                    "观察池股票数": 0,
                    "暂不考虑股票数": 0,
                    "可人工复核数": 0,
                    "需谨慎复核数": 0,
                    "当前暂缓数": 0,
                    "5日候选池平均后续收益": pd.NA,
                    "10日候选池平均后续收益": pd.NA,
                    "20日候选池平均后续收益": pd.NA,
                    "5日候选池正收益率": pd.NA,
                    "10日候选池正收益率": pd.NA,
                    "20日候选池正收益率": pd.NA,
                    "10日可人工复核平均后续收益": pd.NA,
                    "10日可人工复核正收益率": pd.NA,
                    "10日候选 vs 观察差值": pd.NA,
                    "10日候选 vs 暂缓差值": pd.NA,
                    "10日人工复核 vs 暂缓差值": pd.NA,
                    "窗口偏向读法": "窗口证据不足",
                    "联合后验读数": "当前组合未形成有效结果",
                    "联合主结论": model_comment,
                },
                "replay_row": {},
            }

        def _get_summary_value(source_df, system_label, tier_name, horizon, column_name):
            return _safe_get_posterior_summary_value(
                source_df,
                system_label,
                tier_name,
                horizon,
                column_name,
            )

        def _build_gap(top_value, bottom_value):
            if pd.isna(top_value) or pd.isna(bottom_value):
                return pd.NA
            return top_value - bottom_value

        summary_df, summary_meta = build_cross_sectional_summary(
            data_source,
            uploaded_df,
            ticker_list,
            start_date,
            end_date,
            combo_spec["model_name"],
            primary_strategy_mode,
            primary_strategy_label,
            trade_cost_rate,
            slippage_rate,
            robustness_window_count,
            validation_mode,
            combo_spec["feature_columns"],
        )
        resolved_rule_config = build_candidate_rule_config(
            current_rule_config if combo_spec["rule_source"] == "current" else {},
            rule_preset=combo_spec["rule_preset"],
            total_count=len(summary_df),
        )
        if summary_df.empty:
            return _empty_combo_row(
                summary_meta.get("message", "当前组合还没有形成可用于比较的横截面结果。"),
                resolved_rule_config,
            )

        ranking_prepared = prepare_batch_ranking_data(
            summary_df,
            selected_ranking_metric,
            "全部",
            ranking_sort_ascending,
        )
        ranking_full_df = ranking_prepared["ranking_full_df"]
        if ranking_full_df.empty:
            return _empty_combo_row("当前组合没有形成可用于候选池排序的横截面结果。", resolved_rule_config)

        candidate_prepared = prepare_candidate_pool_data(
            summary_df,
            ranking_full_df,
            resolved_rule_config,
        )
        candidate_df = candidate_prepared["candidate_df"]
        candidate_summary = candidate_prepared["summary"]
        review_prepared = build_candidate_manual_review_gate(
            candidate_df,
            pd.DataFrame(),
            pd.DataFrame(),
            resolved_rule_config,
        )
        posterior_prepared = build_candidate_posterior_validation(
            candidate_df,
            review_prepared["summary_df"],
            data_source,
            uploaded_df,
            start_date,
            end_date,
            rule_config=resolved_rule_config,
        )
        posterior_summary_df = posterior_prepared["summary_df"]

        candidate_avg_5 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 5, "平均后续收益")
        candidate_avg_10 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 10, "平均后续收益")
        candidate_avg_20 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 20, "平均后续收益")
        candidate_hit_5 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 5, "正收益比例")
        candidate_hit_10 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 10, "正收益比例")
        candidate_hit_20 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 20, "正收益比例")
        watch_avg_10 = _get_summary_value(posterior_summary_df, "候选池分层", "观察池", 10, "平均后续收益")
        defer_avg_10 = _get_summary_value(posterior_summary_df, "候选池分层", "暂不考虑", 10, "平均后续收益")
        review_ready_avg_10 = _get_summary_value(posterior_summary_df, "人工复核门", "可人工复核", 10, "平均后续收益")
        review_ready_hit_10 = _get_summary_value(posterior_summary_df, "人工复核门", "可人工复核", 10, "正收益比例")
        review_defer_avg_10 = _get_summary_value(posterior_summary_df, "人工复核门", "当前暂缓", 10, "平均后续收益")

        candidate_vs_watch_gap_10 = _build_gap(candidate_avg_10, watch_avg_10)
        candidate_vs_defer_gap_10 = _build_gap(candidate_avg_10, defer_avg_10)
        review_gate_gap_10 = _build_gap(review_ready_avg_10, review_defer_avg_10)

        row = {
            "组合名称": combo_spec["combo_name"],
            "组合类型": combo_spec["combo_type"],
            "模型": combo_spec["model_name"],
            "模型简称": get_model_short_name(combo_spec["model_name"]),
            "特征配置": combo_spec["feature_name"],
            "使用的特征组": " + ".join(combo_spec["feature_groups"]),
            "规则设定": _resolve_display_rule_label(combo_spec["rule_preset"]),
            "规则分组": resolved_rule_config.get("rule_group_label", "当前无"),
            "持有/退出风格": resolved_rule_config.get("holding_rule_label", "当前无"),
            "横截面纳入股票数": int(summary_meta.get("executed_count", len(summary_df))),
            "候选池股票数": candidate_summary["candidate_count"],
            "观察池股票数": candidate_summary["watch_count"],
            "暂不考虑股票数": candidate_summary["deprioritized_count"],
            "可人工复核数": review_prepared["metrics"].get("review_ready_count", 0),
            "需谨慎复核数": review_prepared["metrics"].get("review_cautious_count", 0),
            "当前暂缓数": review_prepared["metrics"].get("review_defer_count", 0),
            "5日候选池平均后续收益": candidate_avg_5,
            "10日候选池平均后续收益": candidate_avg_10,
            "20日候选池平均后续收益": candidate_avg_20,
            "5日候选池正收益率": candidate_hit_5,
            "10日候选池正收益率": candidate_hit_10,
            "20日候选池正收益率": candidate_hit_20,
            "10日可人工复核平均后续收益": review_ready_avg_10,
            "10日可人工复核正收益率": review_ready_hit_10,
            "10日候选 vs 观察差值": candidate_vs_watch_gap_10,
            "10日候选 vs 暂缓差值": candidate_vs_defer_gap_10,
            "10日人工复核 vs 暂缓差值": review_gate_gap_10,
            "窗口偏向读法": _build_combo_metric_reading(
                {
                    "5日候选池平均后续收益": candidate_avg_5,
                    "10日候选池平均后续收益": candidate_avg_10,
                    "20日候选池平均后续收益": candidate_avg_20,
                }
            ),
            "联合后验读数": _build_candidate_rule_usefulness_label(
                candidate_summary["candidate_count"],
                candidate_vs_watch_gap_10,
                candidate_vs_defer_gap_10,
                candidate_avg_10,
            ),
            "联合主结论": posterior_prepared.get("interpretation", {}).get(
                "summary_text",
                "当前后验证据仍有限。",
            ),
        }

        replay_row = {"组合名称": combo_spec["combo_name"]}
        if include_replay_review:
            replay_prepared = build_candidate_workflow_replay(
                data_source,
                uploaded_df,
                ticker_list,
                start_date,
                end_date,
                combo_spec["model_name"],
                primary_strategy_mode,
                primary_strategy_label,
                trade_cost_rate,
                slippage_rate,
                robustness_window_count,
                validation_mode,
                combo_spec["feature_columns"],
                selected_ranking_metric,
                ranking_sort_ascending,
                combo_spec["rule_preset"],
                current_rule_config=resolved_rule_config,
                replay_step=replay_step,
                horizons=horizons,
                max_replay_dates=max_replay_dates,
            )
            timeline_df = replay_prepared.get("timeline_df", pd.DataFrame())
            evidence_metrics = replay_prepared.get("evidence_metrics", {})
            scorecard_metrics = replay_prepared.get("scorecard_metrics", {})
            scorecard_interpretation = replay_prepared.get("scorecard_interpretation", {})

            effective_posterior_date_count = int(
                replay_prepared.get("metrics", {}).get("effective_posterior_date_count", 0)
            )
            positive_gap_date_count = (
                int((timeline_df["10日候选 vs 暂缓差值"] > 0).sum())
                if not timeline_df.empty and "10日候选 vs 暂缓差值" in timeline_df.columns
                else 0
            )
            replay_row.update(
                {
                    "有效回放日期数": effective_posterior_date_count,
                    "正后验差值日期数": positive_gap_date_count,
                    "回放命中率": _safe_ratio(
                        positive_gap_date_count, effective_posterior_date_count
                    ),
                    "回放平均候选池股票数": (
                        timeline_df["候选池股票数"].mean()
                        if not timeline_df.empty and "候选池股票数" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均可人工复核数": (
                        timeline_df["可人工复核数"].mean()
                        if not timeline_df.empty and "可人工复核数" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均10日候选池平均后续收益": (
                        timeline_df["10日候选池平均后续收益"].mean()
                        if not timeline_df.empty and "10日候选池平均后续收益" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均候选 vs 暂缓差值": (
                        timeline_df["10日候选 vs 暂缓差值"].mean()
                        if not timeline_df.empty and "10日候选 vs 暂缓差值" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均人工复核 vs 暂缓差值": (
                        timeline_df["10日人工复核 vs 暂缓差值"].mean()
                        if not timeline_df.empty and "10日人工复核 vs 暂缓差值" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放最佳窗口": scorecard_metrics.get("best_horizon_label", "当前无可比较窗口"),
                    "回放证据等级": evidence_metrics.get("overall_label", "证据偏弱"),
                    "回放后验读数": scorecard_metrics.get(
                        "effectiveness_label", "当前工作流后验证据仍有限"
                    ),
                    "回放复核说明": scorecard_interpretation.get(
                        "overall_text", "当前联合组合回放结果仍有限。"
                    ),
                }
            )
        return {
            "row": row,
            "replay_row": replay_row,
        }

    if not ticker_list:
        return _empty_result(
            "当前还没有可用于联合比较的股票池。",
            "完成多股票研究并形成候选池后，这里会比较模型、特征组和规则预设的代表性组合。",
            "运行滚动回放后，这里会补充这些组合在多个历史研究日里的复核读法。",
        )

    feature_option_map = _build_feature_option_map()
    if not feature_option_map:
        return _empty_result(
            "当前还没有可用于联合比较的特征组。",
            "至少保留一个可用特征组后，这里才会生成代表性组合比较。",
            "运行滚动回放后，这里会补充这些组合的跨日期复核读法。",
        )

    model_scope = _select_model_scope()
    feature_scope = _select_feature_scope(feature_option_map)
    rule_scope = _select_rule_scope()
    combo_specs = _build_combo_specs(model_scope, feature_scope, rule_scope)

    combo_rows = []
    replay_rows = []
    for combo_spec in combo_specs:
        combo_prepared = _build_combo_variant_row(combo_spec)
        combo_rows.append(combo_prepared["row"])
        if include_replay_review and combo_prepared.get("replay_row"):
            replay_rows.append(combo_prepared["replay_row"])

    summary_df = pd.DataFrame(combo_rows)
    replay_summary_df = pd.DataFrame(replay_rows)
    if summary_df.empty:
        return _empty_result(
            "当前还没有形成可用的联合比较结果。",
            "完成多股票研究后，这里会比较少量代表性模型 × 特征组 × 规则组合的后验差值。",
            "运行滚动回放后，这里会补充不同组合在多个研究日里的复核读法。",
        )

    baseline_combo_name = "基线组合"
    baseline_row = summary_df[summary_df["组合名称"] == baseline_combo_name]
    baseline_candidate_gap = baseline_row["10日候选 vs 暂缓差值"].iloc[0] if not baseline_row.empty else pd.NA
    baseline_review_gap = baseline_row["10日人工复核 vs 暂缓差值"].iloc[0] if not baseline_row.empty else pd.NA
    baseline_candidate_count = baseline_row["候选池股票数"].iloc[0] if not baseline_row.empty else pd.NA

    if replay_summary_df.empty:
        for column_name in [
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
            "回放复核说明",
        ]:
            summary_df[column_name] = pd.NA
        baseline_replay_gap = pd.NA
    else:
        summary_df = summary_df.merge(replay_summary_df, on="组合名称", how="left")
        replay_baseline_row = replay_summary_df[replay_summary_df["组合名称"] == baseline_combo_name]
        baseline_replay_gap = (
            replay_baseline_row["回放平均候选 vs 暂缓差值"].iloc[0]
            if not replay_baseline_row.empty
            else pd.NA
        )

    summary_df["相对基线后验变化"] = summary_df["10日候选 vs 暂缓差值"].map(
        lambda value: _safe_delta(value, baseline_candidate_gap)
    )
    summary_df["相对基线人工复核变化"] = summary_df["10日人工复核 vs 暂缓差值"].map(
        lambda value: _safe_delta(value, baseline_review_gap)
    )
    summary_df["相对基线回放变化"] = summary_df["回放平均候选 vs 暂缓差值"].map(
        lambda value: _safe_delta(value, baseline_replay_gap)
    )
    summary_df["相对基线候选覆盖变化"] = summary_df["候选池股票数"].map(
        lambda value: _safe_delta(value, baseline_candidate_count)
    )
    summary_df["联合结论"] = summary_df.apply(
        lambda row: _build_joint_combo_label(row, baseline_combo_name),
        axis=1,
    )

    posterior_supported_combo_count = int(
        (
            (summary_df["组合名称"] != baseline_combo_name)
            & (summary_df["相对基线后验变化"].fillna(-999) > 0.01)
        ).sum()
    )
    replay_supported_combo_count = int(
        (
            (summary_df["组合名称"] != baseline_combo_name)
            & (summary_df["相对基线回放变化"].fillna(-999) > 0.005)
        ).sum()
    )

    prioritized_labels = [
        "后验与回放双重支持",
        "仅静态后验支持",
        "仅回放局部支持",
        "未显示明显增益",
        "覆盖下降但质量未提升",
        "样本有限 / 暂不可比",
        "当前基线",
    ]
    label_rank_map = {label: index for index, label in enumerate(prioritized_labels)}
    summary_df["_gain_rank"] = summary_df["联合结论"].map(
        lambda label: label_rank_map.get(label, len(label_rank_map))
    )
    summary_df["_replay_rank"] = summary_df["相对基线回放变化"].fillna(-999.0)
    summary_df["_posterior_rank"] = summary_df["相对基线后验变化"].fillna(-999.0)
    summary_df["_coverage_rank"] = summary_df["相对基线候选覆盖变化"].fillna(-999.0)
    leading_df = summary_df.sort_values(
        ["_gain_rank", "_replay_rank", "_posterior_rank", "_coverage_rank"],
        ascending=[True, False, False, False],
    ).copy()
    leading_combo = leading_df.iloc[0]["组合名称"] if not leading_df.empty else None
    leading_label = leading_df.iloc[0]["联合结论"] if not leading_df.empty else "当前无可比较组合"

    chart_metric_label = (
        "相对基线回放平均候选 vs 暂缓差值变化"
        if include_replay_review and summary_df["相对基线回放变化"].notna().any()
        else "相对基线10日候选 vs 暂缓差值变化"
    )
    chart_metric_key = (
        "相对基线回放变化"
        if chart_metric_label == "相对基线回放平均候选 vs 暂缓差值变化"
        else "相对基线后验变化"
    )
    chart_df = summary_df[summary_df[chart_metric_key].notna()].copy()
    chart_df["图指标"] = chart_df[chart_metric_key]
    chart_df["图指标标签"] = chart_df["图指标"].map(lambda value: f"{value:.2%}")
    chart_df = chart_df.sort_values("图指标", ascending=True).reset_index(drop=True)

    summary_display_df = summary_df.copy()
    for column in [
        "5日候选池平均后续收益",
        "10日候选池平均后续收益",
        "20日候选池平均后续收益",
        "5日候选池正收益率",
        "10日候选池正收益率",
        "20日候选池正收益率",
        "10日可人工复核平均后续收益",
        "10日可人工复核正收益率",
        "10日候选 vs 观察差值",
        "10日候选 vs 暂缓差值",
        "10日人工复核 vs 暂缓差值",
        "回放命中率",
        "回放平均10日候选池平均后续收益",
        "回放平均候选 vs 暂缓差值",
        "回放平均人工复核 vs 暂缓差值",
        "相对基线后验变化",
        "相对基线人工复核变化",
        "相对基线回放变化",
    ]:
        if column in summary_display_df.columns:
            summary_display_df[column] = summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )
    for column in [
        "横截面纳入股票数",
        "候选池股票数",
        "观察池股票数",
        "暂不考虑股票数",
        "可人工复核数",
        "需谨慎复核数",
        "当前暂缓数",
        "有效回放日期数",
        "正后验差值日期数",
        "相对基线候选覆盖变化",
    ]:
        if column in summary_display_df.columns:
            summary_display_df[column] = summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else int(value)
            )
    for column in ["回放平均候选池股票数", "回放平均可人工复核数"]:
        if column in summary_display_df.columns:
            summary_display_df[column] = summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.1f}"
            )

    replay_summary_display_df = replay_summary_df.copy()
    if not replay_summary_display_df.empty:
        for column in [
            "回放命中率",
            "回放平均10日候选池平均后续收益",
            "回放平均候选 vs 暂缓差值",
            "回放平均人工复核 vs 暂缓差值",
        ]:
            replay_summary_display_df[column] = replay_summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )
        for column in ["回放平均候选池股票数", "回放平均可人工复核数"]:
            replay_summary_display_df[column] = replay_summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.1f}"
            )

    current_combo_row = summary_df[summary_df["组合名称"] == "当前工作区组合"]
    current_combo_row = current_combo_row.iloc[0] if not current_combo_row.empty else None
    leading_combo_row = summary_df[summary_df["组合名称"] == leading_combo]
    leading_combo_row = leading_combo_row.iloc[0] if not leading_combo_row.empty else None

    if leading_combo_row is None:
        overall_text = "当前联合比较还没有形成足够可读的结果。"
    else:
        overall_text = (
            f"当前 {leading_combo_row['组合名称']} 相对更值得继续观察"
            f"（{leading_combo_row['模型']} × {leading_combo_row['特征配置']} × {leading_combo_row['规则设定']}），"
            f" 但它的结论仍需要结合 {leading_combo_row['联合结论']} 和样本覆盖一起理解。"
        )

    if current_combo_row is None:
        posterior_text = "当前工作区组合还没有形成稳定可比的候选层后验结果。"
    else:
        current_gain = current_combo_row.get("相对基线后验变化", pd.NA)
        if pd.isna(current_gain):
            posterior_text = "当前工作区组合还没有形成可比的候选层 vs 暂缓层后验差值。"
        elif current_gain > 0.01:
            posterior_text = (
                f"当前工作区组合相对基线的 10 日候选 vs 暂缓差值提升约 {current_gain:.2%}，"
                " 说明当前模型、特征组和规则的组合在静态后验层面暂时更像是有帮助的。"
            )
        else:
            posterior_text = (
                f"当前工作区组合相对基线的静态后验提升仍不明显（变化 {current_gain:.2%}），"
                " 说明单看当前样本，还不能说明组合升级已经带来实质性改善。"
            )

    if include_replay_review and leading_combo_row is not None:
        replay_gain = leading_combo_row.get("相对基线回放变化", pd.NA)
        if pd.isna(replay_gain):
            replay_text = "当前联合比较的回放样本仍偏有限，还不能稳定判断哪组组合在跨日期上更有帮助。"
        elif replay_gain > 0.005:
            replay_text = (
                f"跨日期复核层面，{leading_combo_row['组合名称']} 相对基线的平均候选 vs 暂缓差值提升约 {replay_gain:.2%}，"
                " 说明它并不只是静态样本里看起来更强。"
            )
        else:
            replay_text = (
                f"当前领先组合在回放层面的改善仍不稳定（变化 {replay_gain:.2%}），"
                " 说明现阶段更多像是局部窗口优势，而不是明确的持续增益。"
            )
    else:
        replay_text = "当前还没有运行联合组合回放复核；先运行滚动回放后，这里才会判断哪组组合在多个历史研究日里也更有帮助。"

    limited_combo_count = int((summary_df["联合结论"] == "样本有限 / 暂不可比").sum())
    coverage_text = (
        f"当前共纳入 {len(summary_df)} 组代表性组合。"
        f" 其中 {limited_combo_count} 组仍偏样本有限；如果看到某组覆盖下降但质量没有同步提升，应如实理解为“当前没有证明它更好”。"
    )

    summary_df = summary_df.drop(
        columns=["_gain_rank", "_replay_rank", "_posterior_rank", "_coverage_rank"]
    )

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "replay_summary_df": replay_summary_df,
        "replay_summary_display_df": replay_summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "combo_count": int(summary_df["组合名称"].nunique()),
            "posterior_supported_combo_count": posterior_supported_combo_count,
            "replay_supported_combo_count": replay_supported_combo_count,
            "baseline_combo": baseline_combo_name,
            "leading_combo": leading_combo,
            "leading_label": leading_label,
            "chart_metric_label": chart_metric_label,
            "replay_ready": bool(include_replay_review),
        },
        "interpretation": {
            "overall_text": overall_text,
            "posterior_text": posterior_text,
            "replay_text": replay_text,
            "coverage_text": coverage_text,
            "caution_text": "联合比较只用于帮助理解模型、特征组和规则预设在当前样本下的相对研究价值；它不是参数优化器，也不构成投资建议。",
        },
    }


@st.cache_data(show_spinner=False)
def build_broader_coverage_validation(
    data_source,
    uploaded_df,
    ticker_list,
    start_date,
    end_date,
    joint_summary_df,
    primary_strategy_mode,
    primary_strategy_label,
    trade_cost_rate,
    slippage_rate,
    robustness_window_count,
    validation_mode,
    selected_ranking_metric,
    ranking_sort_ascending,
    current_rule_preset,
    current_rule_config=None,
    replay_step=10,
    horizons=None,
    max_replay_dates=MAX_WORKFLOW_REPLAY_DATES,
    include_replay_review=False,
    expanded_ticker_limit=BROAD_VALIDATION_TICKER_LIMIT,
):
    horizons = horizons or POSTERIOR_VALIDATION_HORIZONS
    current_rule_config = current_rule_config or {}

    def _empty_result(overall_text, posterior_text, replay_text):
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "combo_count": 0,
                "supported_combo_count": 0,
                "weakened_combo_count": 0,
                "leading_combo": None,
                "leading_label": "当前无可比较组合",
                "expanded_ticker_limit": 0,
                "expanded_replay_dates": 0,
                "chart_metric_label": "相对广覆盖基线回放平均候选 vs 暂缓差值变化",
                "replay_ready": bool(include_replay_review),
            },
            "interpretation": {
                "overall_text": overall_text,
                "posterior_text": posterior_text,
                "replay_text": replay_text,
                "coverage_text": "当前广覆盖验证仍处于样本较少、组合有限或结果不可比阶段。",
                "caution_text": "广覆盖验证只用于研究比较，帮助判断组合在更大股票池和更广回放覆盖下是否仍然有帮助；它不构成投资建议。",
            },
        }

    def _safe_delta(current_value, baseline_value):
        if pd.isna(current_value) or pd.isna(baseline_value):
            return pd.NA
        return current_value - baseline_value

    def _safe_ratio(numerator, denominator):
        if denominator is None or denominator == 0 or pd.isna(denominator):
            return pd.NA
        return numerator / denominator

    def _get_accumulation_value(source_df, system_label, tier_name, horizon, column_name):
        if source_df.empty:
            return pd.NA
        selected_df = source_df[
            (source_df["分层体系"] == system_label)
            & (source_df["层级"] == tier_name)
            & (source_df["后验天数"] == horizon)
        ]
        if selected_df.empty:
            return pd.NA
        return selected_df.iloc[0].get(column_name, pd.NA)

    def _strip_rule_display_label(rule_name):
        return str(rule_name).replace("（当前）", "").strip()

    def _build_coverage_label(row, baseline_combo_name):
        if row.get("组合名称") == baseline_combo_name:
            return "当前基线"

        broader_posterior_gain = row.get("相对广覆盖基线后验变化", pd.NA)
        broader_replay_gain = row.get("相对广覆盖基线回放变化", pd.NA)
        original_posterior_change = row.get("相对原联合层后验变化", pd.NA)
        original_replay_change = row.get("相对原联合层回放变化", pd.NA)

        broader_supported = (
            (not pd.isna(broader_posterior_gain) and broader_posterior_gain > 0.01)
            or (not pd.isna(broader_replay_gain) and broader_replay_gain > 0.005)
        )
        weakened = (
            (not pd.isna(original_posterior_change) and original_posterior_change < -0.01)
            or (not pd.isna(original_replay_change) and original_replay_change < -0.005)
        )

        if pd.isna(row.get("广覆盖候选 vs 暂缓差值", pd.NA)) and pd.isna(
            row.get("广覆盖回放平均候选 vs 暂缓差值", pd.NA)
        ):
            return "样本有限 / 暂不可比"
        if broader_supported and not weakened:
            return "扩大覆盖后仍相对更强"
        if broader_supported and weakened:
            return "扩大覆盖后仍有优势但边际减弱"
        if weakened:
            return "扩大覆盖后有所减弱"
        if (
            (not pd.isna(original_posterior_change) and abs(original_posterior_change) < 0.01)
            or (not pd.isna(original_replay_change) and abs(original_replay_change) < 0.005)
        ):
            return "证据仍混合"
        return "扩大覆盖后未显示明显增益"

    def _select_combo_rows():
        if joint_summary_df is None or joint_summary_df.empty:
            return pd.DataFrame()
        selected_rows = []
        selected_names = set()

        def _add_row_if_present(combo_name):
            combo_df = joint_summary_df[joint_summary_df["组合名称"] == combo_name]
            if not combo_df.empty and combo_name not in selected_names:
                selected_rows.append(combo_df.iloc[0])
                selected_names.add(combo_name)

        _add_row_if_present("基线组合")
        _add_row_if_present("当前工作区组合")

        non_selected_df = joint_summary_df[
            ~joint_summary_df["组合名称"].isin(selected_names)
        ].copy()
        if not non_selected_df.empty:
            prioritized_labels = {
                "后验与回放双重支持": 0,
                "仅静态后验支持": 1,
                "仅回放局部支持": 2,
                "未显示明显增益": 3,
                "覆盖下降但质量未提升": 4,
                "样本有限 / 暂不可比": 5,
                "当前基线": 6,
            }
            non_selected_df["_gain_rank"] = non_selected_df["联合结论"].map(
                lambda label: prioritized_labels.get(label, len(prioritized_labels))
            )
            non_selected_df["_replay_rank"] = non_selected_df["相对基线回放变化"].fillna(-999.0)
            non_selected_df["_posterior_rank"] = non_selected_df["相对基线后验变化"].fillna(-999.0)
            non_selected_df = non_selected_df.sort_values(
                ["_gain_rank", "_replay_rank", "_posterior_rank"],
                ascending=[True, False, False],
            )
            selected_rows.append(non_selected_df.iloc[0])
            selected_names.add(non_selected_df.iloc[0]["组合名称"])

        for preferred_name in ["联合挑战者", "模型挑战者", "特征挑战者", "规则挑战者"]:
            if len(selected_rows) >= 4:
                break
            _add_row_if_present(preferred_name)

        return pd.DataFrame(selected_rows)

    if not ticker_list:
        return _empty_result(
            "当前还没有可用于广覆盖验证的股票池。",
            "完成多股票研究后，这里会把代表性组合放进更大的股票池里继续检验。",
            "运行滚动回放后，这里会把代表性组合放进更广回放覆盖里继续检验。",
        )

    selected_combo_df = _select_combo_rows()
    if selected_combo_df.empty:
        return _empty_result(
            "当前还没有可用于广覆盖验证的联合组合结果。",
            "先生成联合比较后，这里才会对代表性组合做更大股票池验证。",
            "运行滚动回放后，这里会补充这些组合在更广回放覆盖下的读法。",
        )

    expanded_ticker_limit = min(
        len(ticker_list),
        max(BROAD_VALIDATION_TICKER_LIMIT + 6, int(expanded_ticker_limit)),
    )
    expanded_replay_dates = min(36, max(int(max_replay_dates), 18))

    summary_rows = []
    for _, combo_row in selected_combo_df.iterrows():
        feature_groups = normalize_feature_group_selection(
            [item.strip() for item in str(combo_row.get("使用的特征组", "")).split(" + ") if item.strip()]
        )
        feature_columns = get_feature_columns_for_groups(feature_groups)
        if not feature_columns:
            continue

        rule_display_label = str(combo_row.get("规则设定", current_rule_preset))
        resolved_rule_preset = _strip_rule_display_label(rule_display_label)
        use_current_rule_config = "（当前）" in rule_display_label or (
            combo_row.get("组合名称") == "当前工作区组合"
            and resolved_rule_preset == current_rule_preset
        )

        broader_summary_df, broader_summary_meta = build_cross_sectional_summary(
            data_source,
            uploaded_df,
            ticker_list,
            start_date,
            end_date,
            combo_row["模型"],
            primary_strategy_mode,
            primary_strategy_label,
            trade_cost_rate,
            slippage_rate,
            robustness_window_count,
            validation_mode,
            feature_columns,
            max_tickers=expanded_ticker_limit,
        )

        resolved_rule_config = build_candidate_rule_config(
            current_rule_config if use_current_rule_config else {},
            rule_preset=resolved_rule_preset,
            total_count=len(broader_summary_df),
        )

        if broader_summary_df.empty:
            summary_rows.append(
                {
                    "组合名称": combo_row["组合名称"],
                    "组合类型": combo_row["组合类型"],
                    "模型": combo_row["模型"],
                    "特征配置": combo_row["特征配置"],
                    "规则设定": rule_display_label,
                    "纳入比较股票数": 0,
                    "股票池覆盖上限": expanded_ticker_limit,
                    "有效回放日期数": 0,
                    "高层样本总数": 0,
                    "人工复核层样本总数": 0,
                    "候选高层有效覆盖率": pd.NA,
                    "人工复核高层有效覆盖率": pd.NA,
                    "候选可比较窗口数": 0,
                    "人工复核可比较窗口数": 0,
                    "候选正差值窗口占比": pd.NA,
                    "人工复核正差值窗口占比": pd.NA,
                    "广覆盖证据增厚判断": "证据仍薄",
                    "候选层平均后续收益": pd.NA,
                    "人工复核层平均后续收益": pd.NA,
                    "广覆盖候选 vs 暂缓差值": pd.NA,
                    "广覆盖人工复核 vs 暂缓差值": pd.NA,
                    "正差值日期数": 0,
                    "正差值日期占比": pd.NA,
                    "广覆盖证据等级": "证据偏弱",
                    "相对广覆盖基线后验变化": pd.NA,
                    "相对广覆盖基线回放变化": pd.NA,
                    "相对原联合层后验变化": pd.NA,
                    "相对原联合层回放变化": pd.NA,
                    "广覆盖结论": "样本有限 / 暂不可比",
                    "广覆盖主结论": broader_summary_meta.get(
                        "message", "当前组合在更大股票池里还没有形成可比较结果。"
                    ),
                }
            )
            continue

        ranking_prepared = prepare_batch_ranking_data(
            broader_summary_df,
            selected_ranking_metric,
            "全部",
            ranking_sort_ascending,
        )
        ranking_full_df = ranking_prepared["ranking_full_df"]
        candidate_prepared = prepare_candidate_pool_data(
            broader_summary_df,
            ranking_full_df,
            resolved_rule_config,
        )
        review_prepared = build_candidate_manual_review_gate(
            candidate_prepared["candidate_df"],
            pd.DataFrame(),
            pd.DataFrame(),
            resolved_rule_config,
        )
        posterior_prepared = build_candidate_posterior_validation(
            candidate_prepared["candidate_df"],
            review_prepared["summary_df"],
            data_source,
            uploaded_df,
            start_date,
            end_date,
            rule_config=resolved_rule_config,
        )
        posterior_summary_df = posterior_prepared.get("summary_df", pd.DataFrame())
        candidate_avg_10 = _safe_get_posterior_summary_value(
            posterior_summary_df, "候选池分层", "候选池", 10, "平均后续收益"
        )
        review_avg_10 = _safe_get_posterior_summary_value(
            posterior_summary_df, "人工复核门", "可人工复核", 10, "平均后续收益"
        )
        candidate_gap_10 = _safe_get_posterior_summary_value(
            posterior_summary_df, "候选池分层", "候选池", 10, "平均后续收益"
        )
        candidate_gap_10 = _safe_delta(
            candidate_gap_10,
            _safe_get_posterior_summary_value(
                posterior_summary_df, "候选池分层", "暂不考虑", 10, "平均后续收益"
            ),
        )
        review_gap_10 = _safe_delta(
            _safe_get_posterior_summary_value(
                posterior_summary_df, "人工复核门", "可人工复核", 10, "平均后续收益"
            ),
            _safe_get_posterior_summary_value(
                posterior_summary_df, "人工复核门", "当前暂缓", 10, "平均后续收益"
            ),
        )

        if include_replay_review:
            broader_replay_prepared = build_candidate_workflow_replay(
                data_source,
                uploaded_df,
                ticker_list[:expanded_ticker_limit],
                start_date,
                end_date,
                combo_row["模型"],
                primary_strategy_mode,
                primary_strategy_label,
                trade_cost_rate,
                slippage_rate,
                robustness_window_count,
                validation_mode,
                feature_columns,
                selected_ranking_metric,
                ranking_sort_ascending,
                resolved_rule_preset,
                current_rule_config=resolved_rule_config,
                replay_step=replay_step,
                horizons=horizons,
                max_replay_dates=expanded_replay_dates,
            )
            replay_metrics = broader_replay_prepared.get("metrics", {})
            accumulation_metrics = broader_replay_prepared.get("accumulation_metrics", {})
            evidence_metrics = broader_replay_prepared.get("evidence_metrics", {})
            evidence_thickening_metrics = broader_replay_prepared.get(
                "evidence_thickening_metrics", {}
            )
            accumulation_df = broader_replay_prepared.get("accumulation_df", pd.DataFrame())
            selected_horizon = replay_metrics.get("selected_horizon", 10)
            effective_dates = int(replay_metrics.get("effective_posterior_date_count", 0))
            positive_gap_dates = int(replay_metrics.get("positive_candidate_gap_count", 0))
            candidate_total_samples = int(
                evidence_thickening_metrics.get(
                    "candidate_high_tier_sample_count",
                    accumulation_metrics.get("candidate_total_samples", 0),
                )
            )
            review_total_samples = int(
                evidence_thickening_metrics.get(
                    "review_high_tier_sample_count",
                    accumulation_metrics.get("review_total_samples", 0),
                )
            )
            candidate_high_tier_effective_coverage = evidence_thickening_metrics.get(
                "candidate_high_tier_effective_coverage", pd.NA
            )
            review_high_tier_effective_coverage = evidence_thickening_metrics.get(
                "review_high_tier_effective_coverage", pd.NA
            )
            candidate_comparable_window_count = int(
                evidence_thickening_metrics.get("candidate_comparable_window_count", 0)
            )
            review_comparable_window_count = int(
                evidence_thickening_metrics.get("review_comparable_window_count", 0)
            )
            candidate_positive_gap_window_ratio = evidence_thickening_metrics.get(
                "candidate_positive_gap_window_ratio", pd.NA
            )
            review_positive_gap_window_ratio = evidence_thickening_metrics.get(
                "review_positive_gap_window_ratio", pd.NA
            )
            evidence_thickening_label = evidence_thickening_metrics.get(
                "overall_label", "证据仍薄"
            )
            broader_candidate_gap = accumulation_metrics.get("candidate_gap", pd.NA)
            broader_review_gap = accumulation_metrics.get("review_gap", pd.NA)
            broader_candidate_return = _get_accumulation_value(
                accumulation_df,
                "候选池分层",
                "候选池",
                selected_horizon,
                "平均后续收益",
            )
            broader_review_return = _get_accumulation_value(
                accumulation_df,
                "人工复核门",
                "可人工复核",
                selected_horizon,
                "平均后续收益",
            )
            broader_replay_gap = broader_candidate_gap
            evidence_label = evidence_metrics.get("overall_label", "证据偏弱")
            replay_summary_text = broader_replay_prepared.get("accumulation_interpretation", {}).get(
                "overall_text",
                "当前更广回放覆盖下的结果仍有限。",
            )
        else:
            effective_dates = 0
            positive_gap_dates = 0
            candidate_total_samples = int(
                posterior_prepared.get("metrics", {}).get("candidate_high_tier_sample_count", 0)
            )
            review_total_samples = int(
                posterior_prepared.get("metrics", {}).get("review_high_tier_sample_count", 0)
            )
            candidate_high_tier_effective_coverage = posterior_prepared.get("metrics", {}).get(
                "candidate_high_tier_effective_coverage", pd.NA
            )
            review_high_tier_effective_coverage = posterior_prepared.get("metrics", {}).get(
                "review_high_tier_effective_coverage", pd.NA
            )
            candidate_comparable_window_count = int(
                posterior_prepared.get("metrics", {}).get("candidate_comparable_window_count", 0)
            )
            review_comparable_window_count = int(
                posterior_prepared.get("metrics", {}).get("review_comparable_window_count", 0)
            )
            candidate_positive_gap_window_ratio = posterior_prepared.get("metrics", {}).get(
                "candidate_positive_gap_window_ratio", pd.NA
            )
            review_positive_gap_window_ratio = posterior_prepared.get("metrics", {}).get(
                "review_positive_gap_window_ratio", pd.NA
            )
            evidence_thickening_label = "证据仍薄"
            broader_candidate_return = candidate_avg_10
            broader_review_return = review_avg_10
            broader_candidate_gap = candidate_gap_10
            broader_review_gap = review_gap_10
            broader_replay_gap = pd.NA
            evidence_label = "证据偏弱"
            replay_summary_text = "当前还没有运行更广回放覆盖验证。"

        summary_rows.append(
            {
                "组合名称": combo_row["组合名称"],
                "组合类型": combo_row["组合类型"],
                "模型": combo_row["模型"],
                "特征配置": combo_row["特征配置"],
                "规则设定": rule_display_label,
                "纳入比较股票数": int(broader_summary_meta.get("executed_count", len(broader_summary_df))),
                "股票池覆盖上限": int(broader_summary_meta.get("working_count", expanded_ticker_limit)),
                "有效回放日期数": effective_dates,
                "高层样本总数": candidate_total_samples,
                "人工复核层样本总数": review_total_samples,
                "候选高层有效覆盖率": candidate_high_tier_effective_coverage,
                "人工复核高层有效覆盖率": review_high_tier_effective_coverage,
                "候选可比较窗口数": candidate_comparable_window_count,
                "人工复核可比较窗口数": review_comparable_window_count,
                "候选正差值窗口占比": candidate_positive_gap_window_ratio,
                "人工复核正差值窗口占比": review_positive_gap_window_ratio,
                "广覆盖证据增厚判断": evidence_thickening_label,
                "候选层平均后续收益": broader_candidate_return,
                "人工复核层平均后续收益": broader_review_return,
                "广覆盖候选 vs 暂缓差值": broader_candidate_gap,
                "广覆盖人工复核 vs 暂缓差值": broader_review_gap,
                "广覆盖回放平均候选 vs 暂缓差值": broader_replay_gap,
                "正差值日期数": positive_gap_dates,
                "正差值日期占比": _safe_ratio(positive_gap_dates, effective_dates),
                "广覆盖证据等级": evidence_label,
                "相对原联合层后验变化": _safe_delta(
                    broader_candidate_gap,
                    combo_row.get("10日候选 vs 暂缓差值", pd.NA),
                ),
                "相对原联合层回放变化": _safe_delta(
                    broader_replay_gap,
                    combo_row.get("回放平均候选 vs 暂缓差值", pd.NA),
                ),
                "广覆盖主结论": replay_summary_text,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        return _empty_result(
            "当前还没有形成可用于广覆盖验证的组合结果。",
            "当前代表性组合在更大股票池里还没有形成可读的后验结果。",
            "当前代表性组合在更广回放覆盖里还没有形成可读的复核结果。",
        )

    baseline_combo_name = "基线组合" if (summary_df["组合名称"] == "基线组合").any() else summary_df.iloc[0]["组合名称"]
    baseline_row = summary_df[summary_df["组合名称"] == baseline_combo_name]
    baseline_candidate_gap = baseline_row["广覆盖候选 vs 暂缓差值"].iloc[0] if not baseline_row.empty else pd.NA
    baseline_replay_gap = baseline_row["广覆盖回放平均候选 vs 暂缓差值"].iloc[0] if not baseline_row.empty else pd.NA

    summary_df["相对广覆盖基线后验变化"] = summary_df["广覆盖候选 vs 暂缓差值"].map(
        lambda value: _safe_delta(value, baseline_candidate_gap)
    )
    summary_df["相对广覆盖基线回放变化"] = summary_df["广覆盖回放平均候选 vs 暂缓差值"].map(
        lambda value: _safe_delta(value, baseline_replay_gap)
    )
    summary_df["广覆盖结论"] = summary_df.apply(
        lambda row: _build_coverage_label(row, baseline_combo_name),
        axis=1,
    )

    supported_combo_count = int(
        summary_df["广覆盖结论"].isin(
            ["扩大覆盖后仍相对更强", "扩大覆盖后仍有优势但边际减弱"]
        ).sum()
    )
    weakened_combo_count = int(
        summary_df["广覆盖结论"].isin(["扩大覆盖后有所减弱"]).sum()
    )

    prioritized_labels = {
        "扩大覆盖后仍相对更强": 0,
        "扩大覆盖后仍有优势但边际减弱": 1,
        "证据仍混合": 2,
        "扩大覆盖后有所减弱": 3,
        "扩大覆盖后未显示明显增益": 4,
        "样本有限 / 暂不可比": 5,
        "当前基线": 6,
    }
    summary_df["_gain_rank"] = summary_df["广覆盖结论"].map(
        lambda label: prioritized_labels.get(label, len(prioritized_labels))
    )
    summary_df["_replay_rank"] = summary_df["相对广覆盖基线回放变化"].fillna(-999.0)
    summary_df["_posterior_rank"] = summary_df["相对广覆盖基线后验变化"].fillna(-999.0)
    leading_df = summary_df.sort_values(
        ["_gain_rank", "_replay_rank", "_posterior_rank"],
        ascending=[True, False, False],
    ).copy()
    leading_combo = leading_df.iloc[0]["组合名称"] if not leading_df.empty else None
    leading_label = leading_df.iloc[0]["广覆盖结论"] if not leading_df.empty else "当前无可比较组合"

    chart_metric_label = (
        "相对广覆盖基线回放平均候选 vs 暂缓差值变化"
        if include_replay_review and summary_df["相对广覆盖基线回放变化"].notna().any()
        else "相对广覆盖基线候选 vs 暂缓差值变化"
    )
    chart_metric_key = (
        "相对广覆盖基线回放变化"
        if chart_metric_label == "相对广覆盖基线回放平均候选 vs 暂缓差值变化"
        else "相对广覆盖基线后验变化"
    )
    chart_df = summary_df[summary_df[chart_metric_key].notna()].copy()
    chart_df["图指标"] = chart_df[chart_metric_key]
    chart_df["图指标标签"] = chart_df["图指标"].map(lambda value: f"{value:.2%}")
    chart_df = chart_df.sort_values("图指标", ascending=True).reset_index(drop=True)

    summary_display_df = summary_df.copy()
    for column in [
        "候选层平均后续收益",
        "人工复核层平均后续收益",
        "候选高层有效覆盖率",
        "人工复核高层有效覆盖率",
        "候选正差值窗口占比",
        "人工复核正差值窗口占比",
        "广覆盖候选 vs 暂缓差值",
        "广覆盖人工复核 vs 暂缓差值",
        "广覆盖回放平均候选 vs 暂缓差值",
        "正差值日期占比",
        "相对广覆盖基线后验变化",
        "相对广覆盖基线回放变化",
        "相对原联合层后验变化",
        "相对原联合层回放变化",
    ]:
        if column in summary_display_df.columns:
            summary_display_df[column] = summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )
    for column in [
        "纳入比较股票数",
        "股票池覆盖上限",
        "有效回放日期数",
        "高层样本总数",
        "人工复核层样本总数",
        "候选可比较窗口数",
        "人工复核可比较窗口数",
        "正差值日期数",
    ]:
        if column in summary_display_df.columns:
            summary_display_df[column] = summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else int(value)
            )

    if leading_combo is None:
        overall_text = "当前还没有形成可读的广覆盖验证结果。"
    else:
        overall_text = (
            f"当前 {leading_combo} 在更大股票池与更广回放覆盖下相对更值得继续观察，"
            f" 但它的结论仍需要结合 {leading_label} 和样本覆盖一起理解。"
        )

    stronger_df = summary_df[
        summary_df["广覆盖结论"].isin(["扩大覆盖后仍相对更强", "扩大覆盖后仍有优势但边际减弱"])
    ]
    weakened_df = summary_df[summary_df["广覆盖结论"] == "扩大覆盖后有所减弱"]

    if not stronger_df.empty:
        posterior_text = (
            f"{'、'.join(stronger_df['组合名称'].tolist()[:3])} 在更大股票池里仍显示出相对更好的高低层后验差值，"
            " 说明这些组合并不只是窄样本下看起来更强。"
        )
    elif not weakened_df.empty:
        posterior_text = (
            f"{'、'.join(weakened_df['组合名称'].tolist()[:3])} 在扩大股票池后后验差值有所减弱，"
            " 说明之前的优势更可能部分依赖较窄样本。"
        )
    else:
        posterior_text = "当前扩大股票池后，各组合的后验差值读数仍偏混合，还没有明确出现更稳的领先者。"

    if include_replay_review:
        if not stronger_df.empty:
            replay_text = (
                f"在至少 {expanded_replay_dates} 个研究日上继续复核后，{'、'.join(stronger_df['组合名称'].tolist()[:3])} "
                "仍保留了一定正向差值支持，说明扩大覆盖后证据并没有明显塌缩。"
            )
        elif not weakened_df.empty:
            replay_text = (
                f"扩大回放覆盖后，{'、'.join(weakened_df['组合名称'].tolist()[:3])} 的跨日期差值开始变弱，"
                " 说明原来的领先更多像局部窗口优势。"
            )
        else:
            replay_text = "当前更广回放覆盖下的组合差异仍偏混合，还不能稳定判断哪组组合在跨日期上更有帮助。"
    else:
        replay_text = "当前还没有运行更广回放覆盖验证；先运行滚动回放后，这里才会判断组合在多个历史研究日里是否仍然有帮助。"

    thickening_weakened_count = int(
        (summary_df["广覆盖证据增厚判断"] == "覆盖扩大后结论转弱").sum()
    )
    coverage_text = (
        f"当前广覆盖验证会优先纳入前 {expanded_ticker_limit} 只股票，并至少检查最近 {expanded_replay_dates} 个研究日。"
        f" 当前有 {supported_combo_count} 组组合在扩大覆盖后仍显示出一定支持，"
        f" 也有 {weakened_combo_count} 组组合在扩大覆盖后开始减弱；"
        f" 其中 {thickening_weakened_count} 组在更广覆盖下已经出现“结论转弱”的增厚提醒。"
    )

    summary_df = summary_df.drop(columns=["_gain_rank", "_replay_rank", "_posterior_rank"])

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "combo_count": int(summary_df["组合名称"].nunique()),
            "supported_combo_count": supported_combo_count,
            "weakened_combo_count": weakened_combo_count,
            "leading_combo": leading_combo,
            "leading_label": leading_label,
            "expanded_ticker_limit": expanded_ticker_limit,
            "expanded_replay_dates": expanded_replay_dates,
            "chart_metric_label": chart_metric_label,
            "replay_ready": bool(include_replay_review),
        },
        "interpretation": {
            "overall_text": overall_text,
            "posterior_text": posterior_text,
            "replay_text": replay_text,
            "coverage_text": coverage_text,
            "caution_text": "广覆盖验证只用于研究比较，帮助判断组合在更大股票池和更广回放覆盖下是否仍然有帮助；它不构成投资建议。",
        },
    }


@st.cache_data(show_spinner=False)
def build_combination_retention_review(
    joint_summary_df,
    broader_summary_df,
    current_model_name,
    current_feature_groups,
    current_rule_preset,
    include_replay_review=False,
):
    current_feature_groups = normalize_feature_group_selection(current_feature_groups or [])
    management_label_map = {
        "champion": "Champion / 主线保留",
        "challenger": "Challenger / 挑战组合",
        "experimental": "Experimental / 降级组合",
    }
    monitoring_priority_map = {
        management_label_map["champion"]: "P1 主线优先",
        management_label_map["challenger"]: "P2 持续挑战",
        management_label_map["experimental"]: "P3 实验归档",
    }

    def _empty_result(overall_text, path_text, evidence_text):
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "management_summary_df": pd.DataFrame(),
            "management_display_df": pd.DataFrame(),
            "metrics": {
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
            "interpretation": {
                "overall_text": overall_text,
                "path_text": path_text,
                "evidence_text": evidence_text,
                "champion_text": path_text,
                "challenger_text": evidence_text,
                "downgraded_text": "当前还没有形成可读的降级组合判断。",
                "clarity_text": "当前还没有形成清晰的 Champion vs Challenger 路径。",
                "monitoring_text": "当前还没有形成可直接用于未来实时监控优先级的组合分层结果。",
                "coverage_text": "当前组合收口仍处于可比结果较少、证据仍有限的阶段。",
                "caution_text": "组合收口只用于帮助理解哪些组合更值得继续保留在主线工作流里；它不构成投资建议。",
            },
        }

    def _safe_ratio(numerator, denominator):
        if denominator in (None, 0) or pd.isna(denominator):
            return pd.NA
        return numerator / denominator

    def _safe_percent_text(value):
        return "-" if pd.isna(value) else f"{value:.2%}"

    def _safe_count_text(value):
        return "-" if pd.isna(value) else str(int(value))

    def _safe_int(value, fallback=0):
        try:
            numeric_value = pd.to_numeric(value, errors="coerce")
            if pd.isna(numeric_value):
                return int(fallback)
            return int(numeric_value)
        except Exception:
            return int(fallback)

    def _safe_float(value, fallback=pd.NA):
        try:
            numeric_value = pd.to_numeric(value, errors="coerce")
            if pd.isna(numeric_value):
                return fallback
            return float(numeric_value)
        except Exception:
            return fallback

    def _first_valid_value(*values):
        for value in values:
            try:
                if pd.isna(value):
                    continue
            except Exception:
                pass
            return value
        return pd.NA

    def _pick_evidence_label(row):
        broader_label = row.get("广覆盖证据等级", pd.NA)
        replay_label = row.get("回放证据等级", pd.NA)
        if pd.notna(broader_label) and str(broader_label).strip():
            return str(broader_label)
        if pd.notna(replay_label) and str(replay_label).strip():
            return str(replay_label)
        return "证据偏弱"

    def _supports_primary(retention_row):
        coverage_label = retention_row.get("广覆盖结论", "")
        posterior_gain = retention_row.get("相对广覆盖基线后验变化", pd.NA)
        replay_gain = retention_row.get("相对广覆盖基线回放变化", pd.NA)
        candidate_gap = retention_row.get("广覆盖候选 vs 暂缓差值", pd.NA)
        effective_dates = retention_row.get("有效回放日期数", 0)
        sample_count = retention_row.get("高层样本总数", 0)
        evidence_label = str(retention_row.get("证据强度", ""))

        if coverage_label != "扩大覆盖后仍相对更强":
            return False

        posterior_supported = (
            (not pd.isna(posterior_gain) and posterior_gain > 0.01)
            or (not pd.isna(candidate_gap) and candidate_gap > 0)
        )
        replay_supported = (
            not include_replay_review
            or (not pd.isna(replay_gain) and replay_gain > 0.005)
            or int(effective_dates or 0) >= 6
        )
        sample_supported = int(sample_count or 0) >= 3 or int(effective_dates or 0) >= 6
        evidence_supported = "偏弱" not in evidence_label or replay_supported

        return posterior_supported and replay_supported and sample_supported and evidence_supported

    def _build_retention_status(row):
        coverage_label = row.get("广覆盖结论", row.get("联合结论", "当前无可比较组合"))
        joint_label = row.get("联合结论", "当前无可比较组合")
        evidence_label = row.get("证据强度", "证据偏弱")
        effective_dates = int(row.get("有效回放日期数", 0) or 0)
        sample_count = int(row.get("高层样本总数", 0) or 0)
        candidate_gap = row.get("广覆盖候选 vs 暂缓差值", row.get("10日候选 vs 暂缓差值", pd.NA))
        review_gap = row.get("广覆盖人工复核 vs 暂缓差值", row.get("10日人工复核 vs 暂缓差值", pd.NA))
        replay_gain = row.get("相对广覆盖基线回放变化", row.get("相对基线回放变化", pd.NA))
        posterior_gain = row.get("相对广覆盖基线后验变化", row.get("相对基线后验变化", pd.NA))

        if _supports_primary(row):
            return (
                "主线保留",
                "主线监控候选",
                (
                    f"扩大覆盖后仍保持相对更好的高低层后验差值，"
                    f" 当前证据读数为 {evidence_label}，适合继续保留在主线工作流。"
                ),
            )

        if coverage_label in ["扩大覆盖后有所减弱", "扩大覆盖后未显示明显增益"]:
            return (
                "降级为实验项 / 暂不保留",
                "实验归档",
                "扩大股票池或更广回放覆盖后优势减弱，当前不再适合作为主线突出组合。",
            )

        if coverage_label == "样本有限 / 暂不可比":
            return (
                "继续观察",
                "观察清单",
                "当前高层样本或更广覆盖结果仍有限，暂时更适合继续积累证据，而不是直接保留为主线。",
            )

        if (
            coverage_label == "扩大覆盖后仍有优势但边际减弱"
            or joint_label in ["仅静态后验支持", "仅回放局部支持", "证据仍混合"]
            or ("偏弱" in str(evidence_label) and (sample_count < 3 or effective_dates < 6))
        ):
            return (
                "继续观察",
                "观察清单",
                "当前仍有一定支持，但优势边际减弱或跨日期证据还不够稳定，建议继续观察而不是直接主线保留。",
            )

        if (
            (not pd.isna(candidate_gap) and candidate_gap > 0)
            or (not pd.isna(review_gap) and review_gap > 0)
            or (not pd.isna(posterior_gain) and posterior_gain > 0.01)
            or (not pd.isna(replay_gain) and replay_gain > 0.005)
        ):
            return (
                "继续观察",
                "观察清单",
                "当前静态后验或回放层面仍有局部支持，但还不足以证明它应继续占据主线位置。",
            )

        return (
            "降级为实验项 / 暂不保留",
            "实验归档",
            "当前没有形成稳定的后验、回放或广覆盖支持，不足以继续保持主线 prominence。",
        )

    def _build_posterior_replay_summary(row):
        joint_label = row.get("联合结论", "当前无")
        broader_label = row.get("广覆盖结论", "当前无")
        effective_dates = row.get("有效回放日期数", pd.NA)
        positive_ratio = row.get("正差值日期占比", row.get("回放命中率", pd.NA))

        summary_parts = [f"联合: {joint_label}"]
        if pd.notna(broader_label) and broader_label not in ["当前无", "当前无可比较组合"]:
            summary_parts.append(f"广覆盖: {broader_label}")
        if not pd.isna(effective_dates) and int(effective_dates) > 0:
            summary_parts.append(
                f"回放: {int(effective_dates)} 日 / 正差值占比 {_safe_percent_text(positive_ratio)}"
            )
        return "；".join(summary_parts)

    def _has_local_support(row):
        candidate_gap = _first_valid_value(
            row.get("广覆盖候选 vs 暂缓差值", pd.NA),
            row.get("10日候选 vs 暂缓差值", pd.NA),
        )
        review_gap = _first_valid_value(
            row.get("广覆盖人工复核 vs 暂缓差值", pd.NA),
            row.get("10日人工复核 vs 暂缓差值", pd.NA),
        )
        posterior_gain = _first_valid_value(
            row.get("相对广覆盖基线后验变化", pd.NA),
            row.get("相对基线后验变化", pd.NA),
        )
        replay_gain = _first_valid_value(
            row.get("相对广覆盖基线回放变化", pd.NA),
            row.get("相对基线回放变化", pd.NA),
        )
        return any(
            [
                not pd.isna(candidate_gap) and candidate_gap > 0,
                not pd.isna(review_gap) and review_gap > 0,
                not pd.isna(posterior_gain) and posterior_gain > 0.01,
                not pd.isna(replay_gain) and replay_gain > 0.005,
            ]
        )

    def _is_champion_candidate(row):
        coverage_label = str(row.get("广覆盖结论", row.get("联合结论", "当前无")))
        thickening_label = str(row.get("广覆盖证据增厚判断", ""))
        current_status = str(row.get("当前保留状态", ""))
        effective_dates = _safe_int(row.get("有效回放日期数", 0))
        sample_count = _safe_int(row.get("高层样本总数", 0))
        candidate_window_count = _safe_int(row.get("候选可比较窗口数", 0))
        review_window_count = _safe_int(row.get("人工复核可比较窗口数", 0))
        positive_ratio = _first_valid_value(
            row.get("候选正差值窗口占比", pd.NA),
            row.get("正差值日期占比", pd.NA),
            row.get("回放命中率", pd.NA),
        )
        evidence_label = str(row.get("证据强度", ""))
        support_confirmed = _has_local_support(row)
        coverage_confirmed = (
            effective_dates >= 6
            or sample_count >= 3
            or max(candidate_window_count, review_window_count) >= 2
        )
        ratio_confirmed = pd.isna(positive_ratio) or positive_ratio >= 0.5
        evidence_confirmed = "偏弱" not in evidence_label or coverage_confirmed

        return (
            current_status == "主线保留"
            and coverage_label == "扩大覆盖后仍相对更强"
            and thickening_label != "覆盖扩大后结论转弱"
            and support_confirmed
            and coverage_confirmed
            and ratio_confirmed
            and evidence_confirmed
        )

    def _build_management_status(row, champion_name):
        combo_name = str(row.get("组合名称", ""))
        current_status = str(row.get("当前保留状态", ""))
        coverage_label = str(row.get("广覆盖结论", row.get("联合结论", "当前无")))
        thickening_label = str(row.get("广覆盖证据增厚判断", ""))

        if combo_name and combo_name == champion_name:
            return management_label_map["champion"]

        if (
            current_status == "降级为实验项 / 暂不保留"
            or coverage_label in ["扩大覆盖后有所减弱", "扩大覆盖后未显示明显增益"]
            or thickening_label == "覆盖扩大后结论转弱"
        ):
            return management_label_map["experimental"]

        if current_status in ["主线保留", "继续观察"]:
            return management_label_map["challenger"]

        if (
            coverage_label in [
                "扩大覆盖后仍相对更强",
                "扩大覆盖后仍有优势但边际减弱",
                "样本有限 / 暂不可比",
                "证据仍混合",
            ]
            or _has_local_support(row)
        ):
            return management_label_map["challenger"]

        return management_label_map["experimental"]

    def _build_management_reason(row, management_status, champion_name):
        combo_name = str(row.get("组合名称", "当前组合"))
        current_status = str(row.get("当前保留状态", ""))
        coverage_label = str(row.get("广覆盖结论", row.get("联合结论", "当前无")))
        thickening_label = str(row.get("广覆盖证据增厚判断", ""))
        evidence_label = str(row.get("证据强度", "证据偏弱"))

        if management_status == management_label_map["champion"]:
            return (
                "扩大覆盖后仍保持相对优势，且当前后验 / 回放支持没有明显转弱，"
                " 更适合作为主线工作流的第一保留组合。"
            )

        if management_status == management_label_map["challenger"]:
            if current_status == "主线保留" and champion_name and combo_name != champion_name:
                return (
                    f"当前也保留了一定主线价值，但相对 {champion_name} 的证据厚度或广覆盖稳定性略弱，"
                    " 更适合作为持续挑战者。"
                )
            if coverage_label == "样本有限 / 暂不可比":
                return "当前方向仍有潜力，但更广覆盖样本还偏薄，先保留为挑战组合继续积累证据。"
            if coverage_label == "扩大覆盖后仍有优势但边际减弱":
                return "当前仍有一定优势，但扩大覆盖后边际变弱，更适合作为挑战组合而不是直接主线。"
            if "偏弱" in evidence_label and thickening_label in ["证据仍薄", "证据改善但仍有限"]:
                return "当前后验或回放有局部支持，但证据厚度仍有限，更适合作为挑战组合继续复核。"
            return "当前仍保留一定后验 / 回放支持，但还不足以证明它应继续占据主线位置。"

        if thickening_label == "覆盖扩大后结论转弱":
            return "更广股票池或更广回放覆盖后结论转弱，不再适合继续占据主线或挑战优先级。"
        if coverage_label == "扩大覆盖后有所减弱":
            return "扩大覆盖后优势已明显减弱，当前不再适合作为主线或主要挑战组合。"
        if coverage_label == "扩大覆盖后未显示明显增益":
            return "扩大覆盖后没有显示出稳定增益，当前不值得继续占据主要研究注意力。"
        return "当前缺少稳定的后验、回放或广覆盖支持，更适合作为实验项或降级组合保留。"

    if joint_summary_df is None or joint_summary_df.empty:
        if broader_summary_df is None or broader_summary_df.empty:
            return _empty_result(
                "当前组合收口还没有形成可读结果。",
                (
                    f"当前工作区仍是 {current_model_name} × {' + '.join(current_feature_groups) if current_feature_groups else '当前特征组'}"
                    f" × {current_rule_preset}，先完成联合比较和广覆盖验证后，这里才会判断哪些组合值得留在主线。"
                ),
                "当前还没有足够的联合比较或广覆盖证据来判断该保留哪些组合。",
            )
        merged_df = broader_summary_df.copy()
    else:
        joint_core_columns = [
            "组合名称",
            "组合类型",
            "模型",
            "特征配置",
            "规则设定",
            "联合结论",
            "联合后验读数",
            "回放证据等级",
            "回放后验读数",
            "相对基线后验变化",
            "相对基线回放变化",
            "10日候选 vs 暂缓差值",
            "10日人工复核 vs 暂缓差值",
            "回放命中率",
        ]
        available_joint_columns = [
            column_name for column_name in joint_core_columns if column_name in joint_summary_df.columns
        ]
        joint_core_df = joint_summary_df[available_joint_columns].copy()
        if broader_summary_df is None or broader_summary_df.empty:
            merged_df = joint_core_df.copy()
            for column_name in [
                "广覆盖结论",
                "广覆盖证据等级",
                "纳入比较股票数",
                "有效回放日期数",
                "高层样本总数",
                "人工复核层样本总数",
                "候选层平均后续收益",
                "人工复核层平均后续收益",
                "广覆盖候选 vs 暂缓差值",
                "广覆盖人工复核 vs 暂缓差值",
                "广覆盖回放平均候选 vs 暂缓差值",
                "正差值日期数",
                "正差值日期占比",
                "候选高层有效覆盖率",
                "人工复核高层有效覆盖率",
                "候选可比较窗口数",
                "人工复核可比较窗口数",
                "候选正差值窗口占比",
                "人工复核正差值窗口占比",
                "广覆盖证据增厚判断",
                "相对广覆盖基线后验变化",
                "相对广覆盖基线回放变化",
                "相对原联合层后验变化",
                "相对原联合层回放变化",
            ]:
                merged_df[column_name] = pd.NA
        else:
            broader_core_columns = [
                "组合名称",
                "组合类型",
                "模型",
                "特征配置",
                "规则设定",
                "纳入比较股票数",
                "有效回放日期数",
                "高层样本总数",
                "人工复核层样本总数",
                "候选层平均后续收益",
                "人工复核层平均后续收益",
                "广覆盖候选 vs 暂缓差值",
                "广覆盖人工复核 vs 暂缓差值",
                "广覆盖回放平均候选 vs 暂缓差值",
                "正差值日期数",
                "正差值日期占比",
                "候选高层有效覆盖率",
                "人工复核高层有效覆盖率",
                "候选可比较窗口数",
                "人工复核可比较窗口数",
                "候选正差值窗口占比",
                "人工复核正差值窗口占比",
                "广覆盖证据增厚判断",
                "广覆盖证据等级",
                "相对广覆盖基线后验变化",
                "相对广覆盖基线回放变化",
                "相对原联合层后验变化",
                "相对原联合层回放变化",
                "广覆盖结论",
                "广覆盖主结论",
            ]
            available_broader_columns = [
                column_name for column_name in broader_core_columns if column_name in broader_summary_df.columns
            ]
            broader_core_df = broader_summary_df[available_broader_columns].copy()
            merged_df = broader_core_df.merge(
                joint_core_df,
                on="组合名称",
                how="left",
                suffixes=("", "_joint"),
            )
            for base_column in ["组合类型", "模型", "特征配置", "规则设定"]:
                joint_column = f"{base_column}_joint"
                if joint_column in merged_df.columns:
                    merged_df[base_column] = merged_df[base_column].fillna(merged_df[joint_column])
                    merged_df = merged_df.drop(columns=[joint_column])

    if merged_df.empty:
        return _empty_result(
            "当前组合收口还没有形成可读结果。",
            "当前还没有足够的组合证据来判断哪些路径值得继续保留。",
            "先完成联合比较和广覆盖验证后，这里才会开始组合收口。",
        )

    merged_df["证据强度"] = merged_df.apply(_pick_evidence_label, axis=1)
    merged_df["后验 / 回放摘要"] = merged_df.apply(_build_posterior_replay_summary, axis=1)

    retention_records = []
    for _, row in merged_df.iterrows():
        retention_status, monitoring_role, retention_reason = _build_retention_status(row)
        retention_record = row.to_dict()
        retention_record["当前保留状态"] = retention_status
        retention_record["后续监控角色"] = monitoring_role
        retention_record["保留理由"] = retention_reason
        retention_records.append(retention_record)

    summary_df = pd.DataFrame(retention_records)
    status_rank_map = {
        "主线保留": 0,
        "继续观察": 1,
        "降级为实验项 / 暂不保留": 2,
    }
    summary_df["_status_rank"] = summary_df["当前保留状态"].map(
        lambda value: status_rank_map.get(value, len(status_rank_map))
    )
    summary_df["_coverage_rank"] = summary_df["广覆盖结论"].map(
        lambda value: {
            "扩大覆盖后仍相对更强": 0,
            "扩大覆盖后仍有优势但边际减弱": 1,
            "证据仍混合": 2,
            "样本有限 / 暂不可比": 3,
            "扩大覆盖后有所减弱": 4,
            "扩大覆盖后未显示明显增益": 5,
            "当前基线": 6,
        }.get(value, 7)
    )
    summary_df["_posterior_rank"] = summary_df["相对广覆盖基线后验变化"].fillna(
        summary_df.get("相对基线后验变化", pd.Series(dtype="float64"))
    ).fillna(-999.0)
    summary_df["_replay_rank"] = summary_df["相对广覆盖基线回放变化"].fillna(
        summary_df.get("相对基线回放变化", pd.Series(dtype="float64"))
    ).fillna(-999.0)
    summary_df = summary_df.sort_values(
        ["_status_rank", "_coverage_rank", "_posterior_rank", "_replay_rank"],
        ascending=[True, True, False, False],
    ).reset_index(drop=True)

    champion_name = None
    champion_candidate_df = summary_df[summary_df.apply(_is_champion_candidate, axis=1)]
    if not champion_candidate_df.empty:
        champion_name = champion_candidate_df.iloc[0]["组合名称"]

    summary_df["组合管理状态"] = summary_df.apply(
        lambda row: _build_management_status(row, champion_name),
        axis=1,
    )
    summary_df["未来监控优先级"] = summary_df["组合管理状态"].map(
        lambda value: monitoring_priority_map.get(value, "P3 实验归档")
    )
    summary_df["未来监控候选"] = summary_df["组合管理状态"].map(
        lambda value: "是"
        if value in [management_label_map["champion"], management_label_map["challenger"]]
        else "否"
    )
    summary_df["组合管理理由"] = summary_df.apply(
        lambda row: _build_management_reason(row, row["组合管理状态"], champion_name),
        axis=1,
    )
    summary_df["_management_rank"] = summary_df["组合管理状态"].map(
        lambda value: {
            management_label_map["champion"]: 0,
            management_label_map["challenger"]: 1,
            management_label_map["experimental"]: 2,
        }.get(value, 3)
    )
    summary_df["_monitoring_rank"] = summary_df["未来监控优先级"].map(
        lambda value: {"P1 主线优先": 0, "P2 持续挑战": 1, "P3 实验归档": 2}.get(value, 3)
    )
    summary_df = summary_df.sort_values(
        [
            "_management_rank",
            "_monitoring_rank",
            "_status_rank",
            "_coverage_rank",
            "_posterior_rank",
            "_replay_rank",
        ],
        ascending=[True, True, True, True, False, False],
    ).reset_index(drop=True)
    summary_df["组合管理排序"] = list(range(1, len(summary_df) + 1))

    primary_df = summary_df[summary_df["当前保留状态"] == "主线保留"]
    observe_df = summary_df[summary_df["当前保留状态"] == "继续观察"]
    downgraded_df = summary_df[summary_df["当前保留状态"] == "降级为实验项 / 暂不保留"]
    champion_df = summary_df[
        summary_df["组合管理状态"] == management_label_map["champion"]
    ]
    challenger_df = summary_df[
        summary_df["组合管理状态"] == management_label_map["challenger"]
    ]
    experimental_df = summary_df[
        summary_df["组合管理状态"] == management_label_map["experimental"]
    ]
    leading_primary_combo = (
        champion_df.iloc[0]["组合名称"]
        if not champion_df.empty
        else (primary_df.iloc[0]["组合名称"] if not primary_df.empty else None)
    )
    leading_primary_status = (
        champion_df.iloc[0]["组合管理状态"]
        if not champion_df.empty
        else (primary_df.iloc[0]["广覆盖结论"] if not primary_df.empty else "当前暂无明确主线")
    )
    leading_champion_combo = champion_df.iloc[0]["组合名称"] if not champion_df.empty else None
    leading_champion_status = (
        champion_df.iloc[0]["广覆盖结论"]
        if not champion_df.empty
        else "当前暂无 Champion"
    )
    leading_challenger_combo = (
        challenger_df.iloc[0]["组合名称"] if not challenger_df.empty else None
    )

    summary_display_df = summary_df.copy()
    for column_name in [
        "候选层平均后续收益",
        "人工复核层平均后续收益",
        "候选高层有效覆盖率",
        "人工复核高层有效覆盖率",
        "候选正差值窗口占比",
        "人工复核正差值窗口占比",
        "广覆盖候选 vs 暂缓差值",
        "广覆盖人工复核 vs 暂缓差值",
        "广覆盖回放平均候选 vs 暂缓差值",
        "正差值日期占比",
        "相对广覆盖基线后验变化",
        "相对广覆盖基线回放变化",
        "相对基线后验变化",
        "相对基线回放变化",
        "回放命中率",
    ]:
        if column_name in summary_display_df.columns:
            summary_display_df[column_name] = summary_display_df[column_name].map(_safe_percent_text)
    for column_name in [
        "纳入比较股票数",
        "有效回放日期数",
        "高层样本总数",
        "人工复核层样本总数",
        "候选可比较窗口数",
        "人工复核可比较窗口数",
        "正差值日期数",
        "组合管理排序",
    ]:
        if column_name in summary_display_df.columns:
            summary_display_df[column_name] = summary_display_df[column_name].map(_safe_count_text)

    weakened_after_broader_df = summary_df[
        summary_df["广覆盖结论"].isin(["扩大覆盖后有所减弱", "扩大覆盖后未显示明显增益"])
        | (summary_df["广覆盖证据增厚判断"] == "覆盖扩大后结论转弱")
    ]

    if not champion_df.empty:
        challenger_preview = "、".join(challenger_df["组合名称"].tolist()[:2])
        overall_text = (
            f"当前组合管理已经出现更清晰主线：{leading_champion_combo} 被归为 Champion。"
            + (
                f" {challenger_preview} 仍保留为 Challenger，继续对主线形成有边界的挑战。"
                if challenger_preview
                else " 当前其余组合暂未形成足够强的 Challenger 队列。"
            )
        )
    elif not primary_df.empty:
        overall_text = (
            "当前还没有组合足以被稳定升格为 Champion。"
            f" 现阶段更像是让 {'、'.join(primary_df['组合名称'].tolist()[:3])} 继续作为 Challenger 竞争主线，"
            " 而不是同时维持多条并行主线。"
        )
    else:
        overall_text = (
            "当前还没有组合获得足够明确的 Champion 支持。"
            " 平台已经能判断哪些组合值得继续作为 Challenger 观察，但现阶段仍不适合把任何组合直接抬升为稳定主线。"
        )

    if not champion_df.empty:
        champion_text = (
            f"{leading_champion_combo} 当前最适合作为主线工作流第一候选，"
            " 未来若要收敛实时 / near-live 监控重点，也更适合先从这条组合路径开始。"
        )
    elif not challenger_df.empty:
        champion_text = (
            f"当前仍没有组合足以稳定成为 Champion，"
            f" 更适合先让 {'、'.join(challenger_df['组合名称'].tolist()[:3])} 继续作为 Challenger 竞争主线。"
        )
    else:
        champion_text = (
            f"当前 {current_model_name} × {' + '.join(current_feature_groups) if current_feature_groups else '当前特征组'} × {current_rule_preset}"
            " 仍更像是暂时保留的默认路径，但还没有新的明确 Champion。"
        )

    if not challenger_df.empty:
        challenger_text = (
            f"当前仍值得继续挑战主线的组合主要是 {'、'.join(challenger_df['组合名称'].tolist()[:3])}。"
            " 它们保留了一定 posterior / replay 或广覆盖支持，但证据厚度、稳定性或边际优势还不足以直接接管主线。"
        )
    else:
        challenger_text = "当前没有形成足够清晰的 Challenger 列表，说明真正值得继续追踪的备选组合仍然不多。"

    if not experimental_df.empty:
        downgraded_text = (
            f"{'、'.join(experimental_df['组合名称'].tolist()[:3])} 当前更适合列入 Experimental / 降级组合。"
            " 它们要么扩大覆盖后优势减弱，要么没有显示出足够稳定的后验 / 回放支持，不应继续占据主线注意力。"
        )
    else:
        downgraded_text = "当前纳入管理层的组合暂时都还保留了一定研究价值，但后续仍需要继续验证它们是否真的有帮助。"

    if not champion_df.empty:
        clarity_text = (
            "当前平台已经出现更清晰的主线组合管理路径："
            " 一条 Champion 主线，配少量 Challenger 持续挑战，其余组合则进入 Experimental / 降级队列。"
        )
    elif not challenger_df.empty:
        clarity_text = (
            "当前主线仍待定，但组合管理路径已经比纯并行比较更清晰："
            " 可以先把少量 Challenger 保留下来继续竞争，而不是让所有组合都长期并行占据主线。"
        )
    else:
        clarity_text = "当前 Champion vs Challenger 路径仍不够清晰，后续还需要更多 posterior、replay 和广覆盖证据来继续收敛。"

    evidence_text = (
        challenger_text
        if not challenger_df.empty
        else downgraded_text
    )
    path_text = champion_text
    monitoring_text = (
        f"当前更适合优先把 {leading_champion_combo if leading_champion_combo else '暂无 Champion'}"
        + (
            f" 与 {'、'.join(challenger_df['组合名称'].tolist()[:2])}"
            if not challenger_df.empty
            else ""
        )
        + " 作为未来实时监控优先级的第一批候选；Experimental / 降级组合则不应继续占据同等注意力。"
    )

    coverage_text = (
        f"当前共纳入 {len(summary_df)} 组重要组合；其中 Champion {len(champion_df)} 组，"
        f"Challenger {len(challenger_df)} 组，Experimental / 降级组合 {len(experimental_df)} 组。"
        f" 另有 {len(weakened_after_broader_df)} 组在更广覆盖后已经显示出减弱或转弱提醒。"
        " 这层会优先把 Champion 与 Challenger 暴露给后续监控，而不是继续维持过多并行主线。"
    )

    summary_df = summary_df.drop(
        columns=[
            "_status_rank",
            "_coverage_rank",
            "_posterior_rank",
            "_replay_rank",
            "_management_rank",
            "_monitoring_rank",
        ]
    )

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "management_summary_df": summary_df.copy(),
        "management_display_df": summary_display_df.copy(),
        "metrics": {
            "combo_count": int(summary_df["组合名称"].nunique()),
            "primary_count": int(len(primary_df)),
            "observe_count": int(len(observe_df)),
            "downgraded_count": int(len(downgraded_df)),
            "leading_primary_combo": leading_primary_combo,
            "leading_primary_status": leading_primary_status,
            "monitor_ready_count": int((summary_df["未来监控候选"] == "是").sum()),
            "champion_count": int(len(champion_df)),
            "challenger_count": int(len(challenger_df)),
            "experimental_count": int(len(experimental_df)),
            "leading_champion_combo": leading_champion_combo,
            "leading_champion_status": leading_champion_status,
            "leading_challenger_combo": leading_challenger_combo,
            "future_live_focus_count": int((summary_df["未来监控候选"] == "是").sum()),
            "workflow_clarity_label": (
                "已形成 Champion" if not champion_df.empty else "主线仍待定"
            ),
        },
        "interpretation": {
            "overall_text": overall_text,
            "path_text": path_text,
            "evidence_text": evidence_text,
            "champion_text": champion_text,
            "challenger_text": challenger_text,
            "downgraded_text": downgraded_text,
            "clarity_text": clarity_text,
            "monitoring_text": monitoring_text,
            "coverage_text": coverage_text,
            "caution_text": "组合收口只用于帮助理解哪些组合更值得继续保留在主线工作流里；它不构成投资建议。",
        },
    }


@st.cache_data(show_spinner=False)
def build_market_monitor_snapshot(
    data_source,
    uploaded_df,
    ticker_list,
    candidate_df=None,
    candidate_summary=None,
    review_summary_df=None,
    retention_summary_df=None,
    max_watchlist_size=8,
    monitoring_data_source=None,
    refresh_interval_seconds=0,
    refresh_token=None,
    previous_monitor_state=None,
    previous_alert_log=None,
    leading_rule=None,
    context_label=None,
):
    candidate_df = candidate_df if isinstance(candidate_df, pd.DataFrame) else pd.DataFrame()
    candidate_summary = dict(candidate_summary or {})
    review_summary_df = (
        review_summary_df if isinstance(review_summary_df, pd.DataFrame) else pd.DataFrame()
    )
    retention_summary_df = (
        retention_summary_df
        if isinstance(retention_summary_df, pd.DataFrame)
        else pd.DataFrame()
    )
    previous_monitor_state = (
        dict(previous_monitor_state or {})
        if isinstance(previous_monitor_state, dict)
        else {}
    )
    previous_alert_log = list(previous_alert_log or [])
    ticker_list = normalize_market_symbols(ticker_list)
    max_watchlist_size = max(1, int(max_watchlist_size))
    requested_monitoring_source = (
        "follow_research"
        if monitoring_data_source == "follow_research"
        else normalize_market_data_source(monitoring_data_source or data_source)
    )
    requested_monitoring_source_label = get_market_source_label(requested_monitoring_source)
    resolved_monitoring_source = normalize_market_data_source(
        monitoring_data_source
        if monitoring_data_source not in [None, "", "follow_research"]
        else data_source
    )
    normalized_refresh_interval = normalize_monitor_refresh_interval(refresh_interval_seconds)

    def _attach_monitoring_semantics(result_payload):
        result_payload = dict(result_payload or {})
        result_metrics = dict(result_payload.get("metrics", {}))
        result_interpretation = dict(result_payload.get("interpretation", {}))
        result_records = dict(result_payload.get("records", {}))
        semantic_summary = build_monitoring_semantic_summary(
            result_metrics,
            result_interpretation,
            leading_rule=result_metrics.get("leading_rule", leading_rule),
            context_label=result_metrics.get("context_label", context_label),
        )

        result_metrics["priority_reason"] = semantic_summary.get("priority_reason")
        result_metrics["priority_summary"] = semantic_summary.get("priority_summary")
        result_metrics["risk_note"] = semantic_summary.get("risk_note")
        result_metrics["leading_rule"] = semantic_summary.get("leading_rule")
        result_metrics["context_label"] = semantic_summary.get("context_label")

        result_interpretation["priority_summary"] = semantic_summary.get("priority_summary")
        result_interpretation["notification_summary"] = semantic_summary.get(
            "notification_summary"
        )
        result_interpretation["freshness_summary"] = semantic_summary.get(
            "freshness_summary"
        )
        result_interpretation["monitoring_boundary_text"] = semantic_summary.get(
            "monitoring_boundary_text"
        )

        alert_state = dict(result_records.get("alert_state", {}))
        if alert_state:
            alert_state["semantic_summary"] = semantic_summary
            result_records["alert_state"] = alert_state

        webhook_alert_payloads = []
        for webhook_payload in list(result_records.get("webhook_alert_payloads", [])):
            normalized_payload = dict(webhook_payload or {})
            payload_context = dict(normalized_payload.get("context", {}))
            payload_context.update(
                {
                    "leading_rule": semantic_summary.get("leading_rule"),
                    "context_label": semantic_summary.get("context_label"),
                    "priority_reason": semantic_summary.get("priority_reason"),
                    "priority_summary": semantic_summary.get("priority_summary"),
                    "risk_note": semantic_summary.get("risk_note"),
                }
            )
            normalized_payload["context"] = payload_context
            normalized_payload["semantic_summary"] = semantic_summary
            webhook_alert_payloads.append(normalized_payload)

        result_records["semantic_summary"] = semantic_summary
        result_records["webhook_alert_payloads"] = webhook_alert_payloads
        result_payload["metrics"] = result_metrics
        result_payload["interpretation"] = result_interpretation
        result_payload["records"] = result_records
        return result_payload

    def _empty_result(overall_text, source_text, priority_text):
        return _attach_monitoring_semantics({
            "watchlist_snapshot_df": pd.DataFrame(),
            "watchlist_display_df": pd.DataFrame(),
            "priority_snapshot_df": pd.DataFrame(),
            "priority_display_df": pd.DataFrame(),
            "source_resilience_summary_df": pd.DataFrame(),
            "source_resilience_display_df": pd.DataFrame(),
            "source_event_log_df": pd.DataFrame(),
            "source_event_log_display_df": pd.DataFrame(),
            "provider_attempts_df": pd.DataFrame(),
            "provider_attempts_display_df": pd.DataFrame(),
            "monitor_group_summary_df": pd.DataFrame(),
            "monitor_group_display_df": pd.DataFrame(),
            "review_focus_display_df": pd.DataFrame(),
            "alert_group_summary_df": pd.DataFrame(),
            "alert_group_display_df": pd.DataFrame(),
            "notification_center_df": pd.DataFrame(),
            "notification_center_display_df": pd.DataFrame(),
            "current_alerts_df": pd.DataFrame(),
            "current_alerts_display_df": pd.DataFrame(),
            "recent_alert_log_df": pd.DataFrame(),
            "recent_alert_log_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "watchlist_count": 0,
                "valid_quote_count": 0,
                "candidate_count": 0,
                "watch_count": 0,
                "review_ready_count": 0,
                "review_cautious_count": 0,
                "review_defer_count": 0,
                "priority_ticker": candidate_summary.get("priority_ticker") or "",
                "priority_change_pct": pd.NA,
                "priority_candidate_tier": "当前无",
                "priority_review_status": "当前无",
                "priority_last_price": pd.NA,
                "priority_reason_summary": candidate_summary.get(
                    "priority_reason", "当前优先原因仍有限。"
                ),
                "priority_risk_summary": candidate_summary.get(
                    "risk_note", "当前风险提示仍有限。"
                ),
                "last_update_text": "当前无更新",
                "source_label": "当前无可用市场快照",
                "primary_combo_name": None,
                "primary_combo_status": "当前暂无主线",
                "primary_combo_text": "当前还没有明确主线组合",
                "requested_source_mode": requested_monitoring_source,
                "requested_source_label": requested_monitoring_source_label,
                "requested_source_role_label": "选择策略"
                if requested_monitoring_source == "follow_research"
                else (
                    "主工作流数据源"
                    if requested_monitoring_source == PRIMARY_WORKFLOW_SOURCE
                    else (
                    "监控策略"
                    if requested_monitoring_source == RESILIENT_LIVE_MONITOR_SOURCE
                    else "正式监控 provider"
                    )
                ),
                "active_source_mode": resolved_monitoring_source,
                "active_source_label": "当前无可用市场快照",
                "active_source_role_label": "当前无",
                "provider_status": "empty",
                "provider_issue_label": "当前无 provider 读数",
                "source_quality_status": "empty",
                "source_quality_label": "当前无可用快照",
                "fallback_state_label": "当前无回退",
                "fallback_summary_text": "当前无回退",
                "source_semantics_text": (
                    f"请求源为 {requested_monitoring_source_label}，"
                    "当前还没有形成可用的实际输出源。"
                ),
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
                "refresh_interval_seconds": normalized_refresh_interval,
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
            },
            "interpretation": {
                "overall_text": overall_text,
                "source_text": source_text,
                "priority_text": priority_text,
                "watchlist_text": "当前 watchlist 监控快照仍有限。",
                "freshness_text": "当前还没有可用于近实时监控的最新更新时间。",
                "resilience_text": "当前还没有形成可读的监控源韧性摘要。",
                "alerts_text": "当前还没有形成可用于盘中提醒的监控变化。",
                "notification_center_text": "当前通知中心还没有形成需要单独展示的提醒。",
                "dedupe_text": "提醒治理层当前还没有形成可去重的提醒记录。",
                "data_quality_text": "当前没有额外的数据质量提醒。",
                "boundary_text": "这层只用于当前 watchlist / 候选 / 优先股票的近实时监控，不会改写 posterior、replay 或规则校准这些历史研究结论。",
                "caution_text": "市场快照层只用于近实时监控准备和人工决策支持，不构成自动执行或投资建议。",
            },
            "records": {
                "watchlist_symbols": [],
                "priority_ticker": candidate_summary.get("priority_ticker") or "",
                "primary_combo": {},
                "priority_card": {},
                "source_resilience": {},
                "source_event_log": [],
                "provider_attempts": [],
                "monitoring_groups": [],
                "alert_groups": [],
                "alert_state": {
                    "watchlist_map": {},
                    "priority_ticker": candidate_summary.get("priority_ticker") or "",
                    "priority_candidate_tier": "当前无",
                    "priority_review_status": "当前无",
                    "priority_risk_summary": candidate_summary.get(
                        "risk_note", "当前风险提示仍有限。"
                    ),
                    "freshness_status": "empty",
                    "fallback_active": False,
                    "fallback_reason": "",
                    "requested_source_mode": requested_monitoring_source,
                    "active_source_mode": resolved_monitoring_source,
                    "provider_status": "empty",
                    "source_quality_status": "empty",
                    "source_event_log": [],
                    "leading_rule": _safe_text(leading_rule, ""),
                    "context_label": _safe_text(context_label, ""),
                    "active_alert_keys": [],
                    "active_dedupe_keys": [],
                    "alert_memory": {},
                },
                "current_alerts": [],
                "alert_log": [],
                "notification_center": {
                    "status": "当前平稳",
                    "unread_count": 0,
                    "warning_count": 0,
                    "attention_count": 0,
                    "info_count": 0,
                    "suppressed_count": 0,
                    "latest_summary_text": "当前无提醒",
                    "feed": [],
                },
                "webhook_alert_payloads": [],
            },
        })

    def _safe_text(value, fallback="当前无"):
        if pd.isna(value):
            return fallback
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none"}:
            return fallback
        return text

    def _format_pct_text(value):
        return "-" if pd.isna(value) else f"{value:.2%}"

    def _format_price_text(value):
        return "-" if pd.isna(value) else f"{value:.2f}"

    def _resolve_primary_combo():
        if retention_summary_df.empty:
            return {}

        primary_df = retention_summary_df[
            retention_summary_df.get("组合管理状态", pd.Series(dtype="object"))
            == "Champion / 主线保留"
        ]
        if not primary_df.empty and "组合管理排序" in primary_df.columns:
            primary_df = primary_df.sort_values(
                "组合管理排序",
                key=lambda series: pd.to_numeric(series, errors="coerce").fillna(999),
            )
        if primary_df.empty:
            primary_df = retention_summary_df[
                retention_summary_df.get("当前保留状态", pd.Series(dtype="object")) == "主线保留"
            ]
        if primary_df.empty:
            primary_df = retention_summary_df[
                retention_summary_df.get("组合管理状态", pd.Series(dtype="object"))
                == "Challenger / 挑战组合"
            ]
        if not primary_df.empty and "组合管理排序" in primary_df.columns:
            primary_df = primary_df.sort_values(
                "组合管理排序",
                key=lambda series: pd.to_numeric(series, errors="coerce").fillna(999),
            )
        if primary_df.empty:
            primary_df = retention_summary_df[
                retention_summary_df.get("当前保留状态", pd.Series(dtype="object")) == "继续观察"
            ]
        if primary_df.empty:
            primary_df = retention_summary_df
        if primary_df.empty:
            return {}
        return primary_df.iloc[0].to_dict()

    def _build_watchlist_symbols():
        if candidate_df.empty or "股票代码" not in candidate_df.columns:
            return ticker_list[:max_watchlist_size]

        candidate_watchlist_df = candidate_df[
            candidate_df.get("候选层级", pd.Series(dtype="object")).isin(["候选池", "观察池"])
        ].copy()
        watchlist_symbols = normalize_market_symbols(
            candidate_watchlist_df.get("股票代码", pd.Series(dtype="object")).tolist()
        )
        if not watchlist_symbols:
            watchlist_symbols = normalize_market_symbols(candidate_df["股票代码"].tolist())
        if not watchlist_symbols:
            watchlist_symbols = ticker_list
        return watchlist_symbols[:max_watchlist_size]

    def _build_group_row(group_name, subset_df, description_text):
        valid_subset_df = subset_df[subset_df["数据状态"].isin(["可用", "样本有限"])].copy()
        latest_update = (
            pd.to_datetime(valid_subset_df["最新日期"], errors="coerce").max()
            if not valid_subset_df.empty
            else pd.NaT
        )
        return {
            "监控分组": group_name,
            "股票数": int(len(subset_df)),
            "有效行情数": int(len(valid_subset_df)),
            "上涨数": int((valid_subset_df["涨跌幅"].fillna(-999) > 0).sum()),
            "下跌数": int((valid_subset_df["涨跌幅"].fillna(999) < 0).sum()),
            "平均涨跌幅": valid_subset_df["涨跌幅"].mean() if not valid_subset_df.empty else pd.NA,
            "最新更新": latest_update.strftime("%Y-%m-%d") if not pd.isna(latest_update) else "当前无更新",
            "当前监控说明": description_text,
        }

    def _safe_int(value, fallback=0):
        try:
            if pd.isna(value):
                return int(fallback)
        except Exception:
            pass
        try:
            return int(value)
        except Exception:
            return int(fallback)

    def _safe_float(value, fallback=pd.NA):
        try:
            numeric_value = pd.to_numeric(value, errors="coerce")
            if pd.isna(numeric_value):
                return fallback
            return float(numeric_value)
        except Exception:
            return fallback

    def _normalize_alert_severity(level_text):
        safe_level_text = _safe_text(level_text, "信息")
        return ALERT_SEVERITY_LABELS.get(safe_level_text, "信息")

    def _severity_rank(level_text):
        return ALERT_SEVERITY_RANK.get(_normalize_alert_severity(level_text), 3)

    def _resolve_alert_group(trigger_type):
        return ALERT_TYPE_GROUP_LABELS.get(
            _safe_text(trigger_type, "当前提醒"),
            "风险 / 规则 / 场景变化",
        )

    def _resolve_alert_cooldown_seconds(trigger_type, severity_label):
        return int(
            ALERT_TYPE_COOLDOWN_SECONDS.get(
                _safe_text(trigger_type, ""),
                ALERT_DEFAULT_COOLDOWN_SECONDS.get(
                    _normalize_alert_severity(severity_label),
                    180,
                ),
            )
        )

    def _risk_score(text):
        safe_text = _safe_text(text, "")
        if not safe_text:
            return 0
        keyword_weights = {
            "暂缓": 3,
            "回撤": 2,
            "风险": 2,
            "谨慎": 2,
            "警惕": 2,
            "降级": 2,
            "不足": 1,
            "减弱": 1,
            "弱": 1,
            "不稳": 1,
            "下行": 1,
            "偏高": 1,
        }
        score = 0
        for keyword, weight in keyword_weights.items():
            if keyword in safe_text:
                score += weight
        return score

    def _candidate_rank(tier_text):
        return {"候选池": 2, "观察池": 1, "暂不考虑": 0}.get(_safe_text(tier_text, "当前无"), -1)

    def _review_rank(status_text):
        return {"可人工复核": 2, "需谨慎复核": 1, "当前暂缓": 0}.get(
            _safe_text(status_text, "当前无"), -1
        )

    def _normalize_previous_watchlist_map(previous_map):
        normalized_map = {}
        for symbol, payload in dict(previous_map or {}).items():
            safe_symbol = _safe_text(symbol, "")
            if not safe_symbol:
                continue
            payload = dict(payload or {})
            change_pct_value = pd.to_numeric(payload.get("change_pct"), errors="coerce")
            normalized_map[safe_symbol] = {
                "candidate_tier": _safe_text(payload.get("candidate_tier"), "当前无"),
                "review_status": _safe_text(payload.get("review_status"), "当前无"),
                "change_pct": change_pct_value if not pd.isna(change_pct_value) else pd.NA,
                "risk_summary": _safe_text(payload.get("risk_summary"), ""),
                "data_status": _safe_text(payload.get("data_status"), "当前无"),
            }
        return normalized_map

    def _normalize_alert_memory(memory_map):
        normalized_memory = {}
        for key, value in dict(memory_map or {}).items():
            safe_key = _safe_text(key, "")
            if not safe_key or not isinstance(value, dict):
                continue
            normalized_memory[safe_key] = {
                "last_logged_epoch": _safe_float(value.get("last_logged_epoch"), pd.NA),
                "last_seen_epoch": _safe_float(value.get("last_seen_epoch"), pd.NA),
                "repeat_count": max(1, _safe_int(value.get("repeat_count"), 1)),
                "last_alert_id": _safe_text(value.get("last_alert_id"), ""),
                "last_summary_text": _safe_text(value.get("last_summary_text"), ""),
                "last_severity": _normalize_alert_severity(value.get("last_severity", "信息")),
            }
        return normalized_memory

    def _normalize_alert_log_records(alert_records):
        normalized_records = []
        for record in list(alert_records or []):
            if not isinstance(record, dict):
                continue
            dedupe_key = _safe_text(record.get("dedupe_key"), _safe_text(record.get("event_key"), ""))
            trigger_type = _safe_text(record.get("触发类型"), _safe_text(record.get("alert_type"), "当前提醒"))
            severity_label = _normalize_alert_severity(record.get("级别") or record.get("severity"))
            alert_group = _safe_text(
                record.get("分组"),
                _resolve_alert_group(trigger_type),
            )
            summary_text = _safe_text(
                record.get("提醒摘要"),
                record.get("summary_text"),
            )
            if summary_text == "当前无":
                summary_text = f"{trigger_type}：{_safe_text(record.get('关注对象'), '当前无')}"
            normalized_records.append(
                {
                    "alert_id": _safe_text(record.get("alert_id"), dedupe_key),
                    "dedupe_key": dedupe_key,
                    "event_key": _safe_text(record.get("event_key"), ""),
                    "触发时间": _safe_text(record.get("触发时间"), "当前无更新"),
                    "最近触发时间": _safe_text(
                        record.get("最近触发时间"),
                        _safe_text(record.get("触发时间"), "当前无更新"),
                    ),
                    "级别": severity_label,
                    "分组": alert_group,
                    "新状态": _safe_text(record.get("新状态"), "已记录"),
                    "重复次数": max(1, _safe_int(record.get("重复次数"), 1)),
                    "触发类型": trigger_type,
                    "提醒摘要": summary_text,
                    "关注对象": _safe_text(record.get("关注对象"), "当前无"),
                    "当前状态": _safe_text(record.get("当前状态"), "当前无"),
                    "触发原因": _safe_text(record.get("触发原因"), "当前提醒仍有限。"),
                    "监控上下文": _safe_text(record.get("监控上下文"), "当前监控层"),
                    "alert_type": trigger_type,
                    "severity": severity_label,
                    "alert_group": alert_group,
                    "summary_text": summary_text,
                    "symbol_list": list(record.get("symbol_list") or []),
                    "cooldown_seconds": _safe_int(
                        record.get("cooldown_seconds"),
                        _resolve_alert_cooldown_seconds(trigger_type, severity_label),
                    ),
                    "last_logged_epoch": _safe_float(record.get("last_logged_epoch"), pd.NA),
                    "last_seen_epoch": _safe_float(record.get("last_seen_epoch"), pd.NA),
                }
            )
        return normalized_records[:MAX_MONITOR_ALERT_LOGS]

    def _normalize_source_event_log_records(event_records):
        normalized_records = []
        for record in list(event_records or []):
            if not isinstance(record, dict):
                continue
            normalized_records.append(
                {
                    "事件时间": _safe_text(record.get("事件时间"), "当前无更新"),
                    "事件类型": _safe_text(record.get("事件类型"), "当前状态"),
                    "请求源": _safe_text(record.get("请求源"), "当前无"),
                    "激活源": _safe_text(record.get("激活源"), "当前无"),
                    "provider 状态": _safe_text(record.get("provider 状态"), "当前无"),
                    "监控质量": _safe_text(
                        record.get("监控质量", record.get("source quality")),
                        "当前无",
                    ),
                    "回退状态": _safe_text(record.get("回退状态"), "当前无"),
                    "事件说明": _safe_text(record.get("事件说明"), "当前无说明"),
                    "event_key": _safe_text(record.get("event_key"), ""),
                }
            )
        return normalized_records[:MAX_MONITOR_ALERT_LOGS]

    fetch_epoch = time.time()

    def _build_alert_row(
        level_text,
        trigger_type,
        focus_name,
        current_state,
        reason_text,
        event_key,
        dedupe_key=None,
        symbol_list=None,
        summary_text=None,
    ):
        severity_label = _normalize_alert_severity(level_text)
        alert_group = _resolve_alert_group(trigger_type)
        stable_dedupe_key = _safe_text(dedupe_key or event_key, _safe_text(event_key, trigger_type))
        stable_symbol_list = [
            symbol for symbol in list(symbol_list or []) if _safe_text(symbol, "")
        ]
        if not stable_symbol_list and _safe_text(focus_name, "") not in [
            "",
            "当前无",
            active_source_label,
            freshness_label,
            _safe_text(leading_rule, ""),
            _safe_text(context_label, ""),
        ]:
            stable_symbol_list = [_safe_text(focus_name, "")]
        compact_summary = _safe_text(
            summary_text,
            f"{_safe_text(trigger_type, '当前提醒')}：{_safe_text(focus_name, '当前无')}",
        )
        return {
            "alert_id": f"{int(fetch_epoch)}:{stable_dedupe_key}",
            "dedupe_key": stable_dedupe_key,
            "event_key": event_key,
            "触发时间": fetched_at_text,
            "最近触发时间": fetched_at_text,
            "级别": severity_label,
            "分组": alert_group,
            "新状态": "持续提醒",
            "重复次数": 1,
            "触发类型": trigger_type,
            "提醒摘要": compact_summary,
            "关注对象": focus_name,
            "当前状态": current_state,
            "触发原因": reason_text,
            "监控上下文": f"{active_source_label} / {freshness_label}",
            "alert_type": trigger_type,
            "severity": severity_label,
            "alert_group": alert_group,
            "summary_text": compact_summary,
            "symbol_list": stable_symbol_list,
            "cooldown_seconds": _resolve_alert_cooldown_seconds(trigger_type, severity_label),
            "last_logged_epoch": pd.NA,
            "last_seen_epoch": fetch_epoch,
        }

    primary_combo = _resolve_primary_combo()
    watchlist_symbols = _build_watchlist_symbols()
    priority_ticker = (
        candidate_summary.get("priority_ticker")
        or (watchlist_symbols[0] if watchlist_symbols else "")
    )

    if not watchlist_symbols:
        return _empty_result(
            "当前还没有形成可用于市场监控准备的 watchlist。",
            "当前市场数据层已经准备好，但还没有候选池 / 股票池结果可用于生成监控快照。",
            "当前优先关注股票仍有限，先完成候选池或主线路径分析后，这里才会生成近实时快照。",
        )

    watchlist_snapshot = get_watchlist_quotes(
        watchlist_symbols,
        data_source=resolved_monitoring_source,
        uploaded_df=uploaded_df,
        refresh_token=refresh_token,
    )
    priority_snapshot = get_market_snapshot(
        [priority_ticker] if priority_ticker else [],
        data_source=resolved_monitoring_source,
        uploaded_df=uploaded_df,
        refresh_token=refresh_token,
    )

    watchlist_snapshot_df = watchlist_snapshot.get("snapshot_df", pd.DataFrame()).copy()
    priority_snapshot_df = priority_snapshot.get("snapshot_df", pd.DataFrame()).copy()
    watchlist_meta = watchlist_snapshot.get("meta", {})
    requested_source_mode = watchlist_meta.get(
        "requested_source_mode",
        requested_monitoring_source,
    )
    requested_source_label = _safe_text(
        watchlist_meta.get("requested_source_label"),
        get_market_source_label(requested_source_mode),
    )
    requested_source_role_label = _safe_text(
        watchlist_meta.get("requested_source_role_label"),
        "选择策略"
        if requested_source_mode == "follow_research"
        else (
            "监控策略"
            if requested_source_mode == RESILIENT_LIVE_MONITOR_SOURCE
            else "正式监控 provider"
        ),
    )
    active_source_mode = watchlist_meta.get("active_source_mode", resolved_monitoring_source)
    active_source_label = watchlist_meta.get(
        "active_source_label",
        watchlist_meta.get("source_label", "当前无可用市场快照"),
    )
    active_source_role_label = _safe_text(
        watchlist_meta.get("active_source_role_label"),
        "正式监控 provider"
        if active_source_mode == TENCENT_QUOTE_LIVE_SOURCE
        else (
            "缓存回退"
            if active_source_mode == "live_cache"
            else (
                "上传快照回退"
                if active_source_mode == "uploaded"
                else ("本地样例回退" if active_source_mode == "sample_local" else "数据来源")
            )
        ),
    )
    freshness_status = watchlist_meta.get("freshness_status", "static")
    freshness_label = watchlist_meta.get("freshness_label", "静态快照")
    fallback_active = bool(watchlist_meta.get("fallback_active", False))
    fallback_reason = _safe_text(watchlist_meta.get("fallback_reason"), "")
    fetched_at_text = watchlist_meta.get("fetched_at_text", "当前无更新")
    provider_status = _safe_text(watchlist_meta.get("provider_status"), "当前无")
    provider_issue_label = _safe_text(
        watchlist_meta.get("provider_issue_label"), "当前无 provider 异常"
    )
    source_quality_status = _safe_text(
        watchlist_meta.get("source_quality_status"), "static_snapshot"
    )
    source_quality_label = _safe_text(
        watchlist_meta.get("source_quality_label"), freshness_label
    )
    fallback_state_label = _safe_text(
        watchlist_meta.get("fallback_state_label"), "当前无回退"
    )
    primary_provider_label = _safe_text(
        watchlist_meta.get("primary_provider_label"),
        active_source_label,
    )
    secondary_provider_label = _safe_text(
        watchlist_meta.get("secondary_provider_label"),
        "当前无",
    )
    provider_chain_text = _safe_text(
        watchlist_meta.get("provider_chain_text"),
        active_source_label,
    )
    provider_switch_count = _safe_int(watchlist_meta.get("provider_switch_count"), 0)
    recent_provider_event = _safe_text(
        watchlist_meta.get("recent_provider_event"),
        "当前无 provider 事件",
    )
    cache_age_seconds = pd.to_numeric(
        watchlist_meta.get("cache_age_seconds"), errors="coerce"
    )
    cache_age_text = (
        "当前无缓存年龄"
        if pd.isna(cache_age_seconds)
        else (
            f"{int(round(float(cache_age_seconds)))} 秒"
            if float(cache_age_seconds) < 60
            else f"{int(round(float(cache_age_seconds) / 60.0))} 分钟"
        )
    )
    requested_source_detail_text = (
        f"{requested_source_label}（当前解析为 {get_market_source_label(resolved_monitoring_source)}）"
        if requested_source_mode == "follow_research"
        else (
            f"{requested_source_label}（当前运营主线由 qt.gtimg 承担近实时快照，历史研究输入按需回退）"
            if requested_source_mode == PRIMARY_WORKFLOW_SOURCE
            else (
            f"{requested_source_label}（当前正式 provider 为 {primary_provider_label}）"
            if requested_source_mode == RESILIENT_LIVE_MONITOR_SOURCE
            else requested_source_label
            )
        )
    )
    active_source_detail_text = (
        f"{active_source_label}（实际输出源）"
        if active_source_mode == TENCENT_QUOTE_LIVE_SOURCE
        else (
            f"{active_source_label}（缓存回退）"
            if active_source_mode == "live_cache"
            else (
                f"{active_source_label}（上传快照回退）"
                if active_source_mode == "uploaded"
                else (
                    f"{active_source_label}（本地样例回退）"
                    if active_source_mode == "sample_local"
                    else active_source_label
                )
            )
        )
    )
    fallback_summary_text = (
        watchlist_meta.get("fallback_summary_text")
        or (
            f"{fallback_state_label}：{fallback_reason or recent_provider_event}"
            if fallback_active
            else "当前无回退"
        )
    )
    source_semantics_text = (
        watchlist_meta.get("source_semantics_text")
        or f"请求源为 {requested_source_detail_text}，实际输出源为 {active_source_detail_text}，当前监控质量为 {source_quality_label}，{fallback_summary_text}。"
    )
    provider_attempts = list(watchlist_meta.get("provider_attempts", []) or [])
    provider_attempts_df = pd.DataFrame(provider_attempts)
    provider_attempts_display_df = provider_attempts_df.copy()
    if not provider_attempts_display_df.empty:
        provider_attempts_display_df = provider_attempts_display_df.rename(
            columns={
                "provider_label": "provider",
                "attempt_role": "角色",
                "attempt_stage": "阶段",
                "provider_status": "provider 状态",
                "result_status": "结果",
                "active_source_label": "实际输出源",
                "fallback_state_label": "回退状态",
                "latest_available_text": "最近可用更新",
                "message": "说明",
            }
        )
        provider_attempts_display_df["是否激活"] = provider_attempts_display_df.get(
            "ok", pd.Series(dtype="bool")
        ).map(lambda value: "是" if bool(value) else "否")

    source_resilience_summary_df = pd.DataFrame(
        [
            {
                "请求源": requested_source_detail_text,
                "请求源模式": requested_source_mode,
                "请求源角色": requested_source_role_label,
                "激活源": active_source_detail_text,
                "激活源模式": active_source_mode,
                "激活源角色": active_source_role_label,
                "正式 provider": primary_provider_label,
                "备援 provider": secondary_provider_label or "当前无",
                "provider 状态": provider_status,
                "provider 读法": provider_issue_label,
                "监控质量": source_quality_label,
                "回退状态": fallback_state_label,
                "数据时效": freshness_label,
                "最近 provider 事件": recent_provider_event,
                "provider 切换次数": provider_switch_count,
                "最近可用更新": watchlist_meta.get(
                    "latest_available_datetime_text",
                    watchlist_meta.get("latest_available_date_text", "当前无更新"),
                ),
                "最近抓取": fetched_at_text,
                "provider 链路": provider_chain_text,
                "缓存年龄": cache_age_text,
            }
        ]
    )
    source_resilience_display_df = source_resilience_summary_df.copy()

    if watchlist_snapshot_df.empty:
        return _empty_result(
            "当前还没有形成可读的市场监控快照。",
            watchlist_meta.get("message", "当前市场数据源还没有返回可用快照。"),
            "当前优先关注股票仍有限，暂时无法生成近实时优先股票快照。",
        )

    if not candidate_df.empty and "股票代码" in candidate_df.columns:
        candidate_merge_columns = [
            column_name
            for column_name in ["股票代码", "候选层级", "当前排名", "当前证据", "主要支持点", "主要提醒"]
            if column_name in candidate_df.columns
        ]
        watchlist_snapshot_df = watchlist_snapshot_df.merge(
            candidate_df[candidate_merge_columns].drop_duplicates(subset=["股票代码"]),
            on="股票代码",
            how="left",
        )

    if not review_summary_df.empty and "股票代码" in review_summary_df.columns:
        review_merge_columns = [
            column_name
            for column_name in [
                "股票代码",
                "人工复核门",
                "当前层级",
                "一致性等级",
                "最近变动",
                "复核理由",
                "主要风险",
            ]
            if column_name in review_summary_df.columns
        ]
        watchlist_snapshot_df = watchlist_snapshot_df.merge(
            review_summary_df[review_merge_columns].drop_duplicates(subset=["股票代码"]),
            on="股票代码",
            how="left",
        )

    for column_name in [
        "候选层级",
        "当前排名",
        "当前证据",
        "主要支持点",
        "主要提醒",
        "人工复核门",
        "当前层级",
        "一致性等级",
        "最近变动",
        "复核理由",
        "主要风险",
    ]:
        if column_name not in watchlist_snapshot_df.columns:
            watchlist_snapshot_df[column_name] = pd.NA

    tier_order = {"候选池": 0, "观察池": 1, "暂不考虑": 2}
    review_order = {"可人工复核": 0, "需谨慎复核": 1, "当前暂缓": 2}
    watchlist_snapshot_df["_tier_order"] = (
        watchlist_snapshot_df["候选层级"].map(tier_order).fillna(9)
    )
    watchlist_snapshot_df["_review_order"] = (
        watchlist_snapshot_df["人工复核门"].map(review_order).fillna(9)
    )
    watchlist_snapshot_df["_rank_order"] = pd.to_numeric(
        watchlist_snapshot_df["当前排名"], errors="coerce"
    ).fillna(999)
    watchlist_snapshot_df = (
        watchlist_snapshot_df.sort_values(
            ["_tier_order", "_review_order", "_rank_order", "股票代码"]
        )
        .drop(columns=["_tier_order", "_review_order", "_rank_order"])
        .reset_index(drop=True)
    )

    priority_snapshot_df = priority_snapshot_df.copy()
    if not priority_snapshot_df.empty:
        priority_snapshot_df = priority_snapshot_df.merge(
            watchlist_snapshot_df[
                [
                    column_name
                    for column_name in [
                        "股票代码",
                        "候选层级",
                        "当前排名",
                        "当前证据",
                        "主要支持点",
                        "主要提醒",
                        "人工复核门",
                        "当前层级",
                        "一致性等级",
                        "最近变动",
                        "复核理由",
                        "主要风险",
                    ]
                    if column_name in watchlist_snapshot_df.columns
                ]
            ].drop_duplicates(subset=["股票代码"]),
            on="股票代码",
            how="left",
        )

    watchlist_display_df = watchlist_snapshot_df.copy()
    for column_name in ["涨跌幅", "日内振幅", "相对20日均量"]:
        if column_name in watchlist_display_df.columns:
            watchlist_display_df[column_name] = watchlist_display_df[column_name].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )
    for column_name in ["最新价", "前收"]:
        if column_name in watchlist_display_df.columns:
            watchlist_display_df[column_name] = watchlist_display_df[column_name].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2f}"
            )
    if "成交量" in watchlist_display_df.columns:
        watchlist_display_df["成交量"] = watchlist_display_df["成交量"].map(
            lambda value: "-" if pd.isna(value) else f"{int(value)}"
        )
    if "当前排名" in watchlist_display_df.columns:
        watchlist_display_df["当前排名"] = watchlist_display_df["当前排名"].map(
            lambda value: "-" if pd.isna(value) else int(value)
        )
    if "最新日期" in watchlist_display_df.columns:
        watchlist_display_df["最新日期"] = pd.to_datetime(
            watchlist_display_df["最新日期"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")

    priority_display_df = priority_snapshot_df.copy()
    if not priority_display_df.empty:
        for column_name in ["涨跌幅", "日内振幅", "相对20日均量"]:
            if column_name in priority_display_df.columns:
                priority_display_df[column_name] = priority_display_df[column_name].map(
                    lambda value: "-" if pd.isna(value) else f"{value:.2%}"
                )
        for column_name in ["最新价", "前收"]:
            if column_name in priority_display_df.columns:
                priority_display_df[column_name] = priority_display_df[column_name].map(
                    lambda value: "-" if pd.isna(value) else f"{value:.2f}"
                )
        if "最新日期" in priority_display_df.columns:
            priority_display_df["最新日期"] = pd.to_datetime(
                priority_display_df["最新日期"], errors="coerce"
            ).dt.strftime("%Y-%m-%d")

    chart_df = watchlist_snapshot_df[
        watchlist_snapshot_df["数据状态"].isin(["可用", "样本有限"])
    ][["股票代码", "涨跌幅"]].copy()
    chart_df["涨跌幅标签"] = chart_df["涨跌幅"].map(
        lambda value: "-" if pd.isna(value) else f"{value:.2%}"
    )
    chart_df = chart_df.sort_values("涨跌幅", ascending=True).reset_index(drop=True)

    valid_watchlist_df = watchlist_snapshot_df[
        watchlist_snapshot_df["数据状态"].isin(["可用", "样本有限"])
    ].copy()
    positive_count = int((valid_watchlist_df["涨跌幅"].fillna(-999) > 0).sum())
    negative_count = int((valid_watchlist_df["涨跌幅"].fillna(999) < 0).sum())
    priority_row = priority_snapshot_df.iloc[0].to_dict() if not priority_snapshot_df.empty else {}
    if not priority_row and not watchlist_snapshot_df.empty:
        priority_match_df = watchlist_snapshot_df[watchlist_snapshot_df["股票代码"] == priority_ticker]
        if not priority_match_df.empty:
            priority_row = priority_match_df.iloc[0].to_dict()

    primary_combo_name = primary_combo.get("组合名称")
    primary_combo_status = primary_combo.get(
        "组合管理状态",
        primary_combo.get("当前保留状态", "当前暂无主线"),
    )
    primary_combo_text = (
        f"{primary_combo.get('模型', '当前模型')} × "
        f"{primary_combo.get('特征配置', '当前特征')} × "
        f"{primary_combo.get('规则设定', '当前规则')}"
        if primary_combo
        else "当前还没有明确主线组合"
    )

    strongest_row = (
        valid_watchlist_df.sort_values("涨跌幅", ascending=False).iloc[0].to_dict()
        if not valid_watchlist_df.empty and valid_watchlist_df["涨跌幅"].notna().any()
        else {}
    )
    priority_change_pct = priority_row.get("涨跌幅", pd.NA)
    priority_change_text = _format_pct_text(priority_change_pct)
    candidate_count = int((watchlist_snapshot_df["候选层级"] == "候选池").sum())
    watch_count = int((watchlist_snapshot_df["候选层级"] == "观察池").sum())
    review_ready_count = int((watchlist_snapshot_df["人工复核门"] == "可人工复核").sum())
    review_cautious_count = int((watchlist_snapshot_df["人工复核门"] == "需谨慎复核").sum())
    review_defer_count = int((watchlist_snapshot_df["人工复核门"] == "当前暂缓").sum())
    priority_candidate_tier = _safe_text(
        priority_row.get("候选层级", candidate_summary.get("priority_tier")),
        "当前无",
    )
    priority_review_status = _safe_text(priority_row.get("人工复核门"), "当前无")
    priority_reason_summary = _safe_text(
        candidate_summary.get("priority_reason")
        or priority_row.get("复核理由")
        or priority_row.get("主要支持点")
        or priority_row.get("当前证据"),
        "当前优先原因仍有限。",
    )
    priority_risk_summary = _safe_text(
        candidate_summary.get("risk_note")
        or priority_row.get("主要风险")
        or priority_row.get("主要提醒"),
        "当前风险提示仍有限。",
    )
    priority_card = {
        "ticker": priority_ticker,
        "last_price": priority_row.get("最新价", pd.NA),
        "last_price_text": _format_price_text(priority_row.get("最新价", pd.NA)),
        "change_pct": priority_change_pct,
        "change_text": priority_change_text,
        "last_update_text": _safe_text(
            priority_row.get("最新日期"),
            watchlist_meta.get("latest_available_date_text", "当前无更新"),
        ),
        "candidate_tier": priority_candidate_tier,
        "review_status": priority_review_status,
        "reason_summary": priority_reason_summary,
        "risk_summary": priority_risk_summary,
        "data_status": _safe_text(priority_row.get("数据状态"), "当前无"),
        "source_label": active_source_label,
        "freshness_label": freshness_label,
        "fetched_at_text": fetched_at_text,
    }

    current_watchlist_state = {}
    for row in watchlist_snapshot_df.to_dict("records"):
        symbol = _safe_text(row.get("股票代码"), "")
        if not symbol:
            continue
        change_pct_value = pd.to_numeric(row.get("涨跌幅"), errors="coerce")
        current_watchlist_state[symbol] = {
            "candidate_tier": _safe_text(row.get("候选层级"), "当前无"),
            "review_status": _safe_text(row.get("人工复核门"), "当前无"),
            "change_pct": change_pct_value if not pd.isna(change_pct_value) else pd.NA,
            "risk_summary": _safe_text(
                row.get("主要风险") or row.get("主要提醒") or priority_risk_summary,
                "",
            ),
            "data_status": _safe_text(row.get("数据状态"), "当前无"),
        }

    previous_watchlist_state = _normalize_previous_watchlist_map(
        previous_monitor_state.get("watchlist_map", {})
    )
    previous_active_alert_keys = set(previous_monitor_state.get("active_alert_keys", []) or [])
    previous_active_dedupe_keys = set(previous_monitor_state.get("active_dedupe_keys", []) or [])
    previous_alert_memory = _normalize_alert_memory(previous_monitor_state.get("alert_memory", {}))
    previous_source_event_log = _normalize_source_event_log_records(
        previous_monitor_state.get("source_event_log", [])
    )
    previous_provider_status = _safe_text(previous_monitor_state.get("provider_status"), "")
    previous_active_source_mode = _safe_text(previous_monitor_state.get("active_source_mode"), "")
    previous_active_source_label = (
        get_market_source_label(previous_active_source_mode)
        if previous_active_source_mode
        else ""
    )
    previous_source_quality_status = _safe_text(
        previous_monitor_state.get("source_quality_status"), ""
    )
    previous_fallback_state_label = _safe_text(
        previous_monitor_state.get("fallback_state_label"), ""
    )
    current_source_event_rows = []
    if previous_active_source_mode and previous_active_source_mode != active_source_mode:
        current_source_event_rows.append(
            {
                "事件时间": fetched_at_text,
                "事件类型": "监控源切换",
                "请求源": requested_source_detail_text,
                "激活源": active_source_detail_text,
                "provider 状态": provider_status,
                "监控质量": source_quality_label,
                "回退状态": fallback_state_label,
                "事件说明": (
                    f"当前监控激活源已从 {previous_active_source_label or previous_active_source_mode} 切换为 {active_source_label}，"
                    f" 当前实际输出源为 {active_source_label}。"
                ),
                "event_key": f"source:switch:{previous_active_source_mode}:{active_source_mode}",
            }
        )
    if previous_provider_status and previous_provider_status != provider_status:
        current_source_event_rows.append(
            {
                "事件时间": fetched_at_text,
                "事件类型": "provider 恢复" if provider_status == "ok" else "provider 状态变化",
                "请求源": requested_source_detail_text,
                "激活源": active_source_detail_text,
                "provider 状态": provider_status,
                "监控质量": source_quality_label,
                "回退状态": fallback_state_label,
                "事件说明": (
                    f"当前 provider 状态已从 {previous_provider_status} 变化为 {provider_status}；"
                    f" 当前读法：{provider_issue_label if provider_status != 'ok' else 'provider 已恢复可用'}。"
                ),
                "event_key": f"provider:status:{previous_provider_status}:{provider_status}",
            }
        )
    if previous_source_quality_status and previous_source_quality_status != source_quality_status:
        current_source_event_rows.append(
            {
                "事件时间": fetched_at_text,
                "事件类型": "监控质量变化",
                "请求源": requested_source_detail_text,
                "激活源": active_source_detail_text,
                "provider 状态": provider_status,
                "监控质量": source_quality_label,
                "回退状态": fallback_state_label,
                "事件说明": (
                    f"当前监控质量状态已从 {previous_source_quality_status} 变化为 {source_quality_status}，"
                    f" 当前标签为 {source_quality_label}。"
                ),
                "event_key": f"source:quality:{previous_source_quality_status}:{source_quality_status}",
            }
        )
    if previous_fallback_state_label and previous_fallback_state_label != fallback_state_label:
        current_source_event_rows.append(
            {
                "事件时间": fetched_at_text,
                "事件类型": "回退状态变化",
                "请求源": requested_source_detail_text,
                "激活源": active_source_detail_text,
                "provider 状态": provider_status,
                "监控质量": source_quality_label,
                "回退状态": fallback_state_label,
                "事件说明": (
                    f"当前回退状态已从 {previous_fallback_state_label} 变化为 {fallback_state_label}。"
                ),
                "event_key": f"fallback:state:{previous_fallback_state_label}:{fallback_state_label}",
            }
        )
    if not current_source_event_rows:
        current_source_event_rows.append(
            {
                "事件时间": fetched_at_text,
                "事件类型": "当前监控状态",
                "请求源": requested_source_detail_text,
                "激活源": active_source_detail_text,
                "provider 状态": provider_status,
                "监控质量": source_quality_label,
                "回退状态": fallback_state_label,
                "事件说明": recent_provider_event,
                "event_key": f"source:heartbeat:{requested_source_mode}:{active_source_mode}:{provider_status}",
            }
        )

    source_event_log_records = []
    seen_source_event_keys = set()
    for record in current_source_event_rows + previous_source_event_log:
        event_key = _safe_text(record.get("event_key"), "")
        if not event_key or event_key in seen_source_event_keys:
            continue
        source_event_log_records.append(record)
        seen_source_event_keys.add(event_key)
        if len(source_event_log_records) >= MAX_MONITOR_ALERT_LOGS:
            break
    source_event_log_df = pd.DataFrame(source_event_log_records)
    source_event_log_display_df = source_event_log_df.drop(
        columns=["event_key"], errors="ignore"
    ).copy()
    current_alert_rows = []

    for symbol, current_state in current_watchlist_state.items():
        previous_state = previous_watchlist_state.get(symbol, {})
        current_tier = current_state["candidate_tier"]
        previous_tier = _safe_text(previous_state.get("candidate_tier"), "")
        current_review = current_state["review_status"]
        previous_review = _safe_text(previous_state.get("review_status"), "")

        if not previous_state:
            if current_tier == "候选池":
                current_alert_rows.append(
                    _build_alert_row(
                        "高优先级",
                        "新进候选池",
                        symbol,
                        f"{current_tier} / {current_review}",
                        "当前名字首次进入近实时监控的高优先级候选层，值得继续人工跟踪。",
                        f"candidate:new:{symbol}:{current_tier}:{current_review}",
                        dedupe_key=f"candidate:new:{symbol}",
                    )
                )
            elif current_tier == "观察池":
                current_alert_rows.append(
                    _build_alert_row(
                        "关注",
                        "新进观察池",
                        symbol,
                        f"{current_tier} / {current_review}",
                        "当前名字首次进入监控 watchlist，适合继续观察后续分层变化。",
                        f"watch:new:{symbol}:{current_tier}:{current_review}",
                        dedupe_key=f"watch:new:{symbol}",
                    )
                )
        elif previous_tier != current_tier:
            if previous_tier == "观察池" and current_tier == "候选池":
                current_alert_rows.append(
                    _build_alert_row(
                        "高优先级",
                        "观察 → 候选",
                        symbol,
                        f"{current_tier} / {current_review}",
                        "当前名字从观察层提升到候选层，说明当前证据和分层位置有所增强。",
                        f"tier:up:{symbol}:{previous_tier}:{current_tier}",
                        dedupe_key=f"tier:up:{symbol}",
                    )
                )
            elif previous_tier == "候选池" and current_tier == "观察池":
                current_alert_rows.append(
                    _build_alert_row(
                        "关注",
                        "候选 → 观察",
                        symbol,
                        f"{current_tier} / {current_review}",
                        "当前名字从候选层回落到观察层，需要重新确认当前证据是否仍足够。",
                        f"tier:down:{symbol}:{previous_tier}:{current_tier}",
                        dedupe_key=f"tier:down:{symbol}",
                    )
                )
            elif current_tier == "暂不考虑":
                current_alert_rows.append(
                    _build_alert_row(
                        "提示",
                        "离开监控主层",
                        symbol,
                        f"{current_tier} / {current_review}",
                        "当前名字已经退出当前候选/观察主层，短期内更适合降级跟踪。",
                        f"tier:deprioritized:{symbol}:{previous_tier}:{current_tier}",
                        dedupe_key=f"tier:deprioritized:{symbol}",
                    )
                )

        if previous_review != current_review:
            if current_review == "可人工复核":
                current_alert_rows.append(
                    _build_alert_row(
                        "高优先级",
                        "进入可人工复核",
                        symbol,
                        f"{current_tier} / {current_review}",
                        "当前名字已经进入可人工复核层，更适合进入下一步人工筛查。",
                        f"review:ready:{symbol}:{previous_review}:{current_review}",
                        dedupe_key=f"review:ready:{symbol}",
                    )
                )
            elif previous_review == "可人工复核" and current_review in ["需谨慎复核", "当前暂缓"]:
                current_alert_rows.append(
                    _build_alert_row(
                        "高优先级" if current_review == "当前暂缓" else "关注",
                        "人工复核门转弱",
                        symbol,
                        f"{current_tier} / {current_review}",
                        "当前人工复核门状态较上一轮更弱，说明短期人工跟踪门槛已经上升。",
                        f"review:worse:{symbol}:{previous_review}:{current_review}",
                        dedupe_key=f"review:worse:{symbol}",
                    )
                )
            elif previous_review == "需谨慎复核" and current_review == "当前暂缓":
                current_alert_rows.append(
                    _build_alert_row(
                        "关注",
                        "谨慎复核 → 暂缓",
                        symbol,
                        f"{current_tier} / {current_review}",
                        "当前名字已从谨慎复核进一步回落到暂缓层，短期更适合降低优先级。",
                        f"review:defer:{symbol}:{previous_review}:{current_review}",
                        dedupe_key=f"review:defer:{symbol}",
                    )
                )

        current_change_pct = current_state.get("change_pct", pd.NA)
        if not pd.isna(current_change_pct) and abs(float(current_change_pct)) >= MONITOR_WATCHLIST_MOVE_ALERT_THRESHOLD:
            current_alert_rows.append(
                _build_alert_row(
                    "关注",
                    "watchlist 波动放大",
                    symbol,
                    f"{current_tier} / {current_review}",
                    f"当前 watchlist 股票涨跌幅达到 {_format_pct_text(current_change_pct)}，已超过近实时监控阈值。",
                    f"move:watch:{symbol}:{'up' if float(current_change_pct) > 0 else 'down'}",
                    dedupe_key=f"move:watch:{symbol}:{'up' if float(current_change_pct) > 0 else 'down'}",
                )
            )

    for symbol, previous_state in previous_watchlist_state.items():
        if symbol not in current_watchlist_state:
            previous_tier = _safe_text(previous_state.get("candidate_tier"), "当前无")
            current_alert_rows.append(
                _build_alert_row(
                    "提示",
                    "离开当前 watchlist",
                    symbol,
                    previous_tier,
                    "当前名字已不在本轮 near-live watchlist 里，短期监控优先级下降。",
                    f"watch:leave:{symbol}:{previous_tier}",
                    dedupe_key=f"watch:leave:{symbol}",
                )
            )

    previous_priority_ticker = _safe_text(previous_monitor_state.get("priority_ticker"), "")
    if previous_priority_ticker and previous_priority_ticker != priority_ticker:
        current_alert_rows.append(
            _build_alert_row(
                "高优先级",
                "优先关注股票变化",
                priority_ticker or "当前无",
                f"{priority_candidate_tier} / {priority_review_status}",
                f"当前优先关注股票已从 {previous_priority_ticker} 变为 {priority_ticker or '当前无'}，说明当前 shortlist 首位发生了变化。",
                f"priority:change:{previous_priority_ticker}:{priority_ticker}",
                dedupe_key="priority:change",
            )
        )

    if not pd.isna(priority_change_pct) and abs(float(priority_change_pct)) >= MONITOR_PRIORITY_MOVE_ALERT_THRESHOLD:
        current_alert_rows.append(
            _build_alert_row(
                "高优先级",
                "优先股票波动放大",
                priority_ticker or "当前无",
                f"{priority_candidate_tier} / {priority_review_status}",
                f"当前优先股票涨跌幅达到 {priority_change_text}，已超过优先监控阈值。",
                f"priority:move:{priority_ticker}:{'up' if float(priority_change_pct) > 0 else 'down'}",
                dedupe_key=f"priority:move:{priority_ticker}:{'up' if float(priority_change_pct) > 0 else 'down'}",
            )
        )

    previous_risk_summary = _safe_text(previous_monitor_state.get("priority_risk_summary"), "")
    if previous_risk_summary and priority_risk_summary != previous_risk_summary:
        current_risk_score = _risk_score(priority_risk_summary)
        previous_risk_score = _risk_score(previous_risk_summary)
        if current_risk_score > previous_risk_score:
            current_alert_rows.append(
                _build_alert_row(
                    "关注",
                    "风险提示增强",
                    priority_ticker or "当前无",
                    priority_review_status,
                    f"当前优先股票风险提示由“{previous_risk_summary}”变为“{priority_risk_summary}”，风险读法明显转强。",
                    f"risk:stronger:{priority_ticker}:{current_risk_score}",
                    dedupe_key=f"risk:stronger:{priority_ticker}",
                )
            )

    current_leading_rule = _safe_text(leading_rule, "")
    previous_leading_rule = _safe_text(previous_monitor_state.get("leading_rule"), "")
    if previous_leading_rule and current_leading_rule and previous_leading_rule != current_leading_rule:
        current_alert_rows.append(
            _build_alert_row(
                "关注",
                "领先规则变化",
                current_leading_rule,
                primary_combo_text,
                f"当前领先规则已从 {previous_leading_rule} 变化为 {current_leading_rule}，需要重新理解当前主线路径。",
                f"rule:change:{previous_leading_rule}:{current_leading_rule}",
                dedupe_key="rule:change",
            )
        )

    current_context_label = _safe_text(context_label, "")
    previous_context_label = _safe_text(previous_monitor_state.get("context_label"), "")
    if previous_context_label and current_context_label and previous_context_label != current_context_label:
        current_alert_rows.append(
            _build_alert_row(
                "关注",
                "当前场景变化",
                current_context_label,
                primary_combo_text,
                f"当前主场景已从 {previous_context_label} 变化为 {current_context_label}，说明近实时监控的读法背景发生了变化。",
                f"context:change:{previous_context_label}:{current_context_label}",
                dedupe_key="context:change",
            )
        )

    previous_freshness_status = _safe_text(previous_monitor_state.get("freshness_status"), "")
    if previous_freshness_status and previous_freshness_status != freshness_status:
        current_alert_rows.append(
            _build_alert_row(
                "关注" if freshness_status in ["delayed", "fallback_cache"] else "提示",
                "数据时效变化",
                active_source_label,
                freshness_label,
                f"当前监控时效已从 {previous_freshness_status} 变化为 {freshness_status}，需要重新确认 near-live 数据的新鲜度。",
                f"freshness:change:{previous_freshness_status}:{freshness_status}",
                dedupe_key=f"freshness:change:{previous_freshness_status}:{freshness_status}",
            )
        )

    if previous_active_source_mode and previous_active_source_mode != active_source_mode:
        current_alert_rows.append(
            _build_alert_row(
                "关注",
                "监控源切换",
                active_source_label,
                source_quality_label,
                f"当前监控实际输出源已从 {previous_active_source_mode} 切换为 {active_source_mode}，需要重新确认当前 near-live 读法边界。",
                f"source:switch:{previous_active_source_mode}:{active_source_mode}",
                dedupe_key="source:switch",
            )
        )

    if previous_provider_status and previous_provider_status != provider_status:
        current_alert_rows.append(
            _build_alert_row(
                "提示" if provider_status == "ok" else "关注",
                "provider 恢复" if provider_status == "ok" else "provider 状态变化",
                active_source_label,
                provider_status,
                (
                    f"当前 provider 状态已从 {previous_provider_status} 变化为 {provider_status}。"
                    if provider_status == "ok"
                    else f"当前 provider 状态已从 {previous_provider_status} 变化为 {provider_status}，{provider_issue_label}。"
                ),
                f"provider:status:{previous_provider_status}:{provider_status}",
                dedupe_key="provider:status",
            )
        )

    previous_fallback_active = bool(previous_monitor_state.get("fallback_active", False))
    if fallback_active:
        current_alert_rows.append(
            _build_alert_row(
                "关注",
                "监控源触发回退",
                active_source_label,
                freshness_label,
                fallback_reason or f"当前监控源已进入 {fallback_state_label}。",
                f"data:fallback:{active_source_mode}:{_safe_text(fallback_reason, 'fallback')}",
                dedupe_key=f"data:fallback:{active_source_mode}",
            )
        )
    elif previous_fallback_active and not fallback_active:
        current_alert_rows.append(
            _build_alert_row(
                "提示",
                "监控源恢复可用",
                active_source_label,
                freshness_label,
                "当前监控源已经退出回退状态，near-live 快照重新可用。",
                f"data:recovered:{active_source_mode}",
                dedupe_key=f"data:recovered:{active_source_mode}",
            )
        )

    if freshness_status in ["delayed", "fallback_sample", "fallback_uploaded", "error", "empty"]:
        current_alert_rows.append(
            _build_alert_row(
                "关注" if freshness_status in ["delayed", "fallback_cache"] else "提示",
                "最新更新偏旧",
                active_source_label,
                freshness_label,
                f"当前监控最新可用更新为 {watchlist_meta.get('latest_available_datetime_text', watchlist_meta.get('latest_available_date_text', '当前无更新'))}，更适合作为谨慎监控参考。",
                f"data:stale:{freshness_status}:{watchlist_meta.get('latest_available_date_text', 'na')}",
                dedupe_key=f"data:stale:{freshness_status}",
            )
        )

    deduped_current_alerts = {}
    for alert_row in current_alert_rows:
        dedupe_key = _safe_text(alert_row.get("dedupe_key"), _safe_text(alert_row.get("event_key"), ""))
        existing_alert = deduped_current_alerts.get(dedupe_key)
        if existing_alert is None or _severity_rank(alert_row.get("级别")) < _severity_rank(
            existing_alert.get("级别")
        ):
            deduped_current_alerts[dedupe_key] = alert_row
    current_alert_rows = sorted(
        deduped_current_alerts.values(),
        key=lambda record: (
            {"新提醒": 0, "持续提醒": 1, "冷却抑制": 2}.get(
                _safe_text(record.get("新状态"), "持续提醒"),
                3,
            ),
            _severity_rank(record.get("级别")),
            _safe_text(record.get("分组"), "风险 / 规则 / 场景变化"),
            record.get("关注对象", ""),
            record.get("触发类型", ""),
        ),
    )

    normalized_previous_alert_log = _normalize_alert_log_records(previous_alert_log)
    previous_alert_log_map = {}
    for record in normalized_previous_alert_log:
        log_key = _safe_text(record.get("dedupe_key"), _safe_text(record.get("event_key"), ""))
        if log_key and log_key not in previous_alert_log_map:
            previous_alert_log_map[log_key] = record

    new_alert_rows = []
    suppressed_alert_count = 0
    updated_alert_memory = dict(previous_alert_memory)
    for alert_row in current_alert_rows:
        dedupe_key = _safe_text(alert_row.get("dedupe_key"), _safe_text(alert_row.get("event_key"), ""))
        previous_memory = previous_alert_memory.get(dedupe_key, {})
        previous_log_record = previous_alert_log_map.get(dedupe_key, {})
        repeat_count = max(
            1,
            _safe_int(previous_memory.get("repeat_count"), _safe_int(previous_log_record.get("重复次数"), 1)),
        )
        last_logged_epoch = _safe_float(
            previous_memory.get("last_logged_epoch"),
            _safe_float(previous_log_record.get("last_logged_epoch"), pd.NA),
        )
        was_active = bool(
            dedupe_key in previous_active_dedupe_keys
            or _safe_text(alert_row.get("event_key"), "") in previous_active_alert_keys
        )
        cooldown_seconds = _safe_int(
            alert_row.get("cooldown_seconds"),
            _resolve_alert_cooldown_seconds(alert_row.get("触发类型"), alert_row.get("级别")),
        )

        if was_active:
            alert_row["新状态"] = "持续提醒"
        elif not pd.isna(last_logged_epoch) and (fetch_epoch - float(last_logged_epoch)) < cooldown_seconds:
            alert_row["新状态"] = "冷却抑制"
            suppressed_alert_count += 1
            repeat_count += 1
        else:
            alert_row["新状态"] = "新提醒"
            new_alert_rows.append(alert_row)

        alert_row["重复次数"] = repeat_count
        alert_row["last_seen_epoch"] = fetch_epoch
        alert_row["last_logged_epoch"] = (
            fetch_epoch if alert_row["新状态"] == "新提醒" else last_logged_epoch
        )
        updated_alert_memory[dedupe_key] = {
            "last_logged_epoch": alert_row["last_logged_epoch"],
            "last_seen_epoch": fetch_epoch,
            "repeat_count": repeat_count,
            "last_alert_id": _safe_text(alert_row.get("alert_id"), ""),
            "last_summary_text": _safe_text(alert_row.get("提醒摘要"), ""),
            "last_severity": _safe_text(alert_row.get("级别"), "信息"),
        }

    current_alert_rows = sorted(
        current_alert_rows,
        key=lambda record: (
            {"新提醒": 0, "持续提醒": 1, "冷却抑制": 2}.get(
                _safe_text(record.get("新状态"), "持续提醒"),
                3,
            ),
            _severity_rank(record.get("级别")),
            _safe_text(record.get("分组"), "风险 / 规则 / 场景变化"),
            record.get("关注对象", ""),
            record.get("触发类型", ""),
        ),
    )

    current_active_alert_keys = [
        _safe_text(record.get("event_key"), "")
        for record in current_alert_rows
        if _safe_text(record.get("event_key"), "")
    ]
    current_active_dedupe_keys = [
        _safe_text(record.get("dedupe_key"), "")
        for record in current_alert_rows
        if _safe_text(record.get("dedupe_key"), "")
    ]

    recent_alert_log_records = []
    seen_log_keys = set()
    for record in new_alert_rows + normalized_previous_alert_log:
        dedupe_key = _safe_text(record.get("dedupe_key"), _safe_text(record.get("event_key"), ""))
        if not dedupe_key:
            continue
        if dedupe_key in seen_log_keys:
            continue
        merged_record = dict(previous_alert_log_map.get(dedupe_key, {}))
        merged_record.update(record)
        merged_record["dedupe_key"] = dedupe_key
        merged_record["最近触发时间"] = fetched_at_text
        merged_record["重复次数"] = max(
            1,
            _safe_int(merged_record.get("重复次数"), 1),
        )
        merged_record["新状态"] = _safe_text(merged_record.get("新状态"), "已记录")
        merged_record["last_logged_epoch"] = _safe_float(
            merged_record.get("last_logged_epoch"),
            fetch_epoch if merged_record["新状态"] == "新提醒" else pd.NA,
        )
        merged_record["last_seen_epoch"] = fetch_epoch
        recent_alert_log_records.append(merged_record)
        seen_log_keys.add(dedupe_key)
        if len(recent_alert_log_records) >= MAX_MONITOR_ALERT_LOGS:
            break

    for alert_row in current_alert_rows:
        if _safe_text(alert_row.get("新状态"), "") != "冷却抑制":
            continue
        dedupe_key = _safe_text(alert_row.get("dedupe_key"), _safe_text(alert_row.get("event_key"), ""))
        for index, record in enumerate(recent_alert_log_records):
            if _safe_text(record.get("dedupe_key"), "") != dedupe_key:
                continue
            updated_record = dict(record)
            updated_record["最近触发时间"] = fetched_at_text
            updated_record["重复次数"] = max(
                _safe_int(updated_record.get("重复次数"), 1),
                _safe_int(alert_row.get("重复次数"), 1),
            )
            updated_record["新状态"] = "冷却抑制"
            updated_record["last_seen_epoch"] = fetch_epoch
            recent_alert_log_records[index] = updated_record
            break

    deduped_recent_alert_log = recent_alert_log_records[:MAX_MONITOR_ALERT_LOGS]

    current_alerts_df = pd.DataFrame(current_alert_rows)
    recent_alert_log_df = pd.DataFrame(deduped_recent_alert_log)
    notification_center_df = current_alerts_df[
        [
            column_name
            for column_name in [
                "新状态",
                "级别",
                "分组",
                "提醒摘要",
                "关注对象",
                "当前状态",
                "触发时间",
            ]
            if column_name in current_alerts_df.columns
        ]
    ].copy()
    alert_group_summary_df = pd.DataFrame(
        [
            {
                "提醒分组": group_name,
                "当前提醒数": int(len(group_df)),
                "新提醒数": int((group_df["新状态"] == "新提醒").sum()),
                "警示": int((group_df["级别"] == "警示").sum()),
                "关注": int((group_df["级别"] == "关注").sum()),
                "信息": int((group_df["级别"] == "信息").sum()),
                "最新提醒": _safe_text(group_df.iloc[0].get("提醒摘要"), "当前无提醒"),
            }
            for group_name, group_df in (
                current_alerts_df.groupby("分组", dropna=False)
                if not current_alerts_df.empty
                else []
            )
        ]
    )
    if not alert_group_summary_df.empty:
        alert_group_summary_df = alert_group_summary_df.sort_values(
            ["警示", "新提醒数", "当前提醒数", "提醒分组"],
            ascending=[False, False, False, True],
        ).reset_index(drop=True)

    current_alerts_display_df = current_alerts_df.drop(
        columns=[
            "event_key",
            "dedupe_key",
            "alert_id",
            "alert_type",
            "severity",
            "alert_group",
            "summary_text",
            "symbol_list",
            "cooldown_seconds",
            "last_logged_epoch",
            "last_seen_epoch",
        ],
        errors="ignore",
    )
    recent_alert_log_display_df = recent_alert_log_df.drop(
        columns=[
            "event_key",
            "dedupe_key",
            "alert_id",
            "alert_type",
            "severity",
            "alert_group",
            "summary_text",
            "symbol_list",
            "cooldown_seconds",
            "last_logged_epoch",
            "last_seen_epoch",
        ],
        errors="ignore",
    )
    notification_center_display_df = notification_center_df.copy()
    alert_group_display_df = alert_group_summary_df.copy()

    warning_alert_count = int(sum(record.get("级别") == "警示" for record in current_alert_rows))
    attention_alert_count = int(sum(record.get("级别") == "关注" for record in current_alert_rows))
    info_alert_count = int(sum(record.get("级别") == "信息" for record in current_alert_rows))
    high_priority_alert_count = warning_alert_count
    data_quality_alert_count = int(
        sum(record.get("分组") == "数据质量 / freshness / fallback 变化" for record in current_alert_rows)
    )
    new_alert_count = int(len(new_alert_rows))
    latest_alert_title = (
        current_alert_rows[0].get("提醒摘要", current_alert_rows[0].get("触发类型", "当前无提醒"))
        if current_alert_rows
        else "当前无提醒"
    )
    latest_alert_level = (
        current_alert_rows[0].get("级别", "当前无")
        if current_alert_rows
        else "当前无"
    )
    latest_alert_group = (
        current_alert_rows[0].get("分组", "当前无")
        if current_alert_rows
        else "当前无"
    )
    notification_center_status = "当前平稳"
    if warning_alert_count > 0:
        notification_center_status = "警示"
    elif attention_alert_count > 0:
        notification_center_status = "关注"
    elif info_alert_count > 0:
        notification_center_status = "信息"
    if new_alert_count > 0 and notification_center_status != "当前平稳":
        notification_center_status = f"{notification_center_status} · 有新提醒"

    monitor_group_summary_df = pd.DataFrame(
        [
            _build_group_row(
                "当前候选池",
                watchlist_snapshot_df[watchlist_snapshot_df["候选层级"] == "候选池"].copy(),
                "仍处于当前高优先级候选层，适合继续监控当前走势和复核状态。",
            ),
            _build_group_row(
                "当前观察池",
                watchlist_snapshot_df[watchlist_snapshot_df["候选层级"] == "观察池"].copy(),
                "当前仍值得观察，但暂未进入更高优先级候选层。",
            ),
            _build_group_row(
                "当前可人工复核",
                watchlist_snapshot_df[watchlist_snapshot_df["人工复核门"] == "可人工复核"].copy(),
                "更适合作为当前人工复核和后续纸面跟踪的优先名字。",
            ),
            _build_group_row(
                "当前需谨慎复核",
                watchlist_snapshot_df[watchlist_snapshot_df["人工复核门"] == "需谨慎复核"].copy(),
                "当前仍值得盯住，但要重点留意风险提示和证据一致性。",
            ),
            _build_group_row(
                "当前暂缓",
                watchlist_snapshot_df[watchlist_snapshot_df["人工复核门"] == "当前暂缓"].copy(),
                "当前更多保留在观察层，不代表功能异常，也不表示自动排除。",
            ),
        ]
    )
    monitor_group_summary_df = monitor_group_summary_df[
        monitor_group_summary_df["股票数"] > 0
    ].reset_index(drop=True)
    monitor_group_display_df = monitor_group_summary_df.copy()
    if not monitor_group_display_df.empty and "平均涨跌幅" in monitor_group_display_df.columns:
        monitor_group_display_df["平均涨跌幅"] = monitor_group_display_df["平均涨跌幅"].map(
            lambda value: "-" if pd.isna(value) else f"{value:.2%}"
        )

    review_focus_display_df = watchlist_display_df[
        watchlist_display_df["人工复核门"].isin(["可人工复核", "需谨慎复核"])
    ].copy()

    overall_text = (
        f"当前监控层覆盖 {len(watchlist_symbols)} 只 watchlist 股票，"
        f" 其中 {watchlist_meta.get('valid_symbol_count', 0)} 只具备可用快照；"
        f" 当前候选池 {candidate_count} 只、观察池 {watch_count} 只、可人工复核 {review_ready_count} 只。"
    )
    source_text = (
        f"当前市场快照请求源为 {requested_source_detail_text}，实际输出源为 {active_source_detail_text}；"
        f" provider 链路为 {provider_chain_text}；最近可用更新为 {watchlist_meta.get('latest_available_datetime_text', watchlist_meta.get('latest_available_date_text', '当前无更新'))}。"
        + (
            f" 当前回退状态为 {fallback_summary_text}。"
            if fallback_active
            else ""
        )
    )
    priority_text = (
        f"当前优先关注股票为 {priority_ticker or '当前无'}，"
        f" 最新涨跌幅 {priority_change_text}；"
        f" 当前层级 / 人工复核门为 {priority_candidate_tier} / {priority_review_status}；"
        f" 优先原因：{priority_reason_summary}"
    )
    watchlist_text = (
        f"当前 watchlist 里上涨 {positive_count} 只、下跌 {negative_count} 只；"
        f" 若要先看更适合继续跟踪的名字，可优先关注 {strongest_row.get('股票代码', priority_ticker or '当前无')} "
        f"和当前 {review_ready_count} 只可人工复核股票。"
    )
    resilience_text = (
        f"当前请求源为 {requested_source_detail_text}，当前正式 provider 为 {primary_provider_label}；"
        f" 当前实际输出源为 {active_source_detail_text}，监控质量标签为 {source_quality_label}，"
        f" provider 状态为 {provider_status}，回退状态为 {fallback_state_label}，最近事件：{recent_provider_event}。"
        + (
            f" 当前缓存年龄约 {cache_age_text}。"
            if fallback_state_label == "已回退最近成功缓存"
            else ""
        )
    )

    return _attach_monitoring_semantics({
        "watchlist_snapshot_df": watchlist_snapshot_df,
        "watchlist_display_df": watchlist_display_df,
        "priority_snapshot_df": priority_snapshot_df,
        "priority_display_df": priority_display_df,
        "source_resilience_summary_df": source_resilience_summary_df,
        "source_resilience_display_df": source_resilience_display_df,
        "source_event_log_df": source_event_log_df,
        "source_event_log_display_df": source_event_log_display_df,
        "provider_attempts_df": provider_attempts_df,
        "provider_attempts_display_df": provider_attempts_display_df,
        "monitor_group_summary_df": monitor_group_summary_df,
        "monitor_group_display_df": monitor_group_display_df,
        "review_focus_display_df": review_focus_display_df,
        "alert_group_summary_df": alert_group_summary_df,
        "alert_group_display_df": alert_group_display_df,
        "notification_center_df": notification_center_df,
        "notification_center_display_df": notification_center_display_df,
        "current_alerts_df": current_alerts_df,
        "current_alerts_display_df": current_alerts_display_df,
        "recent_alert_log_df": recent_alert_log_df,
        "recent_alert_log_display_df": recent_alert_log_display_df,
        "chart_df": chart_df,
        "metrics": {
            "watchlist_count": int(len(watchlist_symbols)),
            "valid_quote_count": int(watchlist_meta.get("valid_symbol_count", 0)),
            "candidate_count": candidate_count,
            "watch_count": watch_count,
            "review_ready_count": review_ready_count,
            "review_cautious_count": review_cautious_count,
            "review_defer_count": review_defer_count,
            "priority_ticker": priority_ticker,
            "priority_change_pct": priority_change_pct,
            "priority_candidate_tier": priority_candidate_tier,
            "priority_review_status": priority_review_status,
            "priority_last_price": priority_row.get("最新价", pd.NA),
            "priority_reason_summary": priority_reason_summary,
            "priority_risk_summary": priority_risk_summary,
            "last_update_text": watchlist_meta.get("latest_available_date_text", "当前无更新"),
            "source_label": active_source_label,
            "primary_combo_name": primary_combo_name,
            "primary_combo_status": primary_combo_status,
            "primary_combo_text": primary_combo_text,
            "requested_source_mode": requested_source_mode,
            "requested_source_label": requested_source_label,
            "requested_source_role_label": requested_source_role_label,
            "requested_source_detail_text": requested_source_detail_text,
            "active_source_mode": active_source_mode,
            "active_source_label": active_source_label,
            "active_source_role_label": active_source_role_label,
            "active_source_detail_text": active_source_detail_text,
            "provider_status": provider_status,
            "provider_issue_label": provider_issue_label,
            "source_quality_status": source_quality_status,
            "source_quality_label": source_quality_label,
            "fallback_state_label": fallback_state_label,
            "fallback_summary_text": fallback_summary_text,
            "source_semantics_text": source_semantics_text,
            "primary_provider_label": primary_provider_label,
            "secondary_provider_label": secondary_provider_label,
            "provider_chain_text": provider_chain_text,
            "provider_switch_count": provider_switch_count,
            "recent_provider_event": recent_provider_event,
            "cache_age_text": cache_age_text,
            "freshness_status": freshness_status,
            "freshness_label": freshness_label,
            "fallback_active": fallback_active,
            "fallback_reason": fallback_reason,
            "fetched_at_text": fetched_at_text,
            "refresh_interval_seconds": normalized_refresh_interval,
            "alert_count": int(len(current_alert_rows)),
            "new_alert_count": new_alert_count,
            "high_priority_alert_count": high_priority_alert_count,
            "warning_alert_count": warning_alert_count,
            "attention_alert_count": attention_alert_count,
            "info_alert_count": info_alert_count,
            "data_quality_alert_count": data_quality_alert_count,
            "suppressed_alert_count": int(suppressed_alert_count),
            "latest_alert_title": latest_alert_title,
            "latest_alert_level": latest_alert_level,
            "latest_alert_group": latest_alert_group,
            "notification_center_status": notification_center_status,
        },
        "interpretation": {
            "overall_text": overall_text,
            "source_text": source_text,
            "priority_text": priority_text,
            "watchlist_text": watchlist_text,
            "resilience_text": resilience_text,
            "alerts_text": (
                f"当前共形成 {len(current_alert_rows)} 条监控提醒，"
                f"其中新提醒 {new_alert_count} 条、警示 {warning_alert_count} 条；"
                f" 最近关注点：{latest_alert_title}。"
                if current_alert_rows
                else "当前还没有形成需要特别提示的盘中提醒。"
            ),
            "notification_center_text": (
                f"通知中心当前状态为 {notification_center_status}；"
                f" 按分组看，{alert_group_display_df.iloc[0]['提醒分组']} 是当前最值得先看的提醒簇。"
                if not alert_group_display_df.empty
                else "通知中心当前仍较平稳，还没有形成需要单独聚焦的提醒分组。"
            ),
            "dedupe_text": (
                f"当前提醒已启用轻量去重和冷却抑制；本轮抑制了 {suppressed_alert_count} 条重复提醒。"
                if suppressed_alert_count > 0
                else "当前提醒已启用轻量去重和冷却抑制，重复变化不会在每次刷新里都再次冲入提醒中心。"
            ),
            "data_quality_text": (
                f"当前共有 {data_quality_alert_count} 条与 provider、时效或回退状态相关的提醒，"
                f" 当前 source quality 为 {source_quality_label}，provider 读法为 {provider_issue_label}；这些提醒会影响 near-live 监控信心，但不会改写历史研究结论。"
                if data_quality_alert_count > 0
                else f"当前没有额外的数据质量提醒；当前 source quality 为 {source_quality_label}，provider 状态为 {provider_status}，近实时监控读法相对稳定。"
            ),
            "freshness_text": (
                f"当前数据时效为 {freshness_label}，监控质量为 {source_quality_label}；"
                f" 最近抓取时间 {fetched_at_text}，最近可用更新 {watchlist_meta.get('latest_available_datetime_text', watchlist_meta.get('latest_available_date_text', '当前无更新'))}。"
                + (
                    f" 当前缓存年龄约 {cache_age_text}。"
                    if fallback_state_label == "已回退最近成功缓存"
                    else ""
                )
                + " 这更适合做 watchlist 状态跟踪，而不是替代历史后验验证。"
            ),
            "boundary_text": (
                "这层只反映当前候选 / 观察 / 人工复核门的近实时快照，"
                "不会自动改写 posterior、replay、规则校准或证据强弱判断。"
            ),
            "caution_text": "市场快照层只用于近实时监控准备和人工决策支持，不构成自动执行或投资建议。",
        },
        "records": {
            "watchlist_symbols": watchlist_symbols,
            "priority_ticker": priority_ticker,
            "primary_combo": primary_combo,
            "priority_card": priority_card,
            "source_resilience": source_resilience_summary_df.to_dict("records")[0]
            if not source_resilience_summary_df.empty
            else {},
            "source_event_log": source_event_log_records,
            "provider_attempts": provider_attempts,
            "monitoring_groups": monitor_group_summary_df.to_dict("records"),
            "alert_groups": alert_group_summary_df.to_dict("records"),
            "alert_state": {
                "watchlist_map": current_watchlist_state,
                "priority_ticker": priority_ticker,
                "priority_candidate_tier": priority_candidate_tier,
                "priority_review_status": priority_review_status,
                "priority_risk_summary": priority_risk_summary,
                "freshness_status": freshness_status,
                "fallback_active": fallback_active,
                "fallback_reason": fallback_reason,
                "fallback_state_label": fallback_state_label,
                "fallback_summary_text": fallback_summary_text,
                "requested_source_mode": requested_source_mode,
                "requested_source_label": requested_source_label,
                "active_source_mode": active_source_mode,
                "active_source_label": active_source_label,
                "provider_status": provider_status,
                "source_quality_status": source_quality_status,
                "source_event_log": source_event_log_records,
                "leading_rule": current_leading_rule,
                "context_label": current_context_label,
                "active_alert_keys": current_active_alert_keys,
                "active_dedupe_keys": current_active_dedupe_keys,
                "alert_memory": updated_alert_memory,
            },
            "current_alerts": current_alert_rows,
            "alert_log": deduped_recent_alert_log,
            "notification_center": {
                "status": notification_center_status,
                "unread_count": new_alert_count,
                "warning_count": warning_alert_count,
                "attention_count": attention_alert_count,
                "info_count": info_alert_count,
                "suppressed_count": int(suppressed_alert_count),
                "latest_summary_text": latest_alert_title,
                "feed": notification_center_df.head(MAX_NOTIFICATION_CENTER_FEED).to_dict("records"),
            },
            "webhook_alert_payloads": [
                {
                    "alert_id": _safe_text(record.get("alert_id"), ""),
                    "dedupe_key": _safe_text(record.get("dedupe_key"), ""),
                    "alert_type": _safe_text(record.get("触发类型"), "当前提醒"),
                    "severity": _safe_text(record.get("级别"), "信息"),
                    "alert_group": _safe_text(record.get("分组"), "风险 / 规则 / 场景变化"),
                    "timestamp": fetched_at_text,
                    "symbol_list": list(record.get("symbol_list") or []),
                    "summary_text": _safe_text(record.get("提醒摘要"), "当前提醒"),
                    "current_state": _safe_text(record.get("当前状态"), "当前无"),
                    "reason_text": _safe_text(record.get("触发原因"), "当前提醒仍有限。"),
                    "context": {
                        "monitor_context": _safe_text(record.get("监控上下文"), "当前监控层"),
                        "requested_source_mode": requested_source_mode,
                        "requested_source_label": requested_source_label,
                        "requested_source_detail_text": requested_source_detail_text,
                        "active_source_mode": active_source_mode,
                        "active_source_label": active_source_label,
                        "active_source_detail_text": active_source_detail_text,
                        "provider_status": provider_status,
                        "provider_issue_label": provider_issue_label,
                        "source_quality_status": source_quality_status,
                        "source_quality_label": source_quality_label,
                        "freshness_status": freshness_status,
                        "freshness_label": freshness_label,
                        "fallback_active": fallback_active,
                        "fallback_reason": fallback_reason,
                        "fallback_state_label": fallback_state_label,
                        "fallback_summary_text": fallback_summary_text,
                        "source_semantics_text": source_semantics_text,
                        "primary_provider_label": primary_provider_label,
                        "secondary_provider_label": secondary_provider_label,
                        "recent_provider_event": recent_provider_event,
                        "primary_combo_name": primary_combo_name,
                        "priority_ticker": priority_ticker,
                    },
                    "source_status": {
                        "requested_source_mode": requested_source_mode,
                        "requested_source_label": requested_source_label,
                        "requested_source_detail_text": requested_source_detail_text,
                        "active_source_mode": active_source_mode,
                        "active_source_label": active_source_label,
                        "active_source_detail_text": active_source_detail_text,
                        "provider_status": provider_status,
                        "provider_issue_label": provider_issue_label,
                        "source_quality_status": source_quality_status,
                        "source_quality_label": source_quality_label,
                        "freshness_status": freshness_status,
                        "freshness_label": freshness_label,
                        "fallback_active": fallback_active,
                        "fallback_reason": fallback_reason,
                        "fallback_state_label": fallback_state_label,
                        "fallback_summary_text": fallback_summary_text,
                    },
                    "dedupe": {
                        "cooldown_seconds": _safe_int(record.get("cooldown_seconds"), 0),
                        "repeat_count": _safe_int(record.get("重复次数"), 1),
                        "status": _safe_text(record.get("新状态"), "持续提醒"),
                    },
                }
                for record in current_alert_rows
            ],
            "data_recency": {
                "freshness_status": freshness_status,
                "freshness_label": freshness_label,
                "fallback_active": fallback_active,
                "fallback_reason": fallback_reason,
                "fetched_at_text": fetched_at_text,
                "requested_source_label": requested_source_label,
                "requested_source_detail_text": requested_source_detail_text,
                "active_source_label": active_source_label,
                "active_source_detail_text": active_source_detail_text,
                "provider_status": provider_status,
                "source_quality_label": source_quality_label,
                "fallback_state_label": fallback_state_label,
                "fallback_summary_text": fallback_summary_text,
                "source_semantics_text": source_semantics_text,
            },
        },
    })


def _build_candidate_rule_variant_posterior_row(
    rule_name,
    rule_config,
    summary_df,
    ranking_full_df,
    data_source,
    uploaded_df,
    start_date,
    end_date,
):
    def _get_summary_value(source_df, system_label, tier_name, horizon, column_name):
        return _safe_get_posterior_summary_value(
            source_df,
            system_label,
            tier_name,
            horizon,
            column_name,
        )

    def _build_gap(top_value, bottom_value):
        if pd.isna(top_value) or pd.isna(bottom_value):
            return pd.NA
        return top_value - bottom_value

    empty_history_df = pd.DataFrame()
    empty_change_df = pd.DataFrame()

    candidate_prepared = prepare_candidate_pool_data(summary_df, ranking_full_df, rule_config)
    candidate_df = candidate_prepared["candidate_df"]
    candidate_summary = candidate_prepared["summary"]
    review_prepared = build_candidate_manual_review_gate(
        candidate_df,
        empty_history_df,
        empty_change_df,
        rule_config,
    )
    posterior_prepared = build_candidate_posterior_validation(
        candidate_df,
        review_prepared["summary_df"],
        data_source,
        uploaded_df,
        start_date,
        end_date,
        rule_config=rule_config,
    )
    posterior_summary_df = posterior_prepared["summary_df"]

    candidate_avg_5 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 5, "平均后续收益")
    candidate_avg_10 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 10, "平均后续收益")
    candidate_avg_20 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 20, "平均后续收益")
    candidate_hit_5 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 5, "正收益比例")
    candidate_hit_10 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 10, "正收益比例")
    candidate_hit_20 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 20, "正收益比例")
    watch_avg_10 = _get_summary_value(posterior_summary_df, "候选池分层", "观察池", 10, "平均后续收益")
    defer_avg_10 = _get_summary_value(posterior_summary_df, "候选池分层", "暂不考虑", 10, "平均后续收益")
    review_ready_avg_10 = _get_summary_value(posterior_summary_df, "人工复核门", "可人工复核", 10, "平均后续收益")
    review_ready_hit_10 = _get_summary_value(posterior_summary_df, "人工复核门", "可人工复核", 10, "正收益比例")
    review_defer_avg_10 = _get_summary_value(posterior_summary_df, "人工复核门", "当前暂缓", 10, "平均后续收益")

    candidate_vs_watch_gap_10 = _build_gap(candidate_avg_10, watch_avg_10)
    candidate_vs_defer_gap_10 = _build_gap(candidate_avg_10, defer_avg_10)
    review_gate_gap_10 = _build_gap(review_ready_avg_10, review_defer_avg_10)
    usefulness_label = _build_candidate_rule_usefulness_label(
        candidate_summary["candidate_count"],
        candidate_vs_watch_gap_10,
        candidate_vs_defer_gap_10,
        candidate_avg_10,
    )

    row = {
        "规则设定": rule_name,
        "规则分组": rule_config.get("rule_group_label", "当前无"),
        "持有/退出风格": rule_config.get("holding_rule_label", "当前无"),
        "人工复核门风格": rule_config.get("review_rule_label", "当前无"),
        "风险闸门风格": rule_config.get("risk_rule_label", "当前无"),
        "规则说明": rule_config.get("preset_summary", "") or "当前规则用于透明比较候选池、人工复核门和风险闸门。",
        "候选池股票数": candidate_summary["candidate_count"],
        "观察池股票数": candidate_summary["watch_count"],
        "暂不考虑股票数": candidate_summary["deprioritized_count"],
        "可人工复核数": review_prepared["metrics"].get("review_ready_count", 0),
        "需谨慎复核数": review_prepared["metrics"].get("review_cautious_count", 0),
        "当前暂缓数": review_prepared["metrics"].get("review_defer_count", 0),
        "5日候选池平均后续收益": candidate_avg_5,
        "10日候选池平均后续收益": candidate_avg_10,
        "20日候选池平均后续收益": candidate_avg_20,
        "5日候选池正收益率": candidate_hit_5,
        "10日候选池正收益率": candidate_hit_10,
        "20日候选池正收益率": candidate_hit_20,
        "10日可人工复核平均后续收益": review_ready_avg_10,
        "10日可人工复核正收益率": review_ready_hit_10,
        "10日候选 vs 观察差值": candidate_vs_watch_gap_10,
        "10日候选 vs 暂缓差值": candidate_vs_defer_gap_10,
        "10日人工复核 vs 暂缓差值": review_gate_gap_10,
        "后验分层读数": usefulness_label,
        "后验主结论": posterior_prepared.get("interpretation", {}).get(
            "summary_text",
            "当前后验证据仍有限。",
        ),
    }
    return {
        "row": row,
        "candidate_prepared": candidate_prepared,
        "review_prepared": review_prepared,
        "posterior_prepared": posterior_prepared,
    }


def _build_manual_decision_detail_dataframe(log_records, uploaded_df, horizons):
    detail_rows = []
    max_horizon = max(horizons)
    for record in log_records:
        ticker = str(record.get("stock_code", "")).strip()
        if not ticker:
            continue

        record_data_source = record.get("data_source", "主数据源")
        decision_date = pd.to_datetime(record.get("decision_date"), errors="coerce")
        if pd.isna(decision_date):
            continue

        research_start_date = record.get("research_start_date") or (
            decision_date - pd.Timedelta(days=365)
        )
        stock_df = get_stock_dataframe_with_future_window(
            record_data_source,
            ticker,
            research_start_date,
            decision_date,
            max_horizon,
            uploaded_df,
        )
        if stock_df.empty:
            continue

        stock_df["Date"] = pd.to_datetime(stock_df["Date"], errors="coerce")
        in_sample_df = stock_df[stock_df["Date"] <= decision_date].copy()
        if in_sample_df.empty:
            continue

        entry_row = in_sample_df.iloc[-1]
        entry_close = pd.to_numeric(entry_row["Close"], errors="coerce")
        if pd.isna(entry_close) or entry_close <= 0:
            continue

        future_df = stock_df[stock_df["Date"] > entry_row["Date"]].reset_index(drop=True)
        if future_df.empty:
            continue

        for horizon in horizons:
            if len(future_df) < horizon:
                continue

            future_row = future_df.iloc[horizon - 1]
            future_close = pd.to_numeric(future_row["Close"], errors="coerce")
            if pd.isna(future_close) or future_close <= 0:
                continue

            future_return = future_close / entry_close - 1
            detail_rows.append(
                {
                    "decision_key": record.get("decision_key"),
                    "记录时间": record.get("logged_timestamp"),
                    "决策日期": str(pd.to_datetime(decision_date).date()),
                    "股票代码": ticker,
                    "人工动作": record.get("manual_action", "继续观察"),
                    "候选层级": record.get("candidate_tier", "当前无"),
                    "人工复核门": record.get("manual_review_gate", "当前无"),
                    "主场景": record.get("context_label", "当前无"),
                    "规则预设": record.get("rule_preset", "当前无"),
                    "领先规则": record.get("leading_rule", "当前无"),
                    "当前证据": record.get("current_evidence", "当前无"),
                    "后验天数": horizon,
                    "后续收益": future_return,
                    "是否正收益": 1 if future_return > 0 else 0,
                }
            )

    return pd.DataFrame(detail_rows)


@st.cache_data(show_spinner=False)
def build_manual_decision_followup(
    log_records,
    uploaded_df=None,
    horizons=None,
):
    horizons = horizons or POSTERIOR_VALIDATION_HORIZONS

    def _build_empty_result(overall_text, behavior_text, horizon_text, caution_text, summary_text):
        selected_horizon = 10 if 10 in horizons else horizons[0]
        return {
            "detail_df": pd.DataFrame(),
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "decision_count": 0,
                "effective_decision_count": 0,
                "tracked_count": 0,
                "observe_count": 0,
                "ignored_count": 0,
                "selected_horizon": selected_horizon,
                "tracked_gap": pd.NA,
                "positive_horizon_count": 0,
            },
            "interpretation": {
                "overall_text": overall_text,
                "behavior_text": behavior_text,
                "horizon_text": horizon_text,
                "caution_text": caution_text,
            },
            "summary_text": summary_text,
        }

    def _describe_horizon_pattern(gap_map):
        comparable_values = [
            gap_value for gap_value in gap_map.values() if not pd.isna(gap_value)
        ]
        if len(comparable_values) < 2:
            return "当前可用于人工决策后验比较的窗口仍偏少，暂时还看不清短期与较长窗口是否一致。"

        short_gap = gap_map.get(5, pd.NA)
        later_values = [
            gap_map.get(horizon, pd.NA)
            for horizon in [10, 20]
            if horizon in gap_map
        ]
        later_values = [value for value in later_values if not pd.isna(value)]

        if not pd.isna(short_gap) and short_gap > 0 and later_values and all(
            value <= 0 for value in later_values
        ):
            return "当前人工筛选更像只在短期略有提示，10/20 日窗口还没有稳定支持同样优势。"
        if all(value > 0 for value in comparable_values):
            return "当前人工筛选在多个后验窗口里都保持了正向差值，说明你的人工取舍已有一定连续性。"
        if any(value > 0 for value in comparable_values) and any(
            value <= 0 for value in comparable_values
        ):
            return "当前人工筛选在不同后验窗口之间仍有分化，更适合理解为阶段性提示，而不是稳定优势。"
        return "当前人工筛选在各后验窗口里都没有形成稳定正向差值，后续仍需继续积累。"

    if not log_records:
        return _build_empty_result(
            "当前还没有人工决策日志，因此暂时无法判断你的实际跟踪选择是否带来更好后续结果。",
            "开始记录“已跟踪 / 暂不跟踪 / 继续观察”后，这里会帮助你回看自己的人工筛选是否真的有增量价值。",
            "当前还没有人工决策后续结果，所以暂时看不出 5 / 10 / 20 日窗口差异。",
            "人工决策后续回看只用于纸面跟踪和复盘，不构成自动执行或投资建议。",
            "当前还没有人工决策日志，暂时无法生成纸面跟踪后续表现。",
        )

    detail_df = _build_manual_decision_detail_dataframe(log_records, uploaded_df, horizons)
    if detail_df.empty:
        return _build_empty_result(
            "当前人工决策日志已经保存，但日志对应日期之后还没有足够的后续交易日，因此暂时无法形成纸面跟踪后续结果。",
            "这通常意味着决策日志时间还比较近，或部分记录来自当前无法继续取到后续数据的样本。",
            "当前没有可比较的人工决策后续窗口，因此还看不出短期和较长窗口是否一致。",
            "人工决策后续回看只用于纸面跟踪和复盘，不构成自动执行或投资建议。",
            "当前人工决策日志之后的后续样本仍不足，暂无法形成可读的纸面跟踪结果。",
        )

    summary_df = (
        detail_df.groupby(["人工动作", "后验天数"])
        .agg(
            决策样本数=("decision_key", "count"),
            平均后续收益=("后续收益", "mean"),
            正收益比例=("是否正收益", "mean"),
        )
        .reset_index()
    )
    summary_display_df = summary_df.copy()
    summary_display_df["平均后续收益"] = summary_display_df["平均后续收益"].map(
        lambda value: "-" if pd.isna(value) else f"{value:.2%}"
    )
    summary_display_df["正收益比例"] = summary_display_df["正收益比例"].map(
        lambda value: "-" if pd.isna(value) else f"{value:.2%}"
    )

    selected_horizon = (
        10 if 10 in summary_df["后验天数"].tolist() else int(summary_df["后验天数"].iloc[0])
    )
    chart_df = summary_df[summary_df["后验天数"] == selected_horizon].copy()
    chart_df = chart_df.sort_values(
        ["平均后续收益", "人工动作"], ascending=[True, True]
    ).reset_index(drop=True)

    tracked_gap_map = {}
    for horizon in horizons:
        tracked_df = detail_df[
            (detail_df["人工动作"] == "已跟踪") & (detail_df["后验天数"] == horizon)
        ]
        other_df = detail_df[
            (detail_df["人工动作"] != "已跟踪") & (detail_df["后验天数"] == horizon)
        ]
        if tracked_df.empty or other_df.empty:
            tracked_gap_map[horizon] = pd.NA
        else:
            tracked_gap_map[horizon] = (
                tracked_df["后续收益"].mean() - other_df["后续收益"].mean()
            )

    tracked_gap = tracked_gap_map.get(selected_horizon, pd.NA)
    positive_horizon_count = int(
        sum(
            1
            for gap_value in tracked_gap_map.values()
            if not pd.isna(gap_value) and gap_value > 0
        )
    )

    decision_count = len(log_records)
    effective_decision_count = int(detail_df["decision_key"].nunique())
    tracked_count = int(
        pd.Series(
            [
                record.get("decision_key")
                for record in log_records
                if record.get("manual_action") == "已跟踪"
            ],
            dtype="object",
        ).nunique()
    )
    observe_count = int(
        pd.Series(
            [
                record.get("decision_key")
                for record in log_records
                if record.get("manual_action") == "继续观察"
            ],
            dtype="object",
        ).nunique()
    )
    ignored_count = int(
        pd.Series(
            [
                record.get("decision_key")
                for record in log_records
                if record.get("manual_action") == "暂不跟踪"
            ],
            dtype="object",
        ).nunique()
    )

    tracked_share = tracked_count / max(1, decision_count)
    if pd.isna(tracked_gap):
        overall_text = "当前“已跟踪”与其他动作还没有形成稳定可比的后续样本，所以更适合作为早期纸面跟踪记录。"
    elif tracked_gap > 0.02 and positive_horizon_count >= 2:
        overall_text = "当前你的“已跟踪”名字在多个后验窗口里都明显优于未跟踪/继续观察组，说明人工筛选已有一定增量价值。"
    elif tracked_gap > 0:
        overall_text = "当前你的“已跟踪”名字略优于未跟踪/继续观察组，但优势仍偏轻，需要继续积累更多决策样本。"
    elif tracked_gap > -0.01:
        overall_text = "当前你的人工筛选和平台原始候选相比差异不大，说明人工取舍的增量价值还不够明确。"
    else:
        overall_text = "当前你的“已跟踪”名字并没有跑赢未跟踪/继续观察组，说明人工筛选仍需要继续校准。"

    if pd.isna(tracked_gap):
        behavior_text = "当前更适合先持续记录真实人工动作，等已跟踪与未跟踪样本都逐步积累后，再判断自己是偏保守还是偏宽松。"
    elif tracked_gap > 0 and tracked_share < 0.35:
        behavior_text = "当前人工动作更偏谨慎，只把少数名字标成“已跟踪”，而这些名字后续表现略好，说明这种保守筛选暂时有一定支持。"
    elif tracked_gap <= 0 and tracked_share < 0.35:
        behavior_text = "当前人工动作更偏谨慎，但这种保守筛选还没有换来更好后续结果，说明你可能筛得过紧。"
    elif tracked_gap <= 0 and tracked_share > 0.55:
        behavior_text = "当前“已跟踪”覆盖面已经不算窄，但后续表现并未明显更好，说明你当前的人工筛选可能还偏宽。"
    else:
        behavior_text = "当前人工动作在“已跟踪 / 暂不跟踪 / 继续观察”之间仍比较平衡，更适合继续用后续结果来校准自己的筛选节奏。"

    horizon_text = _describe_horizon_pattern(tracked_gap_map)
    summary_text = (
        f"当前已累计 {decision_count} 条人工决策记录，其中 {effective_decision_count} 条已有后续样本；"
        f" 当前主读数为 {selected_horizon} 日，“已跟踪”相对其他动作的平均后续收益差为 "
        f"{'-' if pd.isna(tracked_gap) else f'{tracked_gap:.2%}'}。"
    )

    return {
        "detail_df": detail_df,
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "decision_count": decision_count,
            "effective_decision_count": effective_decision_count,
            "tracked_count": tracked_count,
            "observe_count": observe_count,
            "ignored_count": ignored_count,
            "selected_horizon": selected_horizon,
            "tracked_gap": tracked_gap,
            "positive_horizon_count": positive_horizon_count,
        },
        "interpretation": {
            "overall_text": overall_text,
            "behavior_text": behavior_text,
            "horizon_text": horizon_text,
            "caution_text": "人工决策后续回看只用于纸面跟踪和复盘，不构成自动执行或投资建议。",
        },
        "summary_text": summary_text,
    }


@st.cache_data(show_spinner=False)
def build_human_vs_system_decision_comparison(
    log_records,
    uploaded_df=None,
    horizons=None,
):
    horizons = horizons or POSTERIOR_VALIDATION_HORIZONS

    def _build_empty_result(overall_text, filter_text, beyond_text, caution_text, summary_text):
        selected_horizon = 10 if 10 in horizons else horizons[0]
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "candidate_record_count": 0,
                "tracked_count": 0,
                "candidate_not_tracked_count": 0,
                "non_candidate_tracked_count": 0,
                "selected_horizon": selected_horizon,
                "manual_vs_system_gap": pd.NA,
                "comparison_label": "当前对照证据仍有限",
            },
            "interpretation": {
                "overall_text": overall_text,
                "filter_text": filter_text,
                "beyond_text": beyond_text,
                "horizon_text": "当前还没有足够的人机对照后续结果来比较 5 / 10 / 20 日差异。",
                "caution_text": caution_text,
            },
            "summary_text": summary_text,
        }

    def _build_group_label(candidate_tier, manual_action):
        group_labels = []
        if candidate_tier == "候选池":
            group_labels.append("系统候选池整体")
        if manual_action == "已跟踪":
            group_labels.append("我选择已跟踪")
        if manual_action in ["继续观察", "暂不跟踪"]:
            group_labels.append("我选择未跟踪/继续观察")
        if candidate_tier == "候选池" and manual_action != "已跟踪":
            group_labels.append("系统候选但我未跟踪")
        if candidate_tier != "候选池" and manual_action == "已跟踪":
            group_labels.append("非候选但我仍跟踪")
        return group_labels

    def _get_group_value(source_df, group_name, horizon, column_name):
        matched_df = source_df[
            (source_df["对照分组"] == group_name) & (source_df["后验天数"] == horizon)
        ]
        if matched_df.empty:
            return pd.NA
        return matched_df.iloc[0][column_name]

    def _build_gap(top_value, bottom_value):
        if pd.isna(top_value) or pd.isna(bottom_value):
            return pd.NA
        return top_value - bottom_value

    if not log_records:
        return _build_empty_result(
            "当前还没有可用于人机对照的人工决策日志，因此暂时无法判断人工筛选有没有超越系统原始候选。",
            "开始记录真实人工动作后，这里会帮助判断你当前是偏保守、偏宽松，还是确实有选择性增益。",
            "当前还没有足够的人机对照记录来判断你是否会从非候选名字里补充出更好的线索。",
            "人机决策对照只用于纸面复盘和研究比较，不构成自动执行或投资建议。",
            "当前还没有人工决策日志，暂时无法生成系统候选 vs 人工跟踪对照。",
        )

    detail_df = _build_manual_decision_detail_dataframe(log_records, uploaded_df, horizons)
    if detail_df.empty:
        return _build_empty_result(
            "当前人工决策日志已经存在，但日志对应日期之后还没有足够的后续样本，因此暂时无法形成人机对照读法。",
            "这通常意味着决策日志时间还比较近，或当前可回看的后续交易日仍然不足。",
            "当前还没有足够的人机对照样本来判断非候选但仍跟踪的名字是否带来额外价值。",
            "人机决策对照只用于纸面复盘和研究比较，不构成自动执行或投资建议。",
            "当前人工决策日志之后的后续样本仍不足，暂无法生成可读的人机对照。",
        )

    group_rows = []
    for _, row in detail_df.iterrows():
        group_labels = _build_group_label(row["候选层级"], row["人工动作"])
        for group_label in group_labels:
            group_row = row.to_dict()
            group_row["对照分组"] = group_label
            group_rows.append(group_row)

    grouped_detail_df = pd.DataFrame(group_rows)
    if grouped_detail_df.empty:
        return _build_empty_result(
            "当前人工决策日志里还没有形成可用于人机对照的有效分组。",
            "继续记录系统候选里的真实人工动作后，这里会逐步形成更清楚的人机对照结果。",
            "当前还没有足够的人机对照样本来判断是否存在系统外的补充价值。",
            "人机决策对照只用于纸面复盘和研究比较，不构成自动执行或投资建议。",
            "当前还没有形成有效的人机决策对照样本。",
        )

    summary_df = (
        grouped_detail_df.groupby(["对照分组", "后验天数"])
        .agg(
            样本数=("decision_key", "count"),
            平均后续收益=("后续收益", "mean"),
            正收益比例=("是否正收益", "mean"),
        )
        .reset_index()
    )
    summary_display_df = summary_df.copy()
    summary_display_df["平均后续收益"] = summary_display_df["平均后续收益"].map(
        lambda value: "-" if pd.isna(value) else f"{value:.2%}"
    )
    summary_display_df["正收益比例"] = summary_display_df["正收益比例"].map(
        lambda value: "-" if pd.isna(value) else f"{value:.2%}"
    )

    selected_horizon = (
        10 if 10 in summary_df["后验天数"].tolist() else int(summary_df["后验天数"].iloc[0])
    )
    chart_order = [
        "系统候选池整体",
        "我选择已跟踪",
        "我选择未跟踪/继续观察",
        "系统候选但我未跟踪",
        "非候选但我仍跟踪",
    ]
    chart_df = summary_df[summary_df["后验天数"] == selected_horizon].copy()
    chart_df["对照分组"] = pd.Categorical(chart_df["对照分组"], categories=chart_order, ordered=True)
    chart_df = chart_df.sort_values("对照分组").reset_index(drop=True)

    manual_vs_system_gap_map = {}
    followed_vs_candidate_not_followed_map = {}
    non_candidate_followed_map = {}
    for horizon in horizons:
        followed_avg = _get_group_value(summary_df, "我选择已跟踪", horizon, "平均后续收益")
        system_candidate_avg = _get_group_value(summary_df, "系统候选池整体", horizon, "平均后续收益")
        candidate_not_followed_avg = _get_group_value(summary_df, "系统候选但我未跟踪", horizon, "平均后续收益")
        non_candidate_followed_avg = _get_group_value(summary_df, "非候选但我仍跟踪", horizon, "平均后续收益")

        manual_vs_system_gap_map[horizon] = _build_gap(followed_avg, system_candidate_avg)
        followed_vs_candidate_not_followed_map[horizon] = _build_gap(
            followed_avg,
            candidate_not_followed_avg,
        )
        non_candidate_followed_map[horizon] = _build_gap(
            non_candidate_followed_avg,
            system_candidate_avg,
        )

    manual_vs_system_gap = manual_vs_system_gap_map.get(selected_horizon, pd.NA)
    candidate_record_count = int(
        pd.Series(
            [
                record.get("decision_key")
                for record in log_records
                if record.get("candidate_tier") == "候选池"
            ],
            dtype="object",
        ).nunique()
    )
    tracked_count = int(
        pd.Series(
            [
                record.get("decision_key")
                for record in log_records
                if record.get("manual_action") == "已跟踪"
            ],
            dtype="object",
        ).nunique()
    )
    candidate_not_tracked_count = int(
        pd.Series(
            [
                record.get("decision_key")
                for record in log_records
                if record.get("candidate_tier") == "候选池"
                and record.get("manual_action") != "已跟踪"
            ],
            dtype="object",
        ).nunique()
    )
    non_candidate_tracked_count = int(
        pd.Series(
            [
                record.get("decision_key")
                for record in log_records
                if record.get("candidate_tier") != "候选池"
                and record.get("manual_action") == "已跟踪"
            ],
            dtype="object",
        ).nunique()
    )

    positive_gain_horizon_count = int(
        sum(
            1
            for gap_value in manual_vs_system_gap_map.values()
            if not pd.isna(gap_value) and gap_value > 0
        )
    )
    positive_filter_horizon_count = int(
        sum(
            1
            for gap_value in followed_vs_candidate_not_followed_map.values()
            if not pd.isna(gap_value) and gap_value > 0
        )
    )

    if positive_gain_horizon_count >= 2 and positive_filter_horizon_count >= 1:
        comparison_label = "人工筛选已有增益"
        overall_text = "当前你的“已跟踪”名字不仅整体优于系统候选池平均表现，也优于那些系统给出但你没有继续跟的名字，说明人工筛选已有一定增量价值。"
    elif positive_gain_horizon_count >= 1:
        comparison_label = "人工筛选略有增益"
        overall_text = "当前你的“已跟踪”名字在部分后验窗口里略优于系统候选池整体，但这种增益还不够稳定，更适合理解为初步提示。"
    elif pd.isna(manual_vs_system_gap):
        comparison_label = "当前对照证据仍有限"
        overall_text = "当前“已跟踪”和系统候选池整体还没有形成稳定可比的人机后续结果，所以暂时更适合继续积累日志。"
    elif manual_vs_system_gap > -0.01:
        comparison_label = "人工筛选暂未显示明显增益"
        overall_text = "当前你的人工跟踪结果和系统候选池整体差异不大，说明人工复核暂时更像在跟随系统，而不是明显提升结果。"
    else:
        comparison_label = "可能过度过滤"
        overall_text = "当前你的“已跟踪”名字没有跑赢系统候选池整体，说明人工筛选当前可能过度过滤了系统原始 shortlist。"

    candidate_follow_rate = tracked_count / max(1, candidate_record_count)
    candidate_not_followed_gap = followed_vs_candidate_not_followed_map.get(selected_horizon, pd.NA)
    if pd.isna(candidate_not_followed_gap):
        filter_text = "当前“系统候选但我未跟踪”这一组还没有形成稳定可比样本，所以暂时还看不清你是不是筛掉了后续表现不错的名字。"
    elif candidate_follow_rate < 0.35 and candidate_not_followed_gap <= 0:
        filter_text = "当前你对系统候选的跟踪比例偏低，而且那些你没有跟踪的系统候选后续并不更差，说明人工筛选可能偏保守。"
    elif candidate_follow_rate > 0.7 and manual_vs_system_gap <= 0:
        filter_text = "当前你对系统候选的保留比例已经不低，但后续表现没有明显更好，说明人工筛选当前更像偏宽而不是更精。"
    elif candidate_not_followed_gap > 0:
        filter_text = "当前你留下来的系统候选，后续表现优于那些被你放弃的系统候选，说明人工过滤至少在部分窗口里有一定帮助。"
    else:
        filter_text = "当前你留下来的系统候选，并没有明显优于你放弃的系统候选，人工过滤的净增益仍然有限。"

    non_candidate_gap = non_candidate_followed_map.get(selected_horizon, pd.NA)
    if pd.isna(non_candidate_gap):
        beyond_text = "当前“非候选但我仍跟踪”这一组还没有形成稳定可比样本，暂时还看不清你是否能从系统候选之外补充出额外线索。"
    elif non_candidate_gap > 0:
        beyond_text = "当前你对非候选名字的少量补充关注并没有明显拖后腿，甚至略优于系统候选池平均结果，说明你的人工关注有时能补到系统之外的线索。"
    else:
        beyond_text = "当前非候选但仍跟踪的名字并没有跑赢系统候选池整体，说明系统 shortlist 仍然更适合作为主要起点。"

    comparable_manual_gaps = [
        gap_value for gap_value in manual_vs_system_gap_map.values() if not pd.isna(gap_value)
    ]
    if len(comparable_manual_gaps) < 2:
        horizon_text = "当前可用于人机对照的后验窗口仍偏少，暂时还看不清这种人工筛选增益是不是只存在于短期。"
    elif all(gap_value > 0 for gap_value in comparable_manual_gaps):
        horizon_text = "当前人工筛选在多个后验窗口里都保持了正向差值，说明人工增益不只是单一短期现象。"
    elif comparable_manual_gaps[0] > 0 and any(gap_value <= 0 for gap_value in comparable_manual_gaps[1:]):
        horizon_text = "当前人工筛选更像主要在更短期略有帮助，较长窗口还没有稳定支持同样结论。"
    else:
        horizon_text = "当前人工筛选在不同后验窗口之间仍有分化，说明你的人工增益还不够稳定。"

    summary_text = (
        f"当前已累计 {candidate_record_count} 条系统候选相关人工决策记录；"
        f" 主读数为 {selected_horizon} 日，你的“已跟踪”相对系统候选池整体的平均后续收益差为 "
        f"{'-' if pd.isna(manual_vs_system_gap) else f'{manual_vs_system_gap:.2%}'}。"
    )

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "candidate_record_count": candidate_record_count,
            "tracked_count": tracked_count,
            "candidate_not_tracked_count": candidate_not_tracked_count,
            "non_candidate_tracked_count": non_candidate_tracked_count,
            "selected_horizon": selected_horizon,
            "manual_vs_system_gap": manual_vs_system_gap,
            "comparison_label": comparison_label,
        },
        "interpretation": {
            "overall_text": overall_text,
            "filter_text": filter_text,
            "beyond_text": beyond_text,
            "horizon_text": horizon_text,
            "caution_text": "人机决策对照只用于纸面复盘和研究比较，不构成自动执行或投资建议。",
        },
        "summary_text": summary_text,
    }


@st.cache_data(show_spinner=False)
def build_manual_decision_habit_review(
    log_records,
    uploaded_df=None,
    horizons=None,
):
    horizons = horizons or POSTERIOR_VALIDATION_HORIZONS
    habit_group_order = [
        "系统候选且我已跟踪",
        "系统候选但我未跟踪",
        "可人工复核但我未跟踪",
        "系统低优先级但我仍关注",
        "需谨慎复核但我积极跟踪",
        "暂缓但我仍持续观察",
    ]
    selected_horizon_default = 10 if 10 in horizons else horizons[0]

    def _build_empty_result(overall_text, behavior_text, context_text, horizon_text, caution_text, summary_text):
        return {
            "detail_df": pd.DataFrame(),
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "context_df": pd.DataFrame(),
            "context_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "effective_decision_count": 0,
                "selected_horizon": selected_horizon_default,
                "habit_label": "样本有限",
                "candidate_keep_vs_skip_gap": pd.NA,
                "low_priority_override_gap": pd.NA,
                "review_ready_missed_gap": pd.NA,
                "context_count": 0,
            },
            "interpretation": {
                "overall_text": overall_text,
                "behavior_text": behavior_text,
                "context_text": context_text,
                "horizon_text": horizon_text,
                "caution_text": caution_text,
            },
            "summary_text": summary_text,
        }

    def _build_group_labels(row_dict):
        group_labels = []
        candidate_tier = str(row_dict.get("候选层级", "当前无") or "当前无")
        review_status = str(row_dict.get("人工复核门", "当前无") or "当前无")
        manual_action = str(row_dict.get("人工动作", "继续观察") or "继续观察")

        if candidate_tier == "候选池" and manual_action == "已跟踪":
            group_labels.append("系统候选且我已跟踪")
        if candidate_tier == "候选池" and manual_action != "已跟踪":
            group_labels.append("系统候选但我未跟踪")
        if review_status == "可人工复核" and manual_action != "已跟踪":
            group_labels.append("可人工复核但我未跟踪")
        if candidate_tier != "候选池" and manual_action == "已跟踪":
            group_labels.append("系统低优先级但我仍关注")
        if review_status == "需谨慎复核" and manual_action == "已跟踪":
            group_labels.append("需谨慎复核但我积极跟踪")
        if review_status == "当前暂缓" and manual_action in ["已跟踪", "继续观察"]:
            group_labels.append("暂缓但我仍持续观察")
        return group_labels

    def _get_group_value(source_df, group_name, horizon, column_name):
        matched_df = source_df[
            (source_df["习惯分组"] == group_name) & (source_df["后验天数"] == horizon)
        ]
        if matched_df.empty:
            return pd.NA
        return matched_df.iloc[0][column_name]

    def _build_gap(top_value, bottom_value):
        if pd.isna(top_value) or pd.isna(bottom_value):
            return pd.NA
        return top_value - bottom_value

    def _format_pct_or_dash(value):
        return "-" if pd.isna(value) else f"{value:.2%}"

    def _classify_habit_group(group_name, sample_count, selected_return, reference_gap, comparable_horizon_count):
        if sample_count < 3:
            return "样本有限"
        if group_name == "系统候选且我已跟踪":
            if not pd.isna(reference_gap) and reference_gap > 0.015:
                return "保留较有支持"
            if not pd.isna(reference_gap) and reference_gap <= 0:
                return "保留增益不明"
            return "可继续观察"
        if group_name in ["系统候选但我未跟踪", "可人工复核但我未跟踪"]:
            if not pd.isna(reference_gap) and reference_gap > 0.015:
                return "可能偏保守"
            if not pd.isna(reference_gap) and reference_gap > 0:
                return "保守迹象"
            return "暂未显示明显问题"
        if group_name in ["系统低优先级但我仍关注", "需谨慎复核但我积极跟踪", "暂缓但我仍持续观察"]:
            if not pd.isna(reference_gap) and reference_gap < -0.015:
                return "可能偏宽松"
            if not pd.isna(reference_gap) and reference_gap < 0:
                return "宽松迹象"
            if comparable_horizon_count >= 2 and not pd.isna(selected_return) and selected_return > 0:
                return "override 暂有支持"
            return "暂未显示明显问题"
        return "当前无"

    if not log_records:
        return _build_empty_result(
            "当前还没有人工决策日志，因此暂时无法识别你的人工判断习惯。",
            "开始持续记录系统候选里的真实人工动作后，这里会帮助判断自己是偏保守、偏宽松，还是在特定情境下确有增益。",
            "当前还没有足够的主场景 / 规则情境样本来判断你的人工 override 是否在某些环境下更有效。",
            "当前还没有足够的人工决策后续结果来比较 5 / 10 / 20 日窗口差异。",
            "人工决策习惯复盘只用于研究支持与自我校准，不构成自动执行或投资建议。",
            "当前还没有人工决策日志，暂时无法生成决策习惯复盘。",
        )

    detail_df = _build_manual_decision_detail_dataframe(log_records, uploaded_df, horizons)
    if detail_df.empty:
        return _build_empty_result(
            "当前人工决策日志已经存在，但日志对应日期之后还没有足够的后续样本，因此暂时无法形成决策习惯读法。",
            "这通常意味着当前日志时间还比较近，或者后续交易日仍不足以支撑后验比较。",
            "当前还没有足够的主场景 / 规则情境样本来判断人工 override 是否在某些环境里更有效。",
            "当前还没有足够的人工决策后续结果来比较 5 / 10 / 20 日窗口差异。",
            "人工决策习惯复盘只用于研究支持与自我校准，不构成自动执行或投资建议。",
            "当前人工决策日志之后的后续样本仍不足，暂无法形成可读的决策习惯复盘。",
        )

    grouped_rows = []
    for _, row in detail_df.iterrows():
        row_dict = row.to_dict()
        for group_label in _build_group_labels(row_dict):
            grouped_row = dict(row_dict)
            grouped_row["习惯分组"] = group_label
            grouped_rows.append(grouped_row)

    grouped_detail_df = pd.DataFrame(grouped_rows)
    if grouped_detail_df.empty:
        return _build_empty_result(
            "当前人工决策日志里还没有形成足够清晰的人工习惯分组。",
            "继续积累“系统候选但未跟踪”“低优先级但仍关注”等真实人工动作后，这里会逐步显示你的决策倾向。",
            "当前还没有足够的主场景 / 规则情境样本来判断人工 override 是否在某些环境里更有效。",
            "当前还没有足够的人工决策后续结果来比较 5 / 10 / 20 日窗口差异。",
            "人工决策习惯复盘只用于研究支持与自我校准，不构成自动执行或投资建议。",
            "当前还没有形成有效的人工习惯分组，暂无法生成习惯复盘。",
        )

    summary_long_df = (
        grouped_detail_df.groupby(["习惯分组", "后验天数"])
        .agg(
            决策样本数=("decision_key", "nunique"),
            股票数=("股票代码", "nunique"),
            平均后续收益=("后续收益", "mean"),
            正收益比例=("是否正收益", "mean"),
        )
        .reset_index()
    )
    available_horizons = summary_long_df["后验天数"].tolist()
    selected_horizon = (
        10 if 10 in available_horizons else int(summary_long_df["后验天数"].iloc[0])
    )

    reference_group_map = {
        "系统候选且我已跟踪": "系统候选但我未跟踪",
        "系统候选但我未跟踪": "系统候选且我已跟踪",
        "可人工复核但我未跟踪": "系统候选且我已跟踪",
        "系统低优先级但我仍关注": "系统候选且我已跟踪",
        "需谨慎复核但我积极跟踪": "系统候选且我已跟踪",
        "暂缓但我仍持续观察": "系统候选且我已跟踪",
    }
    summary_rows = []
    for group_name in habit_group_order:
        group_horizon_df = summary_long_df[summary_long_df["习惯分组"] == group_name].copy()
        if group_horizon_df.empty:
            continue

        selected_return = _get_group_value(
            summary_long_df, group_name, selected_horizon, "平均后续收益"
        )
        selected_sample = _get_group_value(
            summary_long_df, group_name, selected_horizon, "决策样本数"
        )
        reference_group = reference_group_map.get(group_name, "")
        reference_value = _get_group_value(
            summary_long_df, reference_group, selected_horizon, "平均后续收益"
        )
        selected_gap = _build_gap(selected_return, reference_value)
        comparable_horizon_count = int(group_horizon_df["平均后续收益"].notna().sum())
        summary_rows.append(
            {
                "习惯分组": group_name,
                "参考组": reference_group or "当前无",
                "当前习惯读法": _classify_habit_group(
                    group_name,
                    int(selected_sample) if not pd.isna(selected_sample) else 0,
                    selected_return,
                    selected_gap,
                    comparable_horizon_count,
                ),
                "主窗口样本数": 0 if pd.isna(selected_sample) else int(selected_sample),
                "5日平均后续收益": _get_group_value(summary_long_df, group_name, 5, "平均后续收益"),
                "10日平均后续收益": _get_group_value(summary_long_df, group_name, 10, "平均后续收益"),
                "20日平均后续收益": _get_group_value(summary_long_df, group_name, 20, "平均后续收益"),
                "5日正收益率": _get_group_value(summary_long_df, group_name, 5, "正收益比例"),
                "10日正收益率": _get_group_value(summary_long_df, group_name, 10, "正收益比例"),
                "20日正收益率": _get_group_value(summary_long_df, group_name, 20, "正收益比例"),
                f"{selected_horizon}日相对参考组差值": selected_gap,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        return _build_empty_result(
            "当前还没有形成可读的人工习惯分组摘要。",
            "继续积累真实人工动作后，这里会逐步显示你的保守 / 宽松倾向。",
            "当前还没有足够的主场景 / 规则情境样本来判断人工 override 是否在哪些环境里更有效。",
            "当前还没有足够的人工决策后续结果来比较 5 / 10 / 20 日窗口差异。",
            "人工决策习惯复盘只用于研究支持与自我校准，不构成自动执行或投资建议。",
            "当前还没有形成可读的人工习惯分组摘要。",
        )

    summary_display_df = summary_df.copy()
    for column_name in [
        "5日平均后续收益",
        "10日平均后续收益",
        "20日平均后续收益",
        "5日正收益率",
        "10日正收益率",
        "20日正收益率",
        f"{selected_horizon}日相对参考组差值",
    ]:
        summary_display_df[column_name] = summary_display_df[column_name].map(
            _format_pct_or_dash
        )

    chart_df = summary_df[
        ["习惯分组", "当前习惯读法", f"{selected_horizon}日相对参考组差值"]
    ].copy()
    chart_df = chart_df.rename(
        columns={f"{selected_horizon}日相对参考组差值": "相对参考组差值"}
    )
    chart_df = chart_df[chart_df["相对参考组差值"].notna()].copy()
    chart_df = chart_df.sort_values("相对参考组差值", ascending=True).reset_index(drop=True)

    override_group_set = {
        "系统候选但我未跟踪",
        "可人工复核但我未跟踪",
        "系统低优先级但我仍关注",
        "需谨慎复核但我积极跟踪",
        "暂缓但我仍持续观察",
    }
    context_source_df = grouped_detail_df[
        (grouped_detail_df["习惯分组"].isin(override_group_set))
        & (grouped_detail_df["后验天数"] == selected_horizon)
    ].copy()
    if context_source_df.empty:
        context_df = pd.DataFrame()
        context_display_df = pd.DataFrame()
    else:
        context_source_df["主场景"] = context_source_df["主场景"].replace("", "当前无")
        context_source_df["规则预设"] = context_source_df["规则预设"].replace("", "当前无")
        context_source_df["偏保守动作"] = context_source_df["习惯分组"].isin(
            ["系统候选但我未跟踪", "可人工复核但我未跟踪"]
        ).astype(int)
        context_source_df["偏宽松动作"] = context_source_df["习惯分组"].isin(
            ["系统低优先级但我仍关注", "需谨慎复核但我积极跟踪", "暂缓但我仍持续观察"]
        ).astype(int)
        context_df = (
            context_source_df.groupby(["主场景", "规则预设"])
            .agg(
                样本数=("decision_key", "nunique"),
                偏保守动作数=("偏保守动作", "sum"),
                偏宽松动作数=("偏宽松动作", "sum"),
                平均后续收益=("后续收益", "mean"),
                正收益比例=("是否正收益", "mean"),
            )
            .reset_index()
            .sort_values(["样本数", "平均后续收益"], ascending=[False, False])
            .head(8)
            .reset_index(drop=True)
        )
        context_df["情境读法"] = context_df.apply(
            lambda row: (
                "该情境下偏保守可能错过后续机会"
                if row["偏保守动作数"] > row["偏宽松动作数"]
                and not pd.isna(row["平均后续收益"])
                and row["平均后续收益"] > 0.02
                else "该情境下偏宽松更像在保留弱名"
                if row["偏宽松动作数"] > row["偏保守动作数"]
                and not pd.isna(row["平均后续收益"])
                and row["平均后续收益"] <= 0
                else "该情境下人工 override 暂有支持"
                if not pd.isna(row["平均后续收益"]) and row["平均后续收益"] > 0
                else "该情境下习惯仍混合"
            ),
            axis=1,
        )
        context_display_df = context_df.copy()
        for column_name in ["平均后续收益", "正收益比例"]:
            context_display_df[column_name] = context_display_df[column_name].map(
                _format_pct_or_dash
            )

    candidate_keep_vs_skip_gap = _build_gap(
        _get_group_value(summary_long_df, "系统候选且我已跟踪", selected_horizon, "平均后续收益"),
        _get_group_value(summary_long_df, "系统候选但我未跟踪", selected_horizon, "平均后续收益"),
    )
    low_priority_override_gap = _build_gap(
        _get_group_value(summary_long_df, "系统低优先级但我仍关注", selected_horizon, "平均后续收益"),
        _get_group_value(summary_long_df, "系统候选且我已跟踪", selected_horizon, "平均后续收益"),
    )
    review_ready_missed_gap = _build_gap(
        _get_group_value(summary_long_df, "可人工复核但我未跟踪", selected_horizon, "平均后续收益"),
        _get_group_value(summary_long_df, "系统候选且我已跟踪", selected_horizon, "平均后续收益"),
    )
    cautious_override_gap = _build_gap(
        _get_group_value(summary_long_df, "需谨慎复核但我积极跟踪", selected_horizon, "平均后续收益"),
        _get_group_value(summary_long_df, "系统候选且我已跟踪", selected_horizon, "平均后续收益"),
    )
    defer_override_gap = _build_gap(
        _get_group_value(summary_long_df, "暂缓但我仍持续观察", selected_horizon, "平均后续收益"),
        _get_group_value(summary_long_df, "系统候选且我已跟踪", selected_horizon, "平均后续收益"),
    )

    effective_decision_count = int(detail_df["decision_key"].nunique())
    conservative_signal = (
        (not pd.isna(candidate_keep_vs_skip_gap) and candidate_keep_vs_skip_gap < 0)
        or (not pd.isna(review_ready_missed_gap) and review_ready_missed_gap > 0.015)
    )
    loose_signal = any(
        [
            not pd.isna(low_priority_override_gap) and low_priority_override_gap < -0.015,
            not pd.isna(cautious_override_gap) and cautious_override_gap < -0.015,
            not pd.isna(defer_override_gap) and defer_override_gap < -0.015,
        ]
    )

    if effective_decision_count < 8:
        habit_label = "样本有限"
    elif (
        not pd.isna(candidate_keep_vs_skip_gap)
        and candidate_keep_vs_skip_gap > 0.015
        and not loose_signal
    ):
        habit_label = "人工取舍略有增益"
    elif conservative_signal and not loose_signal:
        habit_label = "当前可能偏保守"
    elif loose_signal and not conservative_signal:
        habit_label = "当前可能偏宽松"
    else:
        habit_label = "当前习惯仍混合"

    if habit_label == "人工取舍略有增益":
        overall_text = "当前你的人工取舍在系统候选内部已显示出一定增益：保留下来的名字整体优于被放弃的系统候选，而且低优先级 override 没有明显拖后腿。"
    elif habit_label == "当前可能偏保守":
        overall_text = "当前你的人工决策更像偏保守：部分系统候选、甚至可人工复核名字在被你放弃后并没有更差，说明你可能筛掉了一些后续仍有表现的名字。"
    elif habit_label == "当前可能偏宽松":
        overall_text = "当前你的人工决策更像偏宽松：对低优先级、需谨慎复核或暂缓名字的额外跟踪还没有换来更好后续结果。"
    elif habit_label == "当前习惯仍混合":
        overall_text = "当前你的人工习惯同时带有保守和宽松两种特征：部分取舍有帮助，但也存在 override 没有形成增益的情形。"
    else:
        overall_text = "当前人工决策样本仍偏少，习惯复盘更适合作为早期校准提示。"

    if not pd.isna(candidate_keep_vs_skip_gap) and candidate_keep_vs_skip_gap > 0.015:
        behavior_text = "当前在系统候选内部，你保留下来的名字整体优于你放弃的系统候选，说明人工过滤至少在 shortlist 内有一定帮助。"
    elif not pd.isna(review_ready_missed_gap) and review_ready_missed_gap > 0.015:
        behavior_text = "当前“可人工复核但我未跟踪”这一组后续表现并不弱，说明你在高一致性名字上可能仍偏谨慎。"
    elif loose_signal:
        behavior_text = "当前低优先级 override 的结果偏弱，说明你可能在低证据、谨慎复核或暂缓名字上投入了过多注意力。"
    else:
        behavior_text = "当前人工过滤与系统候选相比还没有形成特别清晰的单边偏差，更适合继续积累记录后再校准。"

    if context_df.empty:
        context_text = "当前主场景 / 规则情境样本仍偏少，暂时还看不清你在特定市场环境下是否更容易偏保守或偏宽松。"
    else:
        strongest_context_row = context_df.iloc[0]
        context_text = (
            f"当前最值得优先观察的情境是“{strongest_context_row['主场景']} / {strongest_context_row['规则预设']}”，"
            f" 该情境下已累计 {int(strongest_context_row['样本数'])} 条 override 记录，读法为“{strongest_context_row['情境读法']}”。"
        )

    comparable_window_gaps = [
        _build_gap(
            _get_group_value(summary_long_df, "系统候选且我已跟踪", horizon, "平均后续收益"),
            _get_group_value(summary_long_df, "系统候选但我未跟踪", horizon, "平均后续收益"),
        )
        for horizon in horizons
    ]
    comparable_window_gaps = [
        gap_value for gap_value in comparable_window_gaps if not pd.isna(gap_value)
    ]
    if len(comparable_window_gaps) < 2:
        horizon_text = "当前可用于人工习惯比较的后验窗口仍偏少，暂时还看不清你的人工取舍是只在短期有效，还是更长窗口也成立。"
    elif all(gap_value > 0 for gap_value in comparable_window_gaps):
        horizon_text = "当前在多个后验窗口里，你保留下来的系统候选都优于被你放弃的系统候选，说明人工过滤不只在单一短期窗口里生效。"
    elif comparable_window_gaps[0] > 0 and any(
        gap_value <= 0 for gap_value in comparable_window_gaps[1:]
    ):
        horizon_text = "当前人工过滤更像主要在较短窗口略有帮助，较长窗口还没有稳定支持同样结论。"
    else:
        horizon_text = "当前人工过滤在不同后验窗口之间仍有分化，说明你的习惯还没有形成稳定可复制的节奏。"

    summary_text = (
        f"当前已累计 {effective_decision_count} 条有后续样本的人工决策记录；"
        f" 主读数为 {selected_horizon} 日，系统候选保留 vs 放弃的平均后续收益差为 "
        f"{_format_pct_or_dash(candidate_keep_vs_skip_gap)}，当前习惯读数为“{habit_label}”。"
    )

    return {
        "detail_df": grouped_detail_df,
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "context_df": context_df,
        "context_display_df": context_display_df,
        "chart_df": chart_df,
        "metrics": {
            "effective_decision_count": effective_decision_count,
            "selected_horizon": selected_horizon,
            "habit_label": habit_label,
            "candidate_keep_vs_skip_gap": candidate_keep_vs_skip_gap,
            "low_priority_override_gap": low_priority_override_gap,
            "review_ready_missed_gap": review_ready_missed_gap,
            "context_count": int(len(context_df)),
        },
        "interpretation": {
            "overall_text": overall_text,
            "behavior_text": behavior_text,
            "context_text": context_text,
            "horizon_text": horizon_text,
            "caution_text": "人工决策习惯复盘只用于研究支持与自我校准，不构成自动执行或投资建议。",
        },
        "summary_text": summary_text,
    }


def _normalize_manual_decision_review_config(review_config):
    return build_manual_decision_review_request(review_config)


def run_manual_decision_review(review_config):
    config = _normalize_manual_decision_review_config(review_config)
    log_prepared = build_manual_decision_log_history_summary(config["log_records"])
    followup_prepared = build_manual_decision_followup(
        config["log_records"],
        config["uploaded_df"],
        config["horizons"],
    )
    habit_review_prepared = build_manual_decision_habit_review(
        config["log_records"],
        config["uploaded_df"],
        config["horizons"],
    )
    human_vs_system_prepared = build_human_vs_system_decision_comparison(
        config["log_records"],
        config["uploaded_df"],
        config["horizons"],
    )

    return create_pipeline_result_contract(
        status="ok" if config["log_records"] else "empty",
        error_message="" if config["log_records"] else "当前人工决策日志仍为空。",
        config=config,
        summary={
            "decision_count": int(
                log_prepared.get("metrics", {}).get("decision_count", 0)
            ),
            "tracked_count": int(
                log_prepared.get("metrics", {}).get("tracked_count", 0)
            ),
            "effective_decision_count": int(
                followup_prepared.get("metrics", {}).get(
                    "effective_decision_count", 0
                )
            ),
            "habit_label": habit_review_prepared.get("metrics", {}).get(
                "habit_label",
                "当前习惯读数仍有限。",
            ),
            "comparison_label": human_vs_system_prepared.get("metrics", {}).get(
                "comparison_label",
                "当前人机对照结果仍有限。",
            ),
        },
        tables={
            "log_summary_df": log_prepared.get("summary_df", pd.DataFrame()),
            "log_display_df": log_prepared.get("summary_display_df", pd.DataFrame()),
            "followup_summary_df": followup_prepared.get("summary_df", pd.DataFrame()),
            "followup_display_df": followup_prepared.get(
                "summary_display_df", pd.DataFrame()
            ),
            "habit_review_summary_df": habit_review_prepared.get(
                "summary_df", pd.DataFrame()
            ),
            "habit_review_display_df": habit_review_prepared.get(
                "summary_display_df", pd.DataFrame()
            ),
            "habit_review_context_df": habit_review_prepared.get(
                "context_df", pd.DataFrame()
            ),
            "habit_review_context_display_df": habit_review_prepared.get(
                "context_display_df", pd.DataFrame()
            ),
            "human_vs_system_summary_df": human_vs_system_prepared.get(
                "summary_df", pd.DataFrame()
            ),
            "human_vs_system_display_df": human_vs_system_prepared.get(
                "summary_display_df", pd.DataFrame()
            ),
        },
        chart_data={
            "followup_chart_df": followup_prepared.get("chart_df", pd.DataFrame()),
            "habit_review_chart_df": habit_review_prepared.get(
                "chart_df", pd.DataFrame()
            ),
            "human_vs_system_chart_df": human_vs_system_prepared.get(
                "chart_df", pd.DataFrame()
            ),
        },
        interpretation={
            "log": log_prepared.get("interpretation", {}),
            "followup": followup_prepared.get("interpretation", {}),
            "habit_review": habit_review_prepared.get("interpretation", {}),
            "human_vs_system": human_vs_system_prepared.get("interpretation", {}),
        },
        log_prepared=log_prepared,
        followup_prepared=followup_prepared,
        habit_review_prepared=habit_review_prepared,
        human_vs_system_prepared=human_vs_system_prepared,
    )


@st.cache_data(show_spinner=False)
def build_candidate_rule_calibration(
    summary_df,
    ranking_full_df,
    data_source,
    uploaded_df,
    start_date,
    end_date,
    current_rule_config=None,
):
    if summary_df.empty or ranking_full_df.empty:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "rule_count": 0,
                "comparable_rule_count": 0,
                "leading_rule": None,
                "leading_value": pd.NA,
                "chart_metric_label": "10日候选池平均后续收益",
            },
            "interpretation": {
                "overall_text": "当前横截面结果不足，暂时还不能做候选池规则校准。",
                "strictness_text": "当候选池和后验验证都形成有效结果后，这里会比较不同透明规则变体的后验差异。",
                "caution_text": "规则校准只用于研究比较，不是自动优化器，也不构成投资建议。",
            },
        }

    total_count = len(ranking_full_df)
    rule_settings = build_candidate_rule_settings(total_count, current_rule_config)

    calibration_rows = []

    for setting in rule_settings:
        rule_name = setting["规则设定"]
        rule_config = setting["规则配置"]
        variant_review = _build_candidate_rule_variant_posterior_row(
            rule_name,
            rule_config,
            summary_df,
            ranking_full_df,
            data_source,
            uploaded_df,
            start_date,
            end_date,
        )
        calibration_rows.append(variant_review["row"])

    summary_df = pd.DataFrame(calibration_rows)
    if summary_df.empty:
        return {
            "summary_df": summary_df,
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "rule_count": 0,
                "comparable_rule_count": 0,
                "leading_rule": None,
                "leading_value": pd.NA,
                "chart_metric_label": "10日候选池平均后续收益",
            },
            "interpretation": {
                "overall_text": "当前候选池规则还没有形成可比的后验校准结果。",
                "strictness_text": "当规则比较形成有效后验样本后，这里会比较不同透明规则变体的差异。",
                "caution_text": "规则校准只用于研究比较，不是自动优化器，也不构成投资建议。",
            },
        }

    candidate_gap_valid_df = summary_df[summary_df["10日候选 vs 暂缓差值"].notna()].copy()
    candidate_avg_valid_df = summary_df[summary_df["10日候选池平均后续收益"].notna()].copy()

    if not candidate_gap_valid_df.empty:
        leading_df = candidate_gap_valid_df.sort_values(
            ["10日候选 vs 暂缓差值", "10日候选池平均后续收益", "候选池股票数"],
            ascending=[False, False, True],
        ).copy()
        chart_metric_label = "10日候选 vs 暂缓差值"
        chart_metric_key = "10日候选 vs 暂缓差值"
    else:
        leading_df = candidate_avg_valid_df.sort_values(
            ["10日候选池平均后续收益", "候选池股票数"],
            ascending=[False, True],
        ).copy() if not candidate_avg_valid_df.empty else summary_df.copy()
        chart_metric_label = "10日候选池平均后续收益"
        chart_metric_key = "10日候选池平均后续收益"

    leading_rule = leading_df.iloc[0]["规则设定"] if not leading_df.empty else None
    leading_value = leading_df.iloc[0][chart_metric_key] if not leading_df.empty else pd.NA

    chart_df = summary_df[summary_df[chart_metric_key].notna()].copy()
    chart_df["图指标"] = chart_df[chart_metric_key]
    chart_df["图指标标签"] = chart_df["图指标"].map(lambda value: f"{value:.2%}")
    chart_df = chart_df.sort_values("图指标", ascending=True).reset_index(drop=True)

    summary_display_df = summary_df.copy()
    percent_columns = [
        "5日候选池平均后续收益",
        "10日候选池平均后续收益",
        "20日候选池平均后续收益",
        "10日候选池正收益率",
        "10日候选 vs 观察差值",
        "10日候选 vs 暂缓差值",
        "10日人工复核 vs 暂缓差值",
    ]
    for column in percent_columns:
        summary_display_df[column] = summary_display_df[column].map(
            lambda value: "-" if pd.isna(value) else f"{value:.2%}"
        )

    baseline_row = summary_df[summary_df["规则设定"] == DEFAULT_CANDIDATE_RULE_PRESET]
    baseline_gap = (
        baseline_row["10日候选 vs 暂缓差值"].iloc[0]
        if not baseline_row.empty
        else pd.NA
    )
    baseline_count = (
        baseline_row["候选池股票数"].iloc[0]
        if not baseline_row.empty
        else pd.NA
    )
    leading_rule_row = (
        summary_df[summary_df["规则设定"] == leading_rule].iloc[0]
        if leading_rule is not None
        and not summary_df[summary_df["规则设定"] == leading_rule].empty
        else None
    )

    if leading_rule is None:
        overall_text = "当前不同规则设定还没有形成稳定可比的后验结果。"
    elif chart_metric_key == "10日候选 vs 暂缓差值":
        overall_text = (
            f"当前在 10 日后验窗口下，{leading_rule} 的候选层相对暂缓层后验差值更高"
            f"（{leading_value:.2%}），当前更像是后验分层相对更清楚的设定。"
        )
    else:
        overall_text = (
            f"当前只有 {leading_rule} 在 10 日候选池平均后续收益上相对更高"
            f"（{leading_value:.2%}），但不同规则之间还没有形成完整的高低层后验差值比较。"
        )

    if leading_rule_row is not None and not pd.isna(leading_value):
        leading_group = leading_rule_row.get("规则分组", "当前无")
        leading_holding = leading_rule_row.get("持有/退出风格", "当前无")
        if not pd.isna(baseline_gap):
            gap_diff = leading_value - baseline_gap
            if gap_diff > 0.01:
                strictness_text = (
                    f"当前 {leading_rule} 相比 {DEFAULT_CANDIDATE_RULE_PRESET} 的后验分层更清楚"
                    f"（差值提升约 {gap_diff:.2%}），更像是“{leading_group} / {leading_holding}”在这次样本下更合适。"
                )
            elif gap_diff < -0.01:
                strictness_text = (
                    f"当前 {leading_rule} 虽然看起来领先，但相对 {DEFAULT_CANDIDATE_RULE_PRESET} 的优势并不稳固，"
                    " 说明规则变体的提升仍偏样本依赖。"
                )
            else:
                strictness_text = (
                    f"当前 {leading_rule} 与 {DEFAULT_CANDIDATE_RULE_PRESET} 的后验差异接近，"
                    " 说明不同规则变体之间暂时没有拉开稳定优势。"
                )
        else:
            strictness_text = (
                f"当前 {leading_rule} 代表的“{leading_group} / {leading_holding}”读数相对更高，"
                " 但基线规则还没有形成完整可比后验差值。"
            )
    else:
        strictness_text = "当前很多规则变体还没有形成稳定可比的后验差值，说明样本或层级结构仍然有限。"

    caution_text = (
        "这里的规则校准只是把候选分层、人工复核门、风险闸门和持有风格这些透明规则变体拿来做后验比较，"
        " 用来检查哪些设定在当前样本下更有后验区分度；它不是黑盒优化器，也不构成投资建议。"
    )

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "rule_count": int(len(summary_df)),
            "comparable_rule_count": int(summary_df["10日候选池平均后续收益"].notna().sum()),
            "leading_rule": leading_rule,
            "leading_value": leading_value,
            "chart_metric_label": chart_metric_label,
        },
        "interpretation": {
            "overall_text": overall_text,
            "strictness_text": strictness_text,
            "caution_text": caution_text,
        },
    }


@st.cache_data(show_spinner=False)
def build_candidate_rule_robustness(
    data_source,
    uploaded_df,
    ticker_list,
    start_date,
    end_date,
    primary_model_name,
    primary_strategy_mode,
    primary_strategy_label,
    trade_cost_rate,
    slippage_rate,
    robustness_window_count,
    validation_mode,
    feature_columns,
    selected_ranking_metric,
    ranking_sort_ascending,
    current_rule_config=None,
):
    if not ticker_list:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "rule_count": 0,
                "evaluation_window_count": 0,
                "leading_rule": None,
                "leading_value": pd.NA,
                "chart_metric_label": "候选 vs 暂缓平均后验差值",
            },
            "interpretation": {
                "overall_text": "当前还没有可用于规则稳健性验证的股票池。",
                "strictness_text": "当多股票与后验结果形成后，这里会比较不同透明规则变体在多个窗口里的稳定性。",
                "caution_text": "规则稳健性验证只用于研究比较，不构成投资建议。",
            },
        }

    def _get_summary_value(source_df, system_label, tier_name, horizon, column_name):
        return _safe_get_posterior_summary_value(
            source_df,
            system_label,
            tier_name,
            horizon,
            column_name,
        )

    def _build_gap(top_value, bottom_value):
        if pd.isna(top_value) or pd.isna(bottom_value):
            return pd.NA
        return top_value - bottom_value

    def _build_recent_end_dates(start_dt, end_dt):
        start_timestamp = pd.to_datetime(start_dt)
        end_timestamp = pd.to_datetime(end_dt)
        min_end_timestamp = start_timestamp + pd.offsets.BDay(40)
        candidate_dates = []
        for offset in [0, 20, 40]:
            window_end = end_timestamp - pd.offsets.BDay(offset)
            if window_end <= min_end_timestamp:
                continue
            candidate_dates.append(window_end.normalize())
        unique_dates = []
        seen_dates = set()
        for window_end in candidate_dates:
            if window_end not in seen_dates:
                unique_dates.append(window_end)
                seen_dates.add(window_end)
        return unique_dates

    def _build_robustness_label(valid_window_count, avg_gap, positive_gap_count, avg_candidate_return):
        if valid_window_count == 0:
            if not pd.isna(avg_candidate_return):
                return "仅候选收益可读"
            return "样本不足"
        positive_ratio = positive_gap_count / valid_window_count if valid_window_count > 0 else 0
        if not pd.isna(avg_gap):
            if avg_gap > 0.02 and positive_ratio >= 0.67 and valid_window_count >= 2:
                return "稳健性较好"
            if avg_gap > 0 and positive_ratio >= 0.5:
                return "稳健性一般"
            if avg_gap > -0.01:
                return "稳健性有限"
            return "稳健性偏弱"
        if not pd.isna(avg_candidate_return) and avg_candidate_return > 0:
            return "候选后验略正向"
        return "稳健性偏弱"

    evaluation_end_dates = _build_recent_end_dates(start_date, end_date)
    if not evaluation_end_dates:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "rule_count": 0,
                "evaluation_window_count": 0,
                "leading_rule": None,
                "leading_value": pd.NA,
                "chart_metric_label": "候选 vs 暂缓平均后验差值",
            },
            "interpretation": {
                "overall_text": "当前样本区间过短，暂时还不能展开跨窗口规则稳健性验证。",
                "strictness_text": "当样本区间更长时，这里会比较不同透明规则变体在多个窗口里的表现。",
                "caution_text": "规则稳健性验证只用于研究比较，不构成投资建议。",
            },
        }

    total_count = min(len(ticker_list), MAX_CROSS_SECTIONAL_TICKERS)
    rule_settings = build_candidate_rule_settings(total_count, current_rule_config)

    empty_history_df = pd.DataFrame()
    empty_change_df = pd.DataFrame()
    robustness_rows = []

    for setting in rule_settings:
        rule_name = setting["规则设定"]
        rule_config = setting["规则配置"]
        candidate_counts = []
        candidate_return_values = []
        candidate_hit_values = []
        candidate_gap_values = []
        review_gap_values = []
        valid_gap_window_count = 0
        positive_gap_count = 0
        comparable_tickers = set()

        for evaluation_end in evaluation_end_dates:
            evaluation_summary_df, _ = build_cross_sectional_summary(
                data_source,
                uploaded_df,
                ticker_list,
                start_date,
                evaluation_end.date(),
                primary_model_name,
                primary_strategy_mode,
                primary_strategy_label,
                trade_cost_rate,
                slippage_rate,
                robustness_window_count,
                validation_mode,
                feature_columns,
            )
            if evaluation_summary_df.empty:
                continue

            evaluation_ranking_prepared = prepare_batch_ranking_data(
                evaluation_summary_df,
                selected_ranking_metric,
                "全部",
                ranking_sort_ascending,
            )
            evaluation_ranking_full_df = evaluation_ranking_prepared["ranking_full_df"]
            if evaluation_ranking_full_df.empty:
                continue

            candidate_prepared = prepare_candidate_pool_data(
                evaluation_summary_df,
                evaluation_ranking_full_df,
                rule_config,
            )
            candidate_df = candidate_prepared["candidate_df"]
            candidate_counts.append(candidate_prepared["summary"]["candidate_count"])

            review_prepared = build_candidate_manual_review_gate(
                candidate_df,
                empty_history_df,
                empty_change_df,
                rule_config,
            )
            posterior_prepared = build_candidate_posterior_validation(
                candidate_df,
                review_prepared["summary_df"],
                data_source,
                uploaded_df,
                start_date,
                evaluation_end.date(),
                horizons=[10],
                rule_config=rule_config,
            )
            posterior_summary_df = posterior_prepared["summary_df"]
            posterior_detail_df = posterior_prepared["detail_df"]
            if not posterior_detail_df.empty:
                comparable_tickers.update(posterior_detail_df["股票代码"].dropna().tolist())

            candidate_avg_10 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 10, "平均后续收益")
            candidate_hit_10 = _get_summary_value(posterior_summary_df, "候选池分层", "候选池", 10, "正收益比例")
            defer_avg_10 = _get_summary_value(posterior_summary_df, "候选池分层", "暂不考虑", 10, "平均后续收益")
            review_ready_avg_10 = _get_summary_value(posterior_summary_df, "人工复核门", "可人工复核", 10, "平均后续收益")
            review_defer_avg_10 = _get_summary_value(posterior_summary_df, "人工复核门", "当前暂缓", 10, "平均后续收益")
            candidate_gap_10 = _build_gap(candidate_avg_10, defer_avg_10)
            review_gap_10 = _build_gap(review_ready_avg_10, review_defer_avg_10)

            if not pd.isna(candidate_avg_10):
                candidate_return_values.append(candidate_avg_10)
            if not pd.isna(candidate_hit_10):
                candidate_hit_values.append(candidate_hit_10)
            if not pd.isna(candidate_gap_10):
                candidate_gap_values.append(candidate_gap_10)
                valid_gap_window_count += 1
                if candidate_gap_10 > 0:
                    positive_gap_count += 1
            if not pd.isna(review_gap_10):
                review_gap_values.append(review_gap_10)

        avg_candidate_count = (
            sum(candidate_counts) / len(candidate_counts)
            if candidate_counts
            else pd.NA
        )
        avg_candidate_return = (
            sum(candidate_return_values) / len(candidate_return_values)
            if candidate_return_values
            else pd.NA
        )
        avg_candidate_gap = (
            sum(candidate_gap_values) / len(candidate_gap_values)
            if candidate_gap_values
            else pd.NA
        )
        avg_candidate_hit = (
            sum(candidate_hit_values) / len(candidate_hit_values)
            if candidate_hit_values
            else pd.NA
        )
        avg_review_gap = (
            sum(review_gap_values) / len(review_gap_values)
            if review_gap_values
            else pd.NA
        )
        robustness_label = _build_robustness_label(
            valid_gap_window_count,
            avg_candidate_gap,
            positive_gap_count,
            avg_candidate_return,
        )

        robustness_rows.append(
            {
                "规则设定": rule_name,
                "规则分组": rule_config.get("rule_group_label", "当前无"),
                "持有/退出风格": rule_config.get("holding_rule_label", "当前无"),
                "人工复核门风格": rule_config.get("review_rule_label", "当前无"),
                "风险闸门风格": rule_config.get("risk_rule_label", "当前无"),
                "纳入比较股票数": len(comparable_tickers),
                "有效比较窗口数": valid_gap_window_count if valid_gap_window_count > 0 else len(candidate_return_values),
                "平均候选池股票数": avg_candidate_count,
                "候选层平均后验收益": avg_candidate_return,
                "候选 vs 暂缓平均后验差值": avg_candidate_gap,
                "正后验差值次数": positive_gap_count,
                "候选层正收益率": avg_candidate_hit,
                "人工复核 vs 暂缓平均差值": avg_review_gap,
                "后验稳健性等级": robustness_label,
            }
        )

    summary_df = pd.DataFrame(robustness_rows)
    if summary_df.empty:
        return {
            "summary_df": summary_df,
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "rule_count": 0,
                "evaluation_window_count": len(evaluation_end_dates),
                "leading_rule": None,
                "leading_value": pd.NA,
                "chart_metric_label": "候选 vs 暂缓平均后验差值",
            },
            "interpretation": {
                "overall_text": "当前规则稳健性验证还没有形成可比结果。",
                "strictness_text": "当不同窗口都形成有效后验结果后，这里会比较不同规则变体的稳健性差异。",
                "caution_text": "规则稳健性验证只用于研究比较，不构成投资建议。",
            },
        }

    valid_gap_df = summary_df[summary_df["候选 vs 暂缓平均后验差值"].notna()].copy()
    valid_return_df = summary_df[summary_df["候选层平均后验收益"].notna()].copy()

    if not valid_gap_df.empty:
        leading_df = valid_gap_df.sort_values(
            ["候选 vs 暂缓平均后验差值", "正后验差值次数", "纳入比较股票数"],
            ascending=[False, False, False],
        ).copy()
        chart_metric_label = "候选 vs 暂缓平均后验差值"
        chart_metric_key = "候选 vs 暂缓平均后验差值"
    else:
        leading_df = valid_return_df.sort_values(
            ["候选层平均后验收益", "纳入比较股票数"],
            ascending=[False, False],
        ).copy() if not valid_return_df.empty else summary_df.copy()
        chart_metric_label = "候选层平均后验收益"
        chart_metric_key = "候选层平均后验收益"

    leading_rule = leading_df.iloc[0]["规则设定"] if not leading_df.empty else None
    leading_value = leading_df.iloc[0][chart_metric_key] if not leading_df.empty else pd.NA

    chart_df = summary_df[summary_df[chart_metric_key].notna()].copy()
    chart_df["图指标"] = chart_df[chart_metric_key]
    chart_df["图指标标签"] = chart_df["图指标"].map(lambda value: f"{value:.2%}")
    chart_df = chart_df.sort_values("图指标", ascending=True).reset_index(drop=True)

    summary_display_df = summary_df.copy()
    summary_display_df["平均候选池股票数"] = summary_display_df["平均候选池股票数"].map(
        lambda value: "-" if pd.isna(value) else f"{value:.1f}"
    )
    for column in [
        "候选层平均后验收益",
        "候选 vs 暂缓平均后验差值",
        "候选层正收益率",
        "人工复核 vs 暂缓平均差值",
    ]:
        summary_display_df[column] = summary_display_df[column].map(
            lambda value: "-" if pd.isna(value) else f"{value:.2%}"
        )

    baseline_row = summary_df[summary_df["规则设定"] == DEFAULT_CANDIDATE_RULE_PRESET]
    baseline_gap = (
        baseline_row["候选 vs 暂缓平均后验差值"].iloc[0]
        if not baseline_row.empty
        else pd.NA
    )
    leading_rule_row = (
        summary_df[summary_df["规则设定"] == leading_rule].iloc[0]
        if leading_rule is not None
        and not summary_df[summary_df["规则设定"] == leading_rule].empty
        else None
    )

    if leading_rule is None:
        overall_text = "当前没有规则在多个窗口里形成稳定可比的后验结果。"
    elif chart_metric_key == "候选 vs 暂缓平均后验差值":
        overall_text = (
            f"当前 {leading_rule} 在多个股票 / 窗口环境里的候选 vs 暂缓平均后验差值相对更高"
            f"（{leading_value:.2%}），更像是当前相对更稳的规则设定。"
        )
    else:
        overall_text = (
            f"当前只有 {leading_rule} 在候选层平均后验收益上相对更高"
            f"（{leading_value:.2%}），但高低层后验差值还不足以稳定比较。"
        )

    if leading_rule_row is not None and not pd.isna(leading_value):
        leading_group = leading_rule_row.get("规则分组", "当前无")
        leading_holding = leading_rule_row.get("持有/退出风格", "当前无")
        if not pd.isna(baseline_gap):
            gap_diff = leading_value - baseline_gap
            if gap_diff > 0.01:
                strictness_text = (
                    f"当前 {leading_rule} 在跨窗口比较里相对 {DEFAULT_CANDIDATE_RULE_PRESET} 更稳"
                    f"（平均差值提升约 {gap_diff:.2%}），更像是“{leading_group} / {leading_holding}”在这次样本下更有帮助。"
                )
            else:
                strictness_text = (
                    f"当前 {leading_rule} 虽然暂时领先，但相对 {DEFAULT_CANDIDATE_RULE_PRESET} 的跨窗口优势仍不够大，"
                    " 说明规则稳健性依然偏样本依赖。"
                )
        else:
            strictness_text = (
                f"当前 {leading_rule} 代表的“{leading_group} / {leading_holding}”读数相对更高，"
                " 但基线规则还没有形成完整跨窗口对照。"
            )
    else:
        strictness_text = "当前很多规则变体还没有形成稳定的跨窗口后验差值，说明现阶段还难强偏向某一个预设。"

    caution_text = (
        "这里的规则稳健性验证只是把候选规则放到多个近期窗口和当前股票池里做轻量对比，"
        " 用来检查哪种设定在更广一点的研究环境中更稳；它不是自动优化器，也不构成投资建议。"
    )

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "rule_count": int(len(summary_df)),
            "evaluation_window_count": int(len(evaluation_end_dates)),
            "leading_rule": leading_rule,
            "leading_value": leading_value,
            "chart_metric_label": chart_metric_label,
        },
        "interpretation": {
            "overall_text": overall_text,
            "strictness_text": strictness_text,
            "caution_text": caution_text,
        },
    }


@st.cache_data(show_spinner=False)
def build_candidate_rule_context_analysis(
    data_source,
    uploaded_df,
    ticker_list,
    start_date,
    end_date,
    primary_model_name,
    primary_strategy_mode,
    primary_strategy_label,
    trade_cost_rate,
    slippage_rate,
    robustness_window_count,
    validation_mode,
    feature_columns,
    selected_ranking_metric,
    ranking_sort_ascending,
    current_rule_config=None,
):
    if not ticker_list:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "rule_count": 0,
                "context_count": 0,
                "leading_rule": None,
                "leading_context": None,
                "context_label": None,
                "leading_value": pd.NA,
                "chart_metric_label": "候选 vs 暂缓平均后验差值",
            },
            "interpretation": {
                "overall_text": "当前还没有可用于规则场景比较的股票池。",
                "context_text": "当多股票和多窗口结果形成后，这里会比较不同透明规则变体在趋势 / 波动环境下的相对表现。",
                "caution_text": "规则适用场景只用于研究比较，不构成投资建议。",
            },
        }

    def _build_recent_end_dates(start_dt, end_dt):
        start_timestamp = pd.to_datetime(start_dt)
        end_timestamp = pd.to_datetime(end_dt)
        min_end_timestamp = start_timestamp + pd.offsets.BDay(40)
        candidate_dates = []
        for offset in [0, 20, 40]:
            window_end = end_timestamp - pd.offsets.BDay(offset)
            if window_end <= min_end_timestamp:
                continue
            candidate_dates.append(window_end.normalize())
        unique_dates = []
        seen_dates = set()
        for window_end in candidate_dates:
            if window_end not in seen_dates:
                unique_dates.append(window_end)
                seen_dates.add(window_end)
        return unique_dates

    def _classify_trend_context(trend_return):
        if pd.isna(trend_return):
            return pd.NA
        if trend_return >= 0.03:
            return "上行"
        if trend_return <= -0.03:
            return "下行"
        return "震荡"

    def _build_context_label(avg_gap, positive_gap_count, valid_window_count):
        if valid_window_count == 0:
            return "场景证据不足"
        positive_ratio = positive_gap_count / valid_window_count if valid_window_count > 0 else 0
        if pd.isna(avg_gap):
            return "暂不可比"
        if avg_gap > 0.02 and positive_ratio >= 0.67:
            return "该场景下相对更强"
        if avg_gap > 0 and positive_ratio >= 0.5:
            return "该场景下略占优"
        if avg_gap > -0.01:
            return "该场景下差异有限"
        return "该场景下偏弱"

    evaluation_end_dates = _build_recent_end_dates(start_date, end_date)
    if not evaluation_end_dates:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "rule_count": 0,
                "context_count": 0,
                "leading_rule": None,
                "leading_context": None,
                "context_label": None,
                "leading_value": pd.NA,
                "chart_metric_label": "候选 vs 暂缓平均后验差值",
            },
            "interpretation": {
                "overall_text": "当前样本区间过短，暂时还不能展开规则适用场景比较。",
                "context_text": "当样本区间更长时，这里会比较不同透明规则变体在趋势 / 波动环境下的相对表现。",
                "caution_text": "规则适用场景只用于研究比较，不构成投资建议。",
            },
        }

    evaluation_window_data = []
    volatility_values = []
    for evaluation_end in evaluation_end_dates:
        evaluation_summary_df, _ = build_cross_sectional_summary(
            data_source,
            uploaded_df,
            ticker_list,
            start_date,
            evaluation_end.date(),
            primary_model_name,
            primary_strategy_mode,
            primary_strategy_label,
            trade_cost_rate,
            slippage_rate,
            robustness_window_count,
            validation_mode,
            feature_columns,
        )
        if evaluation_summary_df.empty:
            continue

        evaluation_ranking_prepared = prepare_batch_ranking_data(
            evaluation_summary_df,
            selected_ranking_metric,
            "全部",
            ranking_sort_ascending,
        )
        evaluation_ranking_full_df = evaluation_ranking_prepared["ranking_full_df"]
        if evaluation_ranking_full_df.empty:
            continue

        context_numeric_rows = []
        for ticker in evaluation_summary_df["股票代码"].tolist():
            stock_df = get_filtered_stock_dataframe(
                data_source,
                ticker,
                start_date,
                evaluation_end.date(),
                uploaded_df,
            )
            if stock_df.empty:
                continue

            stock_df["Close"] = pd.to_numeric(stock_df["Close"], errors="coerce")
            stock_df = stock_df.dropna(subset=["Close"]).copy()
            if len(stock_df) < 8:
                continue

            trailing_close_df = stock_df.tail(min(21, len(stock_df))).copy()
            trailing_returns = trailing_close_df["Close"].pct_change().dropna().tail(20)
            if len(trailing_close_df) < 6 or trailing_returns.empty:
                continue

            trend_return = trailing_close_df["Close"].iloc[-1] / trailing_close_df["Close"].iloc[0] - 1
            volatility_value = trailing_returns.std()
            context_numeric_rows.append(
                {
                    "股票代码": ticker,
                    "趋势收益": trend_return,
                    "波动值": volatility_value,
                }
            )
            if not pd.isna(volatility_value):
                volatility_values.append(volatility_value)

        evaluation_window_data.append(
            {
                "窗口终点": evaluation_end.date(),
                "summary_df": evaluation_summary_df,
                "ranking_full_df": evaluation_ranking_full_df,
                "context_numeric_df": pd.DataFrame(context_numeric_rows),
            }
        )

    if not evaluation_window_data:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "rule_count": 0,
                "context_count": 0,
                "leading_rule": None,
                "leading_context": None,
                "context_label": None,
                "leading_value": pd.NA,
                "chart_metric_label": "候选 vs 暂缓平均后验差值",
            },
            "interpretation": {
                "overall_text": "当前近期窗口里还没有形成可用于规则场景分析的横截面结果。",
                "context_text": "当多窗口横截面和后验结果形成后，这里会比较不同规则在趋势 / 波动环境下的相对表现。",
                "caution_text": "规则适用场景只用于研究比较，不构成投资建议。",
            },
        }

    volatility_median = pd.Series(volatility_values).median() if volatility_values else pd.NA

    for evaluation_window in evaluation_window_data:
        context_numeric_df = evaluation_window["context_numeric_df"]
        if context_numeric_df.empty:
            evaluation_window["context_df"] = pd.DataFrame(columns=["股票代码", "场景类型", "场景标签"])
            continue

        context_numeric_df["趋势环境"] = context_numeric_df["趋势收益"].map(_classify_trend_context)
        context_numeric_df["波动环境"] = context_numeric_df["波动值"].map(
            lambda value: pd.NA if pd.isna(value) else ("高波动" if value >= volatility_median else "低波动")
        )

        context_rows = []
        for _, row in context_numeric_df.iterrows():
            if pd.notna(row["趋势环境"]):
                context_rows.append(
                    {
                        "股票代码": row["股票代码"],
                        "场景类型": "趋势环境",
                        "场景标签": row["趋势环境"],
                    }
                )
            if pd.notna(row["波动环境"]):
                context_rows.append(
                    {
                        "股票代码": row["股票代码"],
                        "场景类型": "波动环境",
                        "场景标签": row["波动环境"],
                    }
                )
        evaluation_window["context_df"] = pd.DataFrame(context_rows)

    total_count = min(len(ticker_list), MAX_CROSS_SECTIONAL_TICKERS)
    rule_settings = build_candidate_rule_settings(total_count, current_rule_config)

    empty_history_df = pd.DataFrame()
    empty_change_df = pd.DataFrame()
    context_detail_rows = []
    context_window_rows = []

    for setting in rule_settings:
        rule_name = setting["规则设定"]
        rule_config = setting["规则配置"]

        for evaluation_window in evaluation_window_data:
            context_df = evaluation_window.get("context_df", pd.DataFrame())
            if context_df.empty:
                continue

            candidate_prepared = prepare_candidate_pool_data(
                evaluation_window["summary_df"],
                evaluation_window["ranking_full_df"],
                rule_config,
            )
            candidate_df = candidate_prepared["candidate_df"]
            review_prepared = build_candidate_manual_review_gate(
                candidate_df,
                empty_history_df,
                empty_change_df,
                rule_config,
            )
            posterior_prepared = build_candidate_posterior_validation(
                candidate_df,
                review_prepared["summary_df"],
                data_source,
                uploaded_df,
                start_date,
                evaluation_window["窗口终点"],
                horizons=[10],
                rule_config=rule_config,
            )
            posterior_detail_df = posterior_prepared["detail_df"]
            if posterior_detail_df.empty:
                continue

            posterior_detail_df = posterior_detail_df[posterior_detail_df["后验天数"] == 10].copy()
            if posterior_detail_df.empty:
                continue

            merged_detail_df = posterior_detail_df.merge(context_df, on="股票代码", how="left")
            merged_detail_df = merged_detail_df[merged_detail_df["场景标签"].notna()].copy()
            if merged_detail_df.empty:
                continue

            merged_detail_df["规则设定"] = rule_name
            merged_detail_df["窗口终点"] = evaluation_window["窗口终点"]
            context_detail_rows.extend(
                merged_detail_df[
                    ["规则设定", "窗口终点", "股票代码", "场景类型", "场景标签", "候选层级", "后续收益", "是否正收益"]
                ].to_dict("records")
            )

            for (context_type, context_label), context_group_df in merged_detail_df.groupby(
                ["场景类型", "场景标签"],
                sort=False,
            ):
                candidate_group_df = context_group_df[context_group_df["候选层级"] == "候选池"].copy()
                defer_group_df = context_group_df[context_group_df["候选层级"] == "暂不考虑"].copy()
                candidate_avg = candidate_group_df["后续收益"].mean() if not candidate_group_df.empty else pd.NA
                defer_avg = defer_group_df["后续收益"].mean() if not defer_group_df.empty else pd.NA
                candidate_gap = (
                    candidate_avg - defer_avg
                    if not pd.isna(candidate_avg) and not pd.isna(defer_avg)
                    else pd.NA
                )
                candidate_hit = candidate_group_df["是否正收益"].mean() if not candidate_group_df.empty else pd.NA
                context_window_rows.append(
                    {
                        "规则设定": rule_name,
                        "窗口终点": evaluation_window["窗口终点"],
                        "场景类型": context_type,
                        "场景标签": context_label,
                        "样本股票数": int(context_group_df["股票代码"].nunique()),
                        "候选层平均后验收益": candidate_avg,
                        "候选 vs 暂缓后验差值": candidate_gap,
                        "候选层正收益率": candidate_hit,
                    }
                )

    context_detail_df = pd.DataFrame(context_detail_rows)
    context_window_df = pd.DataFrame(context_window_rows)
    if context_window_df.empty:
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "rule_count": len(rule_settings),
                "context_count": 0,
                "leading_rule": None,
                "leading_context": None,
                "context_label": None,
                "leading_value": pd.NA,
                "chart_metric_label": "候选 vs 暂缓平均后验差值",
            },
            "interpretation": {
                "overall_text": "当前不同场景下还没有形成可比的规则后验结果。",
                "context_text": "当不同场景里都形成候选 vs 暂缓后验差值后，这里会更清楚地区分规则适用性。",
                "caution_text": "规则适用场景只用于研究比较，不构成投资建议。",
            },
        }

    summary_rows = []
    for (rule_name, context_type, context_label), context_group_df in context_window_df.groupby(
        ["规则设定", "场景类型", "场景标签"],
        sort=False,
    ):
        detail_group_df = context_detail_df[
            (context_detail_df["规则设定"] == rule_name)
            & (context_detail_df["场景类型"] == context_type)
            & (context_detail_df["场景标签"] == context_label)
        ].copy()
        avg_candidate_return = context_group_df["候选层平均后验收益"].mean()
        avg_candidate_gap = context_group_df["候选 vs 暂缓后验差值"].mean()
        avg_candidate_hit = context_group_df["候选层正收益率"].mean()
        valid_window_count = int(context_group_df["候选 vs 暂缓后验差值"].notna().sum())
        positive_gap_count = int((context_group_df["候选 vs 暂缓后验差值"] > 0).sum())
        summary_rows.append(
            {
                "规则设定": rule_name,
                "规则分组": rule_config.get("rule_group_label", "当前无"),
                "持有/退出风格": rule_config.get("holding_rule_label", "当前无"),
                "人工复核门风格": rule_config.get("review_rule_label", "当前无"),
                "风险闸门风格": rule_config.get("risk_rule_label", "当前无"),
                "场景类型": context_type,
                "场景标签": context_label,
                "纳入比较股票数": int(detail_group_df["股票代码"].nunique()),
                "有效后验窗口数": valid_window_count if valid_window_count > 0 else int(context_group_df["窗口终点"].nunique()),
                "候选层平均后验收益": avg_candidate_return,
                "候选 vs 暂缓平均后验差值": avg_candidate_gap,
                "正后验差值次数": positive_gap_count,
                "候选层正收益率": avg_candidate_hit,
                "场景读数": _build_context_label(avg_candidate_gap, positive_gap_count, max(1, valid_window_count)),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        return {
            "summary_df": summary_df,
            "summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "rule_count": len(rule_settings),
                "context_count": 0,
                "leading_rule": None,
                "leading_context": None,
                "context_label": None,
                "leading_value": pd.NA,
                "chart_metric_label": "候选 vs 暂缓平均后验差值",
            },
            "interpretation": {
                "overall_text": "当前规则适用场景比较还没有形成可读结果。",
                "context_text": "当不同场景都形成有效后验结果后，这里会更清楚地区分规则适配性。",
                "caution_text": "规则适用场景只用于研究比较，不构成投资建议。",
            },
        }

    trend_chart_df = summary_df[
        (summary_df["场景类型"] == "趋势环境")
        & (summary_df["候选 vs 暂缓平均后验差值"].notna())
    ].copy()
    chart_metric_label = "候选 vs 暂缓平均后验差值"
    chart_metric_key = "候选 vs 暂缓平均后验差值"
    if trend_chart_df.empty:
        trend_chart_df = summary_df[summary_df["候选层平均后验收益"].notna()].copy()
        chart_metric_label = "候选层平均后验收益"
        chart_metric_key = "候选层平均后验收益"

    leading_df = summary_df[summary_df[chart_metric_key].notna()].sort_values(
        [chart_metric_key, "正后验差值次数", "纳入比较股票数"],
        ascending=[False, False, False],
    ).copy()
    leading_rule = leading_df.iloc[0]["规则设定"] if not leading_df.empty else None
    leading_context = leading_df.iloc[0]["场景标签"] if not leading_df.empty else None
    leading_value = leading_df.iloc[0][chart_metric_key] if not leading_df.empty else pd.NA

    chart_df = trend_chart_df.copy()
    chart_df["图指标"] = chart_df[chart_metric_key]
    chart_df["图指标标签"] = chart_df["图指标"].map(lambda value: f"{value:.2%}")
    chart_df = chart_df.sort_values(["场景标签", "图指标"], ascending=[True, True]).reset_index(drop=True)

    summary_display_df = summary_df.copy()
    for column in ["候选层平均后验收益", "候选 vs 暂缓平均后验差值", "候选层正收益率"]:
        summary_display_df[column] = summary_display_df[column].map(
            lambda value: "-" if pd.isna(value) else f"{value:.2%}"
        )

    trend_df = summary_df[
        (summary_df["场景类型"] == "趋势环境")
        & (summary_df["候选 vs 暂缓平均后验差值"].notna())
    ].copy()
    volatility_df = summary_df[
        (summary_df["场景类型"] == "波动环境")
        & (summary_df["候选 vs 暂缓平均后验差值"].notna())
    ].copy()

    if leading_rule is None:
        overall_text = "当前不同规则在各类场景下还没有形成稳定可比的后验差值。"
    else:
        overall_text = (
            f"当前 {leading_rule} 在 {leading_context or '当前主场景'} 下的后验读数相对更强"
            f"（{leading_value:.2%}），说明它在这类环境里暂时更像是相对合适的规则设定。"
        )

    if not trend_df.empty:
        best_trend_row = trend_df.sort_values("候选 vs 暂缓平均后验差值", ascending=False).iloc[0]
        trend_text = (
            f"趋势环境里，{best_trend_row['规则设定']} 在 {best_trend_row['场景标签']} 场景下相对更强"
            f"（候选 vs 暂缓平均后验差值 {best_trend_row['候选 vs 暂缓平均后验差值']:.2%}）。"
        )
    else:
        trend_text = "当前趋势环境下还没有形成足够可比的候选 vs 暂缓后验差值。"

    if not volatility_df.empty:
        best_vol_row = volatility_df.sort_values("候选 vs 暂缓平均后验差值", ascending=False).iloc[0]
        context_text = (
            f"{trend_text} 波动环境里，{best_vol_row['规则设定']} 在 {best_vol_row['场景标签']} 场景下相对更强"
            f"（差值 {best_vol_row['候选 vs 暂缓平均后验差值']:.2%}）。"
        )
    else:
        context_text = trend_text + " 当前波动环境比较仍偏有限。"

    caution_text = (
        "这里的规则适用场景只是用简单趋势 / 波动标签做轻量分组，"
        " 用来帮助理解不同规则更可能在哪类样本环境下表现较好；它不是市场预测器，也不构成投资建议。"
    )

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "rule_count": int(summary_df["规则设定"].nunique()),
            "context_count": int(summary_df[["场景类型", "场景标签"]].drop_duplicates().shape[0]),
            "leading_rule": leading_rule,
            "leading_context": leading_context,
            "context_label": leading_context,
            "leading_value": leading_value,
            "chart_metric_label": chart_metric_label,
        },
        "interpretation": {
            "overall_text": overall_text,
            "context_text": context_text,
            "caution_text": caution_text,
        },
    }


@st.cache_data(show_spinner=False)
def build_candidate_workflow_replay(
    data_source,
    uploaded_df,
    ticker_list,
    start_date,
    end_date,
    primary_model_name,
    primary_strategy_mode,
    primary_strategy_label,
    trade_cost_rate,
    slippage_rate,
    robustness_window_count,
    validation_mode,
    feature_columns,
    selected_ranking_metric,
    ranking_sort_ascending,
    current_rule_preset,
    current_rule_config=None,
    replay_step=10,
    horizons=None,
    max_replay_dates=MAX_WORKFLOW_REPLAY_DATES,
):
    horizons = horizons or POSTERIOR_VALIDATION_HORIZONS
    current_rule_config = current_rule_config or {}

    def _build_empty_result(overall_text, horizon_text, caution_text):
        preferred_horizon = 10 if 10 in horizons else horizons[0]
        return {
            "timeline_df": pd.DataFrame(),
            "timeline_display_df": pd.DataFrame(),
            "replay_display_df": pd.DataFrame(),
            "tier_summary_df": pd.DataFrame(),
            "tier_summary_display_df": pd.DataFrame(),
            "posterior_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "scorecard_df": pd.DataFrame(),
            "scorecard_display_df": pd.DataFrame(),
            "scorecard_chart_df": pd.DataFrame(),
            "evidence_df": pd.DataFrame(),
            "evidence_display_df": pd.DataFrame(),
            "evidence_thickening_df": pd.DataFrame(),
            "evidence_thickening_display_df": pd.DataFrame(),
            "evidence_thickening_chart_df": pd.DataFrame(),
            "accumulation_df": pd.DataFrame(),
            "accumulation_display_df": pd.DataFrame(),
            "coverage_display_df": pd.DataFrame(),
            "accumulation_chart_df": pd.DataFrame(),
            "coverage_chart_df": pd.DataFrame(),
            "metrics": {
                "replay_date_count": 0,
                "total_replay_dates_used": 0,
                "candidate_appearance_count": 0,
                "review_ready_appearance_count": 0,
                "repeated_candidate_stock_count": 0,
                "positive_candidate_gap_count": 0,
                "positive_candidate_gap_ratio": pd.NA,
                "selected_horizon": preferred_horizon,
                "candidate_gap": pd.NA,
                "review_gap": pd.NA,
                "effective_posterior_date_count": 0,
                "valid_posterior_date_count": 0,
                "candidate_high_tier_sample_count": 0,
                "candidate_low_tier_sample_count": 0,
                "review_high_tier_sample_count": 0,
                "review_low_tier_sample_count": 0,
                "candidate_high_tier_effective_date_count": 0,
                "review_high_tier_effective_date_count": 0,
                "candidate_high_tier_effective_coverage": pd.NA,
                "review_high_tier_effective_coverage": pd.NA,
                "candidate_comparable_window_count": 0,
                "review_comparable_window_count": 0,
                "candidate_positive_gap_window_count": 0,
                "review_positive_gap_window_count": 0,
                "candidate_positive_gap_window_ratio": pd.NA,
                "review_positive_gap_window_ratio": pd.NA,
            },
            "scorecard_metrics": {
                "effectiveness_label": "当前工作流后验证据仍有限",
                "candidate_positive_horizon_count": 0,
                "review_positive_horizon_count": 0,
                "best_horizon_label": "当前无可比较窗口",
                "candidate_best_gap": pd.NA,
                "review_best_gap": pd.NA,
            },
            "evidence_metrics": {
                "overall_label": "证据偏弱",
                "strong_system_count": 0,
                "medium_system_count": 0,
                "weak_system_count": 0,
                "limited_sample_system_count": 0,
            },
            "evidence_thickening_metrics": {
                "overall_label": "证据仍薄",
                "total_replay_dates_used": 0,
                "valid_posterior_date_count": 0,
                "candidate_high_tier_sample_count": 0,
                "candidate_low_tier_sample_count": 0,
                "review_high_tier_sample_count": 0,
                "review_low_tier_sample_count": 0,
                "candidate_high_tier_effective_coverage": pd.NA,
                "review_high_tier_effective_coverage": pd.NA,
                "candidate_comparable_window_count": 0,
                "review_comparable_window_count": 0,
                "candidate_positive_gap_window_count": 0,
                "review_positive_gap_window_count": 0,
                "candidate_positive_gap_window_ratio": pd.NA,
                "review_positive_gap_window_ratio": pd.NA,
                "chart_metric_label": "高层有效覆盖率",
            },
            "interpretation": {
                "overall_text": overall_text,
                "breadth_text": "当回放日期积累起来后，这里会帮助判断候选名字是集中重复出现，还是更像一次性切换。",
                "horizon_text": horizon_text,
                "caution_text": caution_text,
            },
            "scorecard_interpretation": {
                "overall_text": "当前回放效果总评仍缺少足够样本支持。",
                "candidate_text": "当候选层和观察/暂缓层形成可比结果后，这里会帮助判断候选池是否真的带来后验区分。",
                "review_text": "当人工复核层形成可比结果后，这里会帮助判断人工复核门是否带来额外过滤价值。",
                "horizon_text": horizon_text,
                "caution_text": caution_text,
            },
            "scorecard_summary_text": "当前回放样本不足，暂无法生成工作流总评表。",
            "evidence_interpretation": {
                "overall_text": "当前回放样本仍不足以支持更强的证据判断。",
                "candidate_text": "当候选层积累起足够的高低层样本和可比较窗口后，这里会更明确判断候选层后验优势是否扎实。",
                "review_text": "当人工复核门形成更多可比较窗口后，这里会更明确判断人工复核门的额外过滤价值是否可靠。",
                "horizon_text": horizon_text,
                "caution_text": caution_text,
            },
            "evidence_summary_text": "当前回放样本不足，暂无法形成稳定的证据强弱判断。",
            "evidence_thickening_interpretation": {
                "overall_text": "当前回放覆盖仍薄，证据增厚摘要暂时不可读。",
                "candidate_text": "当前候选高层样本仍偏少，候选层是否真的在变厚还看不清。",
                "review_text": "当前人工复核高层样本仍偏少，复核门增益是否真的在变厚还看不清。",
                "coverage_text": "等更多有效后验日期累积起来后，这里会判断证据是在变厚，还是扩大覆盖后反而转弱。",
                "caution_text": caution_text,
            },
            "evidence_thickening_summary_text": "当前回放样本不足，暂无法形成证据增厚摘要表。",
            "accumulation_metrics": {
                "coverage_label": "覆盖仍少",
                "effective_posterior_date_count": 0,
                "candidate_total_samples": 0,
                "review_total_samples": 0,
                "candidate_high_tier_sample_count": 0,
                "review_high_tier_sample_count": 0,
                "candidate_gap": pd.NA,
                "review_gap": pd.NA,
            },
            "accumulation_interpretation": {
                "overall_text": "当前回放覆盖仍偏小，暂时还不能从更广历史区间里判断这套流程是否稳定有效。",
                "candidate_text": "当候选层在更多研究日上积累起更大样本后，这里会更清楚判断候选层优势是不是只来自少数日期。",
                "review_text": "当人工复核门在更多研究日上积累起更大样本后，这里会更清楚判断复核门增益是否真的持续存在。",
                "coverage_text": "当前样本仍不足以支持更广的后验证据累积阅读。",
                "caution_text": caution_text,
            },
            "coverage_interpretation": {
                "overall_text": "当前回放覆盖仍偏小，暂时还不能从更广历史区间里判断这套流程是否稳定有效。",
                "candidate_text": "当候选层在更多研究日上积累起更大样本后，这里会更清楚判断候选层优势是不是只来自少数日期。",
                "review_text": "当人工复核门在更多研究日上积累起更大样本后，这里会更清楚判断复核门增益是否真的持续存在。",
                "coverage_text": "当前样本仍不足以支持更广的后验证据累积阅读。",
                "caution_text": caution_text,
            },
            "accumulation_summary_text": "当前回放覆盖仍偏小，暂无法形成更广后验证据累积读法。",
        }

    def _safe_ratio(numerator, denominator):
        if denominator in [None, 0] or pd.isna(denominator):
            return pd.NA
        if pd.isna(numerator):
            return pd.NA
        return numerator / denominator

    def _safe_int(value):
        if value is None:
            return 0
        try:
            if pd.isna(value):
                return 0
        except Exception:
            pass
        return int(value)

    def _build_replay_dates(start_dt, end_dt, step_size, max_dates):
        start_timestamp = pd.to_datetime(start_dt)
        end_timestamp = pd.to_datetime(end_dt).normalize()
        observable_end = (end_timestamp - pd.offsets.BDay(max(horizons))).normalize()
        min_end_timestamp = (start_timestamp + pd.offsets.BDay(40)).normalize()
        if observable_end <= min_end_timestamp:
            return []

        replay_dates = []
        current_end = observable_end
        while current_end > min_end_timestamp and len(replay_dates) < max_dates:
            replay_dates.append(current_end)
            current_end = (current_end - pd.offsets.BDay(max(1, int(step_size)))).normalize()

        # 如果主步长过粗导致可用研究日太少，补少量 5 日桥接点来增厚证据，
        # 但仍严格受 max_dates 约束，避免把验证扩大成暴力回放。
        minimum_replay_dates = min(max_dates, 10)
        if len(replay_dates) < minimum_replay_dates:
            bridge_dates = []
            bridge_end = observable_end
            while bridge_end > min_end_timestamp and len(bridge_dates) < max_dates:
                bridge_dates.append(bridge_end)
                bridge_end = (bridge_end - pd.offsets.BDay(5)).normalize()
            replay_dates = sorted(set(replay_dates + bridge_dates))
            replay_dates = replay_dates[-max_dates:]

        replay_dates = sorted(set(replay_dates))
        return [timestamp.date() for timestamp in replay_dates]

    def _get_summary_value(source_df, system_label, tier_name, horizon, column_name):
        return _safe_get_posterior_summary_value(
            source_df,
            system_label,
            tier_name,
            horizon,
            column_name,
        )

    def _build_gap(top_value, bottom_value):
        if pd.isna(top_value) or pd.isna(bottom_value):
            return pd.NA
        return top_value - bottom_value

    def _describe_replay_horizons(candidate_gap_map, review_gap_map):
        valid_values = [
            value
            for gap_map in [candidate_gap_map, review_gap_map]
            for value in gap_map.values()
            if not pd.isna(value)
        ]
        if len(valid_values) < 2:
            return "当前可回放的后验窗口仍偏少，暂时还看不清短期和更长窗口是否一致。"

        short_positive = any(
            not pd.isna(gap_map.get(5)) and gap_map.get(5) > 0
            for gap_map in [candidate_gap_map, review_gap_map]
        )
        later_values = [
            value
            for gap_map in [candidate_gap_map, review_gap_map]
            for horizon in [10, 20]
            for value in [gap_map.get(horizon)]
            if not pd.isna(value)
        ]

        if short_positive and later_values and all(value <= 0 for value in later_values):
            return "当前回放只在更短期出现一定提示迹象，但 10/20 日窗口未稳定支持同样的层级优势。"
        if short_positive and later_values and any(value > 0 for value in later_values) and any(value <= 0 for value in later_values):
            return "当前回放下短期窗口略有正向提示，但更长窗口方向并不一致，说明流程稳定性仍偏弱。"
        if all(value > 0 for value in valid_values):
            return "当前回放下较短和较长后验窗口都出现正向差值，说明流程在多个窗口里都有一定延续性。"
        if any(value > 0 for value in valid_values) and any(value <= 0 for value in valid_values):
            return "当前回放下不同后验窗口之间仍有分化，说明这套流程更像阶段性提示，而不是稳定优势。"
        return "当前回放下各后验窗口都没有形成稳定正向差值，流程后验解释力仍有限。"

    def _build_scorecard_row_reading(top_vs_mid_gap, top_vs_bottom_gap, top_positive_ratio):
        if pd.isna(top_vs_bottom_gap):
            return "当前高低层级暂无直接可比后验差值"
        if top_vs_bottom_gap > 0 and (pd.isna(top_vs_mid_gap) or top_vs_mid_gap > 0):
            if not pd.isna(top_positive_ratio) and top_positive_ratio >= 0.6:
                return "当前高层级相对更清楚地跑赢了中低层"
            return "当前高层级略占优，但正收益比例仍需继续观察"
        if top_vs_bottom_gap > 0:
            return "当前高层级只对低层形成一定优势，对中间层仍不够稳定"
        if top_vs_bottom_gap <= 0 and not pd.isna(top_vs_mid_gap) and top_vs_mid_gap > 0:
            return "当前高层级只对中间层略占优，但对低层没有稳定优势"
        return "当前高层级后验优势并不明显"

    def _describe_gap_consistency(gap_map):
        comparable_items = [
            (horizon, gap_value)
            for horizon, gap_value in sorted(gap_map.items())
            if not pd.isna(gap_value)
        ]
        if not comparable_items:
            return "当前暂无可比较窗口"
        positive_values = [gap_value for _, gap_value in comparable_items if gap_value > 0]
        if len(comparable_items) == 1:
            return "当前只有单一可比较窗口"
        if len(positive_values) == len(comparable_items):
            return "多个窗口连续正差值"
        short_horizon_positive = comparable_items[0][1] > 0
        later_values = [gap_value for _, gap_value in comparable_items[1:]]
        if short_horizon_positive and later_values and all(gap_value <= 0 for gap_value in later_values):
            return "仅短期窗口转正"
        if positive_values and len(positive_values) < len(comparable_items):
            return "窗口之间方向不一致"
        return "多个窗口都未转正"

    def _classify_evidence_strength(comparable_window_count, positive_window_count, high_sample_min, low_sample_min, consistency_text):
        if comparable_window_count == 0:
            return (
                "证据偏弱",
                "当前高低层级还没有形成可比较窗口，暂时只能把结果视为早期线索。",
            )
        if positive_window_count == 0:
            return (
                "证据偏弱",
                "当前所有可比较窗口都没有给出正向层级差值，后验优势仍不明确。",
            )
        if pd.isna(high_sample_min) or pd.isna(low_sample_min) or high_sample_min < 3 or low_sample_min < 3:
            return (
                "证据偏弱",
                "当前高层或低层样本仍然偏少，后验优势更容易被少量样本放大或扭曲。",
            )
        if (
            positive_window_count == comparable_window_count
            and comparable_window_count >= 2
            and high_sample_min >= 6
            and low_sample_min >= 6
            and consistency_text == "多个窗口连续正差值"
        ):
            return (
                "证据较强",
                "当前多个窗口都给出正向差值，而且高低层样本覆盖相对更完整，后验优势更有连续性。",
            )
        if positive_window_count >= 1 and comparable_window_count >= 2 and high_sample_min >= 4 and low_sample_min >= 4:
            return (
                "证据中等",
                "当前已有部分窗口支持高层优势，样本也不算太少，但跨窗口一致性仍需要继续观察。",
            )
        return (
            "证据偏弱",
            "当前虽然有局部正向差值，但可比较窗口仍偏少或样本覆盖仍偏紧，证据还不够扎实。",
        )

    def _build_coverage_reading(sample_count, date_count):
        if pd.isna(sample_count) or pd.isna(date_count) or date_count <= 0:
            return "当前无有效覆盖"
        if sample_count >= 20 and date_count >= 10:
            return "覆盖较广"
        if sample_count >= 10 and date_count >= 5:
            return "覆盖中等"
        return "覆盖仍少"

    def _classify_evidence_thickening(
        valid_date_count,
        high_tier_effective_coverage,
        comparable_window_count,
        positive_window_ratio,
        high_tier_sample_count,
        low_tier_sample_count,
        current_gap,
    ):
        if valid_date_count <= 0 or comparable_window_count <= 0:
            return (
                "证据仍薄",
                "当前有效后验日期或可比较窗口仍不足，证据厚度主要还是受覆盖不足影响。",
            )

        if (
            valid_date_count >= 8
            and comparable_window_count >= 2
            and not pd.isna(current_gap)
            and current_gap <= 0
            and (
                pd.isna(positive_window_ratio)
                or positive_window_ratio <= 0.34
            )
        ):
            return (
                "覆盖扩大后结论转弱",
                f"当前已积累 {valid_date_count} 个有效后验日期，但高层优势没有随覆盖扩大而变清楚，"
                " 更像是更广覆盖后把原先偏乐观的结论压回去了。",
            )

        if (
            valid_date_count >= 12
            and not pd.isna(high_tier_effective_coverage)
            and high_tier_effective_coverage >= 0.55
            and high_tier_sample_count >= 10
            and low_tier_sample_count >= 10
            and not pd.isna(positive_window_ratio)
            and positive_window_ratio >= 0.67
            and not pd.isna(current_gap)
            and current_gap > 0
        ):
            return (
                "证据正在变厚",
                f"当前已积累 {valid_date_count} 个有效后验日期，高层有效覆盖与高低层样本都不算太薄，"
                " 说明证据在更广覆盖下开始变得更扎实，但仍应继续保持审慎。",
            )

        if (
            valid_date_count >= 6
            and (
                high_tier_sample_count >= 6
                or low_tier_sample_count >= 6
                or (
                    not pd.isna(high_tier_effective_coverage)
                    and high_tier_effective_coverage >= 0.35
                )
            )
            and (
                pd.isna(positive_window_ratio)
                or positive_window_ratio > 0.34
            )
        ):
            return (
                "证据改善但仍有限",
                f"当前有效后验日期已增至 {valid_date_count} 个，高层样本开始变厚，"
                " 但跨窗口和高低层对比还没有扎实到可以更强地下结论。",
            )

        return (
            "证据仍薄",
            "当前虽然已有部分样本累积，但高层样本、可比较窗口或正差值占比仍偏紧，证据厚度还不够。",
        )

    if not ticker_list:
        return _build_empty_result(
            "当前还没有可用于滚动回放的股票池。",
            "当多股票研究形成有效股票池后，这里会回放不同研究日上的候选与人工复核流程。",
            "滚动研究回放只用于历史研究验证，不构成投资建议。",
        )

    replay_dates = _build_replay_dates(start_date, end_date, replay_step, max_replay_dates)
    if not replay_dates:
        return _build_empty_result(
            "当前样本区间过短，暂时还不能展开滚动研究回放。",
            "当样本区间至少能支撑多个研究日时，这里会比较不同回放日期上的候选与人工复核后验结果。",
            "滚动研究回放只用于历史研究验证，不构成投资建议。",
        )

    replay_history_runs = []
    timeline_rows = []
    candidate_rows = []
    review_rows = []
    posterior_rows = []
    stock_pool_context = "、".join(str(ticker) for ticker in ticker_list[:10])
    if len(ticker_list) > 10:
        stock_pool_context += " ..."

    for replay_end_date in replay_dates:
        replay_summary_df, _ = build_cross_sectional_summary(
            data_source,
            uploaded_df,
            ticker_list,
            start_date,
            replay_end_date,
            primary_model_name,
            primary_strategy_mode,
            primary_strategy_label,
            trade_cost_rate,
            slippage_rate,
            robustness_window_count,
            validation_mode,
            feature_columns,
        )
        if replay_summary_df.empty:
            continue

        replay_ranking_prepared = prepare_batch_ranking_data(
            replay_summary_df,
            selected_ranking_metric,
            "全部",
            ranking_sort_ascending,
        )
        replay_ranking_full_df = replay_ranking_prepared["ranking_full_df"]
        if replay_ranking_full_df.empty:
            continue

        candidate_prepared = prepare_candidate_pool_data(
            replay_summary_df,
            replay_ranking_full_df,
            current_rule_config,
        )
        candidate_df = candidate_prepared["candidate_df"]
        candidate_summary = candidate_prepared["summary"]

        history_run = build_candidate_pool_history_run(
            timestamp_text=f"{replay_end_date} 回放",
            start_date=start_date,
            end_date=replay_end_date,
            stock_pool_context=stock_pool_context,
            model_name=primary_model_name,
            strategy_mode=primary_strategy_label,
            transaction_cost_pct=trade_cost_rate,
            slippage_pct=slippage_rate,
            rule_preset=current_rule_preset,
            rule_config=current_rule_config,
            candidate_df=candidate_df,
        )
        replay_history_runs = [history_run] + replay_history_runs
        history_prepared = build_candidate_pool_history_summary(replay_history_runs)
        change_prepared = build_candidate_pool_change_attribution_summary(replay_history_runs)

        review_prepared = build_candidate_manual_review_gate(
            candidate_df,
            history_prepared["summary_df"],
            change_prepared["summary_df"],
            current_rule_config,
        )
        review_summary_df = review_prepared["summary_df"]
        posterior_prepared = build_candidate_posterior_validation(
            candidate_df,
            review_summary_df,
            data_source,
            uploaded_df,
            start_date,
            replay_end_date,
            horizons=horizons,
            rule_config=current_rule_config,
        )
        posterior_summary_df = posterior_prepared["summary_df"]
        posterior_detail_df = posterior_prepared["detail_df"]

        candidate_avg_map = {
            horizon: _get_summary_value(
                posterior_summary_df,
                "候选池分层",
                "候选池",
                horizon,
                "平均后续收益",
            )
            for horizon in horizons
        }
        candidate_gap_map = {
            horizon: _build_gap(
                _get_summary_value(
                    posterior_summary_df,
                    "候选池分层",
                    "候选池",
                    horizon,
                    "平均后续收益",
                ),
                _get_summary_value(
                    posterior_summary_df,
                    "候选池分层",
                    "暂不考虑",
                    horizon,
                    "平均后续收益",
                ),
            )
            for horizon in horizons
        }
        review_gap_map = {
            horizon: _build_gap(
                _get_summary_value(
                    posterior_summary_df,
                    "人工复核门",
                    "可人工复核",
                    horizon,
                    "平均后续收益",
                ),
                _get_summary_value(
                    posterior_summary_df,
                    "人工复核门",
                    "当前暂缓",
                    horizon,
                    "平均后续收益",
                ),
            )
            for horizon in horizons
        }

        timeline_rows.append(
            {
                "回放日期": replay_end_date,
                "候选池股票数": candidate_summary.get("candidate_count", 0),
                "观察池股票数": candidate_summary.get("watch_count", 0),
                "暂不考虑股票数": candidate_summary.get("deprioritized_count", 0),
                "可人工复核数": review_prepared["metrics"].get("review_ready_count", 0),
                "需谨慎复核数": review_prepared["metrics"].get("review_cautious_count", 0),
                "当前暂缓数": review_prepared["metrics"].get("review_defer_count", 0),
                "当前优先关注股票": candidate_summary.get("priority_ticker") or "当前无",
                "5日候选池平均后续收益": candidate_avg_map.get(5, pd.NA),
                "10日候选池平均后续收益": candidate_avg_map.get(10, pd.NA),
                "20日候选池平均后续收益": candidate_avg_map.get(20, pd.NA),
                "10日可人工复核平均后续收益": _get_summary_value(
                    posterior_summary_df,
                    "人工复核门",
                    "可人工复核",
                    10,
                    "平均后续收益",
                ),
                "10日候选 vs 暂缓差值": candidate_gap_map.get(10, pd.NA),
                "10日人工复核 vs 暂缓差值": review_gap_map.get(10, pd.NA),
                "回放后验结论": posterior_prepared["interpretation"].get(
                    "summary_text",
                    "当前回放后验证据仍有限。",
                ),
            }
        )

        if not candidate_df.empty:
            candidate_snapshot_df = candidate_df[
                ["股票代码", "候选层级", "当前排名", "当前证据"]
            ].copy()
            candidate_snapshot_df["回放日期"] = replay_end_date
            candidate_rows.extend(candidate_snapshot_df.to_dict("records"))

        if not review_summary_df.empty:
            review_snapshot_df = review_summary_df[
                ["股票代码", "人工复核门", "一致性等级", "最近变动"]
            ].copy()
            review_snapshot_df["回放日期"] = replay_end_date
            review_rows.extend(review_snapshot_df.to_dict("records"))

        if not posterior_detail_df.empty:
            candidate_posterior_df = posterior_detail_df[
                ["股票代码", "后验天数", "后续收益", "是否正收益", "候选层级"]
            ].copy()
            candidate_posterior_df = candidate_posterior_df.rename(columns={"候选层级": "层级"})
            candidate_posterior_df["分层体系"] = "候选池分层"
            candidate_posterior_df["回放日期"] = replay_end_date
            posterior_rows.extend(candidate_posterior_df.to_dict("records"))

            review_posterior_df = posterior_detail_df[
                posterior_detail_df["人工复核门"].notna()
            ][["股票代码", "后验天数", "后续收益", "是否正收益", "人工复核门"]].copy()
            if not review_posterior_df.empty:
                review_posterior_df = review_posterior_df.rename(columns={"人工复核门": "层级"})
                review_posterior_df["分层体系"] = "人工复核门"
                review_posterior_df["回放日期"] = replay_end_date
                posterior_rows.extend(review_posterior_df.to_dict("records"))

    timeline_df = pd.DataFrame(timeline_rows)
    candidate_history_df = pd.DataFrame(candidate_rows)
    review_history_df = pd.DataFrame(review_rows)
    posterior_replay_df = pd.DataFrame(posterior_rows)
    effective_posterior_date_count = (
        int(posterior_replay_df["回放日期"].nunique())
        if not posterior_replay_df.empty
        else 0
    )

    if timeline_df.empty:
        return _build_empty_result(
            "当前近期研究日里还没有形成足够的横截面与候选分层结果，暂时无法展开滚动研究回放。",
            "当多个研究日都能形成有效候选层后，这里会比较不同后验窗口下的流程表现。",
            "滚动研究回放仍然只是历史样本上的伪实时验证，不构成投资建议。",
        )

    tier_summary_df = pd.DataFrame()
    if not posterior_replay_df.empty:
        tier_summary_df = (
            posterior_replay_df.groupby(["分层体系", "层级", "后验天数"])
            .agg(
                回放样本数=("股票代码", "count"),
                回放日期数=("回放日期", "nunique"),
                平均后续收益=("后续收益", "mean"),
                正收益比例=("是否正收益", "mean"),
            )
            .reset_index()
        )

    selected_horizon = (
        10
        if not tier_summary_df.empty and 10 in tier_summary_df["后验天数"].tolist()
        else (
            int(tier_summary_df["后验天数"].iloc[0])
            if not tier_summary_df.empty
            else (10 if 10 in horizons else horizons[0])
        )
    )
    chart_df = (
        tier_summary_df[tier_summary_df["后验天数"] == selected_horizon]
        .sort_values(["分层体系", "平均后续收益", "层级"], ascending=[True, True, True])
        .reset_index(drop=True)
        .copy()
        if not tier_summary_df.empty
        else pd.DataFrame()
    )

    timeline_display_df = timeline_df.copy()
    timeline_display_df["回放日期"] = timeline_display_df["回放日期"].astype(str)
    for column in [
        "5日候选池平均后续收益",
        "10日候选池平均后续收益",
        "20日候选池平均后续收益",
        "10日可人工复核平均后续收益",
        "10日候选 vs 暂缓差值",
        "10日人工复核 vs 暂缓差值",
    ]:
        timeline_display_df[column] = timeline_display_df[column].map(
            lambda value: "-" if pd.isna(value) else f"{value:.2%}"
        )

    tier_summary_display_df = tier_summary_df.copy()
    if not tier_summary_display_df.empty:
        tier_summary_display_df["回放日期数"] = tier_summary_display_df["回放日期数"].astype(int)
        tier_summary_display_df["回放样本数"] = tier_summary_display_df["回放样本数"].astype(int)
        for column in ["平均后续收益", "正收益比例"]:
            tier_summary_display_df[column] = tier_summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )

    candidate_appearance_count = (
        int((candidate_history_df["候选层级"] == "候选池").sum())
        if not candidate_history_df.empty
        else 0
    )
    review_ready_appearance_count = (
        int((review_history_df["人工复核门"] == "可人工复核").sum())
        if not review_history_df.empty
        else 0
    )
    repeated_candidate_stock_count = 0
    if not candidate_history_df.empty:
        candidate_frequency = (
            candidate_history_df[candidate_history_df["候选层级"] == "候选池"]
            .groupby("股票代码")["回放日期"]
            .nunique()
        )
        repeated_candidate_stock_count = int((candidate_frequency >= 2).sum())

    positive_candidate_gap_count = (
        int((timeline_df["10日候选 vs 暂缓差值"] > 0).sum())
        if "10日候选 vs 暂缓差值" in timeline_df.columns
        else 0
    )

    def _aggregate_gap(system_name, top_tier, bottom_tier):
        if tier_summary_df.empty:
            return pd.NA
        top_df = tier_summary_df[
            (tier_summary_df["分层体系"] == system_name)
            & (tier_summary_df["层级"] == top_tier)
            & (tier_summary_df["后验天数"] == selected_horizon)
        ]
        bottom_df = tier_summary_df[
            (tier_summary_df["分层体系"] == system_name)
            & (tier_summary_df["层级"] == bottom_tier)
            & (tier_summary_df["后验天数"] == selected_horizon)
        ]
        if top_df.empty or bottom_df.empty:
            return pd.NA
        return top_df.iloc[0]["平均后续收益"] - bottom_df.iloc[0]["平均后续收益"]

    candidate_gap = _aggregate_gap("候选池分层", "候选池", "暂不考虑")
    review_gap = _aggregate_gap("人工复核门", "可人工复核", "当前暂缓")

    candidate_gap_map = {}
    review_gap_map = {}
    for horizon in horizons:
        if tier_summary_df.empty:
            candidate_gap_map[horizon] = pd.NA
            review_gap_map[horizon] = pd.NA
            continue
        candidate_gap_map[horizon] = _build_gap(
            _get_summary_value(tier_summary_df, "候选池分层", "候选池", horizon, "平均后续收益"),
            _get_summary_value(tier_summary_df, "候选池分层", "暂不考虑", horizon, "平均后续收益"),
        )
        review_gap_map[horizon] = _build_gap(
            _get_summary_value(tier_summary_df, "人工复核门", "可人工复核", horizon, "平均后续收益"),
            _get_summary_value(tier_summary_df, "人工复核门", "当前暂缓", horizon, "平均后续收益"),
        )

    scorecard_rows = []
    scorecard_system_specs = [
        {
            "system_name": "候选池分层",
            "top_tier": "候选池",
            "mid_tier": "观察池",
            "bottom_tier": "暂不考虑",
        },
        {
            "system_name": "人工复核门",
            "top_tier": "可人工复核",
            "mid_tier": "需谨慎复核",
            "bottom_tier": "当前暂缓",
        },
    ]
    for system_spec in scorecard_system_specs:
        for horizon in horizons:
            top_return = _get_summary_value(
                tier_summary_df,
                system_spec["system_name"],
                system_spec["top_tier"],
                horizon,
                "平均后续收益",
            )
            mid_return = _get_summary_value(
                tier_summary_df,
                system_spec["system_name"],
                system_spec["mid_tier"],
                horizon,
                "平均后续收益",
            )
            bottom_return = _get_summary_value(
                tier_summary_df,
                system_spec["system_name"],
                system_spec["bottom_tier"],
                horizon,
                "平均后续收益",
            )
            top_positive_ratio = _get_summary_value(
                tier_summary_df,
                system_spec["system_name"],
                system_spec["top_tier"],
                horizon,
                "正收益比例",
            )
            top_sample_count = _get_summary_value(
                tier_summary_df,
                system_spec["system_name"],
                system_spec["top_tier"],
                horizon,
                "回放样本数",
            )
            top_date_count = _get_summary_value(
                tier_summary_df,
                system_spec["system_name"],
                system_spec["top_tier"],
                horizon,
                "回放日期数",
            )
            top_vs_mid_gap = _build_gap(top_return, mid_return)
            top_vs_bottom_gap = _build_gap(top_return, bottom_return)
            scorecard_rows.append(
                {
                    "分层体系": system_spec["system_name"],
                    "高层级": system_spec["top_tier"],
                    "中间层": system_spec["mid_tier"],
                    "低层": system_spec["bottom_tier"],
                    "后验天数": horizon,
                    "高层样本数": top_sample_count,
                    "高层回放日期数": top_date_count,
                    "高层平均后续收益": top_return,
                    "中间层平均后续收益": mid_return,
                    "低层平均后续收益": bottom_return,
                    "高层正收益比例": top_positive_ratio,
                    "高层 vs 中间差值": top_vs_mid_gap,
                    "高层 vs 低层差值": top_vs_bottom_gap,
                    "后验分层读数": _build_scorecard_row_reading(
                        top_vs_mid_gap,
                        top_vs_bottom_gap,
                        top_positive_ratio,
                    ),
                }
            )

    scorecard_df = pd.DataFrame(scorecard_rows)
    scorecard_chart_df = scorecard_df.copy()
    scorecard_display_df = scorecard_df.copy()
    if not scorecard_display_df.empty:
        for numeric_column in ["高层样本数", "高层回放日期数"]:
            scorecard_display_df[numeric_column] = scorecard_display_df[numeric_column].map(
                lambda value: "-" if pd.isna(value) else int(value)
            )
        for percent_column in [
            "高层平均后续收益",
            "中间层平均后续收益",
            "低层平均后续收益",
            "高层正收益比例",
            "高层 vs 中间差值",
            "高层 vs 低层差值",
        ]:
            scorecard_display_df[percent_column] = scorecard_display_df[percent_column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )

    candidate_positive_horizon_count = sum(
        int(not pd.isna(gap_value) and gap_value > 0)
        for gap_value in candidate_gap_map.values()
    )
    review_positive_horizon_count = sum(
        int(not pd.isna(gap_value) and gap_value > 0)
        for gap_value in review_gap_map.values()
    )
    candidate_best_horizon = next(
        (
            horizon
            for horizon, _ in sorted(
                candidate_gap_map.items(),
                key=lambda item: (
                    pd.isna(item[1]),
                    -(item[1] if not pd.isna(item[1]) else float("-inf")),
                ),
            )
            if not pd.isna(candidate_gap_map.get(horizon))
        ),
        None,
    )
    review_best_horizon = next(
        (
            horizon
            for horizon, _ in sorted(
                review_gap_map.items(),
                key=lambda item: (
                    pd.isna(item[1]),
                    -(item[1] if not pd.isna(item[1]) else float("-inf")),
                ),
            )
            if not pd.isna(review_gap_map.get(horizon))
        ),
        None,
    )
    candidate_best_gap = (
        candidate_gap_map.get(candidate_best_horizon, pd.NA)
        if candidate_best_horizon is not None
        else pd.NA
    )
    review_best_gap = (
        review_gap_map.get(review_best_horizon, pd.NA)
        if review_best_horizon is not None
        else pd.NA
    )

    best_horizon_label_parts = []
    if candidate_best_horizon is not None and not pd.isna(candidate_best_gap):
        best_horizon_label_parts.append(
            f"候选层 {candidate_best_horizon} 日（{candidate_best_gap:.2%}）"
        )
    if review_best_horizon is not None and not pd.isna(review_best_gap):
        best_horizon_label_parts.append(
            f"人工复核层 {review_best_horizon} 日（{review_best_gap:.2%}）"
        )
    best_horizon_label = "；".join(best_horizon_label_parts) if best_horizon_label_parts else "当前无可比较窗口"

    evidence_rows = []
    evidence_map_by_system = {
        "候选池分层": candidate_gap_map,
        "人工复核门": review_gap_map,
    }
    for system_spec in scorecard_system_specs:
        system_name = system_spec["system_name"]
        gap_map = evidence_map_by_system.get(system_name, {})
        comparable_horizons = [
            horizon for horizon, gap_value in gap_map.items()
            if not pd.isna(gap_value)
        ]
        positive_horizons = [
            horizon for horizon, gap_value in gap_map.items()
            if not pd.isna(gap_value) and gap_value > 0
        ]
        top_sample_values = [
            _get_summary_value(
                tier_summary_df,
                system_name,
                system_spec["top_tier"],
                horizon,
                "回放样本数",
            )
            for horizon in comparable_horizons
        ]
        bottom_sample_values = [
            _get_summary_value(
                tier_summary_df,
                system_name,
                system_spec["bottom_tier"],
                horizon,
                "回放样本数",
            )
            for horizon in comparable_horizons
        ]
        top_sample_values = [value for value in top_sample_values if not pd.isna(value)]
        bottom_sample_values = [value for value in bottom_sample_values if not pd.isna(value)]
        high_sample_min = min(top_sample_values) if top_sample_values else pd.NA
        low_sample_min = min(bottom_sample_values) if bottom_sample_values else pd.NA
        selected_top_date_count = _safe_int(
            _get_summary_value(
                tier_summary_df,
                system_name,
                system_spec["top_tier"],
                selected_horizon,
                "回放日期数",
            )
        )
        consistency_text = _describe_gap_consistency(gap_map)
        evidence_label, evidence_text = _classify_evidence_strength(
            len(comparable_horizons),
            len(positive_horizons),
            high_sample_min,
            low_sample_min,
            consistency_text,
        )
        best_horizon = next(
            (
                horizon
                for horizon, _ in sorted(
                    gap_map.items(),
                    key=lambda item: (
                        pd.isna(item[1]),
                        -(item[1] if not pd.isna(item[1]) else float("-inf")),
                    ),
                )
                if not pd.isna(gap_map.get(horizon))
            ),
            None,
        )
        best_gap = gap_map.get(best_horizon, pd.NA) if best_horizon is not None else pd.NA
        evidence_rows.append(
            {
                "分层体系": system_name,
                "高层级": system_spec["top_tier"],
                "低层": system_spec["bottom_tier"],
                "高层最小样本数": high_sample_min,
                "低层最小样本数": low_sample_min,
                "可比较窗口数": len(comparable_horizons),
                "正差值窗口数": len(positive_horizons),
                "正差值窗口占比": _safe_ratio(
                    len(positive_horizons), len(comparable_horizons)
                ),
                "高层有效日期数": selected_top_date_count,
                "高层有效覆盖率": _safe_ratio(
                    selected_top_date_count,
                    effective_posterior_date_count,
                ),
                "连续正差值情况": consistency_text,
                "最佳窗口": (
                    f"{best_horizon} 日（{best_gap:.2%}）"
                    if best_horizon is not None and not pd.isna(best_gap)
                    else "当前无可比较窗口"
                ),
                "证据等级": evidence_label,
                "证据提示": evidence_text,
            }
        )

    evidence_df = pd.DataFrame(evidence_rows)
    evidence_display_df = evidence_df.copy()
    if not evidence_display_df.empty:
        for numeric_column in [
            "高层最小样本数",
            "低层最小样本数",
            "可比较窗口数",
            "正差值窗口数",
            "高层有效日期数",
        ]:
            evidence_display_df[numeric_column] = evidence_display_df[numeric_column].map(
                lambda value: "-" if pd.isna(value) else int(value)
            )
        for percent_column in ["正差值窗口占比", "高层有效覆盖率"]:
            evidence_display_df[percent_column] = evidence_display_df[percent_column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )

    strong_system_count = (
        int((evidence_df["证据等级"] == "证据较强").sum())
        if not evidence_df.empty
        else 0
    )
    medium_system_count = (
        int((evidence_df["证据等级"] == "证据中等").sum())
        if not evidence_df.empty
        else 0
    )
    weak_system_count = (
        int((evidence_df["证据等级"] == "证据偏弱").sum())
        if not evidence_df.empty
        else 0
    )
    limited_sample_system_count = (
        int(
            (
                (evidence_df["高层最小样本数"].fillna(0) < 4)
                | (evidence_df["低层最小样本数"].fillna(0) < 4)
            ).sum()
        )
        if not evidence_df.empty
        else 0
    )

    if strong_system_count >= 1:
        evidence_overall_label = "证据较强"
    elif medium_system_count >= 1:
        evidence_overall_label = "证据中等"
    else:
        evidence_overall_label = "证据偏弱"

    accumulation_df = pd.DataFrame()
    accumulation_display_df = pd.DataFrame()
    accumulation_chart_df = pd.DataFrame()
    if not tier_summary_df.empty:
        accumulation_df = tier_summary_df.rename(
            columns={
                "回放日期数": "有效后验日期数",
                "回放样本数": "总样本数",
            }
        ).copy()
        accumulation_df["覆盖读数"] = accumulation_df.apply(
            lambda row: _build_coverage_reading(row["总样本数"], row["有效后验日期数"]),
            axis=1,
        )
        accumulation_display_df = accumulation_df.copy()
        accumulation_display_df["有效后验日期数"] = accumulation_display_df["有效后验日期数"].astype(int)
        accumulation_display_df["总样本数"] = accumulation_display_df["总样本数"].astype(int)
        for column in ["平均后续收益", "正收益比例"]:
            accumulation_display_df[column] = accumulation_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )
        accumulation_chart_df = (
            accumulation_df[accumulation_df["后验天数"] == selected_horizon]
            .sort_values(["分层体系", "总样本数", "层级"], ascending=[True, True, True])
            .reset_index(drop=True)
            .copy()
        )

    candidate_accumulation_df = accumulation_df[
        (accumulation_df["分层体系"] == "候选池分层")
        & (accumulation_df["后验天数"] == selected_horizon)
    ] if not accumulation_df.empty else pd.DataFrame()
    review_accumulation_df = accumulation_df[
        (accumulation_df["分层体系"] == "人工复核门")
        & (accumulation_df["后验天数"] == selected_horizon)
    ] if not accumulation_df.empty else pd.DataFrame()
    candidate_total_samples = (
        int(candidate_accumulation_df["总样本数"].sum())
        if not candidate_accumulation_df.empty
        else 0
    )
    review_total_samples = (
        int(review_accumulation_df["总样本数"].sum())
        if not review_accumulation_df.empty
        else 0
    )
    candidate_high_tier_sample_count = _safe_int(
        _get_summary_value(
            tier_summary_df, "候选池分层", "候选池", selected_horizon, "回放样本数"
        )
    )
    candidate_low_tier_sample_count = _safe_int(
        _get_summary_value(
            tier_summary_df, "候选池分层", "暂不考虑", selected_horizon, "回放样本数"
        )
    )
    review_high_tier_sample_count = _safe_int(
        _get_summary_value(
            tier_summary_df, "人工复核门", "可人工复核", selected_horizon, "回放样本数"
        )
    )
    review_low_tier_sample_count = _safe_int(
        _get_summary_value(
            tier_summary_df, "人工复核门", "当前暂缓", selected_horizon, "回放样本数"
        )
    )
    candidate_high_tier_effective_date_count = _safe_int(
        _get_summary_value(
            tier_summary_df, "候选池分层", "候选池", selected_horizon, "回放日期数"
        )
    )
    review_high_tier_effective_date_count = _safe_int(
        _get_summary_value(
            tier_summary_df, "人工复核门", "可人工复核", selected_horizon, "回放日期数"
        )
    )
    candidate_comparable_window_count = sum(
        int(not pd.isna(gap_value)) for gap_value in candidate_gap_map.values()
    )
    review_comparable_window_count = sum(
        int(not pd.isna(gap_value)) for gap_value in review_gap_map.values()
    )
    candidate_positive_gap_window_ratio = _safe_ratio(
        candidate_positive_horizon_count,
        candidate_comparable_window_count,
    )
    review_positive_gap_window_ratio = _safe_ratio(
        review_positive_horizon_count,
        review_comparable_window_count,
    )
    candidate_high_tier_effective_coverage = _safe_ratio(
        candidate_high_tier_effective_date_count,
        effective_posterior_date_count,
    )
    review_high_tier_effective_coverage = _safe_ratio(
        review_high_tier_effective_date_count,
        effective_posterior_date_count,
    )
    candidate_high_tier_unique_stock_count = (
        int(
            posterior_replay_df[
                (posterior_replay_df["分层体系"] == "候选池分层")
                & (posterior_replay_df["层级"] == "候选池")
                & (posterior_replay_df["后验天数"] == selected_horizon)
            ]["股票代码"].nunique()
        )
        if not posterior_replay_df.empty
        else 0
    )
    candidate_low_tier_unique_stock_count = (
        int(
            posterior_replay_df[
                (posterior_replay_df["分层体系"] == "候选池分层")
                & (posterior_replay_df["层级"] == "暂不考虑")
                & (posterior_replay_df["后验天数"] == selected_horizon)
            ]["股票代码"].nunique()
        )
        if not posterior_replay_df.empty
        else 0
    )
    review_high_tier_unique_stock_count = (
        int(
            posterior_replay_df[
                (posterior_replay_df["分层体系"] == "人工复核门")
                & (posterior_replay_df["层级"] == "可人工复核")
                & (posterior_replay_df["后验天数"] == selected_horizon)
            ]["股票代码"].nunique()
        )
        if not posterior_replay_df.empty
        else 0
    )
    review_low_tier_unique_stock_count = (
        int(
            posterior_replay_df[
                (posterior_replay_df["分层体系"] == "人工复核门")
                & (posterior_replay_df["层级"] == "当前暂缓")
                & (posterior_replay_df["后验天数"] == selected_horizon)
            ]["股票代码"].nunique()
        )
        if not posterior_replay_df.empty
        else 0
    )
    if effective_posterior_date_count >= 12:
        coverage_label = "覆盖较广"
    elif effective_posterior_date_count >= 6:
        coverage_label = "覆盖中等"
    else:
        coverage_label = "覆盖仍少"

    evidence_thickening_rows = []
    thickening_specs = [
        {
            "system_name": "候选池分层",
            "top_tier": "候选池",
            "bottom_tier": "暂不考虑",
            "high_tier_sample_count": candidate_high_tier_sample_count,
            "low_tier_sample_count": candidate_low_tier_sample_count,
            "high_tier_effective_date_count": candidate_high_tier_effective_date_count,
            "high_tier_effective_coverage": candidate_high_tier_effective_coverage,
            "high_tier_unique_stock_count": candidate_high_tier_unique_stock_count,
            "low_tier_unique_stock_count": candidate_low_tier_unique_stock_count,
            "comparable_window_count": candidate_comparable_window_count,
            "positive_gap_window_count": candidate_positive_horizon_count,
            "positive_gap_window_ratio": candidate_positive_gap_window_ratio,
            "current_gap": candidate_gap,
        },
        {
            "system_name": "人工复核门",
            "top_tier": "可人工复核",
            "bottom_tier": "当前暂缓",
            "high_tier_sample_count": review_high_tier_sample_count,
            "low_tier_sample_count": review_low_tier_sample_count,
            "high_tier_effective_date_count": review_high_tier_effective_date_count,
            "high_tier_effective_coverage": review_high_tier_effective_coverage,
            "high_tier_unique_stock_count": review_high_tier_unique_stock_count,
            "low_tier_unique_stock_count": review_low_tier_unique_stock_count,
            "comparable_window_count": review_comparable_window_count,
            "positive_gap_window_count": review_positive_horizon_count,
            "positive_gap_window_ratio": review_positive_gap_window_ratio,
            "current_gap": review_gap,
        },
    ]
    for thickening_spec in thickening_specs:
        thickening_label, thickening_text = _classify_evidence_thickening(
            effective_posterior_date_count,
            thickening_spec["high_tier_effective_coverage"],
            thickening_spec["comparable_window_count"],
            thickening_spec["positive_gap_window_ratio"],
            thickening_spec["high_tier_sample_count"],
            thickening_spec["low_tier_sample_count"],
            thickening_spec["current_gap"],
        )
        evidence_thickening_rows.append(
            {
                "分层体系": thickening_spec["system_name"],
                "高层级": thickening_spec["top_tier"],
                "低层": thickening_spec["bottom_tier"],
                "总回放研究日数": int(len(timeline_df)),
                "有效后验日期数": effective_posterior_date_count,
                "高层有效日期数": thickening_spec["high_tier_effective_date_count"],
                "高层有效覆盖率": thickening_spec["high_tier_effective_coverage"],
                "高层样本数": thickening_spec["high_tier_sample_count"],
                "低层样本数": thickening_spec["low_tier_sample_count"],
                "高层唯一股票数": thickening_spec["high_tier_unique_stock_count"],
                "低层唯一股票数": thickening_spec["low_tier_unique_stock_count"],
                "可比较窗口数": thickening_spec["comparable_window_count"],
                "正差值窗口数": thickening_spec["positive_gap_window_count"],
                "正差值窗口占比": thickening_spec["positive_gap_window_ratio"],
                "当前主窗口差值": thickening_spec["current_gap"],
                "证据增厚判断": thickening_label,
                "增厚说明": thickening_text,
            }
        )
    evidence_thickening_df = pd.DataFrame(evidence_thickening_rows)
    evidence_thickening_display_df = evidence_thickening_df.copy()
    if not evidence_thickening_display_df.empty:
        for numeric_column in [
            "总回放研究日数",
            "有效后验日期数",
            "高层有效日期数",
            "高层样本数",
            "低层样本数",
            "高层唯一股票数",
            "低层唯一股票数",
            "可比较窗口数",
            "正差值窗口数",
        ]:
            evidence_thickening_display_df[numeric_column] = evidence_thickening_display_df[
                numeric_column
            ].map(lambda value: "-" if pd.isna(value) else int(value))
        for percent_column in ["高层有效覆盖率", "正差值窗口占比", "当前主窗口差值"]:
            evidence_thickening_display_df[percent_column] = evidence_thickening_display_df[
                percent_column
            ].map(lambda value: "-" if pd.isna(value) else f"{value:.2%}")
    evidence_thickening_chart_df = evidence_thickening_df.copy()
    if not evidence_thickening_chart_df.empty:
        evidence_thickening_chart_df["图指标"] = evidence_thickening_chart_df["高层有效覆盖率"]
        evidence_thickening_chart_df["图指标标签"] = evidence_thickening_chart_df["图指标"].map(
            lambda value: "-" if pd.isna(value) else f"{value:.0%}"
        )
        evidence_thickening_chart_df = evidence_thickening_chart_df[
            evidence_thickening_chart_df["图指标"].notna()
        ].sort_values("图指标", ascending=True).reset_index(drop=True)

    thickening_labels = evidence_thickening_df["证据增厚判断"].tolist() if not evidence_thickening_df.empty else []
    if "覆盖扩大后结论转弱" in thickening_labels:
        evidence_thickening_overall_label = "覆盖扩大后结论转弱"
    elif thickening_labels and all(label == "证据正在变厚" for label in thickening_labels):
        evidence_thickening_overall_label = "证据正在变厚"
    elif "证据改善但仍有限" in thickening_labels or "证据正在变厚" in thickening_labels:
        evidence_thickening_overall_label = "证据改善但仍有限"
    else:
        evidence_thickening_overall_label = "证据仍薄"

    if not pd.isna(candidate_gap) and not pd.isna(review_gap):
        if candidate_gap > 0 and review_gap > 0:
            overall_text = (
                f"当前滚动回放在 {selected_horizon} 日后验下，对候选层和人工复核层都给出了一定正向区分，"
                "说明这套流程在连续研究日里有一定实际筛选价值。"
            )
        elif candidate_gap > 0 and review_gap <= 0:
            overall_text = (
                f"当前滚动回放在 {selected_horizon} 日后验下，对候选层给出一定正向提示，"
                "但人工复核门的额外筛选价值还不稳定。"
            )
        elif candidate_gap <= 0 and review_gap > 0:
            overall_text = "当前滚动回放更像是人工复核门还有一定区分度，而候选层整体优势仍不够稳定。"
        else:
            overall_text = f"当前滚动回放在 {selected_horizon} 日后验下，尚未稳定支持更高层级具备更好后续表现。"
    elif not pd.isna(candidate_gap) or not pd.isna(review_gap):
        valid_label = "候选层" if not pd.isna(candidate_gap) else "人工复核层"
        valid_gap = candidate_gap if not pd.isna(candidate_gap) else review_gap
        if valid_gap > 0:
            overall_text = f"当前滚动回放只对{valid_label}显示出一定正向后验提示，但整体流程的后验优势仍然有限。"
        else:
            overall_text = f"当前滚动回放只对{valid_label}形成了可比结果，而且优势并不明显，整体证据仍偏弱。"
    else:
        overall_text = "当前滚动回放里的高低层级还没有形成稳定可比的后验差值，流程解释力仍有限。"

    if repeated_candidate_stock_count == 0:
        breadth_text = "当前回放里的候选名字更多是一过性出现，说明这套流程对同一批股票的重复锁定能力仍然有限。"
    elif repeated_candidate_stock_count <= 2:
        breadth_text = (
            f"当前回放里有 {repeated_candidate_stock_count} 只股票在多个研究日里重复进入候选池，"
            "变化更像集中在少数名字上。"
        )
    else:
        breadth_text = (
            f"当前回放里已有 {repeated_candidate_stock_count} 只股票重复进入候选池，"
            "说明候选结果不只是一次性波动，已经出现一定重复性。"
        )

    horizon_text = _describe_replay_horizons(candidate_gap_map, review_gap_map)
    if candidate_positive_horizon_count >= 2 and review_positive_horizon_count >= 1:
        effectiveness_label = "工作流后验分层较清楚"
        scorecard_overall_text = (
            "当前滚动回放下，候选池分层在多个后验窗口里都给出正向差值，"
            "而人工复核门也带来了一定额外过滤价值，说明整套工作流已有一定连续后验区分度。"
        )
    elif candidate_positive_horizon_count >= 1 and review_positive_horizon_count == 0:
        effectiveness_label = "候选层略有价值，人工复核增益有限"
        scorecard_overall_text = (
            "当前滚动回放下，候选池层至少在部分窗口里表现出一定后验优势，"
            "但人工复核门还没有稳定带来额外过滤收益。"
        )
    elif candidate_positive_horizon_count == 1 and review_positive_horizon_count <= 1:
        effectiveness_label = "工作流仅在短期略有提示"
        scorecard_overall_text = (
            "当前滚动回放下，这套工作流只在少数后验窗口里出现一定正向分层迹象，"
            "更适合理解为短期提示，而不是稳定的持续优势。"
        )
    else:
        effectiveness_label = "工作流后验证据偏弱"
        scorecard_overall_text = (
            "当前滚动回放下，高低层级之间还没有形成稳定正向差值，"
            "说明这套工作流的历史后验区分度仍然有限。"
        )

    if candidate_positive_horizon_count == 0:
        scorecard_candidate_text = "当前候选池在 5 / 10 / 20 日窗口里都没有形成稳定的高低层级优势，候选层后验价值仍偏弱。"
    elif candidate_positive_horizon_count == len(horizons):
        scorecard_candidate_text = "当前候选池在多个后验窗口里都保持了正向层级差值，说明候选层本身已有一定持续过滤价值。"
    else:
        scorecard_candidate_text = (
            f"当前候选池只在 {candidate_positive_horizon_count} 个后验窗口里形成正向层级差值，"
            "说明候选层后验价值仍带有明显窗口依赖。"
        )

    if review_positive_horizon_count == 0:
        scorecard_review_text = "当前人工复核门还没有稳定显示出额外后验过滤优势，更适合继续当作人工优先级提示，而不是更强结论。"
    elif review_positive_horizon_count >= 2:
        scorecard_review_text = "当前人工复核门在多个后验窗口里都对当前暂缓层形成了正向差值，说明复核门具备一定额外筛选价值。"
    else:
        scorecard_review_text = "当前人工复核门只在部分后验窗口里显示出一定正向差值，额外筛选价值仍偏阶段性。"

    if evidence_overall_label == "证据较强":
        evidence_overall_text = "当前工作流后验优势不仅为正，而且样本覆盖和跨窗口一致性也相对更完整，说明这组结果可以给予更谨慎但更高一点的信任。"
    elif evidence_overall_label == "证据中等":
        evidence_overall_text = "当前工作流后验结果已有一定支持，但仍然明显依赖样本覆盖和窗口一致性，适合继续观察，不宜过度下结论。"
    else:
        evidence_overall_text = "当前工作流后验结果更像早期或脆弱信号，高低层级差值可能更多受小样本或局部窗口影响。"

    if candidate_positive_horizon_count == 0:
        evidence_candidate_text = "候选层当前虽然可能有局部优势，但高低层级还没有在多个窗口里形成稳定正差值，候选层后验证据仍偏弱。"
    elif evidence_df.empty:
        evidence_candidate_text = "当前还没有足够的候选层回放结果来判断证据强弱。"
    else:
        candidate_evidence_row = evidence_df[evidence_df["分层体系"] == "候选池分层"]
        if candidate_evidence_row.empty:
            evidence_candidate_text = "当前还没有足够的候选层回放结果来判断证据强弱。"
        else:
            candidate_evidence_label = candidate_evidence_row.iloc[0]["证据等级"]
            if candidate_evidence_label == "证据较强":
                evidence_candidate_text = "候选层在多个窗口里都保持了正向高低层差值，而且高低层样本不算太薄，说明候选层本身已有一定连续后验支持。"
            elif candidate_evidence_label == "证据中等":
                evidence_candidate_text = "候选层已有部分窗口支持，但样本覆盖或跨窗口一致性还不够完整，当前更适合理解为中等强度证据。"
            else:
                evidence_candidate_text = "候选层当前的后验优势仍然更像脆弱信号，尤其要留意高层样本偏少或只在局部窗口转正的情况。"

    if review_positive_horizon_count == 0:
        evidence_review_text = "人工复核门当前还没有稳定形成额外正差值，说明复核门的增益更多仍停留在流程提示层。"
    else:
        review_evidence_row = evidence_df[evidence_df["分层体系"] == "人工复核门"] if not evidence_df.empty else pd.DataFrame()
        if review_evidence_row.empty:
            evidence_review_text = "当前还没有足够的人工复核层回放结果来判断证据强弱。"
        else:
            review_evidence_label = review_evidence_row.iloc[0]["证据等级"]
            if review_evidence_label == "证据较强":
                evidence_review_text = "人工复核门不仅显示出正向差值，而且样本覆盖与跨窗口支持都更完整，说明复核门确实带来了一定额外过滤价值。"
            elif review_evidence_label == "证据中等":
                evidence_review_text = "人工复核门已经出现部分额外过滤价值，但当前仍需要更多回放样本来确认它不是阶段性结果。"
            else:
                evidence_review_text = "人工复核门当前的额外增益仍偏弱，尤其要警惕可人工复核层样本过少导致的后验错觉。"

    evidence_summary_text = (
        "当前证据强弱判断会同时参考高低层样本覆盖、可比较窗口数、正差值窗口数和跨窗口一致性；"
        "如果高层样本仍很少，即便当前差值为正，也更应理解为早期提示而不是稳定结论。"
    )

    if evidence_thickening_overall_label == "证据正在变厚":
        evidence_thickening_overall_text = (
            f"当前总共使用了 {len(replay_dates)} 个回放研究日，其中 {effective_posterior_date_count} 个形成有效后验观察；"
            " 高层有效覆盖和可比较窗口都在变得更完整，说明证据厚度正在改善。"
        )
    elif evidence_thickening_overall_label == "证据改善但仍有限":
        evidence_thickening_overall_text = (
            f"当前已累积 {effective_posterior_date_count} 个有效后验日期，证据不再只依赖极少数研究日，"
            " 但高层覆盖和正差值占比仍不足以支持更强结论。"
        )
    elif evidence_thickening_overall_label == "覆盖扩大后结论转弱":
        evidence_thickening_overall_text = (
            f"当前已经把回放覆盖扩到 {len(replay_dates)} 个研究日，但更广覆盖并没有强化原先读数，"
            " 反而提示原有优势可能更依赖局部样本。"
        )
    else:
        evidence_thickening_overall_text = (
            "当前有效后验日期、高层有效覆盖和高低层样本都仍偏薄，证据增厚更多还停留在早期阶段。"
        )

    if candidate_high_tier_sample_count <= 0:
        evidence_thickening_candidate_text = "当前候选高层还没有形成稳定有效样本，候选层证据厚度仍偏薄。"
    elif evidence_thickening_df.empty:
        evidence_thickening_candidate_text = "当前还没有足够的候选层回放结果来判断候选证据是否正在变厚。"
    else:
        candidate_thickening_row = evidence_thickening_df[
            evidence_thickening_df["分层体系"] == "候选池分层"
        ]
        candidate_thickening_label = (
            candidate_thickening_row.iloc[0]["证据增厚判断"]
            if not candidate_thickening_row.empty
            else "证据仍薄"
        )
        if candidate_thickening_label == "证据正在变厚":
            evidence_thickening_candidate_text = (
                f"候选高层当前已覆盖 {candidate_high_tier_effective_date_count} 个有效后验日期，"
                f"高层样本数达到 {candidate_high_tier_sample_count} 个，说明候选层证据开始不只依赖局部日期。"
            )
        elif candidate_thickening_label == "证据改善但仍有限":
            evidence_thickening_candidate_text = (
                f"候选高层样本已增至 {candidate_high_tier_sample_count} 个，"
                " 但可比较窗口和正差值占比仍不够厚，候选层证据仍需继续累积。"
            )
        elif candidate_thickening_label == "覆盖扩大后结论转弱":
            evidence_thickening_candidate_text = (
                "候选层在更广覆盖下没有延续原先优势，说明候选层读数需要比之前更保守地理解。"
            )
        else:
            evidence_thickening_candidate_text = (
                f"候选高层样本当前仍只有 {candidate_high_tier_sample_count} 个左右，"
                " 候选层证据仍明显受样本厚度约束。"
            )

    if review_high_tier_sample_count <= 0:
        evidence_thickening_review_text = "当前人工复核高层还没有形成稳定有效样本，复核门证据厚度仍偏薄。"
    else:
        review_thickening_row = evidence_thickening_df[
            evidence_thickening_df["分层体系"] == "人工复核门"
        ] if not evidence_thickening_df.empty else pd.DataFrame()
        review_thickening_label = (
            review_thickening_row.iloc[0]["证据增厚判断"]
            if not review_thickening_row.empty
            else "证据仍薄"
        )
        if review_thickening_label == "证据正在变厚":
            evidence_thickening_review_text = (
                f"人工复核高层当前已覆盖 {review_high_tier_effective_date_count} 个有效后验日期，"
                f"高层样本数达到 {review_high_tier_sample_count} 个，复核门增益开始更有连续性。"
            )
        elif review_thickening_label == "证据改善但仍有限":
            evidence_thickening_review_text = (
                f"人工复核高层样本已增至 {review_high_tier_sample_count} 个，"
                " 但复核门的额外增益仍需要更多日期和窗口来确认。"
            )
        elif review_thickening_label == "覆盖扩大后结论转弱":
            evidence_thickening_review_text = (
                "人工复核门在更广覆盖下的额外增益没有继续变清楚，说明复核门价值仍更适合作为流程提示。"
            )
        else:
            evidence_thickening_review_text = (
                f"人工复核高层样本当前仍只有 {review_high_tier_sample_count} 个左右，"
                " 复核门证据仍明显受样本厚度约束。"
            )

    evidence_thickening_coverage_text = (
        f"当前总共回放 {len(replay_dates)} 个研究日，其中 {effective_posterior_date_count} 个形成有效后验观察；"
    )
    if not pd.isna(candidate_high_tier_effective_coverage):
        evidence_thickening_coverage_text += (
            f" 候选高层有效覆盖约为 {candidate_high_tier_effective_coverage:.0%}"
        )
    else:
        evidence_thickening_coverage_text += " 候选高层有效覆盖当前仍不可比"
    if not pd.isna(review_high_tier_effective_coverage):
        evidence_thickening_coverage_text += (
            f"，人工复核高层有效覆盖约为 {review_high_tier_effective_coverage:.0%}。"
        )
    else:
        evidence_thickening_coverage_text += "，人工复核高层有效覆盖当前仍不可比。"

    evidence_thickening_summary_text = (
        "这一层会把总回放研究日、有效后验日期、高层有效覆盖率、高低层样本数和正差值窗口占比放在一起，"
        "帮助判断证据是在逐步变厚，还是扩大覆盖后反而开始转弱。"
    )

    if effective_posterior_date_count < 6:
        accumulation_overall_text = (
            f"当前扩大回放后仍只有 {effective_posterior_date_count} 个有效后验研究日，"
            "证据偏弱很大程度上仍来自覆盖不足。"
        )
    elif evidence_overall_label == "证据较强":
        accumulation_overall_text = (
            f"当前已积累 {effective_posterior_date_count} 个有效后验研究日，"
            "而且更高层级仍能保持正向分层，说明扩大覆盖后信号没有明显塌缩。"
        )
    elif evidence_overall_label == "证据中等":
        accumulation_overall_text = (
            f"当前已积累 {effective_posterior_date_count} 个有效后验研究日，"
            "这让工作流判断不再只依赖少数日期，但整体读数仍然偏中等、仍需继续累积。"
        )
    else:
        accumulation_overall_text = (
            f"当前已积累 {effective_posterior_date_count} 个有效后验研究日，但高低层级优势仍不稳定，"
            "说明问题不只是覆盖不足，结果本身也仍偏混合。"
        )

    if candidate_positive_horizon_count >= 2:
        accumulation_candidate_text = (
            f"候选层在更广回放覆盖下仍有 {candidate_positive_horizon_count} 个窗口保持正差值，"
            "说明候选层优势不是完全依赖单一日期。"
        )
    elif candidate_high_tier_sample_count >= 10:
        accumulation_candidate_text = (
            f"候选高层虽然已经积累了 {candidate_high_tier_sample_count} 个后验样本，"
            "但正向窗口仍不多，说明扩大覆盖后候选层优势并没有明显变清楚。"
        )
    else:
        accumulation_candidate_text = (
            f"候选高层当前累积样本仍只有 {candidate_high_tier_sample_count} 个，"
            "这意味着候选层后验优势还可能明显受覆盖不足影响。"
        )

    if review_positive_horizon_count >= 2:
        accumulation_review_text = (
            f"人工复核门在更广覆盖下仍有 {review_positive_horizon_count} 个窗口保持正差值，"
            "说明复核门增益并不只是局部短样本现象。"
        )
    elif review_high_tier_sample_count >= 10:
        accumulation_review_text = (
            f"人工复核高层已经积累了 {review_high_tier_sample_count} 个后验样本，"
            "但额外过滤优势仍不稳定，说明复核门的增益还没有被更广覆盖清楚放大。"
        )
    else:
        accumulation_review_text = (
            f"人工复核高层当前累积样本仍只有 {review_high_tier_sample_count} 个，"
            "复核门后验增益是否真实存在，当前还更依赖后续继续积累。"
        )

    accumulation_coverage_text = (
        f"当前回放共覆盖 {len(timeline_df)} 个研究日，其中 {effective_posterior_date_count} 个研究日形成了有效后验观察；"
        f" 当前覆盖读数为“{coverage_label}”。"
    )

    accumulation_summary_text = (
        "这一层会把扩大后的回放覆盖转成更直观的证据累积阅读："
        "看有效后验研究日是否真的在增加，以及更广覆盖后高低层级差值是被强化还是被削弱。"
    )

    caution_text = (
        "这里的滚动研究回放只是用历史研究日去伪实时复盘候选池和人工复核流程，"
        " 用来检查这套决策支持是否具有一定连续后验价值；它不是实时交易模拟，也不构成投资建议。"
    )

    return {
        "timeline_df": timeline_df,
        "timeline_display_df": timeline_display_df,
        "replay_display_df": timeline_display_df,
        "tier_summary_df": tier_summary_df,
        "tier_summary_display_df": tier_summary_display_df,
        "posterior_display_df": tier_summary_display_df,
        "chart_df": chart_df,
        "scorecard_df": scorecard_df,
        "scorecard_display_df": scorecard_display_df,
        "scorecard_chart_df": scorecard_chart_df,
        "evidence_df": evidence_df,
        "evidence_display_df": evidence_display_df,
        "evidence_thickening_df": evidence_thickening_df,
        "evidence_thickening_display_df": evidence_thickening_display_df,
        "evidence_thickening_chart_df": evidence_thickening_chart_df,
        "accumulation_df": accumulation_df,
        "accumulation_display_df": accumulation_display_df,
        "coverage_display_df": accumulation_display_df,
        "accumulation_chart_df": accumulation_chart_df,
        "coverage_chart_df": accumulation_chart_df,
        "metrics": {
            "replay_date_count": int(len(timeline_df)),
            "total_replay_dates_used": int(len(replay_dates)),
            "candidate_appearance_count": candidate_appearance_count,
            "review_ready_appearance_count": review_ready_appearance_count,
            "repeated_candidate_stock_count": repeated_candidate_stock_count,
            "positive_candidate_gap_count": positive_candidate_gap_count,
            "positive_candidate_gap_ratio": _safe_ratio(
                positive_candidate_gap_count,
                effective_posterior_date_count,
            ),
            "selected_horizon": selected_horizon,
            "candidate_gap": candidate_gap,
            "review_gap": review_gap,
            "effective_posterior_date_count": effective_posterior_date_count,
            "valid_posterior_date_count": effective_posterior_date_count,
            "candidate_high_tier_sample_count": candidate_high_tier_sample_count,
            "candidate_low_tier_sample_count": candidate_low_tier_sample_count,
            "review_high_tier_sample_count": review_high_tier_sample_count,
            "review_low_tier_sample_count": review_low_tier_sample_count,
            "candidate_high_tier_effective_date_count": candidate_high_tier_effective_date_count,
            "review_high_tier_effective_date_count": review_high_tier_effective_date_count,
            "candidate_high_tier_effective_coverage": candidate_high_tier_effective_coverage,
            "review_high_tier_effective_coverage": review_high_tier_effective_coverage,
            "candidate_comparable_window_count": candidate_comparable_window_count,
            "review_comparable_window_count": review_comparable_window_count,
            "candidate_positive_gap_window_count": candidate_positive_horizon_count,
            "review_positive_gap_window_count": review_positive_horizon_count,
            "candidate_positive_gap_window_ratio": candidate_positive_gap_window_ratio,
            "review_positive_gap_window_ratio": review_positive_gap_window_ratio,
        },
        "scorecard_metrics": {
            "effectiveness_label": effectiveness_label,
            "candidate_positive_horizon_count": candidate_positive_horizon_count,
            "review_positive_horizon_count": review_positive_horizon_count,
            "best_horizon_label": best_horizon_label,
            "candidate_best_gap": candidate_best_gap,
            "review_best_gap": review_best_gap,
        },
        "interpretation": {
            "overall_text": overall_text,
            "breadth_text": breadth_text,
            "horizon_text": horizon_text,
            "caution_text": caution_text,
        },
        "scorecard_interpretation": {
            "overall_text": scorecard_overall_text,
            "candidate_text": scorecard_candidate_text,
            "review_text": scorecard_review_text,
            "horizon_text": horizon_text,
            "caution_text": caution_text,
        },
        "scorecard_summary_text": scorecard_overall_text,
        "evidence_metrics": {
            "overall_label": evidence_overall_label,
            "strong_system_count": strong_system_count,
            "medium_system_count": medium_system_count,
            "weak_system_count": weak_system_count,
            "limited_sample_system_count": limited_sample_system_count,
        },
        "evidence_interpretation": {
            "overall_text": evidence_overall_text,
            "candidate_text": evidence_candidate_text,
            "review_text": evidence_review_text,
            "horizon_text": horizon_text,
            "caution_text": caution_text,
        },
        "evidence_summary_text": evidence_summary_text,
        "evidence_thickening_metrics": {
            "overall_label": evidence_thickening_overall_label,
            "total_replay_dates_used": int(len(replay_dates)),
            "valid_posterior_date_count": effective_posterior_date_count,
            "candidate_high_tier_sample_count": candidate_high_tier_sample_count,
            "candidate_low_tier_sample_count": candidate_low_tier_sample_count,
            "review_high_tier_sample_count": review_high_tier_sample_count,
            "review_low_tier_sample_count": review_low_tier_sample_count,
            "candidate_high_tier_effective_coverage": candidate_high_tier_effective_coverage,
            "review_high_tier_effective_coverage": review_high_tier_effective_coverage,
            "candidate_comparable_window_count": candidate_comparable_window_count,
            "review_comparable_window_count": review_comparable_window_count,
            "candidate_positive_gap_window_count": candidate_positive_horizon_count,
            "review_positive_gap_window_count": review_positive_horizon_count,
            "candidate_positive_gap_window_ratio": candidate_positive_gap_window_ratio,
            "review_positive_gap_window_ratio": review_positive_gap_window_ratio,
            "chart_metric_label": "高层有效覆盖率",
        },
        "evidence_thickening_interpretation": {
            "overall_text": evidence_thickening_overall_text,
            "candidate_text": evidence_thickening_candidate_text,
            "review_text": evidence_thickening_review_text,
            "coverage_text": evidence_thickening_coverage_text,
            "caution_text": caution_text,
        },
        "evidence_thickening_summary_text": evidence_thickening_summary_text,
        "accumulation_metrics": {
            "coverage_label": coverage_label,
            "effective_posterior_date_count": effective_posterior_date_count,
            "candidate_total_samples": candidate_total_samples,
            "review_total_samples": review_total_samples,
            "candidate_high_tier_sample_count": candidate_high_tier_sample_count,
            "review_high_tier_sample_count": review_high_tier_sample_count,
            "candidate_gap": candidate_gap,
            "review_gap": review_gap,
        },
        "accumulation_interpretation": {
            "overall_text": accumulation_overall_text,
            "candidate_text": accumulation_candidate_text,
            "review_text": accumulation_review_text,
            "coverage_text": accumulation_coverage_text,
            "caution_text": caution_text,
        },
        "coverage_interpretation": {
            "overall_text": accumulation_overall_text,
            "candidate_text": accumulation_candidate_text,
            "review_text": accumulation_review_text,
            "coverage_text": accumulation_coverage_text,
            "caution_text": caution_text,
        },
        "accumulation_summary_text": accumulation_summary_text,
    }


@st.cache_data(show_spinner=False)
def build_candidate_rule_review_validation(
    calibration_summary_df,
    data_source,
    uploaded_df,
    ticker_list,
    start_date,
    end_date,
    primary_model_name,
    primary_strategy_mode,
    primary_strategy_label,
    trade_cost_rate,
    slippage_rate,
    robustness_window_count,
    validation_mode,
    feature_columns,
    selected_ranking_metric,
    ranking_sort_ascending,
    current_rule_config=None,
    replay_step=10,
    horizons=None,
    max_replay_dates=MAX_WORKFLOW_REPLAY_DATES,
    include_replay_review=False,
):
    horizons = horizons or POSTERIOR_VALIDATION_HORIZONS

    def _empty_result(overall_text, posterior_text, replay_text):
        return {
            "summary_df": pd.DataFrame(),
            "summary_display_df": pd.DataFrame(),
            "replay_summary_df": pd.DataFrame(),
            "replay_summary_display_df": pd.DataFrame(),
            "chart_df": pd.DataFrame(),
            "metrics": {
                "rule_count": 0,
                "posterior_supported_rule_count": 0,
                "replay_supported_rule_count": 0,
                "leading_rule": None,
                "leading_label": "当前无可复核结果",
                "chart_metric_label": "相对中性基线回放平均候选 vs 暂缓差值变化",
                "replay_ready": bool(include_replay_review),
            },
            "interpretation": {
                "overall_text": overall_text,
                "posterior_text": posterior_text,
                "replay_text": replay_text,
                "coverage_text": "当前规则复核仍处于样本较少或结果不可比阶段。",
                "caution_text": "规则复核只用于比较透明规则变体是否真的改善后验与回放读数，不构成自动优化或投资建议。",
            },
        }

    def _safe_delta(current_value, baseline_value):
        if pd.isna(current_value) or pd.isna(baseline_value):
            return pd.NA
        return current_value - baseline_value

    def _safe_ratio(numerator, denominator):
        if denominator is None or denominator == 0 or pd.isna(denominator):
            return pd.NA
        return numerator / denominator

    def _build_horizon_bias_label(summary_row):
        horizon_pairs = [
            (5, summary_row.get("5日候选池平均后续收益", pd.NA)),
            (10, summary_row.get("10日候选池平均后续收益", pd.NA)),
            (20, summary_row.get("20日候选池平均后续收益", pd.NA)),
        ]
        valid_pairs = [
            (horizon, value)
            for horizon, value in horizon_pairs
            if not pd.isna(value)
        ]
        if len(valid_pairs) < 2:
            return "窗口证据不足"
        best_horizon, best_value = max(valid_pairs, key=lambda item: item[1])
        worst_horizon, worst_value = min(valid_pairs, key=lambda item: item[1])
        if best_horizon == 5 and best_value > 0 and worst_horizon == 20:
            return "更偏短期窗口"
        if best_horizon == 20 and best_value > 0:
            return "更偏延伸窗口"
        if any(value > 0 for _, value in valid_pairs) and any(value <= 0 for _, value in valid_pairs):
            return "窗口读数分化"
        return "窗口表现相近"

    def _build_rule_gain_label(row):
        if row.get("规则设定") == DEFAULT_CANDIDATE_RULE_PRESET:
            return "当前基线"

        posterior_gain = row.get("相对中性基线后验变化", pd.NA)
        replay_gain = row.get("相对中性基线回放变化", pd.NA)
        replay_hit_gain = row.get("相对中性基线命中率变化", pd.NA)
        coverage_delta = row.get("相对中性基线有效回放日期变化", pd.NA)

        posterior_supported = not pd.isna(posterior_gain) and posterior_gain > 0.01
        replay_supported = (
            not pd.isna(replay_gain)
            and replay_gain > 0.005
            and (pd.isna(replay_hit_gain) or replay_hit_gain >= -0.05)
        )
        coverage_dropped = not pd.isna(coverage_delta) and coverage_delta <= -2

        if posterior_supported and replay_supported and not coverage_dropped:
            return "后验与回放双重支持"
        if posterior_supported and not replay_supported:
            return "仅静态后验支持"
        if replay_supported and not posterior_supported:
            return "仅回放局部支持"
        if coverage_dropped and not posterior_supported and not replay_supported:
            return "覆盖下降但质量未提升"
        if pd.isna(posterior_gain) and pd.isna(replay_gain):
            return "样本有限 / 暂不可比"
        return "未显示明显增益"

    if not isinstance(calibration_summary_df, pd.DataFrame) or calibration_summary_df.empty:
        return _empty_result(
            "当前规则复核还没有可用的后验基础表，先刷新后验与规则研究。",
            "完成规则校准后，这里会直接对照不同规则变体的候选分层与人工复核后验结果。",
            "运行滚动回放后，这里会补充不同规则在多个历史研究日上的复核读法。",
        )

    total_count = min(len(ticker_list), MAX_CROSS_SECTIONAL_TICKERS)
    rule_settings = build_candidate_rule_settings(total_count, current_rule_config)
    rule_metadata_map = {
        setting["规则设定"]: setting["规则配置"]
        for setting in rule_settings
    }

    summary_df = calibration_summary_df.copy()
    if "规则说明" not in summary_df.columns:
        summary_df["规则说明"] = summary_df["规则设定"].map(
            lambda rule_name: rule_metadata_map.get(rule_name, {}).get(
                "preset_summary",
                "当前规则用于透明比较候选分层、人工复核门和风险闸门。",
            )
        )
    summary_df["窗口偏向读法"] = summary_df.apply(_build_horizon_bias_label, axis=1)

    replay_rows = []
    if include_replay_review and ticker_list:
        for setting in rule_settings:
            rule_name = setting["规则设定"]
            rule_config = setting["规则配置"]
            replay_prepared = build_candidate_workflow_replay(
                data_source,
                uploaded_df,
                ticker_list,
                start_date,
                end_date,
                primary_model_name,
                primary_strategy_mode,
                primary_strategy_label,
                trade_cost_rate,
                slippage_rate,
                robustness_window_count,
                validation_mode,
                feature_columns,
                selected_ranking_metric,
                ranking_sort_ascending,
                rule_name,
                rule_config,
                replay_step=replay_step,
                horizons=horizons,
                max_replay_dates=max_replay_dates,
            )
            timeline_df = replay_prepared.get("timeline_df", pd.DataFrame())
            evidence_metrics = replay_prepared.get("evidence_metrics", {})
            scorecard_metrics = replay_prepared.get("scorecard_metrics", {})
            scorecard_interpretation = replay_prepared.get("scorecard_interpretation", {})

            effective_posterior_date_count = int(
                replay_prepared.get("metrics", {}).get("effective_posterior_date_count", 0)
            )
            positive_gap_date_count = (
                int((timeline_df["10日候选 vs 暂缓差值"] > 0).sum())
                if not timeline_df.empty and "10日候选 vs 暂缓差值" in timeline_df.columns
                else 0
            )
            replay_rows.append(
                {
                    "规则设定": rule_name,
                    "有效回放日期数": effective_posterior_date_count,
                    "正后验差值日期数": positive_gap_date_count,
                    "回放命中率": _safe_ratio(positive_gap_date_count, effective_posterior_date_count),
                    "回放平均候选池股票数": (
                        timeline_df["候选池股票数"].mean()
                        if not timeline_df.empty and "候选池股票数" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均可人工复核数": (
                        timeline_df["可人工复核数"].mean()
                        if not timeline_df.empty and "可人工复核数" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均10日候选池平均后续收益": (
                        timeline_df["10日候选池平均后续收益"].mean()
                        if not timeline_df.empty and "10日候选池平均后续收益" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均候选 vs 暂缓差值": (
                        timeline_df["10日候选 vs 暂缓差值"].mean()
                        if not timeline_df.empty and "10日候选 vs 暂缓差值" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放平均人工复核 vs 暂缓差值": (
                        timeline_df["10日人工复核 vs 暂缓差值"].mean()
                        if not timeline_df.empty and "10日人工复核 vs 暂缓差值" in timeline_df.columns
                        else pd.NA
                    ),
                    "回放最佳窗口": scorecard_metrics.get("best_horizon_label", "当前无可比较窗口"),
                    "回放证据等级": evidence_metrics.get("overall_label", "证据偏弱"),
                    "回放后验读数": scorecard_metrics.get("effectiveness_label", "当前工作流后验证据仍有限"),
                    "回放复核说明": scorecard_interpretation.get(
                        "overall_text",
                        "当前规则回放复核结果仍有限。",
                    ),
                }
            )

    replay_summary_df = pd.DataFrame(replay_rows)
    if replay_summary_df.empty:
        for column_name in [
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
            "回放复核说明",
        ]:
            summary_df[column_name] = pd.NA
    else:
        summary_df = summary_df.merge(replay_summary_df, on="规则设定", how="left")

    baseline_row = summary_df[summary_df["规则设定"] == DEFAULT_CANDIDATE_RULE_PRESET]
    baseline_candidate_gap = (
        baseline_row["10日候选 vs 暂缓差值"].iloc[0]
        if not baseline_row.empty
        else pd.NA
    )
    baseline_review_gap = (
        baseline_row["10日人工复核 vs 暂缓差值"].iloc[0]
        if not baseline_row.empty
        else pd.NA
    )
    baseline_replay_gap = (
        baseline_row["回放平均候选 vs 暂缓差值"].iloc[0]
        if not baseline_row.empty and "回放平均候选 vs 暂缓差值" in baseline_row.columns
        else pd.NA
    )
    baseline_replay_hit_ratio = (
        baseline_row["回放命中率"].iloc[0]
        if not baseline_row.empty and "回放命中率" in baseline_row.columns
        else pd.NA
    )
    baseline_replay_date_count = (
        baseline_row["有效回放日期数"].iloc[0]
        if not baseline_row.empty and "有效回放日期数" in baseline_row.columns
        else pd.NA
    )

    summary_df["相对中性基线后验变化"] = summary_df["10日候选 vs 暂缓差值"].map(
        lambda value: _safe_delta(value, baseline_candidate_gap)
    )
    summary_df["相对中性基线人工复核变化"] = summary_df["10日人工复核 vs 暂缓差值"].map(
        lambda value: _safe_delta(value, baseline_review_gap)
    )
    summary_df["相对中性基线回放变化"] = summary_df["回放平均候选 vs 暂缓差值"].map(
        lambda value: _safe_delta(value, baseline_replay_gap)
    )
    summary_df["相对中性基线命中率变化"] = summary_df["回放命中率"].map(
        lambda value: _safe_delta(value, baseline_replay_hit_ratio)
    )
    summary_df["相对中性基线有效回放日期变化"] = summary_df["有效回放日期数"].map(
        lambda value: _safe_delta(value, baseline_replay_date_count)
    )
    summary_df["规则增益结论"] = summary_df.apply(_build_rule_gain_label, axis=1)

    posterior_supported_rule_count = int(
        (
            (summary_df["规则设定"] != DEFAULT_CANDIDATE_RULE_PRESET)
            & (summary_df["相对中性基线后验变化"].fillna(-999) > 0.01)
        ).sum()
    )
    replay_supported_rule_count = int(
        (
            (summary_df["规则设定"] != DEFAULT_CANDIDATE_RULE_PRESET)
            & (summary_df["相对中性基线回放变化"].fillna(-999) > 0.005)
        ).sum()
    )

    prioritized_labels = [
        "后验与回放双重支持",
        "仅静态后验支持",
        "仅回放局部支持",
        "未显示明显增益",
        "覆盖下降但质量未提升",
        "样本有限 / 暂不可比",
        "当前基线",
    ]
    label_rank_map = {
        label: index for index, label in enumerate(prioritized_labels)
    }
    summary_df["_gain_rank"] = summary_df["规则增益结论"].map(
        lambda label: label_rank_map.get(label, len(label_rank_map))
    )
    summary_df["_posterior_rank"] = summary_df["相对中性基线后验变化"].fillna(-999.0)
    summary_df["_replay_rank"] = summary_df["相对中性基线回放变化"].fillna(-999.0)
    summary_df["_hit_rank"] = summary_df["相对中性基线命中率变化"].fillna(-999.0)
    leading_df = summary_df.sort_values(
        ["_gain_rank", "_replay_rank", "_posterior_rank", "_hit_rank"],
        ascending=[True, False, False, False],
    ).copy()
    leading_rule = leading_df.iloc[0]["规则设定"] if not leading_df.empty else None
    leading_label = leading_df.iloc[0]["规则增益结论"] if not leading_df.empty else "当前无可复核结果"
    chart_metric_label = (
        "相对中性基线回放平均候选 vs 暂缓差值变化"
        if include_replay_review and summary_df["相对中性基线回放变化"].notna().any()
        else "相对中性基线10日候选 vs 暂缓差值变化"
    )
    chart_metric_key = (
        "相对中性基线回放变化"
        if chart_metric_label == "相对中性基线回放平均候选 vs 暂缓差值变化"
        else "相对中性基线后验变化"
    )
    chart_df = summary_df[summary_df[chart_metric_key].notna()].copy()
    chart_df["图指标"] = chart_df[chart_metric_key]
    chart_df["图指标标签"] = chart_df["图指标"].map(lambda value: f"{value:.2%}")
    chart_df = chart_df.sort_values("图指标", ascending=True).reset_index(drop=True)

    summary_display_df = summary_df.copy()
    for column in [
        "5日候选池平均后续收益",
        "10日候选池平均后续收益",
        "20日候选池平均后续收益",
        "5日候选池正收益率",
        "10日候选池正收益率",
        "20日候选池正收益率",
        "10日可人工复核平均后续收益",
        "10日可人工复核正收益率",
        "10日候选 vs 观察差值",
        "10日候选 vs 暂缓差值",
        "10日人工复核 vs 暂缓差值",
        "回放命中率",
        "回放平均10日候选池平均后续收益",
        "回放平均候选 vs 暂缓差值",
        "回放平均人工复核 vs 暂缓差值",
        "相对中性基线后验变化",
        "相对中性基线人工复核变化",
        "相对中性基线回放变化",
        "相对中性基线命中率变化",
    ]:
        if column in summary_display_df.columns:
            summary_display_df[column] = summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )
    for column in [
        "回放平均候选池股票数",
        "回放平均可人工复核数",
    ]:
        if column in summary_display_df.columns:
            summary_display_df[column] = summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.1f}"
            )
    for column in [
        "候选池股票数",
        "观察池股票数",
        "暂不考虑股票数",
        "可人工复核数",
        "需谨慎复核数",
        "当前暂缓数",
        "有效回放日期数",
        "正后验差值日期数",
        "相对中性基线有效回放日期变化",
    ]:
        if column in summary_display_df.columns:
            summary_display_df[column] = summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else int(value)
            )

    replay_summary_display_df = replay_summary_df.copy()
    if not replay_summary_display_df.empty:
        for column in [
            "回放命中率",
            "回放平均10日候选池平均后续收益",
            "回放平均候选 vs 暂缓差值",
            "回放平均人工复核 vs 暂缓差值",
        ]:
            replay_summary_display_df[column] = replay_summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.2%}"
            )
        for column in ["回放平均候选池股票数", "回放平均可人工复核数"]:
            replay_summary_display_df[column] = replay_summary_display_df[column].map(
                lambda value: "-" if pd.isna(value) else f"{value:.1f}"
            )

    non_baseline_df = summary_df[summary_df["规则设定"] != DEFAULT_CANDIDATE_RULE_PRESET].copy()
    dual_supported_df = non_baseline_df[
        non_baseline_df["规则增益结论"] == "后验与回放双重支持"
    ]
    posterior_supported_df = non_baseline_df[
        non_baseline_df["规则增益结论"].isin(["后验与回放双重支持", "仅静态后验支持"])
    ]
    replay_supported_df = non_baseline_df[
        non_baseline_df["规则增益结论"].isin(["后验与回放双重支持", "仅回放局部支持"])
    ]
    weak_rule_df = non_baseline_df[
        non_baseline_df["规则增益结论"].isin(["未显示明显增益", "覆盖下降但质量未提升"])
    ]
    short_term_df = non_baseline_df[
        non_baseline_df["窗口偏向读法"] == "更偏短期窗口"
    ]
    long_term_df = non_baseline_df[
        non_baseline_df["窗口偏向读法"] == "更偏延伸窗口"
    ]

    if not dual_supported_df.empty:
        dual_rule_names = "、".join(dual_supported_df["规则设定"].tolist()[:3])
        overall_text = (
            f"相对中性基线，当前更值得继续观察的新增规则主要是 {dual_rule_names}；"
            " 它们同时显示出更清楚的静态后验分层，而且回放复核也没有明显削弱这种优势。"
        )
    elif not posterior_supported_df.empty or not replay_supported_df.empty:
        support_names = (
            posterior_supported_df["规则设定"].tolist()
            if not posterior_supported_df.empty
            else replay_supported_df["规则设定"].tolist()
        )
        overall_text = (
            f"当前只有 { '、'.join(support_names[:3]) } 显示出一定局部支持，"
            "但增益更多停留在单侧证据上，还不足以直接判断这些新增规则已经稳定优于基线。"
        )
    else:
        overall_text = (
            "当前新增规则相对中性基线还没有显示出明确增益，"
            "这更像是在提醒：规则层变复杂了，但后验质量和回放有效性未必同步提高。"
        )

    if not posterior_supported_df.empty:
        posterior_text = (
            f"静态后验层面，{ '、'.join(posterior_supported_df['规则设定'].tolist()[:3]) } "
            "相对更容易拉开候选层与低层差值；如果表里同时看到候选覆盖明显缩小，就应继续核对这种提升是不是主要来自筛得更少。"
        )
    else:
        posterior_text = (
            "静态后验层面，当前没有新增规则相对中性基线稳定拉开更高的候选层后验差值，"
            "说明新增规则未必真的改善了当前样本下的分层质量。"
        )

    if include_replay_review:
        if not replay_supported_df.empty:
            replay_text = (
                f"回放复核层面，{ '、'.join(replay_supported_df['规则设定'].tolist()[:3]) } "
                "在多个历史研究日里显示出一定正差值支持；但如果证据等级仍偏弱，就更应把它理解为“局部可继续观察”，而不是已经被证明有效。"
            )
        else:
            replay_text = (
                "回放复核层面，当前没有新增规则在多个历史研究日上显示出稳定更好的候选层差值，"
                "说明不少新增规则可能只是在静态样本里看起来更强，回放支持仍偏弱。"
            )
    else:
        replay_text = "当前还没有运行规则回放复核；先运行滚动回放后，这里才会判断新增规则是否在多个历史研究日里也真的有帮助。"

    coverage_parts = []
    if not weak_rule_df.empty:
        coverage_parts.append(
            f"{ '、'.join(weak_rule_df['规则设定'].tolist()[:3]) } 当前更像是覆盖下降但质量未明显提升，或新增规则并未带来实质改善。"
        )
    if not short_term_df.empty:
        coverage_parts.append(
            f"{ '、'.join(short_term_df['规则设定'].tolist()[:3]) } 更像只在短期窗口里略有帮助。"
        )
    if not long_term_df.empty:
        coverage_parts.append(
            f"{ '、'.join(long_term_df['规则设定'].tolist()[:3]) } 更像偏向较长后验窗口。"
        )
    coverage_text = " ".join(coverage_parts) if coverage_parts else "当前不同规则的窗口表现和覆盖变化暂时没有形成特别鲜明的额外差异。"

    summary_df = summary_df.drop(columns=["_gain_rank", "_posterior_rank", "_replay_rank", "_hit_rank"])

    return {
        "summary_df": summary_df,
        "summary_display_df": summary_display_df,
        "replay_summary_df": replay_summary_df,
        "replay_summary_display_df": replay_summary_display_df,
        "chart_df": chart_df,
        "metrics": {
            "rule_count": int(summary_df["规则设定"].nunique()),
            "posterior_supported_rule_count": posterior_supported_rule_count,
            "replay_supported_rule_count": replay_supported_rule_count,
            "leading_rule": leading_rule,
            "leading_label": leading_label,
            "chart_metric_label": chart_metric_label,
            "replay_ready": bool(include_replay_review),
        },
        "interpretation": {
            "overall_text": overall_text,
            "posterior_text": posterior_text,
            "replay_text": replay_text,
            "coverage_text": coverage_text,
            "caution_text": "规则复核只用于检查新增规则是否真的改善候选质量、人工复核价值和回放后验支持；如果读数弱、混合或样本有限，就应如实理解为“当前没有证明它更好”，不构成投资建议。",
        },
    }


def build_feature_research_configurations(selected_feature_groups):
    normalized_groups = normalize_feature_group_selection(selected_feature_groups)
    ordered_groups = [
        group_name for group_name in FEATURE_GROUPS.keys() if group_name in normalized_groups
    ]

    if not ordered_groups:
        return []

    configuration_candidates = []
    ordered_index_map = {
        group_name: index for index, group_name in enumerate(ordered_groups)
    }

    for group_name in ordered_groups:
        configuration_candidates.append((f"只用{group_name}", [group_name]))

    anchor_groups = ["趋势类", "收益率 / 动量类"]
    for anchor_group in anchor_groups:
        if anchor_group not in ordered_groups:
            continue
        for group_name in ordered_groups:
            if group_name == anchor_group:
                continue
            pair_groups = sorted(
                [anchor_group, group_name],
                key=lambda item: ordered_index_map.get(item, 0),
            )
            configuration_candidates.append(
                (f"{pair_groups[0]} + {pair_groups[1]}", pair_groups)
            )

    if {"收益率 / 动量类", "价格位置类"}.issubset(set(ordered_groups)):
        configuration_candidates.append(
            (
                "收益率 / 动量类 + 价格位置类",
                ["收益率 / 动量类", "价格位置类"],
            )
        )

    if {"波动率类", "成交量 / 活跃度类"}.issubset(set(ordered_groups)):
        configuration_candidates.append(
            (
                "波动率类 + 成交量 / 活跃度类",
                ["波动率类", "成交量 / 活跃度类"],
            )
        )

    if len(ordered_groups) > 1:
        configuration_candidates.append(("全部特征", ordered_groups))

    unique_configurations = []
    seen_group_keys = set()
    for config_name, group_list in configuration_candidates:
        group_key = tuple(group_list)
        if group_key in seen_group_keys:
            continue
        seen_group_keys.add(group_key)
        unique_configurations.append((config_name, group_list))

    return unique_configurations


@st.cache_data(show_spinner=False)
def get_filtered_stock_dataframe(
    data_source,
    ticker,
    start_date,
    end_date,
    uploaded_df=None,
):
    filtered_df = get_filtered_market_dataframe(
        data_source,
        ticker,
        start_date,
        end_date,
        uploaded_df=uploaded_df,
    )
    if filtered_df.empty:
        return pd.DataFrame()
    return filtered_df[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()


@st.cache_data(show_spinner=False)
def run_primary_stock_analysis(
    data_source,
    ticker,
    start_date,
    end_date,
    feature_columns,
    uploaded_df=None,
):
    overall_start = time.perf_counter()
    data_loading_start = time.perf_counter()
    stock_df = get_filtered_stock_dataframe(
        data_source,
        ticker,
        start_date,
        end_date,
        uploaded_df,
    )
    data_loading_seconds = round(time.perf_counter() - data_loading_start, 3)

    def _build_analysis_performance(
        feature_preparation_seconds=0.0,
        model_preparation_seconds=0.0,
        model_execution_seconds=0.0,
    ):
        return {
            "data_loading_seconds": data_loading_seconds,
            "feature_preparation_seconds": round(feature_preparation_seconds, 3),
            "model_preparation_seconds": round(model_preparation_seconds, 3),
            "model_execution_seconds": round(model_execution_seconds, 3),
            "total_seconds": round(time.perf_counter() - overall_start, 3),
        }

    if stock_df.empty:
        return {
            "status": "empty_data",
            "message": "当前没有可用于分析的股票数据。",
            "performance": _build_analysis_performance(),
        }

    raw_row_count = len(stock_df)
    feature_preparation_start = time.perf_counter()
    feature_df = add_features(stock_df)
    feature_preparation_seconds = time.perf_counter() - feature_preparation_start
    model_preparation_start = time.perf_counter()
    X, y, model_df = prepare_model_data(feature_df, feature_cols=feature_columns)
    model_preparation_seconds = time.perf_counter() - model_preparation_start
    modeling_row_count = len(X)

    if len(X) < 10:
        return {
            "status": "insufficient_samples",
            "message": "样本数量过少，暂时无法训练模型。",
            "raw_row_count": raw_row_count,
            "modeling_row_count": modeling_row_count,
            "stock_df": stock_df,
            "feature_df": feature_df,
            "X": X,
            "y": y,
            "model_df": model_df,
            "performance": _build_analysis_performance(
                feature_preparation_seconds=feature_preparation_seconds,
                model_preparation_seconds=model_preparation_seconds,
            ),
        }

    model_execution_start = time.perf_counter()
    model_results = train_model(X, y)
    model_execution_seconds = time.perf_counter() - model_execution_start
    if not model_results:
        return {
            "status": "training_unavailable",
            "message": "样本数量或标签分布不足，暂时无法稳定训练模型。",
            "raw_row_count": raw_row_count,
            "modeling_row_count": modeling_row_count,
            "stock_df": stock_df,
            "feature_df": feature_df,
            "X": X,
            "y": y,
            "model_df": model_df,
            "performance": _build_analysis_performance(
                feature_preparation_seconds=feature_preparation_seconds,
                model_preparation_seconds=model_preparation_seconds,
                model_execution_seconds=model_execution_seconds,
            ),
        }

    split_idx = int(len(X) * 0.8)

    return {
        "status": "ok",
        "stock_df": stock_df,
        "feature_df": feature_df,
        "X": X,
        "y": y,
        "model_df": model_df,
        "model_results": model_results,
        "raw_row_count": raw_row_count,
        "modeling_row_count": modeling_row_count,
        "split_idx": split_idx,
        "train_size": split_idx,
        "test_size": len(X) - split_idx,
        "up_count": int((y == 1).sum()),
        "down_count": int((y == 0).sum()),
        "total_count": len(y),
        "performance": _build_analysis_performance(
            feature_preparation_seconds=feature_preparation_seconds,
            model_preparation_seconds=model_preparation_seconds,
            model_execution_seconds=model_execution_seconds,
        ),
    }


def build_strategy_backtest(validation_df, strategy_mode, trade_cost_rate=0.0, slippage_rate=0.0):
    backtest_df = validation_df.copy()

    if strategy_mode == "long_flat":
        backtest_df["信号"] = backtest_df["预测方向"].map({"上涨": 1, "下跌": 0}).astype(int)
        backtest_df["策略方向"] = backtest_df["信号"].map({1: "做多", 0: "空仓"})
    elif strategy_mode == "long_short":
        backtest_df["信号"] = backtest_df["预测方向"].map({"上涨": 1, "下跌": -1}).astype(int)
        backtest_df["策略方向"] = backtest_df["信号"].map({1: "做多", -1: "做空"})
    else:
        raise ValueError("Unsupported strategy mode")

    backtest_df["下一期收益率"] = (
        pd.to_numeric(backtest_df["next_close"], errors="coerce")
        / pd.to_numeric(backtest_df["Close"], errors="coerce")
        - 1
    )
    previous_signal = backtest_df["信号"].shift(1, fill_value=0)
    backtest_df["信号变动幅度"] = (backtest_df["信号"] - previous_signal).abs()
    backtest_df["交易成本率"] = backtest_df["信号变动幅度"] * trade_cost_rate
    backtest_df["滑点率"] = backtest_df["信号变动幅度"] * slippage_rate
    backtest_df["总摩擦率"] = backtest_df["交易成本率"] + backtest_df["滑点率"]
    backtest_df["成本前策略收益率"] = backtest_df["信号"] * backtest_df["下一期收益率"]
    backtest_df["策略收益率"] = backtest_df["成本前策略收益率"]
    backtest_df["成本后策略收益率"] = backtest_df["成本前策略收益率"] - backtest_df["总摩擦率"]
    backtest_df["基准收益率"] = backtest_df["下一期收益率"]
    backtest_df["策略累计收益"] = (1 + backtest_df["策略收益率"]).cumprod() - 1
    backtest_df["成本后策略累计收益"] = (1 + backtest_df["成本后策略收益率"]).cumprod() - 1
    backtest_df["基准累计收益"] = (1 + backtest_df["基准收益率"]).cumprod() - 1

    strategy_nav = 1 + backtest_df["策略累计收益"]
    strategy_drawdown = strategy_nav / strategy_nav.cummax() - 1
    after_cost_nav = 1 + backtest_df["成本后策略累计收益"]
    after_cost_drawdown = after_cost_nav / after_cost_nav.cummax() - 1
    signal_series = backtest_df["信号"]
    signal_switch_count = int(signal_series.ne(signal_series.shift()).sum() - 1) if len(signal_series) > 0 else 0
    trade_event_count = int((backtest_df["信号变动幅度"] > 0).sum())

    holding_lengths = []
    current_holding_length = 0
    previous_signal = 0

    for signal in signal_series:
        if signal == 0:
            if current_holding_length > 0:
                holding_lengths.append(current_holding_length)
                current_holding_length = 0
        else:
            if signal == previous_signal and current_holding_length > 0:
                current_holding_length += 1
            else:
                if current_holding_length > 0:
                    holding_lengths.append(current_holding_length)
                current_holding_length = 1
        previous_signal = signal

    if current_holding_length > 0:
        holding_lengths.append(current_holding_length)

    average_holding_duration = (
        sum(holding_lengths) / len(holding_lengths) if holding_lengths else 0
    )

    metrics = {
        "策略累计收益": backtest_df["策略累计收益"].iloc[-1],
        "成本后策略累计收益": backtest_df["成本后策略累计收益"].iloc[-1],
        "基准累计收益": backtest_df["基准累计收益"].iloc[-1],
        "超额收益": backtest_df["策略累计收益"].iloc[-1] - backtest_df["基准累计收益"].iloc[-1],
        "成本后超额收益": backtest_df["成本后策略累计收益"].iloc[-1] - backtest_df["基准累计收益"].iloc[-1],
        "成本侵蚀": backtest_df["策略累计收益"].iloc[-1] - backtest_df["成本后策略累计收益"].iloc[-1],
        "最大回撤": strategy_drawdown.min(),
        "成本后最大回撤": after_cost_drawdown.min(),
        "方向判断胜率": (backtest_df["结果"] == "正确").mean(),
        "做多次数": int((backtest_df["信号"] == 1).sum()),
        "做空次数": int((backtest_df["信号"] == -1).sum()),
        "空仓次数": int((backtest_df["信号"] == 0).sum()),
        "做多占比": (backtest_df["信号"] == 1).mean(),
        "做空占比": (backtest_df["信号"] == -1).mean(),
        "空仓占比": (backtest_df["信号"] == 0).mean(),
        "信号切换次数": signal_switch_count,
        "交易事件次数": trade_event_count,
        "平均连续持仓期": average_holding_duration,
        "单次交易成本率": trade_cost_rate,
        "单次滑点率": slippage_rate,
    }

    return backtest_df, metrics


def build_validation_dataframe(model_df, split_idx, validation_result):
    validation_df = model_df.iloc[split_idx:].copy().reset_index(drop=True)
    validation_df = validation_df.iloc[: len(validation_result["test_actual"])].copy()
    validation_df["真实方向"] = [
        "上涨" if value == 1 else "下跌"
        for value in validation_result["test_actual"]
    ]
    validation_df["预测方向"] = [
        "上涨" if value == 1 else "下跌"
        for value in validation_result["test_predictions"]
    ]
    validation_df["结果"] = [
        "正确" if actual == predicted else "错误"
        for actual, predicted in zip(
            validation_result["test_actual"],
            validation_result["test_predictions"],
        )
    ]
    validation_df["正确性数值"] = [
        1 if actual == predicted else 0
        for actual, predicted in zip(
            validation_result["test_actual"],
            validation_result["test_predictions"],
        )
    ]
    validation_df["累计正确率"] = (
        validation_df["正确性数值"].cumsum()
        / pd.Series(range(1, len(validation_df) + 1))
    )
    return validation_df


@st.cache_data(show_spinner=False)
def build_robustness_summary(
    model_df,
    model_name,
    strategy_mode,
    requested_windows,
    validation_mode,
    trade_cost_rate,
    slippage_rate,
    feature_columns=None,
):
    feature_columns = feature_columns or FEATURE_COLUMNS
    min_window_size = 40

    if validation_mode != "固定滚动窗口":
        return pd.DataFrame(), {"message": "当前仅支持固定滚动窗口。"}

    if len(model_df) < min_window_size:
        return pd.DataFrame(), {
            "message": f"可建模样本数至少需要 {min_window_size} 条，当前样本不足，暂时无法做多窗口稳健性验证。"
        }

    window_size = max(min_window_size, int(len(model_df) * 0.5))
    window_size = min(window_size, len(model_df))
    max_start = len(model_df) - window_size

    if requested_windows <= 1 or max_start == 0:
        start_indices = [0]
    else:
        raw_positions = [
            int(round(index * max_start / (requested_windows - 1)))
            for index in range(requested_windows)
        ]
        start_indices = []
        for position in raw_positions:
            if not start_indices or position > start_indices[-1]:
                start_indices.append(position)

    summary_rows = []

    for window_number, start_index in enumerate(start_indices, start=1):
        window_df = model_df.iloc[start_index : start_index + window_size].copy().reset_index(drop=True)
        window_X = window_df[feature_columns].copy()
        window_y = window_df["target"].astype(int).copy()
        window_results = train_model(window_X, window_y, selected_models=[model_name])

        if not window_results or model_name not in window_results:
            continue

        validation_result = window_results[model_name]
        split_idx = int(len(window_X) * 0.8)
        window_validation_df = build_validation_dataframe(window_df, split_idx, validation_result)

        if window_validation_df.empty:
            continue

        window_backtest_df, window_metrics = build_strategy_backtest(
            window_validation_df,
            strategy_mode,
            trade_cost_rate,
            slippage_rate,
        )

        if window_backtest_df.empty:
            continue

        summary_rows.append(
            {
                "窗口编号": f"窗口 {window_number}",
                "开始日期": pd.to_datetime(window_validation_df["Date"]).min(),
                "结束日期": pd.to_datetime(window_validation_df["Date"]).max(),
                "成本前策略累计收益": window_metrics["策略累计收益"],
                "成本后策略累计收益": window_metrics["成本后策略累计收益"],
                "基准累计收益": window_metrics["基准累计收益"],
                "成本后超额收益": window_metrics["成本后超额收益"],
                "成本后最大回撤": window_metrics["成本后最大回撤"],
                "胜率": window_metrics["方向判断胜率"],
                "测试样本数": len(window_validation_df),
            }
        )

    robustness_df = pd.DataFrame(summary_rows)

    if robustness_df.empty:
        return pd.DataFrame(), {
            "message": "当前数据样本不足，或部分窗口在训练期内无法形成稳定的双类别标签，所以暂时无法得到多窗口稳健性结果。"
        }

    robustness_df["开始日期"] = pd.to_datetime(robustness_df["开始日期"])
    robustness_df["结束日期"] = pd.to_datetime(robustness_df["结束日期"])

    return robustness_df, {
        "window_size": window_size,
        "window_count": len(robustness_df),
    }


@st.cache_data(show_spinner=False)
def build_model_research_overview(
    model_df,
    model_results,
    split_idx,
    strategy_mode,
    trade_cost_rate,
    slippage_rate,
    robustness_window_count,
    validation_mode,
    feature_columns=None,
):
    feature_columns = feature_columns or FEATURE_COLUMNS
    overview_rows = []

    for model_name in MODEL_NAMES:
        if model_name not in model_results:
            continue

        validation_result = model_results[model_name]
        validation_df = build_validation_dataframe(model_df, split_idx, validation_result)
        if validation_df.empty:
            continue

        _, backtest_metrics = build_strategy_backtest(
            validation_df,
            strategy_mode,
            trade_cost_rate,
            slippage_rate,
        )
        robustness_df, _ = build_robustness_summary(
            model_df,
            model_name,
            strategy_mode,
            robustness_window_count,
            validation_mode,
            trade_cost_rate,
            slippage_rate,
            feature_columns,
        )

        if robustness_df.empty:
            positive_window_count = pd.NA
            mean_window_excess = pd.NA
        else:
            positive_window_count = int((robustness_df["成本后超额收益"] > 0).sum())
            mean_window_excess = robustness_df["成本后超额收益"].mean()

        overview_rows.append(
            {
                "模型": model_name,
                "Accuracy": validation_result["accuracy"],
                "Precision": validation_result["precision"],
                "Recall": validation_result["recall"],
                "F1": validation_result["f1"],
                "成本后策略累计收益": backtest_metrics["成本后策略累计收益"],
                "成本后超额收益": backtest_metrics["成本后超额收益"],
                "成本后最大回撤": backtest_metrics["成本后最大回撤"],
                "胜率": backtest_metrics["方向判断胜率"],
                "正超额窗口数": positive_window_count,
                "平均超额收益": mean_window_excess,
            }
        )

    return pd.DataFrame(overview_rows)


@st.cache_data(show_spinner=False)
def build_experiment_summary(
    model_df,
    model_results,
    split_idx,
    strategy_labels,
    model_names,
    cost_labels,
    window_counts,
    validation_mode,
    feature_columns=None,
):
    feature_columns = feature_columns or FEATURE_COLUMNS
    if not strategy_labels or not model_names or not cost_labels or not window_counts:
        return pd.DataFrame(), {"message": "请至少为每个实验维度选择一个选项。"}

    experiment_combinations = list(product(strategy_labels, model_names, cost_labels, window_counts))
    experiment_meta = {
        "requested_count": len(experiment_combinations),
        "executed_count": 0,
        "truncated": False,
        "message": "",
    }

    if len(experiment_combinations) > MAX_EXPERIMENTS:
        experiment_combinations = experiment_combinations[:MAX_EXPERIMENTS]
        experiment_meta["truncated"] = True
        experiment_meta["message"] = (
            f"当前选择共形成 {experiment_meta['requested_count']} 个实验组合。"
            f" 为保持页面稳定，暂只执行前 {MAX_EXPERIMENTS} 个组合。"
        )

    experiment_rows = []

    for experiment_number, (strategy_label, model_name, cost_label, window_count) in enumerate(
        experiment_combinations, start=1
    ):
        if model_name not in model_results:
            continue

        strategy_mode = "long_short" if strategy_label == "Long/Short" else "long_flat"
        cost_setting = EXPERIMENT_COST_PRESETS[cost_label]
        trade_cost_rate = cost_setting["trade_cost_pct"] / 100
        slippage_rate = cost_setting["slippage_pct"] / 100

        validation_result = model_results[model_name]
        validation_df = build_validation_dataframe(model_df, split_idx, validation_result)
        if validation_df.empty:
            continue

        experiment_backtest_df, experiment_backtest_metrics = build_strategy_backtest(
            validation_df,
            strategy_mode,
            trade_cost_rate,
            slippage_rate,
        )
        if experiment_backtest_df.empty:
            continue

        experiment_robustness_df, _ = build_robustness_summary(
            model_df,
            model_name,
            strategy_mode,
            window_count,
            validation_mode,
            trade_cost_rate,
            slippage_rate,
            feature_columns,
        )

        if experiment_robustness_df.empty:
            robustness_positive_windows = pd.NA
            robustness_mean_excess = pd.NA
        else:
            robustness_positive_windows = int((experiment_robustness_df["成本后超额收益"] > 0).sum())
            robustness_mean_excess = experiment_robustness_df["成本后超额收益"].mean()

        experiment_rows.append(
            {
                "实验编号": f"实验 {experiment_number}",
                "策略模式": strategy_label,
                "主模型": model_name,
                "成本设定": cost_label,
                "窗口数": window_count,
                "成本后策略累计收益": experiment_backtest_metrics["成本后策略累计收益"],
                "成本后超额收益": experiment_backtest_metrics["成本后超额收益"],
                "成本后最大回撤": experiment_backtest_metrics["成本后最大回撤"],
                "胜率": experiment_backtest_metrics["方向判断胜率"],
                "稳健性正超额窗口数": robustness_positive_windows,
                "平均窗口成本后超额收益": robustness_mean_excess,
            }
        )

    experiment_df = pd.DataFrame(experiment_rows)
    experiment_meta["executed_count"] = len(experiment_df)

    if experiment_df.empty:
        experiment_meta["message"] = "当前实验组合未能形成有效结果，请扩大样本区间或减少实验维度。"

    return experiment_df, experiment_meta


@st.cache_data(show_spinner=False)
def build_feature_research_summary(
    feature_df,
    primary_model_name,
    strategy_mode,
    trade_cost_rate,
    slippage_rate,
    robustness_window_count,
    validation_mode,
    selected_feature_groups,
):
    summary_rows = []
    feature_configurations = build_feature_research_configurations(selected_feature_groups)

    for config_name, group_list in feature_configurations:
        config_feature_columns = get_feature_columns_for_groups(group_list)
        if not config_feature_columns:
            continue

        config_X, config_y, config_model_df = prepare_model_data(
            feature_df, feature_cols=config_feature_columns
        )

        if len(config_X) < 10:
            continue

        config_model_results = train_model(
            config_X,
            config_y,
            selected_models=[primary_model_name],
        )
        if not config_model_results or primary_model_name not in config_model_results:
            continue

        config_split_idx = int(len(config_X) * 0.8)
        validation_result = config_model_results[primary_model_name]
        config_validation_df = build_validation_dataframe(
            config_model_df, config_split_idx, validation_result
        )

        if config_validation_df.empty:
            continue

        _, backtest_metrics = build_strategy_backtest(
            config_validation_df,
            strategy_mode,
            trade_cost_rate,
            slippage_rate,
        )

        robustness_df, _ = build_robustness_summary(
            config_model_df,
            primary_model_name,
            strategy_mode,
            robustness_window_count,
            validation_mode,
            trade_cost_rate,
            slippage_rate,
            config_feature_columns,
        )

        if robustness_df.empty:
            positive_window_count = pd.NA
            mean_window_excess = pd.NA
        else:
            positive_window_count = int((robustness_df["成本后超额收益"] > 0).sum())
            mean_window_excess = robustness_df["成本后超额收益"].mean()

        summary_rows.append(
            {
                "配置名称": config_name,
                "使用的特征组": " + ".join(group_list),
                "使用的特征列": "、".join(config_feature_columns),
                "Accuracy": validation_result["accuracy"],
                "Precision": validation_result["precision"],
                "Recall": validation_result["recall"],
                "F1": validation_result["f1"],
                "成本后策略累计收益": backtest_metrics["成本后策略累计收益"],
                "成本后超额收益": backtest_metrics["成本后超额收益"],
                "成本后最大回撤": backtest_metrics["成本后最大回撤"],
                "胜率": backtest_metrics["方向判断胜率"],
                "正超额窗口数": positive_window_count,
                "平均超额收益": mean_window_excess,
            }
        )

    return pd.DataFrame(summary_rows)


def create_empty_workspace_extension_bundle():
    empty_df = pd.DataFrame()
    return {
        "model_research_overview_df": empty_df,
        "feature_research_summary_df": empty_df,
        "experiment_summary_df": empty_df,
        "experiment_meta": {},
        "extension_performance": {},
        "included_layers": {
            "include_model_research": False,
            "include_feature_research": False,
            "include_experiment_research": False,
        },
    }


@st.cache_data(show_spinner=False)
def build_workspace_extension_bundle(
    feature_df,
    model_df,
    model_results,
    split_idx,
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
    include_model_research=False,
    include_feature_research=False,
    include_experiment_research=False,
):
    extension_bundle = create_empty_workspace_extension_bundle()
    extension_bundle["included_layers"] = {
        "include_model_research": bool(include_model_research),
        "include_feature_research": bool(include_feature_research),
        "include_experiment_research": bool(include_experiment_research),
    }
    extension_performance = {}

    if include_model_research:
        model_research_start = time.perf_counter()
        extension_bundle["model_research_overview_df"] = build_model_research_overview(
            model_df,
            model_results,
            split_idx,
            primary_strategy_mode,
            trade_cost_rate,
            slippage_rate,
            robustness_window_count,
            robustness_validation_mode,
            selected_feature_columns,
        )
        extension_performance["model_research_seconds"] = round(
            time.perf_counter() - model_research_start, 3
        )

    if include_feature_research:
        feature_research_start = time.perf_counter()
        extension_bundle["feature_research_summary_df"] = build_feature_research_summary(
            feature_df,
            primary_model_name,
            primary_strategy_mode,
            trade_cost_rate,
            slippage_rate,
            robustness_window_count,
            robustness_validation_mode,
            selected_feature_groups,
        )
        extension_performance["feature_research_seconds"] = round(
            time.perf_counter() - feature_research_start, 3
        )

    if include_experiment_research:
        experiment_research_start = time.perf_counter()
        (
            extension_bundle["experiment_summary_df"],
            extension_bundle["experiment_meta"],
        ) = build_experiment_summary(
            model_df,
            model_results,
            split_idx,
            experiment_strategy_modes,
            experiment_model_names,
            experiment_cost_levels,
            experiment_window_counts,
            robustness_validation_mode,
            selected_feature_columns,
        )
        extension_performance["experiment_research_seconds"] = round(
            time.perf_counter() - experiment_research_start, 3
        )

    extension_bundle["extension_performance"] = extension_performance
    return extension_bundle


@st.cache_data(show_spinner=False)
def build_cross_sectional_summary(
    data_source,
    uploaded_df,
    ticker_list,
    start_date,
    end_date,
    primary_model_name,
    primary_strategy_mode,
    primary_strategy_label,
    trade_cost_rate,
    slippage_rate,
    robustness_window_count,
    validation_mode,
    feature_columns,
    max_tickers=None,
):
    if not ticker_list:
        return pd.DataFrame(), {
            "message": "当前没有可比较的股票代码。",
            "executed_count": 0,
            "compute_seconds": 0.0,
            "average_ticker_seconds": 0.0,
        }

    summary_compute_start = time.perf_counter()
    max_tickers = max_tickers or MAX_CROSS_SECTIONAL_TICKERS
    working_tickers = ticker_list[:max_tickers]
    meta = {
        "requested_count": len(ticker_list),
        "working_count": len(working_tickers),
        "executed_count": 0,
        "truncated": len(ticker_list) > max_tickers,
        "no_data_count": 0,
        "insufficient_sample_count": 0,
        "invalid_output_count": 0,
        "skipped_messages": [],
        "message": "",
        "compute_seconds": 0.0,
        "average_ticker_seconds": 0.0,
    }
    summary_rows = []
    ticker_elapsed_seconds = []

    for ticker in working_tickers:
        ticker_compute_start = time.perf_counter()
        stock_df = get_filtered_stock_dataframe(
            data_source,
            ticker,
            start_date,
            end_date,
            uploaded_df,
        )
        if stock_df.empty:
            meta["no_data_count"] += 1
            meta["skipped_messages"].append(f"{ticker}：当前日期范围内没有可用数据。")
            continue

        stock_df = add_features(stock_df)
        stock_X, stock_y, stock_model_df = prepare_model_data(
            stock_df, feature_cols=feature_columns
        )

        if len(stock_X) < 10:
            meta["insufficient_sample_count"] += 1
            meta["skipped_messages"].append(f"{ticker}：可建模样本过少，暂未纳入横截面对比。")
            continue

        stock_model_results = train_model(
            stock_X,
            stock_y,
            selected_models=[primary_model_name],
        )
        if not stock_model_results or primary_model_name not in stock_model_results:
            meta["invalid_output_count"] += 1
            meta["skipped_messages"].append(f"{ticker}：当前主模型无法形成稳定结果。")
            continue

        stock_split_idx = int(len(stock_X) * 0.8)
        stock_validation_result = stock_model_results[primary_model_name]
        stock_validation_df = build_validation_dataframe(
            stock_model_df,
            stock_split_idx,
            stock_validation_result,
        )
        if stock_validation_df.empty:
            meta["invalid_output_count"] += 1
            meta["skipped_messages"].append(f"{ticker}：测试期验证结果为空。")
            continue

        _, stock_backtest_metrics = build_strategy_backtest(
            stock_validation_df,
            primary_strategy_mode,
            trade_cost_rate,
            slippage_rate,
        )
        stock_robustness_df, _ = build_robustness_summary(
            stock_model_df,
            primary_model_name,
            primary_strategy_mode,
            robustness_window_count,
            validation_mode,
            trade_cost_rate,
            slippage_rate,
            feature_columns,
        )

        if stock_robustness_df.empty:
            positive_window_count = pd.NA
            mean_window_excess = pd.NA
        else:
            positive_window_count = int((stock_robustness_df["成本后超额收益"] > 0).sum())
            mean_window_excess = stock_robustness_df["成本后超额收益"].mean()

        summary_rows.append(
            {
                "股票代码": ticker,
                "模型": primary_model_name,
                "策略": primary_strategy_label,
                "Accuracy": stock_validation_result["accuracy"],
                "F1": stock_validation_result["f1"],
                "成本后策略累计收益": stock_backtest_metrics["成本后策略累计收益"],
                "成本后超额收益": stock_backtest_metrics["成本后超额收益"],
                "成本后最大回撤": stock_backtest_metrics["成本后最大回撤"],
                "胜率": stock_backtest_metrics["方向判断胜率"],
                "正超额窗口数": positive_window_count,
                "平均超额收益": mean_window_excess,
            }
        )
        ticker_elapsed_seconds.append(round(time.perf_counter() - ticker_compute_start, 3))

    summary_df = pd.DataFrame(summary_rows)
    meta["executed_count"] = len(summary_df)
    meta["skipped_count"] = meta["working_count"] - meta["executed_count"]
    meta["compute_seconds"] = round(time.perf_counter() - summary_compute_start, 3)
    meta["average_ticker_seconds"] = round(
        sum(ticker_elapsed_seconds) / len(ticker_elapsed_seconds), 3
    ) if ticker_elapsed_seconds else 0.0

    if summary_df.empty:
        meta["message"] = "当前多股票研究没有形成有效结果，请检查股票代码、样本区间或数据量。"
    else:
        message_parts = []
        if meta["truncated"]:
            message_parts.append(
                f"当前股票池共识别到 {meta['requested_count']} 只股票。为保持批量研究稳定，"
                f" 当前先纳入前 {max_tickers} 只做横截面与排序分析。"
            )
        if meta["skipped_count"] > 0:
            skipped_reason_parts = []
            if meta["no_data_count"] > 0:
                skipped_reason_parts.append(f"{meta['no_data_count']} 只无可用数据")
            if meta["insufficient_sample_count"] > 0:
                skipped_reason_parts.append(
                    f"{meta['insufficient_sample_count']} 只样本不足"
                )
            if meta["invalid_output_count"] > 0:
                skipped_reason_parts.append(
                    f"{meta['invalid_output_count']} 只未形成有效研究输出"
                )
            message_parts.append(
                f"当前纳入研究 {meta['working_count']} 只股票，其中 {meta['executed_count']} 只形成有效结果"
                + (
                    f"；其余 {meta['skipped_count']} 只分别为：{'，'.join(skipped_reason_parts)}。"
                    if skipped_reason_parts
                    else "。"
                )
            )

        meta["message"] = " ".join(message_parts).strip()

    return summary_df, meta


@st.cache_data(show_spinner=False)
def build_workspace_analysis_bundle(
    feature_df,
    model_df,
    model_results,
    split_idx,
    primary_model_name,
    primary_strategy_mode,
    primary_strategy_label,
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
    active_data_source,
    active_uploaded_df,
    active_ticker_list,
    active_start_date,
    active_end_date,
    include_model_research=False,
    include_feature_research=False,
    include_experiment_research=False,
):
    validation_result = model_results[primary_model_name]
    validation_df = build_validation_dataframe(
        model_df,
        split_idx,
        validation_result,
    )
    selected_backtest_df, selected_backtest_metrics = build_strategy_backtest(
        validation_df,
        primary_strategy_mode,
        trade_cost_rate,
        slippage_rate,
    )
    long_flat_df, long_flat_metrics = build_strategy_backtest(
        validation_df,
        "long_flat",
        trade_cost_rate,
        slippage_rate,
    )
    long_short_df, long_short_metrics = build_strategy_backtest(
        validation_df,
        "long_short",
        trade_cost_rate,
        slippage_rate,
    )
    robustness_summary_df, robustness_meta = build_robustness_summary(
        model_df,
        primary_model_name,
        primary_strategy_mode,
        robustness_window_count,
        robustness_validation_mode,
        trade_cost_rate,
        slippage_rate,
        selected_feature_columns,
    )
    extension_bundle = build_workspace_extension_bundle(
        feature_df,
        model_df,
        model_results,
        split_idx,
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
        include_model_research=include_model_research,
        include_feature_research=include_feature_research,
        include_experiment_research=include_experiment_research,
    )
    cross_sectional_summary_df, cross_sectional_meta = build_cross_sectional_summary(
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
    )

    return {
        "validation_result": validation_result,
        "validation_df": validation_df,
        "selected_backtest_df": selected_backtest_df,
        "selected_backtest_metrics": selected_backtest_metrics,
        "long_flat_df": long_flat_df,
        "long_flat_metrics": long_flat_metrics,
        "long_short_df": long_short_df,
        "long_short_metrics": long_short_metrics,
        "robustness_summary_df": robustness_summary_df,
        "robustness_meta": robustness_meta,
        "experiment_summary_df": extension_bundle["experiment_summary_df"],
        "experiment_meta": extension_bundle["experiment_meta"],
        "model_research_overview_df": extension_bundle["model_research_overview_df"],
        "feature_research_summary_df": extension_bundle["feature_research_summary_df"],
        "cross_sectional_summary_df": cross_sectional_summary_df,
        "cross_sectional_meta": cross_sectional_meta,
        "extension_performance": extension_bundle["extension_performance"],
        "included_layers": extension_bundle["included_layers"],
    }


def create_empty_workspace_analysis_bundle(error_message="当前研究结果暂不可用。", ok=False):
    empty_df = pd.DataFrame()
    return {
        "ok": ok,
        "error_message": error_message,
        "validation_result": None,
        "validation_df": empty_df,
        "selected_backtest_df": empty_df,
        "selected_backtest_metrics": {},
        "long_flat_df": empty_df,
        "long_flat_metrics": {},
        "long_short_df": empty_df,
        "long_short_metrics": {},
        "robustness_summary_df": empty_df,
        "robustness_meta": {},
        "experiment_summary_df": empty_df,
        "experiment_meta": {},
        "model_research_overview_df": empty_df,
        "feature_research_summary_df": empty_df,
        "cross_sectional_summary_df": empty_df,
        "cross_sectional_meta": {"message": error_message},
    }


def _normalize_single_stock_research_config(research_config):
    config = build_workspace_research_request(research_config)
    config["active_ticker_list"] = list(research_config.get("active_ticker_list", []))
    return config


def run_single_stock_research(research_config):
    config = _normalize_single_stock_research_config(research_config)
    source_summary = _build_research_source_summary(
        config["data_source"],
        config.get("uploaded_df"),
    )
    primary_compute_start = time.perf_counter()
    analysis_run = run_primary_stock_analysis(
        config["data_source"],
        config["ticker"],
        config["start_date"],
        config["end_date"],
        config["feature_columns"],
        config["uploaded_df"],
    )

    analysis_status = analysis_run.get("status", "unknown")
    contract_status = "ok"
    if analysis_status == "empty_data":
        contract_status = "empty"
    elif analysis_status in ["insufficient_samples", "training_unavailable"]:
        contract_status = "partial"
    elif analysis_status not in ["ok", "ready", None]:
        contract_status = "error"

    analysis_performance = dict(analysis_run.get("performance", {}))
    default_performance = {
        "primary_analysis_seconds": round(time.perf_counter() - primary_compute_start, 3),
        "data_loading_seconds": float(analysis_performance.get("data_loading_seconds", 0.0)),
        "feature_preparation_seconds": float(
            analysis_performance.get("feature_preparation_seconds", 0.0)
        ),
        "model_preparation_seconds": float(
            analysis_performance.get("model_preparation_seconds", 0.0)
        ),
        "model_execution_seconds": float(
            analysis_performance.get("model_execution_seconds", 0.0)
        ),
        "workspace_bundle_seconds": 0.0,
        "total_seconds": round(time.perf_counter() - primary_compute_start, 3),
    }
    result = create_pipeline_result_contract(
        status=contract_status,
        error_message=analysis_run.get("message", "当前研究结果暂不可用。"),
        config=config,
        summary={
            "status": analysis_status,
            "raw_row_count": analysis_run.get("raw_row_count", 0),
            "modeling_row_count": analysis_run.get("modeling_row_count", 0),
            "model_count": len(analysis_run.get("model_results", {})),
            "cross_sectional_stock_count": 0,
            **source_summary,
        },
        tables={},
        chart_data={},
        interpretation={},
        records={},
        analysis_run=analysis_run,
        workspace_bundle=create_empty_workspace_analysis_bundle(
            analysis_run.get("message", "当前研究结果暂不可用。"),
            ok=False,
        ),
        effective_primary_model_name=config["primary_model_name"],
        performance=default_performance,
    )

    if analysis_run.get("status") not in ["ok", "ready", None]:
        return result

    available_model_names = [
        model_name for model_name in MODEL_NAMES if model_name in analysis_run["model_results"]
    ]
    effective_primary_model_name = config["primary_model_name"]
    if effective_primary_model_name not in available_model_names:
        effective_primary_model_name = available_model_names[0]

    bundle_compute_start = time.perf_counter()
    workspace_bundle = build_workspace_analysis_bundle(
        analysis_run["feature_df"],
        analysis_run["model_df"],
        analysis_run["model_results"],
        analysis_run["split_idx"],
        effective_primary_model_name,
        config["primary_strategy_mode"],
        config["primary_strategy_label"],
        config["trade_cost_rate"],
        config["slippage_rate"],
        config["robustness_window_count"],
        config["robustness_validation_mode"],
        config["experiment_strategy_modes"],
        config["experiment_model_names"],
        config["experiment_cost_levels"],
        config["experiment_window_counts"],
        config["selected_feature_columns"],
        config["selected_feature_groups"],
        config["data_source"],
        config["uploaded_df"],
        config["active_ticker_list"],
        config["start_date"],
        config["end_date"],
        include_model_research=config.get("include_model_research", False),
        include_feature_research=config.get("include_feature_research", False),
        include_experiment_research=config.get("include_experiment_research", False),
    )
    workspace_bundle_seconds = round(time.perf_counter() - bundle_compute_start, 3)

    if workspace_bundle is None or not isinstance(workspace_bundle, dict):
        workspace_bundle = create_empty_workspace_analysis_bundle(
            "当前工作区分析结果构建失败，暂时无法继续展示研究结果。",
            ok=False,
        )
    else:
        workspace_bundle = {
            **create_empty_workspace_analysis_bundle(ok=True),
            **workspace_bundle,
            "ok": True,
            "error_message": "",
        }

    result["status"] = "ok"
    result["ok"] = True
    result["error_message"] = ""
    result["workspace_bundle"] = workspace_bundle
    result["effective_primary_model_name"] = effective_primary_model_name
    result["tables"] = {
        "validation_df": workspace_bundle.get("validation_df", pd.DataFrame()),
        "selected_backtest_df": workspace_bundle.get("selected_backtest_df", pd.DataFrame()),
        "robustness_summary_df": workspace_bundle.get("robustness_summary_df", pd.DataFrame()),
        "experiment_summary_df": workspace_bundle.get("experiment_summary_df", pd.DataFrame()),
        "model_research_overview_df": workspace_bundle.get("model_research_overview_df", pd.DataFrame()),
        "feature_research_summary_df": workspace_bundle.get("feature_research_summary_df", pd.DataFrame()),
        "cross_sectional_summary_df": workspace_bundle.get("cross_sectional_summary_df", pd.DataFrame()),
    }
    result["chart_data"] = {
        "selected_backtest_df": workspace_bundle.get("selected_backtest_df", pd.DataFrame()),
        "cross_sectional_summary_df": workspace_bundle.get("cross_sectional_summary_df", pd.DataFrame()),
    }
    result["interpretation"] = {
        "cross_sectional_text": workspace_bundle.get("cross_sectional_meta", {}).get(
            "message",
            "当前横截面研究结果仍有限。",
        )
    }
    result["records"] = {
        "analysis_run_status": analysis_status,
        "source_summary": source_summary,
    }
    result["performance"] = {
        "primary_analysis_seconds": result["performance"]["primary_analysis_seconds"],
        "data_loading_seconds": result["performance"].get("data_loading_seconds", 0.0),
        "feature_preparation_seconds": result["performance"].get(
            "feature_preparation_seconds", 0.0
        ),
        "model_preparation_seconds": result["performance"].get(
            "model_preparation_seconds", 0.0
        ),
        "model_execution_seconds": result["performance"].get("model_execution_seconds", 0.0),
        "workspace_bundle_seconds": workspace_bundle_seconds,
        "model_research_seconds": float(
            workspace_bundle.get("extension_performance", {}).get("model_research_seconds", 0.0)
        ),
        "feature_research_seconds": float(
            workspace_bundle.get("extension_performance", {}).get("feature_research_seconds", 0.0)
        ),
        "experiment_research_seconds": float(
            workspace_bundle.get("extension_performance", {}).get("experiment_research_seconds", 0.0)
        ),
        "total_seconds": round(time.perf_counter() - primary_compute_start, 3),
    }
    result["summary"] = {
        "status": analysis_run.get("status", "ready"),
        "raw_row_count": analysis_run.get("raw_row_count", 0),
        "modeling_row_count": analysis_run.get("modeling_row_count", 0),
        "model_count": len(analysis_run.get("model_results", {})),
        "cross_sectional_stock_count": int(len(workspace_bundle.get("cross_sectional_summary_df", pd.DataFrame()))),
        **source_summary,
    }
    return result


def _normalize_multi_stock_research_config(research_config):
    return build_multi_stock_research_request(research_config)


def run_multi_stock_research(research_config):
    config = _normalize_multi_stock_research_config(research_config)
    source_summary = _build_research_source_summary(
        config["data_source"],
        config.get("uploaded_df"),
    )
    precomputed_summary_df = config.get("summary_df")
    precomputed_meta = config.get("meta", {})
    performance = {
        "cross_sectional_seconds": 0.0,
        "cross_sectional_avg_ticker_seconds": 0.0,
        "cross_sectional_compute_mode": "precomputed_reuse",
    }

    if isinstance(precomputed_summary_df, pd.DataFrame):
        summary_df = precomputed_summary_df.copy()
        meta = dict(precomputed_meta)
        if "executed_count" not in meta:
            meta["executed_count"] = len(summary_df)
        if "working_count" not in meta:
            meta["working_count"] = len(config["ticker_list"]) or len(summary_df)
        if "skipped_count" not in meta:
            meta["skipped_count"] = max(
                0,
                int(meta.get("working_count", len(summary_df))) - int(meta.get("executed_count", len(summary_df))),
            )
        if "message" not in meta:
            meta["message"] = ""
        performance["cross_sectional_seconds"] = float(meta.get("compute_seconds", 0.0))
        performance["cross_sectional_avg_ticker_seconds"] = float(
            meta.get("average_ticker_seconds", 0.0)
        )
    else:
        summary_df, meta = build_cross_sectional_summary(
            config["data_source"],
            config["uploaded_df"],
            config["ticker_list"],
            config["start_date"],
            config["end_date"],
            config["primary_model_name"],
            config["primary_strategy_mode"],
            config["primary_strategy_label"],
            config["trade_cost_rate"],
            config["slippage_rate"],
            config["robustness_window_count"],
            config["validation_mode"],
            config["feature_columns"],
        )
        performance["cross_sectional_seconds"] = float(meta.get("compute_seconds", 0.0))
        performance["cross_sectional_avg_ticker_seconds"] = float(
            meta.get("average_ticker_seconds", 0.0)
        )
        performance["cross_sectional_compute_mode"] = "recomputed"
    cross_sectional_prepared = prepare_cross_sectional_summary_data(summary_df, meta)
    ranking_prepared = None
    if not summary_df.empty and config["ranking_metric"]:
        ranking_prepared = prepare_batch_ranking_data(
            summary_df,
            config["ranking_metric"],
            config["ranking_top_n"],
            config["ranking_sort_ascending"],
        )

    return create_pipeline_result_contract(
        status="ok" if not summary_df.empty else "empty",
        error_message="" if not summary_df.empty else "当前横截面研究结果仍有限。",
        config=config,
        summary={
            "executed_count": int(meta.get("executed_count", 0)),
            "working_count": int(meta.get("working_count", 0)),
            "has_ranking": bool(
                ranking_prepared is not None
                and not ranking_prepared.get("ranking_full_df", pd.DataFrame()).empty
            ),
            **source_summary,
        },
        tables={
            "summary_df": summary_df,
            "ranking_full_df": (
                ranking_prepared.get("ranking_full_df", pd.DataFrame())
                if ranking_prepared is not None
                else pd.DataFrame()
            ),
            "ranking_display_df": (
                ranking_prepared.get("ranking_display_source_df", pd.DataFrame())
                if ranking_prepared is not None
                else pd.DataFrame()
            ),
        },
        chart_data={
            "cross_sectional_chart_df": cross_sectional_prepared.get("chart_df", pd.DataFrame()),
            "ranking_chart_df": (
                ranking_prepared.get("ranking_chart_df", pd.DataFrame())
                if ranking_prepared is not None
                else pd.DataFrame()
            ),
        },
        interpretation={
            "cross_sectional_text": meta.get("message", "当前横截面研究结果仍有限。"),
        },
        records={
            "meta": meta,
            "source_summary": source_summary,
        },
        summary_df=summary_df,
        meta=meta,
        cross_sectional_prepared=cross_sectional_prepared,
        ranking_prepared=ranking_prepared,
        performance=performance,
    )


def _normalize_workspace_research_config(workspace_config):
    return build_workspace_research_request(workspace_config)


def build_workspace_state_payload(analysis_run, workspace_bundle, multi_stock_research=None):
    analysis_run = analysis_run or {}
    workspace_bundle = workspace_bundle or create_empty_workspace_analysis_bundle()
    multi_stock_research = multi_stock_research or {}

    return {
        "feature_df": analysis_run.get("feature_df"),
        "X": analysis_run.get("X"),
        "y": analysis_run.get("y"),
        "model_df": analysis_run.get("model_df"),
        "raw_row_count": analysis_run.get("raw_row_count", 0),
        "modeling_row_count": analysis_run.get("modeling_row_count", 0),
        "split_idx": analysis_run.get("split_idx"),
        "train_size": analysis_run.get("train_size", 0),
        "test_size": analysis_run.get("test_size", 0),
        "up_count": analysis_run.get("up_count", 0),
        "down_count": analysis_run.get("down_count", 0),
        "total_count": analysis_run.get("total_count", 0),
        "model_results": analysis_run.get("model_results", {}),
        "validation_result": workspace_bundle.get("validation_result"),
        "validation_df": workspace_bundle.get("validation_df", pd.DataFrame()),
        "selected_backtest_df": workspace_bundle.get("selected_backtest_df", pd.DataFrame()),
        "selected_backtest_metrics": workspace_bundle.get("selected_backtest_metrics", {}),
        "long_flat_df": workspace_bundle.get("long_flat_df", pd.DataFrame()),
        "long_flat_metrics": workspace_bundle.get("long_flat_metrics", {}),
        "long_short_df": workspace_bundle.get("long_short_df", pd.DataFrame()),
        "long_short_metrics": workspace_bundle.get("long_short_metrics", {}),
        "robustness_summary_df": workspace_bundle.get("robustness_summary_df", pd.DataFrame()),
        "robustness_meta": workspace_bundle.get("robustness_meta", {}),
        "experiment_summary_df": workspace_bundle.get("experiment_summary_df", pd.DataFrame()),
        "experiment_meta": workspace_bundle.get("experiment_meta", {}),
        "model_research_overview_df": workspace_bundle.get("model_research_overview_df", pd.DataFrame()),
        "feature_research_summary_df": workspace_bundle.get("feature_research_summary_df", pd.DataFrame()),
        "cross_sectional_summary_df": workspace_bundle.get("cross_sectional_summary_df", pd.DataFrame()),
        "cross_sectional_meta": workspace_bundle.get("cross_sectional_meta", {}),
        "multi_stock_research": multi_stock_research,
    }


def run_workspace_research(workspace_config):
    config = _normalize_workspace_research_config(workspace_config)
    source_summary = _build_research_source_summary(
        config["data_source"],
        config.get("uploaded_df"),
    )
    workspace_compute_start = time.perf_counter()
    single_stock_research = run_single_stock_research(
        {
            "data_source": config["data_source"],
            "ticker": config["ticker"],
            "start_date": config["start_date"],
            "end_date": config["end_date"],
            "feature_columns": config["feature_columns"],
            "uploaded_df": config["uploaded_df"],
            "primary_model_name": config["primary_model_name"],
            "primary_strategy_mode": config["primary_strategy_mode"],
            "primary_strategy_label": config["primary_strategy_label"],
            "trade_cost_rate": config["trade_cost_rate"],
            "slippage_rate": config["slippage_rate"],
            "robustness_window_count": config["robustness_window_count"],
            "robustness_validation_mode": config["robustness_validation_mode"],
            "experiment_strategy_modes": config["experiment_strategy_modes"],
            "experiment_model_names": config["experiment_model_names"],
            "experiment_cost_levels": config["experiment_cost_levels"],
            "experiment_window_counts": config["experiment_window_counts"],
            "selected_feature_columns": config["selected_feature_columns"],
            "selected_feature_groups": config["selected_feature_groups"],
            "active_ticker_list": config["ticker_list"],
        }
    )

    analysis_run = single_stock_research["analysis_run"]
    workspace_bundle = single_stock_research["workspace_bundle"]
    multi_stock_research = run_multi_stock_research(
        {
            "summary_df": workspace_bundle.get("cross_sectional_summary_df", pd.DataFrame()),
            "meta": workspace_bundle.get("cross_sectional_meta", {}),
            "ticker_list": config["ticker_list"],
        }
    )

    workspace_state = build_workspace_state_payload(
        analysis_run,
        workspace_bundle,
        multi_stock_research=multi_stock_research,
    )
    multi_stock_tables = multi_stock_research.get("tables", {})
    multi_stock_chart_data = multi_stock_research.get("chart_data", {})
    single_performance = dict(single_stock_research.get("performance", {}))
    multi_performance = dict(multi_stock_research.get("performance", {}))
    workspace_performance = {
        "primary_analysis_seconds": float(single_performance.get("primary_analysis_seconds", 0.0)),
        "data_loading_seconds": float(single_performance.get("data_loading_seconds", 0.0)),
        "feature_preparation_seconds": float(
            single_performance.get("feature_preparation_seconds", 0.0)
        ),
        "model_preparation_seconds": float(
            single_performance.get("model_preparation_seconds", 0.0)
        ),
        "model_execution_seconds": float(single_performance.get("model_execution_seconds", 0.0)),
        "workspace_bundle_seconds": float(single_performance.get("workspace_bundle_seconds", 0.0)),
        "model_research_seconds": float(single_performance.get("model_research_seconds", 0.0)),
        "feature_research_seconds": float(single_performance.get("feature_research_seconds", 0.0)),
        "experiment_research_seconds": float(
            single_performance.get("experiment_research_seconds", 0.0)
        ),
        "cross_sectional_seconds": float(
            multi_performance.get("cross_sectional_seconds", 0.0)
        ),
        "cross_sectional_avg_ticker_seconds": float(
            multi_performance.get("cross_sectional_avg_ticker_seconds", 0.0)
        ),
        "total_seconds": round(time.perf_counter() - workspace_compute_start, 3),
    }

    return create_pipeline_result_contract(
        status=single_stock_research.get("status", "unknown"),
        error_message=single_stock_research.get("error_message", ""),
        config=config,
        summary={
            "status": single_stock_research.get("status", "unknown"),
            "model_count": len(workspace_state["model_results"]),
            "cross_sectional_stock_count": int(
                len(workspace_state["cross_sectional_summary_df"])
            ),
            "cross_sectional_executed_count": int(
                multi_stock_research.get("summary", {}).get("executed_count", 0)
            ),
            "cross_sectional_working_count": int(
                multi_stock_research.get("summary", {}).get("working_count", 0)
            ),
            **source_summary,
        },
        tables={
            "validation_df": workspace_state.get("validation_df", pd.DataFrame()),
            "cross_sectional_summary_df": workspace_state.get(
                "cross_sectional_summary_df", pd.DataFrame()
            ),
            "selected_backtest_df": workspace_state.get(
                "selected_backtest_df", pd.DataFrame()
            ),
            "model_research_overview_df": workspace_state.get(
                "model_research_overview_df", pd.DataFrame()
            ),
            "feature_research_summary_df": workspace_state.get(
                "feature_research_summary_df", pd.DataFrame()
            ),
            "summary_df": multi_stock_tables.get("summary_df", pd.DataFrame()),
            "ranking_full_df": multi_stock_tables.get("ranking_full_df", pd.DataFrame()),
            "ranking_display_df": multi_stock_tables.get(
                "ranking_display_df", pd.DataFrame()
            ),
        },
        chart_data={
            "selected_backtest_df": workspace_state.get(
                "selected_backtest_df", pd.DataFrame()
            ),
            "cross_sectional_summary_df": workspace_state.get(
                "cross_sectional_summary_df", pd.DataFrame()
            ),
            "ranking_chart_df": multi_stock_chart_data.get("ranking_chart_df", pd.DataFrame()),
        },
        interpretation={
            **single_stock_research.get("interpretation", {}),
            "cross_sectional_text": multi_stock_research.get("interpretation", {}).get(
                "cross_sectional_text",
                single_stock_research.get("interpretation", {}).get(
                    "cross_sectional_text",
                    "当前横截面研究结果仍有限。",
                ),
            ),
        },
        records={
            "analysis_run_status": single_stock_research.get(
                "records", {}
            ).get("analysis_run_status", analysis_run.get("status", "unknown")),
            "workspace_frontend_snapshot": {
                "effective_primary_model_name": single_stock_research.get(
                    "effective_primary_model_name", config["primary_model_name"]
                ),
                "cross_sectional_meta": multi_stock_research.get("records", {}).get(
                    "meta", {}
                ),
                "research_path_label": "历史研究路径",
                "monitoring_path_label": "近实时监控路径",
                "data_source_summary": source_summary,
            },
            "source_summary": source_summary,
        },
        single_stock_research=single_stock_research,
        multi_stock_research=multi_stock_research,
        analysis_run=analysis_run,
        workspace_bundle=workspace_bundle,
        workspace_state=workspace_state,
        performance=workspace_performance,
    )


def _normalize_candidate_pipeline_config(pipeline_config):
    return build_candidate_pipeline_request(pipeline_config)


def run_candidate_pipeline(pipeline_config):
    config = _normalize_candidate_pipeline_config(pipeline_config)
    source_summary = _build_research_source_summary(
        config.get("data_source", "主数据源"),
        config.get("uploaded_df"),
    )
    candidate_prepared = prepare_candidate_pool_data(
        config["summary_df"],
        config["ranking_full_df"],
        config["rule_config"],
    )

    updated_history_runs = list(config["history_runs"])
    latest_history_run = None
    if config["record_history"] and not candidate_prepared["candidate_df"].empty:
        latest_history_run = build_candidate_pool_history_run(
            timestamp_text=config["timestamp_text"],
            start_date=config["start_date"],
            end_date=config["end_date"],
            stock_pool_context=config["stock_pool_context"],
            model_name=config["model_name"],
            strategy_mode=config["strategy_mode"],
            transaction_cost_pct=config["transaction_cost_pct"],
            slippage_pct=config["slippage_pct"],
            rule_preset=config["rule_preset"],
            rule_config=config["rule_config"],
            candidate_df=candidate_prepared["candidate_df"],
        )
        updated_history_runs = [latest_history_run] + updated_history_runs
        updated_history_runs = updated_history_runs[: config["max_history_runs"]]

    history_prepared = build_candidate_pool_history_summary(updated_history_runs)
    change_prepared = build_candidate_pool_change_attribution_summary(updated_history_runs)
    review_prepared = build_candidate_manual_review_gate(
        candidate_prepared["candidate_df"],
        history_prepared["summary_df"],
        change_prepared["summary_df"],
        config["rule_config"],
    )
    semantic_summary = build_research_semantic_summary(
        candidate_summary=candidate_prepared.get("summary", {}),
        candidate_interpretation=candidate_prepared.get("interpretation", {}),
        review_interpretation=review_prepared.get("interpretation", {}),
    )

    return create_pipeline_result_contract(
        status="ok"
        if not candidate_prepared.get("candidate_df", pd.DataFrame()).empty
        else "empty",
        error_message=""
        if not candidate_prepared.get("candidate_df", pd.DataFrame()).empty
        else "当前候选池结果仍有限。",
        config=config,
        summary=merge_semantic_summary_fields(
            {
                "candidate_count": int(candidate_prepared["summary"].get("candidate_count", 0)),
                "watch_count": int(candidate_prepared["summary"].get("watch_count", 0)),
                "review_ready_count": int(review_prepared["metrics"].get("review_ready_count", 0)),
                **source_summary,
            },
            semantic_summary,
            preferred_keys=[
                "priority_ticker",
                "priority_reason",
                "candidate_summary",
                "review_summary",
                "risk_note",
            ],
        ),
        tables={
            "candidate_df": candidate_prepared.get("candidate_df", pd.DataFrame()),
            "candidate_display_df": candidate_prepared.get("candidate_display_df", pd.DataFrame()),
            "history_summary_df": history_prepared.get("summary_df", pd.DataFrame()),
            "history_display_df": history_prepared.get("summary_display_df", pd.DataFrame()),
            "change_summary_df": change_prepared.get("summary_df", pd.DataFrame()),
            "change_display_df": change_prepared.get("summary_display_df", pd.DataFrame()),
            "review_summary_df": review_prepared.get("summary_df", pd.DataFrame()),
            "review_display_df": review_prepared.get("summary_display_df", pd.DataFrame()),
        },
        chart_data={
            "history_chart_df": history_prepared.get("chart_df", pd.DataFrame()),
        },
        interpretation={
            "candidate": candidate_prepared.get("interpretation", {}),
            "history": history_prepared.get("interpretation", {}),
            "change": change_prepared.get("interpretation", {}),
            "review": review_prepared.get("interpretation", {}),
        },
        records={
            "updated_history_runs": updated_history_runs,
            "latest_history_run": latest_history_run or {},
            "semantic_summary": semantic_summary,
            "source_summary": source_summary,
        },
        candidate_prepared=candidate_prepared,
        history_prepared=history_prepared,
        change_prepared=change_prepared,
        review_prepared=review_prepared,
        updated_history_runs=updated_history_runs,
        latest_history_run=latest_history_run,
    )


def run_posterior_validation(validation_config):
    config = build_posterior_validation_request(validation_config)
    source_summary = _build_research_source_summary(
        config.get("data_source", "主数据源"),
        config.get("uploaded_df"),
    )
    posterior_prepared = build_candidate_posterior_validation(
        config.get("candidate_df", pd.DataFrame()),
        config.get("review_summary_df", pd.DataFrame()),
        config.get("data_source", "主数据源"),
        config.get("uploaded_df"),
        config.get("start_date"),
        config.get("end_date"),
        config.get("horizons"),
        config.get("rule_config", {}),
    )
    semantic_summary = build_research_semantic_summary(
        posterior_interpretation=posterior_prepared.get("interpretation", {}),
    )
    return create_pipeline_result_contract(
        status="ok"
        if not posterior_prepared.get("summary_display_df", pd.DataFrame()).empty
        else "empty",
        error_message=""
        if not posterior_prepared.get("summary_display_df", pd.DataFrame()).empty
        else "当前后验验证结果仍有限。",
        config=config,
        summary=merge_semantic_summary_fields(
            {
                "selected_horizon": posterior_prepared.get("metrics", {}).get("selected_horizon", 10),
                "effective_stock_count": posterior_prepared.get("metrics", {}).get("posterior_stock_count", 0),
                "selected_horizon_stock_count": posterior_prepared.get("metrics", {}).get(
                    "selected_horizon_stock_count", 0
                ),
                "candidate_high_tier_sample_count": posterior_prepared.get("metrics", {}).get(
                    "candidate_high_tier_sample_count", 0
                ),
                "review_high_tier_sample_count": posterior_prepared.get("metrics", {}).get(
                    "review_high_tier_sample_count", 0
                ),
                "candidate_high_tier_effective_coverage": posterior_prepared.get("metrics", {}).get(
                    "candidate_high_tier_effective_coverage", pd.NA
                ),
                "review_high_tier_effective_coverage": posterior_prepared.get("metrics", {}).get(
                    "review_high_tier_effective_coverage", pd.NA
                ),
                **source_summary,
            },
            semantic_summary,
            preferred_keys=[
                "posterior_summary",
                "posterior_horizon_text",
                "posterior_comparison_text",
                "posterior_boundary_text",
                "risk_note",
            ],
        ),
        tables={
            "summary_df": posterior_prepared.get("summary_df", pd.DataFrame()),
            "summary_display_df": posterior_prepared.get("summary_display_df", pd.DataFrame()),
        },
        chart_data={
            "chart_df": posterior_prepared.get("chart_df", pd.DataFrame()),
        },
        interpretation=posterior_prepared.get("interpretation", {}),
        records={
            "semantic_summary": semantic_summary,
            "posterior_metrics": posterior_prepared.get("metrics", {}),
            "source_summary": source_summary,
        },
        posterior_prepared=posterior_prepared,
    )


def _normalize_replay_workflow_config(replay_config):
    return build_replay_workflow_request(replay_config)


def run_replay_workflow(replay_config):
    config = _normalize_replay_workflow_config(replay_config)
    source_summary = _build_research_source_summary(
        config["data_source"],
        config.get("uploaded_df"),
    )
    replay_prepared = build_candidate_workflow_replay(
        config["data_source"],
        config["uploaded_df"],
        config["ticker_list"],
        config["start_date"],
        config["end_date"],
        config["primary_model_name"],
        config["primary_strategy_mode"],
        config["primary_strategy_label"],
        config["trade_cost_rate"],
        config["slippage_rate"],
        config["robustness_window_count"],
        config["validation_mode"],
        config["feature_columns"],
        config["selected_ranking_metric"],
        config["ranking_sort_ascending"],
        config["current_rule_preset"],
        config["current_rule_config"],
        replay_step=config["replay_step"],
        horizons=config["horizons"],
        max_replay_dates=config["max_replay_dates"],
    )
    return create_pipeline_result_contract(
        status="ok"
        if not replay_prepared.get("replay_display_df", pd.DataFrame()).empty
        else "empty",
        error_message=""
        if not replay_prepared.get("replay_display_df", pd.DataFrame()).empty
        else "当前滚动回放结果仍有限。",
        config=config,
        summary={
            "replay_date_count": int(replay_prepared.get("metrics", {}).get("replay_date_count", 0)),
            "total_replay_dates_used": int(replay_prepared.get("metrics", {}).get("total_replay_dates_used", 0)),
            "effective_posterior_date_count": int(replay_prepared.get("metrics", {}).get("effective_posterior_date_count", 0)),
            "candidate_high_tier_sample_count": int(
                replay_prepared.get("metrics", {}).get("candidate_high_tier_sample_count", 0)
            ),
            "review_high_tier_sample_count": int(
                replay_prepared.get("metrics", {}).get("review_high_tier_sample_count", 0)
            ),
            "candidate_high_tier_effective_coverage": replay_prepared.get("metrics", {}).get(
                "candidate_high_tier_effective_coverage", pd.NA
            ),
            "review_high_tier_effective_coverage": replay_prepared.get("metrics", {}).get(
                "review_high_tier_effective_coverage", pd.NA
            ),
            "effectiveness_label": replay_prepared.get("scorecard_metrics", {}).get("effectiveness_label", "当前工作流后验证据仍有限"),
            "evidence_thickening_label": replay_prepared.get("evidence_thickening_metrics", {}).get(
                "overall_label", "证据仍薄"
            ),
            **source_summary,
        },
        tables={
            "replay_display_df": replay_prepared.get("replay_display_df", pd.DataFrame()),
            "posterior_display_df": replay_prepared.get("posterior_display_df", pd.DataFrame()),
            "scorecard_display_df": replay_prepared.get("scorecard_display_df", pd.DataFrame()),
            "evidence_display_df": replay_prepared.get("evidence_display_df", pd.DataFrame()),
            "evidence_thickening_display_df": replay_prepared.get(
                "evidence_thickening_display_df", pd.DataFrame()
            ),
            "coverage_display_df": replay_prepared.get("coverage_display_df", pd.DataFrame()),
        },
        chart_data={
            "replay_chart_df": replay_prepared.get("chart_df", pd.DataFrame()),
            "scorecard_chart_df": replay_prepared.get("scorecard_chart_df", pd.DataFrame()),
            "evidence_thickening_chart_df": replay_prepared.get(
                "evidence_thickening_chart_df", pd.DataFrame()
            ),
            "coverage_chart_df": replay_prepared.get("coverage_chart_df", pd.DataFrame()),
        },
        interpretation={
            "replay": replay_prepared.get("interpretation", {}),
            "scorecard": replay_prepared.get("scorecard_interpretation", {}),
            "evidence": replay_prepared.get("evidence_interpretation", {}),
            "evidence_thickening": replay_prepared.get(
                "evidence_thickening_interpretation", {}
            ),
            "coverage": replay_prepared.get("coverage_interpretation", {}),
        },
        records={
            "evidence_thickening_metrics": replay_prepared.get(
                "evidence_thickening_metrics", {}
            ),
            "source_summary": source_summary,
        },
        replay_prepared=replay_prepared,
    )
