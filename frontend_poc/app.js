function getDefaultApiBase() {
  const origin = window.location?.origin || "";
  if (/^https?:\/\/.+:8000$/.test(origin)) {
    return origin;
  }
  return "http://127.0.0.1:8000";
}

const state = {
  apiBase: getDefaultApiBase(),
  options: null,
  workflowSpecs: [],
  activePage: "home",
  activeResearchTab: "model",
  activeReviewTab: "snapshots",
  lastRequestPayload: null,
  lastRequestRulePreset: null,
  persistedUiState: null,
  reviewMeta: {
    snapshotsLoadedAt: 0,
    manualLoadedAt: 0,
    monitoringLoadedAt: 0,
    monitoringLoadedSignature: null,
  },
  uiPrefs: {
    collapsedSections: {},
  },
  moduleMeta: {},
  inflightRequests: {},
  runMeta: {
    phase: "idle",
    lastRunAt: null,
    lastSuccessAt: null,
    lastErrorMessage: "",
    lastCompletedSignature: null,
    lastCompletedPayload: null,
    reusedLastResult: false,
    activeRunToken: null,
  },
  responses: {
    workspace: null,
    singleStock: null,
    modelResearch: null,
    featureResearch: null,
    multiStock: null,
    candidate: null,
    posterior: null,
    ruleCalibration: null,
    ruleContext: null,
    monitoring: null,
    snapshots: null,
    manualDecisions: null,
    replay: null,
  },
};

const LOCAL_STORAGE_KEY = "quant_research_frontend_poc_v48";
const REVIEW_CACHE_TTL_MS = 45 * 1000;
const MONITORING_CACHE_TTL_MS = 20 * 1000;
const MODULE_KEYS = [
  "workspaceCore",
  "modelResearch",
  "featureResearch",
  "candidateSuite",
  "posteriorValidation",
  "ruleCalibration",
  "ruleContext",
  "marketMonitoring",
  "reviewSnapshots",
  "manualReview",
  "replayWorkflow",
];

const FRONTEND_FEATURE_GROUP_ALIASES = {
  收益率类: "收益率 / 动量类",
  成交量类: "成交量 / 活跃度类",
  活跃度类: "成交量 / 活跃度类",
};

const FRONTEND_FEATURE_GROUPS = [
  "趋势类",
  "波动率类",
  "收益率 / 动量类",
  "成交量 / 活跃度类",
  "价格位置类",
];

const FRONTEND_REAL_MARKET_STARTER_TICKERS = [
  "600519",
  "000001",
  "601318",
  "600036",
  "000333",
  "002594",
  "300750",
  "601899",
];

const FALLBACK_OPTIONS = {
  defaults: {
    data_source: "主数据源",
    primary_ticker: FRONTEND_REAL_MARKET_STARTER_TICKERS[0],
    ticker_pool: FRONTEND_REAL_MARKET_STARTER_TICKERS,
    start_date: "2024-01-02",
    end_date: "2025-06-30",
    primary_model_name: "Logistic Regression",
    primary_strategy_label: "Long/Short",
    primary_strategy_mode: "long_short",
    selected_feature_groups: FRONTEND_FEATURE_GROUPS,
    candidate_rule_preset: "中性",
    ranking_metric: "成本后超额收益",
  },
  options: {
    models: [
      "Logistic Regression",
      "Random Forest",
      "Gradient Boosting",
      "Histogram Gradient Boosting",
      "XGBoost",
    ],
    strategies: [
      { label: "Long/Short", mode: "long_short" },
      { label: "Long Only", mode: "long_flat" },
    ],
    feature_groups: FRONTEND_FEATURE_GROUPS,
    candidate_rule_presets: [
      "严格",
      "中性",
      "宽松",
      "一致性优先",
      "风险优先",
      "延伸持有",
    ],
    data_sources: [
      {
        label: "主数据源（真实市场主线）",
        value: "主数据源",
        role: "primary",
      },
      {
        label: "上传数据（自定义研究）",
        value: "上传文件",
        role: "uploaded",
      },
      {
        label: "内置样例（演示 / 兜底）",
        value: "内置样例数据",
        role: "sample",
      },
    ],
    monitoring: {
      default_watchlist_limit: 8,
      default_source: "follow_research",
      default_refresh_interval_seconds: 0,
      live_provider: "qt_gtimg_live",
      primary_provider_mode: "qt_gtimg_live",
      primary_provider_label: "qt.gtimg 近实时",
      alert_severity_levels: ["信息", "关注", "警示"],
      alert_groups: [
        "候选层变化",
        "人工复核门变化",
        "优先股票变化",
        "风险 / 规则 / 场景变化",
        "数据质量 / freshness / fallback 变化",
      ],
      sources: [
        { label: "跟随研究数据源", value: "follow_research" },
        { label: "自动近实时监控", value: "resilient_live_monitor" },
        { label: "qt.gtimg 近实时", value: "qt_gtimg_live" },
        { label: "内置样例快照（演示 / 兜底）", value: "sample_local" },
      ],
      refresh_intervals: [
        { label: "手动刷新", seconds: 0 },
        { label: "每 5 秒", seconds: 5 },
        { label: "每 10 秒", seconds: 10 },
        { label: "每 30 秒", seconds: 30 },
      ],
    },
  },
};

const elements = {
  apiBase: document.querySelector("#apiBase"),
  topbar: document.querySelector(".topbar"),
  backendStatus: document.querySelector("#backendStatus"),
  workflowCount: document.querySelector("#workflowCount"),
  refreshBackendBtn: document.querySelector("#refreshBackendBtn"),
  researchForm: document.querySelector("#researchForm"),
  runResearchBtn: document.querySelector("#runResearchBtn"),
  researchMode: document.querySelector("#researchMode"),
  rulePreset: document.querySelector("#rulePreset"),
  primaryTicker: document.querySelector("#primaryTicker"),
  tickerPool: document.querySelector("#tickerPool"),
  startDate: document.querySelector("#startDate"),
  endDate: document.querySelector("#endDate"),
  modelName: document.querySelector("#modelName"),
  strategyMode: document.querySelector("#strategyMode"),
  tradeCostPct: document.querySelector("#tradeCostPct"),
  slippagePct: document.querySelector("#slippagePct"),
  featureGroupList: document.querySelector("#featureGroupList"),
  monitoringSource: document.querySelector("#monitoringSource"),
  monitoringRefresh: document.querySelector("#monitoringRefresh"),
  navButtons: Array.from(document.querySelectorAll(".workspace-nav-button")),
  workspaceShortcutButtons: Array.from(document.querySelectorAll("[data-workspace-shortcut]")),
  researchTabButtons: Array.from(document.querySelectorAll("[data-research-tab]")),
  reviewTabButtons: Array.from(document.querySelectorAll("[data-review-tab]")),
  pageHome: document.querySelector("#page-home"),
  pageResearch: document.querySelector("#page-research"),
  pageReview: document.querySelector("#page-review"),
  homeLead: document.querySelector("#homeLead"),
  homeHeroCards: document.querySelector("#homeHeroCards"),
  homeConfigTable: document.querySelector("#homeConfigTable"),
  homeConfigStatus: document.querySelector("#homeConfigStatus"),
  homeCandidateTable: document.querySelector("#homeCandidateTable"),
  homeCandidateStatus: document.querySelector("#homeCandidateStatus"),
  homeReviewTable: document.querySelector("#homeReviewTable"),
  homeReviewStatus: document.querySelector("#homeReviewStatus"),
  homeMonitoringSummaryTable: document.querySelector("#homeMonitoringSummaryTable"),
  homeMonitoringAlertsTable: document.querySelector("#homeMonitoringAlertsTable"),
  homeMonitoringTable: document.querySelector("#homeMonitoringTable"),
  homeMonitoringLogTable: document.querySelector("#homeMonitoringLogTable"),
  homeMonitoringReviewTable: document.querySelector("#homeMonitoringReviewTable"),
  homeMonitoringCards: document.querySelector("#homeMonitoringCards"),
  homeMonitoringStatus: document.querySelector("#homeMonitoringStatus"),
  homeMonitoringInterpretation: document.querySelector("#homeMonitoringInterpretation"),
  homeSemanticCards: document.querySelector("#homeSemanticCards"),
  homeSemanticStatus: document.querySelector("#homeSemanticStatus"),
  homeSemanticInterpretation: document.querySelector("#homeSemanticInterpretation"),
  homeSnapshotHistoryTable: document.querySelector("#homeSnapshotHistoryTable"),
  homeSnapshotDiffTable: document.querySelector("#homeSnapshotDiffTable"),
  homeSnapshotStatus: document.querySelector("#homeSnapshotStatus"),
  homeSnapshotInterpretation: document.querySelector("#homeSnapshotInterpretation"),
  homeReviewDeskCards: document.querySelector("#homeReviewDeskCards"),
  homeHumanCompareStatus: document.querySelector("#homeHumanCompareStatus"),
  homeHumanCompareTable: document.querySelector("#homeHumanCompareTable"),
  homeHumanCompareInterpretation: document.querySelector("#homeHumanCompareInterpretation"),
  homeHabitReviewStatus: document.querySelector("#homeHabitReviewStatus"),
  homeHabitReviewCards: document.querySelector("#homeHabitReviewCards"),
  homeHabitReviewTable: document.querySelector("#homeHabitReviewTable"),
  homeHabitReviewContextTable: document.querySelector("#homeHabitReviewContextTable"),
  homeHabitReviewInterpretation: document.querySelector("#homeHabitReviewInterpretation"),
  homeWorkflowReviewStatus: document.querySelector("#homeWorkflowReviewStatus"),
  homeWorkflowScorecardTable: document.querySelector("#homeWorkflowScorecardTable"),
  homeWorkflowEvidenceTable: document.querySelector("#homeWorkflowEvidenceTable"),
  homeWorkflowInterpretation: document.querySelector("#homeWorkflowInterpretation"),
  researchLead: document.querySelector("#researchLead"),
  researchChartStatus: document.querySelector("#researchChartStatus"),
  researchChartStats: document.querySelector("#researchChartStats"),
  mainChart: document.querySelector("#mainChart"),
  mainChartCaption: document.querySelector("#mainChartCaption"),
  researchCandidateStatus: document.querySelector("#researchCandidateStatus"),
  researchCandidateCards: document.querySelector("#researchCandidateCards"),
  researchCandidateTable: document.querySelector("#researchCandidateTable"),
  researchReviewStatus: document.querySelector("#researchReviewStatus"),
  researchReviewTable: document.querySelector("#researchReviewTable"),
  researchCandidateInterpretation: document.querySelector("#researchCandidateInterpretation"),
  modelTabStatus: document.querySelector("#modelTabStatus"),
  modelResearchTable: document.querySelector("#modelResearchTable"),
  modelResearchInterpretation: document.querySelector("#modelResearchInterpretation"),
  featureTabStatus: document.querySelector("#featureTabStatus"),
  featureResearchTable: document.querySelector("#featureResearchTable"),
  featureResearchInterpretation: document.querySelector("#featureResearchInterpretation"),
  posteriorTabStatus: document.querySelector("#posteriorTabStatus"),
  posteriorValidationTable: document.querySelector("#posteriorValidationTable"),
  posteriorChart: document.querySelector("#posteriorChart"),
  posteriorInterpretation: document.querySelector("#posteriorInterpretation"),
  calibrationTabStatus: document.querySelector("#calibrationTabStatus"),
  ruleCalibrationTable: document.querySelector("#ruleCalibrationTable"),
  ruleCalibrationChart: document.querySelector("#ruleCalibrationChart"),
  ruleCalibrationInterpretation: document.querySelector("#ruleCalibrationInterpretation"),
  contextTabStatus: document.querySelector("#contextTabStatus"),
  ruleContextTable: document.querySelector("#ruleContextTable"),
  ruleContextChart: document.querySelector("#ruleContextChart"),
  ruleContextInterpretation: document.querySelector("#ruleContextInterpretation"),
  reviewLead: document.querySelector("#reviewLead"),
  loadReplayBtn: document.querySelector("#loadReplayBtn"),
  reviewSummaryCards: document.querySelector("#reviewSummaryCards"),
  snapshotHistoryStatus: document.querySelector("#snapshotHistoryStatus"),
  snapshotHistoryTable: document.querySelector("#snapshotHistoryTable"),
  snapshotHistoryInterpretation: document.querySelector("#snapshotHistoryInterpretation"),
  snapshotDiffStatus: document.querySelector("#snapshotDiffStatus"),
  snapshotDiffTable: document.querySelector("#snapshotDiffTable"),
  snapshotDiffInterpretation: document.querySelector("#snapshotDiffInterpretation"),
  candidateConsistencyCards: document.querySelector("#candidateConsistencyCards"),
  candidateConsistencyChart: document.querySelector("#candidateConsistencyChart"),
  candidateConsistencyInterpretation: document.querySelector("#candidateConsistencyInterpretation"),
  manualLogStatus: document.querySelector("#manualLogStatus"),
  manualLogTable: document.querySelector("#manualLogTable"),
  manualLogInterpretation: document.querySelector("#manualLogInterpretation"),
  humanCompareStatus: document.querySelector("#humanCompareStatus"),
  humanComparisonTable: document.querySelector("#humanComparisonTable"),
  humanComparisonChart: document.querySelector("#humanComparisonChart"),
  humanComparisonInterpretation: document.querySelector("#humanComparisonInterpretation"),
  habitReviewStatus: document.querySelector("#habitReviewStatus"),
  habitReviewCards: document.querySelector("#habitReviewCards"),
  habitReviewTable: document.querySelector("#habitReviewTable"),
  habitReviewContextTable: document.querySelector("#habitReviewContextTable"),
  habitReviewChart: document.querySelector("#habitReviewChart"),
  habitReviewInterpretation: document.querySelector("#habitReviewInterpretation"),
  scorecardStatus: document.querySelector("#scorecardStatus"),
  workflowScorecardTable: document.querySelector("#workflowScorecardTable"),
  workflowEvidenceTable: document.querySelector("#workflowEvidenceTable"),
  workflowCoverageTable: document.querySelector("#workflowCoverageTable"),
  workflowScorecardChart: document.querySelector("#workflowScorecardChart"),
  workflowScorecardInterpretation: document.querySelector("#workflowScorecardInterpretation"),
  contextRunStatus: document.querySelector("#contextRunStatus"),
  contextRunTitle: document.querySelector("#contextRunTitle"),
  contextRunDetail: document.querySelector("#contextRunDetail"),
  contextRunMeta: document.querySelector("#contextRunMeta"),
  moduleRefreshButtons: Array.from(document.querySelectorAll("[data-module-refresh]")),
  collapseButtons: Array.from(document.querySelectorAll("[data-collapse-toggle]")),
  collapsiblePanels: Array.from(document.querySelectorAll("[data-collapsible]")),
};

let headerHideTimer = null;
let headerAutohideBound = false;
let tableDragState = null;
let workspaceStabilityBound = false;
let responsiveSyncTimer = null;
let monitoringAutoRefreshTimer = null;

const STATUS_LABELS = {
  ok: "已加载",
  partial: "更新中",
  error: "加载失败",
  empty: "结果有限",
  idle: "待生成",
};

const INTERPRETATION_LABELS = {
  overall_text: "总体解读",
  summary_text: "后验摘要",
  comparison_text: "层级对照",
  horizon_text: "跨窗口差异",
  boundary_text: "边界提示",
  caution_text: "使用边界",
  strictness_text: "规则松紧",
  context_text: "场景解读",
  model_text: "模型比较",
  cross_sectional_text: "横截面补充",
  feature_text: "特征依赖",
  scope_text: "使用边界",
  behavior_text: "决策风格",
  filter_text: "人工筛选增益",
  beyond_text: "系统外补充",
  candidate_text: "候选一致性",
  rule_text: "规则与场景",
  breadth_text: "变化范围",
  driver_text: "变化驱动",
  leading_rule_text: "领先规则",
  snapshot_consistency: "候选一致性",
  replay_breadth: "回放补充",
  "candidate.summary_text": "候选层解读",
  "review.overall_text": "人工复核门解读",
  "history.overall_text": "近期快照概览",
  "history.candidate_text": "候选一致性",
  "history.rule_text": "规则与场景",
  "difference.overall_text": "最近变化概览",
  "difference.breadth_text": "变化范围",
  "difference.driver_text": "变化驱动",
  source_text: "数据来源",
  alerts_text: "当前触发提醒",
  data_quality_text: "数据质量提醒",
  priority_text: "优先跟进",
  priority_summary: "优先股票摘要",
  watchlist_text: "关注清单",
  freshness_text: "更新时效",
  freshness_summary: "数据时效摘要",
  notification_summary: "通知中心摘要",
  monitoring_boundary_text: "监控边界",
  "scorecard.overall_text": "工作流总评",
  "evidence.overall_text": "证据强弱",
  "coverage.overall_text": "覆盖累积",
};

const TABLE_PRESETS = {
  homeCandidate: {
    columns: ["股票代码", "候选层级", "当前排名", "成本后超额收益", "胜率", "当前证据", "主要支持点", "主要提醒"],
    maxRows: 12,
    maxHeight: "360px",
  },
  homeReview: {
    columns: ["人工复核门", "股票代码", "当前层级", "已通过条件", "主要缺口", "复核理由", "主要风险"],
    maxRows: 12,
    maxHeight: "360px",
  },
  monitoringGroup: {
    columns: ["监控分组", "股票数", "有效行情数", "上涨数", "下跌数", "平均涨跌幅", "最新更新", "当前监控说明"],
    maxRows: 8,
    maxHeight: "320px",
  },
  monitoringAlerts: {
    columns: ["级别", "触发类型", "关注对象", "当前状态", "触发原因", "触发时间"],
    maxRows: 8,
    maxHeight: "320px",
  },
  monitoringAlertLog: {
    columns: ["触发时间", "级别", "触发类型", "关注对象", "触发原因"],
    maxRows: 8,
    maxHeight: "320px",
  },
  monitoringWatchlist: {
    columns: ["股票代码", "候选层级", "人工复核门", "最新日期", "最新价", "涨跌幅", "相对20日均量", "当前证据", "复核理由", "主要风险"],
    maxRows: 10,
    maxHeight: "420px",
  },
  monitoringReviewFocus: {
    columns: ["股票代码", "候选层级", "人工复核门", "最新日期", "最新价", "涨跌幅", "复核理由", "主要风险"],
    maxRows: 8,
    maxHeight: "320px",
  },
  candidateResearch: {
    columns: ["股票代码", "候选层级", "当前排名", "成本后超额收益", "胜率", "当前证据", "分层依据", "主要支持点", "主要提醒"],
    maxRows: 16,
    maxHeight: "420px",
  },
  reviewResearch: {
    columns: ["人工复核门", "股票代码", "当前层级", "一致性等级", "最近变动", "已通过条件", "主要缺口", "复核理由", "主要风险"],
    maxRows: 16,
    maxHeight: "420px",
  },
  modelResearch: {
    columns: ["模型", "Accuracy", "Precision", "Recall", "F1", "成本后超额收益", "胜率", "成本后最大回撤", "平均超额收益"],
    maxRows: 18,
    maxHeight: "430px",
  },
  featureResearch: {
    columns: ["配置名称", "使用的特征组", "Accuracy", "Precision", "Recall", "F1", "成本后超额收益", "胜率", "成本后最大回撤"],
    maxRows: 18,
    maxHeight: "460px",
  },
  posteriorValidation: {
    maxRows: 18,
    maxHeight: "460px",
  },
  ruleCalibration: {
    maxRows: 18,
    maxHeight: "460px",
  },
  ruleContext: {
    maxRows: 18,
    maxHeight: "460px",
  },
  snapshotHistory: {
    columns: ["时间", "股票范围", "当前候选池数量", "可人工复核数量", "当前优先关注股票", "当前相对领先规则", "当前主场景", "主要后验结论"],
    maxRows: 20,
    maxHeight: "500px",
  },
  snapshotDifference: {
    columns: ["股票代码", "变化归类", "候选层变化", "人工复核变化", "当前候选层", "当前人工复核门"],
    maxRows: 20,
    maxHeight: "460px",
  },
  manualLog: {
    columns: ["时间", "决策日期", "股票代码", "人工动作", "候选层级", "人工复核门", "当前证据", "主场景", "领先规则", "记录备注", "成本后超额收益", "胜率", "成本后最大回撤"],
    maxRows: 20,
    maxHeight: "500px",
  },
  humanCompare: {
    columns: ["对照分组", "后验天数", "样本数", "平均后续收益", "正收益比例"],
    maxRows: 16,
    maxHeight: "420px",
  },
  homeHumanCompare: {
    maxRows: 6,
    maxHeight: "280px",
  },
  habitReview: {
    maxRows: 10,
    maxHeight: "360px",
  },
  habitReviewContext: {
    maxRows: 8,
    maxHeight: "300px",
  },
  homeWorkflowScorecard: {
    maxRows: 8,
    maxHeight: "320px",
  },
  homeWorkflowEvidence: {
    maxRows: 8,
    maxHeight: "280px",
  },
  workflowScorecard: {
    maxRows: 18,
    maxHeight: "480px",
  },
  workflowEvidence: {
    maxRows: 14,
    maxHeight: "360px",
  },
  workflowCoverage: {
    maxRows: 14,
    maxHeight: "360px",
  },
};

function createInitialModuleMeta() {
  return Object.fromEntries(
    MODULE_KEYS.map((key) => [
      key,
      {
        phase: "idle",
        lastUpdatedAt: null,
        errorMessage: "",
      },
    ])
  );
}

state.moduleMeta = createInitialModuleMeta();

function getModuleMeta(key) {
  if (!state.moduleMeta[key]) {
    state.moduleMeta[key] = {
      phase: "idle",
      lastUpdatedAt: null,
      errorMessage: "",
    };
  }
  return state.moduleMeta[key];
}

function setModulePhase(key, phase, errorMessage = "") {
  const currentMeta = getModuleMeta(key);
  state.moduleMeta[key] = {
    ...currentMeta,
    phase,
    errorMessage,
    lastUpdatedAt: new Date().toISOString(),
  };
}

function markModuleLoading(key, response) {
  setModulePhase(key, hasFrontendResponseData(response) ? "refreshing" : "loading");
}

function syncModulePhaseFromResponse(key, response, fallbackPhase = "ready") {
  if (!response) {
    setModulePhase(key, "idle");
    return;
  }
  const responseState = getFrontendResponseState(response);
  if (responseState.is_error) {
    setModulePhase(key, "error", responseState.message || response.error_message || "");
    return;
  }
  if (responseState.is_empty) {
    setModulePhase(key, "empty", responseState.message || response.error_message || "");
    return;
  }
  if (responseState.is_partial && !responseState.has_data) {
    setModulePhase(key, "loading", responseState.message || response.error_message || "");
    return;
  }
  setModulePhase(key, fallbackPhase, responseState.message || response.error_message || "");
}

function hasPendingModules() {
  return Object.values(state.moduleMeta).some((moduleMeta) =>
    ["loading", "refreshing"].includes(moduleMeta.phase)
  );
}

async function withInflightRequest(key, factory) {
  if (state.inflightRequests[key]) {
    return state.inflightRequests[key];
  }
  const requestPromise = (async () => {
    try {
      return await factory();
    } finally {
      state.inflightRequests[key] = null;
    }
  })();
  state.inflightRequests[key] = requestPromise;
  return requestPromise;
}

function readLocalStorageState() {
  try {
    const rawValue = window.localStorage.getItem(LOCAL_STORAGE_KEY);
    return rawValue ? JSON.parse(rawValue) : null;
  } catch (error) {
    console.warn("Unable to read persisted frontend state", error);
    return null;
  }
}

function writeLocalStorageState() {
  try {
    window.localStorage.setItem(
      LOCAL_STORAGE_KEY,
      JSON.stringify({
        apiBase: state.apiBase,
        activePage: state.activePage,
        activeResearchTab: state.activeResearchTab,
        activeReviewTab: state.activeReviewTab,
        form: {
          researchMode: elements.researchMode?.value || "multi",
          primaryTicker: elements.primaryTicker?.value || "",
          tickerPool: elements.tickerPool?.value || "",
          startDate: elements.startDate?.value || "",
          endDate: elements.endDate?.value || "",
          modelName: elements.modelName?.value || "",
          strategyMode: elements.strategyMode?.value || "",
          rulePreset: elements.rulePreset?.value || "",
          monitoringSource: elements.monitoringSource?.value || "",
          monitoringRefresh: elements.monitoringRefresh?.value || "0",
          tradeCostPct: elements.tradeCostPct?.value || "",
          slippagePct: elements.slippagePct?.value || "",
          featureGroups: getSelectedFeatureGroups(),
        },
        runMeta: {
          lastRunAt: state.runMeta.lastRunAt,
          lastSuccessAt: state.runMeta.lastSuccessAt,
          lastCompletedSignature: state.runMeta.lastCompletedSignature,
          lastCompletedPayload: state.runMeta.lastCompletedPayload,
        },
        uiPrefs: {
          collapsedSections: state.uiPrefs.collapsedSections || {},
        },
      })
    );
  } catch (error) {
    console.warn("Unable to persist frontend state", error);
  }
}

function apiUrl(path) {
  return `${state.apiBase.replace(/\/$/, "")}${path}`;
}

async function fetchJson(path, options = {}) {
  const requestOptions = { ...options };
  const mergedHeaders = { ...(requestOptions.headers || {}) };
  const hasBody = typeof requestOptions.body !== "undefined";

  // 对 GET / HEAD 不再默认附带 application/json，避免桌面 file:// 壳里触发不必要的预检请求。
  if (hasBody && !mergedHeaders["Content-Type"]) {
    mergedHeaders["Content-Type"] = "application/json";
  }
  if (Object.keys(mergedHeaders).length > 0) {
    requestOptions.headers = mergedHeaders;
  }

  const response = await fetch(apiUrl(path), requestOptions);

  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  return response.json();
}

function normalizeFrontendStatus(status = "idle") {
  const statusText = String(status || "idle").trim().toLowerCase();
  if (["ok", "ready", "success"].includes(statusText)) {
    return "ok";
  }
  if (["partial", "warning"].includes(statusText)) {
    return "partial";
  }
  if (["empty", "no_data"].includes(statusText)) {
    return "empty";
  }
  if (["error", "failed", "failure"].includes(statusText)) {
    return "error";
  }
  if (["idle", "waiting"].includes(statusText)) {
    return "idle";
  }
  return statusText || "idle";
}

function buildFrontendStateContract(status = "empty", errorMessage = "", hasData = false) {
  const normalizedStatus = normalizeFrontendStatus(status);
  const stateCode = normalizedStatus === "ok" && !hasData ? "empty" : normalizedStatus;
  const defaultMessages = {
    ok: "当前结果已准备完成。",
    partial: "当前结果已部分可用。",
    empty: "当前结果仍有限。",
    error: "当前结果加载失败。",
    idle: "当前结果尚未生成。",
  };
  return {
    code: stateCode,
    label: STATUS_LABELS[stateCode] || stateCode,
    message: errorMessage || defaultMessages[stateCode] || "",
    has_data: Boolean(hasData),
    has_summary: false,
    has_tables: false,
    has_chart_data: false,
    has_interpretation: false,
    has_records: false,
    is_partial: stateCode === "partial",
    is_empty: stateCode === "empty",
    is_error: stateCode === "error",
    is_ready: stateCode === "ok",
  };
}

function createFrontendResponse(status = "empty", errorMessage = "", interpretation = {}) {
  const hasInterpretation = Boolean(
    interpretation && typeof interpretation === "object" && Object.keys(interpretation).length
  );
  return {
    ok: normalizeFrontendStatus(status) === "ok",
    status: normalizeFrontendStatus(status),
    error_message: errorMessage,
    state: {
      ...buildFrontendStateContract(status, errorMessage, false),
      has_interpretation: hasInterpretation,
    },
    payload_meta: {
      summary_keys: [],
      table_names: [],
      non_empty_table_names: [],
      chart_names: [],
      non_empty_chart_names: [],
      interpretation_keys: Object.keys(interpretation || {}),
      record_keys: [],
      table_count: 0,
      non_empty_table_count: 0,
      chart_count: 0,
      non_empty_chart_count: 0,
      has_summary: false,
      has_tables: false,
      has_chart_data: false,
      has_interpretation: hasInterpretation,
      has_records: false,
      has_data: false,
    },
    summary: {},
    tables: {},
    chart_data: {},
    interpretation,
    records: {},
  };
}

function textOrFallback(value, fallback = "当前无") {
  if (value === null || value === undefined) {
    return fallback;
  }
  const text = String(value).trim();
  if (!text || text === "nan" || text === "None") {
    return fallback;
  }
  return text;
}

function getAvailableFeatureGroups(sourceGroups = null) {
  const mergedGroups = [
    ...(Array.isArray(sourceGroups) ? sourceGroups : []),
    ...FRONTEND_FEATURE_GROUPS,
  ];
  const normalizedGroups = [];

  mergedGroups.forEach((groupName) => {
    const normalizedName = FRONTEND_FEATURE_GROUP_ALIASES[groupName] || groupName;
    if (normalizedName && !normalizedGroups.includes(normalizedName)) {
      normalizedGroups.push(normalizedName);
    }
  });

  return normalizedGroups;
}

function normalizeFeatureGroupSelection(groups, availableGroups = FRONTEND_FEATURE_GROUPS) {
  const normalizedAvailableGroups = getAvailableFeatureGroups(availableGroups);
  const normalizedGroups = [];

  for (const groupName of Array.isArray(groups) ? groups : []) {
    const normalizedName = FRONTEND_FEATURE_GROUP_ALIASES[groupName] || groupName;
    if (
      normalizedAvailableGroups.includes(normalizedName) &&
      !normalizedGroups.includes(normalizedName)
    ) {
      normalizedGroups.push(normalizedName);
    }
  }

  return normalizedGroups.length ? normalizedGroups : normalizedAvailableGroups;
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function toNumber(value) {
  if (typeof value === "number") {
    return Number.isFinite(value) ? value : null;
  }
  if (typeof value === "string") {
    const cleaned = value.replace(/,/g, "").replace(/%/g, "");
    const parsed = Number(cleaned);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function formatPercent(value, digits = 2, fallback = "—") {
  const numericValue = toNumber(value);
  if (numericValue === null) {
    return fallback;
  }
  return `${numericValue.toFixed(digits)}%`;
}

function formatAsRate(value, digits = 2, fallback = "—") {
  const numericValue = toNumber(value);
  if (numericValue === null) {
    return fallback;
  }
  return `${(numericValue * 100).toFixed(digits)}%`;
}

function formatNumber(value, digits = 2, fallback = "—") {
  const numericValue = toNumber(value);
  if (numericValue === null) {
    return fallback;
  }
  return numericValue.toFixed(digits);
}

function classifyTrend(value) {
  const numericValue = toNumber(value);
  if (numericValue === null || numericValue === 0) {
    return "";
  }
  return numericValue > 0 ? "value-positive" : "value-negative";
}

function setStatus(element, status, text) {
  if (!element) {
    return;
  }
  const safeStatus = status || "idle";
  const normalizedText = String(text || "").trim().toLowerCase();
  const displayText =
    !text || normalizedText === safeStatus || normalizedText === "ok" || normalizedText === "error"
      ? STATUS_LABELS[safeStatus] || safeStatus
      : text;
  element.className = `status-pill status-${safeStatus}`;
  element.textContent = displayText;
}

function isSerializedFramePayload(value) {
  return Boolean(
    value &&
      typeof value === "object" &&
      ["table", "chart", "series"].includes(value.kind)
  );
}

function makeTablePayloadFromRecords(records = []) {
  const safeRecords = Array.isArray(records) ? records : [];
  const columns = safeRecords.length ? Object.keys(safeRecords[0]) : [];
  return {
    kind: "table",
    columns,
    rows: safeRecords,
    row_count: safeRecords.length,
  };
}

function renderCards(container, items = []) {
  if (!container) {
    return;
  }
  const safeItems = Array.isArray(items) ? items.filter(Boolean) : [];
  if (!safeItems.length) {
    container.innerHTML = `<div class="empty-state">${getSectionStateMessage("empty", "摘要信息")}</div>`;
    return;
  }
  container.innerHTML = safeItems
    .map((item) => {
      const valueClass = item.trendClass || classifyTrend(item.trendValue ?? item.value);
      return `
        <article class="metric-card">
          <div class="metric-label">${textOrFallback(item.label, "")}</div>
          <div class="metric-value ${valueClass}">${textOrFallback(item.value, "—")}</div>
          <div class="metric-help">${textOrFallback(item.help, "")}</div>
        </article>
      `;
    })
    .join("");
}

function shouldShowLoadingSkeleton(stateInfo, response) {
  return (
    stateInfo?.status === "partial" &&
    ["加载中", "更新中"].includes(stateInfo?.text) &&
    !hasFrontendResponseData(response)
  );
}

function renderCardsSkeleton(container, count = 3) {
  if (!container) {
    return;
  }
  container.innerHTML = `
    <div class="skeleton-grid skeleton-grid-cards">
      ${Array.from({ length: count })
        .map(
          () => `
            <article class="skeleton-card">
              <div class="skeleton-line skeleton-line-label"></div>
              <div class="skeleton-line skeleton-line-value"></div>
              <div class="skeleton-line skeleton-line-help"></div>
            </article>
          `
        )
        .join("")}
    </div>
  `;
}

function renderTableSkeleton(container, { rows = 5, columns = 5 } = {}) {
  if (!container) {
    return;
  }
  const columnCount = Math.max(3, columns);
  const headerRow = Array.from({ length: columnCount })
    .map(() => '<span class="skeleton-line skeleton-line-cell"></span>')
    .join("");
  const bodyRows = Array.from({ length: rows })
    .map(
      () => `
        <div class="table-skeleton-row">
          ${Array.from({ length: columnCount })
            .map(() => '<span class="skeleton-line skeleton-line-cell"></span>')
            .join("")}
        </div>
      `
    )
    .join("");
  container.innerHTML = `
    <div class="table-skeleton">
      <div class="table-skeleton-row table-skeleton-head">${headerRow}</div>
      ${bodyRows}
    </div>
  `;
}

function renderInterpretationSkeleton(container, count = 2) {
  if (!container) {
    return;
  }
  container.innerHTML = `
    <div class="interpret-grid">
      ${Array.from({ length: count })
        .map(
          () => `
            <article class="interpret-card skeleton-card">
              <div class="skeleton-line skeleton-line-label"></div>
              <div class="skeleton-line skeleton-line-copy"></div>
              <div class="skeleton-line skeleton-line-copy"></div>
            </article>
          `
        )
        .join("")}
    </div>
  `;
}

function renderChartSkeleton(container) {
  if (!container) {
    return;
  }
  container.innerHTML = `
    <div class="chart-skeleton">
      <span class="skeleton-line skeleton-line-chart"></span>
      <span class="skeleton-line skeleton-line-chart short"></span>
    </div>
  `;
}

function renderCardsWithState(container, items, stateInfo, response, subject, count = 3) {
  if (shouldShowLoadingSkeleton(stateInfo, response)) {
    renderCardsSkeleton(container, count);
    return;
  }
  const safeItems = Array.isArray(items) ? items.filter(Boolean) : [];
  if (!safeItems.length) {
    container.innerHTML = `<div class="empty-state">${
      stateInfo?.emptyText || getSectionStateMessage("empty", subject)
    }</div>`;
    return;
  }
  renderCards(container, safeItems);
}

function renderTableWithState(
  container,
  tablePayload,
  stateInfo,
  response,
  subject,
  optionsOrMaxRows = 10,
  presetKey = null
) {
  if (shouldShowLoadingSkeleton(stateInfo, response)) {
    const normalizedOptions = normalizeTableRenderOptions(optionsOrMaxRows, presetKey);
    const preset = getTablePreset(normalizedOptions.presetKey);
    renderTableSkeleton(container, {
      rows: Math.min(normalizedOptions.maxRows || 6, 6),
      columns: Math.max((preset.columns || []).length || 4, 4),
    });
    return;
  }
  renderTable(
    container,
    tablePayload,
    stateInfo?.emptyText || getSectionStateMessage("empty", subject),
    optionsOrMaxRows,
    presetKey
  );
}

function renderInterpretationWithState(container, interpretation, preferredKeys, stateInfo, response) {
  if (shouldShowLoadingSkeleton(stateInfo, response)) {
    renderInterpretationSkeleton(container, 2);
    return;
  }
  renderInterpretation(container, interpretation, preferredKeys);
}

function renderChartWithState(container, chartPayload, stateInfo, response, preferredKeys = [], preferLine = false) {
  if (shouldShowLoadingSkeleton(stateInfo, response)) {
    renderChartSkeleton(container);
    return;
  }
  renderAdaptiveChart(container, chartPayload, preferredKeys, preferLine);
}

function getSectionStateMessage(kind, subject = "内容") {
  const safeSubject = textOrFallback(subject, "内容");
  const templates = {
    waiting: `运行后，这里会生成${safeSubject}。`,
    loading: `当前正在加载${safeSubject}。`,
    empty: `当前还没有可展示的${safeSubject}。`,
    limited: `当前${safeSubject}结果仍有限。`,
    stale: `当前展示仍沿用上一轮${safeSubject}，重新运行后会更新。`,
    partial: `${safeSubject}已部分可用，其他结果仍在补充。`,
    notApplicable: `当前模式下暂不适用${safeSubject}。`,
    unavailable: `当前暂时无法加载${safeSubject}。`,
  };
  return templates[kind] || templates.empty;
}

function getStateAwareEmptyText(status, subject, options = {}) {
  if (options.notApplicable) {
    return getSectionStateMessage("notApplicable", subject);
  }
  if (options.loading) {
    return getSectionStateMessage("loading", subject);
  }
  if (options.stale) {
    return getSectionStateMessage("stale", subject);
  }
  if (options.partial) {
    return getSectionStateMessage("partial", subject);
  }
  if (status === "error") {
    return getSectionStateMessage("unavailable", subject);
  }
  if (status === "empty") {
    return getSectionStateMessage("limited", subject);
  }
  if (status === "ok") {
    return getSectionStateMessage("empty", subject);
  }
  return getSectionStateMessage("waiting", subject);
}

function resolveSectionLifecycleState(response, subject, lifecycle, options = {}) {
  if (options.notApplicable) {
    return {
      status: "empty",
      text: "暂不适用",
      emptyText: getStateAwareEmptyText("empty", subject, { notApplicable: true }),
    };
  }

  const responseState = getFrontendResponseState(response);
  const responseStatus = responseState.code || null;
  const hasData = Boolean(responseState.has_data);
  const modulePhase = options.moduleKey ? getModuleMeta(options.moduleKey).phase : null;
  const isModuleLoading = modulePhase === "loading" || modulePhase === "refreshing";
  const shouldIgnoreStale = Boolean(options.ignoreStale);

  if (isModuleLoading || lifecycle.kind === "loading" || lifecycle.kind === "refreshing") {
    return {
      status: "partial",
      text: hasData ? "更新中" : "加载中",
      emptyText: getStateAwareEmptyText(responseStatus, subject, {
        loading: true,
      }),
    };
  }

  if (!shouldIgnoreStale && lifecycle.kind === "stale") {
    return {
      status: "partial",
      text: hasData ? "待更新" : "待刷新",
      emptyText: getStateAwareEmptyText(responseStatus, subject, {
        stale: true,
      }),
    };
  }

  if (modulePhase === "error" && !hasData) {
    return {
      status: "error",
      text: "加载失败",
      emptyText: responseState.message || getStateAwareEmptyText("error", subject),
    };
  }

  if (modulePhase === "empty" && !hasData) {
    return {
      status: "empty",
      text: "结果有限",
      emptyText: responseState.message || getStateAwareEmptyText("empty", subject),
    };
  }

  if (!response) {
    return {
      status: "idle",
      text: "待生成",
      emptyText: getStateAwareEmptyText("idle", subject),
    };
  }

  if (responseStatus === "error") {
    return {
      status: "error",
      text: "加载失败",
      emptyText: responseState.message || getStateAwareEmptyText("error", subject),
    };
  }

  if (responseStatus === "partial") {
    return {
      status: "partial",
      text: hasData ? "部分可用" : "结果补充中",
      emptyText:
        responseState.message ||
        getStateAwareEmptyText("partial", subject, {
          partial: true,
        }),
    };
  }

  if (responseStatus === "empty") {
    return {
      status: "empty",
      text: "结果有限",
      emptyText: responseState.message || getStateAwareEmptyText("empty", subject),
    };
  }

  if (responseStatus === "ok") {
    return {
      status: "ok",
      text: lifecycle.kind === "shared" ? "共享结果" : "最新结果",
      emptyText: getStateAwareEmptyText("ok", subject),
    };
  }

  return {
    status: responseStatus || "idle",
    text: STATUS_LABELS[responseStatus] || "待生成",
    emptyText: getStateAwareEmptyText(responseStatus, subject),
  };
}

function getInterpretationLabel(key, index = 0) {
  if (INTERPRETATION_LABELS[key]) {
    return INTERPRETATION_LABELS[key];
  }
  const tailKey = String(key).split(".").pop();
  if (INTERPRETATION_LABELS[tailKey]) {
    return INTERPRETATION_LABELS[tailKey];
  }
  return index === 0 ? "核心解读" : `补充解读 ${index + 1}`;
}

function flattenInterpretationEntries(interpretation, prefix = "") {
  if (!interpretation || typeof interpretation !== "object") {
    return [];
  }
  const entries = [];
  Object.entries(interpretation).forEach(([key, value]) => {
    const label = prefix ? `${prefix}.${key}` : key;
    if (typeof value === "string" && value.trim()) {
      entries.push([label, value]);
      return;
    }
    if (value && typeof value === "object") {
      entries.push(...flattenInterpretationEntries(value, label));
    }
  });
  return entries;
}

function renderInterpretation(container, interpretation, preferredKeys = []) {
  if (!container) {
    return;
  }
  const flattened = flattenInterpretationEntries(interpretation);
  if (!flattened.length) {
    container.innerHTML = `<div class="empty-state">${getSectionStateMessage("limited", "解读")}</div>`;
    return;
  }
  const preferredEntries = [];
  const remainingEntries = [];
  flattened.forEach(([key, value]) => {
    if (preferredKeys.includes(key)) {
      preferredEntries.push([key, value]);
    } else {
      remainingEntries.push([key, value]);
    }
  });
  const mergedEntries = [...preferredEntries, ...remainingEntries].slice(0, 6);
  container.innerHTML = mergedEntries
    .map(
      ([key, value], index) => `
        <article class="interpret-card">
          <div class="metric-label">${getInterpretationLabel(key, index)}</div>
          <div class="interpret-text">${value}</div>
        </article>
      `
    )
    .join("");
}

function getTablePreset(presetKey) {
  return TABLE_PRESETS[presetKey] || {};
}

function formatTableCellValue(column, value) {
  if (value === null || value === undefined || value === "") {
    return "—";
  }
  if (typeof value === "number") {
    if (/Accuracy|Precision|Recall|F1/.test(column)) {
      return value.toFixed(3);
    }
    if (/收益|回撤|胜率|比例|超额/.test(column)) {
      return formatAsRate(value, 2, "—");
    }
    if (/分数/.test(column)) {
      return value.toFixed(2);
    }
    if (/数量|样本数|窗口数|次数|排名|股票数|天数/.test(column)) {
      return String(Math.round(value));
    }
    return formatNumber(value, 2, "—");
  }
  return textOrFallback(value, "—");
}

function getTableCellClass(column) {
  if (/收益|回撤|胜率|比例|超额|Accuracy|Precision|Recall|F1|分数|数量|样本数|窗口数|次数|排名|天数/.test(column)) {
    return "cell-metric";
  }
  if (/理由|风险|说明|备注|证据|后验结论|股票范围|优先关注股票|支持点|缺口|条件|变动|变化|场景|规则|特征组|特征列/.test(column)) {
    return "cell-long";
  }
  return "cell-plain";
}

function getColumnWidthKind(column) {
  if (/股票代码|研究模式|当前排名|后验天数|样本数|数量|次数|分数|F1|Accuracy|Precision|Recall/.test(column)) {
    return "short";
  }
  if (/模型|策略|日期|区间|场景|规则设定|候选层级|当前层级|人工复核门|人工动作|一致性等级|最近变动|变化归类|当前候选层|当前人工复核门|对照分组|配置名称/.test(column)) {
    return "medium";
  }
  if (/使用的特征组|当前主场景|当前相对领先规则|股票范围|当前优先关注股票|主要后验结论|风险提示/.test(column)) {
    return "long";
  }
  if (/支持点|提醒|风险|理由|缺口|条件|说明|备注|证据|特征列|分层依据/.test(column)) {
    return "long";
  }
  return "medium";
}

function getColumnWidthStyle(column) {
  const kind = getColumnWidthKind(column);
  const widthMap = {
    short: "112px",
    medium: "168px",
    long: "320px",
  };
  return widthMap[kind] || widthMap.medium;
}

function prepareTablePayloadForDisplay(tablePayload, presetKey) {
  if (!tablePayload || !Array.isArray(tablePayload.rows) || !tablePayload.rows.length) {
    return tablePayload;
  }
  const preset = getTablePreset(presetKey);
  const availableColumns = tablePayload.columns || Object.keys(tablePayload.rows[0] || {});
  const selectedColumns = (preset.columns || availableColumns).filter((column) =>
    availableColumns.includes(column)
  );
  const displayColumns = selectedColumns.length ? selectedColumns : availableColumns;
  const displayRows = tablePayload.rows.map((row) =>
    Object.fromEntries(
      displayColumns.map((column) => [column, formatTableCellValue(column, row[column])])
    )
  );
  return {
    kind: "table",
    columns: displayColumns,
    rows: displayRows,
    row_count: tablePayload.row_count || tablePayload.rows.length,
  };
}

function normalizeTableRenderOptions(optionsOrMaxRows, presetKey = null) {
  const resolvedPresetKey =
    typeof optionsOrMaxRows === "object" && optionsOrMaxRows !== null
      ? optionsOrMaxRows.presetKey ?? presetKey
      : presetKey;
  const preset = getTablePreset(resolvedPresetKey);
  if (typeof optionsOrMaxRows === "number") {
    return {
      maxRows: optionsOrMaxRows,
      maxHeight: preset.maxHeight || "420px",
      presetKey: resolvedPresetKey,
    };
  }
  if (typeof optionsOrMaxRows === "object" && optionsOrMaxRows !== null) {
    return {
      maxRows: optionsOrMaxRows.maxRows ?? preset.maxRows ?? 10,
      maxHeight: optionsOrMaxRows.maxHeight ?? preset.maxHeight ?? "420px",
      presetKey: resolvedPresetKey,
    };
  }
  return {
    maxRows: preset.maxRows ?? 10,
    maxHeight: preset.maxHeight ?? "420px",
    presetKey: resolvedPresetKey,
  };
}

function renderTable(container, tablePayload, emptyText = "当前无可展示数据。", optionsOrMaxRows = 10, presetKey = null) {
  if (!container) {
    return;
  }
  const renderOptions = normalizeTableRenderOptions(optionsOrMaxRows, presetKey);
  const displayPayload = prepareTablePayloadForDisplay(tablePayload, renderOptions.presetKey);
  if (!displayPayload || !Array.isArray(displayPayload.rows) || !displayPayload.rows.length) {
    container.innerHTML = `<div class="empty-state">${emptyText}</div>`;
    return;
  }

  const columns =
    (Array.isArray(displayPayload.columns) && displayPayload.columns.length
      ? displayPayload.columns
      : Object.keys(displayPayload.rows[0] || {})).filter(Boolean);
  if (!columns.length) {
    container.innerHTML = `<div class="empty-state">${emptyText}</div>`;
    return;
  }
  const rows = displayPayload.rows.slice(0, renderOptions.maxRows);
  const colgroup = columns
    .map((column) => `<col style="width:${getColumnWidthStyle(column)}" />`)
    .join("");
  const head = columns
    .map((column) => `<th class="column-${getColumnWidthKind(column)}">${column}</th>`)
    .join("");
  const body = rows
    .map((row) => {
      const cells = columns
        .map((column) => {
          const value = row[column];
          const safeValue = formatTableCellValue(column, value);
          const cellClass = getTableCellClass(column);
          const widthKind = getColumnWidthKind(column);
          const escapedValue = escapeHtml(safeValue);
          return `<td class="column-${widthKind}"><div class="table-cell-text ${cellClass} width-${widthKind}" title="${escapedValue}">${escapedValue}</div></td>`;
        })
        .join("");
      return `<tr>${cells}</tr>`;
    })
    .join("");
  const totalRows = Number(displayPayload.row_count || displayPayload.rows.length || 0);
  const enableInnerVerticalScroll = rows.length > 6;
  const scrollClassName = enableInnerVerticalScroll
    ? "data-table-scroll has-inner-scroll"
    : "data-table-scroll";
  const scrollStyle = enableInnerVerticalScroll
    ? `style="--table-max-height:${renderOptions.maxHeight};"`
    : "";
  const footer =
    totalRows > rows.length
      ? `<div class="table-footer-note">当前展示前 ${rows.length} / 共 ${totalRows} 条；可在表内横向滚动查看更多列。</div>`
      : enableInnerVerticalScroll
        ? `<div class="table-footer-note">共 ${rows.length} 条；可在表内上下滚动查看完整表格。</div>`
      : "";

  container.innerHTML = `
    <div class="data-table-wrap">
      <div
        class="${scrollClassName}"
        ${scrollStyle}
        tabindex="0"
        role="region"
        aria-label="可横向和纵向滚动的数据表"
      >
        <div class="data-table-inner">
          <table class="data-table">
            <colgroup>${colgroup}</colgroup>
            <thead><tr>${head}</tr></thead>
            <tbody>${body}</tbody>
          </table>
        </div>
      </div>
    </div>
    ${footer}
  `;
}

function pickChartColumns(chartPayload, preferredKeys = []) {
  if (!chartPayload || !Array.isArray(chartPayload.rows) || !chartPayload.rows.length) {
    return null;
  }
  const columns = chartPayload.columns || Object.keys(chartPayload.rows[0] || {});
  const numericColumns = columns.filter((column) =>
    chartPayload.rows.some((row) => toNumber(row[column]) !== null)
  );
  if (!numericColumns.length) {
    return null;
  }

  let yKey = numericColumns[0];
  for (const preferredKey of preferredKeys) {
    const matched = numericColumns.find((column) => column.includes(preferredKey));
    if (matched) {
      yKey = matched;
      break;
    }
  }

  let xKey =
    columns.find((column) => /Date|日期|时间|研究日|决策日期/i.test(column)) ||
    columns.find((column) => column !== yKey) ||
    columns[0];

  if (xKey === yKey && columns.length > 1) {
    xKey = columns.find((column) => column !== yKey) || xKey;
  }
  return { xKey, yKey };
}

function renderLineChart(container, chartPayload, preferredKeys = []) {
  if (!container) {
    return;
  }
  const axis = pickChartColumns(chartPayload, preferredKeys);
  if (!axis) {
    container.innerHTML = `<div class="chart-empty">${getSectionStateMessage("empty", "图表序列")}</div>`;
    return;
  }

  const rows = chartPayload.rows
    .map((row) => ({
      label: textOrFallback(row[axis.xKey], "当前无"),
      y: toNumber(row[axis.yKey]),
    }))
    .filter((row) => row.y !== null)
    .slice(-60);

  if (!rows.length) {
    container.innerHTML = `<div class="chart-empty">${getSectionStateMessage("limited", "图表序列")}</div>`;
    return;
  }

  const width = 860;
  const height = 260;
  const padding = { top: 20, right: 20, bottom: 34, left: 56 };
  const minValue = Math.min(...rows.map((row) => row.y));
  const maxValue = Math.max(...rows.map((row) => row.y));
  const span = maxValue - minValue || 1;
  const chartWidth = width - padding.left - padding.right;
  const chartHeight = height - padding.top - padding.bottom;
  const xStep = rows.length > 1 ? chartWidth / (rows.length - 1) : chartWidth;
  const trendColor = rows[rows.length - 1].y - rows[0].y >= 0 ? "var(--rise)" : "var(--fall)";

  const points = rows.map((row, index) => {
    const x = padding.left + index * xStep;
    const y = padding.top + chartHeight - ((row.y - minValue) / span) * chartHeight;
    return { ...row, x, y };
  });
  const linePath = points
    .map((point, index) => `${index === 0 ? "M" : "L"} ${point.x.toFixed(2)} ${point.y.toFixed(2)}`)
    .join(" ");
  const areaPath = `${linePath} L ${points[points.length - 1].x.toFixed(2)} ${padding.top + chartHeight} L ${points[0].x.toFixed(2)} ${padding.top + chartHeight} Z`;

  const yLabels = [minValue, minValue + span / 2, maxValue];
  const gridLines = yLabels
    .map((value) => {
      const y = padding.top + chartHeight - ((value - minValue) / span) * chartHeight;
      return `
        <line class="chart-grid-line" x1="${padding.left}" y1="${y}" x2="${width - padding.right}" y2="${y}"></line>
        <text class="chart-axis-label" x="8" y="${y + 4}">${formatNumber(value)}</text>
      `;
    })
    .join("");

  const labelPoints = [
    points[0],
    points[Math.floor(points.length / 2)],
    points[points.length - 1],
  ].filter(Boolean);
  const uniqueLabelPoints = labelPoints.filter(
    (point, index, array) => array.findIndex((item) => item.x === point.x) === index
  );
  const xLabels = uniqueLabelPoints
    .map(
      (point) => `
        <text class="chart-axis-label" x="${point.x}" y="${height - 8}" text-anchor="middle">${point.label}</text>
      `
    )
    .join("");

  container.innerHTML = `
    <svg class="chart-svg" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">
      ${gridLines}
      <path class="chart-series-area" d="${areaPath}" fill="${trendColor}"></path>
      <path class="chart-series-line" d="${linePath}" stroke="${trendColor}"></path>
      <circle cx="${points[points.length - 1].x}" cy="${points[points.length - 1].y}" r="4" fill="${trendColor}"></circle>
      ${xLabels}
    </svg>
  `;
}

function renderBarChart(container, chartPayload, preferredKeys = []) {
  if (!container) {
    return;
  }
  const axis = pickChartColumns(chartPayload, preferredKeys);
  if (!axis) {
    container.innerHTML = `<div class="chart-empty">${getSectionStateMessage("empty", "分类图表数据")}</div>`;
    return;
  }

  const rows = chartPayload.rows
    .map((row) => ({
      x: textOrFallback(row[axis.xKey], "当前无"),
      y: toNumber(row[axis.yKey]),
    }))
    .filter((row) => row.y !== null)
    .slice(0, 12);

  if (!rows.length) {
    container.innerHTML = `<div class="chart-empty">${getSectionStateMessage("limited", "分类图表")}</div>`;
    return;
  }

  const width = 860;
  const height = 240;
  const padding = { top: 20, right: 20, bottom: 48, left: 52 };
  const maxAbsValue = Math.max(...rows.map((row) => Math.abs(row.y))) || 1;
  const chartWidth = width - padding.left - padding.right;
  const chartHeight = height - padding.top - padding.bottom;
  const barWidth = Math.min(54, chartWidth / Math.max(rows.length, 1) - 8);
  const step = chartWidth / Math.max(rows.length, 1);
  const zeroY = padding.top + chartHeight / 2;

  const grid = `
    <line class="chart-grid-line" x1="${padding.left}" y1="${zeroY}" x2="${width - padding.right}" y2="${zeroY}"></line>
    <text class="chart-axis-label" x="8" y="${padding.top + 4}">${formatNumber(maxAbsValue)}</text>
    <text class="chart-axis-label" x="8" y="${zeroY + 4}">0</text>
    <text class="chart-axis-label" x="8" y="${padding.top + chartHeight + 4}">${formatNumber(-maxAbsValue)}</text>
  `;

  const bars = rows
    .map((row, index) => {
      const scaledHeight = (Math.abs(row.y) / maxAbsValue) * (chartHeight / 2 - 8);
      const x = padding.left + index * step + step / 2 - barWidth / 2;
      const y = row.y >= 0 ? zeroY - scaledHeight : zeroY;
      const color = row.y >= 0 ? "var(--rise)" : "var(--fall)";
      return `
        <rect class="chart-bar" x="${x}" y="${y}" width="${barWidth}" height="${scaledHeight}" fill="${color}"></rect>
        <text class="chart-axis-label" x="${x + barWidth / 2}" y="${height - 10}" text-anchor="middle">${row.x}</text>
      `;
    })
    .join("");

  container.innerHTML = `
    <svg class="chart-svg" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">
      ${grid}
      ${bars}
    </svg>
  `;
}

function renderAdaptiveChart(container, chartPayload, preferredKeys = [], preferLine = false) {
  if (!chartPayload || !Array.isArray(chartPayload.rows) || !chartPayload.rows.length) {
    container.innerHTML = `<div class="chart-empty">${getSectionStateMessage("empty", "图表数据")}</div>`;
    return;
  }
  const axis = pickChartColumns(chartPayload, preferredKeys);
  if (!axis) {
    container.innerHTML = `<div class="chart-empty">${getSectionStateMessage("limited", "图表")}</div>`;
    return;
  }
  const dateLike = /Date|日期|时间|研究日|决策日期/i.test(axis.xKey);
  if (preferLine || dateLike) {
    renderLineChart(container, chartPayload, preferredKeys);
    return;
  }
  renderBarChart(container, chartPayload, preferredKeys);
}

function fillSelect(selectElement, options, mapper) {
  if (!selectElement) {
    return;
  }
  selectElement.innerHTML = "";
  options.forEach((option) => {
    const mapped = mapper(option);
    const optionElement = document.createElement("option");
    optionElement.value = mapped.value;
    optionElement.textContent = mapped.label;
    if (mapped.datasetMode) {
      optionElement.dataset.mode = mapped.datasetMode;
    }
    selectElement.appendChild(optionElement);
  });
}

function renderFeatureGroups(featureGroups, selectedGroups) {
  elements.featureGroupList.innerHTML = "";
  const safeFeatureGroups = getAvailableFeatureGroups(featureGroups);
  const safeSelectedGroups = normalizeFeatureGroupSelection(selectedGroups, safeFeatureGroups);
  safeFeatureGroups.forEach((group) => {
    const inputId = `feature-${group}`;
    const wrapper = document.createElement("label");
    wrapper.className = "chip";
    wrapper.innerHTML = `
      <input id="${inputId}" type="checkbox" name="featureGroup" value="${group}" ${
        safeSelectedGroups.includes(group) ? "checked" : ""
      } />
      <span>${group}</span>
    `;
    elements.featureGroupList.appendChild(wrapper);
  });
}

function applyFrontendDefaults(optionPayload) {
  const defaults = optionPayload?.defaults || FALLBACK_OPTIONS.defaults;
  elements.primaryTicker.value = defaults.primary_ticker || FALLBACK_OPTIONS.defaults.primary_ticker;
  elements.tickerPool.value = Array.isArray(defaults.ticker_pool)
    ? defaults.ticker_pool.join(",")
    : FALLBACK_OPTIONS.defaults.ticker_pool.join(",");
  elements.startDate.value = defaults.start_date || FALLBACK_OPTIONS.defaults.start_date;
  elements.endDate.value = defaults.end_date || FALLBACK_OPTIONS.defaults.end_date;
}

function getSelectedFeatureGroups() {
  return normalizeFeatureGroupSelection(
    Array.from(document.querySelectorAll('input[name="featureGroup"]:checked')).map(
      (checkbox) => checkbox.value
    ),
    state.options?.options?.feature_groups || FALLBACK_OPTIONS.options.feature_groups
  );
}

function getMonitoringConfigCatalog() {
  return state.options?.options?.monitoring || FALLBACK_OPTIONS.options.monitoring || {};
}

function getMonitoringDefaultSource() {
  return (
    getMonitoringConfigCatalog().default_source ||
    FALLBACK_OPTIONS.options.monitoring.default_source ||
    "follow_research"
  );
}

function getMonitoringSourceMode() {
  return elements.monitoringSource?.value || getMonitoringDefaultSource();
}

function getMonitoringRefreshIntervalSeconds() {
  const catalog = getMonitoringConfigCatalog();
  const validSeconds = new Set(
    (catalog.refresh_intervals || FALLBACK_OPTIONS.options.monitoring.refresh_intervals || []).map(
      (item) => Number(item.seconds || 0)
    )
  );
  const selectedSeconds = Number(elements.monitoringRefresh?.value || 0);
  return validSeconds.has(selectedSeconds) ? selectedSeconds : 0;
}

function buildMonitoringSignature(payload, runSignature = null) {
  return JSON.stringify({
    run_signature:
      runSignature ||
      state.runMeta.lastCompletedSignature ||
      buildResearchSignature(payload, {
        rulePreset: state.lastRequestRulePreset || elements.rulePreset.value,
      }),
    monitoring_source_mode: getMonitoringSourceMode(),
    monitoring_refresh_interval_seconds: getMonitoringRefreshIntervalSeconds(),
  });
}

function buildMonitoringRefreshToken(reason = "manual") {
  const intervalSeconds = getMonitoringRefreshIntervalSeconds();
  const normalizedReason = textOrFallback(reason, "manual");
  if (intervalSeconds <= 0) {
    return `${normalizedReason}:${Date.now()}`;
  }
  return `${normalizedReason}:${intervalSeconds}:${Math.floor(Date.now() / (intervalSeconds * 1000))}`;
}

function applyPersistedUiState() {
  const persistedState = state.persistedUiState || readLocalStorageState();
  if (!persistedState) {
    return;
  }

  state.persistedUiState = persistedState;
  state.activePage = persistedState.activePage || state.activePage;
  state.activeResearchTab = persistedState.activeResearchTab || state.activeResearchTab;
  state.activeReviewTab = persistedState.activeReviewTab || state.activeReviewTab;
  state.apiBase = persistedState.apiBase || state.apiBase;
  elements.apiBase.value = state.apiBase;
  state.uiPrefs.collapsedSections = {
    ...(persistedState.uiPrefs?.collapsedSections || {}),
  };

  const formState = persistedState.form || {};
  if (formState.researchMode) {
    elements.researchMode.value = formState.researchMode;
  }
  if (formState.primaryTicker) {
    elements.primaryTicker.value = formState.primaryTicker;
  }
  if (formState.tickerPool) {
    elements.tickerPool.value = formState.tickerPool;
  }
  if (formState.startDate) {
    elements.startDate.value = formState.startDate;
  }
  if (formState.endDate) {
    elements.endDate.value = formState.endDate;
  }
  if (formState.tradeCostPct) {
    elements.tradeCostPct.value = formState.tradeCostPct;
  }
  if (formState.slippagePct) {
    elements.slippagePct.value = formState.slippagePct;
  }
  if (formState.modelName) {
    elements.modelName.value = formState.modelName;
  }
  if (formState.strategyMode) {
    elements.strategyMode.value = formState.strategyMode;
  }
  if (formState.rulePreset) {
    elements.rulePreset.value = formState.rulePreset;
  }
  if (formState.monitoringSource && elements.monitoringSource) {
    elements.monitoringSource.value = formState.monitoringSource;
  }
  if (formState.monitoringRefresh !== undefined && elements.monitoringRefresh) {
    elements.monitoringRefresh.value = String(formState.monitoringRefresh);
  }

  const selectedFeatureGroups =
    normalizeFeatureGroupSelection(
      Array.isArray(formState.featureGroups) && formState.featureGroups.length
        ? formState.featureGroups
        : state.options?.defaults?.selected_feature_groups || FALLBACK_OPTIONS.defaults.selected_feature_groups,
      state.options?.options?.feature_groups || FALLBACK_OPTIONS.options.feature_groups
    );
  renderFeatureGroups(
    getAvailableFeatureGroups(
      state.options?.options?.feature_groups || FALLBACK_OPTIONS.options.feature_groups
    ),
    selectedFeatureGroups
  );

  const persistedRunMeta = persistedState.runMeta || {};
  state.runMeta.lastRunAt = persistedRunMeta.lastRunAt || null;
  state.runMeta.lastSuccessAt = persistedRunMeta.lastSuccessAt || null;
  state.runMeta.lastCompletedSignature = persistedRunMeta.lastCompletedSignature || null;
  state.runMeta.lastCompletedPayload = persistedRunMeta.lastCompletedPayload || null;
}

function buildResearchSignature(payload, extraConfig = {}) {
  const signaturePayload = {
    research_mode: payload.research_mode,
    data_source: payload.data_source,
    ticker: payload.ticker,
    ticker_list: [...(payload.ticker_list || [])],
    start_date: payload.start_date,
    end_date: payload.end_date,
    primary_model_name: payload.primary_model_name,
    primary_strategy_label: payload.primary_strategy_label,
    primary_strategy_mode: payload.primary_strategy_mode,
    trade_cost_rate: payload.trade_cost_rate,
    slippage_rate: payload.slippage_rate,
    selected_feature_groups: [...(payload.selected_feature_groups || [])],
    rule_preset: extraConfig.rulePreset || elements.rulePreset.value,
  };
  return JSON.stringify(signaturePayload);
}

function isSectionCollapsed(key) {
  return Boolean(state.uiPrefs.collapsedSections?.[key]);
}

function setSectionCollapsed(key, collapsed) {
  state.uiPrefs.collapsedSections = {
    ...state.uiPrefs.collapsedSections,
    [key]: Boolean(collapsed),
  };
}

function setCollapsibleBodyState(body, collapsed, animate = false) {
  if (!body) {
    return;
  }

  if (body._collapseFrame) {
    window.cancelAnimationFrame(body._collapseFrame);
    body._collapseFrame = null;
  }
  body.ontransitionend = null;

  const commitExpandedState = () => {
    body._collapseFrame = null;
    body.classList.remove("is-animating");
    body.classList.remove("is-collapsed");
    body.style.maxHeight = "none";
    body.style.opacity = "1";
    body.style.overflow = "hidden";
    body.setAttribute("aria-hidden", "false");
  };

  const commitCollapsedState = () => {
    body._collapseFrame = null;
    body.classList.remove("is-animating");
    body.classList.add("is-collapsed");
    body.style.maxHeight = "0px";
    body.style.opacity = "0";
    body.style.overflow = "hidden";
    body.setAttribute("aria-hidden", "true");
  };

  const currentHeight = body.getBoundingClientRect().height;

  if (!animate) {
    body.dataset.collapsed = String(collapsed);
    if (collapsed) {
      commitCollapsedState();
    } else {
      commitExpandedState();
    }
    return;
  }

  if (collapsed) {
    body.dataset.collapsed = "true";
    body.classList.add("is-animating");
    body.classList.add("is-collapsed");
    body.style.overflow = "hidden";
    body.style.maxHeight = `${Math.max(currentHeight, body.scrollHeight)}px`;
    body.style.opacity = "1";
    body.setAttribute("aria-hidden", "true");
    void body.offsetHeight;

    body._collapseFrame = window.requestAnimationFrame(() => {
      body.style.maxHeight = "0px";
      body.style.opacity = "0";
    });
    body.ontransitionend = (event) => {
      if (event.propertyName === "max-height") {
        commitCollapsedState();
      }
    };
    return;
  }

  body.dataset.collapsed = "false";
  body.classList.add("is-animating");
  body.classList.remove("is-collapsed");
  body.style.overflow = "hidden";
  body.style.maxHeight = `${Math.max(currentHeight, 0)}px`;
  body.style.opacity = currentHeight > 0 ? "1" : "0";
  body.setAttribute("aria-hidden", "false");
  void body.offsetHeight;

  body._collapseFrame = window.requestAnimationFrame(() => {
    const targetHeight = body.scrollHeight;
    body.style.maxHeight = `${targetHeight}px`;
    body.style.opacity = "1";
  });

  body.ontransitionend = (event) => {
    if (event.propertyName === "max-height") {
      commitExpandedState();
    }
  };
}

function syncCollapsibleUi({ animate = false } = {}) {
  elements.collapsiblePanels.forEach((panel) => {
    const key = panel.dataset.collapseKey;
    const collapsed = isSectionCollapsed(key);
    panel.classList.toggle("is-collapsed", collapsed);
    panel.dataset.collapsed = String(collapsed);
    const body = panel.querySelector("[data-collapse-body]");
    setCollapsibleBodyState(body, collapsed, animate);
  });

  elements.collapseButtons.forEach((button) => {
    const key = button.dataset.collapseToggle;
    const collapsed = isSectionCollapsed(key);
    button.textContent = collapsed ? "已收起" : "已展开";
    button.classList.toggle("is-collapsed", collapsed);
    button.classList.toggle("is-expanded", !collapsed);
    button.dataset.state = collapsed ? "collapsed" : "expanded";
    button.setAttribute("aria-expanded", String(!collapsed));
    button.setAttribute("aria-label", collapsed ? "点击展开当前模块" : "点击收起当前模块");
    button.title = collapsed ? "点击展开当前模块" : "点击收起当前模块";
  });
}

function toggleSectionCollapsed(key) {
  setSectionCollapsed(key, !isSectionCollapsed(key));
  syncCollapsibleUi({ animate: true });
  writeLocalStorageState();
}

function scheduleLayoutStabilitySync() {
  window.clearTimeout(responsiveSyncTimer);
  responsiveSyncTimer = window.setTimeout(() => {
    syncCollapsibleUi({ animate: false });
  }, 120);
}

function formatDateTimeText(value, fallback = "尚未运行") {
  if (!value) {
    return fallback;
  }
  const dateValue = new Date(value);
  if (Number.isNaN(dateValue.getTime())) {
    return fallback;
  }
  return dateValue.toLocaleString("zh-CN", {
    hour12: false,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function hasMeaningfulContent(value) {
  if (value === null || value === undefined) {
    return false;
  }
  if (typeof value === "string") {
    return value.trim().length > 0;
  }
  if (Array.isArray(value)) {
    return value.some((item) => hasMeaningfulContent(item));
  }
  if (isSerializedFramePayload(value)) {
    if (value.kind === "series") {
      return Number(value.row_count || 0) > 0 || Boolean(value.values?.length);
    }
    return Number(value.row_count || 0) > 0 || Boolean(value.rows?.length);
  }
  if (typeof value === "object") {
    return Object.values(value).some((item) => hasMeaningfulContent(item));
  }
  return true;
}

function getFrontendResponseState(response) {
  if (!response || typeof response !== "object") {
    return buildFrontendStateContract("idle", "", false);
  }
  const statePayload =
    response.state && typeof response.state === "object" ? response.state : {};
  const normalizedStatus = normalizeFrontendStatus(
    statePayload.code || response.status || "idle"
  );
  const hasData =
    typeof statePayload.has_data === "boolean"
      ? statePayload.has_data
      : hasMeaningfulContent(response.summary) ||
        hasMeaningfulContent(response.tables) ||
        hasMeaningfulContent(response.chart_data) ||
        hasMeaningfulContent(response.interpretation) ||
        hasMeaningfulContent(response.records);
  return {
    ...buildFrontendStateContract(
      normalizedStatus,
      statePayload.message || response.error_message || "",
      hasData
    ),
    ...statePayload,
    code: normalizedStatus === "ok" && !hasData ? "empty" : normalizedStatus,
    label:
      statePayload.label ||
      STATUS_LABELS[normalizedStatus === "ok" && !hasData ? "empty" : normalizedStatus] ||
      normalizedStatus,
    message:
      statePayload.message ||
      response.error_message ||
      buildFrontendStateContract(normalizedStatus, "", hasData).message,
    has_data: hasData,
  };
}

function hasFrontendResponseData(response) {
  return Boolean(getFrontendResponseState(response).has_data);
}

function getCurrentResultLifecycle(payload = buildResearchPayload()) {
  const currentSignature = buildResearchSignature(payload, {
    rulePreset: elements.rulePreset.value,
  });
  const workspaceResponse = state.responses.workspace;
  const hasRunResult = Boolean(state.runMeta.lastCompletedSignature && workspaceResponse);
  const workspaceState = getFrontendResponseState(workspaceResponse);
  const workspaceStatus = workspaceState.code || null;
  const configMatches = hasRunResult && currentSignature === state.runMeta.lastCompletedSignature;
  const configChanged = hasRunResult && !configMatches;
  const lastResultAt = state.runMeta.lastSuccessAt || state.runMeta.lastRunAt || null;
  const hasPendingModuleLoads = hasRunResult && hasPendingModules();

  const lifecycle = {
    currentSignature,
    hasRunResult,
    workspaceStatus,
    configMatches,
    configChanged,
    resultTimestamp: lastResultAt,
    shouldRerun: false,
    phase: state.runMeta.phase,
    kind: "idle",
    status: "idle",
    statusLabel: "当前无结果",
    title: "当前配置尚未运行",
    detail: "先运行研究工作台，前端会把当前配置对应的结果同步到三个工作区。",
  };

  if (state.runMeta.phase === "loading") {
    lifecycle.kind = hasRunResult ? "refreshing" : "loading";
    lifecycle.status = "partial";
    lifecycle.statusLabel = hasRunResult ? "正在更新" : "正在加载";
    lifecycle.title = hasRunResult ? "正在刷新当前研究结果" : "正在生成当前研究结果";
    lifecycle.detail = hasRunResult
      ? `当前仍在显示上一轮结果，后台正在按当前配置刷新。${
          lastResultAt ? `上次成功运行于 ${formatDateTimeText(lastResultAt)}。` : ""
        }`
      : "前端正在向 backend 请求当前配置对应的研究结果。";
    lifecycle.shouldRerun = false;
    return lifecycle;
  }

  if (state.runMeta.phase === "error") {
    lifecycle.kind = hasRunResult ? "error_with_previous" : "error";
    lifecycle.status = "error";
    lifecycle.statusLabel = hasRunResult ? "更新失败" : "加载失败";
    lifecycle.title = hasRunResult ? "最新一次运行未完成" : "当前结果加载失败";
    lifecycle.detail = state.runMeta.lastErrorMessage
      ? `${state.runMeta.lastErrorMessage}。${hasRunResult ? "当前仍保留上一轮可用结果。" : ""}`
      : hasRunResult
        ? "当前请求未能成功返回结果，保留上一轮可用内容供继续查看。"
        : "当前请求未能成功返回结果。";
    lifecycle.shouldRerun = true;
    return lifecycle;
  }

  if (!hasRunResult) {
    lifecycle.shouldRerun = true;
    return lifecycle;
  }

  if (configChanged) {
    lifecycle.kind = "stale";
    lifecycle.status = "partial";
    lifecycle.statusLabel = "待更新";
    lifecycle.title = "当前页面仍在显示上一轮结果";
    lifecycle.detail = `表单配置已变化，当前结果仍基于 ${formatDateTimeText(
      lastResultAt
    )} 的上一轮运行。建议重新运行以刷新三页共享结果。`;
    lifecycle.shouldRerun = true;
    return lifecycle;
  }

  if (hasPendingModuleLoads) {
    lifecycle.kind = "partial";
    lifecycle.status = "partial";
    lifecycle.statusLabel = "部分可用";
    lifecycle.title = "当前摘要已可用，其他模块仍在加载";
    lifecycle.detail = `当前工作区已经拿到核心结果，部分深层模块仍在继续加载。最新主结果时间：${formatDateTimeText(
      lastResultAt
    )}。`;
    lifecycle.shouldRerun = false;
    return lifecycle;
  }

  if (workspaceStatus === "partial") {
    lifecycle.kind = "partial";
    lifecycle.status = "partial";
    lifecycle.statusLabel = "部分可用";
    lifecycle.title = state.runMeta.reusedLastResult ? "当前结果已复用" : "当前结果已同步到工作区";
    lifecycle.detail = `${
      workspaceState.message || "当前配置已经运行，但结果还处于部分可用状态。"
    } 最新结果时间：${formatDateTimeText(lastResultAt)}。`;
    lifecycle.shouldRerun = false;
    return lifecycle;
  }

  if (workspaceStatus === "empty") {
    lifecycle.kind = "partial";
    lifecycle.status = "empty";
    lifecycle.statusLabel = "部分可用";
    lifecycle.title = state.runMeta.reusedLastResult ? "当前结果已复用" : "当前结果已同步到工作区";
    lifecycle.detail = `${
      workspaceState.message || "当前配置已经运行，但部分结果仍有限。"
    } 最新结果时间：${formatDateTimeText(lastResultAt)}。`;
    lifecycle.shouldRerun = false;
    return lifecycle;
  }

  lifecycle.kind = state.runMeta.reusedLastResult ? "shared" : "fresh";
  lifecycle.status = "ok";
  lifecycle.statusLabel = state.runMeta.reusedLastResult ? "共享结果" : "最新结果";
  lifecycle.title = state.runMeta.reusedLastResult ? "当前结果已复用" : "当前结果已同步到工作区";
  lifecycle.detail = `当前三个工作区正在共享同一轮研究结果。最新结果时间：${formatDateTimeText(lastResultAt)}。`;
  lifecycle.shouldRerun = false;
  return lifecycle;
}

function buildResearchPayload() {
  const selectedFeatureGroups = normalizeFeatureGroupSelection(
    getSelectedFeatureGroups(),
    state.options?.options?.feature_groups || FALLBACK_OPTIONS.options.feature_groups
  );
  const strategyOption = elements.strategyMode.options[elements.strategyMode.selectedIndex];
  const tickerList = elements.tickerPool.value
    .split(/[,\n，]/)
    .map((value) => value.trim().toUpperCase())
    .filter(Boolean);
  const primaryTicker = textOrFallback(
    elements.primaryTicker.value || tickerList[0],
    ""
  ).toUpperCase();

  return {
    research_mode: elements.researchMode.value,
    data_source: "主数据源",
    ticker: primaryTicker,
    ticker_list:
      elements.researchMode.value === "multi"
        ? tickerList
        : [primaryTicker].filter(Boolean),
    start_date: elements.startDate.value,
    end_date: elements.endDate.value,
    primary_model_name: elements.modelName.value,
    primary_strategy_label: elements.strategyMode.value,
    primary_strategy_mode: strategyOption?.dataset.mode || "long_short",
    trade_cost_rate: Number(elements.tradeCostPct.value || 0) / 100,
    slippage_rate: Number(elements.slippagePct.value || 0) / 100,
    selected_feature_groups: selectedFeatureGroups,
  };
}

function buildSingleStockExtensionRequestPayload(payload, options = {}) {
  return {
    ...payload,
    include_model_research: Boolean(options.includeModelResearch),
    include_feature_research: Boolean(options.includeFeatureResearch),
    include_experiment_research: Boolean(options.includeExperimentResearch),
  };
}

function resolveRuleConfig(rulePreset) {
  const presetMap = {
    严格: {
      min_excess_return: 0.03,
      min_win_rate: 0.58,
      min_positive_window_count: 2,
      max_drawdown: -0.12,
      max_rank_position: 1,
      candidate_min_core_pass_count: 4,
      watch_min_core_pass_count: 2,
      require_positive_robustness_for_candidate: true,
      allow_watch_on_near_flat_excess: false,
      block_severe_drawdown: true,
      review_min_consistency_score: 58,
      review_require_positive_window_support: true,
      review_defer_on_recent_downgrade: true,
      review_settings_sensitive_penalty: true,
      review_drawdown_caution_threshold: -0.15,
      preferred_holding_horizon: 5,
      holding_rule_label: "短持确认",
      review_rule_label: "偏严格复核",
      risk_rule_label: "回撤约束较强",
    },
    中性: {
      min_excess_return: 0,
      min_win_rate: 0.55,
      min_positive_window_count: 1,
      max_drawdown: -0.18,
      max_rank_position: 2,
      candidate_min_core_pass_count: 4,
      watch_min_core_pass_count: 2,
      require_positive_robustness_for_candidate: false,
      allow_watch_on_near_flat_excess: true,
      block_severe_drawdown: true,
      review_min_consistency_score: 55,
      review_require_positive_window_support: false,
      review_defer_on_recent_downgrade: false,
      review_settings_sensitive_penalty: true,
      review_drawdown_caution_threshold: -0.18,
      preferred_holding_horizon: 10,
      holding_rule_label: "平衡持有",
      review_rule_label: "平衡复核",
      risk_rule_label: "标准风险闸",
    },
    宽松: {
      min_excess_return: -0.01,
      min_win_rate: 0.5,
      min_positive_window_count: 0,
      max_drawdown: -0.25,
      max_rank_position: 3,
      candidate_min_core_pass_count: 3,
      watch_min_core_pass_count: 2,
      require_positive_robustness_for_candidate: false,
      allow_watch_on_near_flat_excess: true,
      block_severe_drawdown: false,
      review_min_consistency_score: 50,
      review_require_positive_window_support: false,
      review_defer_on_recent_downgrade: false,
      review_settings_sensitive_penalty: false,
      review_drawdown_caution_threshold: -0.22,
      preferred_holding_horizon: 10,
      holding_rule_label: "平衡持有",
      review_rule_label: "偏宽松复核",
      risk_rule_label: "宽松风险闸",
    },
    一致性优先: {
      min_excess_return: 0,
      min_win_rate: 0.55,
      min_positive_window_count: 1,
      max_drawdown: -0.18,
      max_rank_position: 2,
      candidate_min_core_pass_count: 4,
      watch_min_core_pass_count: 2,
      require_positive_robustness_for_candidate: true,
      allow_watch_on_near_flat_excess: true,
      block_severe_drawdown: true,
      review_min_consistency_score: 65,
      review_require_positive_window_support: true,
      review_defer_on_recent_downgrade: true,
      review_settings_sensitive_penalty: true,
      review_drawdown_caution_threshold: -0.16,
      preferred_holding_horizon: 10,
      holding_rule_label: "平衡持有",
      review_rule_label: "一致性优先",
      risk_rule_label: "降级惩罚更强",
    },
    风险优先: {
      min_excess_return: 0,
      min_win_rate: 0.56,
      min_positive_window_count: 1,
      max_drawdown: -0.12,
      max_rank_position: 2,
      candidate_min_core_pass_count: 4,
      watch_min_core_pass_count: 2,
      require_positive_robustness_for_candidate: true,
      allow_watch_on_near_flat_excess: false,
      block_severe_drawdown: true,
      review_min_consistency_score: 58,
      review_require_positive_window_support: true,
      review_defer_on_recent_downgrade: true,
      review_settings_sensitive_penalty: true,
      review_drawdown_caution_threshold: -0.12,
      preferred_holding_horizon: 5,
      holding_rule_label: "短持风控",
      review_rule_label: "风险优先复核",
      risk_rule_label: "强回撤闸门",
    },
    延伸持有: {
      min_excess_return: 0.01,
      min_win_rate: 0.55,
      min_positive_window_count: 2,
      max_drawdown: -0.16,
      max_rank_position: 2,
      candidate_min_core_pass_count: 4,
      watch_min_core_pass_count: 2,
      require_positive_robustness_for_candidate: true,
      allow_watch_on_near_flat_excess: false,
      block_severe_drawdown: true,
      review_min_consistency_score: 60,
      review_require_positive_window_support: true,
      review_defer_on_recent_downgrade: false,
      review_settings_sensitive_penalty: true,
      review_drawdown_caution_threshold: -0.18,
      preferred_holding_horizon: 20,
      holding_rule_label: "延伸持有",
      review_rule_label: "延伸确认复核",
      risk_rule_label: "证据优先风险闸",
    },
  };
  return presetMap[rulePreset] || presetMap["中性"];
}

function buildMultiStockRequestPayload(payload) {
  return {
    ...payload,
    ranking_metric: state.options?.defaults?.ranking_metric || "成本后超额收益",
    ranking_top_n: "全部",
    ranking_sort_ascending: false,
  };
}

function buildCandidateRequestPayload(payload, multiStockResponse, rulePreset, ruleConfig) {
  return {
    summary_rows: multiStockResponse?.tables?.summary_df?.rows || [],
    ranking_rows: multiStockResponse?.tables?.ranking_full_df?.rows || [],
    rule_preset: rulePreset,
    rule_config: ruleConfig,
    stock_pool_context: payload.ticker_list.join("、"),
    model_name: payload.primary_model_name,
    strategy_mode: payload.primary_strategy_label,
    transaction_cost_pct: Number((payload.trade_cost_rate || 0) * 100),
    slippage_pct: Number((payload.slippage_rate || 0) * 100),
    start_date: payload.start_date,
    end_date: payload.end_date,
  };
}

function buildSharedRulePayload(payload, multiStockResponse, ruleConfig) {
  return {
    ...payload,
    summary_rows: multiStockResponse?.tables?.summary_df?.rows || [],
    ranking_rows: multiStockResponse?.tables?.ranking_full_df?.rows || [],
    data_source: payload.data_source,
    current_rule_config: ruleConfig,
    selected_ranking_metric: state.options?.defaults?.ranking_metric || "成本后超额收益",
    ranking_sort_ascending: false,
  };
}

function extractMultiStockResponseFromWorkspace(workspaceResponse) {
  if (!workspaceResponse) {
    return null;
  }
  const workspaceTables = workspaceResponse.tables || {};
  const nestedMultiStock =
    workspaceResponse.records?.workspace_state?.multi_stock_research || null;
  const nestedTables = nestedMultiStock?.tables || {};
  const nestedChartData = nestedMultiStock?.chart_data || {};
  const nestedSummary = nestedMultiStock?.summary || {};
  const nestedInterpretation = nestedMultiStock?.interpretation || {};
  const summaryTable = workspaceTables.summary_df || nestedTables.summary_df;
  if (!summaryTable?.rows?.length) {
    return null;
  }
  return {
    ok: nestedMultiStock?.ok ?? workspaceResponse.ok,
    status: nestedMultiStock?.status || workspaceResponse.status || "ok",
    error_message: nestedMultiStock?.error_message || "",
    summary: {
      executed_count:
        nestedSummary.executed_count || workspaceResponse.summary?.cross_sectional_executed_count || 0,
      working_count:
        nestedSummary.working_count || workspaceResponse.summary?.cross_sectional_working_count || 0,
      has_ranking:
        nestedSummary.has_ranking ?? Boolean((workspaceTables.ranking_full_df || nestedTables.ranking_full_df)?.rows?.length),
    },
    tables: {
      summary_df: summaryTable,
      ranking_full_df: workspaceTables.ranking_full_df || nestedTables.ranking_full_df,
      ranking_display_df:
        workspaceTables.ranking_display_df || nestedTables.ranking_display_df,
    },
    chart_data: {
      cross_sectional_chart_df:
        workspaceResponse.chart_data?.cross_sectional_summary_df ||
        nestedChartData.cross_sectional_chart_df,
      ranking_chart_df:
        workspaceResponse.chart_data?.ranking_chart_df || nestedChartData.ranking_chart_df,
    },
    interpretation: {
      cross_sectional_text:
        workspaceResponse.interpretation?.cross_sectional_text ||
        nestedInterpretation.cross_sectional_text ||
        "当前横截面研究结果仍有限。",
    },
  };
}

function resetDeepResearchResponses() {
  state.responses.modelResearch = null;
  state.responses.featureResearch = null;
  state.responses.posterior = null;
  state.responses.ruleCalibration = null;
  state.responses.ruleContext = null;
  setModulePhase("modelResearch", "idle");
  setModulePhase("featureResearch", "idle");
  setModulePhase("posteriorValidation", "idle");
  setModulePhase("ruleCalibration", "idle");
  setModulePhase("ruleContext", "idle");
}

function isDeepResearchTab(tabName) {
  return ["posterior", "calibration", "context"].includes(tabName);
}

function isOnDemandResearchTab(tabName) {
  return ["model", "feature", "posterior", "calibration", "context"].includes(tabName);
}

function createModuleErrorResponse(errorMessage, interpretation = {}) {
  return createFrontendResponse("error", errorMessage, interpretation);
}

function setActivePage(pageName) {
  state.activePage = pageName;
  const pageMap = {
    home: elements.pageHome,
    research: elements.pageResearch,
    review: elements.pageReview,
  };
  Object.entries(pageMap).forEach(([name, element]) => {
    element.classList.toggle("is-active", name === pageName);
  });
  elements.navButtons.forEach((button) => {
    button.classList.toggle("is-active", button.dataset.pageTarget === pageName);
  });
  writeLocalStorageState();
  window.requestAnimationFrame(() => {
    renderContextStrip();
    renderWorkflowHint();
    renderHomePage();
    renderResearchPage();
    renderReviewPage();
    scheduleLayoutStabilitySync();
    scheduleMonitoringAutoRefresh();
    if (pageName === "research" && isOnDemandResearchTab(state.activeResearchTab)) {
      void ensureResearchTabData(state.activeResearchTab, { render: true });
    }
  });
}

function setActiveResearchTab(tabName) {
  state.activeResearchTab = tabName;
  elements.researchTabButtons.forEach((button) => {
    const isActive = button.dataset.researchTab === tabName;
    button.classList.toggle("is-active", isActive);
  });
  document.querySelectorAll("[id^='research-tab-']").forEach((panel) => {
    panel.classList.toggle("is-active", panel.id === `research-tab-${tabName}`);
  });
  writeLocalStorageState();
  window.requestAnimationFrame(() => {
    renderResearchPage();
    scheduleLayoutStabilitySync();
    if (isOnDemandResearchTab(tabName)) {
      void ensureResearchTabData(tabName, { render: true });
    }
  });
}

function setActiveReviewTab(tabName) {
  state.activeReviewTab = tabName;
  elements.reviewTabButtons.forEach((button) => {
    const isActive = button.dataset.reviewTab === tabName;
    button.classList.toggle("is-active", isActive);
  });
  document.querySelectorAll("[id^='review-tab-']").forEach((panel) => {
    panel.classList.toggle("is-active", panel.id === `review-tab-${tabName}`);
  });
  writeLocalStorageState();
  window.requestAnimationFrame(() => {
    renderReviewPage();
    scheduleLayoutStabilitySync();
    if (["manual", "human", "habit"].includes(tabName)) {
      void loadManualDecisionReview({ force: false, render: true });
    }
    if (
      tabName === "scorecard" &&
      !state.responses.replay &&
      !state.inflightRequests.replayWorkflow &&
      getModuleMeta("replayWorkflow").phase === "idle"
    ) {
      void loadReplayWorkflow({ force: false });
    }
  });
}

function handleWorkspaceShortcut(shortcut) {
  const normalizedShortcut = textOrFallback(shortcut, "home");
  if (normalizedShortcut === "home") {
    setActivePage("home");
    return;
  }
  if (normalizedShortcut === "research") {
    setActivePage("research");
    return;
  }
  if (normalizedShortcut.startsWith("review:")) {
    const reviewTab = normalizedShortcut.split(":")[1] || "snapshots";
    setActivePage("review");
    setActiveReviewTab(reviewTab);
  }
}

function revealHeader() {
  if (!document.body.classList.contains("topbar-autohide")) {
    return;
  }
  clearTimeout(headerHideTimer);
  document.body.classList.add("header-revealed");
}

function scheduleHeaderHide(delay = 120) {
  if (!document.body.classList.contains("topbar-autohide")) {
    return;
  }
  clearTimeout(headerHideTimer);
  headerHideTimer = window.setTimeout(() => {
    const topbarHasFocus = elements.topbar?.contains(document.activeElement);
    if (!elements.topbar?.matches(":hover") && !topbarHasFocus) {
      document.body.classList.remove("header-revealed");
    }
  }, delay);
}

function setupHeaderAutohide() {
  if (headerAutohideBound) {
    return;
  }
  if (!window.matchMedia("(hover: hover)").matches) {
    document.body.classList.remove("topbar-autohide");
    document.body.classList.add("header-revealed");
    headerAutohideBound = true;
    return;
  }

  document.body.classList.add("topbar-autohide");
  document.body.classList.remove("header-revealed");

  document.addEventListener("mousemove", (event) => {
    if (event.clientY <= 32) {
      revealHeader();
      return;
    }
    if (!elements.topbar?.matches(":hover")) {
      scheduleHeaderHide(100);
    }
  });

  elements.topbar?.addEventListener("mouseenter", revealHeader);
  elements.topbar?.addEventListener("mouseleave", () => scheduleHeaderHide(120));
  window.addEventListener("scroll", () => {
    if (window.scrollY > 20 && !elements.topbar?.matches(":hover")) {
      scheduleHeaderHide(80);
    }
  });
  headerAutohideBound = true;
}

function bindTableDragScroll() {
  if (document.body.dataset.tableDragBound === "true") {
    return;
  }
  document.body.dataset.tableDragBound = "true";

  document.addEventListener("pointerdown", (event) => {
    const scrollContainer = event.target.closest(".data-table-scroll");
    if (!scrollContainer) {
      return;
    }
    if (scrollContainer.scrollWidth <= scrollContainer.clientWidth + 4) {
      return;
    }
    if (
      event.target.closest(
        "button, a, input, textarea, select, label, .module-toggle-button, .module-refresh-button"
      )
    ) {
      return;
    }

    tableDragState = {
      wrap: scrollContainer,
      startX: event.clientX,
      startScrollLeft: scrollContainer.scrollLeft,
      pointerId: event.pointerId,
    };
    scrollContainer.classList.add("is-draggable");
    scrollContainer.setPointerCapture?.(event.pointerId);
  });

  document.addEventListener("pointermove", (event) => {
    if (!tableDragState || event.pointerId !== tableDragState.pointerId) {
      return;
    }
    const deltaX = event.clientX - tableDragState.startX;
    if (Math.abs(deltaX) <= 4) {
      return;
    }
    tableDragState.wrap.classList.add("is-dragging");
    tableDragState.wrap.scrollLeft = tableDragState.startScrollLeft - deltaX;
    event.preventDefault();
  });

  const clearTableDrag = (event) => {
    if (!tableDragState) {
      return;
    }
    if (event && event.pointerId !== undefined && event.pointerId !== tableDragState.pointerId) {
      return;
    }
    const wrap = tableDragState.wrap;
    wrap.classList.remove("is-dragging");
    wrap.classList.add("is-draggable");
    try {
      wrap.releasePointerCapture?.(tableDragState.pointerId);
    } catch (error) {
      void error;
    }
    tableDragState = null;
  };

  document.addEventListener("pointerup", clearTableDrag);
  document.addEventListener("pointercancel", clearTableDrag);
  document.addEventListener("mouseleave", () => clearTableDrag());
  window.addEventListener("blur", () => clearTableDrag());
}

function setupWorkspaceStabilityBindings() {
  if (workspaceStabilityBound) {
    return;
  }
  const handleResponsiveChange = () => {
    if (tableDragState) {
      tableDragState.wrap?.classList.remove("is-dragging");
      tableDragState = null;
    }
    scheduleLayoutStabilitySync();
  };
  window.addEventListener("resize", handleResponsiveChange);
  window.addEventListener("orientationchange", handleResponsiveChange);
  workspaceStabilityBound = true;
}

function clearMonitoringAutoRefreshTimer() {
  if (monitoringAutoRefreshTimer) {
    window.clearTimeout(monitoringAutoRefreshTimer);
    monitoringAutoRefreshTimer = null;
  }
}

function scheduleMonitoringAutoRefresh() {
  clearMonitoringAutoRefreshTimer();
  const refreshIntervalSeconds = getMonitoringRefreshIntervalSeconds();
  const hasCompletedResearch =
    Boolean(state.runMeta.lastCompletedPayload || state.lastRequestPayload);
  if (
    refreshIntervalSeconds <= 0 ||
    !hasCompletedResearch ||
    document.hidden ||
    state.activePage !== "home" ||
    state.runMeta.phase === "loading"
  ) {
    return;
  }

  monitoringAutoRefreshTimer = window.setTimeout(async () => {
    if (
      document.hidden ||
      state.activePage !== "home" ||
      state.runMeta.phase === "loading" ||
      state.inflightRequests.marketMonitoring
    ) {
      scheduleMonitoringAutoRefresh();
      return;
    }

    try {
      await loadMonitoringSnapshot({
        force: true,
        render: true,
        refreshToken: buildMonitoringRefreshToken("auto"),
      });
    } finally {
      scheduleMonitoringAutoRefresh();
    }
  }, refreshIntervalSeconds * 1000);
}

function getLatestSnapshotRow() {
  const rows = state.responses.snapshots?.tables?.history_display_df?.rows || [];
  return rows[0] || null;
}

function getResponseSemanticSummary(response) {
  return response?.summary?.semantic_summary || response?.records?.semantic_summary || {};
}

function getLatestSnapshotSemanticSummary() {
  const snapshots = state.responses.snapshots;
  const latestSnapshot = getLatestSnapshotRow();
  return (
    snapshots?.summary?.semantic_summary || {
      leading_rule:
        snapshots?.summary?.latest_leading_rule ||
        latestSnapshot?.["当前相对领先规则"] ||
        "",
      context_label:
        snapshots?.summary?.latest_context_label ||
        latestSnapshot?.["当前主场景"] ||
        "",
      posterior_summary:
        snapshots?.summary?.latest_posterior_summary ||
        latestSnapshot?.["主要后验结论"] ||
        "",
      risk_note:
        snapshots?.summary?.latest_risk_note ||
        latestSnapshot?.["当前风险提示"] ||
        "",
    }
  );
}

function buildConfigTablePayload(payload) {
  const workspaceSummary = state.responses.workspace?.summary || {};
  const sourceLabel = textOrFallback(
    workspaceSummary.data_source_label,
    payload.data_source === "主数据源" ? "主数据源（真实市场主线）" : payload.data_source
  );
  const sourceRoleLabel = textOrFallback(
    workspaceSummary.data_source_mode_label,
    payload.data_source === "主数据源" ? "运营主线" : payload.data_source === "上传文件" ? "自定义研究" : "演示 / 兜底"
  );
  const sourceSummaryText = textOrFallback(
    workspaceSummary.data_source_summary_text,
    payload.data_source === "主数据源"
      ? "当前运行以真实市场主线作为默认入口；近实时监控优先使用 qt.gtimg。"
      : payload.data_source === "上传文件"
        ? "当前运行使用上传数据。"
        : "当前运行使用内置样例。"
  );
  const historicalInputText = textOrFallback(
    workspaceSummary.data_source_historical_text,
    payload.data_source === "主数据源"
      ? "当前历史研究输入：内置样例（若无上传数据）"
      : payload.data_source === "上传文件"
        ? "当前历史研究输入：上传数据"
        : "当前历史研究输入：内置样例"
  );
  return makeTablePayloadFromRecords([
    {
      研究模式: payload.research_mode === "multi" ? "多股票研究" : "单股票研究",
      数据源角色: `${sourceLabel} / ${sourceRoleLabel}`,
      主展示股票: textOrFallback(payload.ticker, "当前无"),
      股票范围: payload.ticker_list?.join("、") || textOrFallback(payload.ticker, "当前无"),
      日期区间: `${textOrFallback(payload.start_date, "当前无")} ~ ${textOrFallback(payload.end_date, "当前无")}`,
      主模型: textOrFallback(payload.primary_model_name, "当前无"),
      主策略: textOrFallback(payload.primary_strategy_label, "当前无"),
      候选规则预设: textOrFallback(elements.rulePreset.value, "当前无"),
      特征组: payload.selected_feature_groups?.join(" / ") || "当前无",
      数据源说明: `${sourceSummaryText} / ${historicalInputText}`,
    },
  ]);
}

function buildHomeSemanticCards() {
  const ruleCalibration = state.responses.ruleCalibration;
  const ruleContext = state.responses.ruleContext;
  const calibrationSemantic = getResponseSemanticSummary(ruleCalibration);
  const contextSemantic = getResponseSemanticSummary(ruleContext);
  const snapshotSemantic = getLatestSnapshotSemanticSummary();
  const leadingRule =
    calibrationSemantic.leading_rule ||
    ruleCalibration?.summary?.leading_rule ||
    snapshotSemantic.leading_rule ||
    "当前无";
  const currentContext =
    contextSemantic.context_label ||
    ruleContext?.summary?.context_label ||
    ruleContext?.summary?.leading_context ||
    snapshotSemantic.context_label ||
    "当前无";
  const posteriorSummary =
    snapshotSemantic.posterior_summary || "当前后验摘要仍有限。";
  const riskNote =
    snapshotSemantic.risk_note || "当前仍需谨慎复核。";
  return [
    {
      label: "当前相对领先规则",
      value: textOrFallback(leadingRule, "当前无"),
      help: "优先读取规则校准层的当前相对领先规则，快照只作回退。",
    },
    {
      label: "当前主场景",
      value: textOrFallback(currentContext, "当前无"),
      help: "优先读取规则场景层的当前主场景，快照只作回退。",
    },
    {
      label: "后验摘要",
      value: textOrFallback(posteriorSummary, "当前无"),
      help: "统一读取研究层的后验摘要，不把提醒层信息混进来。",
    },
    {
      label: "风险提示",
      value: textOrFallback(riskNote, "当前仍需谨慎复核。"),
      help: "统一表示当前主要谨慎点，保持人工决策辅助定位。",
    },
  ];
}

function buildHomeMonitoringCards() {
  const monitoring = state.responses.monitoring;
  if (!monitoring) {
    return [];
  }
  const priorityCard = monitoring?.records?.priority_card || {};
  const monitoringSummary = monitoring?.summary || {};
  const monitoringSemantic = getResponseSemanticSummary(monitoring);
  const requestedSourceLabel = textOrFallback(
    monitoringSummary.requested_source_label,
    "当前无"
  );
  const requestedSourceDetailText = textOrFallback(
    monitoringSummary.requested_source_detail_text,
    requestedSourceLabel
  );
  const activeSourceLabel = textOrFallback(
    monitoringSummary.active_source_label || monitoringSummary.source_label,
    "当前无"
  );
  const activeSourceDetailText = textOrFallback(
    monitoringSummary.active_source_detail_text,
    activeSourceLabel
  );
  const freshnessLabel = textOrFallback(monitoringSummary.freshness_label, "当前无");
  const fallbackReason = textOrFallback(monitoringSummary.fallback_reason, "");
  const fallbackStateLabel = textOrFallback(monitoringSummary.fallback_state_label, "当前无回退");
  const fallbackSummaryText = textOrFallback(
    monitoringSummary.fallback_summary_text,
    monitoringSummary.fallback_active
      ? `${fallbackStateLabel} / ${fallbackReason || textOrFallback(monitoringSummary.recent_provider_event, "当前回退仍有限")}`
      : "当前无回退"
  );
  const sourceQualityLabel = textOrFallback(
    monitoringSummary.source_quality_label,
    freshnessLabel
  );
  const recentProviderEvent = textOrFallback(
    monitoringSummary.recent_provider_event,
    "当前无 provider 事件"
  );
  const recencyHelp = monitoringSummary.fallback_active
    ? `${freshnessLabel} / ${fallbackStateLabel} / ${fallbackReason || recentProviderEvent}`
    : `${freshnessLabel} / ${textOrFallback(monitoringSummary.fetched_at_text, "当前无更新")}`;
  const notificationSummary = textOrFallback(
    monitoringSummary.notification_summary || monitoringSemantic.notification_summary,
    `${textOrFallback(monitoringSummary.latest_alert_group, "当前无")} / ${textOrFallback(
      monitoringSummary.latest_alert_title,
      "当前无提醒"
    )}`
  );
  const prioritySummary = textOrFallback(
    monitoringSummary.priority_summary || monitoringSemantic.priority_summary,
    "当前优先股票监控摘要仍有限。"
  );
  const priorityReason = textOrFallback(
    monitoringSummary.priority_reason ||
      monitoringSemantic.priority_reason ||
      priorityCard.reason_summary,
    "当前优先关注理由仍有限。"
  );
  const riskNote = textOrFallback(
    monitoringSummary.risk_note || monitoringSemantic.risk_note || priorityCard.risk_summary,
    "当前风险提示仍有限。"
  );
  const freshnessSummary = textOrFallback(
    monitoringSummary.freshness_summary || monitoringSemantic.freshness_summary,
    recencyHelp
  );
  const sourceSemanticsText = textOrFallback(
    monitoringSummary.source_semantics_text,
    `请求源 ${requestedSourceDetailText} / 实际输出 ${activeSourceDetailText} / ${sourceQualityLabel} / ${fallbackSummaryText}`
  );

  return [
    {
      label: "通知中心状态",
      value: textOrFallback(monitoringSummary.notification_center_status, "当前平稳"),
      help: notificationSummary,
    },
    {
      label: "新提醒 / 警示",
      value: `${toNumber(monitoringSummary.new_alert_count, 0)} / ${toNumber(
        monitoringSummary.warning_alert_count,
        0
      )}`,
      help:
        `关注 ${toNumber(monitoringSummary.attention_alert_count, 0)} / ` +
        `信息 ${toNumber(monitoringSummary.info_alert_count, 0)}`,
    },
    {
      label: "当前优先关注股票",
      value: textOrFallback(priorityCard.ticker || monitoringSummary.priority_ticker, "当前无"),
      help: prioritySummary,
    },
    {
      label: "最新价 / 涨跌幅",
      value: textOrFallback(priorityCard.last_price_text, "—"),
      help:
        textOrFallback(priorityCard.change_text, "—") +
        " / " +
        textOrFallback(priorityCard.last_update_text, "当前无更新"),
      trendClass: classifyTrend(toNumber(priorityCard.change_pct)),
      trendValue: priorityCard.change_pct,
    },
    {
      label: "当前层级 / 复核门",
      value: `${textOrFallback(priorityCard.candidate_tier, "当前无")} / ${textOrFallback(priorityCard.review_status, "当前无")}`,
      help: priorityReason,
    },
    {
      label: "数据源 / 时效",
      value: `${activeSourceLabel} / ${freshnessLabel}`,
      help: `${sourceSemanticsText} / ${freshnessSummary} / ${riskNote}`,
    },
    {
      label: "去重抑制 / 数据质量",
      value: `${toNumber(monitoringSummary.suppressed_alert_count, 0)} / ${toNumber(
        monitoringSummary.data_quality_alert_count,
        0
      )}`,
      help:
        `请求 ${requestedSourceLabel} / 实际 ${activeSourceLabel} / ` +
        `${textOrFallback(monitoringSummary.fetched_at_text, "当前无更新")}`,
    },
    {
      label: "当前提醒总量",
      value: `${toNumber(monitoringSummary.alert_count, 0)} 条`,
      help:
        `${textOrFallback(monitoringSummary.latest_alert_group, "当前无")} / ` +
        `${textOrFallback(monitoringSummary.latest_alert_title, "当前无提醒")}`,
    },
  ];
}

function buildHomeHeroCards(payload) {
  const workspace = state.responses.workspace;
  const candidate = state.responses.candidate;
  const snapshots = state.responses.snapshots;
  const manualDecisions = state.responses.manualDecisions;
  const calibrationSemantic = getResponseSemanticSummary(state.responses.ruleCalibration);
  const contextSemantic = getResponseSemanticSummary(state.responses.ruleContext);
  const snapshotSemantic = getLatestSnapshotSemanticSummary();
  const leadingRule =
    calibrationSemantic.leading_rule ||
    state.responses.ruleCalibration?.summary?.leading_rule ||
    snapshotSemantic.leading_rule ||
    "当前无";
  const currentContext =
    contextSemantic.context_label ||
    state.responses.ruleContext?.summary?.context_label ||
    state.responses.ruleContext?.summary?.leading_context ||
    snapshotSemantic.context_label ||
    "当前无";
  const sourceLabel = textOrFallback(
    workspace?.summary?.data_source_label,
    payload.data_source === "主数据源" ? "主数据源（真实市场主线）" : payload.data_source
  );
  const sourceModeLabel = textOrFallback(
    workspace?.summary?.data_source_mode_label,
    payload.data_source === "主数据源" ? "运营主线" : payload.data_source === "上传文件" ? "自定义研究" : "演示 / 兜底"
  );

  return [
    {
      label: "当前配置",
      value: payload.research_mode === "multi" ? "多股票工作区" : "单股票工作区",
      help: `${sourceLabel} / ${sourceModeLabel} / ${textOrFallback(payload.primary_model_name)} / ${textOrFallback(payload.primary_strategy_label)}`,
    },
    {
      label: "候选池摘要",
      value: textOrFallback(candidate?.summary?.candidate_count, "—"),
      help: `观察池 ${textOrFallback(candidate?.summary?.watch_count, "—")} / 暂缓层由候选表内展示`,
    },
    {
      label: "人工复核门摘要",
      value: textOrFallback(candidate?.summary?.review_ready_count, "—"),
      help: "当前更适合优先人工复核的名字数。",
    },
    {
      label: "领先规则 / 场景",
      value: `${textOrFallback(leadingRule)} / ${textOrFallback(currentContext)}`,
      help: "用于形成更清晰的当前工作区读法。",
    },
    {
      label: "最近快照变化",
      value: textOrFallback(snapshots?.summary?.comparison_label, "当前无"),
      help: `快照 ${textOrFallback(snapshots?.summary?.snapshot_count, "0")} 条 / 人工日志 ${textOrFallback(
        manualDecisions?.summary?.decision_count,
        "0"
      )} 条`,
    },
  ];
}

function buildHomeReviewDeskCards() {
  const manualDecisions = state.responses.manualDecisions;
  const replay = state.responses.replay;
  const monitoring = state.responses.monitoring;

  return [
    {
      label: "人机对照",
      value: textOrFallback(manualDecisions?.summary?.comparison_label, "当前无"),
      help: `人工日志 ${textOrFallback(manualDecisions?.summary?.decision_count, "0")} 条 / 已跟踪 ${textOrFallback(
        manualDecisions?.summary?.tracked_count,
        "0"
      )} 条`,
    },
    {
      label: "人工习惯",
      value: textOrFallback(manualDecisions?.summary?.habit_label, "当前无"),
      help: `已有后续样本 ${textOrFallback(manualDecisions?.summary?.effective_decision_count, "0")} 条`,
    },
    {
      label: "工作流总评",
      value: textOrFallback(replay?.summary?.effectiveness_label, "按需查看"),
      help: replay
        ? `回放研究日 ${textOrFallback(replay?.summary?.replay_date_count, "—")} / 有效后验日 ${textOrFallback(
            replay?.summary?.effective_posterior_date_count,
            "—"
          )}`
        : "点击“刷新工作流总评”后，这里会补充 replay 与证据概览。",
    },
    {
      label: "提醒中心",
      value: `${textOrFallback(monitoring?.summary?.alert_count, "0")} 条`,
      help: `${textOrFallback(monitoring?.summary?.latest_alert_group, "当前无")} / ${textOrFallback(
        monitoring?.summary?.latest_alert_title,
        "当前无提醒"
      )}`,
    },
  ];
}

function buildHabitReviewCards() {
  const manualDecisions = state.responses.manualDecisions;
  const summary = manualDecisions?.summary || {};
  const habitRows = manualDecisions?.tables?.habit_review_summary_df?.rows || [];
  const firstHabitRow = habitRows[0] || {};

  return [
    {
      label: "当前习惯读数",
      value: textOrFallback(summary.habit_label, "当前无"),
      help: "用于帮助判断人工决策当前更偏保守、偏宽松，还是仍然混合。",
    },
    {
      label: "后续样本数",
      value: textOrFallback(summary.effective_decision_count, "0"),
      help: "仅统计已经具备后续样本、可以进入习惯复盘的人工决策记录。",
    },
    {
      label: "主读数组别",
      value: textOrFallback(firstHabitRow.习惯分组, "当前无"),
      help: `${textOrFallback(firstHabitRow.主读数窗口 || firstHabitRow.后验天数, "当前无")} / 差值 ${textOrFallback(
        firstHabitRow["相对参考组差值"],
        "当前无"
      )}`,
    },
  ];
}

function buildContextMetaItems(payload, lifecycle) {
  const tickerSummary =
    payload.research_mode === "multi"
      ? (payload.ticker_list || []).join("、") || textOrFallback(payload.ticker, "当前无")
      : textOrFallback(payload.ticker, "当前无");
  return [
    { label: "当前模式", value: payload.research_mode === "multi" ? "多股票研究" : "单股票研究" },
    { label: "股票范围", value: tickerSummary },
    { label: "模型 / 策略", value: `${textOrFallback(payload.primary_model_name)} / ${textOrFallback(payload.primary_strategy_label)}` },
    {
      label: "规则预设 / 结果状态",
      value: `${textOrFallback(elements.rulePreset.value, "当前无")} / ${textOrFallback(
        lifecycle?.statusLabel,
        "当前无结果"
      )}`,
    },
  ];
}

function renderContextStrip() {
  const payload = buildResearchPayload();
  const lifecycle = getCurrentResultLifecycle(payload);

  setStatus(elements.contextRunStatus, lifecycle.status, lifecycle.statusLabel);
  elements.contextRunTitle.textContent = lifecycle.title;
  elements.contextRunDetail.textContent = lifecycle.detail;
  elements.contextRunMeta.innerHTML = buildContextMetaItems(payload, lifecycle)
    .map(
      (item) => `
        <div class="context-chip">
          <span class="context-chip-label">${textOrFallback(item.label, "")}</span>
          <span class="context-chip-value">${textOrFallback(item.value, "—")}</span>
        </div>
      `
    )
    .join("");
}

function renderWorkflowHint() {
  if (!elements.workflowCount) {
    return;
  }
  const lifecycle = getCurrentResultLifecycle();
  const workflowPrefix = state.workflowSpecs.length
    ? `已发现 ${state.workflowSpecs.length} 个 backend workflow`
    : "使用前端本地默认选项";

  let detail = "当前配置尚未运行";
  if (lifecycle.kind === "fresh") {
    detail = `最新结果 ${formatDateTimeText(lifecycle.resultTimestamp)}`;
  } else if (lifecycle.kind === "shared") {
    detail = `共享结果 ${formatDateTimeText(lifecycle.resultTimestamp)}`;
  } else if (lifecycle.kind === "partial") {
    detail = `部分结果可用 · ${formatDateTimeText(lifecycle.resultTimestamp)}`;
  } else if (lifecycle.kind === "stale") {
    detail = "当前配置已变化，建议重新运行";
  } else if (lifecycle.kind === "loading" || lifecycle.kind === "refreshing") {
    detail = "正在更新当前配置结果";
  } else if (lifecycle.kind === "error" || lifecycle.kind === "error_with_previous") {
    detail = "最新一次运行未完成";
  }
  elements.workflowCount.textContent = `${workflowPrefix} · ${detail}`;

  if (!elements.runResearchBtn || state.runMeta.phase === "loading") {
    return;
  }
  if (lifecycle.kind === "stale") {
    elements.runResearchBtn.textContent = "重新运行研究工作台";
    return;
  }
  if (lifecycle.kind === "fresh" || lifecycle.kind === "shared" || lifecycle.kind === "partial") {
    elements.runResearchBtn.textContent = "刷新当前研究结果";
    return;
  }
  elements.runResearchBtn.textContent = "运行研究工作台";
}

function renderHomePage() {
  const payload = state.lastRequestPayload || buildResearchPayload();
  const lifecycle = getCurrentResultLifecycle(payload);
  const candidate = state.responses.candidate;
  const snapshots = state.responses.snapshots;
  const manualDecisions = state.responses.manualDecisions;
  const replay = state.responses.replay;
  const snapshotInterpretation = snapshots?.interpretation || {};

  elements.homeLead.textContent =
    state.responses.workspace?.error_message ||
    "Workspace Home 现在更偏日常主工作台：先看当前在看什么，再看候选与复核、监控提醒、人工复盘和最近变化。";
  renderCards(elements.homeHeroCards, buildHomeHeroCards(payload));

  renderTableWithState(
    elements.homeConfigTable,
    buildConfigTablePayload(payload),
    resolveSectionLifecycleState(state.responses.workspace, "配置摘要", lifecycle, {
      moduleKey: "workspaceCore",
    }),
    state.responses.workspace,
    "配置摘要"
  );
  const homeConfigState = resolveSectionLifecycleState(state.responses.workspace, "配置摘要", lifecycle, {
    moduleKey: "workspaceCore",
  });
  setStatus(elements.homeConfigStatus, homeConfigState.status, homeConfigState.text);

  const homeCandidateState = resolveSectionLifecycleState(candidate, "候选层摘要", lifecycle, {
    notApplicable: payload.research_mode !== "multi",
    moduleKey: "candidateSuite",
  });
  renderTableWithState(
    elements.homeCandidateTable,
    candidate?.tables?.candidate_display_df,
    homeCandidateState,
    candidate,
    "候选层摘要",
    { maxRows: 8, presetKey: "homeCandidate" }
  );
  setStatus(elements.homeCandidateStatus, homeCandidateState.status, homeCandidateState.text);

  const homeReviewState = resolveSectionLifecycleState(candidate, "人工复核门摘要", lifecycle, {
    notApplicable: payload.research_mode !== "multi",
    moduleKey: "candidateSuite",
  });
  renderTableWithState(
    elements.homeReviewTable,
    candidate?.tables?.review_display_df,
    homeReviewState,
    candidate,
    "人工复核门摘要",
    { maxRows: 8, presetKey: "homeReview" }
  );
  setStatus(elements.homeReviewStatus, homeReviewState.status, homeReviewState.text);

  const monitoring = state.responses.monitoring;
  const homeMonitoringState = resolveSectionLifecycleState(
    monitoring,
    "近实时监控",
    lifecycle,
    {
      moduleKey: "marketMonitoring",
    }
  );
  renderTableWithState(
    elements.homeMonitoringSummaryTable,
    monitoring?.tables?.source_resilience_display_df || monitoring?.tables?.alert_group_display_df,
    homeMonitoringState,
    monitoring,
    "监控源韧性摘要",
    { maxRows: 6, presetKey: "monitoringGroup" }
  );
  renderTableWithState(
    elements.homeMonitoringAlertsTable,
    monitoring?.tables?.notification_center_display_df,
    homeMonitoringState,
    monitoring,
    "当前提醒中心",
    { maxRows: 6, presetKey: "monitoringAlerts" }
  );
  renderTableWithState(
    elements.homeMonitoringTable,
    monitoring?.tables?.watchlist_display_df,
    homeMonitoringState,
    monitoring,
    "当前关注清单",
    { maxRows: 8, presetKey: "monitoringWatchlist" }
  );
  renderTableWithState(
    elements.homeMonitoringReviewTable,
    monitoring?.tables?.review_focus_display_df,
    homeMonitoringState,
    monitoring,
    "当前复核关注名单",
    { maxRows: 6, presetKey: "monitoringReviewFocus" }
  );
  renderCardsWithState(
    elements.homeMonitoringCards,
    buildHomeMonitoringCards(),
    homeMonitoringState,
    monitoring,
    "优先股票监控",
    4
  );
  renderTableWithState(
    elements.homeMonitoringLogTable,
    monitoring?.tables?.source_event_log_display_df || monitoring?.tables?.recent_alert_log_display_df,
    homeMonitoringState,
    monitoring,
    "最近监控源事件",
    { maxRows: 6, presetKey: "monitoringAlertLog" }
  );
  renderInterpretationWithState(
    elements.homeMonitoringInterpretation,
    monitoring?.interpretation || {},
    [
      "notification_summary",
      "notification_center_text",
      "alerts_text",
      "dedupe_text",
      "priority_summary",
      "priority_text",
      "watchlist_text",
      "data_quality_text",
      "resilience_text",
      "freshness_summary",
      "freshness_text",
      "monitoring_boundary_text",
      "boundary_text",
    ],
    homeMonitoringState,
    monitoring
  );
  setStatus(elements.homeMonitoringStatus, homeMonitoringState.status, homeMonitoringState.text);

  const homeManualState = resolveSectionLifecycleState(manualDecisions, "人工决策日志", lifecycle, {
    moduleKey: "manualReview",
    ignoreStale: true,
  });
  renderCardsWithState(
    elements.homeReviewDeskCards,
    buildHomeReviewDeskCards(),
    homeManualState,
    manualDecisions,
    "日常复盘台",
    4
  );
  renderTableWithState(
    elements.homeHumanCompareTable,
    manualDecisions?.tables?.human_vs_system_display_df,
    homeManualState,
    manualDecisions,
    "人机对照速览",
    { maxRows: 5, presetKey: "homeHumanCompare" }
  );
  renderInterpretationWithState(
    elements.homeHumanCompareInterpretation,
    manualDecisions?.interpretation?.human_vs_system,
    ["overall_text", "filter_text", "beyond_text"],
    homeManualState,
    manualDecisions
  );
  setStatus(elements.homeHumanCompareStatus, homeManualState.status, homeManualState.text);

  const homeHabitState = resolveSectionLifecycleState(manualDecisions, "人工决策习惯复盘", lifecycle, {
    moduleKey: "manualReview",
    ignoreStale: true,
  });
  renderCardsWithState(
    elements.homeHabitReviewCards,
    buildHabitReviewCards(),
    homeHabitState,
    manualDecisions,
    "人工决策习惯复盘",
    3
  );
  renderTableWithState(
    elements.homeHabitReviewTable,
    manualDecisions?.tables?.habit_review_display_df,
    homeHabitState,
    manualDecisions,
    "人工决策习惯复盘",
    { maxRows: 5, presetKey: "habitReview" }
  );
  renderTableWithState(
    elements.homeHabitReviewContextTable,
    manualDecisions?.tables?.habit_review_context_display_df,
    homeHabitState,
    manualDecisions,
    "情境化习惯提示",
    { maxRows: 4, presetKey: "habitReviewContext" }
  );
  renderInterpretationWithState(
    elements.homeHabitReviewInterpretation,
    manualDecisions?.interpretation?.habit_review,
    ["overall_text", "behavior_text", "context_text", "horizon_text"],
    homeHabitState,
    manualDecisions
  );
  setStatus(elements.homeHabitReviewStatus, homeHabitState.status, homeHabitState.text);

  const homeWorkflowState = resolveSectionLifecycleState(replay, "工作流总评", lifecycle, {
    moduleKey: "replayWorkflow",
  });
  renderTableWithState(
    elements.homeWorkflowScorecardTable,
    replay?.tables?.scorecard_display_df,
    homeWorkflowState,
    replay,
    "工作流总评",
    { maxRows: 6, presetKey: "homeWorkflowScorecard" }
  );
  renderTableWithState(
    elements.homeWorkflowEvidenceTable,
    replay?.tables?.evidence_display_df || replay?.tables?.coverage_display_df,
    homeWorkflowState,
    replay,
    "工作流证据概览",
    { maxRows: 6, presetKey: "homeWorkflowEvidence" }
  );
  renderInterpretationWithState(
    elements.homeWorkflowInterpretation,
    replay?.interpretation,
    ["scorecard.overall_text", "evidence.overall_text", "coverage.overall_text"],
    homeWorkflowState,
    replay
  );
  setStatus(
    elements.homeWorkflowReviewStatus,
    homeWorkflowState.status,
    replay || getModuleMeta("replayWorkflow").phase !== "idle" ? homeWorkflowState.text : "按需查看"
  );

  const homeSemanticResponse =
    state.responses.ruleContext?.status ? state.responses.ruleContext : state.responses.ruleCalibration;
  const homeSemanticState = resolveSectionLifecycleState(
    homeSemanticResponse,
    "领先规则 / 当前场景",
    lifecycle,
    { notApplicable: payload.research_mode !== "multi", moduleKey: "ruleContext" }
  );
  renderCardsWithState(
    elements.homeSemanticCards,
    buildHomeSemanticCards(),
    homeSemanticState,
    homeSemanticResponse,
    "领先规则 / 当前场景",
    4
  );
  const calibrationSemantic = getResponseSemanticSummary(state.responses.ruleCalibration);
  const contextSemantic = getResponseSemanticSummary(state.responses.ruleContext);
  renderInterpretationWithState(elements.homeSemanticInterpretation, {
    leading_rule_text:
      calibrationSemantic.leading_rule_text ||
      state.responses.ruleCalibration?.summary?.leading_rule_text ||
      state.responses.ruleCalibration?.interpretation?.overall_text ||
      "当前还没有稳定的规则比较结果。",
    context_text:
      contextSemantic.context_text ||
      state.responses.ruleContext?.summary?.context_text ||
      state.responses.ruleContext?.interpretation?.context_text ||
      state.responses.ruleContext?.interpretation?.overall_text ||
      "当前还没有稳定的场景分层读法。",
  }, ["leading_rule_text", "context_text"], homeSemanticState, homeSemanticResponse);
  setStatus(elements.homeSemanticStatus, homeSemanticState.status, homeSemanticState.text);

  const homeSnapshotState = resolveSectionLifecycleState(snapshots, "研究快照历史", lifecycle, {
    moduleKey: "reviewSnapshots",
    ignoreStale: true,
  });
  renderTableWithState(
    elements.homeSnapshotHistoryTable,
    snapshots?.tables?.history_display_df,
    homeSnapshotState,
    snapshots,
    "研究快照历史",
    { maxRows: 6, presetKey: "snapshotHistory" }
  );
  renderTableWithState(
    elements.homeSnapshotDiffTable,
    snapshots?.tables?.difference_display_df,
    homeSnapshotState,
    snapshots,
    "最近快照变化",
    { maxRows: 8, presetKey: "snapshotDifference" }
  );
  renderInterpretationWithState(elements.homeSnapshotInterpretation, snapshotInterpretation, [
    "history.overall_text",
    "difference.overall_text",
  ], homeSnapshotState, snapshots);
  setStatus(elements.homeSnapshotStatus, homeSnapshotState.status, homeSnapshotState.text);
}

function renderResearchPage() {
  const payload = state.lastRequestPayload || buildResearchPayload();
  const lifecycle = getCurrentResultLifecycle(payload);
  const workspace = state.responses.workspace;
  const modelResearch = state.responses.modelResearch;
  const featureResearch = state.responses.featureResearch;
  const candidate = state.responses.candidate;
  const posterior = state.responses.posterior;
  const ruleCalibration = state.responses.ruleCalibration;
  const ruleContext = state.responses.ruleContext;

  elements.researchLead.textContent =
    workspace?.error_message ||
    "Research Workspace 继续承担前端内的主图、候选和高频分析；更深的实验型研究与后台诊断仍保留在 Streamlit。";

  const mainChartPayload =
    workspace?.chart_data?.selected_backtest_df ||
    workspace?.chart_data?.cross_sectional_summary_df;
  const chartState = resolveSectionLifecycleState(workspace, "主图表区", lifecycle, {
    moduleKey: "workspaceCore",
  });
  renderChartWithState(
    elements.mainChart,
    mainChartPayload,
    chartState,
    workspace,
    ["累计", "净值", "收益", "图指标"],
    true
  );
  elements.mainChartCaption.textContent =
    workspace?.summary?.cross_sectional_stock_count > 0
      ? "主图优先显示当前回测/表现序列；若该序列有限，则回落到当前工作区可用的摘要图表数据。"
      : chartState.emptyText;
  renderCardsWithState(elements.researchChartStats, [
    {
      label: "研究模式",
      value: payload.research_mode === "multi" ? "多股票" : "单股票",
      help: payload.ticker_list?.join("、") || textOrFallback(payload.ticker),
    },
    {
      label: "模型 / 策略",
      value: `${textOrFallback(payload.primary_model_name)} / ${textOrFallback(payload.primary_strategy_label)}`,
      help: `${textOrFallback(payload.start_date)} ~ ${textOrFallback(payload.end_date)}`,
    },
    {
      label: "模型数量",
      value: textOrFallback(workspace?.summary?.model_count, "—"),
      help: "当前已形成可对照结果的模型数量。",
    },
    {
      label: "横截面股票数",
      value: textOrFallback(workspace?.summary?.cross_sectional_stock_count, "—"),
      help: "当前工作区可对比的股票数量。",
    },
  ], chartState, workspace, "主图表区", 4);
  setStatus(elements.researchChartStatus, chartState.status, chartState.text);

  const candidateState = resolveSectionLifecycleState(candidate, "候选层分布", lifecycle, {
    notApplicable: payload.research_mode !== "multi",
    moduleKey: "candidateSuite",
  });
  renderCardsWithState(elements.researchCandidateCards, [
    {
      label: "候选池",
      value: textOrFallback(candidate?.summary?.candidate_count, "—"),
      help: `规则预设：${textOrFallback(elements.rulePreset.value, "当前无")}`,
    },
    {
      label: "观察池",
      value: textOrFallback(candidate?.summary?.watch_count, "—"),
      help: "中间层候选数量。",
    },
    {
      label: "可人工复核",
      value: textOrFallback(candidate?.summary?.review_ready_count, "—"),
      help: "当前优先人工复核数。",
    },
  ], candidateState, candidate, "候选层分布", 3);
  renderTableWithState(
    elements.researchCandidateTable,
    candidate?.tables?.candidate_display_df,
    candidateState,
    candidate,
    "候选层分布",
    { maxRows: 7, presetKey: "candidateResearch" }
  );
  setStatus(elements.researchCandidateStatus, candidateState.status, candidateState.text);

  const reviewState = resolveSectionLifecycleState(candidate, "人工复核门", lifecycle, {
    notApplicable: payload.research_mode !== "multi",
    moduleKey: "candidateSuite",
  });
  renderTableWithState(
    elements.researchReviewTable,
    candidate?.tables?.review_display_df,
    reviewState,
    candidate,
    "人工复核门",
    { maxRows: 7, presetKey: "reviewResearch" }
  );
  renderInterpretationWithState(elements.researchCandidateInterpretation, candidate?.interpretation, [
    "candidate.summary_text",
    "review.overall_text",
  ], reviewState, candidate);
  setStatus(elements.researchReviewStatus, reviewState.status, reviewState.text);

  const modelState = resolveSectionLifecycleState(modelResearch, "模型研究", lifecycle, {
    moduleKey: "modelResearch",
  });
  renderTableWithState(
    elements.modelResearchTable,
    modelResearch?.tables?.model_research_overview_df,
    modelState,
    modelResearch,
    "模型研究",
    { presetKey: "modelResearch" }
  );
  renderInterpretationWithState(elements.modelResearchInterpretation, {
    model_text:
      "模型研究用于横向比较当前主模型与备选模型表现，帮助把研究工作区的“主读数”和“备选解释层”分开。",
    cross_sectional_text:
      workspace?.interpretation?.cross_sectional_text ||
      "当前横截面研究结果仍有限。",
  }, ["model_text", "cross_sectional_text"], modelState, modelResearch);
  setStatus(elements.modelTabStatus, modelState.status, modelState.text);

  const featureState = resolveSectionLifecycleState(featureResearch, "特征研究", lifecycle, {
    moduleKey: "featureResearch",
  });
  renderTableWithState(
    elements.featureResearchTable,
    featureResearch?.tables?.feature_research_summary_df,
    featureState,
    featureResearch,
    "特征研究",
    { presetKey: "featureResearch" }
  );
  renderInterpretationWithState(elements.featureResearchInterpretation, {
    feature_text:
      payload.selected_feature_groups?.length > 0
        ? `当前已选特征组：${payload.selected_feature_groups.join(" / ")}。`
        : "当前特征组仍采用默认配置。",
    scope_text:
      "特征研究标签主要用于理解当前主研究结论是否依赖某一组特征，而不是直接产生新的交易建议。",
  }, ["feature_text", "scope_text"], featureState, featureResearch);
  setStatus(elements.featureTabStatus, featureState.status, featureState.text);

  const posteriorState = resolveSectionLifecycleState(posterior, "后验验证", lifecycle, {
    notApplicable: payload.research_mode !== "multi",
    moduleKey: "posteriorValidation",
  });
  renderTableWithState(
    elements.posteriorValidationTable,
    posterior?.tables?.summary_display_df,
    posteriorState,
    posterior,
    "后验验证",
    { presetKey: "posteriorValidation" }
  );
  renderChartWithState(
    elements.posteriorChart,
    posterior?.chart_data?.chart_df,
    posteriorState,
    posterior,
    ["平均后续收益", "差值", "图指标"]
  );
  renderInterpretationWithState(elements.posteriorInterpretation, posterior?.interpretation, [
    "summary_text",
    "comparison_text",
    "horizon_text",
  ], posteriorState, posterior);
  setStatus(elements.posteriorTabStatus, posteriorState.status, posteriorState.text);

  const calibrationState = resolveSectionLifecycleState(ruleCalibration, "规则校准", lifecycle, {
    notApplicable: payload.research_mode !== "multi",
    moduleKey: "ruleCalibration",
  });
  renderTableWithState(
    elements.ruleCalibrationTable,
    ruleCalibration?.tables?.summary_display_df,
    calibrationState,
    ruleCalibration,
    "规则校准",
    { presetKey: "ruleCalibration" }
  );
  renderChartWithState(
    elements.ruleCalibrationChart,
    ruleCalibration?.chart_data?.chart_df,
    calibrationState,
    ruleCalibration,
    ["图指标", "差值", "收益"]
  );
  renderInterpretationWithState(elements.ruleCalibrationInterpretation, ruleCalibration?.interpretation, [
    "overall_text",
    "strictness_text",
  ], calibrationState, ruleCalibration);
  setStatus(elements.calibrationTabStatus, calibrationState.status, calibrationState.text);

  const contextState = resolveSectionLifecycleState(ruleContext, "规则场景比较", lifecycle, {
    notApplicable: payload.research_mode !== "multi",
    moduleKey: "ruleContext",
  });
  renderTableWithState(
    elements.ruleContextTable,
    ruleContext?.tables?.summary_display_df,
    contextState,
    ruleContext,
    "规则场景比较",
    { presetKey: "ruleContext" }
  );
  renderChartWithState(
    elements.ruleContextChart,
    ruleContext?.chart_data?.chart_df,
    contextState,
    ruleContext,
    ["图指标", "差值", "收益"]
  );
  renderInterpretationWithState(elements.ruleContextInterpretation, ruleContext?.interpretation, [
    "overall_text",
    "context_text",
  ], contextState, ruleContext);
  setStatus(elements.contextTabStatus, contextState.status, contextState.text);
}

function renderReviewPage() {
  const lifecycle = getCurrentResultLifecycle(state.lastRequestPayload || buildResearchPayload());
  const snapshots = state.responses.snapshots;
  const manualDecisions = state.responses.manualDecisions;
  const replay = state.responses.replay;

  elements.reviewLead.textContent =
    replay?.summary?.effectiveness_label
      ? `当前工作流总评：${textOrFallback(
          replay.summary.effectiveness_label,
          "当前无"
        )}。Review / Comparison 同时承接快照历史、人机对照、人工习惯复盘和工作流总评。`
      : "Review / Comparison 现在同时承接快照历史、人机对照、人工习惯复盘和工作流总评，用来判断当前结论是在重复、变化还是被修正。";

  renderCardsWithState(elements.reviewSummaryCards, [
    {
      label: "研究快照数",
      value: textOrFallback(snapshots?.summary?.snapshot_count, "0"),
      help: `重复候选 ${textOrFallback(snapshots?.summary?.recurring_candidate_count, "0")} / 当前重复 ${textOrFallback(
        snapshots?.summary?.current_recurring_count,
        "0"
      )}`,
    },
    {
      label: "人工日志数",
      value: textOrFallback(manualDecisions?.summary?.decision_count, "0"),
      help: `已跟踪 ${textOrFallback(manualDecisions?.summary?.tracked_count, "0")} / 已有后续样本 ${textOrFallback(
        manualDecisions?.summary?.effective_decision_count,
        "0"
      )}`,
    },
    {
      label: "人机对照",
      value: textOrFallback(manualDecisions?.summary?.comparison_label, "当前无"),
      help: "用于判断人工筛选是否有增益。",
    },
    {
      label: "人工习惯",
      value: textOrFallback(manualDecisions?.summary?.habit_label, "当前无"),
      help: `有效样本 ${textOrFallback(manualDecisions?.summary?.effective_decision_count, "0")} 条 / 用于观察是否偏保守或偏宽松。`,
    },
    {
      label: "工作流总评",
      value: textOrFallback(replay?.summary?.effectiveness_label, "按需查看"),
      help: `回放研究日 ${textOrFallback(replay?.summary?.replay_date_count, "—")} / 有效后验日 ${textOrFallback(
        replay?.summary?.effective_posterior_date_count,
        "—"
      )}`,
    },
  ], resolveSectionLifecycleState(snapshots, "复盘摘要", lifecycle, {
    moduleKey: "reviewSnapshots",
    ignoreStale: true,
  }), snapshots, "复盘摘要", 5);

  const snapshotHistoryState = resolveSectionLifecycleState(snapshots, "研究快照历史", lifecycle, {
    moduleKey: "reviewSnapshots",
    ignoreStale: true,
  });
  renderTableWithState(
    elements.snapshotHistoryTable,
    snapshots?.tables?.history_display_df,
    snapshotHistoryState,
    snapshots,
    "研究快照历史",
    { presetKey: "snapshotHistory" }
  );
  renderInterpretationWithState(elements.snapshotHistoryInterpretation, snapshots?.interpretation, [
    "history.overall_text",
    "history.candidate_text",
    "history.rule_text",
  ], snapshotHistoryState, snapshots);
  setStatus(elements.snapshotHistoryStatus, snapshotHistoryState.status, snapshotHistoryState.text);

  const snapshotDiffState = resolveSectionLifecycleState(snapshots, "快照差异对比", lifecycle, {
    moduleKey: "reviewSnapshots",
    ignoreStale: true,
  });
  renderTableWithState(
    elements.snapshotDiffTable,
    snapshots?.tables?.difference_display_df,
    snapshotDiffState,
    snapshots,
    "快照差异对比",
    { presetKey: "snapshotDifference" }
  );
  renderInterpretationWithState(elements.snapshotDiffInterpretation, snapshots?.interpretation, [
    "difference.overall_text",
    "difference.breadth_text",
    "difference.driver_text",
  ], snapshotDiffState, snapshots);
  setStatus(elements.snapshotDiffStatus, snapshotDiffState.status, snapshotDiffState.text);

  renderCards(elements.candidateConsistencyCards, [
    {
      label: "重复候选总数",
      value: textOrFallback(snapshots?.summary?.recurring_candidate_count, "0"),
      help: "在近期快照中至少重复出现 2 次的候选名字数。",
    },
    {
      label: "当前重复候选",
      value: textOrFallback(snapshots?.summary?.current_recurring_count, "0"),
      help: "当前候选池中同时属于重复候选的名字数。",
    },
    {
      label: "规则切换次数",
      value: textOrFallback(snapshots?.summary?.rule_shift_count, "0"),
      help: "近期快照里领先规则发生切换的次数。",
    },
    {
      label: "场景切换次数",
      value: textOrFallback(snapshots?.summary?.context_shift_count, "0"),
      help: "近期快照里主场景发生切换的次数。",
    },
  ]);
  renderAdaptiveChart(elements.candidateConsistencyChart, snapshots?.chart_data?.history_chart_df, [
    "当前候选池数量",
    "可人工复核数量",
  ]);
  renderInterpretation(elements.candidateConsistencyInterpretation, {
    snapshot_consistency:
      snapshots?.interpretation?.history?.candidate_text ||
      "当前候选一致性说明仍有限。",
    replay_breadth:
      replay?.interpretation?.replay?.breadth_text ||
      "加载工作流总评后，这里也会补充候选在回放里的重复性读法。",
    caution_text:
      "候选一致性更适合帮助判断当前结论是在重复、扩散还是切换，不构成投资建议。",
  });

  const manualState = resolveSectionLifecycleState(manualDecisions, "人工决策日志", lifecycle, {
    moduleKey: "manualReview",
    ignoreStale: true,
  });
  renderTableWithState(
    elements.manualLogTable,
    manualDecisions?.tables?.log_display_df,
    manualState,
    manualDecisions,
    "人工决策日志",
    { presetKey: "manualLog" }
  );
  renderInterpretationWithState(elements.manualLogInterpretation, manualDecisions?.interpretation?.log, [
    "overall_text",
    "behavior_text",
  ], manualState, manualDecisions);
  setStatus(elements.manualLogStatus, manualState.status, manualState.text);

  const humanCompareState = resolveSectionLifecycleState(manualDecisions, "人机决策对照", lifecycle, {
    moduleKey: "manualReview",
    ignoreStale: true,
  });
  renderTableWithState(
    elements.humanComparisonTable,
    manualDecisions?.tables?.human_vs_system_display_df,
    humanCompareState,
    manualDecisions,
    "人机决策对照",
    { presetKey: "humanCompare" }
  );
  renderChartWithState(
    elements.humanComparisonChart,
    manualDecisions?.chart_data?.human_vs_system_chart_df,
    humanCompareState,
    manualDecisions,
    ["平均后续收益", "差值", "收益"]
  );
  renderInterpretationWithState(
    elements.humanComparisonInterpretation,
    manualDecisions?.interpretation?.human_vs_system,
    ["overall_text", "filter_text", "beyond_text"]
    ,
    humanCompareState,
    manualDecisions
  );
  setStatus(elements.humanCompareStatus, humanCompareState.status, humanCompareState.text);

  const habitReviewState = resolveSectionLifecycleState(manualDecisions, "人工决策习惯复盘", lifecycle, {
    moduleKey: "manualReview",
    ignoreStale: true,
  });
  renderCardsWithState(
    elements.habitReviewCards,
    buildHabitReviewCards(),
    habitReviewState,
    manualDecisions,
    "人工决策习惯复盘",
    3
  );
  renderTableWithState(
    elements.habitReviewTable,
    manualDecisions?.tables?.habit_review_display_df,
    habitReviewState,
    manualDecisions,
    "人工决策习惯复盘",
    { presetKey: "habitReview" }
  );
  renderTableWithState(
    elements.habitReviewContextTable,
    manualDecisions?.tables?.habit_review_context_display_df,
    habitReviewState,
    manualDecisions,
    "情境化习惯提示",
    { presetKey: "habitReviewContext" }
  );
  renderChartWithState(
    elements.habitReviewChart,
    manualDecisions?.chart_data?.habit_review_chart_df,
    habitReviewState,
    manualDecisions,
    ["平均后续收益", "相对参考组差值", "收益"]
  );
  renderInterpretationWithState(
    elements.habitReviewInterpretation,
    manualDecisions?.interpretation?.habit_review,
    ["overall_text", "behavior_text", "context_text", "horizon_text", "caution_text"],
    habitReviewState,
    manualDecisions
  );
  setStatus(elements.habitReviewStatus, habitReviewState.status, habitReviewState.text);

  const scorecardState = resolveSectionLifecycleState(replay, "工作流总评", lifecycle, {
    moduleKey: "replayWorkflow",
  });
  renderTableWithState(
    elements.workflowScorecardTable,
    replay?.tables?.scorecard_display_df,
    scorecardState,
    replay,
    "工作流总评",
    { presetKey: "workflowScorecard" }
  );
  renderTableWithState(
    elements.workflowEvidenceTable,
    replay?.tables?.evidence_display_df,
    scorecardState,
    replay,
    "证据强弱",
    { presetKey: "workflowEvidence" }
  );
  renderTableWithState(
    elements.workflowCoverageTable,
    replay?.tables?.coverage_display_df,
    scorecardState,
    replay,
    "覆盖扩展",
    { presetKey: "workflowCoverage" }
  );
  renderChartWithState(
    elements.workflowScorecardChart,
    replay?.chart_data?.scorecard_chart_df || replay?.chart_data?.coverage_chart_df,
    scorecardState,
    replay,
    ["差值", "图指标", "平均后续收益"]
  );
  renderInterpretationWithState(elements.workflowScorecardInterpretation, replay?.interpretation, [
    "scorecard.overall_text",
    "evidence.overall_text",
    "coverage.overall_text",
  ], scorecardState, replay);
  setStatus(
    elements.scorecardStatus,
    scorecardState.status,
    replay || getModuleMeta("replayWorkflow").phase !== "idle" ? scorecardState.text : "按需查看"
  );
}

function renderAll() {
  renderContextStrip();
  renderWorkflowHint();
  renderHomePage();
  renderResearchPage();
  renderReviewPage();
  syncCollapsibleUi();
}

async function loadBackendMeta() {
  try {
    const [health, options, workflows] = await Promise.all([
      fetchJson("/api/health"),
      fetchJson("/api/frontend/options"),
      fetchJson("/api/workflows"),
    ]);
    state.options = options;
    state.workflowSpecs = workflows.workflows || [];
    setStatus(elements.backendStatus, "ok", "Backend 已连接");
    elements.workflowCount.textContent = `已发现 ${state.workflowSpecs.length} 个 backend workflow`;

    fillSelect(elements.modelName, options.options.models || FALLBACK_OPTIONS.options.models, (item) => ({
      value: item,
      label: item,
    }));
    fillSelect(
      elements.strategyMode,
      options.options.strategies || FALLBACK_OPTIONS.options.strategies,
      (item) => ({
        value: item.label,
        label: item.label,
        datasetMode: item.mode,
      })
    );
    fillSelect(
      elements.rulePreset,
      options.options.candidate_rule_presets || FALLBACK_OPTIONS.options.candidate_rule_presets,
      (item) => ({ value: item, label: item })
    );
    fillSelect(
      elements.monitoringSource,
      options.options.monitoring?.sources || FALLBACK_OPTIONS.options.monitoring.sources,
      (item) => ({
        value: item.value,
        label: item.label,
      })
    );
    fillSelect(
      elements.monitoringRefresh,
      options.options.monitoring?.refresh_intervals ||
        FALLBACK_OPTIONS.options.monitoring.refresh_intervals,
      (item) => ({
        value: String(item.seconds),
        label: item.label,
      })
    );

    const mergedFeatureGroups = getAvailableFeatureGroups(
      options.options.feature_groups || FALLBACK_OPTIONS.options.feature_groups
    );
    const selectedFeatureGroups = normalizeFeatureGroupSelection(
      options.defaults.selected_feature_groups || FALLBACK_OPTIONS.defaults.selected_feature_groups,
      mergedFeatureGroups
    );
    options.options.feature_groups = mergedFeatureGroups;
    options.defaults.selected_feature_groups = selectedFeatureGroups;

    elements.modelName.value = options.defaults.primary_model_name;
    elements.strategyMode.value = options.defaults.primary_strategy_label;
    elements.rulePreset.value = options.defaults.candidate_rule_preset;
    elements.monitoringSource.value =
      options.options.monitoring?.default_source || getMonitoringDefaultSource();
    elements.monitoringRefresh.value = String(
      options.options.monitoring?.default_refresh_interval_seconds ?? 0
    );
    applyFrontendDefaults(options);
    renderFeatureGroups(
      mergedFeatureGroups,
      selectedFeatureGroups
    );
    applyPersistedUiState();
    return health;
  } catch (error) {
    state.options = FALLBACK_OPTIONS;
    state.workflowSpecs = [];
    setStatus(elements.backendStatus, "error", `Backend 连接失败：${error.message}`);
    elements.workflowCount.textContent = "使用前端本地默认选项";
    fillSelect(elements.modelName, FALLBACK_OPTIONS.options.models, (item) => ({
      value: item,
      label: item,
    }));
    fillSelect(elements.strategyMode, FALLBACK_OPTIONS.options.strategies, (item) => ({
      value: item.label,
      label: item.label,
      datasetMode: item.mode,
    }));
    fillSelect(elements.rulePreset, FALLBACK_OPTIONS.options.candidate_rule_presets, (item) => ({
      value: item,
      label: item,
    }));
    fillSelect(elements.monitoringSource, FALLBACK_OPTIONS.options.monitoring.sources, (item) => ({
      value: item.value,
      label: item.label,
    }));
    fillSelect(
      elements.monitoringRefresh,
      FALLBACK_OPTIONS.options.monitoring.refresh_intervals,
      (item) => ({
        value: String(item.seconds),
        label: item.label,
      })
    );
    elements.monitoringSource.value = getMonitoringDefaultSource();
    elements.monitoringRefresh.value = String(
      FALLBACK_OPTIONS.options.monitoring.default_refresh_interval_seconds || 0
    );
    applyFrontendDefaults(FALLBACK_OPTIONS);
    renderFeatureGroups(
      getAvailableFeatureGroups(FALLBACK_OPTIONS.options.feature_groups),
      normalizeFeatureGroupSelection(
        FALLBACK_OPTIONS.defaults.selected_feature_groups,
        FALLBACK_OPTIONS.options.feature_groups
      )
    );
    applyPersistedUiState();
    throw error;
  }
}

async function loadSnapshotReview({ force = false, render = false } = {}) {
  const now = Date.now();
  const canReuse =
    !force &&
    state.reviewMeta.snapshotsLoadedAt > 0 &&
    now - state.reviewMeta.snapshotsLoadedAt < REVIEW_CACHE_TTL_MS &&
    state.responses.snapshots;
  if (canReuse) {
    return state.responses.snapshots;
  }

  markModuleLoading("reviewSnapshots", state.responses.snapshots);
  if (render) {
    renderAll();
  }

  return withInflightRequest("reviewSnapshots", async () => {
    try {
      const response = await fetchJson("/api/research/snapshots");
      state.responses.snapshots = response;
      state.reviewMeta.snapshotsLoadedAt = Date.now();
      syncModulePhaseFromResponse("reviewSnapshots", response);
      return response;
    } catch (error) {
      state.responses.snapshots = {
        ok: false,
        status: "error",
        error_message: error.message,
        summary: {},
        tables: {},
        chart_data: {},
        interpretation: {
          history: {
            overall_text: "当前无法从 backend 读取快照历史。",
          },
        },
      };
      setModulePhase("reviewSnapshots", "error", error.message);
      return state.responses.snapshots;
    } finally {
      if (render) {
        renderAll();
      }
    }
  });
}

async function loadManualDecisionReview({ force = false, render = false } = {}) {
  const now = Date.now();
  const canReuse =
    !force &&
    state.reviewMeta.manualLoadedAt > 0 &&
    now - state.reviewMeta.manualLoadedAt < REVIEW_CACHE_TTL_MS &&
    state.responses.manualDecisions;
  if (canReuse) {
    return state.responses.manualDecisions;
  }

  markModuleLoading("manualReview", state.responses.manualDecisions);
  if (render) {
    renderAll();
  }

  return withInflightRequest("manualReview", async () => {
    try {
      const response = await fetchJson("/api/research/manual-decisions");
      state.responses.manualDecisions = response;
      state.reviewMeta.manualLoadedAt = Date.now();
      syncModulePhaseFromResponse("manualReview", response);
      return response;
    } catch (error) {
      state.responses.manualDecisions = {
        ok: false,
        status: "error",
        error_message: error.message,
        summary: {},
        tables: {},
        chart_data: {},
        interpretation: {
          log: {
            overall_text: "当前无法从 backend 读取人工决策日志。",
          },
        },
      };
      setModulePhase("manualReview", "error", error.message);
      return state.responses.manualDecisions;
    } finally {
      if (render) {
        renderAll();
      }
    }
  });
}

async function loadMonitoringSnapshot({
  force = false,
  render = false,
  runToken = state.runMeta.activeRunToken,
  refreshToken = null,
} = {}) {
  const payload = state.runMeta.lastCompletedPayload || state.lastRequestPayload || buildResearchPayload();
  const monitoringSignature = buildMonitoringSignature(
    payload,
    state.runMeta.lastCompletedSignature
  );
  const now = Date.now();
  const canReuse =
    !force &&
    state.reviewMeta.monitoringLoadedAt > 0 &&
    now - state.reviewMeta.monitoringLoadedAt < MONITORING_CACHE_TTL_MS &&
    state.reviewMeta.monitoringLoadedSignature === monitoringSignature &&
    state.responses.monitoring;
  if (canReuse) {
    return state.responses.monitoring;
  }

  const isCurrentRun = () => !runToken || state.runMeta.activeRunToken === runToken;
  markModuleLoading("marketMonitoring", state.responses.monitoring);
  if (render) {
    renderAll();
  }

  return withInflightRequest("marketMonitoring", async () => {
    try {
      const candidateResponse = state.responses.candidate;
      const previousMonitoringRecords = state.responses.monitoring?.records || {};
      const calibrationSemantic = getResponseSemanticSummary(state.responses.ruleCalibration);
      const contextSemantic = getResponseSemanticSummary(state.responses.ruleContext);
      const snapshotSemantic = getLatestSnapshotSemanticSummary();
      const leadingRule =
        calibrationSemantic.leading_rule ||
        state.responses.ruleCalibration?.summary?.leading_rule ||
        snapshotSemantic.leading_rule ||
        state.responses.snapshots?.summary?.latest_leading_rule ||
        "";
      const contextLabel =
        contextSemantic.context_label ||
        state.responses.ruleContext?.summary?.context_label ||
        state.responses.ruleContext?.summary?.leading_context ||
        snapshotSemantic.context_label ||
        state.responses.snapshots?.summary?.latest_context_label ||
        "";
      const requestPayload = {
        data_source: payload.data_source || "主数据源",
        ticker_list:
          payload.research_mode === "multi"
            ? payload.ticker_list || []
            : [payload.ticker].filter(Boolean),
        candidate_rows: candidateResponse?.tables?.candidate_df?.rows || [],
        review_rows: candidateResponse?.tables?.review_summary_df?.rows || [],
        candidate_summary: candidateResponse?.summary || {},
        max_watchlist_size:
          state.options?.options?.monitoring?.default_watchlist_limit ||
          FALLBACK_OPTIONS.options?.monitoring?.default_watchlist_limit ||
          8,
        monitoring_data_source: getMonitoringSourceMode(),
        refresh_interval_seconds: getMonitoringRefreshIntervalSeconds(),
        refresh_token: refreshToken || buildMonitoringRefreshToken(force ? "force" : "load"),
        previous_monitor_state: previousMonitoringRecords.alert_state || {},
        previous_alert_log: previousMonitoringRecords.alert_log || [],
        leading_rule: leadingRule,
        context_label: contextLabel,
      };
      const response = await fetchJson("/api/market/snapshot", {
        method: "POST",
        body: JSON.stringify(requestPayload),
      });
      if (!isCurrentRun()) {
        return response;
      }
      state.responses.monitoring = response;
      state.reviewMeta.monitoringLoadedAt = Date.now();
      state.reviewMeta.monitoringLoadedSignature = monitoringSignature;
      syncModulePhaseFromResponse("marketMonitoring", response);
      return response;
    } catch (error) {
      if (!isCurrentRun()) {
        throw error;
      }
      state.responses.monitoring = createModuleErrorResponse(
        `当前无法读取近实时监控快照：${error.message || "未知错误"}`,
        {
          overall_text: "当前近实时监控快照暂不可用。",
          boundary_text: "当前监控层只用于 watchlist / 优先股票的近实时状态查看，不改写历史研究结论。",
        }
      );
      setModulePhase("marketMonitoring", "error", error.message || "未知错误");
      return state.responses.monitoring;
    } finally {
      if (render && isCurrentRun()) {
        renderAll();
      }
      scheduleMonitoringAutoRefresh();
    }
  });
}

async function loadPersistentReviewData({ force = false, render = false } = {}) {
  await Promise.all([
    loadSnapshotReview({ force, render }),
    loadManualDecisionReview({ force, render }),
  ]);
}

async function loadDeepResearchModules(payload, multiStockResponse, candidateResponse, options = {}) {
  const {
    runToken = state.runMeta.activeRunToken,
    render = true,
    modules = null,
  } = options;
  const isCurrentRun = () => !runToken || state.runMeta.activeRunToken === runToken;
  const rulePreset = state.lastRequestRulePreset || elements.rulePreset.value;
  const ruleConfig = resolveRuleConfig(rulePreset);
  const sharedRulePayload = buildSharedRulePayload(payload, multiStockResponse, ruleConfig);

  const moduleTasks = [
    {
      moduleKey: "posteriorValidation",
      responseKey: "posterior",
      requestKey: "posteriorValidation",
      request: () =>
        fetchJson("/api/research/posterior-validation", {
          method: "POST",
          body: JSON.stringify({
            candidate_rows: candidateResponse?.tables?.candidate_df?.rows || [],
            review_rows: candidateResponse?.tables?.review_summary_df?.rows || [],
            start_date: payload.start_date,
            end_date: payload.end_date,
            data_source: payload.data_source,
            rule_preset: rulePreset,
            rule_config: ruleConfig,
          }),
        }),
      errorFactory: (error) =>
        createModuleErrorResponse(`后验验证加载失败：${error.message || "未知错误"}`, {
          summary_text: "当前后验验证暂不可用。",
        }),
    },
    {
      moduleKey: "ruleCalibration",
      responseKey: "ruleCalibration",
      requestKey: "ruleCalibration",
      request: () =>
        fetchJson("/api/research/rule-calibration", {
          method: "POST",
          body: JSON.stringify(sharedRulePayload),
        }),
      errorFactory: (error) =>
        createModuleErrorResponse(`规则校准加载失败：${error.message || "未知错误"}`, {
          overall_text: "当前规则校准暂不可用。",
        }),
    },
    {
      moduleKey: "ruleContext",
      responseKey: "ruleContext",
      requestKey: "ruleContext",
      request: () =>
        fetchJson("/api/research/rule-context", {
          method: "POST",
          body: JSON.stringify(sharedRulePayload),
        }),
      errorFactory: (error) =>
        createModuleErrorResponse(`规则场景加载失败：${error.message || "未知错误"}`, {
          overall_text: "当前规则场景分析暂不可用。",
        }),
    },
  ].filter((task) => !Array.isArray(modules) || modules.includes(task.responseKey));

  if (!moduleTasks.length) {
    return [];
  }

  moduleTasks.forEach((task) => {
    markModuleLoading(task.moduleKey, state.responses[task.responseKey]);
  });
  if (render) {
    renderAll();
  }

  const taskPromises = moduleTasks.map((task) =>
    withInflightRequest(task.requestKey, async () => {
      try {
        const response = await task.request();
        if (!isCurrentRun()) {
          return response;
        }
        state.responses[task.responseKey] = response;
        syncModulePhaseFromResponse(task.moduleKey, response);
        return response;
      } catch (error) {
        if (!isCurrentRun()) {
          throw error;
        }
        state.responses[task.responseKey] = task.errorFactory(error);
        setModulePhase(task.moduleKey, "error", error.message || "未知错误");
        return state.responses[task.responseKey];
      } finally {
        if (render && isCurrentRun()) {
          renderAll();
        }
      }
    })
  );

  return Promise.all(taskPromises);
}

async function ensureResearchTabData(tabName, { force = false, render = true } = {}) {
  const tabMap = {
    model: {
      responseKey: "modelResearch",
      moduleKey: "modelResearch",
      requestKey: "modelResearch",
      buildRequest: (payload) =>
        fetchJson("/api/research/single-stock", {
          method: "POST",
          body: JSON.stringify(
            buildSingleStockExtensionRequestPayload(payload, {
              includeModelResearch: true,
            })
          ),
        }),
    },
    feature: {
      responseKey: "featureResearch",
      moduleKey: "featureResearch",
      requestKey: "featureResearch",
      buildRequest: (payload) =>
        fetchJson("/api/research/single-stock", {
          method: "POST",
          body: JSON.stringify(
            buildSingleStockExtensionRequestPayload(payload, {
              includeFeatureResearch: true,
            })
          ),
        }),
    },
    posterior: "posterior",
    calibration: "ruleCalibration",
    context: "ruleContext",
  };
  const tabConfig = tabMap[tabName];
  if (!tabConfig) {
    return null;
  }
  if (typeof tabConfig === "object") {
    const { responseKey, moduleKey, requestKey, buildRequest } = tabConfig;
    if (!force && state.responses[responseKey]) {
      return state.responses[responseKey];
    }
    const payload =
      state.runMeta.lastCompletedPayload || state.lastRequestPayload || buildResearchPayload();
    markModuleLoading(moduleKey, state.responses[responseKey]);
    if (render) {
      renderAll();
    }
    return withInflightRequest(requestKey, async () => {
      try {
        const response = await buildRequest(payload);
        state.responses[responseKey] = response;
        syncModulePhaseFromResponse(moduleKey, response);
        return response;
      } catch (error) {
        state.responses[responseKey] = createModuleErrorResponse(
          `${tabName === "model" ? "模型研究" : "特征研究"}加载失败：${error.message || "未知错误"}`,
          {
            overall_text: `${tabName === "model" ? "当前模型研究" : "当前特征研究"}暂不可用。`,
          }
        );
        setModulePhase(moduleKey, "error", error.message || "未知错误");
        return state.responses[responseKey];
      } finally {
        if (render) {
          renderAll();
        }
      }
    });
  }
  const responseKey = tabConfig;
  if (!force && state.responses[responseKey]) {
    return state.responses[responseKey];
  }

  const payload =
    state.runMeta.lastCompletedPayload || state.lastRequestPayload || buildResearchPayload();
  const tickerList = payload.ticker_list || [];
  if (payload.research_mode !== "multi" || tickerList.length < 2) {
    return null;
  }

  let multiStockResponse =
    state.responses.multiStock || extractMultiStockResponseFromWorkspace(state.responses.workspace);
  if (!state.responses.multiStock && multiStockResponse?.tables?.summary_df?.rows?.length) {
    state.responses.multiStock = multiStockResponse;
  }
  if (!multiStockResponse?.tables?.summary_df?.rows?.length) {
    const fallbackMultiStock = await fetchJson("/api/research/multi-stock", {
      method: "POST",
      body: JSON.stringify(buildMultiStockRequestPayload(payload)),
    });
    state.responses.multiStock = fallbackMultiStock;
    multiStockResponse = fallbackMultiStock;
  }

  let candidateResponse = state.responses.candidate;
  if (!candidateResponse) {
    candidateResponse = await refreshCandidateSuite({ render });
  }
  if (!candidateResponse) {
    return null;
  }

  const results = await loadDeepResearchModules(payload, multiStockResponse, candidateResponse, {
    runToken: state.runMeta.activeRunToken,
    render,
    modules: [responseKey],
  });
  return Array.isArray(results) && results.length ? results[0] : state.responses[responseKey];
}

async function refreshCandidateSuite({ render = true } = {}) {
  const payload = state.runMeta.lastCompletedPayload || state.lastRequestPayload || buildResearchPayload();
  if (payload.research_mode !== "multi" || (payload.ticker_list || []).length < 2) {
    state.responses.candidate = createFrontendResponse("empty", "当前需要多股票研究才能刷新候选层。", {
      summary_text: "当前需要多股票研究才能刷新候选层。",
    });
    syncModulePhaseFromResponse("candidateSuite", state.responses.candidate);
    if (render) {
      renderAll();
    }
    return state.responses.candidate;
  }

  const effectiveRulePreset =
    payload.rule_preset || state.lastRequestRulePreset || elements.rulePreset.value;
  const ruleConfig = resolveRuleConfig(effectiveRulePreset);
  let multiStockResponse =
    state.responses.multiStock || extractMultiStockResponseFromWorkspace(state.responses.workspace);
  if (!state.responses.multiStock && multiStockResponse?.tables?.summary_df?.rows?.length) {
    state.responses.multiStock = multiStockResponse;
  }

  markModuleLoading("candidateSuite", state.responses.candidate);
  state.responses.replay = null;
  setModulePhase("replayWorkflow", "idle");
  if (render) {
    renderAll();
  }

  try {
    if (!multiStockResponse?.tables?.summary_df?.rows?.length) {
      multiStockResponse = await fetchJson("/api/research/multi-stock", {
        method: "POST",
        body: JSON.stringify(buildMultiStockRequestPayload(payload)),
      });
      state.responses.multiStock = multiStockResponse;
    }

    const candidateResponse = await fetchJson("/api/research/candidate-pipeline", {
      method: "POST",
      body: JSON.stringify(
        buildCandidateRequestPayload(payload, multiStockResponse, effectiveRulePreset, ruleConfig)
      ),
    });
    state.responses.candidate = candidateResponse;
    resetDeepResearchResponses();
    syncModulePhaseFromResponse("candidateSuite", candidateResponse);
    if (render) {
      renderAll();
    }

    void loadMonitoringSnapshot({ force: true, render });
    return candidateResponse;
  } catch (error) {
    state.responses.candidate = createModuleErrorResponse(
      `候选层刷新失败：${error.message || "未知错误"}`,
      {
        summary_text: "当前候选层刷新暂不可用。",
      }
    );
    setModulePhase("candidateSuite", "error", error.message || "未知错误");
    if (render) {
      renderAll();
    }
    return state.responses.candidate;
  }
}

async function runResearchFlow(event) {
  event.preventDefault();
  await executeResearchFlow({ activatePage: true });
}

async function executeResearchFlow({ activatePage = false, force = false } = {}) {
  const payload = buildResearchPayload();
  const rulePreset = elements.rulePreset.value;
  const ruleConfig = resolveRuleConfig(rulePreset);
  const signature = buildResearchSignature(payload, { rulePreset });
  if (
    !force &&
    state.runMeta.lastCompletedSignature &&
    signature === state.runMeta.lastCompletedSignature &&
    state.responses.workspace
  ) {
    state.runMeta.phase = "ready";
    state.runMeta.reusedLastResult = true;
    renderAll();
    if (!state.responses.monitoring) {
      void loadMonitoringSnapshot({ force: false, render: true });
    }
    if (isOnDemandResearchTab(state.activeResearchTab)) {
      void ensureResearchTabData(state.activeResearchTab, { render: true });
    }
    if (activatePage) {
      setActivePage("research");
    }
    return;
  }

  state.lastRequestPayload = payload;
  state.lastRequestRulePreset = rulePreset;
  state.responses.modelResearch = null;
  state.responses.featureResearch = null;
  state.responses.replay = null;
  setModulePhase("replayWorkflow", "idle");
  setModulePhase("modelResearch", "idle");
  setModulePhase("featureResearch", "idle");
  state.runMeta.phase = "loading";
  state.runMeta.lastRunAt = new Date().toISOString();
  state.runMeta.lastErrorMessage = "";
  state.runMeta.reusedLastResult = false;
  state.runMeta.activeRunToken = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const currentRunToken = state.runMeta.activeRunToken;
  const isCurrentRun = () => state.runMeta.activeRunToken === currentRunToken;
  markModuleLoading("workspaceCore", state.responses.workspace || state.responses.singleStock);
  markModuleLoading("marketMonitoring", state.responses.monitoring);
  if (payload.research_mode === "multi" && payload.ticker_list.length >= 2) {
    markModuleLoading("candidateSuite", state.responses.candidate);
  } else {
    setModulePhase("candidateSuite", "idle");
    setModulePhase("modelResearch", "idle");
    setModulePhase("featureResearch", "idle");
    setModulePhase("posteriorValidation", "idle");
    setModulePhase("ruleCalibration", "idle");
    setModulePhase("ruleContext", "idle");
  }
  document.body.classList.add("loading");
  writeLocalStorageState();
  renderAll();
  if (elements.runResearchBtn) {
    elements.runResearchBtn.disabled = true;
    elements.runResearchBtn.textContent = "运行中...";
  }

  try {
    const workspaceResponse = await fetchJson("/api/research/workspace", {
      method: "POST",
      body: JSON.stringify(payload),
    });

    if (!isCurrentRun()) {
      return;
    }

    state.responses.workspace = workspaceResponse;
    state.responses.singleStock = null;
    state.responses.modelResearch = null;
    state.responses.featureResearch = null;
    syncModulePhaseFromResponse("workspaceCore", workspaceResponse);
    setModulePhase("modelResearch", "idle");
    setModulePhase("featureResearch", "idle");
    renderAll();

    if (payload.research_mode === "multi" && payload.ticker_list.length >= 2) {
      let multiStockResponse = extractMultiStockResponseFromWorkspace(workspaceResponse);
      if (!multiStockResponse?.tables?.summary_df?.rows?.length) {
        multiStockResponse = await fetchJson("/api/research/multi-stock", {
          method: "POST",
          body: JSON.stringify(buildMultiStockRequestPayload(payload)),
        });
      }
      if (!isCurrentRun()) {
        return;
      }
      state.responses.multiStock = multiStockResponse;
      renderAll();

      const candidateResponse = await fetchJson("/api/research/candidate-pipeline", {
        method: "POST",
        body: JSON.stringify(
          buildCandidateRequestPayload(payload, multiStockResponse, rulePreset, ruleConfig)
        ),
      });
      if (!isCurrentRun()) {
        return;
      }
      state.responses.candidate = candidateResponse;
      resetDeepResearchResponses();
      syncModulePhaseFromResponse("candidateSuite", candidateResponse);
      renderAll();
      if (isOnDemandResearchTab(state.activeResearchTab)) {
        void ensureResearchTabData(state.activeResearchTab, { render: true });
      }
    } else {
      state.responses.multiStock = null;
      state.responses.candidate = null;
      resetDeepResearchResponses();
    }

    state.runMeta.phase = "ready";
    state.runMeta.lastSuccessAt = new Date().toISOString();
    state.runMeta.lastCompletedSignature = signature;
    state.runMeta.lastCompletedPayload = {
      ...payload,
      rule_preset: rulePreset,
    };
    writeLocalStorageState();
    renderAll();
    if (isOnDemandResearchTab(state.activeResearchTab)) {
      void ensureResearchTabData(state.activeResearchTab, { render: true });
    }
    void loadMonitoringSnapshot({
      force: true,
      render: true,
      runToken: currentRunToken,
      refreshToken: buildMonitoringRefreshToken("run"),
    });
    void loadPersistentReviewData({ force: false, render: true });
    if (activatePage) {
      setActivePage("research");
    }
  } catch (error) {
    if (!isCurrentRun()) {
      return;
    }
    state.runMeta.phase = "error";
    state.runMeta.lastErrorMessage = error.message;
    if (!state.responses.workspace) {
      state.responses.workspace = {
        ok: false,
        status: "error",
        error_message: error.message,
        summary: {},
        tables: {},
        chart_data: {},
        interpretation: {},
      };
    }
    if (state.responses.monitoring) {
      setModulePhase("marketMonitoring", "ready", error.message || "未知错误");
    } else {
      setModulePhase("marketMonitoring", "error", error.message || "未知错误");
    }
    renderAll();
    if (activatePage) {
      setActivePage("home");
    }
  } finally {
    document.body.classList.remove("loading");
    if (elements.runResearchBtn) {
      elements.runResearchBtn.disabled = false;
      renderWorkflowHint();
    }
    writeLocalStorageState();
  }
}

async function loadReplayWorkflow({ force = false } = {}) {
  const payload = state.lastRequestPayload || buildResearchPayload();
  if (payload.research_mode !== "multi" || payload.ticker_list.length < 2) {
    state.responses.replay = {
      ok: false,
      status: "empty",
      error_message: "当前需要多股票研究才能展开工作流总评。",
      summary: {},
      tables: {},
      chart_data: {},
      interpretation: {
        scorecard: {
          overall_text: "当前需要多股票研究才能加载工作流总评。",
        },
      },
    };
    syncModulePhaseFromResponse("replayWorkflow", state.responses.replay);
    renderReviewPage();
    setActivePage("review");
    setActiveReviewTab("scorecard");
    return;
  }

  if (!force && state.inflightRequests.replayWorkflow) {
    return state.inflightRequests.replayWorkflow;
  }

  markModuleLoading("replayWorkflow", state.responses.replay);
  renderReviewPage();
  elements.loadReplayBtn.disabled = true;
  try {
    await withInflightRequest("replayWorkflow", async () => {
      try {
        const replayResponse = await fetchJson("/api/research/replay", {
          method: "POST",
          body: JSON.stringify({
            ...payload,
            current_rule_preset: state.runMeta.lastCompletedPayload?.rule_preset || elements.rulePreset.value,
            current_rule_config: resolveRuleConfig(
              state.runMeta.lastCompletedPayload?.rule_preset || elements.rulePreset.value
            ),
            selected_ranking_metric: state.options?.defaults?.ranking_metric || "成本后超额收益",
            replay_step: 10,
            max_replay_dates: 8,
          }),
        });
        state.responses.replay = replayResponse;
        syncModulePhaseFromResponse("replayWorkflow", replayResponse);
      } catch (error) {
        state.responses.replay = {
          ok: false,
          status: "error",
          error_message: error.message,
          summary: {},
          tables: {},
          chart_data: {},
          interpretation: {
            scorecard: {
              overall_text: `当前无法加载工作流总评：${error.message}`,
            },
          },
        };
        setModulePhase("replayWorkflow", "error", error.message);
      }
    });
  } finally {
    elements.loadReplayBtn.disabled = false;
    renderReviewPage();
    setActivePage("review");
    setActiveReviewTab("scorecard");
  }
}

async function refreshModule(moduleName) {
  if (moduleName === "snapshots") {
    await loadSnapshotReview({ force: true, render: true });
    return;
  }
  if (moduleName === "manual") {
    await loadManualDecisionReview({ force: true, render: true });
    return;
  }
  if (moduleName === "candidate") {
    await refreshCandidateSuite({ render: true });
    return;
  }
  if (moduleName === "monitoring") {
    await loadMonitoringSnapshot({
      force: true,
      render: true,
      refreshToken: buildMonitoringRefreshToken("manual"),
    });
    return;
  }
  if (moduleName === "replay") {
    await loadReplayWorkflow({ force: true });
  }
}

async function init() {
  state.persistedUiState = readLocalStorageState();
  state.moduleMeta = createInitialModuleMeta();
  state.inflightRequests = {};
  bindTableDragScroll();
  setupWorkspaceStabilityBindings();
  const runtimeDefaultApiBase = getDefaultApiBase();
  if (state.persistedUiState?.apiBase) {
    const persistedApiBase = state.persistedUiState.apiBase.trim();
    const preferCurrentOrigin =
      runtimeDefaultApiBase === (window.location?.origin || "") &&
      /:4173$/.test(persistedApiBase);
    state.apiBase = preferCurrentOrigin
      ? runtimeDefaultApiBase
      : (persistedApiBase || runtimeDefaultApiBase);
  } else {
    state.apiBase = runtimeDefaultApiBase;
  }
  elements.apiBase.value = state.apiBase;
  setupHeaderAutohide();
  try {
    await loadBackendMeta();
  } catch (error) {
    console.warn("Backend metadata unavailable", error);
  }
  setActivePage(state.activePage);
  setActiveResearchTab(state.activeResearchTab);
  setActiveReviewTab(state.activeReviewTab);
  renderAll();
  void loadPersistentReviewData({ force: false, render: true });
  await executeResearchFlow({ activatePage: false, force: true });
  renderAll();
  scheduleMonitoringAutoRefresh();
}

function persistCurrentUiState() {
  writeLocalStorageState();
  renderAll();
  scheduleMonitoringAutoRefresh();
}

elements.refreshBackendBtn.addEventListener("click", async () => {
  state.apiBase = elements.apiBase.value.trim() || state.apiBase;
  state.reviewMeta.snapshotsLoadedAt = 0;
  state.reviewMeta.manualLoadedAt = 0;
  state.reviewMeta.monitoringLoadedAt = 0;
  state.reviewMeta.monitoringLoadedSignature = null;
  clearMonitoringAutoRefreshTimer();
  writeLocalStorageState();
  await init();
});

elements.researchForm.addEventListener("submit", runResearchFlow);
elements.loadReplayBtn.addEventListener("click", () => loadReplayWorkflow({ force: true }));
elements.navButtons.forEach((button) => {
  button.addEventListener("click", () => setActivePage(button.dataset.pageTarget));
});
elements.workspaceShortcutButtons.forEach((button) => {
  button.addEventListener("click", () => handleWorkspaceShortcut(button.dataset.workspaceShortcut));
});
elements.researchTabButtons.forEach((button) => {
  button.addEventListener("click", () => setActiveResearchTab(button.dataset.researchTab));
});
elements.reviewTabButtons.forEach((button) => {
  button.addEventListener("click", () => setActiveReviewTab(button.dataset.reviewTab));
});

[
  elements.apiBase,
  elements.researchMode,
  elements.rulePreset,
  elements.primaryTicker,
  elements.tickerPool,
  elements.startDate,
  elements.endDate,
  elements.modelName,
  elements.strategyMode,
  elements.monitoringSource,
  elements.monitoringRefresh,
  elements.tradeCostPct,
  elements.slippagePct,
].forEach((element) => {
  element?.addEventListener("change", persistCurrentUiState);
  element?.addEventListener("input", persistCurrentUiState);
});

[elements.monitoringSource, elements.monitoringRefresh].forEach((element) => {
  element?.addEventListener("change", () => {
    state.reviewMeta.monitoringLoadedAt = 0;
    state.reviewMeta.monitoringLoadedSignature = null;
    if (state.runMeta.lastCompletedPayload || state.lastRequestPayload) {
      void loadMonitoringSnapshot({
        force: true,
        render: true,
        refreshToken: buildMonitoringRefreshToken("config"),
      });
    }
  });
});

elements.featureGroupList?.addEventListener("change", persistCurrentUiState);
elements.moduleRefreshButtons.forEach((button) => {
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      await refreshModule(button.dataset.moduleRefresh);
    } finally {
      button.disabled = false;
    }
  });
});
elements.collapseButtons.forEach((button) => {
  button.addEventListener("click", () => {
    toggleSectionCollapsed(button.dataset.collapseToggle);
  });
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    clearMonitoringAutoRefreshTimer();
    return;
  }
  scheduleMonitoringAutoRefresh();
});

init();
