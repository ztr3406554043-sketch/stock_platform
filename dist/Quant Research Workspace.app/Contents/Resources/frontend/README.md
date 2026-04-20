# Frontend POC

这是一个独立于 Streamlit 的自定义前端验证壳，用来确认当前 backend/API facade 已经能够支撑真实的前端工作区。

## 当前信息架构

- `Workspace Home`
  - 当前配置摘要
  - 候选池摘要
  - 人工复核门摘要
  - 领先规则 / 当前场景
  - 最近快照变化
- `Research Workspace`
  - 左侧主图表区
  - 右侧候选池 / 人工复核门摘要
  - 底部研究标签：
    - 模型研究
    - 特征研究
    - 后验验证
    - 规则校准
    - 场景分层
- `Review / Comparison`
  - 快照历史
  - 快照差异
  - 候选一致性
  - 人工决策日志
  - 人机决策对照
  - 工作流总评

## 依赖的 backend 接口

- `GET /api/health`
- `GET /api/workflows`
- `GET /api/frontend/options`
- `POST /api/research/workspace`
- `POST /api/research/single-stock`
- `POST /api/research/multi-stock`
- `POST /api/research/candidate-pipeline`
- `POST /api/research/posterior-validation`
- `POST /api/research/rule-calibration`
- `POST /api/research/rule-context`
- `POST /api/research/replay`
- `GET /api/research/snapshots`
- `GET /api/research/manual-decisions`

## 本地启动

1. 启动或重启 backend facade：

```bash
uvicorn api_backend:create_api_app --factory --host 127.0.0.1 --port 8000
```

如果你之前已经启动过 backend，请先重启一次，确保新的 `rule-calibration`、`rule-context` 和 `manual-decisions` 接口已经生效。

2. 启动静态前端：

```bash
cd frontend_poc
python3 -m http.server 4173
```

3. 打开浏览器：

`http://127.0.0.1:4173`

## 当前边界

- 这是一个 frontend POC，不替代当前 Streamlit workspace。
- 当前主要验证内置样例数据和稳定 JSON contract 的可消费性。
- 上传文件工作流、完整研究深层交互仍由当前正式版 Streamlit 完整承载。
