#!/usr/bin/env bash
set -euo pipefail

NO_OPEN=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --no-open)
      NO_OPEN=1
      shift
      ;;
    *)
      echo "未知参数：$1" >&2
      exit 1
      ;;
  esac
done

source "/Users/zhoutaoran/Desktop/stock_platform/scripts/local_launcher_lib.sh"

prepare_launcher_runtime

launcher_log "检查本地服务状态..."
ensure_backend_service
ensure_frontend_service

launcher_log "准备打开前端主工作台：${FRONTEND_URL}"
open_url_if_needed "${FRONTEND_URL}"

launcher_log "完成。"
launcher_log "前端主工作台：${FRONTEND_URL}"
launcher_log "Streamlit 研究后台（手动打开）：${STREAMLIT_URL}"
