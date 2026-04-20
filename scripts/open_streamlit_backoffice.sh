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
launcher_log "检查 Streamlit 研究后台状态..."
ensure_streamlit_service

launcher_log "准备打开 Streamlit 研究后台：${STREAMLIT_URL}"
open_url_if_needed "${STREAMLIT_URL}"

launcher_log "完成。"
launcher_log "Streamlit 研究后台：${STREAMLIT_URL}"
