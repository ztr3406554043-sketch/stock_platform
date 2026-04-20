#!/usr/bin/env bash

PROJECT_ROOT="/Users/zhoutaoran/Desktop/stock_platform"
PYTHON_WRAPPER="${PROJECT_ROOT}/scripts/quantml-python"
FRONTEND_DIR="${PROJECT_ROOT}/frontend_poc"
RUNTIME_DIR="${TMPDIR:-/tmp}/stock_platform_launcher"

BACKEND_PORT="8000"
FRONTEND_PORT="4173"
STREAMLIT_PORT="8501"

BACKEND_HEALTH_URL="http://127.0.0.1:${BACKEND_PORT}/api/health"
FRONTEND_URL="http://127.0.0.1:${FRONTEND_PORT}"
STREAMLIT_URL="http://127.0.0.1:${STREAMLIT_PORT}"
STREAMLIT_HEALTH_URL="${STREAMLIT_URL}/_stcore/health"

BACKEND_LOG="${RUNTIME_DIR}/backend.log"
FRONTEND_LOG="${RUNTIME_DIR}/frontend.log"
STREAMLIT_LOG="${RUNTIME_DIR}/streamlit.log"

launcher_log() {
  printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$1"
}

prepare_launcher_runtime() {
  mkdir -p "${RUNTIME_DIR}"

  if [ ! -x "${PYTHON_WRAPPER}" ]; then
    launcher_log "缺少 Python wrapper：${PYTHON_WRAPPER}"
    return 1
  fi

  if [ ! -d "${FRONTEND_DIR}" ]; then
    launcher_log "缺少前端目录：${FRONTEND_DIR}"
    return 1
  fi
}

is_port_listening() {
  local port="$1"
  lsof -nP -iTCP:"${port}" -sTCP:LISTEN >/dev/null 2>&1
}

get_listening_pid() {
  local port="$1"
  lsof -nP -t -iTCP:"${port}" -sTCP:LISTEN 2>/dev/null | head -n 1
}

get_process_command() {
  local pid="$1"
  ps -p "${pid}" -o command= 2>/dev/null
}

stop_pid_gracefully() {
  local pid="$1"
  if [ -z "${pid}" ]; then
    return 1
  fi

  kill "${pid}" >/dev/null 2>&1 || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    if ! kill -0 "${pid}" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done

  kill -9 "${pid}" >/dev/null 2>&1 || true
  sleep 0.5
  ! kill -0 "${pid}" >/dev/null 2>&1
}

recover_unhealthy_listener() {
  local port="$1"
  local label="$2"
  local expected_pattern="$3"
  local pid
  local command

  pid="$(get_listening_pid "${port}")"
  if [ -z "${pid}" ]; then
    return 1
  fi

  command="$(get_process_command "${pid}")"
  if ! printf '%s' "${command}" | grep -Eq "${expected_pattern}"; then
    launcher_log "${label} 端口已占用，但当前进程不是可安全接管的已知服务：${command:-未知进程}"
    return 1
  fi

  launcher_log "${label} 检测到旧进程不可用，尝试重启（PID ${pid}）..."
  if stop_pid_gracefully "${pid}"; then
    launcher_log "${label} 旧进程已停止，准备重新启动。"
    return 0
  fi

  launcher_log "${label} 旧进程停止失败，请手动检查 PID ${pid}。"
  return 1
}

backend_ready() {
  curl -fsS --max-time 2 "${BACKEND_HEALTH_URL}" >/dev/null 2>&1
}

frontend_ready() {
  curl -fsS --max-time 2 "${FRONTEND_URL}" 2>/dev/null | grep -q "量化研究工作台"
}

streamlit_ready() {
  curl -fsS --max-time 2 "${STREAMLIT_HEALTH_URL}" >/dev/null 2>&1 || \
    curl -fsS --max-time 2 "${STREAMLIT_URL}" >/dev/null 2>&1
}

wait_for_check() {
  local label="$1"
  local check_function="$2"
  local max_attempts="${3:-60}"
  local attempt=1

  while [ "${attempt}" -le "${max_attempts}" ]; do
    if "${check_function}"; then
      return 0
    fi
    sleep 0.5
    attempt=$((attempt + 1))
  done

  launcher_log "${label} 就绪等待超时。"
  return 1
}

ensure_backend_service() {
  if backend_ready; then
    launcher_log "Backend 已在运行。"
    return 0
  fi

  if is_port_listening "${BACKEND_PORT}"; then
    launcher_log "Backend 端口已监听，等待健康检查通过..."
    if wait_for_check "Backend" backend_ready 20; then
      launcher_log "Backend 已就绪。"
      return 0
    fi
    if ! recover_unhealthy_listener "${BACKEND_PORT}" "Backend" "uvicorn.*api_backend:create_api_app"; then
      launcher_log "Backend 端口已占用，但健康检查未通过。日志：${BACKEND_LOG}"
      return 1
    fi
  fi

  launcher_log "启动 Backend..."
  nohup "${PYTHON_WRAPPER}" -m uvicorn api_backend:create_api_app --factory --host 127.0.0.1 --port "${BACKEND_PORT}" </dev/null >"${BACKEND_LOG}" 2>&1 &

  if wait_for_check "Backend" backend_ready 60; then
    launcher_log "Backend 已就绪。"
    return 0
  fi

  launcher_log "Backend 启动失败。日志：${BACKEND_LOG}"
  return 1
}

ensure_frontend_service() {
  if frontend_ready; then
    launcher_log "前端工作台已在运行。"
    return 0
  fi

  if is_port_listening "${FRONTEND_PORT}"; then
    launcher_log "前端端口已监听，等待首页可用..."
    if wait_for_check "前端工作台" frontend_ready 20; then
      launcher_log "前端工作台已就绪。"
      return 0
    fi
    if ! recover_unhealthy_listener "${FRONTEND_PORT}" "前端工作台" "http\\.server|SimpleHTTPServer"; then
      launcher_log "前端端口已占用，但首页检查未通过。日志：${FRONTEND_LOG}"
      return 1
    fi
  fi

  launcher_log "启动前端工作台..."
  nohup "${PYTHON_WRAPPER}" -m http.server "${FRONTEND_PORT}" --bind 127.0.0.1 --directory "${FRONTEND_DIR}" </dev/null >"${FRONTEND_LOG}" 2>&1 &

  if wait_for_check "前端工作台" frontend_ready 40; then
    launcher_log "前端工作台已就绪。"
    return 0
  fi

  launcher_log "前端工作台启动失败。日志：${FRONTEND_LOG}"
  return 1
}

ensure_streamlit_service() {
  if streamlit_ready; then
    launcher_log "Streamlit 研究后台已在运行。"
    return 0
  fi

  if is_port_listening "${STREAMLIT_PORT}"; then
    launcher_log "Streamlit 端口已监听，等待页面可用..."
    if wait_for_check "Streamlit 研究后台" streamlit_ready 30; then
      launcher_log "Streamlit 研究后台已就绪。"
      return 0
    fi
    if ! recover_unhealthy_listener "${STREAMLIT_PORT}" "Streamlit 研究后台" "streamlit run .*app\\.py"; then
      launcher_log "Streamlit 端口已占用，但页面检查未通过。日志：${STREAMLIT_LOG}"
      return 1
    fi
  fi

  launcher_log "启动 Streamlit 研究后台..."
  nohup "${PYTHON_WRAPPER}" -m streamlit run "${PROJECT_ROOT}/app.py" --server.port "${STREAMLIT_PORT}" </dev/null >"${STREAMLIT_LOG}" 2>&1 &

  if wait_for_check "Streamlit 研究后台" streamlit_ready 80; then
    launcher_log "Streamlit 研究后台已就绪。"
    return 0
  fi

  launcher_log "Streamlit 研究后台启动失败。日志：${STREAMLIT_LOG}"
  return 1
}

open_url_if_needed() {
  local url="$1"
  if [ "${NO_OPEN:-0}" = "1" ]; then
    return 0
  fi
  open "${url}" >/dev/null 2>&1 || launcher_log "无法自动打开 ${url}，请手动访问。"
}
