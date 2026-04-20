#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/Users/zhoutaoran/Desktop/stock_platform"
APP_PATH="${PROJECT_ROOT}/dist/Quant Research Workspace.app"
BUILD_SCRIPT="${PROJECT_ROOT}/scripts/build_desktop_app.sh"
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

printf '[Desktop App] 检查桌面应用壳...\n'
"${BUILD_SCRIPT}"

if [ "${NO_OPEN}" = "1" ]; then
  printf '[Desktop App] 构建完成：%s\n' "${APP_PATH}"
  exit 0
fi

printf '[Desktop App] 打开桌面应用：%s\n' "${APP_PATH}"
open "${APP_PATH}"
