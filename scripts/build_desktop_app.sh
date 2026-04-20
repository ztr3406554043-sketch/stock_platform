#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/Users/zhoutaoran/Desktop/stock_platform"
DESKTOP_APP_ROOT="${PROJECT_ROOT}/desktop_app"
DIST_DIR="${PROJECT_ROOT}/dist"
BUILD_DIR="${PROJECT_ROOT}/.build"
MODULE_CACHE_DIR="${BUILD_DIR}/swift-module-cache"
ICON_BUILD_SCRIPT="${PROJECT_ROOT}/scripts/generate_desktop_icon_assets.sh"
APP_NAME="Quant Research Workspace"
APP_DIR="${DIST_DIR}/${APP_NAME}.app"
DESKTOP_APP_DIR="/Users/zhoutaoran/Desktop/${APP_NAME}.app"
CONTENTS_DIR="${APP_DIR}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"
EXECUTABLE_PATH="${MACOS_DIR}/QuantResearchWorkspace"
BUILD_STAMP="$(date '+%Y%m%d%H%M%S')"

printf '[Desktop Build] 准备构建 %s.app\n' "${APP_NAME}"

mkdir -p "${DIST_DIR}"
mkdir -p "${MODULE_CACHE_DIR}"
rm -rf "${APP_DIR}"
mkdir -p "${MACOS_DIR}" "${RESOURCES_DIR}"

bash "${ICON_BUILD_SCRIPT}"

cp "${DESKTOP_APP_ROOT}/Info.plist" "${CONTENTS_DIR}/Info.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion ${BUILD_STAMP}" "${CONTENTS_DIR}/Info.plist"
cp "${DESKTOP_APP_ROOT}/resources/AppIcon.icns" "${RESOURCES_DIR}/AppIcon.icns"

rm -rf "${RESOURCES_DIR}/frontend"
cp -R "${PROJECT_ROOT}/frontend_poc" "${RESOURCES_DIR}/frontend"

xcrun swiftc \
  -O \
  -module-cache-path "${MODULE_CACHE_DIR}" \
  -sdk "$(xcrun --show-sdk-path)" \
  -framework Cocoa \
  -framework WebKit \
  "${DESKTOP_APP_ROOT}/src/QuantResearchWorkspace.swift" \
  -o "${EXECUTABLE_PATH}"

chmod +x "${EXECUTABLE_PATH}"

printf '[Desktop Build] 已生成：%s\n' "${APP_DIR}"

touch "${APP_DIR}" "${CONTENTS_DIR}/Info.plist" "${RESOURCES_DIR}/AppIcon.icns"

rm -rf "${DESKTOP_APP_DIR}"
cp -R "${APP_DIR}" "${DESKTOP_APP_DIR}"
touch "${DESKTOP_APP_DIR}" "${DESKTOP_APP_DIR}/Contents/Info.plist" "${DESKTOP_APP_DIR}/Contents/Resources/AppIcon.icns"
printf '[Desktop Build] 已同步桌面应用：%s\n' "${DESKTOP_APP_DIR}"
