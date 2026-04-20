#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/Users/zhoutaoran/Desktop/stock_platform"
RESOURCE_DIR="${PROJECT_ROOT}/desktop_app/resources"
SVG_PATH="${RESOURCE_DIR}/AppIcon.svg"
PNG_PREVIEW_PATH="${RESOURCE_DIR}/AppIcon.svg.png"
PNG_EXPORT_DIR="${RESOURCE_DIR}/png"
ICONSET_DIR="${RESOURCE_DIR}/AppIcon.iconset"
ICNS_PATH="${RESOURCE_DIR}/AppIcon.icns"
BUILD_DIR="${PROJECT_ROOT}/.build/icon_render"
MASK_SCRIPT="${PROJECT_ROOT}/scripts/mask_desktop_icon.swift"
MASK_EXECUTABLE="${BUILD_DIR}/mask_desktop_icon"
MODULE_CACHE_DIR="${PROJECT_ROOT}/.build/swift-module-cache"

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[Icon Build] 缺少命令：$1" >&2
    exit 1
  fi
}

require_command qlmanage
require_command sips
require_command iconutil

mkdir -p "${BUILD_DIR}"
mkdir -p "${MODULE_CACHE_DIR}"
rm -rf "${PNG_EXPORT_DIR}" "${ICONSET_DIR}"
mkdir -p "${PNG_EXPORT_DIR}" "${ICONSET_DIR}"

rm -f "${BUILD_DIR}/AppIcon.svg.png" "${BUILD_DIR}/AppIcon.masked.png" "${MASK_EXECUTABLE}"
qlmanage -t -s 1024 -o "${BUILD_DIR}" "${SVG_PATH}" >/dev/null 2>&1

RENDERED_PNG="${BUILD_DIR}/AppIcon.svg.png"
MASKED_PNG="${BUILD_DIR}/AppIcon.masked.png"
if [ ! -f "${RENDERED_PNG}" ]; then
  echo "[Icon Build] SVG 渲染失败，未生成 1024 PNG。" >&2
  exit 1
fi

xcrun swiftc \
  -module-cache-path "${MODULE_CACHE_DIR}" \
  -framework Cocoa \
  "${MASK_SCRIPT}" \
  -o "${MASK_EXECUTABLE}"

"${MASK_EXECUTABLE}" "${RENDERED_PNG}" "${MASKED_PNG}" 72 1024 222

if [ ! -f "${MASKED_PNG}" ]; then
  echo "[Icon Build] 透明蒙版处理失败，未生成透明 PNG。" >&2
  exit 1
fi

cp "${MASKED_PNG}" "${PNG_PREVIEW_PATH}"
cp "${MASKED_PNG}" "${PNG_EXPORT_DIR}/AppIcon-1024.png"

generate_png() {
  local size="$1"
  local output="$2"
  sips -s format png -z "${size}" "${size}" "${MASKED_PNG}" --out "${output}" >/dev/null
}

generate_png 16 "${PNG_EXPORT_DIR}/AppIcon-16.png"
generate_png 32 "${PNG_EXPORT_DIR}/AppIcon-32.png"
generate_png 64 "${PNG_EXPORT_DIR}/AppIcon-64.png"
generate_png 128 "${PNG_EXPORT_DIR}/AppIcon-128.png"
generate_png 256 "${PNG_EXPORT_DIR}/AppIcon-256.png"
generate_png 512 "${PNG_EXPORT_DIR}/AppIcon-512.png"

cp "${PNG_EXPORT_DIR}/AppIcon-16.png" "${ICONSET_DIR}/icon_16x16.png"
cp "${PNG_EXPORT_DIR}/AppIcon-32.png" "${ICONSET_DIR}/icon_16x16@2x.png"
cp "${PNG_EXPORT_DIR}/AppIcon-32.png" "${ICONSET_DIR}/icon_32x32.png"
cp "${PNG_EXPORT_DIR}/AppIcon-64.png" "${ICONSET_DIR}/icon_32x32@2x.png"
cp "${PNG_EXPORT_DIR}/AppIcon-128.png" "${ICONSET_DIR}/icon_128x128.png"
cp "${PNG_EXPORT_DIR}/AppIcon-256.png" "${ICONSET_DIR}/icon_128x128@2x.png"
cp "${PNG_EXPORT_DIR}/AppIcon-256.png" "${ICONSET_DIR}/icon_256x256.png"
cp "${PNG_EXPORT_DIR}/AppIcon-512.png" "${ICONSET_DIR}/icon_256x256@2x.png"
cp "${PNG_EXPORT_DIR}/AppIcon-512.png" "${ICONSET_DIR}/icon_512x512.png"
cp "${PNG_EXPORT_DIR}/AppIcon-1024.png" "${ICONSET_DIR}/icon_512x512@2x.png"

iconutil -c icns "${ICONSET_DIR}" -o "${ICNS_PATH}"

printf '[Icon Build] 已生成 SVG 预览 PNG：%s\n' "${PNG_PREVIEW_PATH}"
printf '[Icon Build] 已生成 PNG 导出目录：%s\n' "${PNG_EXPORT_DIR}"
printf '[Icon Build] 已生成 icns：%s\n' "${ICNS_PATH}"
