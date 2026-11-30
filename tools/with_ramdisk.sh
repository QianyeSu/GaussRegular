#!/usr/bin/env bash
set -euo pipefail

VOLUME_NAME="CargoRAM"
VOLUME_PATH="/Volumes/${VOLUME_NAME}"
# 2 GiB in 512-byte blocks (4,194,304 sectors)
SECTORS="${CARGO_RAMDISK_SECTORS:-4194304}"

if [[ "${1:-}" == "--eject" ]]; then
  if [[ -d "${VOLUME_PATH}" ]]; then
    hdiutil detach "${VOLUME_PATH}"
    echo "Detached ${VOLUME_PATH}"
  else
    echo "${VOLUME_PATH} is not mounted."
  fi
  exit 0
fi

if [[ $# -eq 0 ]]; then
  echo "Usage:"
  echo "  $0 <command...>   # Mounts ${VOLUME_PATH} if needed and runs command with CARGO_TARGET_DIR in RAM"
  echo "  $0 --eject        # Detaches ${VOLUME_PATH} and frees RAM"
  exit 1
fi

if [[ ! -d "${VOLUME_PATH}" ]]; then
  RAW_DEV="$(hdiutil attach -nomount "ram://${SECTORS}" | xargs)"
  diskutil erasevolume APFS "${VOLUME_NAME}" "${RAW_DEV}" >/dev/null
  touch "${VOLUME_PATH}/.metadata_never_index"
fi

mkdir -p "${VOLUME_PATH}/target_gauss" "${VOLUME_PATH}/tmp_gauss"
touch "${VOLUME_PATH}/.metadata_never_index"

export CARGO_TARGET_DIR="${VOLUME_PATH}/target_gauss"
export TMPDIR="${VOLUME_PATH}/tmp_gauss"
export PYTHONDONTWRITEBYTECODE=1

exec "$@"
