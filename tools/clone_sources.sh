#!/usr/bin/env bash
# Reproducibly clone or verify all 9 upstream repositories into third_party/
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP_DIR="${ROOT_DIR}/third_party"
mkdir -p "${TP_DIR}"

clone_if_missing() {
    local url="$1"
    local dest="${TP_DIR}/$2"
    local depth_flag="${3:---depth 1}"
    if [[ -d "${dest}/.git" ]]; then
        echo "[SKIP] ${dest} already present"
    else
        echo "[CLONE] ${url} -> ${dest}"
        # shellcheck disable=SC2086
        git clone ${depth_flag} "${url}" "${dest}"
    fi
}

# Full history preserved for AKA v0.4.1 (228 commits)
clone_if_missing "https://github.com/macrogrants/alibaba-atrex-kernel-agent.git" "alibaba-atrex-kernel-agent" ""
clone_if_missing "https://github.com/macrogrants/alibaba-atrex-kernels.git" "alibaba-atrex-kernels" "--depth 1"
clone_if_missing "https://github.com/flagos-ai/FlagGems.git" "FlagGems" "--depth 1"
clone_if_missing "https://github.com/flagos-ai/skills.git" "flagos-skills" "--depth 1"
clone_if_missing "https://github.com/FLAG-OP/FlagOS-OP.git" "FlagOS-OP" "--depth 1"
clone_if_missing "https://gitcode.com/cann/cannbot.git" "cannbot" "--depth 1"
clone_if_missing "https://gitcode.com/cann/cannbot-skills.git" "cannbot-skills" "--depth 1"
clone_if_missing "https://gitcode.com/cann/cannbot-knowledge.git" "cannbot-knowledge" "--depth 1"
clone_if_missing "https://github.com/mindspore-ai/akg.git" "akg" "--depth 1"

echo "[OK] All 9 upstream repositories ready under ${TP_DIR}"
