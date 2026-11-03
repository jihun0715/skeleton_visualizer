#!/usr/bin/env bash
set -euo pipefail

# Change these defaults here, or pass the bag/root directory as an argument.
batch_root="${HOME}/Documents/soccer_proj/Soccer_Mocap"
venv_dir="${ROSBAG_CONVERT_VENV:-${HOME}/.venvs/rosbag-convert}"
converter="${venv_dir}/bin/rosbags-convert"
converter_python="${venv_dir}/bin/python"
install_only=false
dry_run=false
root_given=false

usage() {
    cat <<'EOF'
Usage: scripts/convert_bags_to_humble.sh [--dry-run] [BAG_OR_ROOT_DIR]
       scripts/convert_bags_to_humble.sh --install

Jazzy rosbag2 데이터를 Humble용 sqlite3 / metadata version 8로 복사합니다.
단일 bag 또는 상위 디렉터리를 지정하면 하위 metadata.yaml을 모두 찾습니다.
기본 경로: ~/Documents/soccer_proj/Soccer_Mocap

  --install    전용 venv에 rosbags를 설치/업데이트하고 종료 (변환 안 함)
  --dry-run    설치나 변환 없이 대상 경로만 출력
  -h, --help   도움말

출력: 원본 bag 옆의 <원본이름>_humble 디렉터리
기존 출력은 덮어쓰지 않으며 *_humble 아래는 검색하지 않습니다.
실패한 bag이 있어도 다음 bag을 처리하고, 마지막에 종료 코드 1을 반환합니다.
ROSBAG_CONVERT_VENV 환경변수로 전용 venv 경로를 바꿀 수 있습니다.
EOF
}

while (($#)); do
    case "$1" in
        --install) install_only=true ;;
        --dry-run) dry_run=true ;;
        -h|--help) usage; exit 0 ;;
        -*) printf '알 수 없는 옵션: %s\n' "$1" >&2; exit 2 ;;
        *)
            if [[ "$root_given" == true ]]; then
                printf 'bag 또는 상위 디렉터리는 하나만 지정하세요.\n' >&2
                exit 2
            fi
            batch_root="$1"
            root_given=true
            ;;
    esac
    shift
done

if [[ "$install_only" == true ]]; then
    if [[ "$dry_run" == true || "$root_given" == true ]]; then
        printf '%s\n' '--install은 다른 옵션/경로 없이 단독으로 사용하세요.' >&2
        exit 2
    fi
    if [[ ! -x "$converter_python" ]]; then
        command -v python3 >/dev/null 2>&1 || { printf 'python3가 필요합니다.\n' >&2; exit 1; }
        python3 -m venv "$venv_dir"
    fi
    "$converter_python" -m pip install --upgrade rosbags
    printf '[설치 완료] %s\n변환하려면 --install 없이 다시 실행하세요.\n' "$venv_dir"
    exit 0
fi

if [[ ! -d "$batch_root" ]]; then
    printf '입력 디렉터리가 없습니다: %s\n' "$batch_root" >&2
    exit 2
fi
batch_root="$(cd -- "$batch_root" && pwd -P)"

if [[ "$dry_run" == false && ( ! -x "$converter" || ! -x "$converter_python" ) ]]; then
    printf '변환 도구가 없습니다: %s\n' "$converter" >&2
    printf '먼저 이 스크립트를 --install 옵션으로 실행하세요.\n' >&2
    exit 1
fi

# Snapshot the input list before creating output folders. A failed search must
# stop the run rather than silently convert only part of the directory tree.
bag_list="$(mktemp "${TMPDIR:-/tmp}/rosbag-humble.XXXXXX")"
trap 'rm -f -- "$bag_list"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if ! find "$batch_root" \
    -type d -name '*_humble' -prune -o \
    -type f -name metadata.yaml -print0 > "$bag_list"; then
    printf 'bag 검색에 실패했습니다. 변환을 시작하지 않습니다.\n' >&2
    exit 1
fi

# Compare recorded counts (total and per topic/type), without deserializing
# messages. This checks metadata, not byte-for-byte equality of message data.
verify_bag() {
    "$converter_python" - "$1" "$2" <<'PY'
import sys
from collections import Counter
from pathlib import Path

from rosbags.rosbag2 import Reader
from ruamel.yaml import YAML


def counts(reader):
    topics = Counter()
    for connection in reader.connections:
        topics[(connection.topic, connection.msgtype)] += connection.msgcount
    return reader.message_count, topics


try:
    src, dst = map(Path, sys.argv[1:])
    with (dst / "metadata.yaml").open() as stream:
        info = YAML(typ="safe").load(stream)["rosbag2_bagfile_information"]
    if info["version"] != 8 or info["storage_identifier"] != "sqlite3":
        raise ValueError("출력 형식이 sqlite3 / metadata version 8이 아닙니다.")
    with Reader(src) as original, Reader(dst) as converted:
        source_counts, output_counts = counts(original), counts(converted)
    if source_counts != output_counts:
        raise ValueError(
            f"메시지 수 불일치: 원본 {source_counts[0]}, 출력 {output_counts[0]} "
            "(토픽/타입별 메시지 수도 비교합니다.)"
        )
    print(f"[검증 완료] 원본/출력 {source_counts[0]}개, 토픽별 메시지 수 일치")
except Exception as exc:
    print(f"[검증 실패] {exc}", file=sys.stderr)
    sys.exit(1)
PY
}

total=0
succeeded=0
skipped=0
failed=0
planned=0
printf '[검색 경로] %s\n' "$batch_root"

while IFS= read -r -d '' metadata; do
    src="${metadata%/metadata.yaml}"
    dst="${src}_humble"
    total=$((total + 1))

    # Include dangling symlinks: an existing destination must never be replaced.
    if [[ -e "$dst" || -L "$dst" ]]; then
        if [[ ! -f "$dst/metadata.yaml" ]]; then
            printf '[확인 필요: 불완전한 출력 경로] %s\n' "$dst" >&2
            failed=$((failed + 1))
        elif [[ "$dry_run" == true ]]; then
            printf '[기존 출력: 건너뜀, 검증 생략] %s\n' "$dst"
            skipped=$((skipped + 1))
        elif verify_bag "$src" "$dst"; then
            printf '[기존 출력: 검증 후 건너뜀] %s\n' "$dst"
            skipped=$((skipped + 1))
        else
            printf '[기존 출력 확인 필요] %s\n' "$dst" >&2
            failed=$((failed + 1))
        fi
        continue
    fi

    if [[ "$dry_run" == true ]]; then
        printf '[변환 예정] %s\n         -> %s\n' "$src" "$dst"
        planned=$((planned + 1))
        continue
    fi

    printf '\n[변환 시작] %s\n' "$src"
    if "$converter" \
        --src "$src" \
        --dst "$dst" \
        --dst-storage sqlite3 \
        --dst-version 8 \
        --dst-typestore copy </dev/null; then
        if verify_bag "$src" "$dst"; then
            printf '[성공] %s\n' "$dst"
            succeeded=$((succeeded + 1))
        else
            printf '[출력 확인 필요] %s\n' "$dst" >&2
            failed=$((failed + 1))
        fi
    else
        conversion_status=$?
        if [[ "$conversion_status" == 130 || "$conversion_status" == 143 ]]; then
            exit "$conversion_status"
        fi
        printf '[변환 실패: exit %s] %s\n' "$conversion_status" "$src" >&2
        failed=$((failed + 1))
    fi
done < "$bag_list"

printf '\n[결과] 대상 %s / 성공 %s / 기존 출력 %s / 실패·확인 필요 %s / 변환 예정 %s\n' \
    "$total" "$succeeded" "$skipped" "$failed" "$planned"
if [[ "$total" == 0 ]]; then
    printf '변환할 metadata.yaml이 없습니다. (*_humble 디렉터리는 제외)\n'
fi
if [[ "$failed" -gt 0 ]]; then
    exit 1
fi
