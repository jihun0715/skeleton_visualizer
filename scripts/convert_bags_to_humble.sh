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

Jazzy rosbag2 데이터를 Humble용 sqlite3 / metadata version 8로 변환합니다.
검증에 성공하면 원본 bag 디렉터리를 자동 삭제합니다.
단일 bag 또는 상위 디렉터리를 지정하면 하위 metadata.yaml을 모두 찾습니다.
기본 경로: ~/Documents/soccer_proj/Soccer_Mocap

  --install    전용 venv에 rosbags를 설치/업데이트하고 종료 (변환 안 함)
  --dry-run    설치/변환/삭제 없이 예정 경로만 출력
  -h, --help   도움말

출력: 원본 bag 옆의 <원본이름>_humble 디렉터리
기존 출력은 덮어쓰지 않으며 *_humble 아래는 검색하지 않습니다.
기존 출력도 원본과 재검증한 뒤 원본을 삭제합니다.
메시지 수, 토픽/타입, 타임스탬프, 메시지 내용이 모두 일치해야 삭제합니다.
변환/검증 실패 또는 bag 이외의 파일이 섞여 있으면 원본을 보존합니다.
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

# Stream both bags and compare per-topic content hashes before deleting ONLY
# the source bag. Unknown files, symlinks, and changing bags prevent deletion.
verify_and_remove_source() {
    "$converter_python" - "$1" "$2" <<'PY'
import hashlib
import shutil
import struct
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


def snapshot(path):
    metadata = path / "metadata.yaml"
    if path.is_symlink() or metadata.is_symlink():
        raise ValueError(f"심볼릭 링크 bag/metadata는 삭제 대상에서 제외합니다: {path}")
    with metadata.open() as stream:
        info = YAML(typ="safe").load(stream)["rosbag2_bagfile_information"]
    names = {"metadata.yaml"}
    for name in info["relative_file_paths"]:
        if not isinstance(name, str) or not name or Path(name).name != name or name in {".", "..", "metadata.yaml"}:
            raise ValueError(f"bag 내부의 일반 파일 경로만 허용합니다: {name!r}")
        names.add(name)
    if {item.name for item in path.iterdir()} != names:
        raise ValueError(f"metadata에 없는 파일/하위 폴더 또는 누락 파일이 있어 원본을 보존합니다: {path}")
    state = {}
    for name in names:
        item = path / name
        if item.is_symlink() or not item.is_file():
            raise ValueError(f"일반 파일이 아닌 bag 항목입니다: {item}")
        stat = item.stat()
        state[name] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return info, state


def content(reader):
    actual_counts = Counter()
    hashes = {}
    for connection, timestamp, data in reader.messages():
        key = (connection.topic, connection.msgtype)
        actual_counts[key] += 1
        if key not in hashes:
            hashes[key] = hashlib.sha256()
        hashes[key].update(struct.pack("<qQ", timestamp, len(data)))
        hashes[key].update(data)
    actual = (sum(actual_counts.values()), actual_counts)
    if actual != counts(reader):
        raise ValueError("실제 읽은 메시지 수가 metadata와 다릅니다. 원본을 보존합니다.")
    return actual, {key: value.digest() for key, value in hashes.items()}


try:
    src, dst = map(Path, sys.argv[1:])
    if src.is_symlink() or dst.is_symlink():
        raise ValueError("원본/출력 디렉터리가 심볼릭 링크입니다. 원본을 보존합니다.")
    src, dst = src.resolve(strict=True), dst.resolve(strict=True)
    if src == src.parent or src.name.endswith("_humble") or dst != src.with_name(src.name + "_humble"):
        raise ValueError("원본과 바로 옆 _humble 출력 경로를 확인할 수 없습니다.")
    source_info, source_state = snapshot(src)
    info, output_state = snapshot(dst)
    if info["version"] != 8 or info["storage_identifier"] != "sqlite3":
        raise ValueError("출력 형식이 sqlite3 / metadata version 8이 아닙니다.")
    with Reader(src) as original, Reader(dst) as converted:
        source_counts, output_counts = counts(original), counts(converted)
        if source_counts != output_counts:
            raise ValueError(
                f"메시지 수 불일치: 원본 {source_counts[0]}, 출력 {output_counts[0]} "
                "(토픽/타입별 메시지 수도 비교합니다.)"
            )
        if content(original) != content(converted):
            raise ValueError("메시지 내용 또는 타임스탬프가 다릅니다. 원본을 보존합니다.")
    if snapshot(src) != (source_info, source_state) or snapshot(dst) != (info, output_state):
        raise ValueError("검증 도중 bag 파일이 변경됐습니다. 원본을 보존합니다.")
    print(f"[검증 완료] {source_counts[0]}개 메시지의 수/토픽/타입/타임스탬프/내용 일치", flush=True)
    shutil.rmtree(src)
    print(f"[원본 삭제 완료] {src}")
except Exception as exc:
    print(f"[검증/원본 삭제 실패] {exc}", file=sys.stderr)
    sys.exit(1)
PY
}

total=0
succeeded=0
skipped=0
failed=0
planned=0
removed=0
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
            printf '[기존 출력: 재검증 예정] %s\n[검증 통과 시 원본 삭제 예정] %s\n' "$dst" "$src"
            skipped=$((skipped + 1))
        elif verify_and_remove_source "$src" "$dst"; then
            printf '[기존 출력 유지] %s\n' "$dst"
            skipped=$((skipped + 1))
            removed=$((removed + 1))
        else
            printf '[기존 출력 확인 필요] %s\n' "$dst" >&2
            failed=$((failed + 1))
        fi
        continue
    fi

    if [[ "$dry_run" == true ]]; then
        printf '[변환 예정] %s\n         -> %s\n[검증 통과 시 원본 삭제 예정] %s\n' "$src" "$dst" "$src"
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
        if verify_and_remove_source "$src" "$dst"; then
            printf '[성공] %s\n' "$dst"
            succeeded=$((succeeded + 1))
            removed=$((removed + 1))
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

printf '\n[결과] 대상 %s / 성공 %s / 기존 출력 %s / 원본 삭제 %s / 실패·확인 필요 %s / 변환 예정 %s\n' \
    "$total" "$succeeded" "$skipped" "$removed" "$failed" "$planned"
if [[ "$total" == 0 ]]; then
    printf '변환할 metadata.yaml이 없습니다. (*_humble 디렉터리는 제외)\n'
fi
if [[ "$failed" -gt 0 ]]; then
    exit 1
fi
