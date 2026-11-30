#!/bin/bash
# 録画した動画で検出処理を走らせ、リアルタイムに間に合うか調べる。
#   使い方: bench.sh <動画.mp4> [atomcam.py に渡す追加オプション...]
#   動画は例えば次のように録る(60秒):
#     ffmpeg -rtsp_transport tcp -i "$TAPO_RTSP_URL" -t 60 -an -c copy clip.mp4
set -eu

CLIP="$(realpath "${1:?使い方: bench.sh <動画.mp4>}")"
shift
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${METEOR_PYTHON:-$HOME/meteor-venv/bin/python}"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

DUR=$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "$CLIP")
echo "# 動画の長さ: ${DUR} 秒"

cd "$HERE"
# GNU time(apt の time パッケージ)があれば CPU とメモリも表示する。
if [ -x /usr/bin/time ]; then
    TIMER=(/usr/bin/time -f "# CPU %P / 最大メモリ %M KB")
else
    TIMER=()
    echo "# (/usr/bin/time が無いので CPU・メモリは表示しません: sudo apt install time)"
fi
START=$(date +%s.%N)
"${TIMER[@]}" \
    "$PYTHON" atomcam.py -n -s -u "$CLIP" -o "$OUT" \
    --mask "$HERE/mask_tapo_c325wb.png" --queue 20 "$@" | grep -c "possible meteor" \
    | sed 's/^/# 検出数: /' || true
END=$(date +%s.%N)

awk -v d="$DUR" -v s="$START" -v e="$END" 'BEGIN {
    t = e - s; r = t / d
    printf "# 処理時間: %.1f 秒(動画の長さの %.0f%%)\n", t, r * 100
    if (r < 0.7)      print "# 判定: 余裕あり。リアルタイムで動かせます。"
    else if (r < 1.0) print "# 判定: ぎりぎり。stream2 を使うか、冷却を確認してください。"
    else              print "# 判定: 間に合いません。stream2(1280x720)を使ってください。"
}'
