#!/bin/bash
# Tapo C325WB の RTSP を meteor-detect で解析する(夜間運用用)。
#   認証情報は ~/.config/meteor-detect/tapo.env(権限600、git/ownCloud 管理外)から読む。
#     TAPO_RTSP_URL=rtsp://<アカウント>:<パスワード>@192.168.178.224:554/stream1
#     OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"
#   使い方: run-tapo.sh [終了時刻hhmm(既定 0515)]
set -eu

END_TIME="${1:-0515}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${METEOR_PYTHON:-$HOME/meteor-venv/bin/python}"
ENV_FILE="${METEOR_ENV:-$HOME/.config/meteor-detect/tapo.env}"

# tapo.env には METEOR_OUT / METEOR_QUEUE も書ける。
set -a
. "$ENV_FILE"
set +a
OUT_BASE="${METEOR_OUT:-$HOME/meteor-out}"

# 昼間に起動された場合(停電後の再起動で timer の Persistent が働いた等)は何もしない。
# 終了時刻 〜 METEOR_DAY_END(既定 1600)の間は起動しない。
NOW_HM=$((10#$(date +%H%M)))
DAY_END="${METEOR_DAY_END:-1600}"
if [ "$NOW_HM" -ge $((10#$END_TIME)) ] && [ "$NOW_HM" -lt $((10#$DAY_END)) ]; then
    echo "# daytime ($(date +%H:%M)): skipped. 夜間(${DAY_END}〜${END_TIME})のみ動作します。"
    exit 0
fi

# 出力先が /mnt 以下(外付けカード等)なのにマウントされていなければ、
# システムの SD カードに書き込まないよう止める(service の Restart で 60 秒ごとに再試行)。
case "$OUT_BASE" in
    /mnt/*|/media/*)
        MP="$(echo "$OUT_BASE" | cut -d/ -f1-3)"
        if ! mountpoint -q "$MP"; then
            echo "# error: $MP がマウントされていません。出力しません。" >&2
            exit 1
        fi ;;
esac

# 観測開始日ごとのフォルダに出力する。
OUT_DIR="$OUT_BASE/$(date +%Y%m%d)"
mkdir -p "$OUT_DIR"

cd "$HERE"
exec "$PYTHON" atomcam.py -n -s \
    -u "$TAPO_RTSP_URL" \
    --mask "$HERE/mask_tapo_c325wb.png" \
    --queue "${METEOR_QUEUE:-40}" \
    -o "$OUT_DIR" \
    -t "$END_TIME" >> "$OUT_DIR/atomcam.log"
