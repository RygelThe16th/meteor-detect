#!/bin/bash
# Tapo C325WB の RTSP を meteor-detect で解析する(夜間運用用)。
#   認証情報は ~/.config/meteor-detect/tapo.env(権限600、git/ownCloud 管理外)から読む。
#     TAPO_RTSP_URL=rtsp://<アカウント>:<パスワード>@192.168.178.224:554/stream1
#     OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"
#   使い方: run-tapo.sh [終了時刻hhmm]
#   終了時刻を省略すると ~/.config/meteor-detect/night.env の METEOR_END(毎週 tapo/twilight.py が
#   天文薄明から書く)、それもなければ 0515。
#   tapo.env で METEOR_EVENT_GAP(連続検出をまとめる秒数、既定5、0で従来どおり)、
#   METEOR_EVENT_MOVIE_MAX(イベント動画の上限秒数、既定10)、
#   METEOR_EVENT_MAX(1イベントの長さの上限秒数、既定300、0で無制限)、
#   METEOR_TRAIL_EVERY(星の軌跡用に何秒ごとに重ねるか、既定5、0で作らない)、
#   METEOR_TRAIL_MINUTES(星の軌跡の画像を何分ごとに書くか、既定10)、
#   METEOR_PRE_SECONDS(イベントに入れる検出直前の秒数、既定1、0で無し)も指定できる。
set -eu

HERE="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${METEOR_PYTHON:-$HOME/meteor-venv/bin/python}"
ENV_FILE="${METEOR_ENV:-$HOME/.config/meteor-detect/tapo.env}"

# tapo.env には METEOR_OUT / METEOR_QUEUE も書ける。
set -a
. "$ENV_FILE"
set +a
NIGHT_ENV="${METEOR_NIGHT_ENV:-$HOME/.config/meteor-detect/night.env}"
if [ -f "$NIGHT_ENV" ]; then
    . "$NIGHT_ENV"
fi
END_TIME="${1:-${METEOR_END:-0515}}"
OUT_BASE="${METEOR_OUT:-$HOME/meteor-out}"

# 昼間に起動された場合(停電後の再起動で timer の Persistent が働いた等)は何もしない。
# 終了時刻 〜 METEOR_DAY_END(既定は night.env の METEOR_START、なければ 1600)の間は起動しない。
NOW_HM=$((10#$(date +%H%M)))
DAY_END="${METEOR_DAY_END:-${METEOR_START:-1600}}"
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

# 観測開始日ごとのフォルダに出力する。停電などで夜中(0時〜終了時刻)に
# 再起動した場合は前日のフォルダに続けて書く(autolabel が「最新の夜」を正しく拾えるように)。
if [ "$NOW_HM" -lt $((10#$END_TIME)) ]; then
    NIGHT="$(date -d yesterday +%Y%m%d)"
else
    NIGHT="$(date +%Y%m%d)"
fi
OUT_DIR="$OUT_BASE/$NIGHT"
mkdir -p "$OUT_DIR"

: "${TAPO_RTSP_URL:?TAPO_RTSP_URL が $ENV_FILE にありません}"

cd "$HERE"
# URL(認証情報入り)は引数で渡さず環境変数で渡す(ps や systemctl status に出さない)。
# set -a で export 済み。
exec "$PYTHON" atomcam.py -n -s \
    --url-env TAPO_RTSP_URL \
    --mask "$HERE/mask_tapo_c325wb.png" \
    --queue "${METEOR_QUEUE:-80}" \
    --event_gap "${METEOR_EVENT_GAP:-5}" \
    --event_movie_max "${METEOR_EVENT_MOVIE_MAX:-10}" \
    --event_max "${METEOR_EVENT_MAX:-300}" \
    --trail_every "${METEOR_TRAIL_EVERY:-5}" \
    --trail_minutes "${METEOR_TRAIL_MINUTES:-10}" \
    --pre_seconds "${METEOR_PRE_SECONDS:-1}" \
    -o "$OUT_DIR" \
    -t "$END_TIME" >> "$OUT_DIR/atomcam.log"
