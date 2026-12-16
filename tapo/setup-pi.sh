#!/bin/bash
# Raspberry Pi 5(Raspberry Pi OS 64bit)に meteor-detect の実行環境を作る。
#   ・apt で ffmpeg と python3-venv を入れる(sudo を使う)
#   ・~/meteor-venv に numpy / opencv-python-headless / imutils / scikit-learn を入れる
#   ・~/.config/meteor-detect/tapo.env が無ければひな形を作る(権限600)
#   ・systemd のユーザーユニットを ~/.config/systemd/user に置く(有効化はしない)
# 何度実行しても大丈夫。
set -eu

HERE="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${METEOR_VENV:-$HOME/meteor-venv}"
ENV_DIR="$HOME/.config/meteor-detect"
UNIT_DIR="$HOME/.config/systemd/user"

case "$HERE" in
    *" "*) echo "エラー: パスに空白があると systemd で動かせません: $HERE" >&2; exit 1 ;;
esac

if [ "$(uname -m)" != "aarch64" ]; then
    echo "注意: 64bit OS(aarch64)ではありません($(uname -m))。opencv が pip で入らない可能性があります。" >&2
fi

echo "== apt パッケージ"
# 他の(無関係な)外部リポジトリの一時的なエラーでは止めない。
sudo apt-get update || echo "注意: apt-get update で一部エラー。続行します(必要なのは Debian 本体のパッケージのみ)。" >&2
sudo apt-get install -y python3-venv python3-dev ffmpeg time

echo "== Python 仮想環境: $VENV"
# pyenv などの python3 ではなく、OS 標準の Python を使う(python3-hailort も OS 標準 Python 用)。
SYS_PY="${METEOR_SYS_PYTHON:-/usr/bin/python3}"
[ -x "$VENV/bin/python" ] || "$SYS_PY" -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install numpy opencv-python-headless imutils scikit-learn
"$VENV/bin/python" -c "import cv2, numpy, imutils; print('opencv', cv2.__version__, '/ numpy', numpy.__version__)"

echo "== 認証情報ファイル: $ENV_DIR/tapo.env"
mkdir -p "$ENV_DIR"
chmod 700 "$ENV_DIR"
if [ ! -f "$ENV_DIR/tapo.env" ]; then
    (umask 077; cat > "$ENV_DIR/tapo.env" <<'EOF'
TAPO_RTSP_URL=rtsp://ACCOUNT:PASSWORD@192.168.178.224:554/stream1
OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"
EOF
    )
    echo "  ひな形を作りました。ACCOUNT と PASSWORD を書き換えてください(vi $ENV_DIR/tapo.env)。"
else
    echo "  既にあるので触りません。"
fi
chmod 600 "$ENV_DIR/tapo.env"

echo "== systemd ユーザーユニット"
mkdir -p "$UNIT_DIR"
for u in meteor-tapo.service meteor-tapo.timer meteor-autolabel.service meteor-autolabel.timer \
         meteor-label.service meteor-cleanup.service meteor-cleanup.timer \
         meteor-twilight.service meteor-twilight.timer; do
    sed "s#%h/ClaudeCode/meteor-detect#$HERE#" "$HERE/tapo/$u" > "$UNIT_DIR/$u"
done
systemctl --user daemon-reload
chmod +x "$HERE/tapo/run-tapo.sh" "$HERE/tapo/bench.sh"

cat <<EOF

準備できました。次の順で進めてください。
  1. 認証情報を確認:    vi $ENV_DIR/tapo.env
  2. 処理速度を確認:    $HERE/tapo/bench.sh clip.mp4
  3. 毎晩の自動起動:    systemctl --user enable --now meteor-tapo.timer meteor-autolabel.timer meteor-cleanup.timer meteor-twilight.timer meteor-label.service
  4. ログインしていなくても動かす: sudo loginctl enable-linger $USER
EOF
