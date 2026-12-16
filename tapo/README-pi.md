# Raspberry Pi 5 で動かす手順(Tapo C325WB)

## 見込み

Pi 5(2GB)での実測(2026-11-29、`bench.sh`):

| | 処理時間 / 動画の長さ | 最大メモリ |
|---|---|---|
| stream1(2560×1440・20fps) | 92% | 0.73GB |
| stream2(1280×720・20fps) | 21% | 0.23GB |

stream1 はぎりぎり、stream2 は余裕あり。8GB の Pi 5 でも CPU は同じなので、速さはほぼ変わらない見込みです。
(この計測の後、動画ファイル処理でバッチが細切れになる不具合を直したので、stream1 は少し良くなる可能性があります。)

## 用意するもの

- Raspberry Pi 5(8GB 推奨。4GB でも動くはず)
- Raspberry Pi OS **64bit**(Lite で可)
- アクティブクーラー(一晩中フル稼働に近いので)
- 出力の保存先: USB SSD か NAS(SD カードは書き込みで傷むので避ける)
- 有線 LAN 推奨(stream1 は約0.75Mbps〜。Wi-Fi でも可だが切断が増える)

## 1. ファイルを Pi に送る(デスクトップで実行)

`pi@raspberrypi.local` は自分の Pi のユーザー名・ホスト名に読み替えてください。

```bash
rsync -av --exclude .git --exclude test.jpg ~/ClaudeCode/meteor-detect/ pi@raspberrypi.local:meteor-detect/
```

認証情報ファイルと、試験用の動画も送ります。

```bash
ssh pi@raspberrypi.local 'mkdir -p -m 700 ~/.config/meteor-detect'
scp -p ~/.config/meteor-detect/tapo.env pi@raspberrypi.local:.config/meteor-detect/
scp ~/meteor-out/clip.mp4 pi@raspberrypi.local:
```

## 2. 環境を作る(Pi で実行)

```bash
~/meteor-detect/tapo/setup-pi.sh
```

ffmpeg・Python 仮想環境(`~/meteor-venv`)・OpenCV(headless 版)を入れ、systemd のユニットを置きます(この時点では有効化しません)。

## 3. 速度を確かめる(Pi で実行)

```bash
~/meteor-detect/tapo/bench.sh ~/clip.mp4
```

「処理時間: ○○秒(動画の長さの ○○%)」が出ます。

- 70% 未満: そのまま stream1 で運用
- 70〜100%: ぎりぎり。冷却を確認するか stream2 に
- 100% 以上: stream2 に切り替える(`tapo.env` の `stream1` を `stream2` に書き換えるだけ。マスクは自動で縮みます)

温度も見ておくと安心です(80℃を超えると速度が落ちます)。

```bash
vcgencmd measure_temp
```

## 4. 保存先を決める

既定は `~/meteor-out/YYYYMMDD/`。USB SSD などに出すときは、`~/.config/meteor-detect/tapo.env` に1行足します。

```
METEOR_OUT=/mnt/ssd/meteor-out
```

## 5. 毎晩自動で動かす(Pi で実行)

天文薄明の 30 分前に起動し、翌朝の天文薄明の 30 分後に終了します。時刻は `meteor-twilight.timer` が毎週月曜 12:00 に `tapo/twilight.py` で計算し直します(その週でいちばん遅い薄明の終わり − 30 分 〜 いちばん早い薄明の始まり + 30 分。観測地は tapo.env の `METEOR_LAT` / `METEOR_LON` に書く(必須。git には入れない)、余裕の分数は `METEOR_TWILIGHT_MARGIN`)。結果は `~/.config/meteor-detect/night.env` と `~/.config/systemd/user/meteor-tapo.timer.d/twilight.conf` に書かれます。計算結果の確認だけなら `python3 tapo/twilight.py --dry-run`。twilight.py を動かす前は 17:30 〜 05:15 です。

```bash
systemctl --user enable --now meteor-tapo.timer
```

```bash
sudo loginctl enable-linger $USER
```

2つ目は、Pi にログインしていなくても動かすための設定です。

今すぐ試しに動かすとき・状態を見るとき:

```bash
systemctl --user start meteor-tapo.service
```

```bash
systemctl --user status meteor-tapo.service
```

ログは出力フォルダの `atomcam.log` に出ます。「processing is falling behind」が出ていたら処理が追いついていないので、stream2 に切り替えてください。

## メモリについて

フレームの待ち行列は `run-tapo.sh` で80枚(stream1 で約0.9GB、4秒分)に制限しています(`bench.sh` は20枚)。
処理が追いついていれば待ち行列はほぼ空なので、実際の使用量は stream1 で約0.7GB、stream2 で約0.25GB です。
検出したときの mp4・jpg は別スレッドで書き出します。書き出し待ちは最大15件(stream1 で1件=1秒分 約220MB、最大約3.3GB)で、
長いイベント(飛行機など)の間だけ一時的に増えます。stream1 では 4GB 以上の Pi を勧めます。
2GB の Pi で苦しいときは stream2 にするか、`tapo.env` に `METEOR_QUEUE=20` のように書くと減らせます。

## 自動仕分けとラベル付けページ

- `meteor-autolabel.timer`: 毎朝、観測終了の 15 分後(twilight.py が設定。既定 05:30)に `tapo/auto_label.py` で最新の夜の候補を仮仕分けし、`labels.csv` に by=auto で書く(流星 / 飛行機 / 虫 / その他)。人が付けたラベルは変えない。その前に `tapo/train_classifier.py` が人の確認済みラベルで分類器(`/mnt/meteor/meteor_clf.joblib`、ランダムフォレスト)を学習し直し、規則で流星にした候補のうち流星の確率が 0.3(tapo.env の `METEOR_CLF_THRESHOLD`)未満のものは「要確認」(review、`clf_p` 列に確率)にする。精度の確認は `train_classifier.py --eval`。手動なら `~/meteor-venv/bin/python tapo/auto_label.py /mnt/meteor/YYYYMMDD`
- `meteor-cleanup.timer`: 毎朝 06:00 に `tapo/cleanup_old.py` で、7日より前の夜の候補 `YYYYMMDDhhmmss.jpg`・`movie-*.mp4` を削除する。labels.csv で流星か虫(自動の仮ラベルも含む。虫は分類器の学習データ用)、または人が確認した候補は残す。sky-*.jpg・合成画像・labels.csv・atomcam.log も残す。labels.csv のない夜は消さない。日数は tapo.env の `METEOR_KEEP_DAYS` で変更できる。消す量の確認は `python3 tapo/cleanup_old.py --dry-run`
- `meteor-label.service`: ラベル付けページ `http://<Pi のホスト名>:8000/`(常駐、LAN 内専用・認証なし)。「合成画像」で流星を1枚に重ねた画像(`tapo/stack_meteors.py`)を作れる。背景は、星なし(既定)・星空(星が一番よく写った時刻の動画の全フレームの平均。コマンドなら `--stars`、時刻の指定は `--star-time HHMM`)・星の軌跡(コマンドなら `--trails`、`--trail-from/--trail-to HHMM` で時間を絞れる)から選べる。星の軌跡は、観測中に atomcam.py が 5 秒ごとに 1 秒分の平均(8 フレーム)を比較明で重ね、10 分ごとに `trail-YYYYMMDDhhmm.jpg`(約 1.2MB、1 晩 約 90MB、自動削除の対象外)に書いたものを使う(tapo.env の `METEOR_TRAIL_EVERY`・`METEOR_TRAIL_MINUTES`)
