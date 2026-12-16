#!/usr/bin/env python3
"""その週の天文薄明から観測時間を決め、systemd の起動時刻と run-tapo.sh の設定を書き換える。

使い方:
    python3 tapo/twilight.py [--lat 緯度] [--lon 経度] [--margin 30] [--days 7] [--dry-run]
    (毎週月曜に meteor-twilight.timer が実行する)

- 今日から --days 夜分の天文薄明(太陽高度 -18°)を計算する
  - 開始 = いちばん遅い「夕方の薄明の終わり」 - margin 分
  - 終了 = いちばん早い「明け方の薄明の始まり」 + margin 分
- 書き出すもの
  - ~/.config/meteor-detect/night.env       METEOR_START / METEOR_END(run-tapo.sh が読む)
  - ~/.config/systemd/user/meteor-tapo.timer.d/twilight.conf       観測の起動時刻
  - ~/.config/systemd/user/meteor-autolabel.timer.d/twilight.conf  仕分けは終了の 15 分後
  そのあと systemctl --user daemon-reload する
- 緯度・経度(度、北緯・東経が正)は tapo.env の METEOR_LAT / METEOR_LON か --lat / --lon で指定する。
  観測地を公開リポジトリに載せないよう、コードに既定値は持たない
- 太陽の位置は NOAA の近似式(誤差 1 分程度)。外部ライブラリは使わない
"""
import argparse
import datetime as dt
import math
import os
import subprocess
import sys
from pathlib import Path

JST = dt.timezone(dt.timedelta(hours=9))
CONF_DIR = Path.home() / ".config/meteor-detect"
UNIT_DIR = Path.home() / ".config/systemd/user"
AUTOLABEL_DELAY = 15  # 観測終了から仕分けまでの分


def sun_alt(t, lat, lon):
    """時刻 t(aware datetime)の太陽高度(度)。NOAA の近似式。"""
    u = t.astimezone(dt.timezone.utc)
    jd = (u - dt.datetime(2000, 1, 1, 12, tzinfo=dt.timezone.utc)).total_seconds() / 86400 + 2451545.0
    c = (jd - 2451545.0) / 36525
    l0 = (280.46646 + c * (36000.76983 + 0.0003032 * c)) % 360
    m = math.radians(357.52911 + c * (35999.05029 - 0.0001537 * c))
    e = 0.016708634 - c * (0.000042037 + 0.0000001267 * c)
    eqc = (math.sin(m) * (1.914602 - c * (0.004817 + 0.000014 * c))
           + math.sin(2 * m) * (0.019993 - 0.000101 * c) + math.sin(3 * m) * 0.000289)
    om = math.radians(125.04 - 1934.136 * c)
    lam = math.radians(l0 + eqc - 0.00569 - 0.00478 * math.sin(om))
    eps0 = 23 + (26 + (21.448 - c * (46.815 + c * (0.00059 - c * 0.001813))) / 60) / 60
    eps = math.radians(eps0 + 0.00256 * math.cos(om))
    dec = math.asin(math.sin(eps) * math.sin(lam))
    y = math.tan(eps / 2) ** 2
    l0r = math.radians(l0)
    eqt = 4 * math.degrees(y * math.sin(2 * l0r) - 2 * e * math.sin(m) + 4 * e * y * math.sin(m) * math.cos(2 * l0r)
                           - 0.5 * y * y * math.sin(4 * l0r) - 1.25 * e * e * math.sin(2 * m))  # 分
    tst = (u.hour * 60 + u.minute + u.second / 60 + eqt + 4 * lon) % 1440  # 真太陽時(分)
    ha = math.radians(tst / 4 - 180)
    la = math.radians(lat)
    return math.degrees(math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)))


def crossing(t0, t1, lat, lon, alt=-18.0):
    """t0〜t1 の間で太陽高度が alt を横切る時刻(1 回だけ横切る前提で二分法)。"""
    f0 = sun_alt(t0, lat, lon) - alt
    if f0 * (sun_alt(t1, lat, lon) - alt) > 0:
        return None
    while (t1 - t0).total_seconds() > 10:
        tm = t0 + (t1 - t0) / 2
        fm = sun_alt(tm, lat, lon) - alt
        if f0 * fm <= 0:
            t1 = tm
        else:
            t0, f0 = tm, fm
    return t0 + (t1 - t0) / 2


def night(d, lat, lon):
    """日付 d の夜の (夕方の薄明の終わり, 明け方の薄明の始まり)。"""
    base = dt.datetime(d.year, d.month, d.day, tzinfo=JST)
    dusk = crossing(base + dt.timedelta(hours=12), base + dt.timedelta(hours=24), lat, lon)
    dawn = crossing(base + dt.timedelta(hours=24), base + dt.timedelta(hours=36), lat, lon)
    return dusk, dawn


def hm(t):
    return t.strftime("%H%M")


def write(path, text, dry):
    print("--- {}\n{}".format(path, text.rstrip()))
    if not dry:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lat", type=float, default=os.environ.get("METEOR_LAT"), help="緯度(既定: METEOR_LAT)")
    ap.add_argument("--lon", type=float, default=os.environ.get("METEOR_LON"), help="経度(既定: METEOR_LON)")
    ap.add_argument("--margin", type=int, default=int(os.environ.get("METEOR_TWILIGHT_MARGIN", 30)),
                    help="薄明より何分広く観測するか(既定 30)")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true", help="計算結果を表示するだけで書き込まない")
    args = ap.parse_args()
    if args.lat is None or args.lon is None:
        sys.exit("# error: 観測地がありません。tapo.env に METEOR_LAT= と METEOR_LON= を書いてください")
    args.lat, args.lon = float(args.lat), float(args.lon)

    today = dt.datetime.now(JST).date()
    dusks, dawns = [], []
    for i in range(args.days):
        d = today + dt.timedelta(days=i)
        dusk, dawn = night(d, args.lat, args.lon)
        if dusk is None or dawn is None:
            sys.exit("# error: {} は天文薄明が終わらない(白夜)ので更新しません".format(d))
        print("{}  薄明終了 {}  薄明開始 {}".format(d, dusk.strftime("%H:%M"), dawn.strftime("%H:%M")))
        dusks.append(dusk)
        dawns.append(dawn)

    margin = dt.timedelta(minutes=args.margin)
    start = (max(dusks) - margin).replace(second=0, microsecond=0)        # 早めに切り捨て
    end = (min(dawns) + margin + dt.timedelta(seconds=59)).replace(second=0, microsecond=0)  # 遅めに切り上げ
    label = end + dt.timedelta(minutes=AUTOLABEL_DELAY)
    print("観測 {} 〜 {}(薄明 ±{} 分)、仕分け {}".format(
        start.strftime("%H:%M"), end.strftime("%H:%M"), args.margin, label.strftime("%H:%M")))

    stamp = "# {} に tapo/twilight.py が自動で書いた(緯度 {} 経度 {})。手で直しても毎週上書きされます。\n".format(
        today, args.lat, args.lon)
    write(CONF_DIR / "night.env", stamp + "METEOR_START={}\nMETEOR_END={}\n".format(hm(start), hm(end)), args.dry_run)
    write(UNIT_DIR / "meteor-tapo.timer.d/twilight.conf",
          stamp + "[Timer]\nOnCalendar=\nOnCalendar=*-*-* {}\n".format(start.strftime("%H:%M")), args.dry_run)
    write(UNIT_DIR / "meteor-autolabel.timer.d/twilight.conf",
          stamp + "[Timer]\nOnCalendar=\nOnCalendar=*-*-* {}\n".format(label.strftime("%H:%M")), args.dry_run)
    if not args.dry_run:
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)


if __name__ == "__main__":
    main()
