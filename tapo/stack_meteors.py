#!/usr/bin/env python3
"""その夜に「流星」と仕分けた候補を、1枚の画像に重ねる。

使い方:
    ~/meteor-venv/bin/python tapo/stack_meteors.py /mnt/meteor/20261129 [--include-auto] [--annotate]
        [--stars [--star-time HHMM] | --trails [--trail-from HHMM] [--trail-to HHMM]]
    → <夜のフォルダ>/meteors-20261129[-auto][-time][-stars|-trails].jpg
    (ラベル付けページの「合成画像」ボタンからも作れる)

- labels.csv で label=meteor かつ人が確認した(by=human)候補を使う
  (--include-auto なら自動の仕分けのまま確認していないものも入れる)
- 背景は流星画像の中央値(月や雲が何か所にも写り込まないように)。
  各流星は movie から検出線を取り直し、その周りの明るい部分だけを背景に比較明で重ねる
- --annotate で各流星の横に時刻を入れる
- --stars で背景を1つの時刻の星空にする(星が点で残る)。その流星候補の動画の全フレームの
  平均(ノイズが減る)。時刻は星が一番多く写った流星を自動で選ぶか、--star-time で指定。
  ほかの時刻の流星は地上に対して同じ位置に重ねるので、星とは厳密には合わない
- --trails で背景を星の軌跡(日周運動)にする。観測中に atomcam.py --trail_every が
  10分ごとに書く trail-YYYYMMDDhhmm.jpg を比較明で重ねる。--trail-from/--trail-to で時間を絞れる
  (月や雲・薄明の時間を外すなど)。各画像から空の明るさを引いて星の光だけを重ね、
  --trail-cut より暗い軌跡は消す(暗い星まで写って全体が白っぽくなるのを防ぐ)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import atomcam  # noqa: E402

MARGIN = 40      # 検出線の外側に取る余白(px)
THRESH = 12      # 差分がこれより明るい画素を流星の一部とみなす


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def meteor_mask(night, name, mask_file, want_sky=False):
    """流星の部分だけ 1.0 になるマスク(縁はぼかす)と、文字を置く位置を返す。
    want_sky なら3つ目に、その時刻の流星のない空(フレームの中央値)も返す。"""
    frames = read_frames(night / f"movie-{name}.mp4")
    if len(frames) < 3:
        return None, None, None
    h, w = frames[0].shape[:2]
    m = atomcam.make_mask(w, h, mask_file)
    diff = atomcam.diff_brightest(frames, m)
    lines = atomcam.detect(diff, atomcam.scaled_min_length(None, w))
    if lines is None:
        return None, None, None
    sky = None
    if want_sky:
        # 流星が写るのは数フレームなので、間引いたフレームの中央値で流星が消える
        step = max(1, len(frames) // 15)
        sky = np.median(np.stack(frames[::step]), axis=0).astype(np.float32)
    L = lines.reshape(-1, 4)
    # 検出線を太く描いた範囲の中で、差分が明るい画素だけを取る
    region = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in L:
        cv2.line(region, (int(x1), int(y1)), (int(x2), int(y2)), 255, 2 * MARGIN)
    g = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    bright = (g > THRESH).astype(np.uint8) * 255
    bright = cv2.dilate(bright, np.ones((5, 5), np.uint8))
    sel = cv2.bitwise_and(region, bright)
    soft = cv2.GaussianBlur(sel, (0, 0), 3).astype(np.float32) / 255
    # 時刻は線の上端のすぐ横に置く
    xs = np.r_[L[:, 0], L[:, 2]]
    ys = np.r_[L[:, 1], L[:, 3]]
    i = int(np.argmin(ys))
    return soft, (int(min(xs[i] + 12, w - 130)), int(max(ys[i], 110))), sky


def output_name(night_name, include_auto=False, annotate=False, stars=False, trails=False):
    """既定の出力ファイル名(確認済みのみ / 自動も含む、時刻あり/なし、背景の種類で分ける)。"""
    return "meteors-{}{}{}{}.jpg".format(night_name, "-auto" if include_auto else "",
                                         "-time" if annotate else "",
                                         "-trails" if trails else "-stars" if stars else "")


def night_minutes(hhmm):
    """夜をまたぐ時刻を比べるための分(18時より前は翌日として数える)。"""
    m = int(hhmm[:2]) * 60 + int(hhmm[2:4])
    return m + 24 * 60 if m < 18 * 60 else m


TRAIL_CUT = 190     # 空との差がこれより暗い星の軌跡は消す(暗い星まで写って白っぽくなるのを防ぐ)
TRAIL_SOFT = 15     # 消す・残すの境目をなだらかにする幅
TRAIL_SKY = 0.6     # 空・地上の明るさ(その夜で一番暗かった空)に掛ける割合


def sky_level(img):
    """星を除いた空の明るさ(大きな範囲のメディアン)。"""
    h, w = img.shape[:2]
    s = cv2.resize(img, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    s = cv2.medianBlur(s, 15)
    return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def trail_background(night, t_from=None, t_to=None, cut=TRAIL_CUT):
    """trail-*.jpg を重ねた星の軌跡と、(最初, 最後) の時刻 HHMM を返す。
    そのまま比較明にすると薄明や月で明るい時間の空が全体に残るので、10分ごとの画像から
    空の明るさを引いた「星の光」だけを比較明で重ね、一番暗かった空の上に載せる。
    空との差が cut より小さい暗い星の軌跡は消し、明るい星の軌跡はそのままの明るさで残す。"""
    paths = sorted(night.glob("trail-[0-9]*.jpg"), key=lambda p: p.stem[6:])
    lo = night_minutes(t_from) if t_from else -1
    hi = night_minutes(t_to) if t_to else 10 ** 9
    paths = [p for p in paths if lo <= night_minutes(p.stem[-4:]) < hi]
    sky = light = None
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        b = sky_level(img)
        r = np.clip(img.astype(np.float32) - b, 0, None)
        sky = b if sky is None else np.minimum(sky, b)
        light = r if light is None else np.maximum(light, r)
    if light is None:
        return None, None
    light *= np.clip((light - cut + TRAIL_SOFT) / (2 * TRAIL_SOFT), 0, 1)
    return sky * TRAIL_SKY + light, (paths[0].stem[-4:], paths[-1].stem[-4:])


def star_score(img):
    """星らしい点(周りより明るい小さな点)の数。空が明るい・雲がある時刻は少なくなる。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32)
    r = g - cv2.GaussianBlur(g, (0, 0), 8)
    return int(((r > 18) & (r == cv2.dilate(r, np.ones((5, 5), np.uint8)))).sum())


def star_background(night, names, imgs, star_time=None):
    """星空の背景(流星候補1件の動画の全フレームの平均)と、その候補名を返す。"""
    have = [n for n in names if (night / f"movie-{n}.mp4").exists()]
    if not have:
        return None, None
    if star_time:
        want = night_minutes(star_time)
        pick = min(have, key=lambda n: abs(night_minutes(n[8:12]) - want))
    else:
        pick = max(have, key=lambda n: star_score(imgs[n]))
    acc, k = None, 0
    cap = cv2.VideoCapture(str(night / f"movie-{pick}.mp4"))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        acc = f.astype(np.float32) if acc is None else acc + f
        k += 1
    cap.release()
    return (acc / k if k else None), pick


def stack(night, include_auto=False, annotate=False, mask_file=None, output=None,
          progress=None, stars=False, star_time=None, trails=False,
          trail_from=None, trail_to=None, trail_cut=TRAIL_CUT):
    """流星を1枚に重ねて保存し、(重ねた件数, 対象の件数, 出力パス) を返す。
    対象がなければ ValueError。progress(i, n) で進み具合を知らせる。"""
    night = Path(night)
    mask_file = mask_file or str(REPO / "mask_tapo_c325wb.png")
    labels = night / "labels.csv"
    rows = []
    if labels.exists():
        with open(labels, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("label") == "meteor"
                    and (include_auto or r.get("by") == "human")]
    names = sorted(r["name"] for r in rows if (night / f"{r['name']}.jpg").exists())
    if not names:
        raise ValueError("流星に仕分けた候補がありません" if include_auto else
                         "確認済みの流星がありません(自動の仕分けも入れるなら --include-auto)")

    imgs = {n: cv2.imread(str(night / f"{n}.jpg")) for n in names}
    base = star_name = trail_span = None
    if trails:
        base, trail_span = trail_background(night, trail_from, trail_to, trail_cut)
        if base is None:
            raise ValueError("この夜(の指定した時間)には星の軌跡の画像 trail-*.jpg がありません")
    elif stars:
        base, star_name = star_background(night, names, imgs, star_time)
        if base is None:
            print("# 星空の背景にする動画がないので、いつもの背景にします")
    if base is None:
        sample = [imgs[n] for n in names[:: max(1, len(names) // 15)]]
        base = np.median(np.stack(sample), axis=0).astype(np.float32)
    # 星空・軌跡の背景はノイズが少ないので、流星は光の部分だけを足す
    base_clean = star_name is not None or trail_span is not None
    out = base.copy()
    used = 0
    notes = []
    for i, n in enumerate(names):
        if progress:
            progress(i, len(names))
        soft, pos, sky = meteor_mask(night, n, mask_file, want_sky=base_clean)
        if soft is None:
            print(f"# {n}: 線が取れないので飛ばします")
            continue
        img = imgs.pop(n).astype(np.float32)
        if sky is not None:
            # 星空の背景は平均でノイズが少ないので、流星の画像からその時刻の空を引き、
            # 流星の光だけを背景に足す(そのまま重ねると流星の周りが明るい帯になる)
            img = out + np.clip(img - sky - THRESH, 0, None)
        lighter = np.maximum(out, img)
        out = out * (1 - soft[..., None]) + lighter * soft[..., None]
        used += 1
        notes.append((f"{n[8:10]}:{n[10:12]}:{n[12:14]}", pos))
    dst = Path(output) if output else night / output_name(night.name, include_auto, annotate,
                                                          stars, trails)
    out = np.clip(out, 0, 255).astype(np.uint8)
    # カメラの日時表示(マスク部分)は何枚分も重なって崩れるので消し、夜の日付と件数を書く
    h, w = out.shape[:2]
    m = atomcam.make_mask(w, h, mask_file)
    if m is not None:
        out[m[..., 0] > 0] = 0
    d = night.name
    title = f"{d[:4]}-{d[4:6]}-{d[6:]} night  meteors: {used}"
    if star_name:
        title += f"  stars: {star_name[8:10]}:{star_name[10:12]}"
    if trail_span:
        a, b = trail_span
        title += f"  trails: {a[:2]}:{a[2:]}-{b[:2]}:{b[2:]}"
    cv2.putText(out, title, (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
    if annotate:
        for text, pos in notes:
            cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
    tmp = dst.with_name(dst.stem + ".tmp.jpg")
    cv2.imwrite(str(tmp), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    tmp.replace(dst)
    if progress:
        progress(len(names), len(names))
    return used, len(names), dst


def main():
    ap = argparse.ArgumentParser(description="流星と仕分けた候補を1枚に重ねる")
    ap.add_argument("night", help="夜のフォルダ(例 /mnt/meteor/20261129)")
    ap.add_argument("--include-auto", action="store_true",
                    help="自動の仕分けのまま確認していない流星も入れる(既定は人が確認したものだけ)")
    ap.add_argument("--annotate", action="store_true", help="各流星の横に時刻を入れる")
    ap.add_argument("--stars", action="store_true", help="背景を1つの時刻の星空にする(星を残す)")
    ap.add_argument("--star-time", metavar="HHMM",
                    help="--stars の背景にする時刻(一番近い流星候補の動画を使う。既定は星が一番多い時刻)")
    ap.add_argument("--trails", action="store_true",
                    help="背景を星の軌跡(日周運動)にする(観測中に作った trail-*.jpg を使う)")
    ap.add_argument("--trail-from", metavar="HHMM", help="--trails で使う時間の始め")
    ap.add_argument("--trail-to", metavar="HHMM", help="--trails で使う時間の終わり")
    ap.add_argument("--trail-cut", type=float, default=TRAIL_CUT,
                    help=f"--trails で空との差がこれより暗い軌跡を消す(大きいほど暗い星が減る。既定 {TRAIL_CUT})")
    ap.add_argument("--mask", default=str(REPO / "mask_tapo_c325wb.png"))
    ap.add_argument("-o", "--output", help="出力ファイル(既定 <夜>/meteors-<夜>[-auto][-time].jpg)")
    a = ap.parse_args()
    try:
        for v in (a.star_time, a.trail_from, a.trail_to):
            if v and not (len(v) == 4 and v.isdigit()):
                raise ValueError("時刻は HHMM の形で(例 0130)")
        trails = a.trails or bool(a.trail_from or a.trail_to)
        used, total, dst = stack(a.night, a.include_auto, a.annotate, a.mask, a.output,
                                 stars=not trails and (a.stars or bool(a.star_time)),
                                 star_time=a.star_time, trails=trails,
                                 trail_from=a.trail_from, trail_to=a.trail_to,
                                 trail_cut=a.trail_cut)
    except ValueError as e:
        sys.exit(str(e))
    print(f"{used}/{total} 件を重ねました → {dst}")


if __name__ == "__main__":
    main()
