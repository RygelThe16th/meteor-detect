#!/usr/bin/env python3
"""その夜に「流星」と仕分けた候補を、1枚の画像に重ねる。

使い方:
    ~/meteor-venv/bin/python tapo/stack_meteors.py /mnt/meteor/20261129 [--include-auto] [--annotate]
    → <夜のフォルダ>/meteors-20261129[-auto][-time].jpg
    (ラベル付けページの「合成画像」ボタンからも作れる)

- labels.csv で label=meteor かつ人が確認した(by=human)候補を使う
  (--include-auto なら自動の仕分けのまま確認していないものも入れる)
- 背景は流星画像の中央値(月や雲が何か所にも写り込まないように)。
  各流星は movie から検出線を取り直し、その周りの明るい部分だけを背景に比較明で重ねる
- --annotate で各流星の横に時刻を入れる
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


def meteor_mask(night, name, mask_file):
    """流星の部分だけ 1.0 になるマスク(縁はぼかす)と、文字を置く位置を返す。"""
    frames = read_frames(night / f"movie-{name}.mp4")
    if len(frames) < 3:
        return None, None
    h, w = frames[0].shape[:2]
    m = atomcam.make_mask(w, h, mask_file)
    diff = atomcam.diff_brightest(frames, m)
    lines = atomcam.detect(diff, atomcam.scaled_min_length(None, w))
    if lines is None:
        return None, None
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
    return soft, (int(min(xs[i] + 12, w - 130)), int(max(ys[i], 110)))


def output_name(night_name, include_auto=False, annotate=False):
    """既定の出力ファイル名(確認済みのみ / 自動も含む、時刻あり/なしで分ける)。"""
    return "meteors-{}{}{}.jpg".format(night_name, "-auto" if include_auto else "",
                                       "-time" if annotate else "")


def stack(night, include_auto=False, annotate=False, mask_file=None, output=None,
          progress=None):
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
    sample = [imgs[n] for n in names[:: max(1, len(names) // 15)]]
    base = np.median(np.stack(sample), axis=0).astype(np.float32)
    out = base.copy()
    used = 0
    notes = []
    for i, n in enumerate(names):
        if progress:
            progress(i, len(names))
        soft, pos = meteor_mask(night, n, mask_file)
        if soft is None:
            print(f"# {n}: 線が取れないので飛ばします")
            continue
        img = imgs.pop(n).astype(np.float32)
        lighter = np.maximum(out, img)
        out = out * (1 - soft[..., None]) + lighter * soft[..., None]
        used += 1
        notes.append((f"{n[8:10]}:{n[10:12]}:{n[12:14]}", pos))
    dst = Path(output) if output else night / output_name(night.name, include_auto, annotate)
    out = np.clip(out, 0, 255).astype(np.uint8)
    # カメラの日時表示(マスク部分)は何枚分も重なって崩れるので消し、夜の日付と件数を書く
    h, w = out.shape[:2]
    m = atomcam.make_mask(w, h, mask_file)
    if m is not None:
        out[m[..., 0] > 0] = 0
    d = night.name
    cv2.putText(out, f"{d[:4]}-{d[4:6]}-{d[6:]} night  meteors: {used}", (20, 60),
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
    ap.add_argument("--mask", default=str(REPO / "mask_tapo_c325wb.png"))
    ap.add_argument("-o", "--output", help="出力ファイル(既定 <夜>/meteors-<夜>[-auto][-time].jpg)")
    a = ap.parse_args()
    try:
        used, total, dst = stack(a.night, a.include_auto, a.annotate, a.mask, a.output)
    except ValueError as e:
        sys.exit(str(e))
    print(f"{used}/{total} 件を重ねました → {dst}")


if __name__ == "__main__":
    main()
