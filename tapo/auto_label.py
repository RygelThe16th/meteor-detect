#!/usr/bin/env python3
"""一晩分の流星候補を自動で仮仕分けする(labels.csv に by=auto で書く)。

使い方:
    ~/meteor-venv/bin/python tapo/auto_label.py [/mnt/meteor/20261201] [--force]
    (夜を省略すると最新の夜。毎朝 meteor-autolabel.timer が 05:30 に実行する)

- 候補ごとに movie-*.mp4 を読み、フレーム間の差分で「新しく明るくなった塊」を追跡して
  速さ・直線からのずれ・太さ・写っていたフレーム数を測る(特徴量は <夜>/.label/features.csv)
- atomcam.log の「# event NAME: N detections in Xs」からイベントの長さを読む
- 規則で meteor / aircraft / insect / other に分ける。人が確認したラベル(by=human)は変えない
- 分類器(<root>/meteor_clf.joblib、tapo/train_classifier.py が作る)があれば、規則で
  meteor にした候補のうち流星の確率が METEOR_CLF_THRESHOLD(既定 0.3)未満のものを
  review(要確認)にする。確率は labels.csv の clf_p 列
- --force なしでは、すでに by=auto のラベルがある候補も上書きしない(新しい候補だけ仕分ける)
"""
import argparse
import csv
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import cv2

REPO = Path(__file__).resolve().parent.parent
NAME_RE = re.compile(r"^\d{14}$")
EVENT_RE = re.compile(r"^# event (\d{14}): (\d+) detections in (\d+)s")
SCALE = 2          # 縮小率(2560x1440 → 1280x720 で解析)
MAX_FRAMES = 240   # 1候補で読む最大フレーム数
FEATURES = ["n_track", "span", "speed", "speed_cv", "resid", "width", "area",
            "first", "last", "nframes", "path", "max_thick", "thick_frames", "big_frac", "seg_thick", "thick_in_seg"]
CLF_THRESHOLD = 0.3   # 分類器の流星確率がこれ未満なら「要確認」へ
THICK = 60         # これより太い(px、元の解像度)塊はレンズのすぐ前のもの(明るい流星は 50 前後)


def read_frames(path, mask):
    cap = cv2.VideoCapture(str(path))
    out = []
    while len(out) < MAX_FRAMES:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (g.shape[1] // SCALE, g.shape[0] // SCALE), interpolation=cv2.INTER_AREA)
        if mask is not None:
            if mask.shape != g.shape:
                mask = cv2.resize(mask, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
            g[mask > 0] = 0
        out.append(g.astype(np.int16))
    cap.release()
    return out


def track(frames):
    """各フレームで「前のフレームより明るくなった最大の塊」を探して軌跡を返す。
    あわせて、フレームごとの一番太い塊の太さ(px、縮小後)と面積の割合を返す。"""
    pts = []
    thick = []
    for i in range(1, len(frames)):
        d = frames[i] - frames[i - 1]
        np.clip(d, 0, 255, out=d)
        d8 = d.astype(np.uint8)
        d8 = cv2.GaussianBlur(d8, (3, 3), 0)
        thr = max(12, int(np.percentile(d8, 99.9)) // 2)
        _, bw = cv2.threshold(d8, thr, 255, cv2.THRESH_BINARY)
        n, lab, st, cen = cv2.connectedComponentsWithStats(bw, connectivity=8)
        if n <= 1:
            continue
        # 太さ = 塊の内側の点から縁までの距離の最大 × 2(細い線は小さく、ぼけた帯は大きい)
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        dist = cv2.distanceTransform(bw, cv2.DIST_L2, 3)
        if st[big, cv2.CC_STAT_AREA] >= 50:
            thick.append((2.0 * float(dist[lab == big].max()), i,
                          st[big, cv2.CC_STAT_AREA] / float(bw.size)))
        # 面積×明るさが最大の塊
        best, score = 0, 0
        for k in range(1, n):
            a = st[k, cv2.CC_STAT_AREA]
            if a < 3:
                continue
            s = a * float(d8[lab == k].mean()) if a < 5000 else a * 50.0
            if s > score:
                best, score = k, s
        if not best:
            continue
        a = int(st[best, cv2.CC_STAT_AREA])
        w = st[best, cv2.CC_STAT_WIDTH]
        h = st[best, cv2.CC_STAT_HEIGHT]
        pts.append((i, float(cen[best][0]), float(cen[best][1]), a, max(w, h),
                    2.0 * float(dist[lab == best].max())))
    return pts, thick


def features(movie, mask):
    frames = read_frames(movie, mask)
    f = dict(nframes=len(frames), n_track=0, span=0, speed=0, speed_cv=0, resid=0,
             width=0, area=0, first=-1, last=-1, path=0, max_thick=0, thick_frames=0, big_frac=0,
             seg_thick=0, thick_in_seg=0)
    if len(frames) < 3:
        return f
    pts, thick = track(frames)
    if thick:
        t = np.array(thick)
        f["max_thick"] = float(t[:, 0].max()) * SCALE
        f["thick_frames"] = int((t[:, 0] * SCALE >= THICK).sum())
        f["big_frac"] = float(t[:, 2].max())
    if len(pts) < 2:
        f["n_track"] = len(pts)
        return f
    # 一番長く続く「近いところを動いた点の列」を取り出す(ノイズの飛びを捨てる)
    segs, cur = [], [pts[0]]
    for p in pts[1:]:
        q = cur[-1]
        if p[0] - q[0] <= 3 and math.hypot(p[1] - q[1], p[2] - q[2]) < 120:
            cur.append(p)
        else:
            segs.append(cur)
            cur = [p]
    segs.append(cur)
    seg = max(segs, key=len)
    a = np.array(seg, dtype=float)
    fr, xs, ys, area, ext = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    f["seg_thick"] = float(a[:, 5].max()) * SCALE   # 追跡した物体そのものの太さ
    # 追跡した物体が動いている間(前後2フレーム含む)に太い塊が写ったフレーム数
    f["thick_in_seg"] = sum(1 for tk, i, _ in thick
                            if tk * SCALE >= THICK and fr[0] - 2 <= i <= fr[-1] + 2)
    f["n_track"] = len(seg)
    f["first"], f["last"] = int(fr[0]), int(fr[-1])
    f["span"] = int(fr[-1] - fr[0] + 1)
    steps = np.hypot(np.diff(xs), np.diff(ys)) / np.maximum(np.diff(fr), 1)
    f["path"] = float(math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])) * SCALE
    if len(steps):
        f["speed"] = float(np.median(steps)) * SCALE
        f["speed_cv"] = float(np.std(steps) / (np.mean(steps) + 1e-6))
    if len(seg) >= 3:
        P = np.c_[xs, ys] - [xs.mean(), ys.mean()]
        _, s, _ = np.linalg.svd(P, full_matrices=False)
        f["resid"] = float(s[1] / math.sqrt(len(seg))) * SCALE
    # 太さ: 塊の面積 / 塊の長さ(1フレームで動いた分の長さ)
    f["area"] = float(np.median(area)) * SCALE * SCALE
    f["width"] = float(np.median(area / np.maximum(ext, 1))) * SCALE
    return f


def read_events(night):
    ev = {}
    log = night / "atomcam.log"
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            m = EVENT_RE.match(line)
            if m:
                ev[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return ev


def feature_row(f, ev):
    """分類器に渡す1行(特徴量 + イベントの秒数・検出数)。train_classifier.py と共通。"""
    ndet, secs = ev if ev else (1, 1)
    return [f[k] for k in FEATURES] + [float(secs), float(ndet)]


def load_classifier(root):
    path = Path(root) / "meteor_clf.joblib"
    if not path.exists():
        return None
    try:
        import joblib
        clf = joblib.load(path)
    except Exception as e:  # sklearn がない・壊れたファイルなど。規則だけで続ける
        print("# classifier not used: {}".format(e), file=sys.stderr)
        return None
    print("# classifier: {} ({} samples, trained {})".format(
        path, clf["n_samples"], clf["trained"]), file=sys.stderr)
    return clf


def classify(name, f, ev):
    """(label, 理由) を返す。"""
    ndet, secs = ev if ev else (1, 1)
    if f["big_frac"] > 0.25:
        return "other", "large area (light/cloud)"
    # 太くぼけた帯: レンズのすぐ前を飛んだ虫など。1〜3 フレームだけなら虫、
    # 長く写るものは糸・枝・雲などとして「その他」。
    # (流星と同時に別の場所でぼけた物が写ると、流星もこちらに入る。まれなので許容)
    if f["max_thick"] >= THICK:
        if 0 < f["thick_frames"] <= 3:
            return "insect", "thick blur, near lens"
        return "other", "thick, persistent"
    if f["n_track"] < 2:
        return "other", "no track"
    speed, span, resid = f["speed"], f["span"], f["resid"]
    straight = resid < max(3.0, 0.02 * f["path"])
    if secs >= 4 or (span >= 30 and speed < 8):
        if straight or speed < 8:
            return "aircraft", "long/slow"
        return "insect", "long, not straight"
    if f["width"] > 12 or f["area"] > 4000:
        return "insect" if f["area"] < 200000 else "other", "thick/blob"
    if speed >= 8 and span <= 30 and straight and f["speed_cv"] < 0.8:
        return "meteor", "fast, straight, short"
    if speed >= 8 and span <= 30 and straight:
        return "meteor", "fast, straight (uneven speed)"
    if speed >= 4 and span <= 18 and straight:
        # 遠くの遅い流星(飛行機は 2〜4 px/フレームで1秒ずっと写る)
        return "meteor", "slow, straight, short"
    if not straight:
        if speed >= 30 and span <= 12 and f["width"] < 5 and f["area"] < 150:
            # 細く速いが追跡が飛んだもの(暗い流星で星と取り違えるなど)
            return "meteor", "fast, thin, irregular track"
        return "insect", "curved"
    return "other", "slow/short"


def load_labels(path):
    rows = {}
    if path.exists():
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                rows[r["name"]] = r
    return rows


def write_labels(path, rows):
    keys = ["name", "label", "by"]
    for r in rows.values():
        keys += [k for k in r if k not in keys]
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for n in sorted(rows):
            w.writerow({k: rows[n].get(k, "") for k in keys})
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description="流星候補の自動仮仕分け")
    ap.add_argument("night", nargs="?",
                    help="夜のフォルダ(例: /mnt/meteor/20261201)。省略すると --root の中の最新の夜")
    ap.add_argument("--root", default=os.environ.get("METEOR_OUT", "/mnt/meteor"))
    ap.add_argument("--force", action="store_true", help="by=auto のラベルも付け直す")
    ap.add_argument("--mask", default=str(REPO / "mask_tapo_c325wb.png"))
    ap.add_argument("--dry-run", action="store_true", help="labels.csv を書かずに結果だけ表示")
    args = ap.parse_args()
    try:
        os.nice(10)
    except OSError:
        pass
    if args.night:
        night = Path(args.night)
    else:
        nights = sorted(d for d in Path(args.root).iterdir()
                        if d.is_dir() and re.match(r"^\d{8}$", d.name))
        if not nights:
            sys.exit("# no night folder in {}".format(args.root))
        night = nights[-1]
    mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
    clf = load_classifier(night.parent)
    threshold = float(os.environ.get("METEOR_CLF_THRESHOLD", CLF_THRESHOLD))
    names = sorted(p.stem for p in night.glob("[0-9]*.jpg") if NAME_RE.match(p.stem))
    events = read_events(night)

    cache = night / ".label"
    cache.mkdir(exist_ok=True)
    fpath = cache / "features.csv"
    feats = {}
    if fpath.exists():
        with open(fpath, newline="") as fh:
            for r in csv.DictReader(fh):
                if all(k in r for k in FEATURES):   # 項目が増えた古いキャッシュは作り直す
                    feats[r["name"]] = {k: float(r[k]) for k in FEATURES}
    new = [n for n in names if n not in feats]
    for i, n in enumerate(new):
        movie = night / ("movie-" + n + ".mp4")
        feats[n] = features(movie, mask) if movie.exists() else features(Path("/nonexistent"), mask)
        if (i + 1) % 20 == 0:
            print("# features {}/{}".format(i + 1, len(new)), file=sys.stderr)
    if new:
        with open(fpath, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["name"] + FEATURES)
            for n in sorted(feats):
                w.writerow([n] + ["{:.3f}".format(feats[n][k]) for k in FEATURES])

    lpath = night / "labels.csv"
    rows = load_labels(lpath)
    counts = {}
    for n in names:
        r = rows.get(n)
        if r and r.get("by") == "human":
            continue
        if r and r.get("by") == "auto" and not args.force:
            continue
        ev = events.get(n)
        label, why = classify(n, feats[n], ev)
        clf_p = ""
        if clf is not None and label == "meteor":
            p = float(clf["model"].predict_proba([feature_row(feats[n], ev)])[0, 1])
            clf_p = "{:.2f}".format(p)
            if p < threshold:
                label, why = "review", "{}; clf p={:.2f}".format(why, p)
        counts[label] = counts.get(label, 0) + 1
        nr = dict(r or {}, name=n, label=label, by="auto",
                  event_len=str(ev[1]) if ev else (r or {}).get("event_len", ""),
                  auto_note=why, clf_p=clf_p)
        if args.dry_run:
            print(n, label, why, " ".join("{}={:.1f}".format(k, feats[n][k]) for k in FEATURES))
        rows[n] = nr
    if not args.dry_run:
        write_labels(lpath, rows)
    print("# {}: {} candidates, auto-labeled {}".format(
        night.name, len(names), " ".join("{}={}".format(k, v) for k, v in sorted(counts.items()))))


if __name__ == "__main__":
    main()
