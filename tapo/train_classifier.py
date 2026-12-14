#!/usr/bin/env python3
"""人が確認したラベルで「流星か、それ以外か」の分類器を学習する。

使い方:
    ~/meteor-venv/bin/python tapo/train_classifier.py [--root /mnt/meteor] [--eval]
    (毎朝 meteor-autolabel.service が auto_label.py の前に実行する)

- 学習データ: 各夜の labels.csv の by=human(要確認 review は除く)と、
  <夜>/.label/features.csv の特徴量、atomcam.log のイベントの長さ
- モデル: ランダムフォレスト(scikit-learn)。<root>/meteor_clf.joblib に保存
- auto_label.py は、規則で「流星」にした候補のうち、このモデルの確率が低いものを
  「要確認」(review)に回す
- --eval: 1晩ずつ抜いて学習し、抜いた夜で試す(leave-one-night-out)。規則との比較を表示
"""
import argparse
import csv
import datetime as dt
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auto_label as AL  # noqa: E402

COLUMNS = AL.FEATURES + ["event_secs", "event_ndet"]
MODEL_NAME = "meteor_clf.joblib"
MIN_SAMPLES = 50   # これより少なければ学習しない


def load_features(night):
    fp = night / ".label" / "features.csv"
    feats = {}
    if fp.exists():
        with open(fp, newline="") as fh:
            for r in csv.DictReader(fh):
                if all(k in r for k in AL.FEATURES):
                    feats[r["name"]] = {k: float(r[k]) for k in AL.FEATURES}
    return feats


def collect(root):
    X, y, nights, rule = [], [], [], []
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir() and re.match(r"^\d{8}$", p.name)):
        lp = d / "labels.csv"
        if not lp.exists():
            continue
        feats = load_features(d)
        events = AL.read_events(d)
        for r in AL.load_labels(lp).values():
            n = r["name"]
            if r.get("by") != "human" or r.get("label") in ("review", "") or n not in feats:
                continue
            ev = events.get(n)
            if ev is None and r.get("event_len"):
                secs = int(float(r["event_len"]))
                ev = (secs, secs)
            X.append(AL.feature_row(feats[n], ev))
            y.append(1 if r["label"].startswith("meteor") else 0)
            nights.append(d.name)
            rule.append(1 if AL.classify(n, feats[n], ev)[0] == "meteor" else 0)
    return np.array(X), np.array(y), np.array(nights), np.array(rule)


def make_model():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                  class_weight="balanced", random_state=0, n_jobs=1)


def evaluate(X, y, nights, rule, threshold):
    pr = np.zeros(len(y))
    for n in sorted(set(nights)):
        te = nights == n
        if te.all():
            continue
        pr[te] = make_model().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]

    def line(tag, p):
        tp = int((p & (y == 1)).sum())
        fp = int((p & (y == 0)).sum())
        print(f"  {tag:28s} 流星 {tp}/{int(y.sum())} を残す、流星でないもの {fp}/{int((y == 0).sum())} が流星に入る")

    print("# 1晩ずつ抜いた評価(人が確認した候補のみ)")
    line("規則だけ", rule == 1)
    line(f"規則 + 分類器(p>={threshold})", (rule == 1) & (pr >= threshold))
    line(f"分類器だけ(p>={threshold})", pr >= threshold)


def main():
    ap = argparse.ArgumentParser(description="流星/それ以外の分類器を学習")
    ap.add_argument("--root", default=os.environ.get("METEOR_OUT", "/mnt/meteor"))
    ap.add_argument("--eval", action="store_true", help="1晩ずつ抜いて精度を評価する")
    ap.add_argument("--threshold", type=float,
                    default=float(os.environ.get("METEOR_CLF_THRESHOLD", AL.CLF_THRESHOLD)))
    args = ap.parse_args()
    try:
        os.nice(10)
    except OSError:
        pass
    import joblib

    X, y, nights, rule = collect(args.root)
    print(f"# 学習データ: {len(y)} 件(流星 {int(y.sum())}、それ以外 {int((y == 0).sum())})、{len(set(nights))} 夜")
    if len(y) < MIN_SAMPLES or y.sum() == 0 or y.sum() == len(y):
        sys.exit("# 学習データが足りないので学習しない")
    if args.eval:
        evaluate(X, y, nights, rule, args.threshold)
    model = make_model().fit(X, y)
    out = Path(args.root) / MODEL_NAME
    tmp = out.with_suffix(".tmp")
    joblib.dump(dict(model=model, columns=COLUMNS, n_samples=len(y), n_meteor=int(y.sum()),
                     trained=dt.datetime.now().isoformat(timespec="seconds")), tmp)
    os.replace(tmp, out)
    print(f"# 保存: {out}")


if __name__ == "__main__":
    main()
