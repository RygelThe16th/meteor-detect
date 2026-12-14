#!/usr/bin/env python3
"""古い夜の候補ファイル(mp4・jpg)を消して、観測用カードの空きを保つ。

使い方:
    python3 tapo/cleanup_old.py [--days 7] [--root /mnt/meteor] [--dry-run]
    (毎朝 meteor-cleanup.timer が 06:00 に実行する)

- 対象は <root>/YYYYMMDD/ のうち、夜の日付が今日より --days 日以上前のもの
- 消すのは候補の YYYYMMDDhhmmss.jpg と movie-YYYYMMDDhhmmss.mp4、表示用キャッシュ .label/<名前>/
- 残すもの:
  - labels.csv で label=meteor・insect・review の候補(自動の仮ラベルも含む。虫は分類器の学習データ用、
    review は規則では流星だが分類器が疑ったもの)
  - 人が確認した候補(by=human。虫・飛行機・要確認なども学習データとして残す)
  - sky-*.jpg、合成画像 meteors-*.jpg、labels.csv、atomcam.log、.label/features.csv
- labels.csv がない夜は、まだ仕分けていないので何も消さない
- 消した後、meteor/ フォルダの中のリンク切れも消す
"""
import argparse
import csv
import datetime as dt
import os
import re
import shutil
import sys
from pathlib import Path

NIGHT_RE = re.compile(r"^\d{8}$")
NAME_RE = re.compile(r"^\d{14}$")


def keep_set(labels_path):
    keep = set()
    with open(labels_path, newline="") as fh:
        for row in csv.DictReader(fh):
            name = row.get("name", "")
            label = row.get("label", "")
            # 旧形式(meteor_likely / meteor_possible)も流星として扱う
            if row.get("by") == "human" or label.startswith("meteor") or label in ("insect", "review"):
                keep.add(name)
    return keep


def candidate_files(d):
    """候補名 → その候補のファイル一覧"""
    files = {}
    for p in d.iterdir():
        if not p.is_file() or p.is_symlink():
            continue
        if p.suffix == ".jpg" and NAME_RE.match(p.stem):
            files.setdefault(p.stem, []).append(p)
        elif p.suffix == ".mp4" and p.stem.startswith("movie-") and NAME_RE.match(p.stem[6:]):
            files.setdefault(p.stem[6:], []).append(p)
    return files


def clean_night(d, dry_run):
    labels = d / "labels.csv"
    if not labels.exists():
        print(f"{d.name}: labels.csv がないので飛ばす")
        return 0, 0
    keep = keep_set(labels)
    n_del = n_bytes = 0
    for name, paths in sorted(candidate_files(d).items()):
        if name in keep:
            continue
        for p in paths:
            n_bytes += p.stat().st_size
            n_del += 1
            if not dry_run:
                p.unlink()
        cache = d / ".label" / name
        if cache.is_dir() and not dry_run:
            shutil.rmtree(cache)
    links = d / "meteor"
    if links.is_dir() and not dry_run:
        for p in links.iterdir():
            if p.is_symlink() and not p.exists():
                p.unlink()
    if n_del:
        print(f"{d.name}: {n_del} ファイル {n_bytes / 1e9:.2f} GB を{'消す予定' if dry_run else '削除'}"
              f"(残す候補 {len(keep)} 件)")
    return n_del, n_bytes


def main():
    ap = argparse.ArgumentParser(description="古い夜の候補 mp4・jpg を削除(流星・虫と確認済みは残す)")
    ap.add_argument("--root", default=os.environ.get("METEOR_OUT", "/mnt/meteor"))
    ap.add_argument("--days", type=int, default=int(os.environ.get("METEOR_KEEP_DAYS", "7")),
                    help="この日数より前の夜を対象にする(既定 7)")
    ap.add_argument("--dry-run", action="store_true", help="消さずに、消す予定の量だけ表示")
    args = ap.parse_args()

    root = Path(args.root)
    if not os.path.ismount(root) and root == Path("/mnt/meteor"):
        sys.exit(f"{root} がマウントされていない")
    cutoff = (dt.date.today() - dt.timedelta(days=args.days)).strftime("%Y%m%d")
    total_n = total_b = 0
    for d in sorted(root.iterdir()):
        if d.is_dir() and NIGHT_RE.match(d.name) and d.name < cutoff:
            n, b = clean_night(d, args.dry_run)
            total_n += n
            total_b += b
    print(f"合計 {total_n} ファイル {total_b / 1e9:.2f} GB"
          f"{'(dry-run、何も消していない)' if args.dry_run else ''}(対象: {cutoff} より前の夜)")


if __name__ == "__main__":
    main()
