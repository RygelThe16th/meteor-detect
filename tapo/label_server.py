#!/usr/bin/env python3
"""流星候補のラベル付けページ(Pi で動かし、同じ LAN のブラウザから開く)。

使い方:
    ~/meteor-venv/bin/python tapo/label_server.py [--root /mnt/meteor] [--port 8000]
    → ブラウザで http://<Pi のホスト名>:8000/

- 夜ごとのフォルダ(<root>/YYYYMMDD/)の候補 YYYYMMDDhhmmss.jpg / movie-*.mp4 を1件ずつ表示する
- ラベルは <root>/YYYYMMDD/labels.csv に保存(name,label,by,…)。by=human が人の確認済み、
  by=auto は自動の仮ラベル(画面では「候補」として表示)
- 表示用の縮小画像・切り出し画像・H.264 動画は <root>/YYYYMMDD/.label/ にキャッシュする
- 認証はないので、家の LAN の中だけで使うこと。書き込むのは labels.csv と .label/ だけ
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import numpy as np
import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import atomcam  # noqa: E402

LABELS = [("meteor", "流星"), ("aircraft", "飛行機"), ("insect", "虫"),
          ("spider", "蜘蛛の糸"), ("other", "その他(雲・月・光など)")]
LABEL_KEYS = {k for k, _ in LABELS}
# 12/1 に作った自動仕分けのラベル名 → 新しいラベル名
OLD_LABELS = {"meteor_likely": "meteor", "meteor_possible": "meteor",
              "insect_other": "insect", "aircraft": "aircraft"}
NIGHT_RE = re.compile(r"^\d{8}$")
NAME_RE = re.compile(r"^\d{14}$")
MEDIA = {"full.jpg": "image/jpeg", "crop.jpg": "image/jpeg", "crop.mp4": "video/mp4"}

ROOT = None
MASK = None
_locks = {}
_locks_guard = threading.Lock()
_csv_lock = threading.Lock()


def lock_for(key):
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


# ---------------------------------------------------------------- データ

def night_dir(night):
    if not NIGHT_RE.match(night or ""):
        raise ValueError("bad night")
    d = ROOT / night
    if not d.is_dir():
        raise ValueError("no such night")
    return d


def candidates(night):
    d = night_dir(night)
    return sorted(p.stem for p in d.glob("[0-9]*.jpg") if NAME_RE.match(p.stem))


def load_labels(night):
    """name -> 行(dict)。旧形式(by 列なし)は自動ラベルとして読み替える。"""
    path = night_dir(night) / "labels.csv"
    rows = {}
    if not path.exists():
        return rows
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("by"):
                r["by"] = "auto"
                r["label"] = OLD_LABELS.get(r.get("label", ""), r.get("label", ""))
            rows[r["name"]] = r
    return rows


def save_label(night, name, label):
    path = night_dir(night) / "labels.csv"
    with _csv_lock:
        rows = load_labels(night)
        r = rows.setdefault(name, {"name": name})
        r["label"] = label
        r["by"] = "human"
        keys = ["name", "label", "by"]
        for row in rows.values():
            keys += [k for k in row if k not in keys]
        tmp = path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            for n in sorted(rows):
                w.writerow(rows[n])
        os.replace(tmp, path)


# ---------------------------------------------------------------- 表示用データの作成

def prepare(night, name):
    """縮小画像・切り出し画像・切り出し動画を作る(キャッシュ済みなら何もしない)。"""
    d = night_dir(night)
    if not NAME_RE.match(name) or not (d / (name + ".jpg")).exists():
        raise ValueError("no such candidate")
    cache = d / ".label" / name
    if (cache / "crop.mp4").exists():
        return cache
    with lock_for((night, name)):
        if (cache / "crop.mp4").exists():
            return cache
        cache.mkdir(parents=True, exist_ok=True)
        comp = cv2.imread(str(d / (name + ".jpg")))
        h, w = comp.shape[:2]
        cv2.imwrite(str(cache / "full.jpg"), cv2.resize(comp, (1280, 1280 * h // w)),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])

        movie = d / ("movie-" + name + ".mp4")
        frames = []
        cap = cv2.VideoCapture(str(movie))
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()

        lines = None
        diff = np.zeros_like(comp)
        if len(frames) >= 3:
            mask = atomcam.make_mask(w, h, MASK)
            diff = atomcam.diff_brightest(frames, mask)
            lines = atomcam.detect(diff, atomcam.scaled_min_length(None, w))
        if lines is not None:
            L = lines.reshape(-1, 4)
            xs, ys = np.r_[L[:, 0], L[:, 2]], np.r_[L[:, 1], L[:, 3]]
            x_lo, x_hi, y_lo, y_hi = xs.min(), xs.max(), ys.min(), ys.max()
        else:
            # 線が取れなかったら、一番大きく変化した場所を中心にする。
            g = cv2.GaussianBlur(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY), (9, 9), 0)
            cy, cx = np.unravel_index(np.argmax(g), g.shape)
            x_lo = x_hi = cx
            y_lo = y_hi = cy
        size = int(min(max(400, x_hi - x_lo + 120, y_hi - y_lo + 120), h)) // 2 * 2
        x0 = int(min(max((x_lo + x_hi) // 2 - size // 2, 0), w - size)) // 2 * 2
        y0 = int(min(max((y_lo + y_hi) // 2 - size // 2, 0), h - size)) // 2 * 2

        c1 = comp[y0:y0 + size, x0:x0 + size]
        c2 = cv2.normalize(diff[y0:y0 + size, x0:x0 + size], None, 0, 255, cv2.NORM_MINMAX)
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                cv2.line(c2, (int(x1) - x0, int(y1) - y0), (int(x2) - x0, int(y2) - y0),
                         (0, 0, 255), 1)
        tile = cv2.resize(np.hstack([c1, c2]), (1040, 520))
        cv2.imwrite(str(cache / "crop.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 88])

        info = dict(nframes=len(frames), nlines=0 if lines is None else len(lines),
                    crop=[x0, y0, size], frame=[w, h])
        (cache / "info.json").write_text(json.dumps(info))

        # ブラウザで再生できる H.264 にして、切り出し部分だけを動画にする。
        tmp = cache / "crop.tmp.mp4"
        if frames:
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(movie),
                 "-vf", "crop={0}:{0}:{1}:{2},scale=520:520".format(size, x0, y0),
                 "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
                check=True)
        else:
            tmp.write_bytes(b"")
        os.replace(tmp, cache / "crop.mp4")
        return cache


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, ctype):
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)$", rng or "")
        if m and size:
            if m.group(1):
                start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
            elif m.group(2):
                start = max(size - int(m.group(2)), 0)
            self.send_response(206)
            self.send_header("Content-Range", "bytes {}-{}/{}".format(start, end, size))
        else:
            self.send_response(200)
        length = max(end - start + 1, 0)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            self.wfile.write(f.read(length))

    def do_GET(self):
        parts = [p for p in self.path.split("?")[0].split("/") if p]
        try:
            if not parts:
                body = PAGE.replace("__LABELS__", json.dumps(LABELS, ensure_ascii=False)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parts == ["api", "nights"]:
                out = []
                for d in sorted(ROOT.iterdir(), reverse=True):
                    if d.is_dir() and NIGHT_RE.match(d.name):
                        names = candidates(d.name)
                        labels = load_labels(d.name)
                        done = sum(1 for n in names if labels.get(n, {}).get("by") == "human")
                        out.append(dict(night=d.name, total=len(names), done=done))
                self.send_json(out)
            elif len(parts) == 3 and parts[:2] == ["api", "night"]:
                labels = load_labels(parts[2])
                self.send_json([dict(name=n, label=labels.get(n, {}).get("label", ""),
                                     by=labels.get(n, {}).get("by", ""))
                                for n in candidates(parts[2])])
            elif len(parts) == 4 and parts[0] == "media" and parts[3] in MEDIA:
                cache = prepare(parts[1], parts[2])
                self.send_file(cache / parts[3], MEDIA[parts[3]])
            else:
                self.send_json({"error": "not found"}, 404)
        except ValueError as e:
            self.send_json({"error": str(e)}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        try:
            if self.path != "/api/label":
                return self.send_json({"error": "not found"}, 404)
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(min(n, 10000)))
            night, name, label = req.get("night"), req.get("name"), req.get("label")
            if label not in LABEL_KEYS or not NAME_RE.match(name or "") \
                    or name not in candidates(night):
                return self.send_json({"error": "bad request"}, 400)
            save_label(night, name, label)
            self.send_json({"ok": True})
        except (ValueError, json.JSONDecodeError):
            self.send_json({"error": "bad request"}, 400)


PAGE = r"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>流星候補ラベル付け</title>
<style>
:root{--bg:#111418;--panel:#1b2027;--fg:#e6e9ee;--dim:#8b95a3;--acc:#5aa9ff;--ok:#4cc38a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:8px 16px;background:var(--panel)}
header b{font-size:16px}
select,button{background:#262d36;color:var(--fg);border:1px solid #3a4350;border-radius:6px;padding:4px 8px;font:inherit}
#prog{color:var(--dim)}
main{display:grid;align-items:start;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:12px;padding:12px 16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
.box{background:var(--panel);border-radius:8px;padding:8px}
.box h3{margin:0 0 6px;font-size:12px;color:var(--dim);font-weight:500}
img,video{width:100%;display:block;border-radius:4px;background:#000}
video{max-height:46vh;object-fit:contain}
#title{font-size:18px;font-variant-numeric:tabular-nums}
#labels{display:flex;flex-wrap:wrap;gap:8px;padding:12px 0 8px}
#labels button{padding:8px 14px;font-size:15px}
#labels button.sug{outline:2px dashed var(--acc)}
#labels button.cur{background:var(--ok);color:#06150d;border-color:var(--ok)}
#help{color:var(--dim);font-size:12px}
kbd{background:#262d36;border:1px solid #3a4350;border-radius:4px;padding:0 4px}
</style></head><body>
<header>
  <b>流星候補ラベル付け</b>
  <select id="night"></select>
  <select id="filter">
    <option value="meteor">流星候補(未確認)</option><option value="meteor_all">流星(確認済みも)</option><option value="todo">未確認すべて</option><option value="all">すべて</option>
  </select>
  <span id="title"></span><span id="state"></span>
  <span id="prog"></span>
</header>
<main>
  <div>
    <div class="box"><h3>全体(イベントの比較明合成)</h3><img id="full" alt=""></div>
    <div id="labels"></div>
    <div id="help"><kbd>1</kbd>〜<kbd>5</kbd> ラベルを付けて次へ / <kbd>Enter</kbd> 候補(点線)のとおりにして次へ /
<kbd>←</kbd><kbd>→</kbd> 前後 / <kbd>Space</kbd> 再生・停止 / <kbd>S</kbd> スロー(0.25倍)切り替え</div>
  </div>
  <div>
    <div class="box"><h3>切り出し: 合成|差分(赤=検出した線)</h3><img id="crop" alt=""></div>
    <div class="box" style="margin-top:12px"><h3>切り出し動画 <span id="spd"></span></h3>
      <video id="vid" muted loop playsinline autoplay></video></div>
  </div>
</main>
<script>
const LABELS = __LABELS__;
let items = [], view = [], pos = 0, night = "", slow = false;
const $ = id => document.getElementById(id);
const media = (n, k) => `/media/${night}/${n}/${k}`;

LABELS.forEach(([k, txt], i) => {
  const b = document.createElement("button");
  b.dataset.k = k; b.textContent = `${i + 1} ${txt}`;
  b.onclick = () => setLabel(k);
  $("labels").appendChild(b);
});

async function loadNights() {
  const ns = await (await fetch("/api/nights")).json();
  $("night").innerHTML = ns.map(n => `<option value="${n.night}">${n.night}(${n.done}/${n.total})</option>`).join("");
  let saved = null; try { saved = localStorage.getItem("night"); } catch (e) {}
  if (saved && ns.some(n => n.night === saved)) $("night").value = saved;
  let sf = null; try { sf = localStorage.getItem("filter"); } catch (e) {}
  if (sf && [...$("filter").options].some(o => o.value === sf)) $("filter").value = sf;
  await loadNight();
}
async function loadNight() {
  night = $("night").value;
  try { localStorage.setItem("night", night); } catch (e) {}
  items = await (await fetch(`/api/night/${night}`)).json();
  rebuild(); pos = 0; show();
}
function rebuild() {
  const f = $("filter").value;
  view = f === "meteor" ? items.filter(x => x.by !== "human" && x.label === "meteor")
       : f === "meteor_all" ? items.filter(x => x.label === "meteor")
       : f === "todo" ? items.filter(x => x.by !== "human") : items.slice();
}
function show() {
  const done = items.filter(x => x.by === "human").length;
  $("prog").textContent = `確認済み ${done}/${items.length}`;
  if (!view.length) { $("title").textContent = $("filter").value === "meteor" ? "(未確認の流星候補はありません)" : "(この夜の未確認はありません)"; $("state").textContent = "";
    $("full").removeAttribute("src"); $("crop").removeAttribute("src"); $("vid").removeAttribute("src"); return; }
  pos = Math.max(0, Math.min(pos, view.length - 1));
  const it = view[pos], n = it.name;
  $("title").textContent = `${pos + 1}/${view.length}  ${n.slice(8,10)}:${n.slice(10,12)}:${n.slice(12,14)}`;
  $("state").textContent = it.by === "human" ? "確認済み" : (it.label ? "自動の候補あり" : "");
  $("full").src = media(n, "full.jpg"); $("crop").src = media(n, "crop.jpg");
  const v = $("vid"); v.src = media(n, "crop.mp4"); v.playbackRate = slow ? 0.25 : 1; v.play().catch(() => {});
  $("spd").textContent = slow ? "(0.25倍)" : "";
  document.querySelectorAll("#labels button").forEach(b => {
    b.classList.toggle("cur", it.by === "human" && b.dataset.k === it.label);
    b.classList.toggle("sug", it.by !== "human" && b.dataset.k === it.label);
  });
  // 次の2件を先に作らせておく
  for (const j of [pos + 1, pos + 2]) if (view[j]) fetch(media(view[j].name, "crop.jpg"));
}
async function setLabel(k) {
  const it = view[pos]; if (!it || !k) return;
  const r = await fetch("/api/label", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({night, name: it.name, label: k})});
  if (!r.ok) { alert("保存に失敗しました"); return; }
  it.label = k; it.by = "human";
  if ($("filter").value !== "all") { rebuild(); } else { pos++; }
  show();
}
document.addEventListener("keydown", e => {
  // 欄を選んだ直後は ←→ が欄の切り替えになってしまうので、上下・Enter・Tab 以外はページの操作にする
  if (e.target.tagName === "SELECT") {
    if (["ArrowUp", "ArrowDown", "Enter", "Tab"].includes(e.key)) return;
    e.target.blur();
  }
  const i = parseInt(e.key, 10);
  if (i >= 1 && i <= LABELS.length) setLabel(LABELS[i - 1][0]);
  else if (e.key === "Enter") setLabel(view[pos] && view[pos].label);
  else if (e.key === "ArrowRight") { pos++; show(); }
  else if (e.key === "ArrowLeft") { pos--; show(); }
  else if (e.key === " ") { const v = $("vid"); v.paused ? v.play() : v.pause(); }
  else if (e.key === "s" || e.key === "S") { slow = !slow; $("vid").playbackRate = slow ? 0.25 : 1;
    $("spd").textContent = slow ? "(0.25倍)" : ""; }
  else return;
  e.preventDefault();
});
$("night").onchange = () => { $("night").blur(); loadNight(); };
$("filter").onchange = () => { $("filter").blur(); try { localStorage.setItem("filter", $("filter").value); } catch (e) {}
  rebuild(); pos = 0; show(); };
loadNights();
</script></body></html>
"""


def main():
    global ROOT, MASK
    ap = argparse.ArgumentParser(description="流星候補のラベル付けページ")
    ap.add_argument("--root", default=os.environ.get("METEOR_OUT", "/mnt/meteor"),
                    help="夜ごとのフォルダがある場所 (default: $METEOR_OUT か /mnt/meteor)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--mask", default=str(REPO / "mask_tapo_c325wb.png"))
    args = ap.parse_args()
    ROOT = Path(args.root)
    MASK = args.mask
    try:
        os.nice(10)  # 夜間の検出処理の邪魔をしにくくする
    except OSError:
        pass
    srv = ThreadingHTTPServer((args.bind, args.port), Handler)
    print("# http://{}:{}/  (root={})".format(os.uname().nodename, args.port, ROOT))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
