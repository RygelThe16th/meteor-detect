#!/usr/bin/env python3
"""流星候補のラベル付けページ(Pi で動かし、同じ LAN のブラウザから開く)。

使い方:
    ~/meteor-venv/bin/python tapo/label_server.py [--root /mnt/meteor] [--port 8000]
    → ブラウザで http://<Pi のホスト名>:8000/

- 夜ごとのフォルダ(<root>/YYYYMMDD/)の候補 YYYYMMDDhhmmss.jpg / movie-*.mp4 を1件ずつ表示する
- ラベルは <root>/YYYYMMDD/labels.csv に保存(name,label,by,…)。by=human が人の確認済み、
  by=auto は自動の仮ラベル(画面では「候補」として表示)。
  「要確認」(review)は後で見直すための印(人が付ける。学習や合成画像には使わない)
- 表示用の縮小画像・切り出し画像・H.264 動画は <root>/YYYYMMDD/.label/ にキャッシュする
- 「合成画像」から、流星と仕分けた候補を1枚に重ねた画像(stack_meteors.py)を作って見られる。背景は、星なし・1つの時刻の星空・星の軌跡(日周運動)から選べる。
  <root>/YYYYMMDD/meteors-YYYYMMDD[-auto][-time].jpg に保存する
- 認証はないので、家の LAN の中だけで使うこと。
  書き込むのは labels.csv と .label/ と meteors-*.jpg だけ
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
sys.path.insert(0, str(REPO / "tapo"))
import stack_meteors  # noqa: E402

LABELS = [("meteor", "流星"), ("aircraft", "飛行機"), ("insect", "虫"),
          ("spider", "蜘蛛の糸"), ("other", "その他(雲・月・光など)"),
          ("review", "要確認")]
LABEL_KEYS = {k for k, _ in LABELS}
# 12/1 に作った自動仕分けのラベル名 → 新しいラベル名
OLD_LABELS = {"meteor_likely": "meteor", "meteor_possible": "meteor",
              "insect_other": "insect", "aircraft": "aircraft"}
NIGHT_RE = re.compile(r"^\d{8}$")
NAME_RE = re.compile(r"^\d{14}$")
MEDIA = {"full.jpg": "image/jpeg", "crop.jpg": "image/jpeg", "crop.mp4": "video/mp4"}
STACK_RE = re.compile(r"^meteors-\d{8}(-auto)?(-time)?(-stars|-trails)?\.jpg$")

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

# 2560x1440 の動画は1フレーム 11MB。同時に何件も作ると Pi のメモリが尽きる
# (→ を連打したときに OOM で落ちていた)ので、同時に作るのは2件までにする。
_prepare_sem = threading.Semaphore(2)


def movie_diff(movie):
    """(フレーム数, atomcam.diff_brightest と同じ差分画像) を返す。3フレーム未満なら差分は None。

    フレームを全部メモリに溜めず、1枚ずつ読みながら求める。
    diff_brightest と同じく、最後のフレームは使わない。
    """
    mask = first = None
    cap = cv2.VideoCapture(str(movie))
    n, prev, pending, out = 0, None, None, None
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if first is None:
                first = True
                mask = atomcam.make_mask(f.shape[1], f.shape[0], MASK)
            if mask is not None:
                f = cv2.bitwise_or(f, mask)
            n += 1
            if pending is not None:          # pending は「最後ではない」ことが確定した
                dd = cv2.subtract(prev, pending)
                out = dd if out is None else cv2.max(dd, out)
                prev = pending
            if prev is None:
                prev = f
            else:
                pending = f
    finally:
        cap.release()
    return n, (out if n >= 3 else None)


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
        with _prepare_sem:
            nframes, diff = movie_diff(movie)
        lines = None
        if diff is None:
            diff = np.zeros_like(comp)
        else:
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

        info = dict(nframes=nframes, nlines=0 if lines is None else len(lines),
                    crop=[x0, y0, size], frame=[w, h])
        (cache / "info.json").write_text(json.dumps(info))

        # ブラウザで再生できる H.264 にして、切り出し部分だけを動画にする。
        tmp = cache / "crop.tmp.mp4"
        if nframes:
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


# ---------------------------------------------------------------- 合成画像

_stack_lock = threading.Lock()
_stack_job = {}   # 実行中・直前のジョブ(同時に1つだけ)


def observing():
    """夜間の検出(meteor-tapo.service)が動いているか。"""
    try:
        r = subprocess.run(["systemctl", "--user", "is-active", "meteor-tapo.service"],
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip() == "active"
    except (OSError, subprocess.SubprocessError):
        return False


def stack_files(night):
    d = night_dir(night)
    out = []
    for p in sorted(d.glob("meteors-*.jpg")):
        if STACK_RE.match(p.name):
            st = p.stat()
            out.append(dict(name=p.name, mtime=int(st.st_mtime), size=st.st_size))
    return out


def start_stack(night, include_auto, annotate, background="", trail_cut=None):
    d = night_dir(night)
    with _stack_lock:
        if _stack_job.get("state") == "running":
            return False
        _stack_job.clear()
        _stack_job.update(night=night, state="running", i=0, n=0, msg="準備中",
                          include_auto=include_auto, annotate=annotate, background=background,
                          trail_cut=trail_cut)

    def progress(i, n):
        _stack_job.update(i=i, n=n, msg="{}/{} 件目".format(i, n))

    def run():
        try:
            used, total, dst = stack_meteors.stack(
                d, include_auto, annotate, MASK, progress=progress,
                stars=background == "stars", trails=background == "trails",
                trail_cut=trail_cut or stack_meteors.TRAIL_CUT)
            _stack_job.update(state="done", file=dst.name,
                              msg="{}/{} 件を重ねました".format(used, total))
        except ValueError as e:
            _stack_job.update(state="error", msg=str(e))
        except Exception as e:  # noqa: BLE001
            _stack_job.update(state="error", msg="失敗しました: {}".format(e))

    threading.Thread(target=run, daemon=True).start()
    return True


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

    def send_file(self, path, ctype, cache=True):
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
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-cache")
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
                        done = sum(1 for n in names if labels.get(n, {}).get("by") == "human"
                                   and labels[n].get("label") != "review")
                        out.append(dict(night=d.name, total=len(names), done=done))
                self.send_json(out)
            elif len(parts) == 3 and parts[:2] == ["api", "night"]:
                labels = load_labels(parts[2])
                self.send_json([dict(name=n, label=labels.get(n, {}).get("label", ""),
                                     by=labels.get(n, {}).get("by", ""))
                                for n in candidates(parts[2])])
            elif len(parts) == 3 and parts[:2] == ["api", "stack"]:
                files = stack_files(parts[2])
                job = dict(_stack_job) if _stack_job.get("night") == parts[2] else {}
                self.send_json(dict(files=files, job=job, observing=observing(),
                                    busy=_stack_job.get("state") == "running"))
            elif len(parts) == 3 and parts[0] == "stack" and STACK_RE.match(parts[2]):
                path = night_dir(parts[1]) / parts[2]
                if not path.exists():
                    raise ValueError("no such file")
                self.send_file(path, "image/jpeg", cache=False)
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
            if self.path not in ("/api/label", "/api/stack"):
                return self.send_json({"error": "not found"}, 404)
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(min(n, 10000)))
            if self.path == "/api/stack":
                night_dir(req.get("night"))
                cut = req.get("trail_cut")
                cut = min(250.0, max(0.0, float(cut))) if isinstance(cut, (int, float)) else None
                ok = start_stack(req.get("night"), bool(req.get("include_auto")),
                                 bool(req.get("annotate")), str(req.get("background") or ""), cut)
                return self.send_json({"ok": ok} if ok else {"error": "busy"}, 200 if ok else 409)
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
#jump{width:7em}
select,button,input{background:#262d36;color:var(--fg);border:1px solid #3a4350;border-radius:6px;padding:4px 8px;font:inherit}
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
#stackbtn{margin-left:auto}
dialog{background:var(--panel);color:var(--fg);border:1px solid #3a4350;border-radius:10px;
  width:min(1100px,calc(100vw - 32px));max-height:calc(100vh - 32px);padding:16px}
dialog::backdrop{background:rgba(0,0,0,.6)}
dialog h2{margin:0 0 8px;font-size:16px}
.row{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:8px 0}
#stmsg{color:var(--dim)} #stmsg.warn{color:#ffb454} #stmsg.err{color:#ff6b6b}
#stfiles a{color:var(--acc);margin-right:16px}
#stimg{margin-top:8px}
</style></head><body>
<header>
  <b>流星候補ラベル付け</b>
  <select id="night"></select>
  <select id="filter">
    <option value="meteor">流星候補(未確認)</option><option value="meteor_all">流星(確認済みも)</option><option value="review">要確認</option><option value="todo">未確認すべて</option><option value="all">すべて</option>
  </select>
  <input id="jump" placeholder="番号 / 02:54" title="番号(例 455)か時刻(例 02:54)を入れて Enter。G キーでここへ">
  <span id="title"></span><span id="state"></span>
  <span id="prog"></span>
  <button id="stackbtn">合成画像</button>
</header>
<dialog id="stackdlg">
  <h2>流星の合成画像 <span id="stnight"></span></h2>
  <div class="row">
    <label><input type="checkbox" id="stauto"> 未確認の流星候補(自動の仕分け)も入れる</label>
    <label><input type="checkbox" id="sttime"> 各流星の横に時刻を入れる</label>
    <label>背景 <select id="stbg"><option value="">いつもの(星なし)</option>
      <option value="stars">星空(星が一番よく写った時刻)</option>
      <option value="trails">星の軌跡(日周運動、一晩分)</option></select></label>
    <label id="stcutl" hidden>星の数 <select id="stcut"><option value="150">多め</option>
      <option value="175">ふつう</option><option value="190" selected>少なめ</option>
      <option value="205">明るい星だけ</option></select></label>
    <button id="stgo">作成</button>
    <button id="stclose">閉じる</button>
  </div>
  <div id="stmsg"></div>
  <div id="stfiles" class="row"></div>
  <a id="stlink" target="_blank"><img id="stimg" alt=""></a>
</dialog>
<main>
  <div>
    <div class="box"><h3>全体(イベントの比較明合成)</h3><img id="full" alt=""></div>
    <div id="labels"></div>
    <div id="help"><kbd>1</kbd>〜<kbd>6</kbd> ラベルを付けて次へ(<kbd>6</kbd> 要確認 = 後で見直す) / <kbd>Enter</kbd> 候補(点線)のとおりにして次へ /
<kbd>←</kbd><kbd>→</kbd> 前後 / <kbd>G</kbd> 番号・時刻へ飛ぶ / <kbd>Space</kbd> 再生・停止 / <kbd>S</kbd> スロー(0.25倍)切り替え</div>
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
       : f === "review" ? items.filter(x => x.label === "review")
       : f === "todo" ? items.filter(x => x.by !== "human") : items.slice();
}
function show() {
  const done = items.filter(x => x.by === "human" && x.label !== "review").length;
  const nrev = items.filter(x => x.label === "review").length;
  $("prog").textContent = `確認済み ${done}/${items.length}` + (nrev ? `(要確認 ${nrev})` : "");
  const empty = {meteor: "(未確認の流星候補はありません)", meteor_all: "(流星はありません)",
                 review: "(要確認はありません)", all: "(候補はありません)"};
  if (!view.length) { $("title").textContent = empty[$("filter").value] || "(この夜の未確認はありません)"; $("state").textContent = "";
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
// 番号(1始まり)か時刻(hh:mm[:ss])で飛ぶ。時刻はその時刻以前で一番近い候補へ
// (夜をまたぐので、正午より前の時刻は翌日として比べる)
function jumpTo(q) {
  q = q.trim(); if (!q || !view.length) return false;
  let m = q.match(/^(\d{1,2}):(\d{2})(?::(\d{2}))?$/);
  if (m) {
    const key = t => (t < "120000" ? "2" : "1") + t;
    const want = key(m[1].padStart(2, "0") + m[2] + (m[3] || "00"));
    let j = 0;
    view.forEach((x, i) => { if (key(x.name.slice(8, 14)) <= want) j = i; });
    pos = j; show(); return true;
  }
  if (/^\d+$/.test(q)) { pos = parseInt(q, 10) - 1; show(); return true; }
  return false;
}
$("jump").addEventListener("keydown", e => {
  e.stopPropagation();
  if (e.key === "Enter") {
    if (jumpTo(e.target.value)) { e.target.value = ""; e.target.blur(); }
    else e.target.select();
  } else if (e.key === "Escape") { e.target.value = ""; e.target.blur(); }
});
document.addEventListener("keydown", e => {
  if ($("stackdlg").open) return;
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
  else if (e.key === "g" || e.key === "G") { $("jump").focus(); }
  else if (e.key === " ") { const v = $("vid"); v.paused ? v.play() : v.pause(); }
  else if (e.key === "s" || e.key === "S") { slow = !slow; $("vid").playbackRate = slow ? 0.25 : 1;
    $("spd").textContent = slow ? "(0.25倍)" : ""; }
  else return;
  e.preventDefault();
});
// ---- 合成画像
let stTimer = null, stShown = "";
async function stRefresh() {
  const r = await (await fetch(`/api/stack/${night}`)).json();
  const j = r.job || {}, msg = $("stmsg");
  msg.className = "";
  if (j.state === "running") { msg.textContent = `作成中… ${j.msg}`; }
  else if (j.state === "error") { msg.textContent = j.msg; msg.className = "err"; }
  else if (j.state === "done") { msg.textContent = j.msg; }
  else if (r.busy) { msg.textContent = "別の夜の合成画像を作成中です"; }
  else if (r.observing) { msg.textContent = "観測中です。作成すると検出が遅れることがあります(数分かかります)"; msg.className = "warn"; }
  else { msg.textContent = r.files.length ? "" : "まだ作っていません"; }
  $("stgo").disabled = r.busy;
  $("stfiles").innerHTML = r.files.map(f => {
    const t = new Date(f.mtime * 1000).toLocaleString("ja-JP", {month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit"});
    const kind = (f.name.includes("-auto") ? "未確認も含む" : "確認済みのみ") + (f.name.includes("-time") ? "・時刻あり" : "") + (f.name.includes("-stars") ? "・星空" : "") + (f.name.includes("-trails") ? "・星の軌跡" : "");
    return `<a href="/stack/${night}/${f.name}?t=${f.mtime}" data-n="${f.name}" data-t="${f.mtime}">${kind}(${t})</a>`;
  }).join("");
  $("stfiles").querySelectorAll("a").forEach(a => a.onclick = e => { e.preventDefault(); stShow(a.dataset.n, a.dataset.t); });
  const want = j.state === "done" && j.file ? j.file : (stShown || (r.files[0] && r.files[0].name));
  const f = r.files.find(x => x.name === want);
  if (f) stShow(f.name, f.mtime); else { $("stimg").removeAttribute("src"); $("stlink").removeAttribute("href"); }
  clearTimeout(stTimer);
  if ($("stackdlg").open && r.busy) stTimer = setTimeout(stRefresh, 2000);
}
function stShow(name, t) {
  const url = `/stack/${night}/${name}?t=${t}`;
  stShown = name;
  if ($("stimg").getAttribute("src") !== url) { $("stimg").src = url; $("stlink").href = url; }
}
$("stackbtn").onclick = () => { $("stnight").textContent = night; stShown = ""; $("stackdlg").showModal(); stRefresh(); };
$("stclose").onclick = () => $("stackdlg").close();
$("stbg").onchange = () => { $("stcutl").hidden = $("stbg").value !== "trails"; };
$("stackdlg").addEventListener("close", () => clearTimeout(stTimer));
$("stgo").onclick = async () => {
  const r = await fetch("/api/stack", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({night, include_auto: $("stauto").checked, annotate: $("sttime").checked, background: $("stbg").value,
      trail_cut: Number($("stcut").value)})});
  if (!r.ok) { $("stmsg").textContent = "作成中のものがあります"; return; }
  stShown = ""; stRefresh();
};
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
