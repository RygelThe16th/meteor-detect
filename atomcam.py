#!/usr/bin/env python

from pathlib import Path
import collections
import sys
import os
from datetime import datetime, timedelta, timezone
import time
import argparse
import numpy as np
import cv2
from imutils.video import FileVideoStream

import warnings
try:
    # telnetlib は Python 3.13 で削除。時計確認(-c)専用なので任意にする。
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import telnetlib
except ImportError:
    telnetlib = None

try:
    import apafy as pafy
except ImportError:
    try:
        import pafy
    except ImportError:
        pafy = None

# マルチスレッド関係
import threading
import queue

import traceback

# 行毎に標準出力のバッファをflushする。
sys.stdout.reconfigure(line_buffering=True)

# 自分の環境のATOM CamのIPに修正してください。
ATOM_CAM_IP = os.environ.get("ATOM_CAM_IP", "192.168.2.110")
ATOM_CAM_RTSP = "rtsp://{}:8554/unicast".format(ATOM_CAM_IP)

# atomcam_toolsでのデフォルトのユーザアカウントなので、自分の環境に合わせて変更してください。
ATOM_CAM_USER = "root"
ATOM_CAM_PASS = "atomcam2"

# YouTube ライブ配信ソース (変更になった場合は要修正)
YouTube = {
    "SDRS6JQulmI": "Kiso",
    "_8rp1p_tWlc": "Subaru",
    "ylSiGa_U1UE": "Fukushima",
    "any_youtube": "YouTube"
}


class AtomTelnet():
    '''
    ATOM Camにtelnet接続し、コマンドを実行するクラス
    '''

    def __init__(self, ip_address=ATOM_CAM_IP):
        """AtomTelnetのコンストラクタ

        Args:
          ip_address: Telnet接続先のIPアドレス
        """
        if telnetlib is None:
            raise RuntimeError("telnetlib が使えません(Python 3.13 以降)。-c は使用不可です。")
        self.tn = telnetlib.Telnet(ip_address)
        self.tn.read_until(b"login: ")
        self.tn.write(ATOM_CAM_USER.encode('ascii') + b"\n")
        self.tn.read_until(b"Password: ")
        self.tn.write(ATOM_CAM_PASS.encode('ascii') + b"\n")

        self.tn.read_until(b"# ")

    def exec(self, command):
        """Telnet経由でコマンドを実行する。

        Args:
          command : 実行するコマンド(ex. "ls")

        Returns:
          コマンド実行結果文字列。1行のみ。
        """
        self.tn.write(command.encode('utf-8') + b'\n')
        ret = self.tn.read_until(b"# ").decode('utf-8').split("\r\n")[1]
        return ret

    def exit(self):
        self.tn.write("exit".encode('utf-8') + b"\n")

    def __del__(self):
        self.exit()


def check_clock():
    """ATOM Camのクロックとホスト側のクロックの比較。
    """
    tn = AtomTelnet()
    atom_date = tn.exec('date')
    '''
    utc_now = datetime.now(timezone.utc)
    atom_now = datetime.strptime(atom_date, "%a %b %d %H:%M:%S %Z %Y")
    atom_now = atom_now.replace(tzinfo=timezone.utc)
    '''
    jst_now = datetime.now()
    atom_now = datetime.strptime(atom_date, "%a %b %d %H:%M:%S %Z %Y")

    dt = atom_now - jst_now
    if dt.days < 0:
        delta = -(86400.0 - (dt.seconds + dt.microseconds/1e6))
    else:
        delta = dt.seconds + dt.microseconds/1e6

    print("# ATOM Cam =", atom_now)
    print("# HOST PC  =", jst_now)
    print("# ATOM Cam - Host PC = {:.3f} sec".format(delta))


def set_clock():
    """ATOM Camのクロックとホスト側のクロックに合わせる。
    """
    tn = AtomTelnet()
    # utc_now = datetime.now(timezone.utc)
    jst_now = datetime.now()
    set_command = 'date -s "{}"'.format(jst_now.strftime("%Y-%m-%d %H:%M:%S"))
    print(set_command)
    tn.exec(set_command)


def composite(list_images):
    """画像リストの合成(単純スタッキング)

    Args:
      list_images: 画像データのリスト

    Returns:
      合成された画像
    """
    equal_fraction = 1.0 / (len(list_images))

    output = np.zeros_like(list_images[0])

    for img in list_images:
        output = output + img * equal_fraction

    output = output.astype(np.uint8)

    return output


def median(list_images, opencl=False):
    img_list = []
    if opencl:
        for img in list_images:
            img_list.append(cv2.UMat.get(img))
    else:
        for img in list_images:
            img_list.append(img)

    return np.median(img_list, axis=0).astype(np.uint8)


def average(list_images, opencl=False):
    img_list = []
    if opencl:
        for img in list_images:
            img_list.append(cv2.UMat.get(img))
    else:
        for img in list_images:
            img_list.append(img)

    return np.average(img_list, axis=0).astype(np.uint8)


def brightest(img_list):
    """比較明合成処理
    Args:
      img_list: 画像データのリスト

    Returns:
      比較明合成された画像
    """
    output = img_list[0]

    for img in img_list[1:]:
        output = cv2.max(img, output)

    return output


def make_mask(width, height, mask_file=None, source="ATOMCam", opencl=False):
    """フレームと同じ形(height, width, 3)・uint8 のマスク画像を作る。

    Args:
      width, height: フレームのサイズ
      mask_file: マスク画像ファイル(白=マスクする領域)。サイズが違えばリサイズする。
      source: 入力ソース名(マスクファイル指定なしの場合の既定マスク選択に使う)
      opencl: True なら UMat で返す

    Returns:
      マスク画像。マスク不要の場合は None
    """
    if mask_file:
        mask = cv2.imread(mask_file, cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError("mask image not found: {}".format(mask_file))
        if mask.ndim == 2:
            mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        elif mask.shape[2] == 4:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGRA2BGR)
        if mask.shape[:2] != (height, width):
            print("# mask {}x{} -> resized to {}x{}".format(
                mask.shape[1], mask.shape[0], width, height))
            mask = cv2.resize(mask, (width, height),
                              interpolation=cv2.INTER_NEAREST)
    elif source == "YouTube":
        return None
    else:
        # 1920x1080 基準の時刻表示領域を、実際のフレームサイズに合わせて拡縮する。
        if source == "Subaru":
            rect = (1660, 980, 1920, 1080)
        else:
            rect = (1390, 1010, 1920, 1080)  # ATOM Cam
        sx, sy = width / 1920, height / 1080
        mask = np.zeros((height, width, 3), np.uint8)
        cv2.rectangle(mask,
                      (int(rect[0] * sx), int(rect[1] * sy)),
                      (int(rect[2] * sx), int(rect[3] * sy)),
                      (255, 255, 255), -1)

    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    return cv2.UMat(mask) if opencl else mask


def scaled_min_length(min_length, width):
    """--min_length 未指定なら、1920幅で30ピクセルを基準に解像度に合わせる。"""
    if min_length is None:
        return max(1, round(30 * width / 1920))
    return min_length


def diff(img_list, mask):
    """画像リストから差分画像のリストを作成する。

    Args:
      img_list: 画像データのリスト
      mask: マスク画像(2値画像)

    Returns:
      差分画像のリスト
    """
    diff_list = []
    for img1, img2 in zip(img_list[:-2], img_list[1:]):
        if mask is not None:
            img1 = cv2.bitwise_or(img1, mask)
            img2 = cv2.bitwise_or(img2, mask)
        diff_list.append(cv2.subtract(img1, img2))

    return diff_list


def diff_brightest(img_list, mask):
    """brightest(diff(img_list, mask)) と同じ結果を、差分画像を溜めずに求める。

    差分のリストを作らずに逐次 max を取るので、メモリが大幅に少なくて済む
    (2560x1440 で約200MB/秒 の節約)。マスク処理も各フレーム1回に減らす。
    """
    def masked(img):
        return cv2.bitwise_or(img, mask) if mask is not None else img

    output = None
    prev = masked(img_list[0])
    # diff() と同じく、最後のペアは使わない(zip(img_list[:-2], img_list[1:]))。
    for img in img_list[1:-1]:
        cur = masked(img)
        d = cv2.subtract(prev, cur)
        output = d if output is None else cv2.max(d, output)
        prev = cur
    return output


def detect(img, min_length):
    """画像上の線状のパターンを流星として検出する。
    Args:
      img: 検出対象となる画像
      min_length: HoughLinesPで検出する最短長(ピクセル)
    Returns:
      検出結果
    """
    blur_size = (5, 5)
    blur = cv2.GaussianBlur(img, blur_size, 0)
    canny = cv2.Canny(blur, 100, 200, 3)

    # The Hough-transform algo:
    lines = cv2.HoughLinesP(canny, 1, np.pi/180, 25,
                            minLineLength=min_length, maxLineGap=5)
    # OpenCV 5 では未検出時に None ではなく空配列が返るので None にそろえる。
    if lines is None or len(lines) == 0:
        return None
    return lines


class FileWriter:
    """ファイル(mp4・jpg)の書き出しを別スレッドで行う。

    2560x1440 の mp4 は1フレーム約 44ms かかり(1秒分で約 0.9 秒)、検出と同じ
    スレッドで書くとその間フレームを処理できず、待ち行列があふれていた。
    仕事は登録順に1本のスレッドで実行する。待ち行列が max_jobs 件たまったら
    登録側が待つ(メモリを使い切らないため。mp4 の1秒分が1件で約 220MB)。
    """

    def __init__(self, max_jobs=15):
        self.jobs = queue.Queue(maxsize=max_jobs)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                job()
            except Exception:
                print(traceback.format_exc())

    def submit(self, func, *args):
        self.jobs.put(lambda: func(*args))

    def pending(self):
        return self.jobs.qsize()

    def close(self, timeout=120):
        """たまっている仕事を書き終えてからスレッドを止める。"""
        self.jobs.put(None)
        self.thread.join(timeout=timeout)


def mean_frames(frames):
    """フレームを2枚ずつ平均していき、平均画像を返す(2のべき乗枚で使う。
    np.mean より大幅に速い: 2560x1440 の8枚で約40ms)。"""
    imgs = list(frames)
    while len(imgs) > 1:
        imgs = [cv2.addWeighted(imgs[i], 0.5, imgs[i + 1], 0.5, 0)
                for i in range(0, len(imgs) - 1, 2)]
    return imgs[0]


def _write_frames(video, frames):
    for img in frames:
        video.write(img)


class AtomCam:
    def __init__(self, video_url=ATOM_CAM_RTSP, output=None, end_time="0600",
                 clock=False, mask=None, minLineLength=30, opencl=False,
                 queue_size=200, event_gap=0, event_movie_max=10,
                 pre_seconds=0, event_max=0, trail_every=0, trail_minutes=10):
        self._running = False
        # 連続検出を1イベントにまとめる設定(event_gap=0 なら従来どおり毎秒別ファイル)。
        self.event_gap = event_gap
        self.event_movie_max = event_movie_max
        # 1イベントの長さの上限(秒、0なら無制限)。雨の夜のレンズの水滴などで
        # 検出が何時間も続くと、その間の流星が同じイベントに埋もれるので区切る。
        self.event_max = event_max
        # 星の軌跡(日周運動)用: trail_every 秒ごとに数フレームの平均を比較明で重ね、
        # trail_minutes 分ごとに trail-YYYYMMDDhhmm.jpg(その区間の開始時刻)に書く。0 なら作らない。
        self.trail_every = trail_every
        self.trail_minutes = max(1, trail_minutes)
        self.trail_img = None
        self.trail_start = None
        self.trail_last = None
        self.event = None
        # イベント開始時に動画の先頭へ入れる直前の秒(バッチ)。
        # 2560x1440 では1秒あたり約220MB のメモリを使う。
        self.pre_batches = collections.deque(maxlen=max(pre_seconds, 0))
        # video device url or movie file path
        self.capture = None
        self.source = None
        self.opencl = opencl

        # 入力ソースの判定
        if "youtube" in video_url:
            # YouTube(マウナケア、木曽、福島、etc)
            self.source = "YouTube"
            for source in YouTube.keys():
                if source in video_url:
                    self.source = YouTube[source]
        else:
            self.source = "ATOMCam"

        self.url = video_url

        self.connect()
        # opencv-python 4.6.0.66 のバグで大きな値(9000)が返ることがあるので対策。
        self.FPS = min(int(self.capture.get(cv2.CAP_PROP_FPS)), 60)
        self.HEIGHT = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.WIDTH = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))

        # 出力先ディレクトリ
        if output:
            output_dir = Path(output)
            output_dir.mkdir(exist_ok=True)
        else:
            output_dir = Path('.')
        self.output_dir = output_dir

        # MP4ファイル再生の場合を区別する。
        self.mp4 = Path(video_url).suffix == '.mp4'

        # 終了時刻を設定する。
        now = datetime.now()
        t = datetime.strptime(end_time, "%H%M")
        self.end_time = datetime(
            now.year, now.month, now.day, t.hour, t.minute)
        if now > self.end_time:
            self.end_time = self.end_time + timedelta(hours=24)

        print("# scheduled end_time = ", self.end_time)
        self.now = now

        if self.source == "ATOMCam" and clock:
            # 内蔵時計のチェック
            check_clock()

        # マスク(フレームサイズに合わせて作成・リサイズ)
        self.mask = make_mask(self.WIDTH, self.HEIGHT, mask,
                              self.source, self.opencl)

        self.min_length = scaled_min_length(minLineLength, self.WIDTH)
        print("# frame {}x{} @ {}fps, min_length={}".format(
            self.WIDTH, self.HEIGHT, self.FPS, self.min_length))
        # フレームの待ち行列。2560x1440 では1枚約11MB(200枚で約2.2GB)。
        self.image_queue = queue.Queue(maxsize=queue_size)
        # イベントの mp4・jpg を書き出すスレッド。
        self.writer = FileWriter()

    def __del__(self):
        now = datetime.now()
        obs_time = "{:04}/{:02}/{:02} {:02}:{:02}:{:02}".format(
            now.year, now.month, now.day, now.hour, now.minute, now.second
        )
        print("# {} stop".format(obs_time))

        if self.capture:
            self.capture.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            # opencv-python-headless では GUI 関数が使えない。
            pass

    def connect(self):
        if self.capture:
            self.capture.release()

        if self.source in YouTube.values():
            # YouTubeからのストリーミング入力
            video = pafy.new(self.url)
            best = video.getbest(preftype="mp4")
            url = best.url
        else:
            url = self.url

        self.capture = cv2.VideoCapture(url)

    def stop(self):
        # thread を止める
        self._running = False

    def queue_streaming(self):
        """RTSP読み込みをthreadで行い、queueにデータを流し込む。
        """
        print("# threading version started.")
        frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        while self._running:
            try:
                ret, frame = self.capture.read()
                if ret:
                    if self.opencl:
                        frame = cv2.UMat(frame)
                    now = datetime.now()
                    self._put((now, frame))
                    if self.mp4:
                        current_pos = int(self.capture.get(
                            cv2.CAP_PROP_POS_FRAMES))
                        if current_pos >= frame_count:
                            break
                elif self.mp4:
                    # 動画ファイルの終端
                    break
                else:
                    # ストリームが切れた場合は再接続する。
                    print("# {} stream lost, reconnecting...".format(
                        datetime.now().strftime("%Y/%m/%d %H:%M:%S")))
                    time.sleep(5)
                    self.connect()
                    continue
            except Exception as e:
                print(type(e), file=sys.stderr)
                print(e, file=sys.stderr)
                time.sleep(1)
                continue
        # 終端を知らせる。
        self._put((None, None))

    def _put(self, item):
        """消費側が止まっていてもブロックし続けないように put する。"""
        while self._running or item[0] is None:
            try:
                self.image_queue.put(item, timeout=1)
                return
            except queue.Full:
                if item[0] is None:
                    return

    def dequeue_streaming(self, exposure=1, no_window=False):
        """queueからデータを読み出し流星検知、描画を行う。
        """
        num_frames = int(self.FPS * exposure)
        last_warn = None
        # 前のバッチを時刻で打ち切ったときのフレーム(捨てずに次のバッチの先頭にする)
        carry = None
        # 動画ファイルは読み込み時刻が実時間と無関係なので、フレーム番号から時刻を作る。
        mp4_start = datetime.now()
        mp4_frames = 0

        while True:
            # 処理が追いつかずキューが溜まっている場合は警告する(1分に1回まで)。
            qsize = self.image_queue.qsize()
            if not self.mp4 and qsize > self.image_queue.maxsize // 2:
                now = datetime.now()
                if last_warn is None or (now - last_warn).seconds >= 60:
                    print("# warning: processing is falling behind (queue={}, writer={})".format(
                        qsize, self.writer.pending()))
                    last_warn = now

            img_list = []
            for n in range(num_frames):
                if carry is not None:
                    (t, frame), carry = carry, None
                else:
                    (t, frame) = self.image_queue.get()
                if t is None:
                    # 入力側の終了(動画ファイルの終端など)
                    if len(img_list) > 2:
                        self.composite_img = brightest(img_list)
                        self.detect_meteor(img_list, t0)
                    self.close_event()
                    self._running = False
                    return
                if self.mp4:
                    t = mp4_start + timedelta(seconds=mp4_frames / self.FPS)
                    mp4_frames += 1

                if not no_window:
                    key = chr(cv2.waitKey(1) & 0xFF)
                    if key == 'q':
                        self._running = False
                        return

                # exposure time を超えたら終了
                if len(img_list) == 0:
                    t0 = t
                    img_list.append(frame)
                else:
                    dt = t - t0
                    # 動画ファイルは読み込み時刻が実時間と無関係なので、フレーム数だけで区切る
                    # (処理が遅いと時刻で区切られ、バッチが細切れになる)。
                    if self.mp4 or dt.seconds < exposure:
                        img_list.append(frame)
                    else:
                        # このフレームは次のバッチの先頭にする。
                        carry = (t, frame)
                        break

            if len(img_list) > 2:
                self.composite_img = brightest(img_list)
                if not no_window:
                    cv2.imshow('{}'.format(self.source), self.composite_img)
                self.detect_meteor(img_list, t0)
                self.trail_update(img_list, t0)

            # ストリーミングの場合、終了時刻を過ぎたなら終了。
            now = datetime.now()
            if not self.mp4 and now > self.end_time:
                self.close_event()
                print("# end of observation at ", now)
                self._running = False
                return

    def trail_update(self, img_list, t0):
        """星の軌跡用の比較明合成に、このバッチの平均(8フレーム)を重ねる。"""
        if self.trail_every <= 0 or self.opencl or len(img_list) < 8:
            return
        if self.trail_last is not None and \
                (t0 - self.trail_last).total_seconds() < self.trail_every:
            return
        # 区間の切れ目(trail_minutes 分ごと)を越えたら書き出して新しく始める
        seg = t0.replace(minute=t0.minute - t0.minute % self.trail_minutes
                         if self.trail_minutes < 60 else 0, second=0, microsecond=0)
        if self.trail_start is not None and seg != self.trail_start:
            self.trail_flush()
        self.trail_last = t0
        step = max(1, len(img_list) // 8)
        m = mean_frames(img_list[::step][:8])
        if self.trail_img is None:
            self.trail_img, self.trail_start = m, seg
        else:
            cv2.max(self.trail_img, m, self.trail_img)

    def trail_flush(self):
        """書きかけの星の軌跡の区間を jpg に書き出す。"""
        if self.trail_img is None:
            return
        path = str(Path(self.output_dir,
                        "trail-" + self.trail_start.strftime("%Y%m%d%H%M") + ".jpg"))
        self.writer.submit(cv2.imwrite, path, self.trail_img,
                           [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.trail_img = self.trail_start = None

    def close_event(self):
        """進行中のイベントを閉じ、イベント全体の比較明合成画像を書き出す。"""
        ev = self.event
        if ev is None:
            return
        self.event = None
        if ev["video"] is not None:
            self.writer.submit(ev["video"].release)
        self.writer.submit(cv2.imwrite,
                           str(Path(self.output_dir, ev["name"] + ".jpg")),
                           ev["composite"])
        duration = (ev["last"] - ev["start"]).total_seconds() + 1
        print("# event {}: {} detections in {:.0f}s".format(
            ev["name"], ev["count"], duration))

    def handle_detection(self, img_list, t0, detected):
        """検出結果をイベントにまとめて保存する(event_gap > 0 のとき)。

        最後の検出から event_gap 秒以内の検出は同じイベントとし、
        jpg はイベント全体の比較明合成1枚、mp4 は検出した秒だけを
        event_movie_max 秒まで1本につなげる。
        イベントが event_max 秒(>0 のとき)に達したら閉じ、次の検出から
        新しいイベントにする。
        """
        ev = self.event
        if ev is not None and (
                (t0 - ev["last"]).total_seconds() > self.event_gap or
                (self.event_max > 0 and
                 (t0 - ev["start"]).total_seconds() >= self.event_max)):
            self.close_event()
            ev = None
        if not detected:
            # 検出がなかった秒は、次のイベントの「直前の映像」として取っておく。
            self.pre_batches.append((img_list, self.composite_img))
            return

        if ev is None:
            name = t0.strftime("%Y%m%d%H%M%S")
            print('{} A possible meteor was detected.'.format(
                t0.strftime("%Y/%m/%d %H:%M:%S")))
            size = (self.WIDTH, self.HEIGHT)
            fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
            video = cv2.VideoWriter(
                str(Path(self.output_dir, "movie-" + name + ".mp4")),
                fourcc, self.FPS, size)
            ev = self.event = dict(name=name, start=t0, last=t0, count=0,
                                   composite=self.composite_img, video=video,
                                   movie_secs=0)
            # 直前の秒(流星の出現の瞬間が入っていることがある)を先頭に入れる。
            # jpg の合成にも含める。
            for pre_list, pre_comp in self.pre_batches:
                self.writer.submit(_write_frames, video, pre_list)
                ev["composite"] = cv2.max(ev["composite"], pre_comp)
            self.pre_batches.clear()
        else:
            ev["composite"] = cv2.max(ev["composite"], self.composite_img)
            ev["last"] = t0

        ev["count"] += 1
        if ev["movie_secs"] < self.event_movie_max:
            self.writer.submit(_write_frames, ev["video"], img_list)
            ev["movie_secs"] += 1

    def detect_meteor(self, img_list, t0=None):
        """img_listで与えられた画像のリストから流星(移動天体)を検出する。

        t0: バッチ先頭フレームの時刻(ファイル名に使う)。処理が遅れても
            実際に写った時刻になるよう、処理時の時刻ではなくこちらを使う。
        """
        now = t0 if t0 is not None else datetime.now()
        obs_time = "{:04}/{:02}/{:02} {:02}:{:02}:{:02}".format(
            now.year, now.month, now.day, now.hour, now.minute, now.second)

        if len(img_list) > 2:
            # 差分間で比較明合成を取るために最低3フレームが必要。
            try:
                diff_img = diff_brightest(img_list, self.mask)
                # if True:
                if now.hour != self.now.hour:
                    # 毎時空の様子を記録する。
                    filename = "sky-{:04}{:02}{:02}{:02}{:02}{:02}".format(
                        now.year, now.month, now.day, now.hour, now.minute, now.second)
                    path_name = str(Path(self.output_dir, filename + ".jpg"))
                    mean_img = average(img_list, self.opencl)
                    # cv2.imwrite(path_name, self.composite_img)
                    cv2.imwrite(path_name, mean_img)
                    self.now = now

                detected = detect(diff_img, self.min_length)
                if self.event_gap > 0:
                    self.handle_detection(img_list, now, detected is not None)
                elif detected is not None:
                    '''
                    for meteor_candidate in detected:
                        print('{} {} A possible meteor was detected.'.format(obs_time, meteor_candidate))
                    '''
                    print('{} A possible meteor was detected.'.format(obs_time))
                    filename = "{:04}{:02}{:02}{:02}{:02}{:02}".format(
                        now.year, now.month, now.day, now.hour, now.minute, now.second)
                    path_name = str(Path(self.output_dir, filename + ".jpg"))
                    cv2.imwrite(path_name, self.composite_img)

                    # 検出した動画を保存する。
                    movie_file = str(
                        Path(self.output_dir, "movie-" + filename + ".mp4"))
                    self.save_movie(img_list, movie_file)
            except Exception as e:
                print(traceback.format_exc())
                # print(e, file=sys.stderr)

    def save_movie(self, img_list, pathname):
        """
        画像リストから動画を作成する。

        Args:
          imt_list: 画像のリスト
          pathname: 出力ファイル名
        """
        size = (self.WIDTH, self.HEIGHT)
        fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')

        video = cv2.VideoWriter(pathname, fourcc, self.FPS, size)
        for img in img_list:
            video.write(img)

        video.release()


class DetectMeteor():
    """
    ATOMCam 動画ファイル(MP4)からの流星の検出
    親クラスから継承したものにしたい。
    """

    def __init__(self, file_path, mask=None, minLineLength=30, opencl=False):
        # video device url or movie file path
        self.capture = FileVideoStream(file_path).start()
        self.HEIGHT = int(self.capture.stream.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.WIDTH = int(self.capture.stream.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.FPS = self.capture.stream.get(cv2.CAP_PROP_FPS)
        self.source = None
        self.opencl = opencl
        if self.FPS < 1.0:
            # 正しく入っていない場合があるので、その場合は15固定にする(ATOM Cam限定)。
            self.FPS = 15

        # file_pathから日付、時刻を取得する。
        # date_element = file_path.split('/')
        date_element = file_path.split(os.sep)
        self.date_dir = date_element[-3]
        self.date = datetime.strptime(self.date_dir, "%Y%m%d")

        self.hour = date_element[-2]
        self.minute = date_element[-1].split('.')[0]
        self.obs_time = "{}/{:02}/{:02} {}:{}".format(
            self.date.year, self.date.month, self.date.day, self.hour, self.minute)

        self.mask = make_mask(self.WIDTH, self.HEIGHT, mask, "ATOMCam", opencl)
        self.min_length = scaled_min_length(minLineLength, self.WIDTH)

    def save_movie(self, img_list, pathname):
        """
        画像リストから動画を作成する。

        Args:
          imt_list: 画像のリスト
          pathname: 出力ファイル名
        """
        size = (self.WIDTH, self.HEIGHT)
        fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')

        video = cv2.VideoWriter(pathname, fourcc, self.FPS, size)
        for img in img_list:
            video.write(img)

        video.release()

    def meteor(self, exposure=1, output=None):
        """流星の検出
        """
        if output:
            output_dir = Path(output)
            output_dir.mkdir(exist_ok=True)
        else:
            output_dir = Path('.')

        num_frames = int(self.FPS * exposure)
        composite_img = None

        count = 0
        while self.capture.more():
            img_list = []
            for n in range(num_frames):
                try:
                    if self.capture.more():
                        frame = self.capture.read()
                        if self.opencl:
                            frame = cv2.UMat(frame)
                    else:
                        continue
                except Exception as e:
                    print(e, file=sys.stderr)
                    continue

                img_list.append(frame)

            # 画像のコンポジット
            number = len(img_list)
            count += 1

            # print(number, num_frames)
            if number > 2:
                try:
                    diff_img = diff_brightest(img_list, self.mask)
                    if detect(diff_img, self.min_length) is not None:
                        obs_time = "{}:{}".format(
                            self.obs_time, str(count*exposure).zfill(2))
                        print('{}  A possible meteor was detected.'.format(obs_time))
                        filename = self.date_dir + self.hour + \
                            self.minute + str(count*exposure).zfill(2)
                        path_name = str(Path(output_dir, filename + ".jpg"))
                        # cv2.imwrite(filename + ".jpg", diff_img)
                        composite_img = brightest(img_list)
                        cv2.imwrite(path_name, composite_img)

                        # 検出した動画を保存する。
                        movie_file = str(
                            Path(output_dir, "movie-" + filename + ".mp4"))
                        self.save_movie(img_list, movie_file)

                except Exception as e:
                    # print(traceback.format_exc(), file=sys.stderr)
                    print(e, file=sys.stderr)


def detect_meteor(args):
    """
    ATOM Cam形式の動画ファイルからの流星の検出
    """
    if args.input:
        # 入力ファイルのディレクトリの指定がある場合
        input_dir = Path(args.input)
    else:
        input_dir = Path('.')

    data_dir = Path(input_dir, args.date)
    if args.hour:
        # 時刻(hour)の指定がある場合
        data_dir = Path(data_dir, args.hour)
        if args.minute:
            # 1分間のファイル単体の処理
            file_path = Path(data_dir, "{}.mp4".format(args.minute))

    print("# {}".format(data_dir))

    if args.minute:
        # 1分間の単体のmp4ファイルの処理
        print("#", file_path)
        detecter = DetectMeteor(
            str(file_path), mask=args.mask, minLineLength=args.min_length)
        detecter.meteor(args.exposure, args.output)
    else:
        # 1時間内の一括処理
        for file_path in sorted(Path(data_dir).glob("[0-9][0-9].mp4")):
            print('#', Path(file_path))
            detecter = DetectMeteor(
                str(file_path), mask=args.mask, minLineLength=args.min_length)
            detecter.meteor(args.exposure, args.output)


def streaming_thread(args):
    """
    RTSPストリーミング、及び動画ファイルからの流星の検出(スレッド版)
    """
    if args.url:
        # URL指定の場合。
        url = args.url
    else:
        # defaultはATOMCamのURL(atomcam_tools版)とする。
        if args.atomcam_tools:
            # atomcam_toolsのRTSPを使う場合。
            url = f"rtsp://{ATOM_CAM_IP}:8554/unicast"
        else:
            # メーカ公式のRTSPを使う場合
            url = f"rtsp://6199:4003@{ATOM_CAM_IP}/live"

    # print(url)
    atom = AtomCam(url, args.output, args.to, args.clock,
                   args.mask, args.min_length, args.opencl, args.queue,
                   args.event_gap, args.event_movie_max, args.pre_seconds,
                   args.event_max, args.trail_every, args.trail_minutes)
    if not atom.capture.isOpened():
        print("# cannot open video source", file=sys.stderr)
        return

    now = datetime.now()
    obs_time = "{:04}/{:02}/{:02} {:02}:{:02}:{:02}".format(
        now.year, now.month, now.day, now.hour, now.minute, now.second
    )
    print("# {} start".format(obs_time))

    # スレッド版の流星検出
    atom._running = True
    t_in = threading.Thread(target=atom.queue_streaming, daemon=True)
    t_in.start()

    try:
        atom.dequeue_streaming(args.exposure, args.no_window)
    except KeyboardInterrupt:
        pass
    except Exception:
        # 検出側で例外が起きたら、入力スレッドも止めて終了する(黙って固まらない)。
        # -s 指定時は stderr が捨てられるので stdout に出す。
        print(traceback.format_exc())
        atom.stop()
        t_in.join(timeout=10)
        sys.exit(1)
    finally:
        atom.stop()
        # 書きかけの mp4・jpg を書き終えてから終わる。
        atom.close_event()
        atom.trail_flush()
        atom.writer.close()

    t_in.join(timeout=10)
    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)

    # ストリーミングモードのオプション
    parser.add_argument('-u', '--url', default=None,
                        help='RTSPのURL、または動画(MP4)ファイル')
    parser.add_argument('--url-env', default=None, metavar='VAR',
                        help='URL を環境変数 VAR から読む(認証情報入りの URL を ps 等に出さないため)')
    parser.add_argument('-n', '--no_window', action='store_true', help='画面非表示')

    # 以下はATOM Cam形式のディレクトリからデータを読む場合のオプション
    parser.add_argument('-d', '--date', default=None,
                        help="Date in 'yyyymmdd' format (JST)")
    parser.add_argument('-h', '--hour', default=None,
                        help="Hour in 'hh' format (JST)")
    parser.add_argument('-m', '--minute', default=None,
                        help="minute in mm (optional)")
    parser.add_argument('-i', '--input', default=None, help='検出対象のTOPディレクトリ名')

    # 共通オプション
    parser.add_argument('-e', '--exposure', type=int,
                        default=1, help='露出時間(second)')
    parser.add_argument('-o', '--output', default=None, help='検出画像の出力先ディレクトリ名')
    parser.add_argument('-t', '--to', default="0600",
                        help='終了時刻(JST) "hhmm" 形式(ex. 0600)')

    parser.add_argument('--mask', default=None, help="mask image")
    parser.add_argument('--min_length', type=int, default=None,
                        help="minLineLength of HoghLinesP (default: 1920幅で30、解像度に比例)")

    parser.add_argument('--queue', type=int, default=200,
                        help="フレーム待ち行列の上限枚数(メモリ節約用。default: 200)")

    parser.add_argument('--event_gap', type=int, default=0,
                        help="この秒数以内の連続検出を1イベントにまとめる(jpg/mp4 各1つ)。"
                             "0 なら従来どおり毎秒別ファイル (default: 0)")
    parser.add_argument('--event_movie_max', type=int, default=10,
                        help="イベントの mp4 に入れる検出秒数の上限 (default: 10)")
    parser.add_argument('--event_max', type=int, default=0,
                        help="1イベントの長さの上限秒数。これを超えて検出が続いたら"
                             "新しいイベントに区切る(0 なら無制限。default: 0)")
    parser.add_argument('--trail_every', type=int, default=0,
                        help="星の軌跡用に、この秒数ごとに1秒分の平均を比較明で重ねる(0 なら作らない。default: 0)")
    parser.add_argument('--trail_minutes', type=int, default=10,
                        help="星の軌跡の画像 trail-YYYYMMDDhhmm.jpg を何分ごとに書くか (default: 10)")
    parser.add_argument('--pre_seconds', type=int, default=0,
                        help="イベントの mp4/jpg に検出直前の秒数分の映像も入れる"
                             "(--event_gap 指定時のみ。1秒あたり約220MB@2560x1440 のメモリを使う。default: 0)")

    parser.add_argument('--opencl',
                        action='store_true', help="Use OpenCL (default: False)")

    # ffmpeg関係の警告がウザいので抑制する。
    parser.add_argument('-s', '--suppress-warning',
                        action='store_true', help='suppress warning messages')

    # threadモード(default)
    parser.add_argument('--thread', default=True,
                        action='store_true', help='スレッド版(default)')

    parser.add_argument('--help', action='help',
                        help='show this help message and exit')

    # 以下のオプションはatomcam_toolsを必要とする。
    parser.add_argument(
        '--atomcam_tools', action='store_true', help='atomcam_toolsを使う場合に指定する。')
    parser.add_argument(
        '-c', '--clock', action='store_true', help='カメラの時刻チェック(atomcam_tools必要)')

    args = parser.parse_args()

    if args.url_env:
        if args.url:
            parser.error("-u と --url-env は同時に指定できません")
        args.url = os.environ.get(args.url_env)
        if not args.url:
            parser.error("環境変数 {} が未設定か空です".format(args.url_env))

    if args.suppress_warning:
        # stderrを dev/null に出力する。
        fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(fd, 2)

    if args.date:
        # 日付がある場合はファイル(ATOMCam形式のファイル)から流星検出
        detect_meteor(args)
    else:
        # ストリーミング/動画(MP4)の再生、流星検出
        streaming_thread(args)
