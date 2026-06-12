import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
RECORDINGS_DIR = APP_DIR / "recordings"
PROFILE_FILE = DATA_DIR / "owner_face.npy"
SETTINGS_FILE = DATA_DIR / "settings.json"

FACE_SIZE = (160, 160)
UNKNOWN_GRACE_SECONDS = 5
FRAME_INTERVAL_MS = 20
DEFAULT_THRESHOLD = 2350.0


@dataclass
class DetectionResult:
    label: str
    distance: Optional[float]
    face_box: tuple[int, int, int, int]


class FaceMonitorApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("PC 摄像头人脸监控")
        self.root.geometry("1040x720")
        self.root.minsize(920, 640)

        DATA_DIR.mkdir(exist_ok=True)
        RECORDINGS_DIR.mkdir(exist_ok=True)

        self.settings = self.load_settings()
        self.threshold_var = tk.DoubleVar(value=self.settings.get("threshold", DEFAULT_THRESHOLD))
        self.camera_index_var = tk.IntVar(value=self.settings.get("camera_index", 0))
        self.recordings_dir = Path(self.settings.get("recordings_dir", str(RECORDINGS_DIR)))
        self.recordings_dir.mkdir(parents=True, exist_ok=True)

        self.owner_profile = self.load_owner_profile()
        self.monitoring = False
        self.cap: Optional[cv2.VideoCapture] = None
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.recording_path: Optional[Path] = None
        self.unknown_since: Optional[float] = None
        self.last_frame: Optional[np.ndarray] = None
        self.photo_ref: Optional[ImageTk.PhotoImage] = None
        self.ui_font = self.load_font(28)
        self.banner_font = self.load_font(42)

        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(str(cascade_path))
        if self.face_cascade.empty():
            raise RuntimeError("无法加载 OpenCV 人脸检测模型。")

        self.build_ui()
        self.open_camera()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(FRAME_INTERVAL_MS, self.update_frame)

    def build_ui(self) -> None:
        self.root.configure(bg="#f4f6f8")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", padding=(12, 8), font=("Microsoft YaHei UI", 10))
        style.configure("Accent.TButton", padding=(14, 9), font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("TLabel", background="#f4f6f8", font=("Microsoft YaHei UI", 10))
        style.configure("Header.TLabel", font=("Microsoft YaHei UI", 16, "bold"), background="#f4f6f8")
        style.configure("Status.TLabel", font=("Microsoft YaHei UI", 11, "bold"), background="#f4f6f8")

        main = ttk.Frame(self.root, padding=18)
        main.pack(fill=tk.BOTH, expand=True)

        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=0)
        main.rowconfigure(1, weight=1)

        title = ttk.Label(main, text="PC 摄像头人脸监控", style="Header.TLabel")
        title.grid(row=0, column=0, sticky="w", pady=(0, 12))

        self.status_label = ttk.Label(main, text="状态：准备中", style="Status.TLabel")
        self.status_label.grid(row=0, column=1, sticky="e", pady=(0, 12))

        video_wrap = tk.Frame(main, bg="#111820", width=720, height=520)
        video_wrap.grid(row=1, column=0, sticky="nsew", padx=(0, 16))
        video_wrap.grid_propagate(False)
        video_wrap.columnconfigure(0, weight=1)
        video_wrap.rowconfigure(0, weight=1)

        self.video_label = tk.Label(video_wrap, bg="#111820", fg="#d7dde4", text="正在打开摄像头...")
        self.video_label.grid(row=0, column=0, sticky="nsew")

        panel = ttk.Frame(main, padding=(8, 0, 0, 0), width=270)
        panel.grid(row=1, column=1, sticky="ns")
        panel.grid_propagate(False)

        self.monitor_button = ttk.Button(panel, text="开启监控", style="Accent.TButton", command=self.toggle_monitoring)
        self.monitor_button.pack(fill=tk.X, pady=(0, 10))

        ttk.Button(panel, text="录入我的人脸", command=self.enroll_owner).pack(fill=tk.X, pady=(0, 10))
        ttk.Button(panel, text="打开录像目录", command=self.choose_recordings_dir).pack(fill=tk.X, pady=(0, 10))
        ttk.Button(panel, text="切换摄像头", command=self.switch_camera).pack(fill=tk.X, pady=(0, 20))

        profile_text = "已录入" if self.owner_profile is not None else "未录入"
        self.profile_label = ttk.Label(panel, text=f"我的人脸：{profile_text}")
        self.profile_label.pack(fill=tk.X, pady=(0, 8))

        self.event_label = ttk.Label(panel, text="事件：无")
        self.event_label.pack(fill=tk.X, pady=(0, 8))

        self.distance_label = ttk.Label(panel, text="匹配距离：-")
        self.distance_label.pack(fill=tk.X, pady=(0, 16))

        ttk.Label(panel, text="识别阈值").pack(fill=tk.X)
        threshold = ttk.Scale(
            panel,
            from_=900,
            to=6000,
            variable=self.threshold_var,
            command=lambda _value: self.save_settings(),
        )
        threshold.pack(fill=tk.X, pady=(4, 3))
        self.threshold_label = ttk.Label(panel, text="")
        self.threshold_label.pack(fill=tk.X, pady=(0, 16))

        ttk.Label(panel, text="录像保存目录").pack(fill=tk.X)
        self.dir_label = ttk.Label(panel, text=str(self.recordings_dir), wraplength=255)
        self.dir_label.pack(fill=tk.X, pady=(4, 16))

        ttk.Label(
            panel,
            text="陌生人进入画面会显示“你是谁”。连续停留 5 秒后开始录像，离开后自动停止。",
            wraplength=255,
        ).pack(fill=tk.X, pady=(10, 0))

    def load_settings(self) -> dict:
        if not SETTINGS_FILE.exists():
            return {}
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def save_settings(self) -> None:
        DATA_DIR.mkdir(exist_ok=True)
        data = {
            "threshold": float(self.threshold_var.get()),
            "camera_index": int(self.camera_index_var.get()),
            "recordings_dir": str(self.recordings_dir),
        }
        SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        if hasattr(self, "threshold_label"):
            self.threshold_label.configure(text=f"{self.threshold_var.get():.0f}")

    def load_owner_profile(self) -> Optional[np.ndarray]:
        if not PROFILE_FILE.exists():
            return None

    def load_font(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = [
            Path("C:/Windows/Fonts/msyh.ttc"),
            Path("C:/Windows/Fonts/simhei.ttf"),
            Path("C:/Windows/Fonts/simsun.ttc"),
        ]
        for font_path in candidates:
            if font_path.exists():
                return ImageFont.truetype(str(font_path), size=size)
        return ImageFont.load_default()
        try:
            profile = np.load(PROFILE_FILE)
            if profile.shape != FACE_SIZE:
                return None
            return profile.astype(np.float32)
        except (OSError, ValueError):
            return None

    def open_camera(self) -> None:
        self.release_camera()
        self.cap = cv2.VideoCapture(int(self.camera_index_var.get()), cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not self.cap.isOpened():
            self.status_label.configure(text="状态：摄像头打开失败")
            self.video_label.configure(text="无法打开摄像头，请检查权限或切换摄像头")
        else:
            self.status_label.configure(text="状态：摄像头已连接")

    def release_camera(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def switch_camera(self) -> None:
        next_index = int(self.camera_index_var.get()) + 1
        if next_index > 4:
            next_index = 0
        self.camera_index_var.set(next_index)
        self.save_settings()
        self.stop_recording()
        self.open_camera()

    def toggle_monitoring(self) -> None:
        if not self.monitoring and self.owner_profile is None:
            messagebox.showwarning("需要先录入", "请先点击“录入我的人脸”。")
            return
        self.monitoring = not self.monitoring
        self.monitor_button.configure(text="关闭监控" if self.monitoring else "开启监控")
        if not self.monitoring:
            self.unknown_since = None
            self.stop_recording()
            self.event_label.configure(text="事件：监控已关闭")

    def choose_recordings_dir(self) -> None:
        selected = filedialog.askdirectory(initialdir=str(self.recordings_dir), title="选择录像保存目录")
        if not selected:
            return
        self.recordings_dir = Path(selected)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.dir_label.configure(text=str(self.recordings_dir))
        self.save_settings()

    def enroll_owner(self) -> None:
        if self.last_frame is None:
            messagebox.showinfo("稍等", "摄像头画面还没有准备好。")
            return

        samples: list[np.ndarray] = []
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and len(samples) < 18:
            ok, frame = self.read_camera_frame()
            if not ok:
                break
            face = self.extract_largest_face(frame)
            if face is not None:
                samples.append(face)
            self.show_frame(frame, "录入中，请正对摄像头")
            self.root.update_idletasks()
            self.root.update()
            time.sleep(0.08)

        if len(samples) < 6:
            messagebox.showwarning("录入失败", "没有采集到足够清晰的人脸，请保持正脸、光线充足后重试。")
            return

        self.owner_profile = np.mean(np.stack(samples, axis=0), axis=0).astype(np.float32)
        np.save(PROFILE_FILE, self.owner_profile)
        self.profile_label.configure(text="我的人脸：已录入")
        self.event_label.configure(text=f"事件：录入完成，采集 {len(samples)} 张样本")
        messagebox.showinfo("录入完成", "已保存你的人脸模板。")

    def read_camera_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        if self.cap is None or not self.cap.isOpened():
            return False, None
        ok, frame = self.cap.read()
        if not ok:
            return False, None
        return True, frame

    def update_frame(self) -> None:
        ok, frame = self.read_camera_frame()
        if ok and frame is not None:
            self.last_frame = frame
            result = self.detect(frame)
            display_text = self.handle_detection(result, frame)
            self.show_frame(frame, display_text, result)
        self.threshold_label.configure(text=f"{self.threshold_var.get():.0f}")
        self.root.after(FRAME_INTERVAL_MS, self.update_frame)

    def detect(self, frame: np.ndarray) -> Optional[DetectionResult]:
        faces = self.find_faces(frame)
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        face = self.normalize_face(frame, (x, y, w, h))
        if self.owner_profile is None:
            return DetectionResult("未录入", None, (x, y, w, h))
        distance = float(np.mean((face - self.owner_profile) ** 2))
        label = "我" if distance <= float(self.threshold_var.get()) else "陌生人"
        return DetectionResult(label, distance, (x, y, w, h))

    def find_faces(self, frame: np.ndarray) -> tuple[tuple[int, int, int, int], ...]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.12,
            minNeighbors=5,
            minSize=(80, 80),
        )
        return tuple((int(x), int(y), int(w), int(h)) for x, y, w, h in faces)

    def extract_largest_face(self, frame: np.ndarray) -> Optional[np.ndarray]:
        faces = self.find_faces(frame)
        if len(faces) == 0:
            return None
        return self.normalize_face(frame, max(faces, key=lambda box: box[2] * box[3]))

    def normalize_face(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = box
        pad_x = int(w * 0.12)
        pad_y = int(h * 0.12)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(frame.shape[1], x + w + pad_x)
        y2 = min(frame.shape[0], y + h + pad_y)
        gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, FACE_SIZE, interpolation=cv2.INTER_AREA)
        gray = cv2.equalizeHist(gray)
        return gray.astype(np.float32)

    def handle_detection(self, result: Optional[DetectionResult], frame: np.ndarray) -> str:
        if not self.monitoring:
            self.distance_label.configure(text="匹配距离：-")
            return ""

        if result is None:
            self.unknown_since = None
            self.stop_recording()
            self.status_label.configure(text="状态：监控中")
            self.event_label.configure(text="事件：画面内无人脸")
            self.distance_label.configure(text="匹配距离：-")
            return ""

        if result.distance is not None:
            self.distance_label.configure(text=f"匹配距离：{result.distance:.0f}")

        if result.label == "我":
            self.unknown_since = None
            self.stop_recording()
            self.status_label.configure(text="状态：识别到本人")
            self.event_label.configure(text="事件：本人在画面内")
            return ""

        now = time.monotonic()
        if self.unknown_since is None:
            self.unknown_since = now

        elapsed = now - self.unknown_since
        remaining = max(0.0, UNKNOWN_GRACE_SECONDS - elapsed)
        self.status_label.configure(text="状态：识别到陌生人")
        self.event_label.configure(text=f"事件：陌生人停留 {elapsed:.1f}s")

        if elapsed >= UNKNOWN_GRACE_SECONDS:
            self.start_recording(frame)
            self.write_recording_frame(frame)
            return "你是谁  正在录像"

        return f"你是谁  {remaining:.1f}s 后录像"

    def start_recording(self, frame: np.ndarray) -> None:
        if self.video_writer is not None:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.recording_path = self.recordings_dir / f"unknown_{timestamp}.avi"
        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        self.video_writer = cv2.VideoWriter(str(self.recording_path), fourcc, 20.0, (width, height))
        self.event_label.configure(text=f"事件：开始录像 {self.recording_path.name}")

    def write_recording_frame(self, frame: np.ndarray) -> None:
        if self.video_writer is not None:
            self.video_writer.write(frame)

    def stop_recording(self) -> None:
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            if self.recording_path is not None:
                self.event_label.configure(text=f"事件：录像已保存 {self.recording_path.name}")
            self.recording_path = None

    def show_frame(
        self,
        frame: np.ndarray,
        display_text: str = "",
        result: Optional[DetectionResult] = None,
    ) -> None:
        drawn = frame.copy()
        if result is not None:
            x, y, w, h = result.face_box
            color = (40, 190, 90) if result.label == "我" else (35, 75, 235)
            cv2.rectangle(drawn, (x, y), (x + w, y + h), color, 2)

        if display_text:
            overlay = drawn.copy()
            cv2.rectangle(overlay, (0, 0), (drawn.shape[1], 86), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.55, drawn, 0.45, 0, drawn)

        rgb = cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        drawer = ImageDraw.Draw(image)
        if result is not None:
            x, y, _w, _h = result.face_box
            color_rgb = (90, 215, 115) if result.label == "我" else (235, 85, 75)
            drawer.text((x, max(6, y - 36)), result.label, font=self.ui_font, fill=color_rgb)
        if display_text:
            drawer.text((34, 18), display_text, font=self.banner_font, fill=(255, 255, 255))
        image.thumbnail((760, 560), Image.Resampling.LANCZOS)
        self.photo_ref = ImageTk.PhotoImage(image=image)
        self.video_label.configure(image=self.photo_ref, text="")

    def on_close(self) -> None:
        self.save_settings()
        self.stop_recording()
        self.release_camera()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    try:
        FaceMonitorApp(root)
    except Exception as exc:
        messagebox.showerror("启动失败", str(exc))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
