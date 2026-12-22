import os
import time
import threading
import urllib.request

import av
import cv2
import numpy as np
import mediapipe as mp
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode

GESTURE_MODEL = "gesture_recognizer.task"
SEGMENTER_MODEL = "selfie_segmenter_landscape.tflite"

GESTURE_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
SEGMENTER_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite"


@st.cache_resource
def ensure_models_downloaded():
    """Cloud server par pehli baar AI brain files khud download kar lega."""
    if not os.path.exists(GESTURE_MODEL):
        urllib.request.urlretrieve(GESTURE_URL, GESTURE_MODEL)
    if not os.path.exists(SEGMENTER_MODEL):
        urllib.request.urlretrieve(SEGMENTER_URL, SEGMENTER_MODEL)
    return True


def make_dissolve_map(h, w):
    small_noise = np.random.rand(max(2, h // 20), max(2, w // 20)).astype(np.float32)
    noise = cv2.resize(small_noise, (w, h), interpolation=cv2.INTER_CUBIC)
    noise = cv2.GaussianBlur(noise, (25, 25), 0)
    gradient = np.linspace(0.0, 0.45, h, dtype=np.float32)[:, None]
    pattern = noise * 0.65 + gradient
    return (pattern - pattern.min()) / (pattern.max() - pattern.min() + 1e-6)


class VanishEngine:
    def __init__(self):
        self.lock = threading.Lock()
        BaseOptions = mp.tasks.BaseOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        self.recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(
            mp.tasks.vision.GestureRecognizerOptions(
                base_options=BaseOptions(model_asset_path=GESTURE_MODEL),
                running_mode=VisionRunningMode.VIDEO,
                num_hands=1,
            )
        )
        self.segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(
            mp.tasks.vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=SEGMENTER_MODEL),
                running_mode=VisionRunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False,
            )
        )

        self.background = None
        self.bg_capture_time = None
        self.visibility = 1.0
        self.target_visibility = 1.0
        self.effect_mode = "idle"
        self.flip_mask = False
        self.dissolve_map = None
        self.particles = []
        self.start_time = time.monotonic()
        self.last_timestamp_ms = 0

    def request_bg_capture(self):
        with self.lock:
            self.bg_capture_time = time.time() + 3.0

    def reset_bg(self):
        with self.lock:
            self.background = None
            self.bg_capture_time = None
            self.visibility = 1.0
            self.target_visibility = 1.0
            self.particles = []

    def toggle_flip_mask(self):
        with self.lock:
            self.flip_mask = not self.flip_mask

    def process_frame(self, frame):
        with self.lock:
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Cloud par smooth FPS ke liye frame size optimize karo
            if w > 640:
                scale = 640 / w
                frame = cv2.resize(frame, (640, int(h * scale)))
                h, w, _ = frame.shape

            if self.dissolve_map is None or self.dissolve_map.shape != (h, w):
                self.dissolve_map = make_dissolve_map(h, w)

            # 3-second countdown khali kamre ki photo ke liye
            if self.bg_capture_time is not None:
                remaining = self.bg_capture_time - time.time()
                if remaining <= 0:
                    self.background = frame.copy()
                    self.bg_capture_time = None
                else:
                    display = frame.copy()
                    sec = int(np.ceil(remaining))
                    cv2.putText(
                        display, f"STEP OUT! {sec}...", (w // 2 - 140, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3
                    )
                    return display

            if self.background is None:
                output = frame.copy()
                cv2.rectangle(output, (10, 10), (w - 10, 52), (0, 0, 0), -1)
                cv2.putText(
                    output, "Click 'Capture Empty Room (3s)' & step out!",
                    (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
                )
                return output

            # Agar camera resolution change ho jaye toh background match karo
            if self.background.shape[:2] != (h, w):
                self.background = cv2.resize(self.background, (w, h))

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            now_ms = int((time.monotonic() - self.start_time) * 1000)
            if now_ms <= self.last_timestamp_ms:
                now_ms = self.last_timestamp_ms + 1
            self.last_timestamp_ms = now_ms

            # 1. Gesture detect karo
            gesture_result = self.recognizer.recognize_for_video(mp_image, now_ms)
            detected_gesture = "None"
            if gesture_result.gestures and len(gesture_result.gestures[0]) > 0:
                top = gesture_result.gestures[0][0]
                if top.score > 0.55:
                    detected_gesture = top.category_name

            if detected_gesture == "Closed_Fist" and self.target_visibility != 0.0:
                self.target_visibility = 0.0
                self.effect_mode = "vanish"
                self.dissolve_map = make_dissolve_map(h, w)
            elif detected_gesture == "Open_Palm" and self.target_visibility != 1.0:
                self.target_visibility = 1.0
                self.effect_mode = "appear"
                self.dissolve_map = make_dissolve_map(h, w)

            # 2. Visibility smoothly update karo
            speed = 0.05
            if self.visibility < self.target_visibility:
                self.visibility = min(self.target_visibility, self.visibility + speed)
            elif self.visibility > self.target_visibility:
                self.visibility = max(self.target_visibility, self.visibility - speed)

            # 3. Body segmentation & dissolve effect
            seg_result = self.segmenter.segment_for_video(mp_image, now_ms)
            raw_mask = np.squeeze(seg_result.confidence_masks[-1].numpy_view()).astype(np.float32)
            if raw_mask.shape[:2] != (h, w):
                raw_mask = cv2.resize(raw_mask, (w, h))
            if self.flip_mask:
                raw_mask = 1.0 - raw_mask

            person_mask = cv2.GaussianBlur(raw_mask, (9, 9), 0)
            person_mask = np.clip((person_mask - 0.35) / 0.35, 0.0, 1.0)

            visible_pixels = np.clip((self.visibility - self.dissolve_map * 0.75) / 0.25, 0.0, 1.0)
            edge_glow = (visible_pixels * (1.0 - visible_pixels) * 4.0) * person_mask

            if self.effect_mode == "vanish":
                glow_color = np.array([255, 220, 60], dtype=np.float32)
                spark_bgr = (255, 230, 80)
            else:
                glow_color = np.array([40, 190, 255], dtype=np.float32)
                spark_bgr = (60, 210, 255)

            alpha = (person_mask * visible_pixels)[..., None]
            mixed = frame.astype(np.float32) * alpha + self.background.astype(np.float32) * (1.0 - alpha)
            mixed += edge_glow[..., None] * glow_color * 1.4
            output = np.clip(mixed, 0, 255).astype(np.uint8)

            # 4. Magic sparks
            if 0.02 < self.visibility < 0.98:
                ys, xs = np.where(edge_glow > 0.35)
                if len(xs) > 0:
                    idx = np.random.choice(len(xs), size=min(16, len(xs)), replace=False)
                    for i in idx:
                        self.particles.append([
                            float(xs[i]), float(ys[i]),
                            np.random.uniform(-2.0, 2.0),
                            np.random.uniform(-4.5, -1.2),
                            1.0, spark_bgr
                        ])

            alive = []
            for p in self.particles:
                p[0] += p[2]
                p[1] += p[3]
                p[4] -= 0.08
                if p[4] > 0:
                    cv2.circle(output, (int(p[0]), int(p[1])), max(1, int(p[4] * 4)), p[5], -1)
                    alive.append(p)
            self.particles = alive

            status = "INVISIBLE" if self.visibility < 0.05 else ("VISIBLE" if self.visibility > 0.95 else "MAGIC...")
            cv2.rectangle(output, (10, 10), (360, 48), (0, 0, 0), -1)
            cv2.putText(
                output, f"{status} | Gesture: {detected_gesture}",
                (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
            )
            return output


# --- Streamlit UI ---
st.set_page_config(page_title="Vanish Cam", page_icon="✨", layout="centered")
st.title("✨ Vanish Cam — Gesture Invisibility")
st.caption("✊ Closed Fist = Vanish | ✋ Open Palm = Reappear")

with st.spinner("Loading AI models..."):
    ensure_models_downloaded()

if "engine" not in st.session_state:
    st.session_state["engine"] = VanishEngine()

engine = st.session_state["engine"]

col1, col2, col3 = st.columns(3)
with col1:
    if st.button("📸 Capture Empty Room (3s)", use_container_width=True):
        engine.request_bg_capture()
with col2:
    if st.button("🔄 Reset Background", use_container_width=True):
        engine.reset_bg()
with col3:
    if st.button("🪞 Flip Mask", use_container_width=True):
        engine.toggle_flip_mask()


def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    img = frame.to_ndarray(format="bgr24")
    processed = engine.process_frame(img)
    return av.VideoFrame.from_ndarray(np.ascontiguousarray(processed), format="bgr24")


webrtc_streamer(
    key="vanish-cam",
    mode=WebRtcMode.SENDRECV,
    video_frame_callback=video_frame_callback,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 360}}, "audio": False},
    async_processing=True,
)
