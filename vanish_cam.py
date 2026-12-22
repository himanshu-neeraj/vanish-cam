import cv2
import numpy as np
import time
import os
import mediapipe as mp

# 1. Check karo ki dono AI brain files folder mein hain ya nahi
GESTURE_MODEL = "gesture_recognizer.task"
SEGMENTER_MODEL = "selfie_segmenter_landscape.tflite"

if not os.path.exists(GESTURE_MODEL) or not os.path.exists(SEGMENTER_MODEL):
    print("Oops! Model files nahi mili. Pehle Step 4 wale curl commands chalao!")
    exit()

# 2. MediaPipe Tasks setup (Haath pehchanne wala + Body cut karne wala)
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

gesture_options = mp.tasks.vision.GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=GESTURE_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
)

segmenter_options = mp.tasks.vision.ImageSegmenterOptions(
    base_options=BaseOptions(model_asset_path=SEGMENTER_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    output_confidence_masks=True,
    output_category_mask=False,
)

# 3. MacBook ka Webcam chalu karo
# Tip: Agar galti se iPhone ka camera khul jaye, toh 0 ko badal kar 1 kar dena
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Magic variables
background = None
bg_capture_time = None        # 3-second countdown ke liye
visibility = 1.0              # 1.0 = poora dikh rahe ho, 0.0 = poora gayab
target_visibility = 1.0       # Kahan jaana hai (0.0 ya 1.0)
effect_mode = "idle"          # "vanish" (cyan glow) ya "appear" (gold glow)
flip_mask = False             # Backup switch agar mask ulta dikhe ('F' dabane par)

dissolve_map = None           # Magic pattern jisse body particles mein dissolve hogi
particles = []                # Chamakte hue udte sparks: [x, y, vx, vy, life, color]

start_time = time.monotonic()
last_timestamp_ms = 0

def make_dissolve_map(h, w):
    """Ek cloud jaisa smooth pattern banata hai taaki dissolve movie jaisa lage."""
    small_noise = np.random.rand(h // 24, w // 24).astype(np.float32)
    noise = cv2.resize(small_noise, (w, h), interpolation=cv2.INTER_CUBIC)
    noise = cv2.GaussianBlur(noise, (31, 31), 0)
    # Neeche se upar ki taraf thoda gradient add karo
    gradient = np.linspace(0.0, 0.45, h, dtype=np.float32)[:, None]
    pattern = noise * 0.65 + gradient
    pattern = (pattern - pattern.min()) / (pattern.max() - pattern.min() + 1e-6)
    return pattern

with (
    mp.tasks.vision.GestureRecognizer.create_from_options(gesture_options) as recognizer,
    mp.tasks.vision.ImageSegmenter.create_from_options(segmenter_options) as segmenter,
):
    print("Vanish Cam ready hai! Window mein click karke 'B' dabao.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Camera se photo nahi aa rahi. Mac Camera Permission check karo!")
            break

        # Mirror effect (sheeshe jaisa dikhega)
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        if dissolve_map is None:
            dissolve_map = make_dissolve_map(h, w)

        # Countdown chal raha hai khali kamre ki photo ke liye
        if bg_capture_time is not None:
            remaining = bg_capture_time - time.time()
            if remaining <= 0:
                background = frame.copy()
                bg_capture_time = None
                print("Khali kamra save ho gaya! Ab wapas aao aur jaadu karo!")
            else:
                display = frame.copy()
                sec = int(np.ceil(remaining))
                cv2.putText(display, f"SIDE HAT JAO! Photo in {sec}...", (w // 2 - 280, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 4)
                cv2.imshow("Vanish Cam", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

        # MediaPipe ko RGB image aur badhta hua timestamp chahiye
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        now_ms = int((time.monotonic() - start_time) * 1000)
        if now_ms <= last_timestamp_ms:
            now_ms = last_timestamp_ms + 1
        last_timestamp_ms = now_ms

        # --- STEP A: Haath ka gesture pehchano (hamesha asli camera frame par!) ---
        gesture_result = recognizer.recognize_for_video(mp_image, now_ms)
        detected_gesture = "None"

        if gesture_result.gestures and len(gesture_result.gestures[0]) > 0:
            top_gesture = gesture_result.gestures[0][0]
            if top_gesture.score > 0.55:
                detected_gesture = top_gesture.category_name

        # Gesture ke hisaab se magic trigger karo (sirf tab jab background saved ho)
        if background is not None:
            if detected_gesture == "Closed_Fist" and target_visibility != 0.0:
                target_visibility = 0.0
                effect_mode = "vanish"
                dissolve_map = make_dissolve_map(h, w)  # Har baar fresh magic pattern!
            elif detected_gesture == "Open_Palm" and target_visibility != 1.0:
                target_visibility = 1.0
                effect_mode = "appear"
                dissolve_map = make_dissolve_map(h, w)

        # Visibility ko dheere-dheere badlo (smooth animation ke liye)
        speed = 0.035
        if visibility < target_visibility:
            visibility = min(target_visibility, visibility + speed)
        elif visibility > target_visibility:
            visibility = max(target_visibility, visibility - speed)

        # --- STEP B: Magic Effect lagao ---
        if background is None:
            output = frame.copy()
            cv2.rectangle(output, (20, 20), (760, 85), (0, 0, 0), -1)
            cv2.putText(output, "Press 'B' -> Side hat jao -> Empty Room save hoga!",
                        (35, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        else:
            # Body ko background se alag karo (Magic Kainchi)
            seg_result = segmenter.segment_for_video(mp_image, now_ms)
            raw_mask = np.squeeze(seg_result.confidence_masks[-1].numpy_view()).astype(np.float32)

            if raw_mask.shape[:2] != (h, w):
                raw_mask = cv2.resize(raw_mask, (w, h))
            if flip_mask:
                raw_mask = 1.0 - raw_mask

            # Kinaare (edges) ko soft aur clean banao
            person_mask = cv2.GaussianBlur(raw_mask, (11, 11), 0)
            person_mask = np.clip((person_mask - 0.35) / 0.35, 0.0, 1.0)

            # Dissolve math: kaunse pixels dikhenge aur kaunse gayab honge
            visible_pixels = np.clip((visibility - dissolve_map * 0.75) / 0.25, 0.0, 1.0)

            # Chamakta hua magic border (jahan body dissolve ho rahi hai)
            edge_glow = (visible_pixels * (1.0 - visible_pixels) * 4.0) * person_mask

            # Glow color (BGR format): Vanish = Neon Cyan, Appear = Magic Gold
            if effect_mode == "vanish":
                glow_color = np.array([255, 220, 60], dtype=np.float32)
                spark_bgr = (255, 230, 80)
            else:
                glow_color = np.array([40, 190, 255], dtype=np.float32)
                spark_bgr = (60, 210, 255)

            # Final photo mix karo: (Tum * alpha) + (Khali Kamra * (1 - alpha))
            alpha = (person_mask * visible_pixels)[..., None]
            mixed = frame.astype(np.float32) * alpha + background.astype(np.float32) * (1.0 - alpha)
            mixed += edge_glow[..., None] * glow_color * 1.4
            output = np.clip(mixed, 0, 255).astype(np.uint8)

            # Animation chal rahi ho toh udte hue magic sparks banao
            if 0.02 < visibility < 0.98:
                ys, xs = np.where(edge_glow > 0.35)
                if len(xs) > 0:
                    count = min(22, len(xs))
                    idx = np.random.choice(len(xs), size=count, replace=False)
                    for i in idx:
                        vx = np.random.uniform(-2.5, 2.5)
                        vy = np.random.uniform(-5.5, -1.5)
                        particles.append([float(xs[i]), float(ys[i]), vx, vy, 1.0, spark_bgr])

            # Sparks ko update aur draw karo
            alive_particles = []
            for p in particles:
                p[0] += p[2]       # x move
                p[1] += p[3]       # y move (upar udega)
                p[4] -= 0.06       # dheere-dheere gayab hoga
                if p[4] > 0:
                    radius = max(1, int(p[4] * 5))
                    cv2.circle(output, (int(p[0]), int(p[1])), radius, p[5], -1)
                    alive_particles.append(p)
            particles = alive_particles

            # Upar chhota status badge dikhao
            status = "INVISIBLE" if visibility < 0.05 else ("VISIBLE" if visibility > 0.95 else "MAGIC...")
            cv2.rectangle(output, (20, 20), (490, 95), (0, 0, 0), -1)
            cv2.putText(output, f"Status: {status} | Gesture: {detected_gesture}",
                        (35, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(output, "Fist = Vanish | Palm = Appear | B = Reset BG | Q = Quit",
                        (35, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1)

        cv2.imshow("Vanish Cam", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("b"):
            bg_capture_time = time.time() + 3.0
        elif key == ord("f"):
            flip_mask = not flip_mask

cap.release()
cv2.destroyAllWindows()
