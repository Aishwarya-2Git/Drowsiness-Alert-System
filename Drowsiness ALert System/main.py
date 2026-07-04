import cv2
import mediapipe as mp
import numpy as np
import pygame
import tkinter as tk 
from PIL import Image, ImageTk
import time
import threading
import pyttsx3

# 🔊 Voice engine
engine = pyttsx3.init()

# COLORS
bg = "#0f172a"
card = "#1e293b"
accent = "#38bdf8"
danger = "#ef4444"
success = "#22c55e"
text = "#e2e8f0"

# LANDMARKS
NOSE = 1
LEFT_EYE_TOP = 159
RIGHT_EYE_TOP = 386

pygame.mixer.init()

alarm_on = False
running = False
yawn_active = False
voice_triggered = False
yawn_trigger_time = None

# Calibration
calibration_frames = 0
calibration_ear = []
calibrated_threshold = 0.25
calibrating = True

tilt_values = []
tilt_baseline = 0

ear_history = []
closed_start = None
tilt_start = None
yawn_start = None

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = [(int(landmarks[i].x*w), int(landmarks[i].y*h)) for i in eye_indices]
    v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    h_dist = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (v1 + v2) / (2.0 * h_dist)

def mouth_aspect_ratio(landmarks, w, h):
    top = landmarks[13]
    bottom = landmarks[14]
    left = landmarks[78]
    right = landmarks[308]
    vertical = abs(int(top.y*h) - int(bottom.y*h))
    horizontal = abs(int(left.x*w) - int(right.x*w))
    return vertical / horizontal

def get_head_tilt(landmarks, w, h):
    return int(landmarks[NOSE].y*h) - int((landmarks[LEFT_EYE_TOP].y + landmarks[RIGHT_EYE_TOP].y)/2*h)

def speak_alert():
    engine.say("You should take a break")
    engine.runAndWait()

cap = None

# ================= UI =================
root = tk.Tk()
root.title("Drive Secure")
root.geometry("900x700")

# 🔥 BACKGROUND IMAGE (FIXED)
bg_image = Image.open("images/background.png") 
bg_image = bg_image.resize((900, 700))
bg_photo = ImageTk.PhotoImage(bg_image)

bg_label = tk.Label(root, image=bg_photo)
bg_label.place(x=0, y=0, relwidth=1, relheight=1)

# TITLE
title = tk.Label(root, text="DRIVE SECURE",
                 font=("Segoe UI", 22, "bold"),
                 fg=accent, bg=card)
title.pack(pady=10)

# CARD
card_frame = tk.Frame(root, bg=card)
card_frame.pack(padx=20, pady=10)

video_label = tk.Label(card_frame, bg="black")
video_label.pack(padx=10, pady=1)

# STATUS
status_label = tk.Label(root, text="Status: Ready",
                        font=("Segoe UI", 16, "bold"),
                        fg=accent, bg=card)
status_label.pack(pady=5)

ear_label = tk.Label(root, text="EAR: 0.0",
                     font=("Segoe UI", 12),
                     fg=text, bg=card)
ear_label.pack()

# BUTTONS
btn_frame = tk.Frame(root, bg=card)
btn_frame.pack(pady=20)

def styled_button(text, color, cmd):
    return tk.Button(btn_frame, text=text,
                     font=("Segoe UI", 12, "bold"),
                     bg=color, fg="white",
                     bd=0, padx=20, pady=10,
                     command=cmd)

def start_system():
    global cap, running
    cap = cv2.VideoCapture(0)
    running = True

def stop_system():
    global running, alarm_on
    running = False
    if cap:
        cap.release()
    video_label.config(image='')
    if alarm_on:
        pygame.mixer.music.stop()
        alarm_on = False

styled_button("Start", success, start_system).grid(row=0, column=0, padx=10)
styled_button("Stop", danger, stop_system).grid(row=0, column=1, padx=10)

# ================= MAIN LOOP =================
def update_frame():
    global alarm_on, closed_start, yawn_active, tilt_start
    global calibration_frames, calibration_ear, calibrated_threshold, calibrating
    global ear_history, tilt_baseline, tilt_values
    global yawn_start, voice_triggered, yawn_trigger_time

    if running and cap:
        ret, frame = cap.read()
        if ret:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            status = "AWAKE"
            color = success

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    h, w, _ = frame.shape

                    ear = (eye_aspect_ratio(face_landmarks.landmark, LEFT_EYE, w, h) +
                           eye_aspect_ratio(face_landmarks.landmark, RIGHT_EYE, w, h)) / 2

                    tilt = get_head_tilt(face_landmarks.landmark, w, h)
                    mar = mouth_aspect_ratio(face_landmarks.landmark, w, h)

                    ear_history.append(ear)
                    if len(ear_history) > 5:
                        ear_history.pop(0)
                    ear = np.mean(ear_history)

                    ear_label.config(text=f"EAR: {round(ear,2)}")

                    if calibrating:
                        calibration_ear.append(ear)
                        tilt_values.append(tilt)
                        calibration_frames += 1
                        status = "CALIBRATING"
                        color = accent

                        if calibration_frames > 50:
                            calibrated_threshold = np.mean(calibration_ear) * 0.75
                            tilt_baseline = np.mean(tilt_values)
                            calibrating = False
                        continue

                    # YAWN
                    if mar > 0.55:
                        if yawn_start is None:
                            yawn_start = time.time()
                        elif time.time() - yawn_start > 1.2:
                            yawn_active = True
                            status = "YAWNING"
                            color = accent

                            if alarm_on:
                                pygame.mixer.music.stop()
                                alarm_on = False

                            if yawn_trigger_time is None:
                                yawn_trigger_time = time.time()
                    else:
                        yawn_start = None
                        yawn_active = False
                        voice_triggered = False
                        yawn_trigger_time = None

                    if yawn_active:
                        if yawn_trigger_time and not voice_triggered:
                            if time.time() - yawn_trigger_time > 2:
                                threading.Thread(target=speak_alert).start()
                                voice_triggered = True
                        continue

                    # EAR
                    drowsy = False
                    if ear < calibrated_threshold:
                        if closed_start is None:
                            closed_start = time.time()
                        elif time.time() - closed_start > 1.5:
                            drowsy = True
                    else:
                        closed_start = None

                    # HEAD TILT
                    if tilt - tilt_baseline > 12:
                        if tilt_start is None:
                            tilt_start = time.time()
                        elif time.time() - tilt_start > 3:
                            drowsy = True
                            status = "HEAD DOWN"
                            color = danger
                    else:
                        tilt_start = None

                    # FINAL
                    if drowsy:
                        if status != "HEAD DOWN":
                            status = "DROWSY"
                            color = danger

                        if not alarm_on:
                            alarm_on = True
                            pygame.mixer.music.load("alarm.mp3")
                            pygame.mixer.music.play(-1)
                    else:
                        if alarm_on:
                            pygame.mixer.music.stop()
                            alarm_on = False

            status_label.config(text=f"Status: {status}", fg=color)

            img = Image.fromarray(rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            video_label.imgtk = imgtk
            video_label.configure(image=imgtk)

    root.after(10, update_frame)

update_frame()
root.mainloop()