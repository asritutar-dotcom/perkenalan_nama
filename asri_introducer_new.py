#!/usr/bin/env python3
import cv2
import numpy as np
import mediapipe as mp
from gtts import gTTS
import tempfile
import os
import time
import subprocess

print("🚀 Memulai Program Perkenalan dengan Deteksi Jari")

# Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

def speak(text, lang='id'):
    """Generate and play speech using system audio player"""
    try:
        print(f"🔊 Membuat suara: {text}")
        tts = gTTS(text=text, lang=lang, slow=False)
        
        # Buat file temporary
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
            tts.save(fp.name)
            temp_filename = fp.name
        
        # Coba berbagai audio player
        players = [
            ['mpv', '--no-video', '--really-quiet', temp_filename],
            ['ffplay', '-nodisp', '-autoexit', '-loglevel', 'quiet', temp_filename],
            ['mplayer', '-really-quiet', temp_filename],
            ['aplay', temp_filename]  # untuk format wav
        ]
        
        success = False
        for player_cmd in players:
            try:
                result = subprocess.run(
                    player_cmd, 
                    capture_output=True, 
                    timeout=10,
                    check=False
                )
                if result.returncode == 0:
                    success = True
                    break
            except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
                continue
        
        # Hapus file temporary
        os.unlink(temp_filename)
        
        if not success:
            print(f"📢 {text}")  # Fallback: print text saja
            
    except Exception as e:
        print(f"❌ Error memutar suara: {e}")
        print(f"📢 {text}")  # Fallback

def count_fingers(hand_landmarks, hand_type):
    """Count raised fingers"""
    finger_tips = [8, 12, 16, 20]  # ujung jari (kecuali ibu jari)
    finger_pips = [6, 10, 14, 18]  # sendi tengah jari
    
    # Deteksi ibu jari
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    
    if hand_type == "Right":
        thumb_up = thumb_tip.x < thumb_ip.x
    else:
        thumb_up = thumb_tip.x > thumb_ip.x
    
    # Hitung jari lainnya
    fingers_up = 0
    for tip, pip in zip(finger_tips, finger_pips):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
            fingers_up += 1
    
    # Tambahkan ibu jari jika terangkat
    if thumb_up:
        fingers_up += 1
    
    return fingers_up

def main():
    # Inisialisasi webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Tidak dapat mengakses kamera")
        return
    
    # Variabel kontrol
    last_finger_count = 0
    last_trigger_time = 0
    cooldown = 3  # detik
    
    print("\n" + "="*50)
    print("🎯 PROGRAM PERKENALAN DENGAN DETEKSI JARI")
    print("="*50)
    print("Petunjuk Penggunaan:")
    print("👆 1 jari: 'Perkenalkan'")
    print("✌️ 2 jari: 'Nama saya Asri'")
    print("🤟 3 jari: 'Nama lengkap Takele'")
    print("🖖 4 jari: 'Terima kasih'")
    print("❌ Tekan 'q' untuk keluar")
    print("="*50 + "\n")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Tidak dapat membaca frame dari kamera")
                break
            
            # Flip frame untuk efek cermin
            frame = cv2.flip(frame, 1)
            height, width, _ = frame.shape
            
            # Konversi BGR ke RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Proses dengan MediaPipe
            results = hands.process(rgb_frame)
            
            finger_count = 0
            hand_type = "Unknown"
            
            # Jika tangan terdeteksi
            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    # Gambar landmarks tangan
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    hand_type = handedness.classification[0].label
                    finger_count = count_fingers(hand_landmarks, hand_type)
                    
                    # Tampilkan informasi di frame
                    cv2.putText(frame, f'Jari: {finger_count}', (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(frame, f'Tangan: {hand_type}', (10, 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Logika trigger suara
            current_time = time.time()
            if finger_count != last_finger_count and finger_count > 0 and finger_count <= 4:
                if current_time - last_trigger_time > cooldown:
                    if finger_count == 1:
                        speak("Perkenalkan, ")
                    elif finger_count == 2:
                        speak("Nama saya Asri")
                    elif finger_count == 3:
                        speak("Nama lengkap Takele")
                    elif finger_count == 4:
                        speak("Terima kasih")
                    
                    last_trigger_time = current_time
            
            last_finger_count = finger_count
            
            # Tampilkan petunjuk di frame
            cv2.putText(frame, "1: Perkenalkan", (width-200, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "2: Nama saya Asri", (width-200, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "3: Nama lengkap", (width-200, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "4: Terima kasih", (width-200, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "Tekan 'q' untuk keluar", (10, height-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Tampilkan frame
            cv2.imshow('Deteksi Jari - Perkenalan Asri', frame)
            
            # Keluar jika tombol 'q' ditekan
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\n⏹️ Program dihentikan oleh pengguna")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        # Bersihkan resources
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Program selesai")

if __name__ == "__main__":
    main()
