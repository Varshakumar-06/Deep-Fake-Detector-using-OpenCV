import cv2
import numpy as np
import matplotlib.pyplot as plt

VIDEO_PATH = "input.mp4"   # Change to your video filename
OUTPUT_PATH = "output.avi"
IMG_SIZE = 128


# Load Haar face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                     "haarcascade_frontalface_default.xml")

def heuristic_fft_score(face_bgr):
    """Very simple heuristic: uses frequency analysis to detect artifacts"""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    m = min(h, w)
    crop = gray[(h-m)//2:(h+m)//2, (w-m)//2:(w+m)//2]

    f = np.fft.fft2(crop)
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift)

    yy, xx = np.indices(mag.shape)
    cy, cx = m // 2, m // 2
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (m/2)

    low = np.mean(mag[r < 0.25]) + 1e-6
    high = np.mean(mag[r > 0.45]) + 1e-6
    ratio = high / low
    score = np.clip((ratio - 0.9) / 0.8, 0, 1)

    label = f"FAKE {score*100:.1f}%" if score >= 0.5 else f"REAL {(100-score*100):.1f}%"
    return score, label

# Open video file
VIDEO_PATH =  r"C:upload here video folder"
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise IOError(f"Cannot open video: {VIDEO_PATH}")

# Output writer
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, 20.0,
                      (int(cap.get(3)), int(cap.get(4))))

plt.ion()  # interactive mode for matplotlib

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        if face.size == 0:
            continue

        score, label = heuristic_fft_score(face)
        color = (0, 0, 255) if score >= 0.5 else (0, 255, 0)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Save processed frame
    out.write(frame)

    # Show in Thonny using matplotlib
    plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.pause(0.001)
    plt.clf()

cap.release()
out.release()
plt.ioff()
plt.close()

print(f"[INFO] Processing finished. Output saved to {OUTPUT_PATH}")
