import cv2
import numpy as np
import matplotlib.pyplot as plt

IMAGE_PATH = "test.jpg"     # change to your image file
OUTPUT_PATH = "output.jpg"


# Load Haar face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                     "haarcascade_frontalface_default.xml")

def heuristic_fft_score(face_bgr):
    """Simple heuristic: frequency analysis to detect artifacts"""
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

# Load image
IMAGE_PATH = r"C: upload image folder here "
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise IOError(f"Cannot open image: {IMAGE_PATH}")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))

for (x, y, w, h) in faces:
    face = img[y:y+h, x:x+w]
    if face.size == 0:
        continue

    score, label = heuristic_fft_score(face)
    color = (0, 0, 255) if score >= 0.5 else (0, 255, 0)

    cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
    cv2.putText(img, label, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# Save result
cv2.imwrite(OUTPUT_PATH, img)

# Show result in Thonny
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()

print(f"[INFO] Processing finished. Output saved to {OUTPUT_PATH}")
