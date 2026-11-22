# 🔍 Deepfake Detection System using OpenCV

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Digital%20Image%20Processing-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![IDE](https://img.shields.io/badge/IDE-Thonny-blue?style=flat-square)](https://thonny.org/)
[![Status](https://img.shields.io/badge/Status-Completed-success?style=flat-square)](https://github.com/Varshakumar-06)

*A lightweight computer vision system designed to detect synthetic facial manipulation through edge inconsistency, texture discrepancies, and luminance gradient analysis without heavy neural network overhead.*

[🌐 Live Portfolio](https://portfolio-beta-rust-xm0g3t4cy3.vercel.app/) • [LinkedIn](https://www.linkedin.com/in/varsha-kumar-b64822343/) • [Author Profile](https://github.com/Varshakumar-06)

---

</div>

## 📌 Detection Methodology
Synthetic media often produces telltale high-frequency edge artifacts and lighting mismatches at blend boundaries. This system analyzes sequential frames via digital image processing techniques:
1. **Frame Decomposition & ROI Extraction:** Isolates candidate facial regions across video sequences.
2. **Gradient Analysis:** Inspects border transitions with Sobel and Laplacian edge filters to detect blurring and boundary seams.
3. **Luminance Histogram Comparison:** Compares facial color space distributions with background environmental illumination to identify lighting mismatches.

---

## 🛠️ Stack & Dependencies
- Python 3.x
- OpenCV (`cv2`)
- NumPy
- Thonny IDE

---

## 🚀 Running the Project
```bash
git clone https://github.com/Varshakumar-06/Deep-Fake-Detector-using-OpenCV.git
cd Deep-Fake-Detector-using-OpenCV
pip install opencv-python numpy
python main.py
```

---

## 👤 Author
**B. Varsha Kumar**  
Electronics and Communication Engineering — SRM University AP (Class of 2027)  
- [Portfolio](https://portfolio-beta-rust-xm0g3t4cy3.vercel.app/) • [LinkedIn](https://www.linkedin.com/in/varsha-kumar-b64822343/) • [GitHub](https://github.com/Varshakumar-06)
