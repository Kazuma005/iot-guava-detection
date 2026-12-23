# Guava Detection, Alerting & Size Estimation

A real-time computer vision and IoT prototype that detects guavas from a live webcam or IP camera feed using **SSD MobileNetV3 (OpenCV DNN)**, automatically dispatches **email alerts with annotated frame snapshots and bounding-box coordinates**, and explores **fruit circumference estimation** from bounding-box features using scikit-learn regression models.

---

## Key Features

* **Real-Time Object Detection (`main.py`):** Runs `ssd_mobilenet_v3_large_coco_2020_01_14` via `cv2.dnn_DetectionModel` (`320×320` input, confidence threshold `0.52`) to draw bounding boxes and labels from `Labels.txt`.
* **Automated Email Alerts (`mail_demo.py`):** When the target class (`ClassInd == 53`, mapped to `Guava` in `Labels.txt`) is detected, the script saves the frame to `images/frame<N>.jpg`, logs the bounding-box coordinates to `file.txt`, and emails the snapshot via Gmail SMTP (`smtp.gmail.com:465`).
* **IP Camera Support (`camera.py`):** Polls frames over HTTP (`shot.jpg`) using `requests` + `cv2.imdecode` for remote mobile/IoT camera feeds.
* **Size / Circumference Estimation (`IoT_DataBase.ipynb`):** Evaluates four regression models (`LinearRegression`, `PolynomialFeatures` degree 2, `DecisionTreeRegressor`, and `RandomForestRegressor`) predicting guava `Circumference` from bounding-box coordinates (`A, B, C, D`) in `Data1.csv`.

---

## Tech Stack

* **Computer Vision:** Python, OpenCV (`cv2.dnn`), NumPy
* **Alerts & Networking:** `smtplib` (SSL), `email.message`, `requests`
* **Data & Modeling:** Pandas, scikit-learn, Matplotlib

---

## Project Structure

```text
.
├── main.py                  # Live webcam detection, snapshot saving & email trigger
├── camera.py                # HTTP IP camera stream reader (shot.jpg)
├── mail_demo.py             # SMTP email alert helper (use env vars — never hardcode secrets)
├── Labels.txt               # COCO 80-class labels (index 53 customized to "Guava")
├── Data1.csv                # Bounding-box feature dataset & Circumference target
├── IoT_DataBase.ipynb       # EDA & regression experiments for circumference prediction
├── guava.jpg                # Sample test image
├── main2.py                 # Scratch script
└── README.md                # Project documentation
```

*(Note: `frozen_inference_graph.pb` and `ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt` are required locally by `main.py`.)*

---

## Quick Start

### 1. Install Dependencies

```bash
pip install opencv-python numpy requests pandas scikit-learn matplotlib
```

### 2. Configure Email Credentials (Required)

Never hardcode credentials in `mail_demo.py`. Set them as environment variables (or load via `python-dotenv` from a `.env` file listed in `.gitignore`):

```powershell
# PowerShell (Windows)
$env:EMAIL_ADDRESS="your_email@gmail.com"
$env:EMAIL_PASSWORD="your_gmail_app_password"
```

### 3. Run Detection

Ensure the `images/` directory exists and that `frozen_inference_graph.pb` and `ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt` are in the project root, then run:

```bash
mkdir images
python main.py
```

---

## Notes & Known Limitations

* **Class Mapping:** Uses the pretrained COCO SSD MobileNetV3 model; class index `53` is mapped to `Guava` in `Labels.txt` for this prototype. For production accuracy, fine-tune on a dedicated guava dataset.
* **Size Estimation Dataset:** `IoT_DataBase.ipynb` currently experiments on a small 10-row sample (`Data1.csv`), so regression $R^2$ scores on the 3-row test split are negative and intended only as a pipeline proof of concept until more labeled measurements are collected.
