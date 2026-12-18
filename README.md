# YOLO Vehicle Detection

Vehicle detection web app built with **YOLOv11** and **Streamlit**. Upload an image, adjust the confidence threshold, and get annotated detections for cars, trucks, buses, motorcycles, and bicycles.

**[Live demo](https://vehicle-detection-i4drmdydvgalprtbsrcurf.streamlit.app/)**

![Demo](assets/demo.png)

## Features

- Image upload with YOLOv11 inference
- Adjustable confidence threshold
- Annotated results display
- Detected classes: car, truck, bus, motorcycle, bicycle

## Tech stack

- Python
- YOLOv11 (Ultralytics)
- OpenCV
- Streamlit

## Run locally

```bash
git clone https://github.com/kareemokeil/vehicle-detection.git
cd vehicle-detection
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Project structure

```text
streamlit_app.py   Streamlit interface
app.py             Application entry point
model/             Model files and setup
utils/             Helper utilities
assets/            Demo assets
```

See `MODEL_SETUP.md` for model setup details and `QUICKSTART.md` for a quick start guide.
