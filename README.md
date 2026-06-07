# YOLOv8 Object Detection

**Real-time object detection** using Ultralytics YOLOv8 with Streamlit dashboard.

## Overview

- Detect 80 COCO classes in images, video, and webcam
- Multiple model sizes: nano through extra-large
- Configurable confidence and IoU thresholds
- **Streamlit dashboard** for interactive detection
- CLI for batch processing and training

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
# CLI: python -m src.main detect --source image.jpg
# CLI: python -m src.main webcam --camera 0
pytest tests/ -v
```

## Docker

```bash
docker compose up --build
```

## License

MIT
# YOLOv8-Object-Detection
