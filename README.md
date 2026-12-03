# Rumination Monitoring System

Code and annotated dataset for the manuscript:

**A solid-conduction acoustic device for chewing-event localization and rumination-cycle quantification with YOLOv11 in cattle** (Computers and Electronics in Agriculture)

## Contents

- `pipeline/` — Desktop pipeline (Python + PyQt5): signal processing, neural-network denoising, YOLOv11 chewing-event detection, and rumination-cycle statistics.
- `app/` — Mobile monitoring app (Kotlin + Jetpack Compose): BLE connection to the GI-MONITOR recording device.
- `data/` — Annotated Mel-spectrogram dataset (420 images + 420 YOLO labels, 3,632 chewing-event boxes) from 70 recordings of three age groups.

## Notes

- The device firmware (ESP32-S3) is not included in this repository.
- Raw 60-s audio recordings are available from the corresponding author upon reasonable request.
- Trained model weights (.pt) are not included.

## Citation

If you use this code or dataset, please cite the associated manuscript.
