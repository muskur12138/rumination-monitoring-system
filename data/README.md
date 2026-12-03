# Rumination Chewing-Event Detection Dataset

Annotated Mel-spectrogram dataset for cattle rumination chewing-event detection, associated with the manuscript:

**A solid-conduction acoustic device for chewing-event localization and rumination-cycle quantification with YOLOv11 in cattle** (Computers and Electronics in Agriculture)

## Contents

- `images/` — 420 Mel-spectrogram images (PNG), one per 10-s non-overlapping window
- `labels/` — 420 YOLO-format label files (TXT), 3,632 chewing-event bounding boxes in total

## Data origin

- 70 recordings of cattle rumination (60 s each) collected with a bone-conduction device
- Three age groups of Simmental cattle:
  - 8 months: 30 recordings (batch 0815)
  - 2 years: 21 recordings (batch 0822)
  - 5 years: 19 recordings (batch 0912)
- Each 60-s recording was split into six non-overlapping 10-s windows → 6 × 70 = 420 spectrograms

## File naming

`XXXX_mel_YYY_ZZs.png`, where:

- `XXXX` = recording index (0001–0070)
- `YYY` = window index within the recording (001–006)
- `ZZs` = window start time in seconds (0, 10, 20, 30, 40, 50)

The corresponding label file shares the same basename with a `.txt` extension.

## Label format

YOLO format, one line per chewing-event bounding box:

```
class x_center y_center width height
```

All values are normalized to [0, 1]. `class` is always `0` (chewing event).

## Spectrogram preprocessing

Spectrograms were generated after a 20–5000 Hz band-pass filter, dynamic baseline (DC) correction, and a Mel filter bank (STFT: FFT length 2048, hop length 512).

## Raw audio

The raw 60-s WAV recordings are available from the corresponding author upon reasonable request.

## Citation

If you use this dataset, please cite the associated manuscript listed above.
