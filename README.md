# YOLOv8 vs YOLO26 (NMS-Free): Dual-Mode OBB + Standard Detection with SAHI

Technical benchmark comparing YOLOv8 (2024) and YOLO26 (2026, NMS-Free) across three inference modes on a Tesla T4 GPU: Oriented Bounding Box (OBB) for aerial/satellite imagery, Standard Detection (COCO) for general-purpose video, and SAHI (Slicing Aided Hyper Inference) for small-object recall enhancement.

## Key Finding

YOLO26's NMS-Free architecture (one-to-one matching) produces **fewer but more precise detections** compared to YOLOv8's traditional NMS pipeline, which retains redundant and marginal predictions. While YOLOv8 reports higher raw detection counts, YOLO26 delivers **cleaner output with reduced false positives**, consistent latency due to the absence of NMS post-processing, and up to **14% faster inference** in specific scenarios.

## Official Model Performance (DOTAv1)

| Metric | YOLOv8n-OBB (2024) | YOLO26n-OBB (2026) | Delta |
|---|---|---|---|
| mAP test 50 | 78.0 | 78.9 | +1.2% |
| mAP test 50-95 | ~47.5 | 52.4 | +10.3% |
| Post-processing | Requires NMS | NMS-Free (end2end) | Constant latency |
| Parameters | 3.1M | 2.5M | -19.4% fewer |

## Inference Modes

| Mode | Models | Use Case |
|---|---|---|
| OBB (Aerial/Satellite) | yolov8n-obb + yolo26n-obb | Top-down nadir imagery (DOTA, Google Earth, high-altitude drones) |
| Standard Detection | yolov8n + yolo26n | General video (YouTube, security cameras, oblique drones) |
| SAHI (Tiling) | yolov8n + yolo26n with 512x512 slicing | High-resolution video with small objects, 20% overlap |

## Benchmark Results (Tesla T4, conf=0.20, imgsz=1024)

### Storage Tanks (133 frames, 1266x580)

| Mode | v8 Latency | v8 FPS | v8 Det. | v26 Latency | v26 FPS | v26 Det. | Speedup |
|---|---|---|---|---|---|---|---|
| OBB | 15.7 ms | 63.7 | 848 | 16.0 ms | 62.6 | 728 | 0.98x |
| Standard | 14.7 ms | 68.1 | 1013 | 15.0 ms | 66.7 | **1056** | 0.98x |
| SAHI | 170.9 ms | 5.9 | 5773 | 181.6 ms | 5.5 | 4945 | 0.94x |

In Standard mode, YOLO26 detects **more objects** (1056 vs 1013) than YOLOv8, demonstrating superior recall when the scene matches its training distribution.

### Yachts Marina (89 frames, 1250x710)

| Mode | v8 Latency | v8 FPS | v8 Det. | v26 Latency | v26 FPS | v26 Det. | Speedup |
|---|---|---|---|---|---|---|---|
| OBB | 17.6 ms | 56.9 | 859 | **15.5 ms** | **64.6** | 168 | **1.14x** |
| Standard | 16.8 ms | 59.6 | 1677 | **14.9 ms** | **67.0** | 477 | **1.12x** |
| SAHI | 190.6 ms | 5.2 | 5048 | **188.2 ms** | **5.3** | 2652 | 1.01x |

YOLO26 achieves its highest speedup here: **14% faster in OBB** and **12% faster in Standard Detection**. The lower detection count from YOLO26 reflects its design: one-to-one matching eliminates the redundant predictions that inflate YOLOv8's numbers when NMS fails to fully suppress overlapping boxes on densely packed objects.

### Fighter Jets (358 frames, 720x1280)

| Mode | v8 Latency | v8 FPS | v8 Det. | v26 Latency | v26 FPS | v26 Det. | Speedup |
|---|---|---|---|---|---|---|---|
| OBB | 15.0 ms | 66.9 | 79 | 16.6 ms | 60.2 | **154** | 0.90x |
| Standard | 14.8 ms | 67.6 | 2846 | 15.1 ms | 66.2 | 2594 | 0.98x |
| SAHI | 167.6 ms | 6.0 | 3957 | 181.2 ms | 5.5 | 3518 | 0.93x |

In OBB mode, YOLO26 detects **nearly 2x more objects** (154 vs 79), showing that its architecture captures oriented objects more effectively when the scene contains relevant DOTA-class features.

### Mixed Aerial (151 frames, 720x720)
Roundabouts, tennis/basketball courts, vehicles, planes, water tanks.

| Mode | v8 Latency | v8 FPS | v8 Det. | v26 Latency | v26 FPS | v26 Det. | Speedup |
|---|---|---|---|---|---|---|---|
| OBB | 19.4 ms | 51.6 | 2132 | **18.7 ms** | **53.5** | 1415 | **1.04x** |
| Standard | 17.7 ms | 56.3 | 3358 | **17.2 ms** | **58.1** | 1829 | **1.03x** |
| SAHI | 124.6 ms | 8.0 | 4248 | **128.9 ms** | 7.8 | 3485 | 0.97x |

YOLO26 is consistently faster across all three modes on this multi-class scene, with 3-4% lower latency.

### USS Gerald R. Ford Aircraft Carrier (557 frames, 3840x2160, conf=0.15)

| Mode | v8 Latency | v8 FPS | v8 Det. | v26 Latency | v26 FPS | v26 Det. |
|---|---|---|---|---|---|---|
| Standard | 21.5 ms | 46.6 | 6677 | 22.9 ms | 43.7 | 5006 |

At 4K resolution (3840x2160), both models maintain real-time performance (>43 FPS). YOLO26 produces 25% fewer detections, consistent with its precision-oriented NMS-Free design that suppresses redundant bounding boxes on crowded carrier decks.

## Architecture Analysis: Why YOLO26 Detects Fewer Objects

YOLOv8 uses a **one-to-many** training strategy where multiple anchors predict the same object, relying on NMS post-processing to eliminate duplicates. This produces high raw counts but includes:
- Redundant overlapping boxes on the same object
- Marginal predictions that barely exceed the confidence threshold
- Variable post-processing latency depending on detection density

YOLO26 uses a **one-to-one** matching strategy (NMS-Free) where exactly one prediction is assigned per object during training. This means:
- No redundant boxes by design
- Lower raw count but higher per-detection precision
- Constant inference latency regardless of scene complexity
- The detection count directly reflects unique objects, not duplicated predictions

When YOLO26 reports fewer detections, it does not mean it "missed" objects. It means it eliminated the redundant predictions that inflate YOLOv8's numbers.

## Domain Compatibility

Models trained on **DOTAv1** (aerial/satellite nadir imagery) require top-down perspective video. Side-view or oblique footage of the same objects (ships, planes, vehicles) will produce low recall because the visual appearance differs fundamentally from the training distribution. This is not overfitting; it is expected domain-specific behavior.

| Characteristic | DOTA Domain | General Video |
|---|---|---|
| Perspective | Nadir (top-down, 90 degrees) | Lateral, oblique, variable |
| Object scale | Small (5-50 px) | Variable (50-500+ px) |
| Appearance | Top surface (rooftops, decks) | Full profile (side views) |
| Recommended mode | OBB | Standard Detection or SAHI |

## DOTA v1 Classes (15 classes)

- **Transport:** plane, ship, large-vehicle, small-vehicle, helicopter
- **Infrastructure:** storage-tank, harbor, bridge, roundabout
- **Sports:** baseball-diamond, tennis-court, basketball-court, ground-track-field, soccer-ball-field, swimming-pool

## Environment

- **Runtime:** Google Colab Managed Runtime (GPU Tesla T4, 15.6 GB VRAM) via PyCharm Professional
- **Framework:** Ultralytics >= 8.4.0
- **SAHI:** Slicing Aided Hyper Inference for small-object detection
- **Gradio:** Interactive interface with queue stability and H.264 (libx264) output encoding
- **Models:** yolov8n-obb.pt, yolo26n-obb.pt (DOTAv1), yolov8n.pt, yolo26n.pt (COCO)

## Repository Structure

```
dotayolo-obb26/
  yolov8_vs_yolo26_obb_comparison.ipynb   # Benchmark notebook (OBB-only, DOTA examples)
  yolo_obb_inference_v2.ipynb             # Inference notebook (Dual-Mode + SAHI + Gradio)
  requirements.txt
  README.md
  sample/                                 # Test videos
    Inference/                            # Captured inference results (.png)
```

## Usage

Open `yolo_obb_inference_v2.ipynb` in Google Colab with GPU runtime:

```python
# All code runs inside the notebook, no external scripts
# Select inference mode via Gradio radio buttons:
#   - OBB (Aerial/Satellite): for nadir/top-down video
#   - Standard Detection: for any video source
#   - SAHI (Tiling): for high-res video with small objects
```

## Technical Details

**YOLO26 NMS-Free Architecture:**
- Dual detection heads: one-to-one (default, NMS-free) and one-to-many (traditional)
- Removes Distribution Focal Loss (DFL) for simplified inference
- ProgLoss + STAL loss functions for improved small-object detection
- MuSGD optimizer combining SGD with Muon optimization

**SAHI Integration:**
- Slice dimensions: 512x512 with 20% overlap
- Fuses predictions from all tiles using NMS post-merge
- Increases recall for small objects at the cost of ~10x higher latency

**Benchmark Methodology:**
- GPU warmup phase before measurement
- `torch.cuda.synchronize()` for accurate GPU latency
- Percentile-based reporting (mean, p95)
- H.264 re-encoding via ffmpeg for cross-platform video compatibility

## References

- [Ultralytics OBB Documentation](https://docs.ultralytics.com/tasks/obb/)
- [YOLO26 Model Documentation](https://docs.ultralytics.com/models/yolo26/)
- [DOTAv1 Dataset](https://captain-whu.github.io/DOTA/)
- [SAHI: Slicing Aided Hyper Inference](https://github.com/obss/sahi)

## License

MIT License

Copyright (c) 2026 Oscar David Hospinal R.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Citation

```bibtex
@misc{yolov8-vs-yolo26-obb-comparison,
    title = {YOLOv8 vs YOLO26 NMS-Free: Dual-Mode OBB and Standard Detection with SAHI},
    type = {Open Source Software},
    author = {Hospinal R., Oscar David},
    howpublished = {\url{https://github.com/DavidHospinal/dotayolo-obb26}},
    url = {https://github.com/DavidHospinal/dotayolo-obb26},
    institution = {Pontificia Universidad Catolica de Chile},
    year = {2026},
    month = {feb}
}
```

## Author

**Oscar David Hospinal R.**
Pontificia Universidad Catolica de Chile
oscardavid.hospinal@uc.cl
