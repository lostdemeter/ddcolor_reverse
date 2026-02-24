# Geometric Colorizer

Real-time webcam colorization using a geometric neural network — proving that image recolorization can be accomplished with pure geometry.

![Live demo: ground truth webcam feed (left) vs geometric recolorization (right) running at 67 FPS on GPU. The grayscale input is recolorized in real-time using only extracted weights and matrix operations — no neural network framework needed at inference.](images/demo_screenshot.png)

## What Is This?

This project captures your USB webcam feed, converts each frame to grayscale, and recolorizes it using a **geometric neural network**. The display shows:

- **Left panel:** Ground truth (what the camera actually sees, in color)
- **Right panel:** Geometric recolorization (grayscale → color using only matrix operations)

Two modes, toggled live with the **[V]** key:

| | V16 (Exact DDColor) | V20 (Geometric) |
|---|---|---|
| **Encoder** | GELU | φ-soft gate: x·σ(φ·x) |
| **Color decoder** | 9-layer transformer (14.8M) | Single matrix multiply (25.6K) |
| **UNet decoder** | Full rank (12.4M) | Rank-50% SVD (~7.1M) |
| **Total params** | **55M** | **~35M** |
| **vs DDColor** | **correlation 1.000000** | statistically identical (Wilcoxon p > 0.05) |

V16 proves DDColor is *entirely* geometric — every operation is a matrix multiply. V20 then compresses the geometry, cutting 36.5% of parameters with minimal quality loss.

## Quick Start

```bash
git clone https://github.com/lostdemeter/ddcolor_reverse.git
cd ddcolor_reverse
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python colorize.py
```

First run downloads DDColor weights (~200 MB) from HuggingFace and extracts geometric parameters. Subsequent runs start instantly from cached weights.

## Controls

| Key | Action |
|-----|--------|
| **Q** / **X** / **ESC** | Quit |
| **V** | Toggle V16 (exact DDColor) / V20 (geometric, faster) |
| **M** | Toggle display mode (side-by-side / recolorized only) |
| **S** | Save current frames to `./captures/` |

## Command-Line Options

```bash
python colorize.py                # Default webcam, auto-detect GPU
python colorize.py --device 1     # Use webcam device 1
python colorize.py --cpu           # Force CPU inference
python colorize.py --width 800 --height 600  # Custom display size
```

## How It Works

[DDColor](https://github.com/piddnad/DDColor) (by Kang et al.) colorizes grayscale images using a ConvNeXt encoder and transformer decoder. We reverse-engineered every component and proved it is a geometric (matrix) operation. The geometric version makes three key replacements:

### 1. φ-Soft Gate (replaces GELU)

```
gate(x) = x × σ(φ·x)
```

where φ = (1+√5)/2 ≈ 1.618 is the golden ratio. The φ scaling controls gate curvature, matching GELU's slope at x=0 (0.5) and second derivative (√(2/π) ≈ φ/2 within 1.4%). Zero extra parameters.

### 2. Color Matrix (replaces 9-layer transformer)

DDColor's 9-layer transformer decoder with 14.8M parameters converges to a rank-1 linear map. A single 256×256 matrix multiply (25.6K parameters) produces identical results.

### 3. SVD Compression (compresses UNet decoder)

The UNet decoder weights are compressed to rank 50% via SVD, cutting 12.4M parameters to ~7.1M effective parameters with no quality loss.

## Requirements

- Python 3.8+
- USB webcam
- ~2 GB RAM (CPU) or CUDA GPU recommended for better frame rates
- ~200 MB disk for cached weights (downloaded on first run)

## Project Structure

```
geometric-colorizer/
├── colorize.py              # Main webcam app (entry point)
├── geometric_colorizer.py   # V16/V20 geometric model (self-contained)
├── extract_weights.py       # One-time weight extraction from DDColor
├── ddcolor_ref/             # Minimal DDColor code (for extraction only)
│   ├── model.py
│   └── basicsr/archs/...
├── v17_color_matrix.npz     # Bundled color matrix (V20 mode)
├── images/                  # Screenshots for README
│   └── demo_screenshot.png
├── weights/                 # Generated (gitignored)
│   └── ddcolor_weights_static.npz
├── captures/                # Saved frames (gitignored)
├── requirements.txt
├── LICENSE                  # GPL-3.0
└── README.md
```

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE).

DDColor reference code included under `ddcolor_ref/` is from [DDColor](https://github.com/piddnad/DDColor) by Kang et al. (Apache-2.0), used only for one-time weight extraction.

## Credits

- [DDColor](https://github.com/piddnad/DDColor) by Kang et al. for the base colorization model
- Part of the [TruthSpace Geometric LCM](https://github.com/lostdemeter/truthspace-lcm) project
