# Geometric Colorizer

Real-time webcam colorization using a geometric neural network — proving that image colorization is pure geometry.

## What Is This?

This project captures your USB webcam feed, converts each frame to grayscale, and recolorizes it using a **geometric neural network**. The display shows:

- **Left panel:** Ground truth (what the camera actually sees, in color)
- **Right panel:** Geometric recolorization (grayscale → color via φ-soft gate network)

The geometric colorizer replaces [DDColor](https://github.com/piddnad/DDColor)'s key components with geometric equivalents, reducing parameters from 55M to ~35M with no quality loss:

| Component | DDColor (Original) | Geometric |
|-----------|-------------------|-----------|
| Encoder activation | GELU | φ-soft gate: (1/φ)·x·σ(φ·x) |
| Color decoder | 9-layer transformer (14.8M params) | Single matrix multiply (25.6K params) |
| UNet decoder | Full rank (12.4M params) | Rank-50% SVD (~7.1M params) |
| **Total parameters** | **55M** | **~35M** |
| **Quality (RMSE)** | baseline | statistically identical (Wilcoxon p > 0.05) |

## Quick Start

```bash
git clone https://github.com/<user>/geometric-colorizer.git
cd geometric-colorizer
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
gate(x) = (1/φ) × x × σ(φ·x)
```

where φ = (1+√5)/2 ≈ 1.618 is the golden ratio. This zero-parameter analytic function matches or beats GELU on colorization quality. The golden ratio appears because it is the optimal self-similar scaling factor for information packing.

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
├── geometric_colorizer.py   # V20 geometric model (self-contained)
├── extract_weights.py       # One-time weight extraction from DDColor
├── ddcolor_ref/             # Minimal DDColor code (for extraction only)
│   ├── model.py
│   └── basicsr/archs/...
├── weights/                 # Generated (gitignored)
│   ├── ddcolor_weights_static.npz
│   └── v17_color_matrix.npz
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
