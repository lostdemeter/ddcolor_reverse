#!/usr/bin/env python3
"""
Geometric Colorizer — Real-Time Webcam Colorization

Captures your USB webcam feed, converts each frame to grayscale, and
recolorizes it using a geometric neural network. Displays the original
color feed side-by-side with the geometric recolorization.

Usage:
    python colorize.py              # Default webcam (device 0)
    python colorize.py --device 1   # Specific webcam device
    python colorize.py --cpu        # Force CPU (default: auto-detect GPU)

Controls:
    Q / X / ESC  — Quit
    S            — Save current frame pair to ./captures/
    M            — Toggle display mode (side-by-side / recolorized only)
    V            — Toggle V16 (exact DDColor) / V20 (geometric, faster)

First run automatically downloads DDColor weights (~200 MB) and extracts
geometric parameters. Subsequent runs start instantly from cached weights.

License: GPL-3.0-or-later
Part of the TruthSpace Geometric LCM project.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def ensure_weights():
    """Check for extracted weights; run extraction if missing."""
    weights_dir = Path('weights')
    weights_path = weights_dir / 'ddcolor_weights_static.npz'

    if weights_path.exists():
        return True

    print("=" * 60)
    print("First run: extracting geometric weights from DDColor")
    print("=" * 60)
    print()

    import extract_weights
    extract_weights.main()

    if not weights_path.exists():
        print("\nERROR: Weight extraction failed.")
        print("Try running manually: python extract_weights.py")
        return False

    print()
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Geometric Colorizer — Real-Time Webcam Colorization')
    parser.add_argument('--device', type=int, default=0,
                        help='Webcam device index (default: 0)')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU inference')
    parser.add_argument('--width', type=int, default=640,
                        help='Display width per panel (default: 640)')
    parser.add_argument('--height', type=int, default=480,
                        help='Display height per panel (default: 480)')
    args = parser.parse_args()

    # Ensure weights exist
    if not ensure_weights():
        sys.exit(1)

    # Load model
    from geometric_colorizer import GeometricColorizer
    device = 'cpu' if args.cpu else None
    model = GeometricColorizer(weights_dir='weights', mode='v16', device=device)
    model_mode = 'v16'

    # Open webcam
    print(f"\nOpening webcam (device {args.device})...")
    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        print(f"ERROR: Could not open webcam device {args.device}")
        print("  Make sure a USB webcam is connected.")
        print("  Try a different device index: python colorize.py --device 1")
        sys.exit(1)

    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Camera resolution: {actual_w}×{actual_h}")

    # Display state
    display_mode = 0  # 0 = side-by-side, 1 = recolorized only
    mode_names = ['Side-by-Side', 'Recolorized Only']
    frame_times = []
    captures_dir = Path('captures')

    window_name = 'Geometric Colorizer'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print()
    print("=" * 60)
    print("  Geometric Colorizer — Live")
    print("  Controls: [Q/X/ESC] Quit  [V] V16/V20  [M] Mode  [S] Save")
    print("=" * 60)
    print()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame, retrying...")
                time.sleep(0.1)
                continue

            # Resize for display
            display_frame = cv2.resize(frame, (args.width, args.height))

            # Colorize
            t0 = time.time()
            colorized = model.colorize(display_frame)
            t1 = time.time()

            frame_times.append(t1 - t0)
            if len(frame_times) > 30:
                frame_times.pop(0)
            fps = 1.0 / (sum(frame_times) / len(frame_times)) if frame_times else 0

            # Build display
            if display_mode == 0:
                # Side-by-side: ground truth | geometric
                display = np.hstack([display_frame, colorized])
            else:
                # Recolorized only
                display = colorized

            # Overlay text
            overlay_h = display.shape[0]
            overlay_w = display.shape[1]

            # FPS counter (top-left)
            cv2.putText(display, f'{fps:.1f} FPS', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            # Model info (top-right)
            if model_mode == 'v16':
                info_text = 'V16 Exact DDColor (~55M params)'
            else:
                info_text = 'V20 Geometric (~35M params)'
            text_size = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.putText(display, info_text, (overlay_w - text_size[0] - 10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

            # Mode indicator (bottom-left)
            cv2.putText(display, f'Mode: {mode_names[display_mode]}', (10, overlay_h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

            # Controls (bottom-left)
            cv2.putText(display, '[Q] Quit  [V] V16/V20  [M] Mode  [S] Save', (10, overlay_h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

            # Panel labels in side-by-side mode
            if display_mode == 0:
                cv2.putText(display, 'Ground Truth', (10, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(display, 'Geometric Color', (args.width + 10, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(window_name, display)

            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), ord('Q'), ord('x'), ord('X'), 27):  # Q, X, ESC
                break

            elif key in (ord('m'), ord('M')):
                display_mode = (display_mode + 1) % len(mode_names)
                print(f"  Display mode: {mode_names[display_mode]}")

            elif key in (ord('v'), ord('V')):
                model_mode = 'v20' if model_mode == 'v16' else 'v16'
                model.set_mode(model_mode)
                frame_times.clear()
                print(f"  Model: {model_mode.upper()}")

            elif key in (ord('s'), ord('S')):
                captures_dir.mkdir(exist_ok=True)
                timestamp = time.strftime('%Y%m%d_%H%M%S')
                cv2.imwrite(str(captures_dir / f'{timestamp}_original.png'), display_frame)
                cv2.imwrite(str(captures_dir / f'{timestamp}_colorized.png'), colorized)
                if display_mode == 0:
                    cv2.imwrite(str(captures_dir / f'{timestamp}_sidebyside.png'), display)
                print(f"  Saved frames to {captures_dir}/{timestamp}_*.png")

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == '__main__':
    main()
