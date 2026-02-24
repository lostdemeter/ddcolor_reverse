#!/usr/bin/env python3
"""
Extract DDColor weights for the Geometric Colorizer.

Downloads the DDColor model from HuggingFace and extracts:
  All encoder/decoder weights → weights/ddcolor_weights_static.npz (~204 MB)

Note: The V17 color matrix (v17_color_matrix.npz) is bundled in the repo —
it is a discovery artifact, not a model weight.

This script only needs to be run ONCE. Subsequent runs of colorize.py
will use the cached weight files.

The color matrix replaces DDColor's 9-layer transformer decoder (14.8M params)
with a single 256×256 matrix multiply (25.6K params) — discovered by running
the full transformer on calibration data and observing it converges to a
rank-1 linear map.

License: GPL-3.0-or-later
"""

import sys
import os
import numpy as np
import torch
from pathlib import Path

WEIGHTS_DIR = Path('weights')


def download_and_load_ddcolor():
    """Download DDColor from HuggingFace and return the model."""
    from huggingface_hub import PyTorchModelHubMixin

    # Add ddcolor_ref to path for model definition
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ddcolor_ref.model import DDColor

    class DDColorHF(DDColor, PyTorchModelHubMixin):
        def __init__(self, config=None, **kwargs):
            if isinstance(config, dict):
                kwargs = {**config, **kwargs}
            super().__init__(**kwargs)

    print("Downloading DDColor model from HuggingFace (~200 MB)...")
    print("  (This only happens once — weights are cached for future runs)")
    model = DDColorHF.from_pretrained('piddnad/ddcolor_paper_tiny')
    model.eval()
    print("  Download complete.")
    return model


def extract_all_weights(model):
    """Extract all parameters and buffers to a dict.

    DDColor uses spectral norm on several conv layers, which stores weights
    as (weight_orig, weight_u, weight_v) instead of plain weight. The
    effective weight at runtime is weight_orig / sigma, where
    sigma = u^T @ W_2d @ v (the largest singular value estimate).

    We trigger the spectral norm hooks by running a forward pass, then
    read the computed .weight attribute from each module to get the
    properly normalized weights.
    """
    print("Extracting all weights...")

    model.eval()
    device = next(model.parameters()).device

    # Run a full forward pass to trigger all spectral norm hooks
    with torch.no_grad():
        dummy = torch.randn(1, 3, 256, 256).to(device)
        model(dummy)

    # Now collect weights: for spectral-normed modules, .weight is the
    # hook-applied (normalized) weight, which is what we want.
    weights = {}
    for name, module in model.named_modules():
        # Check if this module has spectral norm applied
        if hasattr(module, 'weight_orig'):
            # The hook has set module.weight = weight_orig / sigma
            weights[name + '.weight'] = module.weight.detach().cpu().numpy()
            # Also grab bias if present
            if hasattr(module, 'bias') and module.bias is not None:
                weights[name + '.bias'] = module.bias.detach().cpu().numpy()

    # Collect all other parameters and buffers NOT already captured
    sn_count = len(weights)
    consumed_prefixes = set(weights.keys())

    for pname, param in model.named_parameters():
        # Skip spectral norm internals (weight_orig, already captured as .weight)
        if pname.endswith('.weight_orig'):
            continue
        if pname in consumed_prefixes:
            continue
        weights[pname] = param.detach().cpu().numpy()

    for bname, buf in model.named_buffers():
        # Skip spectral norm vectors (weight_u, weight_v)
        if bname.endswith('_u') or bname.endswith('_v'):
            continue
        if bname in consumed_prefixes:
            continue
        weights[bname] = buf.detach().cpu().numpy()

    print(f"  {len(weights)} tensors ({sn_count} spectral-norm weights properly normalized)")
    return weights


def main():
    WEIGHTS_DIR.mkdir(exist_ok=True)

    weights_path = WEIGHTS_DIR / 'ddcolor_weights_static.npz'

    if weights_path.exists():
        print(f"Weight file already exists: {weights_path} ({weights_path.stat().st_size / 1e6:.1f} MB)")
        print("To re-extract, delete this file and run again.")
        return

    # Download model
    model = download_and_load_ddcolor()

    # Extract all weights
    weights = extract_all_weights(model)
    print(f"  Saving {len(weights)} weight tensors to {weights_path}...")
    np.savez_compressed(str(weights_path), **weights)
    print(f"  Saved ({weights_path.stat().st_size / 1e6:.1f} MB)")

    print()
    print("Weight extraction complete!")
    print(f"You can now run: python colorize.py")


if __name__ == '__main__':
    main()
