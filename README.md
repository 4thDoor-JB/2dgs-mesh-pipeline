# 2DGS Mesh Pipeline

**High-quality mesh extraction using 2D Gaussian Splatting.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

This pipeline leverages [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) (Huang et al., SIGGRAPH 2024) to extract meshes with superior geometric accuracy. Unlike traditional 3D Gaussians, 2DGS uses flat disk primitives that naturally align to surfaces, producing cleaner mesh extraction.

**Best For**: Hard surfaces, architectural scans, fine geometric detail

## Features

- 🎯 **Surface-aligned primitives**: 2D Gaussians produce cleaner geometry than 3DGS
- 📐 **TSDF fusion**: High-quality mesh extraction from depth renders
- 🔧 **Configurable quality**: From draft to ultra-high resolution
- ⚡ **CUDA optimized**: Custom rasterizer for speed

## Installation

```bash
# Clone with submodules
git clone --recursive https://github.com/yourusername/2dgs-mesh-pipeline.git
cd 2dgs-mesh-pipeline

# Create environment
conda env create -f environment.yml
conda activate 2dgs-pipeline

# Build CUDA extensions
pip install submodules/diff-surfel-rasterization
pip install submodules/simple-knn
```

## Quick Start

```bash
# From COLMAP data
2dgs-pipeline run \
    --colmap ./colmap_data/ \
    --output ./output/ \
    --mesh-res 1024

# Full pipeline from images
2dgs-pipeline full \
    --images ./my_scan/ \
    --output ./output/ \
    --quality high
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `run` | Train 2DGS and extract mesh |
| `full` | Full pipeline (COLMAP → mesh) |
| `train` | Train 2DGS only |
| `extract` | Extract mesh from trained model |
| `render` | Render depth/normal maps |

## Quality Presets

| Preset | Iterations | Mesh Resolution | Texture | Time |
|--------|-----------|-----------------|---------|------|
| `draft` | 7000 | 512 | 1024px | ~10 min |
| `medium` | 15000 | 768 | 2048px | ~20 min |
| `high` | 30000 | 1024 | 4096px | ~40 min |
| `ultra` | 50000 | 2048 | 4096px | ~90 min |

## Requirements

- Python 3.9+
- CUDA 11.8+ with compatible GPU (12GB+ VRAM recommended)
- COLMAP (for full pipeline)

## How It Works

1. **Train 2DGS**: Optimizes 2D disk-shaped Gaussians on source images
2. **Render depth**: Generates depth maps from trained model
3. **TSDF fusion**: Fuses depth maps into volumetric representation
4. **Mesh extraction**: Marching cubes on TSDF volume
5. **Texture baking**: Projects colors onto extracted mesh

The key difference from 3DGS: 2D Gaussians are inherently surface-aligned, so TSDF fusion produces much cleaner results.

## Python API

```python
from twodgs_pipeline import TwoDGSPipeline, PipelineConfig

config = PipelineConfig(
    colmap_path="./colmap_data",
    output_path="./output",
    quality="high"
)

pipeline = TwoDGSPipeline(config)
result = pipeline.run()

print(f"Mesh: {result.mesh_path}")
print(f"Quality - PSNR: {result.psnr:.2f} dB")
```

## Comparison with SuGaR

| Aspect | 2DGS Pipeline | SuGaR |
|--------|---------------|-------|
| Primitive type | 2D disks | 3D spheroids |
| Surface alignment | Native | Learned |
| Sharp edges | Better | Good |
| Organic shapes | Good | Better |
| Training time | Longer | Shorter |
| Best use case | Architecture, hard surfaces | Organic, general purpose |

## License

MIT License - see [LICENSE](LICENSE) for details.

## Credits

- [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) by Huang et al. (SIGGRAPH 2024)

## Related Projects

- [Splat Texture Baker](../Gaussian_texture) - Bake splat visuals to textures
- [SuGaR Pipeline Wrapper](../Gaussian_sugar) - Alternative mesh extraction
