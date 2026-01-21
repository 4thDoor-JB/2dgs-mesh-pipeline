# 2DGS Mesh Pipeline - Repository Memory

## Project Overview

**Project Name**: 2DGS Mesh Pipeline  
**Version**: 0.1.0  
**License**: MIT (Copyright 2025 Jordon Bennett)  
**Purpose**: High-quality mesh extraction using 2D Gaussian Splatting

This pipeline leverages [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) (Huang et al., SIGGRAPH 2024) to extract meshes with superior geometric accuracy. Unlike traditional 3D Gaussians, 2DGS uses flat disk primitives that naturally align to surfaces, producing cleaner mesh extraction.

**Best For**: Hard surfaces, architectural scans, fine geometric detail

## Repository Structure

```
Gaussian_2DGS/
├── .claude/                    # AI assistant memory (this file)
├── .gitignore                  # Python project gitignore
├── LICENSE                     # MIT License
├── README.md                   # Main project documentation
├── environment.yml             # Conda environment specification
├── pyproject.toml             # Python project metadata & dependencies
├── big_photoset/              # Full image dataset (576 files)
├── big_photoset_subset/       # Subset for testing (58 files)
├── scripts/                   # Empty - reserved for helper scripts
├── src/
│   └── twodgs_pipeline/       # Main package
│       ├── __init__.py        # Package exports
│       ├── cli.py             # CLI interface (510 lines)
│       └── pipeline/          # Core pipeline modules
│           ├── __init__.py    # Module exports
│           ├── config.py      # Configuration system (496 lines)
│           ├── depth_renderer.py    # Depth map rendering (14KB)
│           ├── errors.py      # Custom error types (17KB)
│           ├── mesh_exporter.py     # Mesh export (10KB)
│           ├── mesh_extractor.py    # TSDF extraction (4KB)
│           ├── postprocess.py # Mesh post-processing (11KB)
│           ├── result.py      # Result containers (388 lines)
│           ├── runner.py      # Pipeline orchestrator (516 lines)
│           ├── texture_baker.py     # Texture baking (13KB)
│           └── trainer.py     # 2DGS training (15KB)
└── tests/
    ├── __init__.py
    ├── conftest.py            # Pytest fixtures
    ├── test_config.py         # Configuration tests (191 lines)
    ├── test_integration.py    # Integration tests (6KB)
    └── test_result.py         # Result tests (9KB)
```

## Core Architecture

### Pipeline Stages

The pipeline implements a multi-stage process with checkpoint recovery:

1. **Training** (`PipelineStage.TRAINING`)
   - Optimizes 2D disk-shaped Gaussians on source images
   - Uses custom CUDA rasterizer for speed
   - Checkpoint recovery supported

2. **Rendering** (`PipelineStage.RENDERING`)
   - Generates depth maps from trained model
   - Also renders normal maps and optionally RGB

3. **Extraction** (`PipelineStage.EXTRACTION`)
   - TSDF (Truncated Signed Distance Field) fusion
   - Marching cubes on TSDF volume
   - Produces raw mesh

4. **Post-processing** (`PipelineStage.POSTPROCESS`) - Optional
   - Mesh smoothing
   - Decimation to target face count
   - Cleanup operations

5. **Texture Baking** (`PipelineStage.TEXTURE`) - Optional
   - Projects colors onto extracted mesh
   - UV unwrapping if needed

6. **Export** (`PipelineStage.EXPORT`)
   - Converts to target format (GLB, GLTF, OBJ, PLY, FBX)
   - Coordinate system transformation

### Key Components

#### Configuration System (`config.py`)

Implements hierarchical configuration with multiple sources:

**Quality Presets** (`QualityPreset`):
- `DRAFT`: 7000 iterations, 512 mesh resolution, ~10 min
- `MEDIUM`: 15000 iterations, 768 mesh resolution, ~20 min
- `HIGH`: 30000 iterations, 1024 mesh resolution, ~40 min
- `ULTRA`: 50000 iterations, 2048 mesh resolution, ~90 min

**Configuration Precedence** (lowest to highest):
1. Built-in defaults
2. User config (`~/.twodgs/config.yaml`)
3. Project config (`.twodgs/config.yaml`)
4. Explicit YAML file (`--config` flag)
5. Environment variables (`TWODGS_*`)
6. CLI arguments

**Export Formats** (`ExportFormat`):
- FBX, GLB, GLTF, OBJ, PLY

#### Pipeline Runner (`runner.py`)

**Main Class**: `TwoDGSPipeline`

Features:
- Checkpoint recovery (NFR-012) via `CheckpointState`
- Stage skipping based on completed work
- Callback system for progress reporting
- Dry-run validation mode
- Logging to file and console

**Callbacks**:
- `on_stage_start(stage: str) -> None`
- `on_stage_complete(stage: str, result: StageResult) -> None`
- `on_progress(stage: str, current: int, total: int) -> None`

#### Result System (`result.py`)

**StageResult**: Individual stage outcomes
- success, duration, error, metrics
- start_time, end_time

**PipelineResult**: Complete pipeline results
- Aggregates all stage results
- Quality metrics (PSNR, SSIM, Chamfer distance, F-score)
- Quality grading (A+, A, B, C, D, F)
- Export to JSON and Markdown

**Quality Thresholds**:
```python
QUALITY_THRESHOLDS = {
    "psnr_min": 28.0,       # dB
    "ssim_min": 0.85,
    "chamfer_max": 0.50,    # mm
    "f_score_min": 0.85,
}
```

#### Error Handling (`errors.py`)

Custom exception hierarchy:
- `PipelineError` (base)
  - `COLMAPNotFoundError`
  - `TwoDGSNotFoundError`
  - `InvalidConfigError`
  - `DependencyMissingError`
  - `TrainingDivergenceError`
  - `CheckpointCorruptedError`
  - `CheckpointNotFoundError`
  - `RenderingFailedError`
  - `EmptyMeshError`
  - `MeshExtractionFailedError`
  - `ExportFailedError`
  - `CUDAOutOfMemoryError`
  - `CUDANotAvailableError`
  - `InsufficientVRAMError`

Utilities:
- `detect_oom_risk(preset: str) -> Optional[str]`
- `get_gpu_info() -> Dict[str, Any]`
- `recommend_preset_for_vram(vram_gb: float) -> str`

### CLI Interface (`cli.py`)

Command-line interface using Click framework.

**Commands**:
- `run`: Run full pipeline (train → render → extract → export)
- `full`: Full pipeline including COLMAP (images → mesh)
- `train`: Train 2DGS model only
- `render`: Render depth/normal maps from trained model
- `extract`: Extract mesh from rendered depth maps
- `export`: Export mesh to various formats
- `postprocess`: Post-process mesh (smooth, decimate)
- `status`: Check system status and GPU info
- `init`: Generate template configuration file
- `info`: Show information about a pipeline output directory

**Common Options**:
- `--colmap, -c`: Path to COLMAP data
- `--output, -o`: Output directory
- `--quality, -q`: Quality preset (draft/medium/high/ultra)
- `--config`: YAML config file
- `--gpu`: GPU device ID
- `--verbose, -v`: Verbose output
- `--dry-run`: Validate without running

**Example Usage**:
```bash
# From COLMAP data
2dgs-pipeline run --colmap ./colmap_data/ --output ./output/ --quality high

# Full pipeline from images
2dgs-pipeline full --images ./my_scan/ --output ./output/ --quality high

# Check system status
2dgs-pipeline status
```

## Python API

```python
from twodgs_pipeline import TwoDGSPipeline, PipelineConfig, QualityPreset

config = PipelineConfig(
    colmap_path="./colmap_data",
    output_path="./output",
    quality="high"
)

pipeline = TwoDGSPipeline(config)
result = pipeline.run()

print(f"Mesh: {result.mesh_path}")
print(f"Quality Grade: {result.get_quality_grade()}")
```

## Dependencies

### Core Requirements
- Python 3.9+
- PyTorch 2.0+ with CUDA 11.8+
- COLMAP (for full pipeline)
- GPU with 12GB+ VRAM recommended

### Python Packages
From `environment.yml`:
- pytorch=2.1, torchvision, pytorch-cuda=11.8
- numpy, scipy, pillow, tqdm, click, pyyaml
- cmake, ninja (for building extensions)

From `pyproject.toml`:
- plyfile, trimesh, opencv-python, open3d
- lpips, tensorboard

### Development
- pytest, pytest-cov, black, ruff

### External Dependencies
Must be installed separately:
- 2D Gaussian Splatting implementation
  - Custom CUDA extensions: diff-surfel-rasterization, simple-knn
  - Typically in submodules/

## Key Concepts

### 2D vs 3D Gaussian Splatting

**2DGS Pipeline** (this project):
- Primitive type: 2D disks
- Surface alignment: Native
- Sharp edges: Better
- Training time: Longer
- Best for: Architecture, hard surfaces

**3DGS/SuGaR**:
- Primitive type: 3D spheroids
- Surface alignment: Learned
- Organic shapes: Better
- Training time: Shorter
- Best for: Organic, general purpose

### TSDF Fusion

The key difference from 3DGS: 2D Gaussians are inherently surface-aligned, so TSDF (Truncated Signed Distance Field) fusion produces much cleaner results.

Process:
1. Render depth maps from multiple viewpoints
2. Fuse into volumetric TSDF representation
3. Extract mesh via Marching Cubes

### Coordinate Systems

Supports transformation to multiple coordinate systems via `MeshExporter`:
- COLMAP (default)
- Blender
- Unity
- Unreal Engine

## Testing

Test suite in `tests/`:
- `test_config.py`: Configuration system tests
  - Quality presets
  - Parameter overrides
  - YAML configuration
  - Path handling
  - Default values
- `test_integration.py`: Integration tests
- `test_result.py`: Result system tests

Run with: `pytest tests/`

## Related Projects

From README:
- [Splat Texture Baker](../Gaussian_texture) - Bake splat visuals to textures
- [SuGaR Pipeline Wrapper](../Gaussian_sugar) - Alternative mesh extraction

## Recent Development

From conversation history (conv 5eb29da7):
- Setting up SuGaR Pipeline (related project)
- Fixed import and path issues
- Working with COLMAP and CUDA extensions
- Running on `big_photoset` subset

## Current State

**Datasets**:
- `big_photoset/`: 576 files
- `big_photoset_subset/`: 58 files (for testing)

**Package Structure**: Well-organized with clear separation of concerns
- Configuration layer
- Pipeline orchestration
- Individual stage implementations
- Result tracking and reporting
- Comprehensive error handling

**CLI**: Feature-complete with multiple commands and extensive options

**Testing**: Unit tests for core components

**Documentation**: Comprehensive README with examples and comparisons

## Development Notes

### Important Files to Understand
1. `config.py`: Configuration system is central to the pipeline
2. `runner.py`: Orchestrates all stages, handles checkpoints
3. `result.py`: Tracks quality metrics and results
4. `cli.py`: User-facing interface
5. `errors.py`: Error handling and GPU utilities

### Configuration Philosophy
The project uses a hierarchical configuration system allowing configuration at multiple levels. This provides flexibility for different use cases (quick testing, production runs, etc.)

### Quality-First Design
Built-in quality metrics (PSNR, SSIM) and grading system help users assess output quality automatically.

### Checkpoint Recovery
Pipeline can resume from any stage, saving time during development and allowing recovery from failures.

### GPU Management
Includes utilities to detect OOM risk and recommend appropriate quality presets based on available VRAM.
