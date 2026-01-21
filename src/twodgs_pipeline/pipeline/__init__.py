"""Pipeline module for 2DGS mesh extraction.

This module provides all pipeline components:
- Configuration and presets
- Pipeline orchestration
- Training, rendering, extraction stages
- Post-processing and texture baking
- Export to various formats
- Custom error handling
"""

from .config import PipelineConfig, QualityPreset, ExportFormat, QUALITY_CONFIGS
from .runner import TwoDGSPipeline
from .result import PipelineResult, StageResult, compute_psnr, compute_ssim, QUALITY_THRESHOLDS
from .runner import PipelineStage, CheckpointState
from .trainer import TwoDGSTrainer
from .mesh_extractor import TSDFMeshExtractor
from .depth_renderer import DepthRenderer

# New modules from 12-agent swarm
from .postprocess import MeshPostProcessor, quick_clean
from .texture_baker import TextureBaker, bake_texture
from .mesh_exporter import MeshExporter, CoordinateSystem, export_mesh
from .errors import (
    PipelineError,
    COLMAPNotFoundError,
    TwoDGSNotFoundError,
    InvalidConfigError,
    DependencyMissingError,
    TrainingDivergenceError,
    CheckpointCorruptedError,
    CheckpointNotFoundError,
    RenderingFailedError,
    EmptyMeshError,
    MeshExtractionFailedError,
    ExportFailedError,
    CUDAOutOfMemoryError,
    CUDANotAvailableError,
    InsufficientVRAMError,
    detect_oom_risk,
    get_gpu_info,
    recommend_preset_for_vram,
)

__all__ = [
    # Configuration
    "PipelineConfig",
    "QualityPreset",
    "ExportFormat",
    "QUALITY_CONFIGS",

    # Pipeline
    "TwoDGSPipeline",

    # Results
    "PipelineResult",
    "StageResult",
    "compute_psnr",
    "compute_ssim",
    "QUALITY_THRESHOLDS",
    "PipelineStage",
    "CheckpointState",

    # Stages
    "TwoDGSTrainer",
    "DepthRenderer",
    "TSDFMeshExtractor",

    # New modules
    "MeshPostProcessor",
    "quick_clean",
    "TextureBaker",
    "bake_texture",
    "MeshExporter",
    "CoordinateSystem",
    "export_mesh",

    # Errors
    "PipelineError",
    "COLMAPNotFoundError",
    "TwoDGSNotFoundError",
    "InvalidConfigError",
    "DependencyMissingError",
    "TrainingDivergenceError",
    "CheckpointCorruptedError",
    "CheckpointNotFoundError",
    "RenderingFailedError",
    "EmptyMeshError",
    "MeshExtractionFailedError",
    "ExportFailedError",
    "CUDAOutOfMemoryError",
    "CUDANotAvailableError",
    "InsufficientVRAMError",

    # Utilities
    "detect_oom_risk",
    "get_gpu_info",
    "recommend_preset_for_vram",
]
