"""2DGS Mesh Pipeline - High-quality mesh extraction using 2D Gaussian Splatting."""

from .pipeline.config import PipelineConfig, QualityPreset
from .pipeline.runner import TwoDGSPipeline
from .pipeline.result import PipelineResult

__version__ = "0.1.0"
__all__ = ["TwoDGSPipeline", "PipelineConfig", "QualityPreset", "PipelineResult"]
