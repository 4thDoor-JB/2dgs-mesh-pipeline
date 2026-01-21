"""Custom exceptions with actionable error messages for 2DGS Pipeline.

This module implements NFR-011 (Graceful OOM handling) and NFR-031 (Actionable error messages)
from the PRD. Every error includes specific suggestions to help users resolve issues.

Error Code Ranges:
- E000-E009: Base/Generic errors
- E010-E019: Configuration/Setup errors
- E020-E029: Training errors
- E030-E039: Rendering errors
- E040-E049: Mesh extraction errors
- E050-E059: Export errors
- E060-E069: Hardware/Resource errors
"""

from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """Base exception for all pipeline errors."""
    error_code: str = "E000"

    def __init__(
        self,
        message: str,
        details: Optional[str] = None,
        suggestions: Optional[List[str]] = None
    ):
        self.message = message
        self.details = details
        self.suggestions = suggestions or []
        super().__init__(self.format_message())

    def format_message(self) -> str:
        lines = [f"[{self.error_code}] {self.message}"]
        if self.details:
            lines.append(f"\nDetails:\n  {self.details}")
        if self.suggestions:
            lines.append("\nSuggested fixes:")
            for i, suggestion in enumerate(self.suggestions, 1):
                lines.append(f"  {i}. {suggestion}")
        lines.append(f"\nFor more help: https://docs.2dgs-pipeline.dev/errors/{self.error_code}")
        return "\n".join(lines)


# === Configuration/Setup Errors (E010-E019) ===

class COLMAPNotFoundError(PipelineError):
    """COLMAP data not found or invalid."""
    error_code = "E010"

    def __init__(self, colmap_path: str, missing_component: Optional[str] = None):
        details = f"Path: {colmap_path}"
        if missing_component:
            details += f"\n  Missing: {missing_component}"
        super().__init__(
            message="COLMAP Data Not Found",
            details=details,
            suggestions=[
                "Verify the path exists and contains COLMAP output",
                "Ensure the directory contains 'sparse/', 'images/' subdirectories",
                "Run COLMAP reconstruction first if not done",
                "Check for typos in the path argument"
            ]
        )


class TwoDGSNotFoundError(PipelineError):
    """2D Gaussian Splatting repository not found."""
    error_code = "E011"

    def __init__(self, searched_paths: Optional[List[str]] = None):
        details = "2D Gaussian Splatting repository is required but not found."
        if searched_paths:
            details += "\n  Searched locations:\n    " + "\n    ".join(searched_paths)
        super().__init__(
            message="2D Gaussian Splatting Not Found",
            details=details,
            suggestions=[
                "Clone: git clone --recursive https://github.com/hbb1/2d-gaussian-splatting.git",
                "Set environment variable: export TWODGS_PATH=/path/to/2d-gaussian-splatting",
                "Install as submodule in submodules/2d-gaussian-splatting"
            ]
        )


class InvalidConfigError(PipelineError):
    """Invalid configuration parameter."""
    error_code = "E012"

    def __init__(self, parameter: str, value: str, reason: str):
        super().__init__(
            message="Invalid Configuration",
            details=f"Parameter: {parameter}\n  Value: {value}\n  Reason: {reason}",
            suggestions=[
                "Check the documentation for valid parameter values",
                "Use --quality preset instead of manual configuration",
                "Verify YAML config syntax if using config file"
            ]
        )


class DependencyMissingError(PipelineError):
    """Required dependency not installed."""
    error_code = "E013"

    def __init__(self, package: str, install_cmd: Optional[str] = None):
        suggestions = []
        if install_cmd:
            suggestions.append(f"Install with: {install_cmd}")
        suggestions.extend([
            "Check your Python environment is activated",
            "Run: pip install -r requirements.txt"
        ])
        super().__init__(
            message=f"Missing Dependency: {package}",
            details=f"The package '{package}' is required but not installed.",
            suggestions=suggestions
        )


# === Training Errors (E020-E029) ===

class TrainingDivergenceError(PipelineError):
    """Training loss diverged (NaN or exploding gradients)."""
    error_code = "E020"

    def __init__(self, iteration: int, last_loss: Optional[float] = None):
        details = f"Training diverged at iteration {iteration}"
        if last_loss is not None:
            details += f"\n  Last recorded loss: {last_loss}"
        super().__init__(
            message="Training Divergence Detected",
            details=details,
            suggestions=[
                "Reduce learning rate: --lr 0.0001",
                "Check input images for corruption or extreme exposure",
                "Verify COLMAP reconstruction quality",
                "Try --quality draft first to validate setup",
                "Reduce --lambda-distort if using high values"
            ]
        )


class CheckpointCorruptedError(PipelineError):
    """Checkpoint file is corrupted or incompatible."""
    error_code = "E021"

    def __init__(self, checkpoint_path: str, reason: Optional[str] = None):
        details = f"Checkpoint file: {checkpoint_path}"
        if reason:
            details += f"\n  Reason: {reason}"
        super().__init__(
            message="Checkpoint Corrupted",
            details=details,
            suggestions=[
                "Delete the corrupted checkpoint and restart training",
                "Use an earlier checkpoint if available (chkpnt*.pth)",
                "Ensure PyTorch versions match between save and load"
            ]
        )


class CheckpointNotFoundError(PipelineError):
    """Checkpoint file not found."""
    error_code = "E022"

    def __init__(self, checkpoint_path: str):
        super().__init__(
            message="Checkpoint Not Found",
            details=f"Expected checkpoint at: {checkpoint_path}",
            suggestions=[
                "Verify the model path is correct",
                "Check if training completed successfully",
                "Look for checkpoint files: chkpnt*.pth"
            ]
        )


class TrainingInterruptedError(PipelineError):
    """Training was interrupted."""
    error_code = "E023"

    def __init__(self, iteration: int, checkpoint_path: Optional[str] = None):
        details = f"Training stopped at iteration {iteration}"
        if checkpoint_path:
            details += f"\n  Last checkpoint: {checkpoint_path}"
        super().__init__(
            message="Training Interrupted",
            details=details,
            suggestions=[
                "Resume training with: --checkpoint <path>",
                "The pipeline will auto-resume if run again"
            ]
        )


# === Rendering Errors (E030-E039) ===

class RenderingFailedError(PipelineError):
    """Depth/normal rendering failed."""
    error_code = "E030"

    def __init__(self, stage: str, reason: Optional[str] = None):
        details = f"Failed during: {stage}"
        if reason:
            details += f"\n  Reason: {reason}"
        super().__init__(
            message="Rendering Failed",
            details=details,
            suggestions=[
                "Check GPU memory availability",
                "Verify the trained model is valid",
                "Try reducing --render-scale 0.5"
            ]
        )


class NoDepthMapsError(PipelineError):
    """No depth maps were generated."""
    error_code = "E031"

    def __init__(self, render_dir: str):
        super().__init__(
            message="No Depth Maps Generated",
            details=f"Expected depth maps in: {render_dir}",
            suggestions=[
                "Check that rendering completed successfully",
                "Verify the model contains valid Gaussians",
                "Check disk space availability"
            ]
        )


# === Mesh Extraction Errors (E040-E049) ===

class MeshExtractionFailedError(PipelineError):
    """Mesh extraction process failed."""
    error_code = "E040"

    def __init__(self, reason: str):
        super().__init__(
            message="Mesh Extraction Failed",
            details=reason,
            suggestions=[
                "Check depth map quality",
                "Adjust TSDF parameters: --voxel-size, --sdf-trunc",
                "Try --unbounded for outdoor scenes"
            ]
        )


class TSDFIntegrationError(PipelineError):
    """TSDF volume integration failed."""
    error_code = "E041"

    def __init__(self, reason: str, depth_count: int = 0):
        details = reason
        if depth_count > 0:
            details += f"\n  Depth maps processed: {depth_count}"
        super().__init__(
            message="TSDF Integration Failed",
            details=details,
            suggestions=[
                "Increase --sdf-trunc value (try 3-5x voxel size)",
                "Check camera poses are valid",
                "Verify depth maps contain valid data"
            ]
        )


class EmptyMeshError(PipelineError):
    """TSDF fusion produced no geometry."""
    error_code = "E042"

    def __init__(self, diagnostic_info: Optional[str] = None):
        details = "TSDF fusion produced 0 triangles.\nThis usually means depth maps don't overlap in the TSDF volume."
        if diagnostic_info:
            details += f"\n\nDiagnostics:\n{diagnostic_info}"
        super().__init__(
            message="Empty Mesh Extracted",
            details=details,
            suggestions=[
                "Check your COLMAP reconstruction quality",
                "Try unbounded extraction: --unbounded",
                "Increase SDF truncation: --sdf-trunc 0.05",
                "Verify images cover the target object",
                "Reduce voxel size for small objects: --voxel-size 0.001"
            ]
        )


class InvalidMeshError(PipelineError):
    """Extracted mesh is invalid or degenerate."""
    error_code = "E043"

    def __init__(self, reason: str, vertex_count: int = 0, face_count: int = 0):
        details = reason
        if vertex_count > 0 or face_count > 0:
            details += f"\n  Vertices: {vertex_count}, Faces: {face_count}"
        super().__init__(
            message="Invalid Mesh",
            details=details,
            suggestions=[
                "Try different TSDF parameters",
                "Check for numerical issues in depth maps",
                "Post-process to remove degenerate faces"
            ]
        )


# === Export Errors (E050-E059) ===

class ExportFailedError(PipelineError):
    """Mesh export failed."""
    error_code = "E050"

    def __init__(self, format: str, reason: str):
        super().__init__(
            message=f"Export to {format.upper()} Failed",
            details=reason,
            suggestions=[
                "Try a different export format: --format glb",
                "Check disk space availability",
                "Verify mesh is valid before export"
            ]
        )


class UnsupportedFormatError(PipelineError):
    """Requested export format not supported."""
    error_code = "E051"

    def __init__(self, format: str, supported: List[str]):
        super().__init__(
            message=f"Unsupported Format: {format}",
            details=f"Supported formats: {', '.join(supported)}",
            suggestions=[
                f"Use one of: {', '.join(supported)}",
                "GLB is recommended for most use cases"
            ]
        )


# === Hardware/Resource Errors (E060-E069) ===

class CUDAOutOfMemoryError(PipelineError):
    """CUDA out of memory."""
    error_code = "E001"

    def __init__(
        self,
        required_gb: float,
        available_gb: float,
        preset: str,
        gpu_name: str,
        operation: Optional[str] = None
    ):
        details = f"Attempted to allocate {required_gb:.1f} GB but only {available_gb:.1f} GB available."
        details += f"\n  Current preset: {preset}"
        details += f"\n  Your GPU: {gpu_name}"
        if operation:
            details += f"\n  During: {operation}"

        suggestions = []
        if available_gb < 8:
            suggestions.append("Use a lower quality preset: --quality draft (requires ~6GB)")
        elif available_gb < 12:
            suggestions.append("Use a lower quality preset: --quality medium (requires ~8GB)")
        else:
            suggestions.append("Use a lower quality preset: --quality high (requires ~12GB)")

        suggestions.extend([
            "Reduce mesh resolution: --mesh-res 512",
            "Enable gradient checkpointing: --gradient-checkpoint",
            "Close other GPU applications"
        ])

        super().__init__(
            message="CUDA Out of Memory",
            details=details,
            suggestions=suggestions
        )


class CUDANotAvailableError(PipelineError):
    """CUDA/GPU not available."""
    error_code = "E061"

    def __init__(self, reason: Optional[str] = None):
        details = "CUDA is required but not available."
        if reason:
            details += f"\n  Reason: {reason}"
        super().__init__(
            message="CUDA Not Available",
            details=details,
            suggestions=[
                "Install NVIDIA GPU drivers",
                "Install CUDA toolkit (11.8+ recommended)",
                "Reinstall PyTorch with CUDA support: pip install torch --index-url https://download.pytorch.org/whl/cu118",
                "Verify GPU is detected: nvidia-smi"
            ]
        )


class InsufficientVRAMError(PipelineError):
    """Insufficient VRAM for requested operation."""
    error_code = "E062"

    def __init__(self, required_gb: float, available_gb: float, preset: str):
        super().__init__(
            message="Insufficient VRAM",
            details=f"Preset '{preset}' requires ~{required_gb:.0f}GB VRAM, but only {available_gb:.1f}GB available.",
            suggestions=[
                f"Use --quality draft (requires ~6GB)" if available_gb < 8 else f"Use --quality medium (requires ~8GB)",
                "Reduce batch size or resolution",
                "Close other GPU applications"
            ]
        )


class DiskSpaceError(PipelineError):
    """Insufficient disk space."""
    error_code = "E063"

    def __init__(self, required_gb: float, available_gb: float, path: str):
        super().__init__(
            message="Insufficient Disk Space",
            details=f"Need {required_gb:.1f}GB, have {available_gb:.1f}GB at {path}",
            suggestions=[
                "Free up disk space",
                "Use a different output directory: --output /path/with/space",
                "Use --keep-intermediate false to reduce storage"
            ]
        )


# === Utility Functions ===

def detect_oom_risk(required_vram_gb: float, operation: str = "operation") -> Optional[str]:
    """Check if operation might cause OOM.

    Args:
        required_vram_gb: Estimated VRAM requirement in GB
        operation: Description of the operation

    Returns:
        Warning message if OOM risk detected, None otherwise
    """
    try:
        import torch
        if torch.cuda.is_available():
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            free_gb = free_bytes / 1e9
            if required_vram_gb > free_gb:
                return (
                    f"Warning: {operation} requires ~{required_vram_gb:.1f}GB VRAM "
                    f"but only {free_gb:.1f}GB available"
                )
    except Exception:
        pass
    return None


def get_gpu_info() -> dict:
    """Get GPU information for error context.

    Returns:
        Dict with GPU info (available, name, total_gb, free_gb) or error reason
    """
    try:
        import torch
        if torch.cuda.is_available():
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            return {
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "total_gb": round(total_bytes / 1e9, 1),
                "free_gb": round(free_bytes / 1e9, 1),
                "device_count": torch.cuda.device_count(),
            }
        return {"available": False, "reason": "CUDA not available"}
    except ImportError:
        return {"available": False, "reason": "PyTorch not installed"}
    except Exception as e:
        return {"available": False, "reason": str(e)}


def recommend_preset_for_vram(available_gb: float) -> str:
    """Recommend quality preset based on available VRAM.

    Args:
        available_gb: Available VRAM in GB

    Returns:
        Recommended preset name
    """
    if available_gb >= 16:
        return "ultra"
    elif available_gb >= 12:
        return "high"
    elif available_gb >= 8:
        return "medium"
    return "draft"


def wrap_cuda_oom(func):
    """Decorator to catch CUDA OOM and raise helpful error.

    Usage:
        @wrap_cuda_oom
        def train():
            ...
    """
    from functools import wraps

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                gpu_info = get_gpu_info()
                raise CUDAOutOfMemoryError(
                    required_gb=0,  # Unknown
                    available_gb=gpu_info.get("free_gb", 0),
                    preset="unknown",
                    gpu_name=gpu_info.get("name", "Unknown GPU"),
                    operation=func.__name__
                ) from e
            raise
    return wrapper
