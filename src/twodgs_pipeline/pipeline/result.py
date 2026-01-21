"""Pipeline result container with metrics and serialization.

Implements FR-014 (Quality metrics JSON), success thresholds, and export methods.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
import json
import logging

import numpy as np

logger = logging.getLogger(__name__)


# Success thresholds for quality metrics
QUALITY_THRESHOLDS = {
    "psnr_min": 28.0,       # dB - minimum acceptable PSNR
    "ssim_min": 0.85,       # minimum acceptable SSIM
    "chamfer_max": 0.50,    # mm - maximum acceptable Chamfer distance
    "f_score_min": 0.85,    # minimum acceptable F-score
}


@dataclass
class StageResult:
    """Result from a pipeline stage.

    Attributes:
        name: Stage identifier (training, rendering, extraction, etc.)
        success: Whether the stage completed successfully
        duration: Time taken for the stage
        output_path: Path to stage output (model, renders, mesh)
        error: Error message if failed
        metrics: Stage-specific metrics
    """
    name: str
    success: bool
    duration: timedelta
    output_path: Optional[Path] = None
    error: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)

    # Timing breakdown
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "success": self.success,
            "duration_seconds": self.duration.total_seconds(),
            "output_path": str(self.output_path) if self.output_path else None,
            "error": self.error,
            "metrics": self.metrics,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
        }


@dataclass
class PipelineResult:
    """Complete pipeline result with quality metrics.

    Tracks all pipeline stages, quality metrics, and provides
    multiple export formats (JSON, Markdown).

    Attributes:
        success: Overall pipeline success
        mesh_path: Path to final mesh output
        stages: Results from each pipeline stage
        total_duration: Total pipeline runtime
        metrics: Aggregate metrics
    """
    success: bool
    mesh_path: Optional[Path] = None
    stages: Dict[str, StageResult] = field(default_factory=dict)
    total_duration: Optional[timedelta] = None
    metrics: Dict[str, Any] = field(default_factory=dict)

    # Mesh statistics
    vertex_count: int = 0
    face_count: int = 0

    # Quality metrics (FR-014)
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    lpips: Optional[float] = None
    chamfer_distance: Optional[float] = None
    f_score: Optional[float] = None

    # Timing
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

    # Config summary
    quality_preset: Optional[str] = None
    config_summary: Dict[str, Any] = field(default_factory=dict)

    def add_stage(self, stage: StageResult) -> None:
        """Add a stage result."""
        self.stages[stage.name] = stage
        if not stage.success:
            self.success = False

    def meets_quality_thresholds(self) -> bool:
        """Check if results meet quality thresholds."""
        if self.psnr is not None and self.psnr < QUALITY_THRESHOLDS["psnr_min"]:
            return False
        if self.ssim is not None and self.ssim < QUALITY_THRESHOLDS["ssim_min"]:
            return False
        if self.chamfer_distance is not None and self.chamfer_distance > QUALITY_THRESHOLDS["chamfer_max"]:
            return False
        if self.f_score is not None and self.f_score < QUALITY_THRESHOLDS["f_score_min"]:
            return False
        return True

    def get_quality_grade(self) -> str:
        """Get quality grade based on metrics."""
        if self.psnr is None:
            return "N/A"

        if self.psnr >= 35.0 and (self.ssim is None or self.ssim >= 0.95):
            return "A"
        elif self.psnr >= 32.0 and (self.ssim is None or self.ssim >= 0.90):
            return "B"
        elif self.psnr >= 28.0 and (self.ssim is None or self.ssim >= 0.85):
            return "C"
        elif self.psnr >= 25.0:
            return "D"
        else:
            return "F"

    def get_summary(self) -> str:
        """Get human-readable summary."""
        lines = [
            "=" * 50,
            "2DGS Pipeline Result",
            "=" * 50,
            f"Status: {'✓ Success' if self.success else '✗ Failed'}",
            f"Total Time: {self.total_duration}",
            f"Quality Grade: {self.get_quality_grade()}",
            "",
            "Stages:",
        ]

        for name, stage in self.stages.items():
            status = "✓" if stage.success else "✗"
            lines.append(f"  {status} {name}: {stage.duration}")
            if stage.error:
                lines.append(f"      Error: {stage.error}")

        if self.success:
            lines.extend([
                "",
                "Output:",
                f"  Mesh: {self.mesh_path}",
                f"  Vertices: {self.vertex_count:,}",
                f"  Faces: {self.face_count:,}",
            ])

            if self.psnr is not None:
                lines.extend([
                    "",
                    "Quality Metrics:",
                    f"  PSNR: {self.psnr:.2f} dB",
                ])
                if self.ssim is not None:
                    lines.append(f"  SSIM: {self.ssim:.4f}")
                if self.lpips is not None:
                    lines.append(f"  LPIPS: {self.lpips:.4f}")
                if self.chamfer_distance is not None:
                    lines.append(f"  Chamfer: {self.chamfer_distance:.4f} mm")
                if self.f_score is not None:
                    lines.append(f"  F-Score: {self.f_score:.4f}")

                threshold_met = self.meets_quality_thresholds()
                lines.append(f"  Thresholds: {'✓ Met' if threshold_met else '✗ Not met'}")

        lines.append("=" * 50)
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "success": self.success,
            "mesh_path": str(self.mesh_path) if self.mesh_path else None,
            "total_duration_seconds": self.total_duration.total_seconds() if self.total_duration else None,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "quality_preset": self.quality_preset,
            "quality_grade": self.get_quality_grade(),
            "meets_thresholds": self.meets_quality_thresholds(),
            "metrics": {
                "psnr": self.psnr,
                "ssim": self.ssim,
                "lpips": self.lpips,
                "chamfer_distance": self.chamfer_distance,
                "f_score": self.f_score,
                **self.metrics
            },
            "stages": {
                name: s.to_dict()
                for name, s in self.stages.items()
            },
            "config_summary": self.config_summary,
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def save_json(self, path: Path) -> None:
        """Save result to JSON file."""
        with open(path, 'w') as f:
            f.write(self.to_json())
        logger.info(f"Saved result to: {path}")

    def to_markdown(self) -> str:
        """Convert to Markdown format for reports."""
        lines = [
            "# 2DGS Pipeline Result",
            "",
            f"**Status**: {'✓ Success' if self.success else '✗ Failed'}",
            f"**Total Time**: {self.total_duration}",
            f"**Quality Grade**: {self.get_quality_grade()}",
            "",
            "## Pipeline Stages",
            "",
            "| Stage | Status | Duration | Notes |",
            "|-------|--------|----------|-------|",
        ]

        for name, stage in self.stages.items():
            status = "✓" if stage.success else "✗"
            notes = stage.error or "-"
            lines.append(f"| {name} | {status} | {stage.duration} | {notes} |")

        if self.success:
            lines.extend([
                "",
                "## Output",
                "",
                f"- **Mesh Path**: `{self.mesh_path}`",
                f"- **Vertices**: {self.vertex_count:,}",
                f"- **Faces**: {self.face_count:,}",
            ])

            if self.psnr is not None:
                lines.extend([
                    "",
                    "## Quality Metrics",
                    "",
                    "| Metric | Value | Threshold | Status |",
                    "|--------|-------|-----------|--------|",
                ])

                psnr_ok = self.psnr >= QUALITY_THRESHOLDS["psnr_min"]
                lines.append(f"| PSNR | {self.psnr:.2f} dB | ≥{QUALITY_THRESHOLDS['psnr_min']} dB | {'✓' if psnr_ok else '✗'} |")

                if self.ssim is not None:
                    ssim_ok = self.ssim >= QUALITY_THRESHOLDS["ssim_min"]
                    lines.append(f"| SSIM | {self.ssim:.4f} | ≥{QUALITY_THRESHOLDS['ssim_min']} | {'✓' if ssim_ok else '✗'} |")

                if self.chamfer_distance is not None:
                    chamfer_ok = self.chamfer_distance <= QUALITY_THRESHOLDS["chamfer_max"]
                    lines.append(f"| Chamfer | {self.chamfer_distance:.4f} mm | ≤{QUALITY_THRESHOLDS['chamfer_max']} mm | {'✓' if chamfer_ok else '✗'} |")

        lines.extend([
            "",
            "---",
            f"*Generated by 2DGS Pipeline*",
        ])

        return "\n".join(lines)

    def save_markdown(self, path: Path) -> None:
        """Save result as Markdown report."""
        with open(path, 'w') as f:
            f.write(self.to_markdown())
        logger.info(f"Saved Markdown report to: {path}")


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio.

    Args:
        img1: First image (H, W, C) or (H, W)
        img2: Second image (same shape as img1)

    Returns:
        PSNR value in dB
    """
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')

    max_val = 255.0 if img1.dtype == np.uint8 else 1.0
    return 20 * np.log10(max_val / np.sqrt(mse))


def compute_ssim(
    img1: np.ndarray,
    img2: np.ndarray,
    window_size: int = 11,
    k1: float = 0.01,
    k2: float = 0.03
) -> float:
    """Compute Structural Similarity Index.

    Args:
        img1: First image (H, W, C) or (H, W)
        img2: Second image
        window_size: Size of Gaussian window
        k1, k2: SSIM constants

    Returns:
        SSIM value (0-1, higher is better)
    """
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError:
        logger.warning("scipy not available, using simple SSIM")
        return _simple_ssim(img1, img2)

    # Convert to grayscale if needed
    if img1.ndim == 3:
        img1 = np.mean(img1, axis=2)
    if img2.ndim == 3:
        img2 = np.mean(img2, axis=2)

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    max_val = 255.0 if img1.max() > 1.0 else 1.0
    c1 = (k1 * max_val) ** 2
    c2 = (k2 * max_val) ** 2

    sigma = window_size / 6.0

    mu1 = gaussian_filter(img1, sigma)
    mu2 = gaussian_filter(img2, sigma)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = gaussian_filter(img1 ** 2, sigma) - mu1_sq
    sigma2_sq = gaussian_filter(img2 ** 2, sigma) - mu2_sq
    sigma12 = gaussian_filter(img1 * img2, sigma) - mu1_mu2

    num = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)

    ssim_map = num / den
    return float(np.mean(ssim_map))


def _simple_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Simple SSIM fallback without scipy."""
    if img1.ndim == 3:
        img1 = np.mean(img1, axis=2)
    if img2.ndim == 3:
        img2 = np.mean(img2, axis=2)

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    mu1 = np.mean(img1)
    mu2 = np.mean(img2)
    sigma1_sq = np.var(img1)
    sigma2_sq = np.var(img2)
    sigma12 = np.mean((img1 - mu1) * (img2 - mu2))

    max_val = 255.0 if img1.max() > 1.0 else 1.0
    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    num = (2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)
    den = (mu1 ** 2 + mu2 ** 2 + c1) * (sigma1_sq + sigma2_sq + c2)

    return float(num / den)
