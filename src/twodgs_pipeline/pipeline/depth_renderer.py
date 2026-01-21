"""Depth map rendering from 2DGS model.

Implements FR-002 (Render depth/normal maps), render_scale parameter,
16-bit depth output, and RGB rendering for texture baking.
"""

import subprocess
import sys
import os
from pathlib import Path
from datetime import datetime
import logging
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

from .config import PipelineConfig
from .result import StageResult

logger = logging.getLogger(__name__)


class DepthRenderer:
    """Render depth, normal, and RGB maps from trained 2DGS model.

    These renders are used for TSDF fusion to extract the mesh and
    for texture baking.

    Features:
    - Configurable render scale
    - 16-bit depth output for precision
    - RGB rendering for texture baking
    - Normal map output
    - Depth aggregation with blending

    Example:
        >>> renderer = DepthRenderer(config, model_path)
        >>> result = renderer.render()
        >>> depth_paths = renderer.get_depth_paths()
    """

    def __init__(self, config: PipelineConfig, model_path: Path):
        self.config = config
        self.model_path = Path(model_path)
        self.output_path = config.output_path / "renders"
        self.output_path.mkdir(parents=True, exist_ok=True)

        # Render settings
        self.render_scale = config.get_render_scale()
        self.depth_dir = self.output_path / "depth"
        self.normal_dir = self.output_path / "normal"
        self.rgb_dir = self.output_path / "rgb"

        self.twodgs_path = self._find_2dgs()

    def _find_2dgs(self) -> Path:
        """Find 2DGS repository."""
        from .errors import TwoDGSNotFoundError

        possible_paths = [
            Path(__file__).parent.parent.parent.parent / "submodules" / "2d-gaussian-splatting",
            Path.home() / "2d-gaussian-splatting",
            Path("/opt/2d-gaussian-splatting"),
            Path("C:/2d-gaussian-splatting"),
        ]

        env_path = os.environ.get("TWODGS_PATH")
        if env_path:
            possible_paths.insert(0, Path(env_path))

        for p in possible_paths:
            if p.exists() and (p / "render.py").exists():
                return p

        raise TwoDGSNotFoundError()

    def render(self, include_rgb: bool = True) -> StageResult:
        """Render depth, normal, and optionally RGB maps.

        Args:
            include_rgb: Whether to also render RGB images for texture baking

        Returns:
            StageResult with rendering outcome and metrics
        """
        start_time = datetime.now()

        try:
            # Create output directories
            self.depth_dir.mkdir(parents=True, exist_ok=True)
            self.normal_dir.mkdir(parents=True, exist_ok=True)
            if include_rgb:
                self.rgb_dir.mkdir(parents=True, exist_ok=True)

            # Build render command
            cmd = self._build_render_command(include_rgb)

            logger.info("Rendering depth and normal maps...")
            logger.debug(f"Command: {' '.join(cmd)}")

            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                from .errors import RenderingFailedError
                raise RenderingFailedError(f"Render failed: {result.stderr}")

            # Post-process: convert to 16-bit depth
            num_depth = self._postprocess_depth()
            num_normal = len(self.get_normal_paths())
            num_rgb = len(self.get_rgb_paths()) if include_rgb else 0

            duration = datetime.now() - start_time

            # Compute render stats
            stats = self.get_render_stats()

            return StageResult(
                name="depth_rendering",
                success=True,
                duration=duration,
                output_path=self.output_path,
                start_time=start_time,
                end_time=datetime.now(),
                metrics={
                    "num_depth_renders": num_depth,
                    "num_normal_renders": num_normal,
                    "num_rgb_renders": num_rgb,
                    "render_scale": self.render_scale,
                    "depth_ratio": self.config.depth_ratio,
                    **stats,
                }
            )

        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"Rendering failed: {e}")
            return StageResult(
                name="depth_rendering",
                success=False,
                duration=duration,
                start_time=start_time,
                end_time=datetime.now(),
                error=str(e)
            )

    def render_rgb(self) -> StageResult:
        """Render only RGB images for texture baking."""
        start_time = datetime.now()

        try:
            self.rgb_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                sys.executable, str(self.twodgs_path / "render.py"),
                "-m", str(self.model_path),
                "--skip_train",
            ]

            logger.info("Rendering RGB images for texture baking...")
            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                raise RuntimeError(f"RGB render failed: {result.stderr}")

            # Copy RGB renders to our output directory
            self._collect_rgb_renders()

            num_rgb = len(self.get_rgb_paths())
            duration = datetime.now() - start_time

            return StageResult(
                name="rgb_rendering",
                success=True,
                duration=duration,
                output_path=self.rgb_dir,
                metrics={"num_rgb_renders": num_rgb}
            )

        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"RGB rendering failed: {e}")
            return StageResult(
                name="rgb_rendering",
                success=False,
                duration=duration,
                error=str(e)
            )

    def _build_render_command(self, include_rgb: bool) -> List[str]:
        """Build the render command."""
        iterations = self.config.get_iterations()

        cmd = [
            sys.executable, str(self.twodgs_path / "render.py"),
            "-m", str(self.model_path),
            "--skip_train",
            "--depth_ratio", str(self.config.depth_ratio),
        ]

        # Add render scale if supported
        if self.render_scale != 1.0:
            cmd.extend(["--render_scale", str(self.render_scale)])

        return cmd

    def _postprocess_depth(self) -> int:
        """Post-process depth maps to 16-bit format.

        Returns:
            Number of depth maps processed
        """
        # Find rendered depth maps
        iterations = self.config.get_iterations()
        source_depth_dir = self.model_path / "test" / f"ours_{iterations}" / "depth"

        if not source_depth_dir.exists():
            # Try common iteration values
            for iter_val in [30000, 15000, 7000]:
                alt_dir = self.model_path / "test" / f"ours_{iter_val}" / "depth"
                if alt_dir.exists():
                    source_depth_dir = alt_dir
                    break

        if not source_depth_dir.exists():
            logger.warning(f"Depth directory not found: {source_depth_dir}")
            return 0

        count = 0
        for depth_file in source_depth_dir.glob("*.png"):
            # Copy and convert to 16-bit
            output_file = self.depth_dir / depth_file.name
            self._save_depth_16bit(depth_file, output_file)
            count += 1

        # Also copy normals
        source_normal_dir = source_depth_dir.parent / "normal"
        if source_normal_dir.exists():
            import shutil
            for normal_file in source_normal_dir.glob("*.png"):
                shutil.copy2(normal_file, self.normal_dir / normal_file.name)

        logger.info(f"Processed {count} depth maps to 16-bit format")
        return count

    def _save_depth_16bit(self, input_path: Path, output_path: Path) -> None:
        """Convert depth image to 16-bit format for better precision."""
        from PIL import Image

        img = Image.open(input_path)
        arr = np.array(img)

        # If already single channel, scale to 16-bit
        if arr.ndim == 2:
            # Assume 8-bit input, scale to 16-bit
            arr_16 = (arr.astype(np.uint16) * 257)  # Scale 0-255 to 0-65535
        elif arr.ndim == 3:
            # Use first channel or convert to grayscale
            if arr.shape[2] >= 3:
                # Weighted grayscale
                arr_gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
            else:
                arr_gray = arr[:, :, 0]
            arr_16 = (arr_gray.astype(np.uint16) * 257)
        else:
            arr_16 = arr.astype(np.uint16)

        img_16 = Image.fromarray(arr_16, mode='I;16')
        img_16.save(output_path)

    def _collect_rgb_renders(self) -> None:
        """Collect RGB renders from model output directory."""
        import shutil

        iterations = self.config.get_iterations()
        source_rgb_dir = self.model_path / "test" / f"ours_{iterations}" / "renders"

        if not source_rgb_dir.exists():
            for iter_val in [30000, 15000, 7000]:
                alt_dir = self.model_path / "test" / f"ours_{iter_val}" / "renders"
                if alt_dir.exists():
                    source_rgb_dir = alt_dir
                    break

        if source_rgb_dir.exists():
            for rgb_file in source_rgb_dir.glob("*.png"):
                shutil.copy2(rgb_file, self.rgb_dir / rgb_file.name)

    def get_depth_paths(self) -> List[Path]:
        """Get paths to all rendered depth maps."""
        if self.depth_dir.exists():
            return sorted(self.depth_dir.glob("*.png"))

        # Fallback to model output directory
        iterations = self.config.get_iterations()
        depth_dir = self.model_path / "test" / f"ours_{iterations}" / "depth"
        if depth_dir.exists():
            return sorted(depth_dir.glob("*.png"))

        return []

    def get_normal_paths(self) -> List[Path]:
        """Get paths to all rendered normal maps."""
        if self.normal_dir.exists():
            return sorted(self.normal_dir.glob("*.png"))

        iterations = self.config.get_iterations()
        normal_dir = self.model_path / "test" / f"ours_{iterations}" / "normal"
        if normal_dir.exists():
            return sorted(normal_dir.glob("*.png"))

        return []

    def get_rgb_paths(self) -> List[Path]:
        """Get paths to all rendered RGB images."""
        if self.rgb_dir.exists():
            return sorted(self.rgb_dir.glob("*.png"))

        iterations = self.config.get_iterations()
        rgb_dir = self.model_path / "test" / f"ours_{iterations}" / "renders"
        if rgb_dir.exists():
            return sorted(rgb_dir.glob("*.png"))

        return []

    def get_render_stats(self) -> Dict[str, Any]:
        """Get statistics about rendered outputs."""
        stats = {}

        depth_paths = self.get_depth_paths()
        if depth_paths:
            # Sample first depth map for stats
            try:
                from PIL import Image
                sample = Image.open(depth_paths[0])
                arr = np.array(sample)
                stats["depth_resolution"] = f"{sample.width}x{sample.height}"
                stats["depth_dtype"] = str(arr.dtype)
                stats["depth_min"] = float(arr.min())
                stats["depth_max"] = float(arr.max())
            except Exception as e:
                logger.debug(f"Could not compute depth stats: {e}")

        return stats

    def aggregate_depth(
        self,
        depth_paths: Optional[List[Path]] = None,
        method: str = "median"
    ) -> np.ndarray:
        """Aggregate multiple depth maps into single depth estimate.

        Args:
            depth_paths: List of depth map paths (uses all if None)
            method: Aggregation method ('median', 'mean', 'min')

        Returns:
            Aggregated depth map as numpy array
        """
        from PIL import Image

        if depth_paths is None:
            depth_paths = self.get_depth_paths()

        if not depth_paths:
            raise ValueError("No depth maps available for aggregation")

        # Load all depth maps
        depths = []
        for path in depth_paths:
            img = Image.open(path)
            arr = np.array(img).astype(np.float32)
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            depths.append(arr)

        depths = np.stack(depths, axis=0)

        # Aggregate
        if method == "median":
            result = np.median(depths, axis=0)
        elif method == "mean":
            result = np.mean(depths, axis=0)
        elif method == "min":
            result = np.min(depths, axis=0)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

        return result.astype(np.float32)

    def compute_depth_range(self) -> Tuple[float, float]:
        """Compute the depth range across all rendered depth maps.

        Returns:
            Tuple of (min_depth, max_depth)
        """
        from PIL import Image

        depth_paths = self.get_depth_paths()
        if not depth_paths:
            return (0.0, 10.0)  # Default range

        global_min = float('inf')
        global_max = float('-inf')

        for path in depth_paths:
            img = Image.open(path)
            arr = np.array(img).astype(np.float32)
            if arr.ndim == 3:
                arr = arr[:, :, 0]

            # Ignore zero values (usually background)
            valid = arr[arr > 0]
            if len(valid) > 0:
                global_min = min(global_min, valid.min())
                global_max = max(global_max, valid.max())

        if global_min == float('inf'):
            return (0.0, 10.0)

        return (float(global_min), float(global_max))
