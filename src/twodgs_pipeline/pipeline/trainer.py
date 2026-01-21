"""2D Gaussian Splatting trainer with checkpointing and recovery.

Implements FR-001 (Train 2DGS from COLMAP), FR-011 (Pre-trained checkpoint),
NFR-012 (Checkpoint recovery), and NFR-013 (Deterministic seeding).
"""

import subprocess
import sys
import os
import random
from pathlib import Path
from datetime import datetime
import logging
from typing import Optional, Callable, Dict, Any, List

import numpy as np

from .config import PipelineConfig
from .result import StageResult

logger = logging.getLogger(__name__)


# Training callback type
TrainingCallback = Callable[[int, int, Dict[str, float]], None]


class TwoDGSTrainer:
    """Train 2D Gaussian Splatting model with checkpoint recovery.

    Features:
    - COLMAP data validation
    - Checkpoint recovery from interrupted training
    - Pre-trained model loading
    - Deterministic seeding for reproducibility
    - Progress callbacks

    Example:
        >>> trainer = TwoDGSTrainer(config)
        >>> trainer.on_progress = lambda i, t, m: print(f"{i}/{t}")
        >>> result = trainer.train()
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.output_path = config.output_path / "training"
        self.output_path.mkdir(parents=True, exist_ok=True)

        # Callbacks
        self.on_progress: Optional[TrainingCallback] = None
        self.on_checkpoint: Optional[Callable[[Path, int], None]] = None

        # Find 2DGS installation
        self.twodgs_path = self._find_2dgs()

        # Validate COLMAP data
        self._validate_colmap()

    def _find_2dgs(self) -> Path:
        """Find 2DGS repository."""
        from .errors import TwoDGSNotFoundError

        possible_paths = [
            Path(__file__).parent.parent.parent.parent / "submodules" / "2d-gaussian-splatting",
            Path.home() / "2d-gaussian-splatting",
            Path("/opt/2d-gaussian-splatting"),
            Path("C:/2d-gaussian-splatting"),
        ]

        # Check environment variable
        env_path = os.environ.get("TWODGS_PATH")
        if env_path:
            possible_paths.insert(0, Path(env_path))

        for p in possible_paths:
            if p.exists() and (p / "train.py").exists():
                logger.debug(f"Found 2DGS at: {p}")
                return p

        raise TwoDGSNotFoundError()

    def _validate_colmap(self) -> None:
        """Validate COLMAP data structure (FR-001)."""
        from .errors import COLMAPNotFoundError

        colmap_path = self.config.colmap_path

        if not colmap_path.exists():
            raise COLMAPNotFoundError(colmap_path)

        # Check for required COLMAP outputs
        sparse_dir = colmap_path / "sparse"
        images_dir = colmap_path / "images"

        if not sparse_dir.exists():
            raise COLMAPNotFoundError(
                colmap_path,
                f"Missing 'sparse' directory at {sparse_dir}"
            )

        if not images_dir.exists():
            raise COLMAPNotFoundError(
                colmap_path,
                f"Missing 'images' directory at {images_dir}"
            )

        # Check for camera/images files
        required_files = ["cameras.bin", "images.bin", "points3D.bin"]
        sparse_subdirs = list(sparse_dir.glob("*"))

        if sparse_subdirs:
            # Check first sparse subdir (usually '0')
            subdir = sparse_subdirs[0]
            for fname in required_files:
                if not (subdir / fname).exists():
                    # Try .txt format
                    txt_name = fname.replace(".bin", ".txt")
                    if not (subdir / txt_name).exists():
                        raise COLMAPNotFoundError(
                            colmap_path,
                            f"Missing {fname} or {txt_name} in {subdir}"
                        )

        # Count images
        image_count = len(list(images_dir.glob("*")))
        if image_count == 0:
            raise COLMAPNotFoundError(colmap_path, "No images found")

        logger.info(f"COLMAP validation passed: {image_count} images found")

    def _set_seed(self, seed: int) -> None:
        """Set deterministic seed for reproducibility (NFR-013)."""
        random.seed(seed)
        np.random.seed(seed)

        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
                # For full determinism (may reduce performance)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        except ImportError:
            pass

        logger.debug(f"Set random seed: {seed}")

    def _find_latest_checkpoint(self, model_dir: Path) -> Optional[Path]:
        """Find the latest training checkpoint (NFR-012).

        Searches for checkpoint files and returns the one with highest iteration.

        Args:
            model_dir: Directory containing model checkpoints

        Returns:
            Path to latest checkpoint, or None if no checkpoints found
        """
        if not model_dir.exists():
            return None

        # Look for point_cloud directory with iteration subdirs
        pc_dir = model_dir / "point_cloud"
        if not pc_dir.exists():
            return None

        # Find iteration directories (e.g., iteration_7000, iteration_15000)
        iter_dirs = sorted(
            [d for d in pc_dir.iterdir() if d.is_dir() and d.name.startswith("iteration_")],
            key=lambda d: int(d.name.split("_")[1]),
            reverse=True
        )

        if iter_dirs:
            latest = iter_dirs[0]
            checkpoint_file = latest / "point_cloud.ply"
            if checkpoint_file.exists():
                iteration = int(latest.name.split("_")[1])
                logger.info(f"Found checkpoint at iteration {iteration}")
                return latest

        return None

    def _get_resume_iteration(self, checkpoint_path: Path) -> int:
        """Get iteration number from checkpoint path."""
        try:
            return int(checkpoint_path.name.split("_")[1])
        except (IndexError, ValueError):
            return 0

    def train(
        self,
        resume: bool = True,
        checkpoint_path: Optional[Path] = None
    ) -> StageResult:
        """Train 2DGS model.

        Args:
            resume: Whether to resume from latest checkpoint if available
            checkpoint_path: Specific checkpoint to resume from (FR-011)

        Returns:
            StageResult with training outcome and metrics
        """
        start_time = datetime.now()

        # Set seed for reproducibility
        seed = self.config.get_seed()
        if seed is not None:
            self._set_seed(seed)

        try:
            model_output = self.output_path / "model"
            target_iterations = self.config.get_iterations()

            # Check for existing checkpoint
            start_iteration = 0
            if checkpoint_path:
                if not checkpoint_path.exists():
                    from .errors import CheckpointNotFoundError
                    raise CheckpointNotFoundError(checkpoint_path)
                start_iteration = self._get_resume_iteration(checkpoint_path)
                logger.info(f"Resuming from provided checkpoint at iteration {start_iteration}")
            elif resume:
                existing_checkpoint = self._find_latest_checkpoint(model_output)
                if existing_checkpoint:
                    start_iteration = self._get_resume_iteration(existing_checkpoint)
                    if start_iteration >= target_iterations:
                        logger.info(f"Training already complete at iteration {start_iteration}")
                        return StageResult(
                            name="training",
                            success=True,
                            duration=datetime.now() - start_time,
                            output_path=model_output,
                            metrics={
                                "iterations": start_iteration,
                                "resumed": True,
                                "already_complete": True,
                            }
                        )
                    logger.info(f"Resuming training from iteration {start_iteration}")

            # Build training command
            cmd = self._build_train_command(model_output, start_iteration)

            logger.info(f"Training 2DGS for {target_iterations} iterations...")
            logger.debug(f"Command: {' '.join(cmd)}")

            # Run training
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True
            )

            # Monitor progress
            last_iteration = start_iteration
            for line in process.stdout:
                line = line.strip()
                if line:
                    logger.debug(line)

                    # Parse iteration progress
                    iteration = self._parse_iteration(line)
                    if iteration and iteration > last_iteration:
                        last_iteration = iteration
                        if self.on_progress:
                            metrics = self._parse_metrics(line)
                            self.on_progress(iteration, target_iterations, metrics)

            process.wait()

            if process.returncode != 0:
                raise RuntimeError(f"Training failed with return code {process.returncode}")

            duration = datetime.now() - start_time

            # Collect final metrics
            final_metrics = self._collect_training_metrics(model_output)

            return StageResult(
                name="training",
                success=True,
                duration=duration,
                output_path=model_output,
                start_time=start_time,
                end_time=datetime.now(),
                metrics={
                    "iterations": target_iterations,
                    "resumed_from": start_iteration if start_iteration > 0 else None,
                    "lambda_normal": self.config.lambda_normal,
                    "lambda_distortion": self.config.lambda_distortion,
                    "seed": seed,
                    **final_metrics,
                }
            )

        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"Training failed: {e}")

            # Check for OOM
            error_str = str(e).lower()
            if "out of memory" in error_str or "cuda" in error_str:
                from .errors import CUDAOutOfMemoryError, recommend_preset_for_vram
                try:
                    import torch
                    if torch.cuda.is_available():
                        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
                        recommended = recommend_preset_for_vram(vram_gb)
                        logger.error(f"Recommended preset for {vram_gb:.1f}GB VRAM: {recommended}")
                except:
                    pass

            return StageResult(
                name="training",
                success=False,
                duration=duration,
                start_time=start_time,
                end_time=datetime.now(),
                error=str(e)
            )

    def _build_train_command(self, model_output: Path, start_iteration: int) -> List[str]:
        """Build the training command."""
        cmd = [
            sys.executable, str(self.twodgs_path / "train.py"),
            "-s", str(self.config.colmap_path),
            "-m", str(model_output),
            "--iterations", str(self.config.get_iterations()),
            "--lambda_normal", str(self.config.lambda_normal),
            "--lambda_distortion", str(self.config.lambda_distortion),
        ]

        # Add checkpoint save interval
        save_interval = self.config.get_checkpoint_interval()
        if save_interval:
            cmd.extend(["--save_iterations", str(save_interval)])

        # Add test iterations
        cmd.extend(["--test_iterations", str(self.config.get_iterations())])

        # Resume from checkpoint
        if start_iteration > 0:
            cmd.extend(["--start_checkpoint", str(model_output / "point_cloud" / f"iteration_{start_iteration}")])

        return cmd

    def _parse_iteration(self, line: str) -> Optional[int]:
        """Parse iteration number from training output."""
        import re
        # Match patterns like "Iteration 1000" or "[1000/30000]"
        patterns = [
            r"Iteration\s+(\d+)",
            r"\[(\d+)/\d+\]",
            r"iter:\s*(\d+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                return int(match.group(1))
        return None

    def _parse_metrics(self, line: str) -> Dict[str, float]:
        """Parse training metrics from output line."""
        import re
        metrics = {}

        # Match patterns like "loss: 0.123" or "PSNR: 25.5"
        patterns = {
            "loss": r"loss[:\s]+([0-9.]+)",
            "psnr": r"psnr[:\s]+([0-9.]+)",
            "ssim": r"ssim[:\s]+([0-9.]+)",
        }

        for name, pattern in patterns.items():
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                try:
                    metrics[name] = float(match.group(1))
                except ValueError:
                    pass

        return metrics

    def _collect_training_metrics(self, model_output: Path) -> Dict[str, Any]:
        """Collect final training metrics from output."""
        metrics = {}

        # Try to read training stats file
        stats_file = model_output / "training_stats.json"
        if stats_file.exists():
            import json
            try:
                with open(stats_file, 'r') as f:
                    stats = json.load(f)
                metrics.update(stats)
            except Exception as e:
                logger.debug(f"Could not read training stats: {e}")

        # Count gaussians
        final_pc = self._find_latest_checkpoint(model_output)
        if final_pc:
            pc_file = final_pc / "point_cloud.ply"
            if pc_file.exists():
                try:
                    import trimesh
                    pc = trimesh.load(str(pc_file))
                    metrics["num_gaussians"] = len(pc.vertices)
                except Exception:
                    pass

        return metrics

    def get_checkpoint_iterations(self) -> List[int]:
        """Get list of available checkpoint iterations."""
        model_dir = self.output_path / "model" / "point_cloud"
        if not model_dir.exists():
            return []

        iterations = []
        for d in model_dir.iterdir():
            if d.is_dir() and d.name.startswith("iteration_"):
                try:
                    iterations.append(int(d.name.split("_")[1]))
                except (IndexError, ValueError):
                    pass

        return sorted(iterations)
