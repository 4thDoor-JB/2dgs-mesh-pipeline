"""Main pipeline runner for 2DGS mesh extraction.

Implements NFR-012 (Checkpoint recovery), stage skipping, callback system,
and dry-run validation.
"""

from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum
import logging
import json
from typing import Optional, Callable, Dict, Any, List

from .config import PipelineConfig
from .result import PipelineResult, StageResult
from .trainer import TwoDGSTrainer
from .depth_renderer import DepthRenderer
from .mesh_extractor import TSDFMeshExtractor

logger = logging.getLogger(__name__)


class PipelineStage(Enum):
    """Pipeline stage identifiers."""
    TRAINING = "training"
    RENDERING = "rendering"
    EXTRACTION = "extraction"
    POSTPROCESS = "postprocess"
    TEXTURE = "texture"
    EXPORT = "export"


@dataclass
class CheckpointState:
    """State for checkpoint recovery."""
    completed_stages: List[str] = field(default_factory=list)
    model_path: Optional[Path] = None
    mesh_path: Optional[Path] = None
    last_stage: Optional[str] = None
    timestamp: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "completed_stages": self.completed_stages,
            "model_path": str(self.model_path) if self.model_path else None,
            "mesh_path": str(self.mesh_path) if self.mesh_path else None,
            "last_stage": self.last_stage,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CheckpointState":
        return cls(
            completed_stages=data.get("completed_stages", []),
            model_path=Path(data["model_path"]) if data.get("model_path") else None,
            mesh_path=Path(data["mesh_path"]) if data.get("mesh_path") else None,
            last_stage=data.get("last_stage"),
            timestamp=datetime.fromisoformat(data["timestamp"]) if data.get("timestamp") else None,
        )


# Callback types
StageCallback = Callable[[str, StageResult], None]
ProgressCallback = Callable[[str, int, int], None]


class TwoDGSPipeline:
    """Main 2DGS pipeline orchestrator with checkpoint recovery.

    Pipeline stages:
    1. Train 2D Gaussian Splatting
    2. Render depth/normal maps
    3. TSDF fusion mesh extraction
    4. Post-processing (optional)
    5. Texture baking (optional)
    6. Export to final format

    Features:
    - Checkpoint recovery from interrupted runs
    - Stage skipping for partial re-runs
    - Progress callbacks for UI integration
    - Dry-run validation mode

    Example:
        >>> config = PipelineConfig(
        ...     colmap_path="./colmap_data",
        ...     output_path="./output",
        ...     quality=QualityPreset.HIGH
        ... )
        >>> pipeline = TwoDGSPipeline(config)
        >>> pipeline.on_stage_complete = lambda name, result: print(f"{name} done")
        >>> result = pipeline.run()
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.result = PipelineResult(success=True)
        self.checkpoint_state = CheckpointState()

        # Callbacks
        self.on_stage_start: Optional[Callable[[str], None]] = None
        self.on_stage_complete: Optional[StageCallback] = None
        self.on_progress: Optional[ProgressCallback] = None

        # Stage skip flags
        self.skip_training = False
        self.skip_rendering = False
        self.skip_postprocess = False
        self.skip_texture = False

        config.output_path.mkdir(parents=True, exist_ok=True)
        self._setup_logging()
        self._load_checkpoint()

    def _setup_logging(self) -> None:
        log_file = self.config.output_path / "pipeline.log"

        # Create file handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        )

        # Add to root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.DEBUG if self.config.verbose else logging.INFO)

        # Remove existing handlers to avoid duplicates
        for handler in root_logger.handlers[:]:
            if isinstance(handler, logging.FileHandler):
                root_logger.removeHandler(handler)

        root_logger.addHandler(file_handler)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO if self.config.verbose else logging.WARNING)
        console_handler.setFormatter(logging.Formatter('%(message)s'))
        root_logger.addHandler(console_handler)

    def _load_checkpoint(self) -> None:
        """Load checkpoint state if available."""
        checkpoint_file = self.config.output_path / "checkpoint.json"
        if checkpoint_file.exists():
            try:
                with open(checkpoint_file, 'r') as f:
                    data = json.load(f)
                self.checkpoint_state = CheckpointState.from_dict(data)
                logger.info(f"Loaded checkpoint: {self.checkpoint_state.completed_stages}")
            except Exception as e:
                logger.warning(f"Could not load checkpoint: {e}")

    def _save_checkpoint(self) -> None:
        """Save current checkpoint state."""
        checkpoint_file = self.config.output_path / "checkpoint.json"
        self.checkpoint_state.timestamp = datetime.now()

        with open(checkpoint_file, 'w') as f:
            json.dump(self.checkpoint_state.to_dict(), f, indent=2)

    def _should_skip_stage(self, stage: str) -> bool:
        """Check if a stage should be skipped."""
        # Check explicit skip flags
        if stage == PipelineStage.TRAINING.value and self.skip_training:
            return True
        if stage == PipelineStage.RENDERING.value and self.skip_rendering:
            return True
        if stage == PipelineStage.POSTPROCESS.value and self.skip_postprocess:
            return True
        if stage == PipelineStage.TEXTURE.value and self.skip_texture:
            return True

        # Check checkpoint state
        return stage in self.checkpoint_state.completed_stages

    def _notify_stage_start(self, stage: str) -> None:
        """Notify callbacks of stage start."""
        if self.on_stage_start:
            self.on_stage_start(stage)

    def _notify_stage_complete(self, stage: str, result: StageResult) -> None:
        """Notify callbacks of stage completion."""
        if result.success:
            self.checkpoint_state.completed_stages.append(stage)
            self.checkpoint_state.last_stage = stage
            self._save_checkpoint()

        if self.on_stage_complete:
            self.on_stage_complete(stage, result)

    def validate(self) -> Dict[str, Any]:
        """Validate configuration without running pipeline (dry-run).

        Returns:
            Dictionary with validation results
        """
        issues = []
        warnings = []

        # Check COLMAP path
        if not self.config.colmap_path.exists():
            issues.append(f"COLMAP path does not exist: {self.config.colmap_path}")
        else:
            sparse_dir = self.config.colmap_path / "sparse"
            images_dir = self.config.colmap_path / "images"

            if not sparse_dir.exists():
                issues.append("Missing 'sparse' directory in COLMAP path")
            if not images_dir.exists():
                issues.append("Missing 'images' directory in COLMAP path")
            else:
                image_count = len(list(images_dir.glob("*")))
                if image_count == 0:
                    issues.append("No images found in COLMAP images directory")
                elif image_count < 10:
                    warnings.append(f"Only {image_count} images found - may produce poor results")

        # Check 2DGS installation
        try:
            trainer = TwoDGSTrainer.__new__(TwoDGSTrainer)
            trainer._find_2dgs()
        except Exception as e:
            issues.append(f"2DGS not found: {e}")

        # Check CUDA
        try:
            import torch
            if not torch.cuda.is_available():
                issues.append("CUDA not available")
            else:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
                preset_vram = {
                    "draft": 6, "medium": 8, "high": 12, "ultra": 16
                }
                required = preset_vram.get(self.config.quality.value, 8)
                if vram_gb < required:
                    warnings.append(
                        f"VRAM ({vram_gb:.1f}GB) may be insufficient for "
                        f"{self.config.quality.value} preset (recommended: {required}GB)"
                    )
        except ImportError:
            issues.append("PyTorch not installed")

        # Check dependencies
        required_packages = ["open3d", "trimesh", "numpy"]
        for pkg in required_packages:
            try:
                __import__(pkg)
            except ImportError:
                issues.append(f"Required package not installed: {pkg}")

        # Check output path
        try:
            self.config.output_path.mkdir(parents=True, exist_ok=True)
            test_file = self.config.output_path / ".write_test"
            test_file.touch()
            test_file.unlink()
        except Exception as e:
            issues.append(f"Cannot write to output path: {e}")

        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "config_summary": self.config.summary(),
        }

    def run(
        self,
        resume: bool = True,
        include_postprocess: bool = True,
        include_texture: bool = False
    ) -> PipelineResult:
        """Run the full pipeline.

        Args:
            resume: Whether to resume from checkpoint
            include_postprocess: Whether to run post-processing stage
            include_texture: Whether to run texture baking stage

        Returns:
            PipelineResult with all stage outcomes
        """
        start_time = datetime.now()
        self.result.start_time = start_time
        self.result.quality_preset = self.config.quality.value
        self.result.config_summary = self.config.summary()

        logger.info("=" * 50)
        logger.info("Starting 2DGS Pipeline")
        logger.info(f"Quality: {self.config.quality.value}")
        logger.info(f"Output: {self.config.output_path}")
        logger.info("=" * 50)

        try:
            # Stage 1: Train 2DGS
            model_path = self._run_training(resume)
            if not model_path:
                return self._finalize_result(start_time)

            # Stage 2: Render depth maps
            render_success = self._run_rendering(model_path)
            if not render_success:
                return self._finalize_result(start_time)

            # Stage 3: Extract mesh
            mesh_path = self._run_extraction(model_path)
            if not mesh_path:
                return self._finalize_result(start_time)

            # Stage 4: Post-process (optional)
            if include_postprocess and not self.skip_postprocess:
                processed_mesh = self._run_postprocess(mesh_path)
                if processed_mesh:
                    mesh_path = processed_mesh

            # Stage 5: Texture baking (optional)
            if include_texture and not self.skip_texture:
                textured_mesh = self._run_texture(mesh_path)
                if textured_mesh:
                    mesh_path = textured_mesh

            # Stage 6: Export
            self._run_export(mesh_path)

            self.result.mesh_path = mesh_path
            self.result.success = True

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            self.result.success = False

        return self._finalize_result(start_time)

    def _finalize_result(self, start_time: datetime) -> PipelineResult:
        """Finalize and save result."""
        self.result.total_duration = datetime.now() - start_time
        self.result.end_time = datetime.now()

        logger.info(self.result.get_summary())
        self._save_result()

        return self.result

    def _run_training(self, resume: bool = True) -> Optional[Path]:
        """Run training stage."""
        stage = PipelineStage.TRAINING.value

        if self._should_skip_stage(stage):
            logger.info("Skipping training (checkpoint found)")
            return self.checkpoint_state.model_path

        self._notify_stage_start(stage)
        logger.info("Training 2DGS...")

        trainer = TwoDGSTrainer(self.config)

        # Set up progress callback
        if self.on_progress:
            trainer.on_progress = lambda i, t, m: self.on_progress(stage, i, t)

        result = trainer.train(resume=resume)
        self.result.add_stage(result)
        self._notify_stage_complete(stage, result)

        if result.success:
            self.checkpoint_state.model_path = result.output_path

        return result.output_path if result.success else None

    def _run_rendering(self, model_path: Path) -> bool:
        """Run depth rendering stage."""
        stage = PipelineStage.RENDERING.value

        if self._should_skip_stage(stage):
            logger.info("Skipping rendering (checkpoint found)")
            return True

        self._notify_stage_start(stage)
        logger.info("Rendering depth maps...")

        renderer = DepthRenderer(self.config, model_path)
        result = renderer.render(include_rgb=True)
        self.result.add_stage(result)
        self._notify_stage_complete(stage, result)

        return result.success

    def _run_extraction(self, model_path: Path) -> Optional[Path]:
        """Run mesh extraction stage."""
        stage = PipelineStage.EXTRACTION.value

        if self._should_skip_stage(stage):
            logger.info("Skipping extraction (checkpoint found)")
            return self.checkpoint_state.mesh_path

        self._notify_stage_start(stage)
        logger.info("Extracting mesh...")

        extractor = TSDFMeshExtractor(self.config, model_path)
        result = extractor.extract()
        self.result.add_stage(result)
        self._notify_stage_complete(stage, result)

        if result.success:
            self.result.vertex_count = result.metrics.get('vertex_count', 0)
            self.result.face_count = result.metrics.get('face_count', 0)
            self.checkpoint_state.mesh_path = result.output_path

        return result.output_path if result.success else None

    def _run_postprocess(self, mesh_path: Path) -> Optional[Path]:
        """Run post-processing stage."""
        stage = PipelineStage.POSTPROCESS.value

        if self._should_skip_stage(stage):
            logger.info("Skipping post-processing (checkpoint found)")
            return mesh_path

        self._notify_stage_start(stage)
        logger.info("Post-processing mesh...")

        try:
            from .postprocess import MeshPostProcessor

            processor = MeshPostProcessor(self.config, mesh_path)
            result = processor.process()
            self.result.add_stage(result)
            self._notify_stage_complete(stage, result)

            if result.success:
                self.result.vertex_count = result.metrics.get('final_vertices', self.result.vertex_count)
                self.result.face_count = result.metrics.get('final_faces', self.result.face_count)

            return result.output_path if result.success else mesh_path

        except ImportError:
            logger.warning("Post-processing module not available")
            return mesh_path

    def _run_texture(self, mesh_path: Path) -> Optional[Path]:
        """Run texture baking stage."""
        stage = PipelineStage.TEXTURE.value

        if self._should_skip_stage(stage):
            logger.info("Skipping texture baking (checkpoint found)")
            return mesh_path

        self._notify_stage_start(stage)
        logger.info("Baking textures...")

        try:
            from .texture_baker import TextureBaker

            rgb_dir = self.config.output_path / "renders" / "rgb"
            baker = TextureBaker(self.config, mesh_path, rgb_dir)
            result = baker.bake()
            self.result.add_stage(result)
            self._notify_stage_complete(stage, result)

            return result.output_path if result.success else mesh_path

        except ImportError:
            logger.warning("Texture baking module not available")
            return mesh_path

    def _run_export(self, mesh_path: Path) -> Optional[Path]:
        """Run export stage."""
        stage = PipelineStage.EXPORT.value

        self._notify_stage_start(stage)
        logger.info(f"Exporting mesh as {self.config.export_format.value}...")

        try:
            from .mesh_exporter import MeshExporter

            exporter = MeshExporter(self.config, mesh_path)
            result = exporter.export(format=self.config.export_format)
            self.result.add_stage(result)
            self._notify_stage_complete(stage, result)

            return result.output_path if result.success else mesh_path

        except ImportError:
            logger.warning("Export module not available")
            return mesh_path

    def _save_result(self) -> None:
        """Save pipeline result to JSON."""
        result_file = self.config.output_path / "result.json"
        self.result.save_json(result_file)

        # Also save markdown report
        report_file = self.config.output_path / "report.md"
        self.result.save_markdown(report_file)

    def reset_checkpoint(self) -> None:
        """Reset checkpoint state to start fresh."""
        self.checkpoint_state = CheckpointState()
        checkpoint_file = self.config.output_path / "checkpoint.json"
        if checkpoint_file.exists():
            checkpoint_file.unlink()
        logger.info("Checkpoint reset")

    def get_status(self) -> Dict[str, Any]:
        """Get current pipeline status."""
        return {
            "completed_stages": self.checkpoint_state.completed_stages,
            "last_stage": self.checkpoint_state.last_stage,
            "model_path": str(self.checkpoint_state.model_path) if self.checkpoint_state.model_path else None,
            "mesh_path": str(self.checkpoint_state.mesh_path) if self.checkpoint_state.mesh_path else None,
            "checkpoint_timestamp": self.checkpoint_state.timestamp.isoformat() if self.checkpoint_state.timestamp else None,
        }
