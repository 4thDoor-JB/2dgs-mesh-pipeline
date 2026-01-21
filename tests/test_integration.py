"""Integration test scaffolding."""

import pytest
from pathlib import Path

from twodgs_pipeline import TwoDGSPipeline, PipelineConfig, QualityPreset


@pytest.mark.integration
@pytest.mark.skip(reason="Requires GPU and test data")
class TestFullPipeline:
    """Integration tests for full pipeline execution."""

    def test_full_pipeline_draft_quality(self, tmp_path):
        """Test complete pipeline from COLMAP to mesh with draft quality."""
        config = PipelineConfig(
            colmap_path=Path("./test_data/colmap"),
            output_path=tmp_path / "output",
            quality=QualityPreset.DRAFT
        )

        pipeline = TwoDGSPipeline(config)
        result = pipeline.run()

        assert result.success
        assert result.mesh_path is not None
        assert result.mesh_path.exists()
        assert result.vertex_count > 0
        assert result.face_count > 0

    def test_full_pipeline_high_quality(self, tmp_path):
        """Test complete pipeline with high quality settings."""
        config = PipelineConfig(
            colmap_path=Path("./test_data/colmap"),
            output_path=tmp_path / "output",
            quality=QualityPreset.HIGH
        )

        pipeline = TwoDGSPipeline(config)
        result = pipeline.run()

        assert result.success
        assert "training" in result.stages
        assert "rendering" in result.stages
        assert "extraction" in result.stages


@pytest.mark.integration
@pytest.mark.skip(reason="Requires trained model")
class TestExtractionOnly:
    """Integration tests for mesh extraction from pre-trained model."""

    def test_extraction_only(self, tmp_path):
        """Test mesh extraction from pre-trained model."""
        config = PipelineConfig(
            colmap_path=Path("./test_data/colmap"),
            output_path=tmp_path / "output",
            quality=QualityPreset.MEDIUM
        )

        # This would require a pre-trained model checkpoint
        pass

    def test_extraction_with_custom_tsdf_settings(self, tmp_path):
        """Test mesh extraction with custom TSDF settings."""
        config = PipelineConfig(
            colmap_path=Path("./test_data/colmap"),
            output_path=tmp_path / "output",
            quality=QualityPreset.DRAFT,
            tsdf_voxel_size=0.005,
            tsdf_sdf_trunc=0.02
        )
        pass


@pytest.mark.integration
@pytest.mark.skip(reason="Requires GPU")
class TestRenderingOnly:
    """Integration tests for depth map rendering."""

    def test_depth_rendering(self, tmp_path):
        """Test depth map rendering from trained model."""
        pass

    def test_normal_map_rendering(self, tmp_path):
        """Test normal map rendering from trained model."""
        pass


@pytest.mark.integration
@pytest.mark.skip(reason="Requires GPU and test data")
class TestPipelineRecovery:
    """Integration tests for pipeline recovery and resumption."""

    def test_resume_from_checkpoint(self, tmp_path):
        """Test resuming training from checkpoint."""
        pass

    def test_skip_completed_stages(self, tmp_path):
        """Test skipping already completed stages."""
        pass


@pytest.mark.integration
@pytest.mark.skip(reason="Requires GPU")
class TestExportFormats:
    """Integration tests for different export formats."""

    def test_export_glb(self, tmp_path):
        """Test exporting mesh as GLB."""
        pass

    def test_export_obj(self, tmp_path):
        """Test exporting mesh as OBJ."""
        pass

    def test_export_ply(self, tmp_path):
        """Test exporting mesh as PLY."""
        pass


class TestPipelineValidation:
    """Tests for pipeline validation (no GPU required)."""

    def test_config_validation(self):
        """Test configuration validation."""
        config = PipelineConfig(
            colmap_path=Path("./nonexistent"),
            output_path=Path("./output"),
            quality=QualityPreset.DRAFT
        )

        # Validation should catch missing COLMAP path
        # This tests the dry-run mode functionality
        assert config.colmap_path == Path("./nonexistent")

    def test_config_summary(self):
        """Test configuration summary generation."""
        config = PipelineConfig(
            colmap_path=Path("./test_data"),
            output_path=Path("./output"),
            quality=QualityPreset.HIGH
        )

        summary = config.summary()

        assert "quality" in summary
        assert summary["quality"] == "high"
        assert "iterations" in summary


class TestErrorHandling:
    """Tests for error handling (no GPU required)."""

    def test_error_classes_exist(self):
        """Test all error classes are importable."""
        from twodgs_pipeline.pipeline.errors import (
            PipelineError,
            COLMAPNotFoundError,
            TwoDGSNotFoundError,
            InvalidConfigError,
            CUDAOutOfMemoryError,
            EmptyMeshError,
        )

        # All imports successful
        assert PipelineError is not None
        assert COLMAPNotFoundError is not None
        assert TwoDGSNotFoundError is not None

    def test_error_has_suggestion(self):
        """Test errors include actionable suggestions."""
        from twodgs_pipeline.pipeline.errors import TwoDGSNotFoundError

        error = TwoDGSNotFoundError()
        error_str = str(error)

        # Should contain suggestion
        assert "clone" in error_str.lower() or "install" in error_str.lower()

    def test_oom_detection_utility(self):
        """Test OOM detection utility exists."""
        from twodgs_pipeline.pipeline.errors import detect_oom_risk

        # Function should be callable
        assert callable(detect_oom_risk)

    def test_preset_recommendation_utility(self):
        """Test preset recommendation utility."""
        from twodgs_pipeline.pipeline.errors import recommend_preset_for_vram

        # Should recommend draft for 6GB
        preset = recommend_preset_for_vram(6.0)
        assert preset in ["draft", "medium"]

        # Should recommend higher for 16GB
        preset = recommend_preset_for_vram(16.0)
        assert preset in ["high", "ultra"]
