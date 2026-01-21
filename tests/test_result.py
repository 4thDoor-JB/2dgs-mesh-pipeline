"""Unit tests for result containers."""

import pytest
import json
from datetime import timedelta
from pathlib import Path

from twodgs_pipeline.pipeline.result import StageResult, PipelineResult


class TestStageResult:
    """Tests for StageResult dataclass."""

    def test_stage_result_creation(self):
        """Test basic StageResult creation."""
        result = StageResult(
            name="training",
            success=True,
            duration=timedelta(minutes=10)
        )
        assert result.success
        assert result.name == "training"
        assert result.duration == timedelta(minutes=10)

    def test_stage_result_with_output_path(self):
        """Test StageResult with output path."""
        result = StageResult(
            name="training",
            success=True,
            duration=timedelta(minutes=10),
            output_path=Path("./output/model")
        )
        assert result.output_path == Path("./output/model")

    def test_stage_result_with_error(self):
        """Test StageResult with error message."""
        result = StageResult(
            name="extraction",
            success=False,
            duration=timedelta(minutes=2),
            error="CUDA out of memory"
        )
        assert not result.success
        assert result.error == "CUDA out of memory"

    def test_stage_result_with_metrics(self):
        """Test StageResult with metrics dictionary."""
        result = StageResult(
            name="training",
            success=True,
            duration=timedelta(minutes=30),
            metrics={"loss": 0.001, "psnr": 28.5}
        )
        assert result.metrics["loss"] == 0.001
        assert result.metrics["psnr"] == 28.5

    def test_stage_result_default_metrics(self):
        """Test StageResult has empty default metrics."""
        result = StageResult(
            name="test",
            success=True,
            duration=timedelta(seconds=1)
        )
        assert result.metrics == {}


class TestPipelineResult:
    """Tests for PipelineResult dataclass."""

    def test_pipeline_result_creation(self):
        """Test basic PipelineResult creation."""
        result = PipelineResult(success=True)
        assert result.success
        assert result.stages == {}

    def test_pipeline_result_add_stage(self):
        """Test adding stages to pipeline result."""
        result = PipelineResult(success=True)
        stage = StageResult(
            name="training",
            success=True,
            duration=timedelta(minutes=5)
        )
        result.add_stage(stage)
        assert "training" in result.stages
        assert result.stages["training"] == stage

    def test_pipeline_result_add_failed_stage_updates_success(self):
        """Test adding failed stage updates pipeline success."""
        result = PipelineResult(success=True)
        failed_stage = StageResult(
            name="extraction",
            success=False,
            duration=timedelta(minutes=2),
            error="Failed"
        )
        result.add_stage(failed_stage)
        assert not result.success

    def test_pipeline_result_mesh_statistics(self):
        """Test mesh statistics on pipeline result."""
        result = PipelineResult(
            success=True,
            vertex_count=50000,
            face_count=100000
        )
        assert result.vertex_count == 50000
        assert result.face_count == 100000

    def test_pipeline_result_quality_metrics(self):
        """Test quality metrics on pipeline result."""
        result = PipelineResult(
            success=True,
            psnr=30.5,
            ssim=0.95,
            lpips=0.05
        )
        assert result.psnr == 30.5
        assert result.ssim == 0.95
        assert result.lpips == 0.05


class TestPipelineResultJSON:
    """Tests for PipelineResult JSON export."""

    def test_to_dict_basic(self):
        """Test basic to_dict conversion."""
        result = PipelineResult(success=True)
        result.total_duration = timedelta(minutes=10)

        data = result.to_dict()

        assert data["success"] is True
        assert data["total_duration_seconds"] == 600.0

    def test_to_dict_with_stages(self):
        """Test to_dict with stages."""
        result = PipelineResult(success=True)
        result.add_stage(StageResult(
            name="training",
            success=True,
            duration=timedelta(minutes=5)
        ))
        result.total_duration = timedelta(minutes=5)

        data = result.to_dict()

        assert "training" in data["stages"]
        assert data["stages"]["training"]["success"] is True
        assert data["stages"]["training"]["duration_seconds"] == 300.0

    def test_to_dict_with_mesh_path(self):
        """Test to_dict with mesh path."""
        result = PipelineResult(
            success=True,
            mesh_path=Path("./output/mesh.glb")
        )
        result.total_duration = timedelta(minutes=1)

        data = result.to_dict()

        assert "mesh.glb" in data["mesh_path"]

    def test_to_dict_with_metrics(self):
        """Test to_dict includes quality metrics."""
        result = PipelineResult(
            success=True,
            psnr=30.5,
            ssim=0.95,
            lpips=0.05
        )
        result.metrics = {"custom_metric": 1.0}
        result.total_duration = timedelta(minutes=1)

        data = result.to_dict()

        assert data["metrics"]["psnr"] == 30.5
        assert data["metrics"]["ssim"] == 0.95
        assert data["metrics"]["lpips"] == 0.05
        assert data["metrics"]["custom_metric"] == 1.0

    def test_pipeline_result_json_export(self, tmp_path):
        """Test exporting pipeline result to JSON file."""
        result = PipelineResult(
            success=True,
            mesh_path=Path("./output/mesh.glb"),
            vertex_count=50000,
            face_count=100000
        )
        result.add_stage(StageResult(
            name="training",
            success=True,
            duration=timedelta(minutes=30)
        ))
        result.total_duration = timedelta(minutes=30)

        output_file = tmp_path / "result.json"
        with open(output_file, 'w') as f:
            json.dump(result.to_dict(), f, indent=2)

        # Verify file was written and can be parsed
        with open(output_file, 'r') as f:
            loaded = json.load(f)

        assert loaded["success"] is True
        assert loaded["vertex_count"] == 50000


class TestPipelineResultSummary:
    """Tests for get_summary method."""

    def test_get_summary_success(self, sample_pipeline_result):
        """Test summary for successful pipeline."""
        summary = sample_pipeline_result.get_summary()

        assert "Success" in summary
        assert "training" in summary
        assert "rendering" in summary
        assert "extraction" in summary

    def test_get_summary_failure(self):
        """Test summary for failed pipeline."""
        result = PipelineResult(success=True)
        result.add_stage(StageResult(
            name="training",
            success=False,
            duration=timedelta(minutes=5),
            error="Out of memory"
        ))
        result.total_duration = timedelta(minutes=5)

        summary = result.get_summary()

        assert "Failed" in summary
        assert "Out of memory" in summary

    def test_get_summary_includes_mesh_info(self, sample_pipeline_result):
        """Test summary includes mesh information."""
        summary = sample_pipeline_result.get_summary()

        assert "Vertices" in summary
        assert "Faces" in summary
        assert "50,000" in summary

    def test_get_summary_includes_quality_metrics(self, sample_pipeline_result):
        """Test summary includes quality metrics when available."""
        summary = sample_pipeline_result.get_summary()

        assert "PSNR" in summary
        assert "SSIM" in summary


class TestQualityThresholds:
    """Tests for quality threshold checking."""

    def test_meets_quality_thresholds_pass(self):
        """Test meets_quality_thresholds returns True for good metrics."""
        result = PipelineResult(
            success=True,
            psnr=32.0,  # Above 28.0 threshold
            ssim=0.92   # Above 0.85 threshold
        )
        assert result.meets_quality_thresholds()

    def test_meets_quality_thresholds_fail_psnr(self):
        """Test meets_quality_thresholds returns False for low PSNR."""
        result = PipelineResult(
            success=True,
            psnr=25.0,  # Below 28.0 threshold
            ssim=0.92
        )
        assert not result.meets_quality_thresholds()

    def test_meets_quality_thresholds_fail_ssim(self):
        """Test meets_quality_thresholds returns False for low SSIM."""
        result = PipelineResult(
            success=True,
            psnr=32.0,
            ssim=0.80   # Below 0.85 threshold
        )
        assert not result.meets_quality_thresholds()

    def test_quality_grade_a(self):
        """Test quality grade A for excellent metrics."""
        result = PipelineResult(success=True, psnr=36.0, ssim=0.96)
        assert result.get_quality_grade() == "A"

    def test_quality_grade_b(self):
        """Test quality grade B for good metrics."""
        result = PipelineResult(success=True, psnr=33.0, ssim=0.91)
        assert result.get_quality_grade() == "B"

    def test_quality_grade_c(self):
        """Test quality grade C for acceptable metrics."""
        result = PipelineResult(success=True, psnr=29.0, ssim=0.86)
        assert result.get_quality_grade() == "C"

    def test_quality_grade_na_no_metrics(self):
        """Test quality grade N/A when no metrics available."""
        result = PipelineResult(success=True)
        assert result.get_quality_grade() == "N/A"
