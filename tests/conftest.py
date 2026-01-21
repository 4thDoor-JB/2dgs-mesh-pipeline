"""Pytest fixtures for 2DGS pipeline tests."""

import pytest
from pathlib import Path
from datetime import timedelta


@pytest.fixture
def sample_config():
    """Create a sample pipeline configuration for testing."""
    from twodgs_pipeline import PipelineConfig, QualityPreset
    return PipelineConfig(
        colmap_path=Path("./test_data"),
        quality=QualityPreset.DRAFT
    )


@pytest.fixture
def high_quality_config():
    """Create a high quality pipeline configuration for testing."""
    from twodgs_pipeline import PipelineConfig, QualityPreset
    return PipelineConfig(
        colmap_path=Path("./test_data"),
        quality=QualityPreset.HIGH
    )


@pytest.fixture
def tmp_output(tmp_path):
    """Provide a temporary output directory."""
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


@pytest.fixture
def sample_stage_result():
    """Create a sample stage result for testing."""
    from twodgs_pipeline.pipeline.result import StageResult
    return StageResult(
        name="training",
        success=True,
        duration=timedelta(minutes=10),
        output_path=Path("./output/model"),
        metrics={"loss": 0.001, "psnr": 28.5}
    )


@pytest.fixture
def failed_stage_result():
    """Create a failed stage result for testing."""
    from twodgs_pipeline.pipeline.result import StageResult
    return StageResult(
        name="extraction",
        success=False,
        duration=timedelta(minutes=2),
        error="CUDA out of memory"
    )


@pytest.fixture
def sample_pipeline_result():
    """Create a sample pipeline result for testing."""
    from twodgs_pipeline.pipeline.result import PipelineResult, StageResult

    result = PipelineResult(
        success=True,
        mesh_path=Path("./output/mesh.glb"),
        vertex_count=50000,
        face_count=100000,
        psnr=30.5,
        ssim=0.95
    )

    # Add stages
    result.add_stage(StageResult(
        name="training",
        success=True,
        duration=timedelta(minutes=30)
    ))
    result.add_stage(StageResult(
        name="rendering",
        success=True,
        duration=timedelta(minutes=5)
    ))
    result.add_stage(StageResult(
        name="extraction",
        success=True,
        duration=timedelta(minutes=10)
    ))

    result.total_duration = timedelta(minutes=45)

    return result


@pytest.fixture
def sample_yaml_config(tmp_path):
    """Create a sample YAML config file for testing."""
    config_content = """
colmap_path: ./test_data
output_path: ./output
quality: high
export_format: glb
iterations: 25000
verbose: true
"""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(config_content)
    return config_file
