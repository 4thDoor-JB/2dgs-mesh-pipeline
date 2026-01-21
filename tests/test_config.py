"""Unit tests for configuration system."""

import pytest
from pathlib import Path

from twodgs_pipeline import PipelineConfig, QualityPreset
from twodgs_pipeline.pipeline.config import QUALITY_CONFIGS, ExportFormat


class TestQualityPresets:
    """Tests for quality preset configurations."""

    def test_quality_preset_high_iterations(self):
        """Test HIGH preset returns 30000 iterations."""
        config = PipelineConfig(quality=QualityPreset.HIGH)
        assert config.get_iterations() == 30000

    def test_quality_preset_draft(self):
        """Test DRAFT preset has correct values."""
        config = PipelineConfig(quality=QualityPreset.DRAFT)
        assert config.get_iterations() == 7000
        assert config.get_mesh_resolution() == 512

    def test_quality_preset_medium(self):
        """Test MEDIUM preset has correct values."""
        config = PipelineConfig(quality=QualityPreset.MEDIUM)
        assert config.get_iterations() == 15000
        assert config.get_mesh_resolution() == 768

    def test_quality_preset_ultra(self):
        """Test ULTRA preset has correct values."""
        config = PipelineConfig(quality=QualityPreset.ULTRA)
        assert config.get_iterations() == 50000
        assert config.get_mesh_resolution() == 2048

    def test_all_presets_have_required_keys(self):
        """Test all presets have required configuration keys."""
        required_keys = {"iterations", "mesh_resolution", "texture_resolution",
                        "tsdf_voxel_size", "tsdf_sdf_trunc"}
        for preset in QualityPreset:
            assert required_keys.issubset(QUALITY_CONFIGS[preset].keys()), \
                f"Preset {preset} missing required keys"


class TestParameterOverrides:
    """Tests for parameter override functionality."""

    def test_override_preset_iterations(self):
        """Test overriding iterations from preset."""
        config = PipelineConfig(
            quality=QualityPreset.HIGH,
            iterations=50000
        )
        assert config.get_iterations() == 50000

    def test_override_mesh_resolution(self):
        """Test overriding mesh resolution from preset."""
        config = PipelineConfig(
            quality=QualityPreset.DRAFT,
            mesh_resolution=1024
        )
        assert config.get_mesh_resolution() == 1024

    def test_override_tsdf_voxel_size(self):
        """Test overriding TSDF voxel size from preset."""
        config = PipelineConfig(
            quality=QualityPreset.MEDIUM,
            tsdf_voxel_size=0.001
        )
        assert config.get_tsdf_voxel_size() == 0.001

    def test_override_tsdf_sdf_trunc(self):
        """Test overriding TSDF SDF truncation from preset."""
        config = PipelineConfig(
            quality=QualityPreset.HIGH,
            tsdf_sdf_trunc=0.05
        )
        assert config.get_tsdf_sdf_trunc() == 0.05

    def test_texture_resolution_from_preset(self):
        """Test texture resolution comes from preset."""
        config = PipelineConfig(quality=QualityPreset.HIGH)
        assert config.get_texture_resolution() == 4096


class TestYAMLConfiguration:
    """Tests for YAML configuration loading."""

    def test_yaml_roundtrip(self, tmp_path):
        """Test save/load config roundtrip."""
        import yaml

        config_data = {
            "colmap_path": "./test_data",
            "output_path": "./output",
            "quality": "high",
            "export_format": "glb",
            "iterations": 25000,
            "verbose": True
        }

        config_file = tmp_path / "config.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(config_data, f)

        loaded_config = PipelineConfig.from_yaml(config_file)

        assert loaded_config.quality == QualityPreset.HIGH
        assert loaded_config.export_format == ExportFormat.GLB
        assert loaded_config.iterations == 25000
        assert loaded_config.verbose is True

    def test_yaml_with_quality_preset(self, sample_yaml_config):
        """Test loading YAML with quality preset."""
        config = PipelineConfig.from_yaml(sample_yaml_config)
        assert config.quality == QualityPreset.HIGH

    def test_yaml_missing_file_raises(self):
        """Test loading non-existent YAML raises error."""
        with pytest.raises(FileNotFoundError):
            PipelineConfig.from_yaml(Path("./nonexistent.yaml"))


class TestPathHandling:
    """Tests for path conversion and handling."""

    def test_colmap_path_conversion(self):
        """Test colmap_path is converted to Path."""
        config = PipelineConfig(colmap_path="./test_data")
        assert isinstance(config.colmap_path, Path)

    def test_output_path_conversion(self):
        """Test output_path is converted to Path."""
        config = PipelineConfig(output_path="./output")
        assert isinstance(config.output_path, Path)

    def test_default_output_path(self):
        """Test default output path is set."""
        config = PipelineConfig()
        assert config.output_path == Path("./output")


class TestDefaultValues:
    """Tests for default configuration values."""

    def test_default_quality_is_medium(self):
        """Test default quality preset is MEDIUM."""
        config = PipelineConfig()
        assert config.quality == QualityPreset.MEDIUM

    def test_default_export_format_is_glb(self):
        """Test default export format is GLB."""
        config = PipelineConfig()
        assert config.export_format == ExportFormat.GLB

    def test_default_gpu_id(self):
        """Test default GPU ID is 0."""
        config = PipelineConfig()
        assert config.gpu_id == 0

    def test_default_verbose_is_true(self):
        """Test default verbose is True."""
        config = PipelineConfig()
        assert config.verbose is True

    def test_default_keep_intermediate_is_false(self):
        """Test default keep_intermediate is False."""
        config = PipelineConfig()
        assert config.keep_intermediate is False

    def test_default_regularization_values(self):
        """Test default regularization values."""
        config = PipelineConfig()
        assert config.lambda_normal == 0.05
        assert config.lambda_distortion == 1000.0


class TestExportFormats:
    """Tests for export format configuration."""

    def test_all_export_formats_exist(self):
        """Test all expected export formats are defined."""
        expected_formats = {"fbx", "glb", "gltf", "obj", "ply"}
        actual_formats = {f.value for f in ExportFormat}
        assert expected_formats == actual_formats

    def test_export_format_assignment(self):
        """Test export format can be set."""
        config = PipelineConfig(export_format=ExportFormat.OBJ)
        assert config.export_format == ExportFormat.OBJ
