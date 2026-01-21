"""Pipeline configuration for 2DGS mesh extraction.

This module implements the full configuration system including:
- FR-020: Quality presets (draft/medium/high/ultra)
- FR-021: Override individual parameters
- FR-022: YAML configuration files
- FR-023: Environment variable overrides

Configuration Hierarchy (lowest to highest priority):
1. Built-in defaults
2. User config (~/.twodgs/config.yaml)
3. Project config (./.twodgs.yaml)
4. Explicit YAML file (--config flag)
5. Environment variables (TWODGS_*)
6. CLI arguments
"""

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional, Dict, Any, List
from enum import Enum
import os


class QualityPreset(Enum):
    """Quality presets for mesh extraction.

    Each preset provides balanced defaults for:
    - Training iterations
    - Mesh resolution
    - TSDF voxel size
    - Texture resolution
    """
    DRAFT = "draft"
    MEDIUM = "medium"
    HIGH = "high"
    ULTRA = "ultra"


class ExportFormat(Enum):
    """Supported export formats."""
    FBX = "fbx"
    GLB = "glb"
    GLTF = "gltf"
    OBJ = "obj"
    PLY = "ply"


# Extended quality preset configurations
QUALITY_CONFIGS: Dict[QualityPreset, Dict[str, Any]] = {
    QualityPreset.DRAFT: {
        # Training
        "iterations": 7000,
        "learning_rate": 0.0016,
        "densify_interval": 100,
        "densify_grad_threshold": 0.0002,
        "prune_interval": 100,
        # Mesh extraction
        "mesh_resolution": 512,
        "texture_resolution": 1024,
        "tsdf_voxel_size": 0.010,
        "tsdf_sdf_trunc": 0.040,
        # Post-processing
        "target_faces": None,
        "smooth_iterations": 0,
    },
    QualityPreset.MEDIUM: {
        # Training
        "iterations": 15000,
        "learning_rate": 0.0016,
        "densify_interval": 100,
        "densify_grad_threshold": 0.0002,
        "prune_interval": 100,
        # Mesh extraction
        "mesh_resolution": 768,
        "texture_resolution": 2048,
        "tsdf_voxel_size": 0.005,
        "tsdf_sdf_trunc": 0.020,
        # Post-processing
        "target_faces": None,
        "smooth_iterations": 0,
    },
    QualityPreset.HIGH: {
        # Training
        "iterations": 30000,
        "learning_rate": 0.0016,
        "densify_interval": 100,
        "densify_grad_threshold": 0.0002,
        "prune_interval": 100,
        # Mesh extraction
        "mesh_resolution": 1024,
        "texture_resolution": 4096,
        "tsdf_voxel_size": 0.003,
        "tsdf_sdf_trunc": 0.012,
        # Post-processing
        "target_faces": None,
        "smooth_iterations": 1,
    },
    QualityPreset.ULTRA: {
        # Training
        "iterations": 50000,
        "learning_rate": 0.0016,
        "densify_interval": 100,
        "densify_grad_threshold": 0.0002,
        "prune_interval": 100,
        # Mesh extraction
        "mesh_resolution": 2048,
        "texture_resolution": 4096,
        "tsdf_voxel_size": 0.002,
        "tsdf_sdf_trunc": 0.008,
        # Post-processing
        "target_faces": None,
        "smooth_iterations": 2,
    },
}

# Environment variable prefix and mapping
ENV_PREFIX = "TWODGS_"

ENV_VAR_MAPPING: Dict[str, tuple] = {
    "TWODGS_QUALITY": ("quality", QualityPreset),
    "TWODGS_ITERATIONS": ("iterations", int),
    "TWODGS_MESH_RESOLUTION": ("mesh_resolution", int),
    "TWODGS_TEXTURE_RESOLUTION": ("texture_resolution", int),
    "TWODGS_TSDF_VOXEL_SIZE": ("tsdf_voxel_size", float),
    "TWODGS_TSDF_SDF_TRUNC": ("tsdf_sdf_trunc", float),
    "TWODGS_EXPORT_FORMAT": ("export_format", ExportFormat),
    "TWODGS_GPU_ID": ("gpu_id", int),
    "TWODGS_UNBOUNDED": ("unbounded", bool),
    "TWODGS_SEED": ("seed", int),
    "TWODGS_TARGET_FACES": ("target_faces", int),
    "TWODGS_SMOOTH_ITERATIONS": ("smooth_iterations", int),
    "TWODGS_LEARNING_RATE": ("learning_rate", float),
    "TWODGS_DENSIFY_INTERVAL": ("densify_interval", int),
    "TWODGS_DENSIFY_GRAD_THRESHOLD": ("densify_grad_threshold", float),
    "TWODGS_PRUNE_INTERVAL": ("prune_interval", int),
    "TWODGS_LAMBDA_NORMAL": ("lambda_normal", float),
    "TWODGS_LAMBDA_DISTORTION": ("lambda_distortion", float),
    "TWODGS_DEPTH_RATIO": ("depth_ratio", float),
    "TWODGS_VERBOSE": ("verbose", bool),
    "TWODGS_KEEP_INTERMEDIATE": ("keep_intermediate", bool),
}


def _parse_bool(value: str) -> bool:
    """Parse boolean from string (for env vars)."""
    return value.lower() in ("true", "1", "yes", "on")


def _parse_env_value(value: str, target_type: type) -> Any:
    """Parse environment variable value to the target type."""
    if target_type == bool:
        return _parse_bool(value)
    elif target_type == QualityPreset:
        return QualityPreset(value.lower())
    elif target_type == ExportFormat:
        return ExportFormat(value.lower())
    elif target_type == int:
        return int(value)
    elif target_type == float:
        return float(value)
    else:
        return value


@dataclass
class PipelineConfig:
    """Configuration for the 2DGS pipeline.

    Supports multiple configuration sources with clear precedence:
    1. Built-in defaults (defined here)
    2. User config (~/.twodgs/config.yaml)
    3. Project config (./.twodgs.yaml)
    4. Explicit YAML file (--config flag)
    5. Environment variables (TWODGS_*)
    6. CLI arguments (highest priority)
    """
    # === Input/Output ===
    colmap_path: Optional[Path] = None
    output_path: Path = field(default_factory=lambda: Path("./output"))
    export_format: ExportFormat = ExportFormat.GLB

    # === Quality Settings ===
    quality: QualityPreset = QualityPreset.MEDIUM

    # === Scene Settings ===
    unbounded: bool = False  # For outdoor/unbounded scenes
    seed: Optional[int] = None  # Reproducibility seed

    # === Training Overrides ===
    iterations: Optional[int] = None
    learning_rate: Optional[float] = None
    densify_interval: Optional[int] = None
    densify_grad_threshold: Optional[float] = None
    prune_interval: Optional[int] = None

    # === Mesh Extraction Overrides ===
    mesh_resolution: Optional[int] = None
    texture_resolution: Optional[int] = None
    tsdf_voxel_size: Optional[float] = None
    tsdf_sdf_trunc: Optional[float] = None

    # === Post-Processing ===
    target_faces: Optional[int] = None  # Decimation target
    smooth_iterations: Optional[int] = None  # Laplacian smoothing

    # === Regularization ===
    lambda_normal: float = 0.05
    lambda_distortion: float = 1000.0

    # === Depth Filtering ===
    depth_ratio: float = 0.0

    # === Hardware ===
    gpu_id: int = 0

    # === Options ===
    keep_intermediate: bool = False
    verbose: bool = True

    def __post_init__(self):
        """Validate and convert paths."""
        if self.colmap_path is not None:
            self.colmap_path = Path(self.colmap_path)
        self.output_path = Path(self.output_path)

        if self.seed is not None and self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")
        if self.target_faces is not None and self.target_faces < 100:
            raise ValueError(f"target_faces must be >= 100, got {self.target_faces}")
        if self.smooth_iterations is not None and self.smooth_iterations < 0:
            raise ValueError(f"smooth_iterations must be >= 0, got {self.smooth_iterations}")

    # === Getter Methods ===

    def get_iterations(self) -> int:
        if self.iterations is not None:
            return self.iterations
        return QUALITY_CONFIGS[self.quality]["iterations"]

    def get_mesh_resolution(self) -> int:
        if self.mesh_resolution is not None:
            return self.mesh_resolution
        return QUALITY_CONFIGS[self.quality]["mesh_resolution"]

    def get_texture_resolution(self) -> int:
        if self.texture_resolution is not None:
            return self.texture_resolution
        return QUALITY_CONFIGS[self.quality]["texture_resolution"]

    def get_tsdf_voxel_size(self) -> float:
        if self.tsdf_voxel_size is not None:
            return self.tsdf_voxel_size
        return QUALITY_CONFIGS[self.quality]["tsdf_voxel_size"]

    def get_tsdf_sdf_trunc(self) -> float:
        if self.tsdf_sdf_trunc is not None:
            return self.tsdf_sdf_trunc
        return QUALITY_CONFIGS[self.quality]["tsdf_sdf_trunc"]

    def get_learning_rate(self) -> float:
        if self.learning_rate is not None:
            return self.learning_rate
        return QUALITY_CONFIGS[self.quality]["learning_rate"]

    def get_densify_interval(self) -> int:
        if self.densify_interval is not None:
            return self.densify_interval
        return QUALITY_CONFIGS[self.quality]["densify_interval"]

    def get_densify_grad_threshold(self) -> float:
        if self.densify_grad_threshold is not None:
            return self.densify_grad_threshold
        return QUALITY_CONFIGS[self.quality]["densify_grad_threshold"]

    def get_prune_interval(self) -> int:
        if self.prune_interval is not None:
            return self.prune_interval
        return QUALITY_CONFIGS[self.quality]["prune_interval"]

    def get_target_faces(self) -> Optional[int]:
        if self.target_faces is not None:
            return self.target_faces
        return QUALITY_CONFIGS[self.quality]["target_faces"]

    def get_smooth_iterations(self) -> int:
        if self.smooth_iterations is not None:
            return self.smooth_iterations
        return QUALITY_CONFIGS[self.quality]["smooth_iterations"]

    # === Factory Methods ===

    @classmethod
    def from_yaml(cls, path: Path) -> "PipelineConfig":
        """Load configuration from a YAML file."""
        import yaml

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}

        return cls._from_dict(data)

    @classmethod
    def from_environment(cls) -> "PipelineConfig":
        """Load configuration from TWODGS_* environment variables."""
        data: Dict[str, Any] = {}

        for env_var, (field_name, field_type) in ENV_VAR_MAPPING.items():
            value = os.environ.get(env_var)
            if value is not None:
                try:
                    data[field_name] = _parse_env_value(value, field_type)
                except (ValueError, KeyError) as e:
                    import warnings
                    warnings.warn(f"Invalid value for {env_var}: {value} ({e})")

        return cls(**data)

    @classmethod
    def load(
        cls,
        yaml_path: Optional[Path] = None,
        include_user_config: bool = True,
        include_project_config: bool = True,
        include_env_vars: bool = True,
    ) -> "PipelineConfig":
        """Load configuration with full hierarchy merging.

        Merges: defaults < user config < project config < yaml < env vars
        """
        merged: Dict[str, Any] = {}

        # Layer 1: User config (~/.twodgs/config.yaml)
        if include_user_config:
            user_config_path = Path.home() / ".twodgs" / "config.yaml"
            if user_config_path.exists():
                user_data = cls._load_yaml_file(user_config_path)
                merged = cls._merge_dicts(merged, user_data)

        # Layer 2: Project config (./.twodgs.yaml)
        if include_project_config:
            project_config_path = Path(".twodgs.yaml")
            if project_config_path.exists():
                project_data = cls._load_yaml_file(project_config_path)
                merged = cls._merge_dicts(merged, project_data)

        # Layer 3: Explicit YAML file
        if yaml_path is not None:
            yaml_path = Path(yaml_path)
            if not yaml_path.exists():
                raise FileNotFoundError(f"Config file not found: {yaml_path}")
            explicit_data = cls._load_yaml_file(yaml_path)
            merged = cls._merge_dicts(merged, explicit_data)

        # Layer 4: Environment variables
        if include_env_vars:
            env_data = cls._load_env_vars()
            merged = cls._merge_dicts(merged, env_data)

        return cls._from_dict(merged)

    @classmethod
    def _load_yaml_file(cls, path: Path) -> Dict[str, Any]:
        import yaml
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}

    @classmethod
    def _load_env_vars(cls) -> Dict[str, Any]:
        data: Dict[str, Any] = {}
        for env_var, (field_name, field_type) in ENV_VAR_MAPPING.items():
            value = os.environ.get(env_var)
            if value is not None:
                try:
                    data[field_name] = _parse_env_value(value, field_type)
                except (ValueError, KeyError):
                    pass
        return data

    @classmethod
    def _merge_dicts(cls, base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
        result = base.copy()
        result.update(overlay)
        return result

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "PipelineConfig":
        if 'quality' in data and isinstance(data['quality'], str):
            data['quality'] = QualityPreset(data['quality'].lower())
        if 'export_format' in data and isinstance(data['export_format'], str):
            data['export_format'] = ExportFormat(data['export_format'].lower())
        if 'colmap_path' in data and data['colmap_path'] is not None:
            data['colmap_path'] = Path(data['colmap_path'])
        if 'output_path' in data:
            data['output_path'] = Path(data['output_path'])

        valid_fields = {f.name for f in fields(cls)}
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered_data)

    def merge_with(self, overrides: Dict[str, Any]) -> "PipelineConfig":
        """Create a new config with overrides applied (for CLI args)."""
        current = self.to_dict()
        filtered_overrides = {k: v for k, v in overrides.items() if v is not None}
        merged = self._merge_dicts(current, filtered_overrides)
        return self._from_dict(merged)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        result = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, Enum):
                value = value.value
            elif isinstance(value, Path):
                value = str(value)
            result[f.name] = value
        return result

    def to_yaml(self, path: Path) -> None:
        """Save configuration to YAML file."""
        import yaml
        data = self.to_dict()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def validate(self) -> List[str]:
        """Validate configuration, return list of errors."""
        errors = []
        if self.colmap_path is None:
            errors.append("colmap_path is required")
        elif not self.colmap_path.exists():
            errors.append(f"colmap_path does not exist: {self.colmap_path}")
        if self.get_iterations() < 1000:
            errors.append(f"iterations must be >= 1000, got {self.get_iterations()}")
        if self.get_mesh_resolution() < 128:
            errors.append(f"mesh_resolution must be >= 128")
        if self.get_texture_resolution() < 256:
            errors.append(f"texture_resolution must be >= 256")
        if self.get_tsdf_voxel_size() <= 0:
            errors.append(f"tsdf_voxel_size must be > 0")
        if self.get_learning_rate() <= 0:
            errors.append(f"learning_rate must be > 0")
        if self.lambda_normal < 0:
            errors.append(f"lambda_normal must be >= 0")
        if self.lambda_distortion < 0:
            errors.append(f"lambda_distortion must be >= 0")
        if not 0 <= self.depth_ratio <= 1:
            errors.append(f"depth_ratio must be in [0, 1]")
        if self.gpu_id < 0:
            errors.append(f"gpu_id must be >= 0")
        return errors

    def is_valid(self) -> bool:
        return len(self.validate()) == 0

    def summary(self) -> str:
        """Generate human-readable config summary."""
        lines = [
            "Pipeline Configuration",
            "=" * 50,
            f"Quality Preset: {self.quality.value}",
            f"Scene Type: {'Unbounded' if self.unbounded else 'Bounded'}",
            "",
            "Training:",
            f"  Iterations: {self.get_iterations():,}",
            f"  Learning Rate: {self.get_learning_rate()}",
            f"  Densify Interval: {self.get_densify_interval()}",
            f"  Prune Interval: {self.get_prune_interval()}",
            "",
            "Mesh Extraction:",
            f"  Resolution: {self.get_mesh_resolution()}",
            f"  TSDF Voxel Size: {self.get_tsdf_voxel_size()}",
            f"  TSDF SDF Trunc: {self.get_tsdf_sdf_trunc()}",
            "",
            "Texturing:",
            f"  Resolution: {self.get_texture_resolution()}",
            "",
            "Post-Processing:",
            f"  Target Faces: {self.get_target_faces() or 'None (no decimation)'}",
            f"  Smooth Iterations: {self.get_smooth_iterations()}",
            "",
            "Output:",
            f"  Format: {self.export_format.value.upper()}",
            f"  Path: {self.output_path}",
        ]
        if self.seed is not None:
            lines.insert(3, f"Seed: {self.seed}")
        return "\n".join(lines)
