"""Mesh export to various formats with coordinate system transforms.

Implements FR-004 (Export mesh in standard formats) and FR-012 (Output mesh with vertex colors).

Supported formats:
- GLB/glTF: Real-time rendering, web, game engines (embedded textures)
- OBJ: Universal compatibility, traditional DCC tools (external MTL)
- PLY: Research, debugging, point cloud tools (vertex colors)
"""

from pathlib import Path
from datetime import datetime
import logging
from enum import Enum
from typing import Optional, Dict, Any

import numpy as np

from .config import PipelineConfig, ExportFormat
from .result import StageResult

logger = logging.getLogger(__name__)


class CoordinateSystem(Enum):
    """Target coordinate systems for different platforms."""
    COLMAP = "colmap"      # -Y up, +Z forward (source)
    BLENDER = "blender"    # +Z up, +Y forward
    UNITY = "unity"        # +Y up, +Z forward (left-handed)
    UNREAL = "unreal"      # +Z up, +X forward (left-handed)


# Transformation matrices from COLMAP to target coordinate systems
COORDINATE_TRANSFORMS: Dict[CoordinateSystem, np.ndarray] = {
    CoordinateSystem.COLMAP: np.eye(4, dtype=np.float64),
    CoordinateSystem.BLENDER: np.array([
        [1,  0,  0, 0],
        [0, -1,  0, 0],
        [0,  0, -1, 0],
        [0,  0,  0, 1],
    ], dtype=np.float64),
    CoordinateSystem.UNITY: np.array([
        [1, 0,  0, 0],
        [0, 0,  1, 0],
        [0, 1,  0, 0],
        [0, 0,  0, 1],
    ], dtype=np.float64),
    CoordinateSystem.UNREAL: np.array([
        [0, 0, 1, 0],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ], dtype=np.float64),
}


class MeshExporter:
    """Export mesh to various formats with coordinate transforms.

    Example:
        >>> exporter = MeshExporter(config, mesh_path)
        >>> result = exporter.export(
        ...     format=ExportFormat.GLB,
        ...     coordinate_system=CoordinateSystem.UNITY
        ... )
    """

    def __init__(self, config: PipelineConfig, mesh_path: Path):
        self.config = config
        self.mesh_path = Path(mesh_path)
        self.output_path = config.output_path / "export"
        self.output_path.mkdir(parents=True, exist_ok=True)

        if not self.mesh_path.exists():
            raise FileNotFoundError(f"Mesh file not found: {self.mesh_path}")

    def export(
        self,
        format: Optional[ExportFormat] = None,
        coordinate_system: Optional[CoordinateSystem] = None,
        texture_path: Optional[Path] = None,
        include_vertex_colors: bool = True
    ) -> StageResult:
        """Export mesh to specified format."""
        import trimesh

        fmt = format or self.config.export_format
        start_time = datetime.now()

        try:
            logger.info(f"Loading mesh from: {self.mesh_path}")
            mesh = self._load_mesh()

            original_vertex_count = len(mesh.vertices)
            original_face_count = len(mesh.faces)

            # Apply coordinate transform if requested
            if coordinate_system and coordinate_system != CoordinateSystem.COLMAP:
                logger.info(f"Transforming to {coordinate_system.value} coordinates")
                mesh = self._transform_coordinates(mesh, coordinate_system)

            # Export to target format
            if fmt == ExportFormat.GLB:
                output = self._export_glb(mesh, texture_path)
            elif fmt == ExportFormat.GLTF:
                output = self._export_gltf(mesh, texture_path)
            elif fmt == ExportFormat.OBJ:
                output = self._export_obj(mesh, texture_path)
            elif fmt == ExportFormat.PLY:
                output = self._export_ply(mesh)
            elif fmt == ExportFormat.FBX:
                logger.warning("FBX not directly supported, exporting as GLB")
                output = self._export_glb(mesh, texture_path)
            else:
                raise ValueError(f"Unsupported export format: {fmt}")

            duration = datetime.now() - start_time
            file_size_mb = output.stat().st_size / (1024 * 1024)

            logger.info(f"Exported mesh to: {output} ({file_size_mb:.2f} MB)")

            return StageResult(
                name="export",
                success=True,
                duration=duration,
                output_path=output,
                metrics={
                    "format": fmt.value,
                    "file_size_mb": round(file_size_mb, 2),
                    "vertex_count": original_vertex_count,
                    "face_count": original_face_count,
                    "coordinate_system": coordinate_system.value if coordinate_system else "colmap",
                    "has_texture": texture_path is not None,
                }
            )

        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"Export failed: {e}")
            return StageResult(
                name="export",
                success=False,
                duration=duration,
                error=str(e)
            )

    def _load_mesh(self):
        """Load mesh from file."""
        import trimesh

        mesh = trimesh.load(str(self.mesh_path), force='mesh')

        if isinstance(mesh, trimesh.Scene):
            meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not meshes:
                raise ValueError("No valid mesh geometry found in scene")
            mesh = trimesh.util.concatenate(meshes)

        logger.debug(f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
        return mesh

    def _transform_coordinates(self, mesh, target: CoordinateSystem):
        """Transform mesh to target coordinate system."""
        transform = COORDINATE_TRANSFORMS[target]
        transformed = mesh.copy()
        transformed.apply_transform(transform)
        return transformed

    def _export_glb(self, mesh, texture_path: Optional[Path] = None) -> Path:
        """Export to GLB (binary glTF) format."""
        output_file = self.output_path / "mesh.glb"

        if texture_path and texture_path.exists():
            mesh = self._apply_texture(mesh, texture_path)

        mesh.export(str(output_file), file_type='glb')
        return output_file

    def _export_gltf(self, mesh, texture_path: Optional[Path] = None) -> Path:
        """Export to glTF format."""
        output_file = self.output_path / "mesh.gltf"

        if texture_path and texture_path.exists():
            mesh = self._apply_texture(mesh, texture_path)
            import shutil
            tex_output = self.output_path / texture_path.name
            shutil.copy2(texture_path, tex_output)

        mesh.export(str(output_file), file_type='gltf')
        return output_file

    def _export_obj(self, mesh, texture_path: Optional[Path] = None) -> Path:
        """Export to OBJ format with MTL material file."""
        output_file = self.output_path / "mesh.obj"
        mtl_file = self.output_path / "mesh.mtl"

        obj_data = mesh.export(file_type='obj')

        if isinstance(obj_data, bytes):
            obj_content = obj_data.decode('utf-8')
        else:
            obj_content = obj_data

        if 'mtllib' not in obj_content:
            obj_content = f"mtllib mesh.mtl\n{obj_content}"

        with open(output_file, 'w') as f:
            f.write(obj_content)

        self._write_mtl(mtl_file, texture_path)

        if texture_path and texture_path.exists():
            import shutil
            tex_output = self.output_path / texture_path.name
            shutil.copy2(texture_path, tex_output)

        return output_file

    def _export_ply(self, mesh) -> Path:
        """Export to PLY format with vertex colors."""
        output_file = self.output_path / "mesh.ply"
        mesh.export(str(output_file), file_type='ply')
        return output_file

    def _apply_texture(self, mesh, texture_path: Path):
        """Apply texture to mesh visual."""
        import trimesh
        from PIL import Image

        try:
            texture_image = Image.open(texture_path)
            material = trimesh.visual.material.SimpleMaterial(image=texture_image)

            if hasattr(mesh.visual, 'uv') and mesh.visual.uv is not None:
                mesh.visual.material = material
            else:
                logger.warning("Mesh has no UV coordinates, texture may not display correctly")
                mesh.visual = trimesh.visual.TextureVisuals(material=material)
        except Exception as e:
            logger.warning(f"Failed to apply texture: {e}")

        return mesh

    def _write_mtl(self, mtl_path: Path, texture_path: Optional[Path] = None) -> None:
        """Write MTL material file for OBJ export."""
        mtl_content = """# MTL file for 2DGS mesh export

newmtl material0
Ka 0.2 0.2 0.2
Kd 0.8 0.8 0.8
Ks 0.0 0.0 0.0
Ns 0.0
d 1.0
illum 1
"""
        if texture_path and texture_path.exists():
            mtl_content += f"map_Kd {texture_path.name}\n"

        with open(mtl_path, 'w') as f:
            f.write(mtl_content)

    def get_export_info(self) -> Dict[str, Any]:
        """Get information about the mesh and export options."""
        import trimesh

        mesh = self._load_mesh()

        has_vertex_colors = (
            hasattr(mesh.visual, 'vertex_colors') and
            mesh.visual.vertex_colors is not None
        )

        has_uv = (
            hasattr(mesh.visual, 'uv') and
            mesh.visual.uv is not None
        )

        return {
            "source_path": str(self.mesh_path),
            "output_path": str(self.output_path),
            "vertex_count": len(mesh.vertices),
            "face_count": len(mesh.faces),
            "has_vertex_colors": has_vertex_colors,
            "has_uv_coordinates": has_uv,
            "bounding_box": {
                "min": mesh.bounds[0].tolist(),
                "max": mesh.bounds[1].tolist(),
            },
            "available_formats": [f.value for f in ExportFormat],
            "available_coordinate_systems": [cs.value for cs in CoordinateSystem],
        }


def export_mesh(
    config: PipelineConfig,
    mesh_path: Path,
    format: Optional[ExportFormat] = None,
    coordinate_system: Optional[CoordinateSystem] = None,
    texture_path: Optional[Path] = None
) -> StageResult:
    """Convenience function to export a mesh."""
    exporter = MeshExporter(config, mesh_path)
    return exporter.export(
        format=format,
        coordinate_system=coordinate_system,
        texture_path=texture_path
    )
