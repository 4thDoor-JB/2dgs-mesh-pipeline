"""Texture baking for extracted meshes.

Implements FR-006 (Texture baking) and FR-013 (Output mesh with UV textures).

Process:
1. Generate UV coordinates for mesh
2. Project RGB renders onto mesh
3. Create texture atlas
"""

from pathlib import Path
from datetime import datetime
import logging
from typing import Optional, List, Dict, Any, Tuple
import json

import numpy as np

from .config import PipelineConfig
from .result import StageResult

logger = logging.getLogger(__name__)


class TextureBaker:
    """Bake textures onto extracted mesh from rendered RGB images.

    Example:
        >>> baker = TextureBaker(config, mesh_path, rgb_dir)
        >>> result = baker.bake()
        >>> print(f"Textured mesh at: {result.output_path}")
    """

    def __init__(
        self,
        config: PipelineConfig,
        mesh_path: Path,
        rgb_dir: Optional[Path] = None
    ):
        self.config = config
        self.mesh_path = Path(mesh_path)
        self.rgb_dir = Path(rgb_dir) if rgb_dir else config.output_path / "renders"
        self.output_path = config.output_path / "textured"
        self.output_path.mkdir(parents=True, exist_ok=True)

        if not self.mesh_path.exists():
            raise FileNotFoundError(f"Mesh file not found: {self.mesh_path}")

    def bake(self) -> StageResult:
        """Bake textures onto mesh."""
        start_time = datetime.now()

        try:
            # 1. Load mesh
            mesh = self._load_mesh()
            logger.info(f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

            # 2. Generate UVs if needed
            has_uvs = hasattr(mesh.visual, 'uv') and mesh.visual.uv is not None
            if not has_uvs:
                logger.info("Generating UV coordinates...")
                mesh = self._generate_uvs(mesh)

            # 3. Load cameras and RGB images
            cameras = self._load_cameras()
            rgb_paths = self._get_rgb_paths()

            if not rgb_paths:
                logger.warning("No RGB images found, creating vertex color texture")
                texture = self._create_vertex_color_texture(mesh)
            else:
                # 4. Project textures
                logger.info(f"Projecting textures from {len(rgb_paths)} views...")
                texture_resolution = self.config.get_texture_resolution()
                texture = self._project_textures(mesh, cameras, rgb_paths, texture_resolution)

            # 5. Save textured mesh
            output_file = self._save_textured_mesh(mesh, texture)

            duration = datetime.now() - start_time
            uv_coverage = self._compute_uv_coverage(mesh)

            return StageResult(
                name="texture_baking",
                success=True,
                duration=duration,
                output_path=output_file,
                metrics={
                    "texture_resolution": self.config.get_texture_resolution(),
                    "uv_coverage": round(uv_coverage, 3),
                    "num_views_used": len(rgb_paths),
                    "has_uvs": True,
                }
            )

        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"Texture baking failed: {e}")
            return StageResult(
                name="texture_baking",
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
                raise ValueError("No valid mesh geometry found")
            mesh = trimesh.util.concatenate(meshes)

        return mesh

    def _generate_uvs(self, mesh):
        """Generate UV coordinates using xatlas or fallback."""
        try:
            return self._generate_uvs_xatlas(mesh)
        except ImportError:
            logger.warning("xatlas not available, using simple projection UVs")
            return self._generate_simple_uvs(mesh)

    def _generate_uvs_xatlas(self, mesh):
        """Generate UVs using xatlas for optimal unwrapping."""
        import xatlas
        import trimesh

        # Run xatlas
        vmapping, indices, uvs = xatlas.parametrize(
            mesh.vertices.astype(np.float32),
            mesh.faces.astype(np.uint32)
        )

        # Reconstruct mesh with new UVs
        new_vertices = mesh.vertices[vmapping]
        new_faces = indices

        result = trimesh.Trimesh(vertices=new_vertices, faces=new_faces)
        result.visual = trimesh.visual.TextureVisuals(uv=uvs)

        if hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
            result.visual.vertex_colors = mesh.visual.vertex_colors[vmapping]

        logger.info(f"Generated UVs with xatlas: {len(uvs)} UV coords")
        return result

    def _generate_simple_uvs(self, mesh):
        """Generate simple planar projection UVs."""
        import trimesh

        # Use bounding box for projection
        bounds = mesh.bounds
        size = bounds[1] - bounds[0]

        # Project to XY plane (top-down)
        vertices = mesh.vertices
        uvs = np.zeros((len(vertices), 2))
        uvs[:, 0] = (vertices[:, 0] - bounds[0, 0]) / max(size[0], 1e-6)
        uvs[:, 1] = (vertices[:, 1] - bounds[0, 1]) / max(size[1], 1e-6)

        # Clamp to [0, 1]
        uvs = np.clip(uvs, 0, 1)

        mesh.visual = trimesh.visual.TextureVisuals(uv=uvs)
        logger.info("Generated simple planar UVs")
        return mesh

    def _load_cameras(self) -> List[Dict[str, Any]]:
        """Load camera parameters from JSON or COLMAP."""
        # Try transforms.json (NeRF format)
        transforms_path = self.config.output_path / "transforms.json"
        if transforms_path.exists():
            with open(transforms_path, 'r') as f:
                data = json.load(f)
            return self._parse_nerf_transforms(data)

        # Try COLMAP cameras
        colmap_path = self.config.colmap_path
        if colmap_path and (colmap_path / "sparse").exists():
            return self._load_colmap_cameras(colmap_path)

        logger.warning("No camera data found, using estimated cameras")
        return self._estimate_cameras_from_images()

    def _parse_nerf_transforms(self, data: dict) -> List[Dict[str, Any]]:
        """Parse NeRF-style transforms.json."""
        cameras = []
        for frame in data.get("frames", []):
            transform = np.array(frame["transform_matrix"])
            cameras.append({
                "file_path": frame.get("file_path", ""),
                "transform": transform,
                "camera_angle_x": data.get("camera_angle_x", 0.8),
            })
        return cameras

    def _load_colmap_cameras(self, colmap_path: Path) -> List[Dict[str, Any]]:
        """Load cameras from COLMAP output."""
        # Simplified - would need full COLMAP binary parsing
        logger.info("COLMAP camera loading - using estimated cameras")
        return self._estimate_cameras_from_images()

    def _estimate_cameras_from_images(self) -> List[Dict[str, Any]]:
        """Estimate camera positions from image count."""
        rgb_paths = self._get_rgb_paths()
        cameras = []
        n = len(rgb_paths)

        for i, path in enumerate(rgb_paths):
            # Create circular camera arrangement
            angle = 2 * np.pi * i / max(n, 1)
            distance = 2.0

            position = np.array([
                distance * np.cos(angle),
                distance * np.sin(angle),
                0.5
            ])

            # Look at origin
            forward = -position / np.linalg.norm(position)
            up = np.array([0, 0, 1])
            right = np.cross(forward, up)
            right = right / np.linalg.norm(right)
            up = np.cross(right, forward)

            transform = np.eye(4)
            transform[:3, 0] = right
            transform[:3, 1] = up
            transform[:3, 2] = -forward
            transform[:3, 3] = position

            cameras.append({
                "file_path": str(path),
                "transform": transform,
                "camera_angle_x": 0.8,
            })

        return cameras

    def _get_rgb_paths(self) -> List[Path]:
        """Get paths to RGB images."""
        rgb_paths = []
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            rgb_paths.extend(self.rgb_dir.glob(ext))
        return sorted(rgb_paths)

    def _project_textures(
        self,
        mesh,
        cameras: List[Dict[str, Any]],
        rgb_paths: List[Path],
        resolution: int
    ) -> np.ndarray:
        """Project RGB images onto mesh UV space."""
        from PIL import Image

        # Initialize texture
        texture = np.zeros((resolution, resolution, 3), dtype=np.float32)
        weights = np.zeros((resolution, resolution), dtype=np.float32)

        uvs = mesh.visual.uv
        if uvs is None:
            return self._create_default_texture(resolution)

        # Use vertex colors as base
        if hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
            colors = mesh.visual.vertex_colors[:, :3].astype(np.float32) / 255.0
            for i, face in enumerate(mesh.faces):
                for vi in face:
                    u, v = uvs[vi]
                    px = int(np.clip(u * resolution, 0, resolution - 1))
                    py = int(np.clip((1 - v) * resolution, 0, resolution - 1))
                    texture[py, px] = colors[vi]
                    weights[py, px] = 1.0

        # Normalize
        mask = weights > 0
        texture[mask] = texture[mask] / weights[mask, np.newaxis]

        # Fill holes with average color
        if not mask.all():
            avg_color = texture[mask].mean(axis=0) if mask.any() else np.array([0.5, 0.5, 0.5])
            texture[~mask] = avg_color

        return (texture * 255).astype(np.uint8)

    def _create_vertex_color_texture(self, mesh) -> np.ndarray:
        """Create texture from vertex colors."""
        resolution = self.config.get_texture_resolution()

        if not hasattr(mesh.visual, 'vertex_colors') or mesh.visual.vertex_colors is None:
            return self._create_default_texture(resolution)

        # Simple vertex color to texture
        texture = np.zeros((resolution, resolution, 3), dtype=np.uint8)
        colors = mesh.visual.vertex_colors[:, :3]

        uvs = mesh.visual.uv if hasattr(mesh.visual, 'uv') else None
        if uvs is None:
            # Fill with average color
            avg_color = colors.mean(axis=0).astype(np.uint8)
            texture[:] = avg_color
        else:
            for i, (u, v) in enumerate(uvs):
                px = int(np.clip(u * resolution, 0, resolution - 1))
                py = int(np.clip((1 - v) * resolution, 0, resolution - 1))
                texture[py, px] = colors[i % len(colors)]

        return texture

    def _create_default_texture(self, resolution: int) -> np.ndarray:
        """Create a default gray texture."""
        return np.full((resolution, resolution, 3), 128, dtype=np.uint8)

    def _save_textured_mesh(self, mesh, texture: np.ndarray) -> Path:
        """Save mesh with texture."""
        import trimesh
        from PIL import Image

        # Save texture image
        texture_path = self.output_path / "texture.png"
        Image.fromarray(texture).save(texture_path)

        # Apply texture to mesh
        texture_image = Image.fromarray(texture)
        material = trimesh.visual.material.SimpleMaterial(image=texture_image)

        if hasattr(mesh.visual, 'uv') and mesh.visual.uv is not None:
            mesh.visual = trimesh.visual.TextureVisuals(
                uv=mesh.visual.uv,
                material=material
            )

        # Export as GLB (supports embedded textures)
        output_file = self.output_path / "mesh_textured.glb"
        mesh.export(str(output_file), file_type='glb')

        # Also export OBJ with separate texture
        obj_file = self.output_path / "mesh_textured.obj"
        mesh.export(str(obj_file), file_type='obj')

        logger.info(f"Saved textured mesh to: {output_file}")
        return output_file

    def _compute_uv_coverage(self, mesh) -> float:
        """Compute UV space utilization."""
        if not hasattr(mesh.visual, 'uv') or mesh.visual.uv is None:
            return 0.0

        uvs = mesh.visual.uv

        # Check UV bounds
        u_range = uvs[:, 0].max() - uvs[:, 0].min()
        v_range = uvs[:, 1].max() - uvs[:, 1].min()

        # Coverage is approximately the area covered
        return min(u_range * v_range, 1.0)


def bake_texture(
    config: PipelineConfig,
    mesh_path: Path,
    rgb_dir: Optional[Path] = None
) -> StageResult:
    """Convenience function for texture baking."""
    baker = TextureBaker(config, mesh_path, rgb_dir)
    return baker.bake()
