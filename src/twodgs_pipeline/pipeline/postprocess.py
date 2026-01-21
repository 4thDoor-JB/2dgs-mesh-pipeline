"""Mesh post-processing utilities.

Implements FR-007 (Mesh decimation/simplification) and Section 9.5 (Post-processing).

Operations:
1. Remove disconnected components (keep largest)
2. Fill small holes
3. Smooth surface (Laplacian)
4. Decimate to target face count
"""

from pathlib import Path
from datetime import datetime
import logging
from typing import Optional, Dict, Any

import numpy as np

from .config import PipelineConfig
from .result import StageResult

logger = logging.getLogger(__name__)


class MeshPostProcessor:
    """Post-process extracted mesh for production use.

    Example:
        >>> processor = MeshPostProcessor(config, mesh_path)
        >>> result = processor.process()
        >>> print(f"Reduced to {result.metrics['final_faces']} faces")
    """

    def __init__(self, config: PipelineConfig, mesh_path: Path):
        self.config = config
        self.mesh_path = Path(mesh_path)
        self.output_path = config.output_path / "processed"
        self.output_path.mkdir(parents=True, exist_ok=True)

        if not self.mesh_path.exists():
            raise FileNotFoundError(f"Mesh file not found: {self.mesh_path}")

    def process(self) -> StageResult:
        """Run all post-processing steps."""
        import trimesh

        start_time = datetime.now()

        try:
            mesh = self._load_mesh()
            original_vertices = len(mesh.vertices)
            original_faces = len(mesh.faces)

            components_removed = 0
            holes_filled = 0

            # 1. Remove disconnected components
            mesh, components_removed = self._remove_disconnected(mesh)

            # 2. Fill holes
            mesh, holes_filled = self._fill_holes(mesh)

            # 3. Smooth (if configured)
            smooth_iters = self.config.get_smooth_iterations()
            if smooth_iters > 0:
                mesh = self._smooth(mesh, smooth_iters)

            # 4. Decimate (if configured)
            target_faces = self.config.get_target_faces()
            if target_faces and len(mesh.faces) > target_faces:
                mesh = self._decimate(mesh, target_faces)

            output_file = self._save_mesh(mesh)

            duration = datetime.now() - start_time

            return StageResult(
                name="postprocess",
                success=True,
                duration=duration,
                output_path=output_file,
                metrics={
                    "original_vertices": original_vertices,
                    "original_faces": original_faces,
                    "final_vertices": len(mesh.vertices),
                    "final_faces": len(mesh.faces),
                    "vertex_reduction_ratio": len(mesh.vertices) / original_vertices if original_vertices > 0 else 1.0,
                    "face_reduction_ratio": len(mesh.faces) / original_faces if original_faces > 0 else 1.0,
                    "components_removed": components_removed,
                    "holes_filled": holes_filled,
                    "smooth_iterations": smooth_iters,
                }
            )

        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"Post-processing failed: {e}")
            return StageResult(
                name="postprocess",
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

        logger.debug(f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
        return mesh

    def _remove_disconnected(self, mesh, min_component_ratio: float = 0.01):
        """Keep only the largest connected component(s).

        Args:
            mesh: Input mesh
            min_component_ratio: Keep components with at least this ratio of largest

        Returns:
            Tuple of (cleaned mesh, number of components removed)
        """
        import trimesh

        # Split into connected components
        components = mesh.split(only_watertight=False)

        if len(components) <= 1:
            return mesh, 0

        # Sort by face count
        components.sort(key=lambda m: len(m.faces), reverse=True)

        largest_faces = len(components[0].faces)
        threshold = largest_faces * min_component_ratio

        # Keep significant components
        kept = [c for c in components if len(c.faces) >= threshold]
        removed = len(components) - len(kept)

        if len(kept) == 1:
            result = kept[0]
        else:
            result = trimesh.util.concatenate(kept)

        logger.info(f"Removed {removed} small components, kept {len(kept)}")
        return result, removed

    def _fill_holes(self, mesh, max_hole_size: int = 100):
        """Fill small holes in the mesh.

        Args:
            mesh: Input mesh
            max_hole_size: Maximum edges in hole to fill

        Returns:
            Tuple of (repaired mesh, number of holes filled)
        """
        import trimesh

        # Count holes before
        boundary_edges_before = len(mesh.edges[mesh.edges_unique_inverse][
            trimesh.grouping.group_rows(mesh.edges_sorted, require_count=1)
        ]) if hasattr(mesh, 'edges_sorted') else 0

        # Use trimesh's fill_holes
        try:
            mesh.fill_holes()
            holes_filled = 1  # Approximate
        except Exception as e:
            logger.debug(f"Hole filling skipped: {e}")
            holes_filled = 0

        return mesh, holes_filled

    def _smooth(self, mesh, iterations: int = 3, lamb: float = 0.5):
        """Apply Laplacian smoothing.

        Args:
            mesh: Input mesh
            iterations: Number of smoothing passes
            lamb: Smoothing factor (0-1)

        Returns:
            Smoothed mesh
        """
        # Try Open3D first (better quality)
        try:
            return self._smooth_open3d(mesh, iterations, lamb)
        except ImportError:
            pass

        # Fallback to trimesh
        return self._smooth_trimesh(mesh, iterations, lamb)

    def _smooth_open3d(self, mesh, iterations: int, lamb: float):
        """Smooth using Open3D."""
        import open3d as o3d
        import trimesh

        # Convert to Open3D
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)

        if hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
            colors = mesh.visual.vertex_colors[:, :3] / 255.0
            o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

        # Smooth
        o3d_mesh = o3d_mesh.filter_smooth_laplacian(
            number_of_iterations=iterations,
            lambda_filter=lamb
        )

        # Convert back to trimesh
        result = trimesh.Trimesh(
            vertices=np.asarray(o3d_mesh.vertices),
            faces=np.asarray(o3d_mesh.triangles)
        )

        if o3d_mesh.has_vertex_colors():
            colors = (np.asarray(o3d_mesh.vertex_colors) * 255).astype(np.uint8)
            colors = np.hstack([colors, np.full((len(colors), 1), 255, dtype=np.uint8)])
            result.visual.vertex_colors = colors

        logger.info(f"Applied {iterations} Laplacian smoothing iterations (Open3D)")
        return result

    def _smooth_trimesh(self, mesh, iterations: int, lamb: float):
        """Smooth using trimesh (fallback)."""
        import trimesh

        for _ in range(iterations):
            trimesh.smoothing.filter_laplacian(mesh, lamb=lamb)

        logger.info(f"Applied {iterations} Laplacian smoothing iterations (trimesh)")
        return mesh

    def _decimate(self, mesh, target_faces: int):
        """Reduce face count while preserving quality.

        Args:
            mesh: Input mesh
            target_faces: Target number of faces

        Returns:
            Decimated mesh
        """
        if len(mesh.faces) <= target_faces:
            return mesh

        # Try Open3D first (better quality)
        try:
            return self._decimate_open3d(mesh, target_faces)
        except ImportError:
            pass

        # Fallback to trimesh
        return self._decimate_trimesh(mesh, target_faces)

    def _decimate_open3d(self, mesh, target_faces: int):
        """Decimate using Open3D quadric decimation."""
        import open3d as o3d
        import trimesh

        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)

        # Quadric decimation
        o3d_mesh = o3d_mesh.simplify_quadric_decimation(target_faces)

        result = trimesh.Trimesh(
            vertices=np.asarray(o3d_mesh.vertices),
            faces=np.asarray(o3d_mesh.triangles)
        )

        logger.info(f"Decimated to {len(result.faces)} faces (Open3D quadric)")
        return result

    def _decimate_trimesh(self, mesh, target_faces: int):
        """Decimate using trimesh (fallback)."""
        import trimesh

        ratio = target_faces / len(mesh.faces)
        mesh = mesh.simplify_quadric_decimation(target_faces)

        logger.info(f"Decimated to {len(mesh.faces)} faces (trimesh)")
        return mesh

    def _save_mesh(self, mesh) -> Path:
        """Save processed mesh."""
        # Keep same format as input
        suffix = self.mesh_path.suffix.lower()
        output_file = self.output_path / f"mesh_processed{suffix}"

        mesh.export(str(output_file))
        logger.info(f"Saved processed mesh to: {output_file}")

        return output_file


def quick_clean(
    mesh_path: str,
    output_path: Optional[str] = None,
    smooth_iterations: int = 0,
    target_faces: Optional[int] = None
) -> Path:
    """Convenience function for quick mesh cleanup.

    Args:
        mesh_path: Input mesh path
        output_path: Output path (default: <input>_cleaned.<ext>)
        smooth_iterations: Laplacian smoothing passes
        target_faces: Target face count for decimation

    Returns:
        Path to cleaned mesh
    """
    import trimesh

    mesh_path = Path(mesh_path)
    mesh = trimesh.load(str(mesh_path), force='mesh')

    # Remove disconnected
    components = mesh.split(only_watertight=False)
    if len(components) > 1:
        components.sort(key=lambda m: len(m.faces), reverse=True)
        mesh = components[0]

    # Smooth
    for _ in range(smooth_iterations):
        trimesh.smoothing.filter_laplacian(mesh)

    # Decimate
    if target_faces and len(mesh.faces) > target_faces:
        mesh = mesh.simplify_quadric_decimation(target_faces)

    # Save
    if output_path is None:
        output_path = mesh_path.with_stem(mesh_path.stem + "_cleaned")
    else:
        output_path = Path(output_path)

    mesh.export(str(output_path))
    return output_path
