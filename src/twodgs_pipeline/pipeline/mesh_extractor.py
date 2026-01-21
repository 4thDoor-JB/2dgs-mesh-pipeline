"""TSDF-based mesh extraction from depth renders."""

import subprocess
import sys
from pathlib import Path
from datetime import datetime
import logging
import numpy as np

from .config import PipelineConfig, ExportFormat
from .result import StageResult

logger = logging.getLogger(__name__)


class TSDFMeshExtractor:
    """Extract mesh using TSDF fusion on depth renders.
    
    This is the key differentiator from 3DGS: since 2D Gaussians are
    surface-aligned, the depth renders are much cleaner, resulting
    in better mesh extraction.
    """
    
    def __init__(self, config: PipelineConfig, model_path: Path):
        self.config = config
        self.model_path = model_path
        self.output_path = config.output_path / "mesh"
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        self.twodgs_path = self._find_2dgs()
    
    def _find_2dgs(self) -> Path:
        """Find 2DGS repository."""
        possible_paths = [
            Path(__file__).parent.parent.parent.parent / "submodules" / "2d-gaussian-splatting",
            Path.home() / "2d-gaussian-splatting",
        ]
        
        for p in possible_paths:
            if (p / "scripts" / "extract_mesh.py").exists() or (p / "scripts" / "mesh_extraction.py").exists():
                return p
        
        raise RuntimeError("2D Gaussian Splatting not found")
    
    def extract(self) -> StageResult:
        """Extract mesh via TSDF fusion."""
        start_time = datetime.now()
        
        try:
            # Find extraction script
            extract_script = self.twodgs_path / "scripts" / "extract_mesh.py"
            if not extract_script.exists():
                extract_script = self.twodgs_path / "scripts" / "mesh_extraction.py"
            
            cmd = [
                sys.executable, str(extract_script),
                "-m", str(self.model_path),
                "--mesh_res", str(self.config.get_mesh_resolution()),
                "--voxel_size", str(self.config.get_tsdf_voxel_size()),
                "--sdf_trunc", str(self.config.get_tsdf_sdf_trunc()),
            ]
            
            logger.info(f"Extracting mesh at resolution {self.config.get_mesh_resolution()}...")
            subprocess.run(cmd, check=True)
            
            # Find output mesh
            mesh_files = list(self.model_path.rglob("*.ply"))
            if not mesh_files:
                raise RuntimeError("No mesh file generated")
            
            source_mesh = max(mesh_files, key=lambda p: p.stat().st_mtime)
            
            # Load and export to desired format
            mesh_data = self._load_mesh(source_mesh)
            output_file = self._export_mesh(mesh_data)
            
            duration = datetime.now() - start_time
            
            return StageResult(
                name="mesh_extraction",
                success=True,
                duration=duration,
                output_path=output_file,
                metrics={
                    "vertex_count": mesh_data['vertex_count'],
                    "face_count": mesh_data['face_count'],
                    "mesh_resolution": self.config.get_mesh_resolution(),
                    "voxel_size": self.config.get_tsdf_voxel_size()
                }
            )
            
        except Exception as e:
            duration = datetime.now() - start_time
            logger.error(f"Mesh extraction failed: {e}")
            return StageResult(
                name="mesh_extraction",
                success=False,
                duration=duration,
                error=str(e)
            )
    
    def _load_mesh(self, path: Path) -> dict:
        """Load mesh from file."""
        import trimesh
        
        mesh = trimesh.load(str(path))
        
        return {
            'mesh': mesh,
            'vertices': np.array(mesh.vertices),
            'faces': np.array(mesh.faces),
            'vertex_count': len(mesh.vertices),
            'face_count': len(mesh.faces),
        }
    
    def _export_mesh(self, mesh_data: dict) -> Path:
        """Export mesh to configured format."""
        mesh = mesh_data['mesh']
        fmt = self.config.export_format
        
        # Map format to extension
        ext_map = {
            ExportFormat.FBX: '.glb',  # Fallback since trimesh doesn't do FBX
            ExportFormat.GLB: '.glb',
            ExportFormat.GLTF: '.gltf',
            ExportFormat.OBJ: '.obj',
            ExportFormat.PLY: '.ply',
        }
        
        ext = ext_map.get(fmt, '.glb')
        output_file = self.output_path / f"mesh{ext}"
        
        mesh.export(str(output_file))
        logger.info(f"Exported mesh to: {output_file}")
        
        return output_file
