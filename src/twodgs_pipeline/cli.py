"""CLI for 2DGS Mesh Pipeline.

Implements FR-030 (CLI subcommands), FR-031 (Progress reporting),
FR-033 (Dry-run mode), and YAML config file support.
"""

import sys
import click
from pathlib import Path
from typing import Optional

from .pipeline import (
    PipelineConfig, TwoDGSPipeline, QualityPreset, ExportFormat,
    MeshPostProcessor, TextureBaker, MeshExporter, CoordinateSystem,
    detect_oom_risk, get_gpu_info, recommend_preset_for_vram,
)


class ProgressReporter:
    """Progress reporter for CLI output."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.current_stage = None
        self.progress_bar = None

    def on_stage_start(self, stage: str) -> None:
        """Called when a stage starts."""
        self.current_stage = stage
        click.echo(f"\n[{stage.upper()}] Starting...")

    def on_stage_complete(self, stage: str, result) -> None:
        """Called when a stage completes."""
        if result.success:
            click.echo(click.style(f"[{stage.upper()}] Completed in {result.duration}", fg='green'))
        else:
            click.echo(click.style(f"[{stage.upper()}] Failed: {result.error}", fg='red'))

    def on_progress(self, stage: str, current: int, total: int) -> None:
        """Called during stage progress."""
        if self.verbose:
            pct = (current / total) * 100 if total > 0 else 0
            click.echo(f"  Progress: {current}/{total} ({pct:.1f}%)", nl=False)
            click.echo('\r', nl=False)


@click.group()
@click.version_option(version="0.1.0")
def main():
    """2DGS Mesh Pipeline - High-quality mesh extraction using 2D Gaussian Splatting."""
    pass


@main.command()
@click.option('--colmap', '-c', type=click.Path(exists=True), required=True,
              help='Path to COLMAP data')
@click.option('--output', '-o', type=click.Path(), default='./output', help='Output directory')
@click.option('--quality', '-q', type=click.Choice(['draft', 'medium', 'high', 'ultra']),
              default='medium', help='Quality preset')
@click.option('--config', type=click.Path(exists=True), help='YAML config file')
@click.option('--mesh-res', type=int, help='Mesh resolution override')
@click.option('--format', '-f', type=click.Choice(['glb', 'gltf', 'obj', 'ply']),
              default='glb', help='Output mesh format')
@click.option('--gpu', type=int, default=0, help='GPU device ID')
@click.option('--texture/--no-texture', default=False, help='Enable texture baking')
@click.option('--postprocess/--no-postprocess', default=True, help='Enable post-processing')
@click.option('--dry-run', is_flag=True, help='Validate without running')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
def run(colmap, output, quality, config, mesh_res, format, gpu, texture, postprocess, dry_run, verbose):
    """Run the full pipeline: train, render, extract, and export.

    Example:
        2dgs-pipeline run --colmap ./colmap_data/ --output ./output/ --quality high
    """
    # Load config from YAML if provided
    if config:
        pipeline_config = PipelineConfig.load(
            yaml_path=Path(config),
            colmap_path=Path(colmap),
            output_path=Path(output)
        )
        # Override with CLI args
        if quality:
            pipeline_config.quality = QualityPreset(quality)
    else:
        pipeline_config = PipelineConfig(
            colmap_path=Path(colmap),
            output_path=Path(output),
            quality=QualityPreset(quality),
            mesh_resolution=mesh_res,
            export_format=ExportFormat(format.upper()),
            gpu_id=gpu,
            verbose=verbose
        )

    # Dry-run mode
    if dry_run:
        click.echo("Validating configuration...")
        pipeline = TwoDGSPipeline(pipeline_config)
        validation = pipeline.validate()

        if validation["valid"]:
            click.echo(click.style("\n✓ Configuration valid", fg='green'))
        else:
            click.echo(click.style("\n✗ Configuration invalid", fg='red'))

        if validation["issues"]:
            click.echo("\nIssues:")
            for issue in validation["issues"]:
                click.echo(click.style(f"  ✗ {issue}", fg='red'))

        if validation["warnings"]:
            click.echo("\nWarnings:")
            for warning in validation["warnings"]:
                click.echo(click.style(f"  ! {warning}", fg='yellow'))

        click.echo("\nConfiguration:")
        for key, value in validation["config_summary"].items():
            click.echo(f"  {key}: {value}")

        return

    # Run pipeline
    pipeline = TwoDGSPipeline(pipeline_config)

    # Set up progress reporting
    reporter = ProgressReporter(verbose)
    pipeline.on_stage_start = reporter.on_stage_start
    pipeline.on_stage_complete = reporter.on_stage_complete
    pipeline.on_progress = reporter.on_progress

    result = pipeline.run(
        include_postprocess=postprocess,
        include_texture=texture
    )

    if result.success:
        click.echo(click.style("\n✓ Pipeline completed!", fg='green'))
        click.echo(f"  Mesh: {result.mesh_path}")
        click.echo(f"  Vertices: {result.vertex_count:,}")
        click.echo(f"  Faces: {result.face_count:,}")
        click.echo(f"  Quality Grade: {result.get_quality_grade()}")
    else:
        click.echo(click.style("\n✗ Pipeline failed!", fg='red'))
        raise SystemExit(1)


@main.command()
@click.option('--colmap', '-c', type=click.Path(exists=True), required=True,
              help='Path to COLMAP data')
@click.option('--output', '-o', type=click.Path(), default='./output', help='Output directory')
@click.option('--quality', '-q', type=click.Choice(['draft', 'medium', 'high', 'ultra']),
              default='medium', help='Quality preset')
@click.option('--iterations', type=int, help='Training iterations override')
@click.option('--resume/--no-resume', default=True, help='Resume from checkpoint')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
def train(colmap, output, quality, iterations, resume, verbose):
    """Train 2DGS model only.

    Example:
        2dgs-pipeline train --colmap ./colmap_data/ --iterations 30000
    """
    from .pipeline import TwoDGSTrainer

    config = PipelineConfig(
        colmap_path=Path(colmap),
        output_path=Path(output),
        quality=QualityPreset(quality),
        verbose=verbose
    )

    if iterations:
        config.iterations = iterations

    trainer = TwoDGSTrainer(config)

    click.echo(f"Training 2DGS model...")
    click.echo(f"  COLMAP: {colmap}")
    click.echo(f"  Iterations: {config.get_iterations()}")

    result = trainer.train(resume=resume)

    if result.success:
        click.echo(click.style(f"\n✓ Training completed in {result.duration}", fg='green'))
        click.echo(f"  Model: {result.output_path}")
    else:
        click.echo(click.style(f"\n✗ Training failed: {result.error}", fg='red'))
        raise SystemExit(1)


@main.command()
@click.option('--model', '-m', type=click.Path(exists=True), required=True,
              help='Path to trained model')
@click.option('--output', '-o', type=click.Path(), default='./output', help='Output directory')
@click.option('--include-rgb/--no-rgb', default=True, help='Include RGB renders')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
def render(model, output, include_rgb, verbose):
    """Render depth/normal maps from trained model.

    Example:
        2dgs-pipeline render --model ./output/training/model/
    """
    from .pipeline import DepthRenderer

    config = PipelineConfig(
        colmap_path=Path("."),  # Not needed for rendering
        output_path=Path(output),
        verbose=verbose
    )

    renderer = DepthRenderer(config, Path(model))

    click.echo(f"Rendering depth maps...")
    click.echo(f"  Model: {model}")

    result = renderer.render(include_rgb=include_rgb)

    if result.success:
        click.echo(click.style(f"\n✓ Rendering completed in {result.duration}", fg='green'))
        click.echo(f"  Depth maps: {result.metrics.get('num_depth_renders', 0)}")
        click.echo(f"  Normal maps: {result.metrics.get('num_normal_renders', 0)}")
        if include_rgb:
            click.echo(f"  RGB renders: {result.metrics.get('num_rgb_renders', 0)}")
    else:
        click.echo(click.style(f"\n✗ Rendering failed: {result.error}", fg='red'))
        raise SystemExit(1)


@main.command()
@click.option('--model', '-m', type=click.Path(exists=True), required=True,
              help='Path to trained model')
@click.option('--output', '-o', type=click.Path(), default='./output', help='Output directory')
@click.option('--quality', '-q', type=click.Choice(['draft', 'medium', 'high', 'ultra']),
              default='medium', help='Quality preset')
@click.option('--voxel-size', type=float, help='TSDF voxel size override')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
def extract(model, output, quality, voxel_size, verbose):
    """Extract mesh from rendered depth maps.

    Example:
        2dgs-pipeline extract --model ./output/training/model/
    """
    from .pipeline import TSDFMeshExtractor

    config = PipelineConfig(
        colmap_path=Path("."),
        output_path=Path(output),
        quality=QualityPreset(quality),
        verbose=verbose
    )

    if voxel_size:
        config.voxel_size = voxel_size

    extractor = TSDFMeshExtractor(config, Path(model))

    click.echo(f"Extracting mesh...")
    click.echo(f"  Quality: {quality}")
    click.echo(f"  Voxel size: {config.get_voxel_size()}")

    result = extractor.extract()

    if result.success:
        click.echo(click.style(f"\n✓ Extraction completed in {result.duration}", fg='green'))
        click.echo(f"  Mesh: {result.output_path}")
        click.echo(f"  Vertices: {result.metrics.get('vertex_count', 0):,}")
        click.echo(f"  Faces: {result.metrics.get('face_count', 0):,}")
    else:
        click.echo(click.style(f"\n✗ Extraction failed: {result.error}", fg='red'))
        raise SystemExit(1)


@main.command('export')
@click.option('--mesh', '-m', type=click.Path(exists=True), required=True,
              help='Path to mesh file')
@click.option('--output', '-o', type=click.Path(), default='./output', help='Output directory')
@click.option('--format', '-f', type=click.Choice(['glb', 'gltf', 'obj', 'ply']),
              default='glb', help='Output format')
@click.option('--coord-system', type=click.Choice(['colmap', 'blender', 'unity', 'unreal']),
              default='colmap', help='Target coordinate system')
@click.option('--texture', type=click.Path(exists=True), help='Texture file to apply')
def export_cmd(mesh, output, format, coord_system, texture):
    """Export mesh to various formats.

    Example:
        2dgs-pipeline export --mesh ./mesh.ply --format glb --coord-system unity
    """
    config = PipelineConfig(
        colmap_path=Path("."),
        output_path=Path(output),
        export_format=ExportFormat(format.upper())
    )

    coord_map = {
        'colmap': CoordinateSystem.COLMAP,
        'blender': CoordinateSystem.BLENDER,
        'unity': CoordinateSystem.UNITY,
        'unreal': CoordinateSystem.UNREAL,
    }

    exporter = MeshExporter(config, Path(mesh))

    click.echo(f"Exporting mesh...")
    click.echo(f"  Input: {mesh}")
    click.echo(f"  Format: {format.upper()}")
    click.echo(f"  Coordinate system: {coord_system}")

    result = exporter.export(
        format=ExportFormat(format.upper()),
        coordinate_system=coord_map[coord_system],
        texture_path=Path(texture) if texture else None
    )

    if result.success:
        click.echo(click.style(f"\n✓ Export completed", fg='green'))
        click.echo(f"  Output: {result.output_path}")
        click.echo(f"  Size: {result.metrics.get('file_size_mb', 0):.2f} MB")
    else:
        click.echo(click.style(f"\n✗ Export failed: {result.error}", fg='red'))
        raise SystemExit(1)


@main.command()
@click.option('--mesh', '-m', type=click.Path(exists=True), required=True,
              help='Path to mesh file')
@click.option('--output', '-o', type=click.Path(), help='Output mesh path')
@click.option('--smooth', type=int, default=0, help='Smoothing iterations')
@click.option('--decimate', type=int, help='Target face count')
def postprocess(mesh, output, smooth, decimate):
    """Post-process mesh (smooth, decimate).

    Example:
        2dgs-pipeline postprocess --mesh ./mesh.ply --smooth 3 --decimate 100000
    """
    from .pipeline import quick_clean

    click.echo(f"Post-processing mesh...")
    click.echo(f"  Input: {mesh}")
    click.echo(f"  Smoothing iterations: {smooth}")
    if decimate:
        click.echo(f"  Target faces: {decimate:,}")

    output_path = quick_clean(
        mesh_path=mesh,
        output_path=output,
        smooth_iterations=smooth,
        target_faces=decimate
    )

    click.echo(click.style(f"\n✓ Post-processing completed", fg='green'))
    click.echo(f"  Output: {output_path}")


@main.command()
def status():
    """Check system status and GPU info."""
    click.echo("System Status")
    click.echo("=" * 40)

    # CUDA
    try:
        import torch
        if torch.cuda.is_available():
            click.echo(click.style("✓ CUDA available", fg='green'))
            device_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            click.echo(f"  Device: {device_name}")
            click.echo(f"  VRAM: {vram:.1f} GB")

            # Recommend preset
            recommended = recommend_preset_for_vram(vram)
            click.echo(f"  Recommended preset: {recommended}")

            # Check OOM risk
            oom_risk = detect_oom_risk("medium")
            if oom_risk:
                click.echo(click.style(f"  Warning: {oom_risk}", fg='yellow'))
        else:
            click.echo(click.style("✗ CUDA not available", fg='red'))
    except ImportError:
        click.echo(click.style("✗ PyTorch not installed", fg='red'))

    click.echo()

    # 2DGS
    import os
    twodgs_paths = [
        Path(__file__).parent.parent / "submodules" / "2d-gaussian-splatting",
        Path.home() / "2d-gaussian-splatting",
        Path(os.environ.get("TWODGS_PATH", "")) if os.environ.get("TWODGS_PATH") else None,
    ]
    twodgs_found = False
    for p in twodgs_paths:
        if p and p.exists() and (p / "train.py").exists():
            click.echo(click.style("✓ 2DGS found", fg='green'))
            click.echo(f"  Path: {p}")
            twodgs_found = True
            break

    if not twodgs_found:
        click.echo(click.style("✗ 2DGS not found", fg='red'))
        click.echo("  Clone with: git clone --recursive https://github.com/hbb1/2d-gaussian-splatting.git")
        click.echo("  Or set TWODGS_PATH environment variable")

    click.echo()

    # Dependencies
    deps = [
        ("Open3D", "open3d"),
        ("trimesh", "trimesh"),
        ("NumPy", "numpy"),
        ("PyYAML", "yaml"),
        ("PIL", "PIL"),
        ("xatlas (optional)", "xatlas"),
    ]

    click.echo("Dependencies:")
    for name, pkg in deps:
        try:
            __import__(pkg)
            click.echo(click.style(f"  ✓ {name}", fg='green'))
        except ImportError:
            if "optional" in name:
                click.echo(click.style(f"  - {name} (not installed)", fg='yellow'))
            else:
                click.echo(click.style(f"  ✗ {name} not installed", fg='red'))


@main.command()
@click.option('--output', '-o', type=click.Path(), default='./config.yaml',
              help='Output config file path')
@click.option('--quality', '-q', type=click.Choice(['draft', 'medium', 'high', 'ultra']),
              default='medium', help='Quality preset')
def init(output, quality):
    """Generate a template configuration file.

    Example:
        2dgs-pipeline init --output my_config.yaml --quality high
    """
    config = PipelineConfig(
        colmap_path=Path("./colmap_data"),
        output_path=Path("./output"),
        quality=QualityPreset(quality)
    )

    config.to_yaml(Path(output))

    click.echo(click.style(f"✓ Configuration file created: {output}", fg='green'))
    click.echo("\nEdit the file and run with:")
    click.echo(f"  2dgs-pipeline run --config {output} --colmap /path/to/colmap")


@main.command()
@click.option('--output', '-o', type=click.Path(), required=True, help='Output directory to check')
def info(output):
    """Show information about a pipeline output directory."""
    output_path = Path(output)

    if not output_path.exists():
        click.echo(click.style(f"✗ Directory not found: {output}", fg='red'))
        raise SystemExit(1)

    click.echo(f"Pipeline Output: {output}")
    click.echo("=" * 40)

    # Check for result.json
    result_file = output_path / "result.json"
    if result_file.exists():
        import json
        with open(result_file) as f:
            result = json.load(f)

        click.echo(f"Status: {'✓ Success' if result['success'] else '✗ Failed'}")
        click.echo(f"Quality Preset: {result.get('quality_preset', 'N/A')}")
        click.echo(f"Duration: {result.get('total_duration_seconds', 0):.1f}s")

        if result.get('mesh_path'):
            click.echo(f"\nMesh:")
            click.echo(f"  Path: {result['mesh_path']}")
            click.echo(f"  Vertices: {result.get('vertex_count', 0):,}")
            click.echo(f"  Faces: {result.get('face_count', 0):,}")

        if result.get('metrics'):
            metrics = result['metrics']
            if metrics.get('psnr'):
                click.echo(f"\nQuality Metrics:")
                click.echo(f"  PSNR: {metrics.get('psnr', 'N/A')} dB")
                click.echo(f"  SSIM: {metrics.get('ssim', 'N/A')}")

        click.echo(f"\nStages:")
        for name, stage in result.get('stages', {}).items():
            status = '✓' if stage['success'] else '✗'
            click.echo(f"  {status} {name}: {stage.get('duration_seconds', 0):.1f}s")
    else:
        click.echo("No result.json found")

    # Check for checkpoint
    checkpoint_file = output_path / "checkpoint.json"
    if checkpoint_file.exists():
        import json
        with open(checkpoint_file) as f:
            checkpoint = json.load(f)
        click.echo(f"\nCheckpoint:")
        click.echo(f"  Completed stages: {checkpoint.get('completed_stages', [])}")
        click.echo(f"  Last update: {checkpoint.get('timestamp', 'N/A')}")


if __name__ == '__main__':
    main()
