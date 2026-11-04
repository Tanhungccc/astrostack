#!/usr/bin/env python3
"""
GPU Performance Benchmark for AstroStack Phase 3

Compares CPU vs GPU performance for:
- Quality estimation (PSF fitting, FWHM, star detection)
- Registration (DFT correlation, RANSAC filtering)
- Stacking (sigma-clipping, weighted combining)

Tests with 10, 50, 100, 500, and 950 frames from Eagle Nebula dataset.
Target: <15 minutes for 950 frames on RTX 5060 (vs 2+ hours CPU).
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List
import sys

import numpy as np
from astropy.io import fits


def find_fits_files(directory: Path, limit: int = None) -> List[Path]:
    """Find FITS files in directory."""
    patterns = ["*.fits", "*.fit", "*.FITS", "*.FIT"]
    files = []
    for pattern in patterns:
        files.extend(sorted(directory.glob(pattern)))
    files = sorted(set(files))
    if limit:
        files = files[:limit]
    return files


def load_fits_data(paths: List[Path]) -> List[np.ndarray]:
    """Load FITS files into memory as float32."""
    images = []
    for path in paths:
        with fits.open(path, mode="readonly") as hdul:
            data = hdul[0].data
            if data is not None:
                images.append(np.asarray(data, dtype=np.float32))
    return images


def benchmark_quality_estimation(images: List[np.ndarray], use_gpu: bool = False) -> Dict:
    """Benchmark quality estimation (star detection, PSF fitting, FWHM)."""
    from astrostack.quality import compute_quality_score
    
    start = time.perf_counter()
    scores = []
    
    for img in images:
        score = compute_quality_score(img, use_gpu=use_gpu)
        scores.append(score.score)
    
    elapsed = time.perf_counter() - start
    
    return {
        "elapsed_seconds": elapsed,
        "images_per_second": len(images) / elapsed if elapsed > 0 else 0,
        "mean_score": float(np.mean(scores)),
        "scores": scores
    }


def benchmark_registration(images: List[np.ndarray], use_gpu: bool = False) -> Dict:
    """Benchmark image registration (DFT correlation, RANSAC)."""
    from astrostack.registration.pipeline import register_images
    
    if len(images) < 2:
        return {"elapsed_seconds": 0, "shifts": [], "error": "Need at least 2 images"}
    
    reference = images[0]
    start = time.perf_counter()
    shifts = []
    
    for img in images[1:]:
        result = register_images(reference, img, method="dft", use_gpu=use_gpu)
        shifts.append(result.translation)
    
    elapsed = time.perf_counter() - start
    
    return {
        "elapsed_seconds": elapsed,
        "registrations_per_second": len(shifts) / elapsed if elapsed > 0 else 0,
        "shifts": shifts
    }


def benchmark_stacking(images: List[np.ndarray], use_gpu: bool = False) -> Dict:
    """Benchmark stacking (sigma-clipping, weighted combining)."""
    from astrostack.stacking.sigma_rejection import sigma_reject
    
    start = time.perf_counter()
    
    # Stack images into 3D array
    stack = np.stack(images, axis=0)
    
    # Sigma-clip rejection
    result = sigma_reject(stack, sigma_low=4.0, sigma_high=4.0, use_gpu=use_gpu)
    
    elapsed = time.perf_counter() - start
    
    return {
        "elapsed_seconds": elapsed,
        "pixels_per_second": stack.size / elapsed if elapsed > 0 else 0,
        "rejected_pixels": int(np.sum(result.rejection_map)),
        "shape": list(stack.shape)
    }


def benchmark_full_pipeline(
    file_paths: List[Path],
    use_gpu: bool = False,
    batch_size: int = None
) -> Dict:
    """Benchmark complete pipeline: quality → registration → stacking."""
    from astrostack.integration.pipeline import IntegratedPipeline, ProcessingConfig
    import tempfile
    
    config = ProcessingConfig(use_gpu=use_gpu)
    if batch_size:
        config.batch_size = batch_size
    
    pipeline = IntegratedPipeline(config)
    
    with tempfile.NamedTemporaryFile(suffix=".fits", delete=False) as tmp:
        output_path = Path(tmp.name)
    
    try:
        start = time.perf_counter()
        result = pipeline.process(file_paths, output_path)
        elapsed = time.perf_counter() - start
        
        return {
            "elapsed_seconds": elapsed,
            "processed_count": result.processed_count,
            "rejected_count": result.rejected_count,
            "frames_per_second": result.processed_count / elapsed if elapsed > 0 else 0,
            "warnings": result.warnings
        }
    finally:
        if output_path.exists():
            output_path.unlink()


def run_benchmark_suite(
    data_dir: Path,
    frame_counts: List[int] = [10, 50, 100, 500, 950],
    output_file: Path = None
) -> Dict:
    """
    Run complete benchmark suite comparing CPU vs GPU.
    
    Args:
        data_dir: Directory containing Eagle Nebula FITS files
        frame_counts: Number of frames to test
        output_file: JSON file to save results
        
    Returns:
        Dict with benchmark results
    """
    
    # Check if GPU is available
    try:
        import astrostack_native
        has_gpu = astrostack_native.has_cuda()
    except (ImportError, AttributeError):
        has_gpu = False
        print("WARNING: Native CUDA module not available, GPU tests will be skipped")
    
    results = {
        "gpu_available": has_gpu,
        "data_directory": str(data_dir),
        "frame_counts": frame_counts,
        "benchmarks": {}
    }
    
    for count in frame_counts:
        print(f"\n{'='*60}")
        print(f"Benchmarking with {count} frames")
        print(f"{'='*60}")
        
        files = find_fits_files(data_dir, limit=count)
        if len(files) < count:
            print(f"WARNING: Only found {len(files)} files, expected {count}")
            count = len(files)
        
        if len(files) == 0:
            print(f"ERROR: No FITS files found in {data_dir}")
            continue
        
        print(f"Loading {len(files)} FITS files into memory...")
        images = load_fits_data(files)
        print(f"Loaded images with shape {images[0].shape}")
        
        count_key = f"{count}_frames"
        results["benchmarks"][count_key] = {
            "actual_count": len(images),
            "image_shape": list(images[0].shape),
            "cpu": {},
            "gpu": {}
        }
        
        # CPU benchmarks
        print(f"\n--- CPU Benchmarks ---")
        
        print("  Quality estimation...")
        results["benchmarks"][count_key]["cpu"]["quality"] = benchmark_quality_estimation(images, use_gpu=False)
        print(f"    {results['benchmarks'][count_key]['cpu']['quality']['elapsed_seconds']:.2f}s "
              f"({results['benchmarks'][count_key]['cpu']['quality']['images_per_second']:.2f} img/s)")
        
        print("  Registration...")
        results["benchmarks"][count_key]["cpu"]["registration"] = benchmark_registration(images, use_gpu=False)
        print(f"    {results['benchmarks'][count_key]['cpu']['registration']['elapsed_seconds']:.2f}s "
              f"({results['benchmarks'][count_key]['cpu']['registration']['registrations_per_second']:.2f} reg/s)")
        
        print("  Stacking...")
        results["benchmarks"][count_key]["cpu"]["stacking"] = benchmark_stacking(images, use_gpu=False)
        print(f"    {results['benchmarks'][count_key]['cpu']['stacking']['elapsed_seconds']:.2f}s")
        
        print("  Full pipeline...")
        results["benchmarks"][count_key]["cpu"]["pipeline"] = benchmark_full_pipeline(files, use_gpu=False)
        print(f"    {results['benchmarks'][count_key]['cpu']['pipeline']['elapsed_seconds']:.2f}s "
              f"({results['benchmarks'][count_key]['cpu']['pipeline']['frames_per_second']:.2f} frames/s)")
        
        # GPU benchmarks
        if has_gpu:
            print(f"\n--- GPU Benchmarks ---")
            
            print("  Quality estimation...")
            results["benchmarks"][count_key]["gpu"]["quality"] = benchmark_quality_estimation(images, use_gpu=True)
            print(f"    {results['benchmarks'][count_key]['gpu']['quality']['elapsed_seconds']:.2f}s "
                  f"({results['benchmarks'][count_key]['gpu']['quality']['images_per_second']:.2f} img/s)")
            
            speedup_quality = (results['benchmarks'][count_key]['cpu']['quality']['elapsed_seconds'] /
                              results['benchmarks'][count_key]['gpu']['quality']['elapsed_seconds'])
            print(f"    Speedup: {speedup_quality:.1f}x")
            
            print("  Registration...")
            results["benchmarks"][count_key]["gpu"]["registration"] = benchmark_registration(images, use_gpu=True)
            print(f"    {results['benchmarks'][count_key]['gpu']['registration']['elapsed_seconds']:.2f}s "
                  f"({results['benchmarks'][count_key]['gpu']['registration']['registrations_per_second']:.2f} reg/s)")
            
            speedup_reg = (results['benchmarks'][count_key]['cpu']['registration']['elapsed_seconds'] /
                          results['benchmarks'][count_key]['gpu']['registration']['elapsed_seconds'])
            print(f"    Speedup: {speedup_reg:.1f}x")
            
            print("  Stacking...")
            results["benchmarks"][count_key]["gpu"]["stacking"] = benchmark_stacking(images, use_gpu=True)
            print(f"    {results['benchmarks'][count_key]['gpu']['stacking']['elapsed_seconds']:.2f}s")
            
            speedup_stack = (results['benchmarks'][count_key]['cpu']['stacking']['elapsed_seconds'] /
                            results['benchmarks'][count_key]['gpu']['stacking']['elapsed_seconds'])
            print(f"    Speedup: {speedup_stack:.1f}x")
            
            print("  Full pipeline...")
            results["benchmarks"][count_key]["gpu"]["pipeline"] = benchmark_full_pipeline(files, use_gpu=True)
            print(f"    {results['benchmarks'][count_key]['gpu']['pipeline']['elapsed_seconds']:.2f}s "
                  f"({results['benchmarks'][count_key]['gpu']['pipeline']['frames_per_second']:.2f} frames/s)")
            
            speedup_full = (results['benchmarks'][count_key]['cpu']['pipeline']['elapsed_seconds'] /
                           results['benchmarks'][count_key]['gpu']['pipeline']['elapsed_seconds'])
            print(f"    Speedup: {speedup_full:.1f}x")
            
            # Overall speedup
            results["benchmarks"][count_key]["speedup"] = {
                "quality": speedup_quality,
                "registration": speedup_reg,
                "stacking": speedup_stack,
                "pipeline": speedup_full
            }
    
    # Save results
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_file}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    
    if has_gpu:
        for count_key in results["benchmarks"]:
            if "speedup" in results["benchmarks"][count_key]:
                speedups = results["benchmarks"][count_key]["speedup"]
                print(f"\n{count_key}:")
                print(f"  Quality:      {speedups['quality']:.1f}x")
                print(f"  Registration: {speedups['registration']:.1f}x")
                print(f"  Stacking:     {speedups['stacking']:.1f}x")
                print(f"  Full pipeline: {speedups['pipeline']:.1f}x")
                
                cpu_time = results["benchmarks"][count_key]["cpu"]["pipeline"]["elapsed_seconds"]
                gpu_time = results["benchmarks"][count_key]["gpu"]["pipeline"]["elapsed_seconds"]
                print(f"  Time: {cpu_time/60:.1f}min (CPU) → {gpu_time/60:.1f}min (GPU)")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark CPU vs GPU performance for AstroStack Phase 3"
    )
    parser.add_argument(
        "data_dir",
        type=Path,
        help="Directory containing Eagle Nebula FITS files"
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=[10, 50, 100, 500, 950],
        help="Number of frames to benchmark (default: 10 50 100 500 950)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark_results.json"),
        help="Output JSON file (default: benchmark_results.json)"
    )
    
    args = parser.parse_args()
    
    if not args.data_dir.exists():
        print(f"ERROR: Directory not found: {args.data_dir}", file=sys.stderr)
        return 1
    
    try:
        results = run_benchmark_suite(args.data_dir, args.frames, args.output)
        return 0
    except Exception as e:
        print(f"ERROR: Benchmark failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
