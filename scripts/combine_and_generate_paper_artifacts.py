#!/usr/bin/env python3
"""
1-Click Master Aggregator & Paper Artifacts Generator for BraTS 3D Volumetric Benchmark.
Discovers multi-experiment outputs (e.g., outputs/experiments/visreg_multiscale_outputs, outputs/experiments/nnunet_outputs),
combines their test benchmark metrics and low-data curves, renders all publication figures, formats LaTeX tables,
and packages paper_artifacts.zip locally in seconds with zero cloud re-uploading.

Usage:
    python scripts/combine_and_generate_paper_artifacts.py
    python scripts/combine_and_generate_paper_artifacts.py --outputs_dir outputs
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
from brats_jepa_3d.utils.aggregation import (
    aggregate_low_data_summaries,
    aggregate_low_label_suite,
    aggregate_master_benchmarks,
    aggregate_ood_summaries,
    compute_low_label_paired_significance,
    compute_paired_significance_table,
    discover_experiment_directories,
    export_latex_tables,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate multi-experiment results, generate publication figures, and package paper artifacts."
    )
    parser.add_argument(
        "--outputs_dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs"),
        help="Root outputs directory containing experiment subfolders.",
    )
    parser.add_argument(
        "--experiment_dirs",
        nargs="+",
        default=None,
        help="Explicit list of experiment directories to aggregate (default: auto-discover).",
    )
    parser.add_argument(
        "--no_figures",
        action="store_true",
        help="Skip generating publication figures.",
    )
    parser.add_argument(
        "--no_zip",
        action="store_true",
        help="Skip building paper_artifacts.zip.",
    )
    parser.add_argument(
        "--test_n",
        type=int,
        default=None,
        help="Held-out test split size for LaTeX caption (e.g. 242).",
    )
    return parser.parse_args()


def unpack_downloaded_zips(outputs_root: Path, target_dir: Path) -> list[Path]:
    """Scans outputs_root and target_dir for downloaded *.zip archives

    (excluding 'paper_artifacts.zip') and automatically unpacks them into target_dir
    if not already extracted.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    candidate_zips = []
    for search_dir in [outputs_root, target_dir]:
        if search_dir.exists():
            for zf in search_dir.glob("*.zip"):
                if zf.name != "paper_artifacts.zip" and not zf.name.startswith((".", "_")):
                    if zf not in candidate_zips:
                        candidate_zips.append(zf)

    extracted_dirs = []
    for zip_path in candidate_zips:
        dest_folder = target_dir / zip_path.stem
        if not dest_folder.exists() or not any(dest_folder.iterdir()):
            print(f"📦 Auto-extracting downloaded archive: {zip_path.name} -> {dest_folder.name}/")
            dest_folder.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(dest_folder)
            nested_subdirs = [p for p in dest_folder.iterdir() if p.is_dir() and not p.name.startswith(".")]
            if len(nested_subdirs) == 1 and (nested_subdirs[0] / "metrics").exists():
                nested = nested_subdirs[0]
                for item in nested.iterdir():
                    shutil.move(str(item), str(dest_folder / item.name))
                nested.rmdir()
        extracted_dirs.append(dest_folder)
    return extracted_dirs


def main():
    args = parse_args()
    outputs_root = Path(args.outputs_dir).resolve()
    experiments_dir = outputs_root / "experiments"
    reports_dir = outputs_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("=" * 70)
    print("📊 BraTS 3D Multi-Experiment Aggregator & Paper Artifacts Generator")
    print("=" * 70)
    print(f"📁 Outputs Root: {outputs_root}")

    # 0. Auto-extract any downloaded *.zip archives into experiments/
    unpack_downloaded_zips(outputs_root, experiments_dir)

    # 1. Discover experiment directories
    if args.experiment_dirs:
        exp_dirs = [Path(d).resolve() for d in args.experiment_dirs]
    else:
        exp_dirs = discover_experiment_directories(outputs_root)

    print(f"\n🔍 Discovered {len(exp_dirs)} experiment folder(s):")
    for d in exp_dirs:
        print(f"  • {d.name} ({d})")

    if not exp_dirs:
        print("⚠️ No experiment directories found! Ensure experiment folders exist in outputs/.")
        sys.exit(0)

    # 2. Aggregate Master 3D Benchmarks
    print("\n" + "-" * 50)
    print("1️⃣ Aggregating Master Volumetric Test Benchmarks...")
    master_df = aggregate_master_benchmarks(exp_dirs, output_dir=outputs_root)
    if not master_df.empty:
        print(master_df.to_markdown(index=False))
    else:
        print("⚠️ No master benchmark files found across experiment folders.")

    # 3. Aggregate OOD Robustness Summaries first (so 60-epoch no-TTA 100% Clean Baseline is fresh)
    print("\n" + "-" * 50)
    print("2️⃣ Aggregating Out-of-Distribution (OOD) Stress Tests...")
    ood_df = aggregate_ood_summaries(exp_dirs, output_dir=outputs_root)
    if not ood_df.empty:
        print(ood_df.to_markdown(index=False))
    else:
        print("ℹ️ No OOD summary files found (or single-experiment evaluation).")

    # 4. Aggregate Low-Data Label Efficiency Curves (prefer dedicated low_label/ suite when present)
    print("\n" + "-" * 50)
    print("3️⃣ Aggregating Low-Data Label Efficiency Benchmarks...")
    low_label_dir = experiments_dir / "low_label"
    if low_label_dir.is_dir():
        low_data_df = aggregate_low_label_suite(
            low_label_dir,
            ood_summary_csv=reports_dir / "ood_3d_summary.csv",
            output_dir=outputs_root,
        )
        low_sig_df = compute_low_label_paired_significance(
            low_label_dir,
            output_dir=outputs_root,
        )
        if not low_sig_df.empty:
            print("\n  ✓ Computed Low-Data Paired Wilcoxon & Bootstrap Significance:")
            print(low_sig_df.to_markdown(index=False))
    else:
        low_data_df = aggregate_low_data_summaries(exp_dirs, output_dir=outputs_root)
    if not low_data_df.empty:
        print(low_data_df.to_markdown(index=False))
    else:
        print("⚠️ No low-data summary files found across experiment folders.")

    # 4b. Compute Paired Statistical Significance Table (when per-case CSVs exist)
    sig_df = compute_paired_significance_table(exp_dirs, output_dir=outputs_root)
    if not sig_df.empty:
        print("\n" + "-" * 50)
        print("3️⃣b Paired Statistical Significance (Wilcoxon & Bootstrap 95% CI):")
        print(sig_df.to_markdown(index=False))

    # 5. Export LaTeX Tables
    print("\n" + "-" * 50)
    print("4️⃣ Compiling Publication LaTeX Tables...")
    latex_path = reports_dir / "tables_latex.tex"
    export_latex_tables(
        master_df=master_df if not master_df.empty else None,
        low_data_df=low_data_df if not low_data_df.empty else None,
        ood_df=ood_df if not ood_df.empty else None,
        output_path=latex_path,
        test_n=args.test_n,
    )
    print(f"✓ Saved LaTeX tables to: {latex_path}")

    # 6. Generate Publication Figures
    if not args.no_figures:
        print("\n" + "-" * 50)
        print("5️⃣ Rendering Publication Figures (Vector PDF & 300 DPI PNG)...")
        gen_figures_py = PROJECT_ROOT / "paper" / "latex" / "figures" / "gen_figures.py"
        if gen_figures_py.exists():
            print("  🎨 Running paper/latex/figures/gen_figures.py ...")
            subprocess.run([sys.executable, str(gen_figures_py)], check=False)

    # 7. Package Paper Artifacts
    if not args.no_zip:
        print("\n" + "-" * 50)
        print("6️⃣ Packaging All Paper Artifacts into paper_artifacts.zip ...")
        staging_dir = reports_dir / "paper_artifacts_staging"
        zip_path = reports_dir / "paper_artifacts.zip"
        staging_dir.mkdir(parents=True, exist_ok=True)
        for sub in ["figures", "metrics", "tables", "logs"]:
            (staging_dir / sub).mkdir(parents=True, exist_ok=True)

        copied_count = 0
        # Copy figures
        latex_figs = PROJECT_ROOT / "paper" / "latex" / "figures"
        if latex_figs.exists():
            for f in latex_figs.glob("*.*"):
                if f.suffix.lower() in [".pdf", ".png"]:
                    shutil.copy2(f, staging_dir / "figures" / f.name)
                    copied_count += 1

        out_figs = reports_dir / "figures"
        if out_figs.exists():
            for f in out_figs.glob("*.*"):
                if f.suffix.lower() in [".pdf", ".png"]:
                    shutil.copy2(f, staging_dir / "figures" / f.name)
                    copied_count += 1

        # Copy aggregated metrics & LaTeX tables strictly from reports/
        for f in reports_dir.glob("*.csv"):
            shutil.copy2(f, staging_dir / "metrics" / f.name)
            copied_count += 1
        for f in reports_dir.glob("*.md"):
            shutil.copy2(f, staging_dir / "metrics" / f.name)
            copied_count += 1
        if latex_path.exists():
            shutil.copy2(latex_path, staging_dir / "tables" / latex_path.name)
            copied_count += 1

        # Compress to zip
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(staging_dir):
                dirs.sort()
                for f in sorted(files):
                    fp = Path(root) / f
                    zf.write(fp, arcname=fp.relative_to(staging_dir))

        zip_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"✓ Archived {copied_count} files into {zip_path} ({zip_mb:.2f} MB)")
        shutil.rmtree(staging_dir, ignore_errors=True)

    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print(f"⏱️ Master Aggregation Completed in {elapsed:.2f} seconds!")
    print(f"📄 Summary Markdown: {reports_dir / 'master_3d_benchmark.md'}")
    print(f"📈 Low-Data Markdown: {reports_dir / 'low_data_3d_summary.md'}")
    print(f"📦 Archive Download: {reports_dir / 'paper_artifacts.zip'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
