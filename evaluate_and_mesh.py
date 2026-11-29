#!/usr/bin/env python3
"""
Evaluate a custom bounded plane-sweep MVS point cloud against a COLMAP dense
reference, generate diagnostic plots, and reconstruct Poisson meshes.

Expected inputs:
  - Custom filtered cloud: custom_dense.ply
  - COLMAP dense reference: typically dense/fused.ply or another fused PLY

The script assumes both clouds already use the same COLMAP world coordinate
frame. It deliberately does NOT run ICP or any other alignment.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree


REPORT_VOXEL_SIZE = 0.060871529730719194


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate custom MVS against COLMAP dense reconstruction."
    )
    p.add_argument("--custom-ply", required=True,
                   help="Path to custom_dense.ply (filtered custom cloud).")
    p.add_argument("--colmap-ply", required=True,
                   help="Path to COLMAP dense fused point cloud PLY.")
    p.add_argument("--output-dir", default="evaluation_output",
                   help="Directory for metrics, plots, and meshes.")
    p.add_argument("--voxel-size", type=float, default=REPORT_VOXEL_SIZE,
                   help="Common voxel size in COLMAP reconstruction units.")
    p.add_argument("--tau", type=float, default=None,
                   help="Distance tolerance in reconstruction units. "
                        "Default: 2 * voxel-size.")
    p.add_argument("--bbox", type=float, nargs=6, default=None,
                   metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
                   help="Optional fixed ROI applied identically to both clouds.")
    p.add_argument("--plot-points", type=int, default=60000,
                   help="Maximum points per cloud in scatter plots.")
    p.add_argument("--mesh", action="store_true",
                   help="Generate Poisson meshes for both clouds.")
    p.add_argument("--poisson-depth", type=int, default=9,
                   help="Octree depth for Poisson reconstruction (default 9).")
    p.add_argument("--normal-radius-factor", type=float, default=4.0,
                   help="Normal radius = factor * voxel-size.")
    p.add_argument("--normal-max-nn", type=int, default=40)
    p.add_argument("--mesh-density-trim", type=float, default=0.02,
                   help="Remove lowest-density Poisson vertices fraction (0-0.5).")
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args()


def load_cloud(path: Path, label: str) -> o3d.geometry.PointCloud:
    if not path.is_file():
        raise FileNotFoundError(f"{label} point cloud not found: {path}")

    cloud = o3d.io.read_point_cloud(str(path))
    if len(cloud.points) == 0:
        raise ValueError(f"{label} point cloud contains no points: {path}")

    points = np.asarray(cloud.points)
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        cloud = cloud.select_by_index(np.flatnonzero(finite))

    print(f"{label}: loaded {len(cloud.points):,} points")
    return cloud


def apply_bbox(cloud, bbox):
    if bbox is None:
        return cloud

    xmin, xmax, ymin, ymax, zmin, zmax = bbox
    if xmin >= xmax or ymin >= ymax or zmin >= zmax:
        raise ValueError("Invalid bbox: each minimum must be below its maximum.")

    points = np.asarray(cloud.points)
    keep = (
        (points[:, 0] >= xmin) & (points[:, 0] <= xmax) &
        (points[:, 1] >= ymin) & (points[:, 1] <= ymax) &
        (points[:, 2] >= zmin) & (points[:, 2] <= zmax)
    )
    return cloud.select_by_index(np.flatnonzero(keep))


def voxel_sample(cloud, voxel_size, label):
    sampled = cloud.voxel_down_sample(voxel_size)
    if len(sampled.points) == 0:
        raise ValueError(f"{label} became empty after voxel downsampling.")
    print(f"{label}: {len(cloud.points):,} -> {len(sampled.points):,} "
          f"points after common voxel sampling")
    return sampled


def nearest_distances(source_points, target_points, label):
    print(f"Computing nearest-neighbour distances: {label}")
    tree = cKDTree(target_points)
    distances, _ = tree.query(source_points, k=1, workers=-1)
    return distances.astype(np.float64, copy=False)


def compute_metrics(reference_points, custom_points, tau):
    # X = COLMAP reference; Y = custom reconstruction.
    d_ref_to_custom = nearest_distances(
        reference_points, custom_points, "COLMAP -> custom"
    )
    d_custom_to_ref = nearest_distances(
        custom_points, reference_points, "custom -> COLMAP"
    )

    mean_ref_to_custom = float(np.mean(d_ref_to_custom))
    mean_custom_to_ref = float(np.mean(d_custom_to_ref))

    # This is the unsquared symmetric Chamfer convention in the proposal:
    # mean_x d(x,Y) + mean_y d(y,X), not the half-average convention.
    chamfer = mean_ref_to_custom + mean_custom_to_ref

    precision = float(np.mean(d_custom_to_ref < tau))
    recall = float(np.mean(d_ref_to_custom < tau))
    f_score = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    hausdorff = float(max(np.max(d_ref_to_custom), np.max(d_custom_to_ref)))

    bbox_min = np.min(reference_points, axis=0)
    bbox_max = np.max(reference_points, axis=0)
    diagonal = float(np.linalg.norm(bbox_max - bbox_min))
    normalized_chamfer = chamfer / diagonal if diagonal > 0 else float("nan")

    metrics = {
        "reference": "COLMAP dense cloud",
        "custom": "bounded plane-sweep MVS cloud",
        "reference_point_count_sampled": int(len(reference_points)),
        "custom_point_count_sampled": int(len(custom_points)),
        "tau_world_units": float(tau),
        "mean_COLMAP_to_custom": mean_ref_to_custom,
        "mean_custom_to_COLMAP": mean_custom_to_ref,
        "symmetric_unsquared_chamfer": chamfer,
        "reference_bbox_diagonal": diagonal,
        "normalized_symmetric_chamfer": normalized_chamfer,
        "precision_custom_to_COLMAP_at_tau": precision,
        "recall_COLMAP_to_custom_at_tau": recall,
        "f_score_at_tau": f_score,
        "f_score_at_half_tau": None,
        "f_score_at_twice_tau": None,
        "hausdorff_distance": hausdorff,
        "COLMAP_to_custom_distance_median": float(np.median(d_ref_to_custom)),
        "custom_to_COLMAP_distance_median": float(np.median(d_custom_to_ref)),
        "COLMAP_to_custom_distance_p95": float(np.percentile(d_ref_to_custom, 95)),
        "custom_to_COLMAP_distance_p95": float(np.percentile(d_custom_to_ref, 95)),
    }

    for factor, key in [(0.5, "f_score_at_half_tau"), (2.0, "f_score_at_twice_tau")]:
        t = tau * factor
        p = float(np.mean(d_custom_to_ref < t))
        r = float(np.mean(d_ref_to_custom < t))
        metrics[key] = float(2 * p * r / (p + r)) if p + r > 0 else 0.0

    distances = {
        "COLMAP_to_custom": d_ref_to_custom,
        "custom_to_COLMAP": d_custom_to_ref,
    }
    return metrics, distances


def save_metrics(metrics, output_dir):
    json_path = output_dir / "evaluation_metrics.json"
    csv_path = output_dir / "evaluation_metrics.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])

    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


def random_subset(points, maximum, rng):
    if len(points) <= maximum:
        return points
    idx = rng.choice(len(points), size=maximum, replace=False)
    return points[idx]


def set_axes_equal(ax, points):
    lo = np.min(points, axis=0)
    hi = np.max(points, axis=0)
    centre = (lo + hi) / 2.0
    radius = max(float(np.max(hi - lo)) / 2.0, 1e-6)
    ax.set_xlim(centre[0] - radius, centre[0] + radius)
    ax.set_ylim(centre[1] - radius, centre[1] + radius)
    ax.set_zlim(centre[2] - radius, centre[2] + radius)


def plot_cloud_comparison(reference, custom, output_dir, maximum, seed):
    rng = np.random.default_rng(seed)
    ref = random_subset(reference, maximum, rng)
    cus = random_subset(custom, maximum, rng)

    fig = plt.figure(figsize=(15, 7))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")

    ax1.scatter(ref[:, 0], ref[:, 1], ref[:, 2], s=0.15)
    ax1.set_title("COLMAP dense reference")
    ax2.scatter(cus[:, 0], cus[:, 1], cus[:, 2], s=0.15)
    ax2.set_title("Custom bounded plane-sweep MVS")

    for ax, pts in [(ax1, ref), (ax2, cus)]:
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        set_axes_equal(ax, np.vstack([ref, cus]))

    fig.tight_layout()
    path = output_dir / "01_point_cloud_side_by_side.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_overlay(reference, custom, output_dir, maximum, seed):
    rng = np.random.default_rng(seed + 1)
    ref = random_subset(reference, maximum, rng)
    cus = random_subset(custom, maximum, rng)
    combined = np.vstack([ref, cus])

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(ref[:, 0], ref[:, 1], ref[:, 2],
               s=0.18, alpha=0.45, label="COLMAP reference")
    ax.scatter(cus[:, 0], cus[:, 1], cus[:, 2],
               s=0.18, alpha=0.45, label="Custom MVS")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Point-cloud overlay in the shared COLMAP world frame")
    set_axes_equal(ax, combined)
    ax.legend(markerscale=8)
    fig.tight_layout()
    path = output_dir / "02_point_cloud_overlay.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_orthographic(reference, custom, output_dir, maximum, seed):
    rng = np.random.default_rng(seed + 2)
    ref = random_subset(reference, maximum, rng)
    cus = random_subset(custom, maximum, rng)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    projections = [(0, 1, "X", "Y"), (0, 2, "X", "Z"), (1, 2, "Y", "Z")]

    for col, (a, b, xlabel, ylabel) in enumerate(projections):
        axes[0, col].scatter(ref[:, a], ref[:, b], s=0.12)
        axes[0, col].set_title(f"COLMAP: {xlabel}-{ylabel}")
        axes[1, col].scatter(cus[:, a], cus[:, b], s=0.12)
        axes[1, col].set_title(f"Custom: {xlabel}-{ylabel}")
        for row in range(2):
            axes[row, col].set_xlabel(xlabel)
            axes[row, col].set_ylabel(ylabel)
            axes[row, col].set_aspect("equal", adjustable="datalim")

    fig.tight_layout()
    path = output_dir / "03_orthographic_projections.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_distance_distributions(distances, tau, output_dir):
    a = distances["COLMAP_to_custom"]
    b = distances["custom_to_COLMAP"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(a, bins=100, alpha=0.65, density=True,
                 label="COLMAP to custom")
    axes[0].hist(b, bins=100, alpha=0.65, density=True,
                 label="Custom to COLMAP")
    axes[0].axvline(tau, linestyle="--", label=f"tau = {tau:.4g}")
    axes[0].set_xlabel("Nearest-neighbour distance (world units)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Nearest-neighbour distance distributions")
    axes[0].legend()

    for values, label in [(a, "COLMAP to custom"), (b, "Custom to COLMAP")]:
        sorted_values = np.sort(values)
        y = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
        axes[1].plot(sorted_values, y, label=label)

    axes[1].axvline(tau, linestyle="--", label=f"tau = {tau:.4g}")
    axes[1].set_xlabel("Nearest-neighbour distance (world units)")
    axes[1].set_ylabel("Cumulative fraction")
    axes[1].set_title("Cumulative distance distributions")
    axes[1].legend()

    fig.tight_layout()
    path = output_dir / "04_distance_distributions.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_custom_distance_colouring(custom_cloud, distances, output_dir,
                                   maximum, seed):
    points = np.asarray(custom_cloud.points)
    values = distances["custom_to_COLMAP"]

    rng = np.random.default_rng(seed + 3)
    idx = random_subset(np.arange(len(points)), maximum, rng)
    idx = np.asarray(idx, dtype=np.int64)

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        points[idx, 0], points[idx, 1], points[idx, 2],
        c=values[idx], s=0.35, cmap="viridis",
        vmin=0, vmax=max(float(np.percentile(values, 98)), 1e-8)
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Custom cloud coloured by distance to nearest COLMAP point")
    set_axes_equal(ax, points[idx])
    fig.colorbar(scatter, ax=ax, shrink=0.65,
                 label="Distance to COLMAP (world units)")
    fig.tight_layout()
    path = output_dir / "05_custom_cloud_distance_error.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"Saved: {path}")


def make_mesh(cloud, output_path, voxel_size, poisson_depth,
              normal_radius_factor, normal_max_nn, density_trim, label):
    mesh_cloud = o3d.geometry.PointCloud(cloud)

    radius = voxel_size * normal_radius_factor
    print(f"{label}: estimating normals (radius={radius:.6g})")
    mesh_cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius, max_nn=normal_max_nn
        )
    )
    mesh_cloud.orient_normals_consistent_tangent_plane(k=normal_max_nn)

    print(f"{label}: running Poisson reconstruction (depth={poisson_depth})")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        mesh_cloud, depth=poisson_depth, scale=1.1, linear_fit=False
    )

    densities = np.asarray(densities)
    if len(densities) and density_trim > 0:
        threshold = np.quantile(densities, density_trim)
        remove = np.flatnonzero(densities < threshold)
        mesh.remove_vertices_by_index(remove.tolist())

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()

    # Poisson reconstruction does not automatically transfer input colours.
    # Assign each mesh vertex the colour of its nearest input point when RGB
    # colours are available in the source PLY.
    source_colours = np.asarray(mesh_cloud.colors)
    if len(source_colours) == len(mesh_cloud.points):
        source_points = np.asarray(mesh_cloud.points)
        mesh_vertices = np.asarray(mesh.vertices)
        nearest = cKDTree(source_points).query(mesh_vertices, k=1, workers=-1)[1]
        mesh.vertex_colors = o3d.utility.Vector3dVector(source_colours[nearest])

    mesh.compute_vertex_normals()

    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise RuntimeError(f"{label}: Poisson reconstruction produced an empty mesh.")

    o3d.io.write_triangle_mesh(str(output_path), mesh, write_ascii=False)
    print(f"{label}: saved mesh with {len(mesh.vertices):,} vertices and "
          f"{len(mesh.triangles):,} triangles -> {output_path}")

    return {
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.triangles)),
        "poisson_depth": int(poisson_depth),
        "normal_radius": float(radius),
        "density_trim_fraction": float(density_trim),
    }


def main():
    args = parse_args()
    custom_path = Path(args.custom_ply)
    colmap_path = Path(args.colmap_ply)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.voxel_size <= 0:
        raise ValueError("--voxel-size must be positive.")
    tau = args.tau if args.tau is not None else 2.0 * args.voxel_size
    if tau <= 0:
        raise ValueError("--tau must be positive.")
    if not 0 <= args.mesh_density_trim < 0.5:
        raise ValueError("--mesh-density-trim must be in [0, 0.5).")

    custom_original = load_cloud(custom_path, "Custom")
    colmap_original = load_cloud(colmap_path, "COLMAP")

    # Apply the same optional fixed ROI to both clouds. Do not use the
    # intersection of the clouds' occupied regions: that would hide missing
    # surfaces in either reconstruction.
    custom_roi = apply_bbox(custom_original, args.bbox)
    colmap_roi = apply_bbox(colmap_original, args.bbox)
    if len(custom_roi.points) == 0 or len(colmap_roi.points) == 0:
        raise ValueError("The selected ROI leaves one of the clouds empty.")

    custom_sampled = voxel_sample(custom_roi, args.voxel_size, "Custom")
    colmap_sampled = voxel_sample(colmap_roi, args.voxel_size, "COLMAP")

    custom_points = np.asarray(custom_sampled.points)
    colmap_points = np.asarray(colmap_sampled.points)

    # Save the equally sampled clouds as well, so the exact metric inputs can
    # be inspected independently in a 3-D viewer.
    o3d.io.write_point_cloud(
        str(output_dir / "custom_evaluation_sampled.ply"), custom_sampled
    )
    o3d.io.write_point_cloud(
        str(output_dir / "colmap_evaluation_sampled.ply"), colmap_sampled
    )

    metrics, distances = compute_metrics(colmap_points, custom_points, tau)
    metrics.update({
        "custom_input": str(custom_path.resolve()),
        "colmap_input": str(colmap_path.resolve()),
        "voxel_size_world_units": float(args.voxel_size),
        "bbox": args.bbox,
        "custom_points_before_common_sampling": int(len(custom_roi.points)),
        "colmap_points_before_common_sampling": int(len(colmap_roi.points)),
        "custom_points_after_common_sampling": int(len(custom_points)),
        "colmap_points_after_common_sampling": int(len(colmap_points)),
        "alignment": "No ICP; both clouds assumed to share COLMAP world frame.",
    })
    save_metrics(metrics, output_dir)

    plot_cloud_comparison(
        colmap_points, custom_points, output_dir, args.plot_points, args.seed
    )
    plot_overlay(
        colmap_points, custom_points, output_dir, args.plot_points, args.seed
    )
    plot_orthographic(
        colmap_points, custom_points, output_dir, args.plot_points, args.seed
    )
    plot_distance_distributions(distances, tau, output_dir)
    plot_custom_distance_colouring(
        custom_sampled, distances, output_dir, args.plot_points, args.seed
    )

    if args.mesh:
        mesh_results = {}
        custom_mesh_path = output_dir / "custom_plane_sweep_poisson_mesh.ply"
        colmap_mesh_path = output_dir / "colmap_dense_poisson_mesh.ply"

        mesh_results["custom"] = make_mesh(
            custom_sampled, custom_mesh_path, args.voxel_size,
            args.poisson_depth, args.normal_radius_factor,
            args.normal_max_nn, args.mesh_density_trim, "Custom"
        )
        mesh_results["colmap"] = make_mesh(
            colmap_sampled, colmap_mesh_path, args.voxel_size,
            args.poisson_depth, args.normal_radius_factor,
            args.normal_max_nn, args.mesh_density_trim, "COLMAP"
        )

        with (output_dir / "mesh_summary.json").open("w", encoding="utf-8") as f:
            json.dump(mesh_results, f, indent=2)

    print("\nEvaluation complete.")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Symmetric Chamfer: {metrics['symmetric_unsquared_chamfer']:.6g}")
    print(f"F-score @ tau={tau:.6g}: {metrics['f_score_at_tau']:.4f}")
    print(f"F-score @ tau/2: {metrics['f_score_at_half_tau']:.4f}")
    print(f"F-score @ 2*tau: {metrics['f_score_at_twice_tau']:.4f}")
    print(f"Hausdorff distance: {metrics['hausdorff_distance']:.6g}")


if __name__ == "__main__":
    main()
