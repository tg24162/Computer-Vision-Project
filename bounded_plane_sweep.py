from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


# -----------------------------------------------------------------------------
# COLMAP model structures and readers
# -----------------------------------------------------------------------------


@dataclass
class Camera:
    camera_id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def K(self) -> np.ndarray:
        if self.model == "SIMPLE_PINHOLE":
            f, cx, cy = self.params[:3]
            return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        if self.model == "PINHOLE":
            fx, fy, cx, cy = self.params[:4]
            return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        raise ValueError(
            f"Camera {self.camera_id} uses {self.model}. This implementation expects "
            "the PINHOLE/SIMPLE_PINHOLE cameras normally produced by COLMAP "
            "image_undistorter. Pass the undistorted sparse model, not the original model."
        )


@dataclass
class ImageRecord:
    image_id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray
    point3D_ids: np.ndarray
    R: np.ndarray
    C: np.ndarray


@dataclass
class Point3D:
    xyz: np.ndarray
    rgb: np.ndarray


CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    qw, qx, qy, qz = q
    return np.array([
        [1 - 2 * (qy*qy + qz*qz), 2 * (qx*qy - qz*qw), 2 * (qx*qz + qy*qw)],
        [2 * (qx*qy + qz*qw), 1 - 2 * (qx*qx + qz*qz), 2 * (qy*qz - qx*qw)],
        [2 * (qx*qz - qy*qw), 2 * (qy*qz + qx*qw), 1 - 2 * (qx*qx + qy*qy)],
    ], dtype=np.float64)


def read_cameras_binary(path: Path) -> Dict[int, Camera]:
    cameras = {}
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            camera_id, model_id = struct.unpack("<ii", f.read(8))
            width, height = struct.unpack("<QQ", f.read(16))
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"Unsupported COLMAP camera model id: {model_id}")
            model, nparams = CAMERA_MODELS[model_id]
            params = np.array(struct.unpack("<" + "d" * nparams, f.read(8 * nparams)), dtype=np.float64)
            cameras[camera_id] = Camera(camera_id, model, int(width), int(height), params)
    return cameras


def read_images_binary(path: Path) -> Dict[int, ImageRecord]:
    images = {}
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            image_id = struct.unpack("<i", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            camera_id = struct.unpack("<i", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                c = f.read(1)
                if c == b"\x00" or c == b"":
                    break
                name_bytes.extend(c)
            name = name_bytes.decode("utf-8")
            n2d = struct.unpack("<Q", f.read(8))[0]
            raw = f.read(24 * n2d)
            if n2d:
                arr = np.frombuffer(raw, dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")]))
                xys = np.column_stack((arr["x"], arr["y"])).astype(np.float64)
                pids = arr["id"].astype(np.int64)
            else:
                xys = np.empty((0, 2), dtype=np.float64)
                pids = np.empty((0,), dtype=np.int64)
            R = qvec_to_rotmat(qvec)
            C = -R.T @ tvec
            images[image_id] = ImageRecord(image_id, qvec, tvec, camera_id, name, xys, pids, R, C)
    return images


def read_points3D_binary(path: Path) -> Dict[int, Point3D]:
    points = {}
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            pid = struct.unpack("<Q", f.read(8))[0]
            xyz = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            rgb = np.array(struct.unpack("<3B", f.read(3)), dtype=np.uint8)
            _error = struct.unpack("<d", f.read(8))[0]
            track_len = struct.unpack("<Q", f.read(8))[0]
            f.seek(8 * track_len, os.SEEK_CUR)  # image_id(int32), point2D_idx(int32)
            points[int(pid)] = Point3D(xyz, rgb)
    return points


def read_cameras_text(path: Path) -> Dict[int, Camera]:
    cameras = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        camera_id, model = int(p[0]), p[1]
        width, height = int(p[2]), int(p[3])
        params = np.asarray([float(x) for x in p[4:]], dtype=np.float64)
        cameras[camera_id] = Camera(camera_id, model, width, height, params)
    return cameras


def read_images_text(path: Path) -> Dict[int, ImageRecord]:
    lines = path.read_text(encoding="utf-8").splitlines()
    images = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 10:
            continue
        image_id = int(p[0])
        qvec = np.asarray([float(x) for x in p[1:5]], dtype=np.float64)
        tvec = np.asarray([float(x) for x in p[5:8]], dtype=np.float64)
        camera_id = int(p[8])
        name = " ".join(p[9:])
        obs_line = ""
        while i < len(lines):
            candidate = lines[i].strip()
            i += 1
            if candidate.startswith("#"):
                continue
            obs_line = candidate
            break
        vals = np.asarray([float(x) for x in obs_line.split()], dtype=np.float64) if obs_line else np.empty(0)
        if vals.size % 3 != 0:
            raise ValueError(f"Malformed 2D observation line for image {name}")
        vals = vals.reshape(-1, 3) if vals.size else np.empty((0, 3))
        xys = vals[:, :2].astype(np.float64)
        pids = vals[:, 2].astype(np.int64)
        R = qvec_to_rotmat(qvec)
        C = -R.T @ tvec
        images[image_id] = ImageRecord(image_id, qvec, tvec, camera_id, name, xys, pids, R, C)
    return images


def read_points3D_text(path: Path) -> Dict[int, Point3D]:
    points = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        pid = int(p[0])
        xyz = np.asarray([float(x) for x in p[1:4]], dtype=np.float64)
        rgb = np.asarray([int(x) for x in p[4:7]], dtype=np.uint8)
        points[pid] = Point3D(xyz, rgb)
    return points


def load_colmap_model(folder: Path):
    candidates = [
        ("cameras.bin", "images.bin", "points3D.bin", "bin"),
        ("cameras.txt", "images.txt", "points3D.txt", "txt"),
    ]
    for cf, imf, pf, fmt in candidates:
        if (folder / cf).exists() and (folder / imf).exists() and (folder / pf).exists():
            if fmt == "bin":
                return read_cameras_binary(folder / cf), read_images_binary(folder / imf), read_points3D_binary(folder / pf)
            return read_cameras_text(folder / cf), read_images_text(folder / imf), read_points3D_text(folder / pf)
    raise FileNotFoundError(
        f"Could not find a complete COLMAP model in {folder}. Expected cameras/images/points3D "
        "as either .bin or .txt files in the same directory."
    )


# -----------------------------------------------------------------------------
# Image loading, sparse geometry and source-view selection
# -----------------------------------------------------------------------------


@dataclass
class ViewData:
    record: ImageRecord
    camera: Camera
    image_rgb: np.ndarray
    gray: torch.Tensor
    mask: torch.Tensor
    K: np.ndarray
    sx: float
    sy: float
    sparse_xyz: np.ndarray
    sparse_zbuffer_min: np.ndarray
    sparse_zbuffer_support: np.ndarray
    sparse_zbuffer_min_t: torch.Tensor
    sparse_zbuffer_support_t: torch.Tensor
    anchor_depths: np.ndarray


def resolve_image_path(images_dir: Path, name: str) -> Path:
    direct = images_dir / Path(name)
    if direct.exists():
        return direct
    fallback = images_dir / Path(name).name
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Image {name!r} was not found under {images_dir}")


def resolve_mask_path(mask_dir: Optional[Path], name: str) -> Optional[Path]:
    if mask_dir is None:
        return None
    rel = Path(name)
    candidates = [mask_dir / rel, mask_dir / (rel.stem + ".png"), mask_dir / (rel.name + ".png")]
    for p in candidates:
        if p.exists():
            return p
    return None


def get_observed_sparse_points(rec: ImageRecord, points: Dict[int, Point3D]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid_ids = rec.point3D_ids[rec.point3D_ids >= 0]
    if valid_ids.size == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8), np.empty((0,), dtype=np.int64)
    unique_ids = np.unique(valid_ids)
    xyz, rgb, pids = [], [], []
    for pid in unique_ids:
        point = points.get(int(pid))
        if point is not None:
            xyz.append(point.xyz)
            rgb.append(point.rgb)
            pids.append(pid)
    if not xyz:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8), np.empty((0,), dtype=np.int64)
    return np.asarray(xyz, dtype=np.float64), np.asarray(rgb, dtype=np.uint8), np.asarray(pids, dtype=np.int64)


def build_sparse_zbuffer(rec: ImageRecord, camera: Camera, points: Dict[int, Point3D],
                         width: int, height: int, sx: float, sy: float,
                         radius: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz, _rgb, pids = get_observed_sparse_points(rec, points)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    support = np.zeros((height, width), dtype=np.uint8)
    if xyz.shape[0] == 0:
        return zbuf, zbuf.copy(), support
    Xc = (rec.R @ xyz.T).T + rec.tvec[None, :]
    z = Xc[:, 2]
    # Use the registered 2D feature locations from images.txt/images.bin.
    pid_to_depth = {int(pid): float(depth) for pid, depth in zip(pids, z) if depth > 0}
    keep = np.array([int(pid) in pid_to_depth for pid in rec.point3D_ids], dtype=bool)
    if not np.any(keep):
        return zbuf, zbuf.copy(), support
    xy = rec.xys[keep]
    zz = np.asarray([pid_to_depth[int(pid)] for pid in rec.point3D_ids[keep]], dtype=np.float32)
    xx = np.rint(xy[:, 0] * sx).astype(np.int32)
    yy = np.rint(xy[:, 1] * sy).astype(np.int32)
    inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height) & np.isfinite(zz) & (zz > 0)
    xx, yy, zz = xx[inside], yy[inside], zz[inside]
    if len(xx):
        np.minimum.at(zbuf, (yy, xx), zz)
        support[yy, xx] = 1
    k = 2 * radius + 1
    kernel = np.ones((k, k), dtype=np.uint8)
    near_support = cv2.dilate(support, kernel, iterations=1)
    min_source = cv2.erode(zbuf, kernel, iterations=1)
    return zbuf, min_source, near_support


def load_view_data(rec: ImageRecord, cameras: Dict[int, Camera], points: Dict[int, Point3D],
                   images_dir: Path, mask_dir: Optional[Path], max_side: int,
                   device: torch.device, occ_radius: int) -> ViewData:
    camera = cameras[rec.camera_id]
    path = resolve_image_path(images_dir, rec.name)
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"OpenCV could not read {path}")
    h0, w0 = bgr.shape[:2]
    base_K = camera.K()
    # Account for any image resize between the camera model and stored image.
    sx0, sy0 = w0 / camera.width, h0 / camera.height
    K0 = np.diag([sx0, sy0, 1.0]) @ base_K
    scale = min(1.0, max_side / max(w0, h0))
    w, h = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
    sx, sy = w / w0, h / h0
    rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    K = np.diag([sx, sy, 1.0]) @ K0

    mask_path = resolve_mask_path(mask_dir, rec.name)
    if mask_path is None:
        mask_np = np.ones((h, w), dtype=np.uint8)
    else:
        m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(f"Could not read mask {mask_path}")
        mask_np = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_np = (mask_np > 0).astype(np.uint8)

    gray_np = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_t = torch.from_numpy(gray_np).to(device=device, dtype=torch.float32)[None, None]
    mask_t = torch.from_numpy(mask_np.astype(np.float32)).to(device=device)[None, None]

    xyz, _colors, pids = get_observed_sparse_points(rec, points)
    if xyz.size:
        # Depth anchors are drawn only from sparse observations whose image locations
        # lie inside the optional foreground mask.
        valid_obs = rec.point3D_ids >= 0
        obs_xy = rec.xys[valid_obs]
        obs_pid = rec.point3D_ids[valid_obs]
        if len(obs_xy):
            mx = np.rint(obs_xy[:, 0] * sx * sx0).astype(np.int32)
            my = np.rint(obs_xy[:, 1] * sy * sy0).astype(np.int32)
            in_mask = (mx >= 0) & (mx < w) & (my >= 0) & (my < h)
            mask_ok = np.zeros(len(mx), dtype=bool)
            mask_ok[in_mask] = mask_np[my[in_mask], mx[in_mask]] > 0
            anchor_ids = np.unique(obs_pid[mask_ok])
        else:
            anchor_ids = np.empty(0, dtype=np.int64)
        anchor_xyz = [points[int(pid)].xyz for pid in anchor_ids if int(pid) in points]
        if anchor_xyz:
            Xc_anchor = (rec.R @ np.asarray(anchor_xyz, dtype=np.float64).T).T + rec.tvec[None, :]
            anchor_depths = Xc_anchor[:, 2]
            anchor_depths = anchor_depths[np.isfinite(anchor_depths) & (anchor_depths > 0)]
        else:
            anchor_depths = np.empty(0, dtype=np.float64)
    else:
        anchor_depths = np.empty(0, dtype=np.float64)

    zbuf, zmin, zsupport = build_sparse_zbuffer(rec, camera, points, w, h, sx * sx0, sy * sy0, occ_radius)
    zmin_t = torch.from_numpy(np.where(np.isfinite(zmin), zmin, 0.0).astype(np.float32)).to(device=device)[None, None]
    zsupport_t = torch.from_numpy(zsupport.astype(np.float32)).to(device=device)[None, None]
    return ViewData(rec, camera, rgb, gray_t, mask_t, K, sx * sx0, sy * sy0,
                    xyz, zmin, zsupport, zmin_t, zsupport_t, anchor_depths)


def robust_depth_bounds(view: ViewData, points3D: Dict[int, Point3D],
                       margin: float, min_anchors: int,
                       fallback_margin: float) -> Tuple[float, float, int, str]:
    """Get robust camera-axis depth bounds, with an unmasked SfM fallback.

    Primary anchors are the sparse tracks observed in this image. If these are
    insufficient, all sparse SfM points are projected into an expanded image
    frustum. This is deliberately broader and is paired with stricter confidence
    filtering. It does not invent a range if even the projected fallback is weak.
    """
    z = view.anchor_depths
    z = z[np.isfinite(z) & (z > 0)]
    if z.size >= min_anchors:
        lo, hi = np.quantile(z, [0.02, 0.98])
        used_margin = margin
        method = "observed_sparse_tracks"
        count = int(z.size)
    else:
        all_xyz = np.asarray([p.xyz for p in points3D.values()], dtype=np.float64)
        if all_xyz.size == 0:
            raise ValueError(f"No sparse points available for depth fallback: {view.record.name}")
        Xc = (view.record.R @ all_xyz.T).T + view.record.tvec[None, :]
        positive = Xc[:, 2] > 1e-6
        Xc = Xc[positive]
        if len(Xc) == 0:
            raise ValueError(f"No sparse points in front of camera: {view.record.name}")
        proj = (view.K @ Xc.T).T
        den = proj[:, 2]
        uv = proj[:, :2] / np.maximum(den[:, None], 1e-8)
        h, w = view.image_rgb.shape[:2]
        # 50% expanded image bounds tolerate sparse support just outside the
        # visible crop, while excluding unrelated points elsewhere in the scene.
        inside = (
            (uv[:, 0] >= -0.5 * w) & (uv[:, 0] <= 1.5 * w) &
            (uv[:, 1] >= -0.5 * h) & (uv[:, 1] <= 1.5 * h)
        )
        fallback_z = Xc[inside, 2]
        required = max(20, min_anchors // 2)
        if fallback_z.size < required:
            raise ValueError(
                f"Insufficient direct anchors ({z.size}) and projected fallback "
                f"anchors ({fallback_z.size}) for {view.record.name}; refusing "
                "to invent an unsupported depth range."
            )
        lo, hi = np.quantile(fallback_z, [0.01, 0.99])
        used_margin = fallback_margin
        method = "expanded_projected_sparse_fallback"
        count = int(fallback_z.size)

    span = max(float(hi - lo), float(0.02 * np.median(z if z.size else fallback_z)))
    lo = max(1e-5, float(lo) - used_margin * span)
    hi = float(hi) + used_margin * span
    if not np.isfinite(lo + hi) or hi <= lo:
        raise ValueError(f"Invalid depth bounds for {view.record.name}: {lo}, {hi}")
    return lo, hi, count, method

def select_source_views(ref: ImageRecord, all_images: List[ImageRecord],
                        median_depth: float, n_sources: int, min_shared: int,
                        track_sets: Optional[Dict[int, set]] = None,
                        parallax_target: float = 0.08,
                        orientation_sigma_deg: float = 35.0) -> List[ImageRecord]:
    """Rank views using track overlap, useful parallax, and viewing direction.

    The baseline term is peaked rather than merely saturated: extremely small
    baselines provide little depth leverage, while very large baselines tend to
    make matching/occlusion harder. Direction similarity penalises views looking
    away from the same scene region.
    """
    if track_sets is None:
        track_sets = {
            im.image_id: set(int(x) for x in im.point3D_ids if x >= 0)
            for im in all_images
        }
    ref_ids = track_sets.get(ref.image_id, set())
    ref_dir = ref.R.T @ np.array([0.0, 0.0, 1.0])
    sigma = math.radians(max(1.0, orientation_sigma_deg))
    candidates = []

    for src in all_images:
        if src.image_id == ref.image_id:
            continue
        src_ids = track_sets.get(src.image_id, set())
        if not ref_ids or not src_ids:
            continue
        shared = len(ref_ids.intersection(src_ids))
        if shared < min_shared:
            continue

        baseline_vec = src.C - ref.C
        baseline = float(np.linalg.norm(baseline_vec))
        parallax = baseline / max(median_depth, 1e-6)
        if not np.isfinite(parallax) or parallax <= 1e-5:
            continue

        overlap = shared / max(1.0, math.sqrt(len(ref_ids) * len(src_ids)))
        # Log-normal preference around a moderate baseline/depth ratio.
        log_ratio = math.log(max(parallax, 1e-8) / max(parallax_target, 1e-5))
        baseline_score = math.exp(-0.5 * (log_ratio / 0.85) ** 2)
        # Prefer a lateral baseline component; a camera displacement almost
        # entirely along the optical axis supplies less stereo parallax.
        baseline_direction = baseline_vec / max(baseline, 1e-8)
        axial_fraction = abs(float(np.dot(baseline_direction, ref_dir)))
        lateral_fraction = math.sqrt(max(0.0, 1.0 - axial_fraction * axial_fraction))
        baseline_score *= 0.25 + 0.75 * lateral_fraction

        src_dir = src.R.T @ np.array([0.0, 0.0, 1.0])
        direction_cos = float(np.clip(np.dot(ref_dir, src_dir), -1.0, 1.0))
        angle = math.acos(direction_cos)
        direction_score = math.exp(-0.5 * (angle / sigma) ** 2)

        score = (overlap ** 0.7) * baseline_score * direction_score
        candidates.append((score, shared, baseline, angle, src))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return [x[4] for x in candidates[:n_sources]]

# -----------------------------------------------------------------------------
# Plane-sweep photometric matching
# -----------------------------------------------------------------------------


def make_pixel_grid(height: int, width: int, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32), indexing="ij"
    )
    ones = torch.ones_like(xx)
    return torch.stack((xx, yy, ones), dim=0).reshape(3, -1)


def make_homography(K_ref: np.ndarray, K_src: np.ndarray,
                    ref: ImageRecord, src: ImageRecord, depth: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    R_rel = src.R @ ref.R.T
    t_rel = src.tvec - R_rel @ ref.tvec
    n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    H = K_src @ (R_rel + np.outer(t_rel, n) / float(depth)) @ np.linalg.inv(K_ref)
    return H, R_rel, t_rel


def homography_grid(H: np.ndarray, height: int, width: int,
                   device: torch.device) -> torch.Tensor:
    """Build the backward-sampling grid for grid_sample.

    Invalid/behind-camera homogeneous projections are sent outside the image,
    rather than clamping a negative projective denominator to a positive value.
    """
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32), indexing="ij"
    )
    coords = torch.stack((xx, yy, torch.ones_like(xx)), dim=0).reshape(3, -1)
    Ht = torch.as_tensor(H, dtype=torch.float32, device=device)
    warped = Ht @ coords
    den = warped[2]
    good = torch.isfinite(den) & (den > 1e-8)
    safe_den = torch.where(good, den, torch.ones_like(den))
    xs = torch.where(good, warped[0] / safe_den, torch.full_like(den, 1e6))
    ys = torch.where(good, warped[1] / safe_den, torch.full_like(den, 1e6))
    grid = torch.stack((2.0 * xs / max(width - 1, 1) - 1.0,
                        2.0 * ys / max(height - 1, 1) - 1.0), dim=-1)
    return grid.reshape(1, height, width, 2)


def guided_filter_cost(guidance: np.ndarray, cost: np.ndarray, valid: np.ndarray,
                       radius: int, eps: float) -> np.ndarray:
    """Edge-aware guided filtering of one cost-volume slice.

    Invalid pixels remain invalid. The filter is normalised over valid samples,
    so +inf entries do not contaminate neighbouring costs.
    """
    if radius <= 0 or not np.any(valid):
        out = np.full(cost.shape, np.inf, dtype=np.float32)
        out[valid] = cost[valid]
        return out

    I = np.asarray(guidance, dtype=np.float32)
    p = np.asarray(cost, dtype=np.float32)
    m = np.asarray(valid, dtype=np.float32)
    # Never multiply infinity by zero: that would produce NaNs which spread
    # through the box filters. Invalid costs are replaced before aggregation.
    p_safe = np.where(valid, p, 0.0).astype(np.float32)
    ksize = (2 * radius + 1, 2 * radius + 1)
    border = cv2.BORDER_REFLECT

    N = cv2.boxFilter(m, -1, ksize, normalize=False, borderType=border)
    safe_N = np.maximum(N, 1.0)
    mean_I = cv2.boxFilter(I * m, -1, ksize, normalize=False, borderType=border) / safe_N
    mean_p = cv2.boxFilter(p_safe * m, -1, ksize, normalize=False, borderType=border) / safe_N
    corr_I = cv2.boxFilter(I * I * m, -1, ksize, normalize=False, borderType=border) / safe_N
    corr_Ip = cv2.boxFilter(I * p_safe * m, -1, ksize, normalize=False, borderType=border) / safe_N

    var_I = np.maximum(corr_I - mean_I * mean_I, 0.0)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a * m, -1, ksize, normalize=False, borderType=border) / safe_N
    mean_b = cv2.boxFilter(b * m, -1, ksize, normalize=False, borderType=border) / safe_N
    q = np.clip(mean_a * I + mean_b, 0.0, 2.0)
    out = np.full(cost.shape, np.inf, dtype=np.float32)
    out[valid] = q[valid]
    return out


def aggregate_source_costs(source_costs: List[torch.Tensor],
                           source_valids: List[torch.Tensor],
                           min_views: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Conventional per-pixel median across finite source costs."""
    stack = torch.stack(source_costs, dim=0)
    support = torch.stack(source_valids, dim=0).sum(dim=0)
    sortable = torch.where(torch.isfinite(stack), stack,
                           torch.full_like(stack, float("inf")))
    sorted_costs = torch.sort(sortable, dim=0).values
    lower_idx = ((support - 1).clamp_min(0) // 2).long()
    upper_idx = (support // 2).clamp_max(stack.shape[0] - 1).long()
    lower = torch.gather(sorted_costs, 0, lower_idx.unsqueeze(0)).squeeze(0)
    upper = torch.gather(sorted_costs, 0, upper_idx.unsqueeze(0)).squeeze(0)
    median = 0.5 * (lower + upper)
    enough = support >= min_views
    median = torch.where(enough & torch.isfinite(median), median,
                         torch.full_like(median, float("inf")))
    return median, support

def box_sum(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    return F.conv2d(x, kernel, padding=kernel.shape[-1] // 2)


def zncc_cost_map(ref_gray: torch.Tensor, warped_src: torch.Tensor,
                  valid_mask: torch.Tensor, patch_kernel: torch.Tensor,
                  patch_area: int, min_patch_fraction: float) -> Tuple[torch.Tensor, torch.Tensor]:
    m = valid_mask.float()
    a = ref_gray
    b = warped_src
    n = box_sum(m, patch_kernel)
    safe_n = n.clamp_min(1.0)
    sa = box_sum(a * m, patch_kernel)
    sb = box_sum(b * m, patch_kernel)
    saa = box_sum(a * a * m, patch_kernel)
    sbb = box_sum(b * b * m, patch_kernel)
    sab = box_sum(a * b * m, patch_kernel)

    cov = sab - (sa * sb / safe_n)
    va = (saa - sa * sa / safe_n).clamp_min(0.0)
    vb = (sbb - sb * sb / safe_n).clamp_min(0.0)
    denom = torch.sqrt(va * vb).clamp_min(1e-8)
    corr = (cov / denom).clamp(-1.0, 1.0)
    cost = 1.0 - corr
    valid = (n >= min_patch_fraction * patch_area) & (va > 1e-7) & (vb > 1e-7)
    return cost[0, 0], valid[0, 0]


def sparse_occlusion_validity(src: ViewData, grid: torch.Tensor, z_src: torch.Tensor,
                              occ_rel: float, occ_abs: float) -> torch.Tensor:
    supported = F.grid_sample(src.sparse_zbuffer_support_t, grid, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0] > 0.5
    nearest_sparse = F.grid_sample(src.sparse_zbuffer_min_t, grid, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0]
    is_occluded = supported & (nearest_sparse > 0) & (nearest_sparse < z_src - torch.maximum(torch.full_like(z_src, occ_abs), occ_rel * z_src))
    return ~is_occluded


def evaluate_source_at_depth(ref: ViewData, src: ViewData, depth: float,
                             base_grid: torch.Tensor, patch_kernel: torch.Tensor,
                             patch_area: int, min_patch_fraction: float,
                             occ_rel: float, occ_abs: float) -> Tuple[torch.Tensor, torch.Tensor]:
    h, w = ref.image_rgb.shape[:2]
    H, R_rel, t_rel = make_homography(ref.K, src.K, ref.record, src.record, depth)
    grid = homography_grid(H, h, w, base_grid.device)
    warped = F.grid_sample(src.gray, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    src_mask = F.grid_sample(src.mask, grid, mode="nearest", padding_mode="zeros", align_corners=True)

    Kinv = torch.as_tensor(np.linalg.inv(ref.K), dtype=torch.float32, device=base_grid.device)
    rays = Kinv @ base_grid
    Rrow = torch.as_tensor(R_rel[2], dtype=torch.float32, device=base_grid.device)
    t_z = float(t_rel[2])
    z_src = (depth * (Rrow @ rays) + t_z).reshape(h, w)

    inside = ((grid[0, ..., 0] >= -1.0) & (grid[0, ..., 0] <= 1.0) &
              (grid[0, ..., 1] >= -1.0) & (grid[0, ..., 1] <= 1.0))
    visible = sparse_occlusion_validity(src, grid, z_src, occ_rel, occ_abs)
    valid = (inside & (src_mask[0, 0] > 0.5) & (ref.mask[0, 0] > 0.5) &
             (z_src > 1e-6) & visible)
    return zncc_cost_map(ref.gray, warped, valid[None, None], patch_kernel,
                         patch_area, min_patch_fraction)


def evaluate_source_at_depth_map(ref: ViewData, src: ViewData,
                                 depth_map: torch.Tensor,
                                 base_grid: torch.Tensor,
                                 patch_kernel: torch.Tensor,
                                 patch_area: int, min_patch_fraction: float,
                                 occ_rel: float, occ_abs: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact per-pixel reprojection for local refinement around a coarse map.

    Unlike the coarse sweep, neighbouring pixels need not lie on one common
    plane. Each reference pixel is back-projected at its own candidate depth and
    projected into the source camera. Patch matching is consequently a local
    depth-map warp, not a single plane-induced homography.
    """
    h, w = ref.image_rgb.shape[:2]
    device = base_grid.device
    Kinv = torch.as_tensor(np.linalg.inv(ref.K), dtype=torch.float32, device=device)
    Ksrc = torch.as_tensor(src.K, dtype=torch.float32, device=device)
    R_rel_np = src.record.R @ ref.record.R.T
    t_rel_np = src.record.tvec - R_rel_np @ ref.record.tvec
    R_rel = torch.as_tensor(R_rel_np, dtype=torch.float32, device=device)
    t_rel = torch.as_tensor(t_rel_np, dtype=torch.float32, device=device).reshape(3, 1)

    rays = Kinv @ base_grid
    z = depth_map.reshape(1, -1)
    Xref = rays * z
    Xsrc = R_rel @ Xref + t_rel
    projected = Ksrc @ Xsrc
    den = projected[2]
    good_den = torch.isfinite(den) & (den > 1e-8) & (z.reshape(-1) > 0)
    safe_den = torch.where(good_den, den, torch.ones_like(den))
    us = torch.where(good_den, projected[0] / safe_den, torch.full_like(den, 1e6))
    vs = torch.where(good_den, projected[1] / safe_den, torch.full_like(den, 1e6))
    grid = torch.stack((2.0 * us / max(w - 1, 1) - 1.0,
                        2.0 * vs / max(h - 1, 1) - 1.0), dim=-1).reshape(1, h, w, 2)

    warped = F.grid_sample(src.gray, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    src_mask = F.grid_sample(src.mask, grid, mode="nearest", padding_mode="zeros", align_corners=True)
    inside = ((grid[0, ..., 0] >= -1.0) & (grid[0, ..., 0] <= 1.0) &
              (grid[0, ..., 1] >= -1.0) & (grid[0, ..., 1] <= 1.0))
    z_src = Xsrc[2].reshape(h, w)
    visible = sparse_occlusion_validity(src, grid, z_src, occ_rel, occ_abs)
    valid = (inside & good_den.reshape(h, w) & (src_mask[0, 0] > 0.5) &
             (ref.mask[0, 0] > 0.5) & visible & (z_src > 1e-6))
    return zncc_cost_map(ref.gray, warped, valid[None, None], patch_kernel,
                         patch_area, min_patch_fraction)

def estimate_depth_for_view(ref: ViewData, source_views: List[ViewData],
                            depth_min: float, depth_max: float,
                            num_depths: int, patch_size: int,
                            min_views: int, min_patch_fraction: float,
                            min_confidence: float, occ_rel: float, occ_abs: float,
                            device: torch.device,
                            guided_radius: int = 5, guided_eps: float = 1e-3,
                            do_regularize: bool = True,
                            refinement_candidates: int = 5,
                            do_refine: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    h, w = ref.image_rgb.shape[:2]
    depths = np.linspace(depth_min, depth_max, num_depths, dtype=np.float64)
    step = float(depths[1] - depths[0])
    pixel_grid = make_pixel_grid(h, w, device)
    kernel = torch.ones((1, 1, patch_size, patch_size), dtype=torch.float32, device=device)
    patch_area = patch_size * patch_size
    cost_volume = np.full((num_depths, h, w), np.inf, dtype=np.float32)
    support_volume = np.zeros((num_depths, h, w), dtype=np.uint8)

    for di, z in enumerate(depths):
        source_costs, source_valids = [], []
        for src in source_views:
            cost, valid = evaluate_source_at_depth(
                ref, src, float(z), pixel_grid, kernel, patch_area,
                min_patch_fraction, occ_rel, occ_abs
            )
            source_costs.append(torch.where(valid, cost, torch.full_like(cost, float("inf"))))
            source_valids.append(valid)
        median_cost, support = aggregate_source_costs(source_costs, source_valids, min_views)
        cost_volume[di] = median_cost.detach().cpu().numpy()
        support_volume[di] = support.detach().cpu().numpy().astype(np.uint8)

    # Edge-aware spatial regularisation of every depth slice before argmin.
    guidance = ref.gray[0, 0].detach().cpu().numpy().astype(np.float32)
    if do_regularize and guided_radius > 0:
        for di in range(num_depths):
            valid_slice = np.isfinite(cost_volume[di]) & (support_volume[di] >= min_views)
            cost_volume[di] = guided_filter_cost(
                guidance, cost_volume[di], valid_slice, guided_radius, guided_eps
            )

    best_idx = np.argmin(cost_volume, axis=0)
    yy, xx = np.indices((h, w))
    best_cost = np.take_along_axis(cost_volume, best_idx[None], axis=0)[0]
    best_support = np.take_along_axis(support_volume, best_idx[None], axis=0)[0]
    coarse_depth = depths[best_idx].astype(np.float32)
    coarse_valid = np.isfinite(best_cost) & (best_support >= min_views)

    if do_refine and refinement_candidates >= 3:
        if refinement_candidates % 2 == 0:
            refinement_candidates += 1
        offsets = np.linspace(-0.75, 0.75, refinement_candidates, dtype=np.float32)
        local_depth_maps = np.stack([
            np.clip(coarse_depth + off * step, depth_min, depth_max)
            for off in offsets
        ], axis=0)
        refine_costs = np.full((len(offsets), h, w), np.inf, dtype=np.float32)
        refine_supports = np.zeros((len(offsets), h, w), dtype=np.uint8)
        coarse_valid_t = torch.from_numpy(coarse_valid).to(device=device)

        for ri in range(len(offsets)):
            z_map_t = torch.from_numpy(local_depth_maps[ri]).to(device=device, dtype=torch.float32)
            source_costs, source_valids = [], []
            for src in source_views:
                cost, valid = evaluate_source_at_depth_map(
                    ref, src, z_map_t, pixel_grid, kernel, patch_area,
                    min_patch_fraction, occ_rel, occ_abs
                )
                valid = valid & coarse_valid_t
                source_costs.append(torch.where(valid, cost, torch.full_like(cost, float("inf"))))
                source_valids.append(valid)
            median_cost, support = aggregate_source_costs(source_costs, source_valids, min_views)
            cost_np = median_cost.detach().cpu().numpy()
            support_np = support.detach().cpu().numpy().astype(np.uint8)
            valid_slice = np.isfinite(cost_np) & (support_np >= min_views)
            if do_regularize and guided_radius > 0:
                cost_np = guided_filter_cost(guidance, cost_np, valid_slice,
                                             max(1, guided_radius // 2), guided_eps)
            refine_costs[ri] = cost_np
            refine_supports[ri] = support_np

        refine_best_idx = np.argmin(refine_costs, axis=0)
        best_cost = np.take_along_axis(refine_costs, refine_best_idx[None], axis=0)[0]
        best_support = np.take_along_axis(refine_supports, refine_best_idx[None], axis=0)[0]
        depth_map = np.take_along_axis(local_depth_maps, refine_best_idx[None], axis=0)[0]

        # Exclude the selected local hypothesis and its immediate neighbours
        # when measuring uniqueness, avoiding penalisation for a broad smooth basin.
        second_volume = refine_costs.copy()
        second_volume[np.maximum(refine_best_idx - 1, 0), yy, xx] = np.inf
        second_volume[refine_best_idx, yy, xx] = np.inf
        second_volume[np.minimum(refine_best_idx + 1, len(offsets) - 1), yy, xx] = np.inf
        second_cost = np.min(second_volume, axis=0)
        with np.errstate(invalid="ignore"):
            margin = second_cost - best_cost
        effective_step = step * float(offsets[1] - offsets[0])
    else:
        depth_map = coarse_depth
        second_volume = cost_volume.copy()
        second_volume[np.maximum(best_idx - 1, 0), yy, xx] = np.inf
        second_volume[best_idx, yy, xx] = np.inf
        second_volume[np.minimum(best_idx + 1, num_depths - 1), yy, xx] = np.inf
        second_cost = np.min(second_volume, axis=0)
        with np.errstate(invalid="ignore"):
            margin = second_cost - best_cost
        effective_step = step

    valid = (coarse_valid & np.isfinite(best_cost) & np.isfinite(second_cost) &
             np.isfinite(margin) & (best_support >= min_views) &
             (margin >= min_confidence))
    valid &= ref.mask[0, 0].detach().cpu().numpy() > 0.5
    depth_map = depth_map.astype(np.float32)
    depth_map[~valid] = 0.0
    confidence = np.where(np.isfinite(margin), margin, 0.0).astype(np.float32)
    confidence[~valid] = 0.0
    best_cost[~valid] = np.inf
    return depth_map, confidence, valid.astype(np.uint8), best_cost.astype(np.float32), effective_step

# -----------------------------------------------------------------------------
# Cross-view depth consistency and point-cloud fusion
# -----------------------------------------------------------------------------


def backproject_depth(depth: np.ndarray, view: ViewData) -> np.ndarray:
    h, w = depth.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    pix = np.stack((xx.ravel(), yy.ravel(), np.ones(h * w)), axis=0)
    rays = np.linalg.inv(view.K) @ pix
    z = depth.ravel().astype(np.float64)
    Xc = rays * z[None, :]
    Xw = view.record.R.T @ (Xc - view.record.tvec[:, None])
    return Xw.T.reshape(h, w, 3).astype(np.float32)


def cross_view_filter(ref_name: str, ref_depth: np.ndarray, ref_valid: np.ndarray,
                      ref_view: ViewData, source_names: List[str],
                      depth_maps: Dict[str, np.ndarray], valid_maps: Dict[str, np.ndarray],
                      views: Dict[str, ViewData], rel_tol: float, abs_tol: float,
                      min_consistent: int,
                      depth_steps: Optional[Dict[str, float]] = None) -> np.ndarray:
    h, w = ref_depth.shape
    ys, xs = np.nonzero((ref_valid > 0) & (ref_depth > 0))
    output = np.zeros((h, w), dtype=np.uint8)
    if len(xs) == 0:
        return output

    pix = np.vstack((xs.astype(np.float64), ys.astype(np.float64), np.ones(len(xs))))
    rays = np.linalg.inv(ref_view.K) @ pix
    z = ref_depth[ys, xs].astype(np.float64)
    Xc = rays * z[None, :]
    Xw = ref_view.record.R.T @ (Xc - ref_view.record.tvec[:, None])
    keep_count = np.zeros(len(xs), dtype=np.uint16)
    depth_steps = depth_steps or {}

    for src_name in source_names:
        if src_name == ref_name or src_name not in depth_maps or src_name not in views:
            continue
        src_depth = depth_maps[src_name]
        src_valid = valid_maps[src_name]
        src_view = views[src_name]
        Xs = src_view.record.R @ Xw + src_view.record.tvec[:, None]
        zs = Xs[2]
        proj = src_view.K @ Xs
        den = proj[2]
        finite = np.isfinite(den) & (den > 1e-8) & (zs > 1e-6)
        us = np.full(len(xs), -1.0, dtype=np.float64)
        vs = np.full(len(xs), -1.0, dtype=np.float64)
        us[finite] = proj[0, finite] / den[finite]
        vs[finite] = proj[1, finite] / den[finite]
        finite &= np.isfinite(us) & np.isfinite(vs)
        u_round = np.zeros(len(xs), dtype=np.int32)
        v_round = np.zeros(len(xs), dtype=np.int32)
        u_round[finite] = np.rint(us[finite]).astype(np.int32)
        v_round[finite] = np.rint(vs[finite]).astype(np.int32)
        inside = (finite & (u_round >= 0) & (u_round < src_depth.shape[1]) &
                  (v_round >= 0) & (v_round < src_depth.shape[0]))
        idx = np.where(inside)[0]
        if idx.size == 0:
            continue
        su, sv = u_round[idx], v_round[idx]
        ok = (src_valid[sv, su] > 0) & np.isfinite(src_depth[sv, su]) & (src_depth[sv, su] > 0)
        good_idx = idx[ok]
        if good_idx.size:
            observed = src_depth[v_round[good_idx], u_round[good_idx]]
            predicted = zs[good_idx]
            quantisation = 0.75 * float(depth_steps.get(src_name, 0.0))
            tol = np.maximum(np.maximum(abs_tol, rel_tol * predicted), quantisation)
            consistent = np.abs(observed - predicted) <= tol
            keep_count[good_idx[consistent]] += 1

    output[ys, xs] = (keep_count >= min_consistent).astype(np.uint8)
    return output

def voxel_downsample(points: np.ndarray, colors: np.ndarray, voxel: float) -> Tuple[np.ndarray, np.ndarray]:
    if voxel <= 0 or len(points) == 0:
        return points, colors
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    n = int(inverse.max()) + 1
    xyz_sum = np.zeros((n, 3), dtype=np.float64)
    rgb_sum = np.zeros((n, 3), dtype=np.float64)
    counts = np.bincount(inverse, minlength=n).astype(np.float64)
    for c in range(3):
        xyz_sum[:, c] = np.bincount(inverse, weights=points[:, c], minlength=n)
        rgb_sum[:, c] = np.bincount(inverse, weights=colors[:, c], minlength=n)
    return (xyz_sum / counts[:, None]).astype(np.float32), np.clip(rgb_sum / counts[:, None], 0, 255).astype(np.uint8)


def statistical_outlier_filter(points: np.ndarray, colors: np.ndarray, neighbors: int, std_ratio: float) -> Tuple[np.ndarray, np.ndarray]:
    if len(points) <= neighbors + 1:
        return points, colors
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        print("WARNING: SciPy is not installed; skipping statistical outlier removal.")
        return points, colors
    tree = cKDTree(points)
    distances, _ = tree.query(points, k=neighbors + 1, workers=-1)
    mean_dist = distances[:, 1:].mean(axis=1)
    threshold = mean_dist.mean() + std_ratio * mean_dist.std()
    keep = mean_dist <= threshold
    return points[keep], colors[keep]


def write_binary_ply(path: Path, points: np.ndarray, colors: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1")
    ])
    verts = np.empty(len(points), dtype=dtype)
    verts["x"], verts["y"], verts["z"] = points[:, 0], points[:, 1], points[:, 2]
    verts["red"], verts["green"], verts["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        verts.tofile(f)


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description="Bounded Plane Sweep MVS v3: guided cost regularisation, local refinement and stronger multi-view checks."
    )
    p.add_argument("--images", required=True, type=Path,
                   help="COLMAP image_undistorter output images directory")
    p.add_argument("--sparse", required=True, type=Path,
                   help="Undistorted COLMAP sparse model directory")
    p.add_argument("--output", required=True, type=Path,
                   help="Output directory")
    p.add_argument("--max-image-size", type=int, default=480)
    p.add_argument("--num-depths", type=int, default=32,
                   help="Number of coarse global depth planes")
    p.add_argument("--num-source-views", type=int, default=5)
    p.add_argument("--min-shared-points", type=int, default=50)
    p.add_argument("--min-anchors", type=int, default=30)
    p.add_argument("--depth-margin", type=float, default=0.15)
    p.add_argument("--fallback-depth-margin", type=float, default=0.35)
    p.add_argument("--patch-size", type=int, default=7)
    p.add_argument("--min-views", type=int, default=3,
                   help="Minimum valid source views for each pixel-depth cost")
    p.add_argument("--min-patch-fraction", type=float, default=0.80)
    p.add_argument("--min-confidence", type=float, default=0.015)
    p.add_argument("--occ-radius", type=int, default=3)
    p.add_argument("--occ-relative-tolerance", type=float, default=0.03)
    p.add_argument("--occ-absolute-tolerance", type=float, default=0.01)
    p.add_argument("--cross-view-relative-tolerance", type=float, default=0.03)
    p.add_argument("--cross-view-absolute-tolerance", type=float, default=0.02)
    p.add_argument("--min-consistent-views", type=int, default=2,
                   help="Minimum other reference depth maps that must support a point")
    p.add_argument("--guided-filter-radius", type=int, default=5)
    p.add_argument("--guided-filter-eps", type=float, default=1e-3)
    p.add_argument("--no-cost-regularization", action="store_true")
    p.add_argument("--refinement-candidates", type=int, default=5,
                   help="Odd number of per-pixel depth-map refinement candidates")
    p.add_argument("--no-local-refinement", action="store_true")
    p.add_argument("--parallax-target", type=float, default=0.08)
    p.add_argument("--orientation-sigma-deg", type=float, default=35.0)
    p.add_argument("--voxel-fraction", type=float, default=0.0005,
                   help="Voxel size as a fraction of the sparse cloud bounding-box diagonal; 0 disables")
    p.add_argument("--sor-neighbors", type=int, default=20)
    p.add_argument("--sor-std-ratio", type=float, default=2.0)
    p.add_argument("--no-sor", action="store_true")
    p.add_argument("--limit-images", type=int, default=0,
                   help="Limit reference depth maps only; all registered images remain available as source views")
    p.add_argument("--cpu", action="store_true", help="Force CPU; otherwise use CUDA when available")
    p.add_argument("--save-intermediate", action="store_true",
                   help="Save per-image depth/confidence NPZ files")
    return p.parse_args()

def main():
    args = parse_args()
    if args.patch_size < 3 or args.patch_size % 2 == 0:
        raise ValueError("--patch-size must be an odd integer >= 3")
    if args.num_depths < 4:
        raise ValueError("--num-depths must be at least 4")
    if args.min_views < 2 or args.min_views > args.num_source_views:
        raise ValueError("Require 2 <= --min-views <= --num-source-views")
    if args.min_consistent_views < 1:
        raise ValueError("--min-consistent-views must be at least 1")
    if args.refinement_candidates < 5 and not args.no_local_refinement:
        raise ValueError("--refinement-candidates must be >= 5 for a meaningful second-best test")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
        if torch.version.cuda is None or not torch.version.cuda.startswith("12.6"):
            print("WARNING: this is not a PyTorch CUDA 12.6 build.")
    else:
        print("WARNING: CUDA unavailable; this run will be slow.")

    cameras, images_dict, points3D = load_colmap_model(args.sparse)
    all_images = sorted(images_dict.values(), key=lambda x: x.image_id)
    reference_images = all_images[:args.limit_images] if args.limit_images > 0 else all_images
    if len(all_images) < 3 or len(reference_images) < 3:
        raise ValueError("At least three registered images are required.")

    args.output.mkdir(parents=True, exist_ok=True)
    depth_dir = args.output / "depth_maps"
    conf_dir = args.output / "confidence_maps"
    depth_dir.mkdir(exist_ok=True)
    conf_dir.mkdir(exist_ok=True)

    print(f"Loaded {len(cameras)} cameras, {len(all_images)} registered images, {len(points3D)} sparse points.")
    print(f"Reference images to process: {len(reference_images)}; source candidates: {len(all_images)}")
    print("Foreground masks are intentionally disabled; all image regions are eligible.")

    # Load all registered views so even a limited reference pilot can select
    # source images from the complete COLMAP image set.
    views: Dict[str, ViewData] = {}
    print("Loading all undistorted images and sparse geometry...")
    for rec in tqdm(all_images):
        views[rec.name] = load_view_data(
            rec, cameras, points3D, args.images, None,
            args.max_image_size, device, args.occ_radius
        )

    dims = {v.image_rgb.shape[:2] for v in views.values()}
    if len(dims) != 1:
        raise ValueError("Images do not share one working resolution. Use consistent undistorted images.")

    # Precompute track sets once rather than rebuilding them for every image pair.
    track_sets = {
        rec.image_id: set(int(x) for x in rec.point3D_ids if x >= 0)
        for rec in all_images
    }

    source_names: Dict[str, List[str]] = {}
    bounds: Dict[str, Tuple[float, float]] = {}
    bounds_report: Dict[str, dict] = {}
    print("Selecting source views and estimating sparse-guided depth ranges...")
    for rec in reference_images:
        view = views[rec.name]
        try:
            lo, hi, nanchors, bounds_method = robust_depth_bounds(
                view, points3D, args.depth_margin, args.min_anchors,
                args.fallback_depth_margin
            )
        except ValueError as exc:
            print(f"WARNING: skipping {rec.name}: {exc}")
            bounds_report[rec.name] = {"status": "skipped", "reason": str(exc)}
            continue

        direct_z = view.anchor_depths[np.isfinite(view.anchor_depths) & (view.anchor_depths > 0)]
        median_depth = float(np.median(direct_z)) if direct_z.size else 0.5 * (lo + hi)
        sources = select_source_views(
            rec, all_images, median_depth, args.num_source_views,
            args.min_shared_points, track_sets,
            args.parallax_target, args.orientation_sigma_deg
        )
        if len(sources) < args.min_views:
            msg = f"only {len(sources)} suitable source views (need {args.min_views})"
            print(f"WARNING: skipping {rec.name}: {msg}")
            bounds_report[rec.name] = {"status": "skipped", "reason": msg}
            continue

        source_names[rec.name] = [src.name for src in sources]
        bounds[rec.name] = (lo, hi)
        bounds_report[rec.name] = {
            "status": "scheduled",
            "depth_bounds_method": bounds_method,
            "anchor_count": nanchors,
            "depth_min": lo,
            "depth_max": hi,
            "source_views": source_names[rec.name],
        }
        print(f"{rec.name}: anchors={nanchors} ({bounds_method}), depth=[{lo:.4f}, {hi:.4f}], sources={len(sources)}")

    if not source_names:
        raise RuntimeError("No reference images have sufficient depth anchors and source-view overlap.")

    depth_maps: Dict[str, np.ndarray] = {}
    valid_maps: Dict[str, np.ndarray] = {}
    confidence_maps: Dict[str, np.ndarray] = {}
    depth_steps: Dict[str, float] = {}
    costs_report = {}
    print("Running guided, coarse-to-fine bounded plane sweep...")
    for ref_name in tqdm(list(source_names.keys())):
        ref = views[ref_name]
        src_views = [views[n] for n in source_names[ref_name]]
        lo, hi = bounds[ref_name]
        fallback_used = bounds_report[ref_name]["depth_bounds_method"] != "observed_sparse_tracks"
        image_min_confidence = args.min_confidence * (1.5 if fallback_used else 1.0)
        depth, confidence, valid, best_cost, effective_step = estimate_depth_for_view(
            ref, src_views, lo, hi, args.num_depths, args.patch_size,
            args.min_views, args.min_patch_fraction, image_min_confidence,
            args.occ_relative_tolerance, args.occ_absolute_tolerance, device,
            args.guided_filter_radius, args.guided_filter_eps,
            not args.no_cost_regularization,
            args.refinement_candidates, not args.no_local_refinement
        )
        depth_maps[ref_name] = depth
        valid_maps[ref_name] = valid
        confidence_maps[ref_name] = confidence
        depth_steps[ref_name] = effective_step
        costs_report[ref_name] = {
            "valid_pixels_before_cross_view": int(valid.sum()),
            "valid_fraction": float(valid.mean()),
            "median_confidence_margin": float(np.median(confidence[valid > 0])) if valid.any() else 0.0,
            "depth_min": float(lo), "depth_max": float(hi),
            "coarse_depth_step": float((hi - lo) / (args.num_depths - 1)),
            "local_refinement_step": float(effective_step),
            "depth_bounds_method": bounds_report[ref_name]["depth_bounds_method"],
            "source_views": source_names[ref_name],
        }
        if args.save_intermediate:
            safe_name = Path(ref_name).stem
            np.savez_compressed(depth_dir / f"{safe_name}.npz", depth=depth, valid=valid)
            np.savez_compressed(conf_dir / f"{safe_name}.npz",
                                confidence=confidence, best_cost=best_cost)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not depth_maps:
        raise RuntimeError("No depth maps were successfully estimated.")

    # Cross-view consistency uses a geometrically selected subset of the depth
    # maps available in this run. For a full run this is the source-view set;
    # for --limit-images pilots it selects alternatives from the processed pilot
    # references, while photometric matching still had access to all 128 images.
    validation_names = list(depth_maps.keys())
    pre_depth_maps = {k: v.copy() for k, v in depth_maps.items()}
    pre_valid_maps = {k: v.copy() for k, v in valid_maps.items()}
    record_by_name = {rec.name: rec for rec in all_images}
    validation_sources: Dict[str, List[str]] = {}
    for ref_name in validation_names:
        ref_record = record_by_name[ref_name]
        available_records = [record_by_name[n] for n in validation_names if n != ref_name]
        direct_z = views[ref_name].anchor_depths
        direct_z = direct_z[np.isfinite(direct_z) & (direct_z > 0)]
        median_depth = float(np.median(direct_z)) if direct_z.size else 0.5 * sum(bounds[ref_name])
        selected = select_source_views(
            ref_record, available_records, median_depth,
            min(args.num_source_views, len(available_records)),
            args.min_shared_points, track_sets,
            args.parallax_target, args.orientation_sigma_deg
        )
        if len(selected) < args.min_consistent_views:
            # Fall back to all remaining processed reference maps; the per-point
            # projection/validity tests still decide which views actually support it.
            selected = available_records
        validation_sources[ref_name] = [x.name for x in selected]

    print("Applying synchronous cross-view depth consistency...")
    consistency_masks: Dict[str, np.ndarray] = {}
    for ref_name in tqdm(validation_names):
        consistency_masks[ref_name] = cross_view_filter(
            ref_name, pre_depth_maps[ref_name], pre_valid_maps[ref_name],
            views[ref_name], validation_sources[ref_name],
            pre_depth_maps, pre_valid_maps, views,
            args.cross_view_relative_tolerance,
            args.cross_view_absolute_tolerance, args.min_consistent_views,
            depth_steps
        )

    final_points, final_colors = [], []
    for ref_name in tqdm(validation_names):
        consistent = consistency_masks[ref_name]
        depth = pre_depth_maps[ref_name].copy()
        depth[consistent == 0] = 0.0
        xyz_map = backproject_depth(depth, views[ref_name])
        points = xyz_map[consistent > 0]
        colors = views[ref_name].image_rgb[consistent > 0]
        if len(points):
            final_points.append(points)
            final_colors.append(colors)
        costs_report[ref_name]["valid_pixels_after_cross_view"] = int(consistent.sum())
        costs_report[ref_name]["cross_view_validation_views"] = validation_sources[ref_name]
        if args.save_intermediate:
            safe_name = Path(ref_name).stem
            np.savez_compressed(depth_dir / f"{safe_name}_consistent.npz",
                                depth=depth, valid=consistent)

    if not final_points:
        raise RuntimeError("No points survived cross-view consistency. Inspect camera geometry or relax confidence/consistency thresholds.")

    points = np.concatenate(final_points, axis=0).astype(np.float32)
    colors = np.concatenate(final_colors, axis=0).astype(np.uint8)
    raw_count = int(len(points))
    raw_ply_path = args.output / "custom_dense_unfiltered.ply"
    write_binary_ply(raw_ply_path, points, colors)

    sparse_xyz = np.asarray([p.xyz for p in points3D.values()], dtype=np.float64)
    sparse_diag = float(np.linalg.norm(sparse_xyz.max(axis=0) - sparse_xyz.min(axis=0))) if len(sparse_xyz) else 1.0
    voxel_size = args.voxel_fraction * sparse_diag
    if voxel_size > 0:
        points, colors = voxel_downsample(points, colors, voxel_size)
    voxel_count = int(len(points))
    voxel_ply_path = args.output / "custom_dense_voxel_downsampled.ply"
    write_binary_ply(voxel_ply_path, points, colors)

    if not args.no_sor:
        points, colors = statistical_outlier_filter(
            points, colors, args.sor_neighbors, args.sor_std_ratio
        )
    filtered_count = int(len(points))
    ply_path = args.output / "custom_dense.ply"
    write_binary_ply(ply_path, points, colors)

    report = {
        "implementation": "bounded_plane_sweep_v3",
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "registered_images_available_as_source_views": len(all_images),
        "reference_images_requested": len(reference_images),
        "reference_images_processed": len(depth_maps),
        "reference_depth_maps": len(depth_maps),
        "reference_images_without_depth_maps": [x.name for x in reference_images if x.name not in depth_maps],
        "source_view_candidate_pool_size": len(all_images),
        "limit_images_restricts_source_view_pool": False,
        "sparse_points": len(points3D),
        "raw_fused_points": raw_count,
        "points_after_voxel_downsample": voxel_count,
        "points_after_statistical_filter": filtered_count,
        "working_max_image_size": args.max_image_size,
        "num_coarse_depth_hypotheses": args.num_depths,
        "num_source_views": args.num_source_views,
        "minimum_valid_photometric_views": args.min_views,
        "minimum_cross_view_consistent_views": args.min_consistent_views,
        "patch_size": args.patch_size,
        "cost_regularization": not args.no_cost_regularization,
        "guided_filter_radius": args.guided_filter_radius,
        "guided_filter_eps": args.guided_filter_eps,
        "local_depth_refinement": not args.no_local_refinement,
        "refinement_candidates": args.refinement_candidates,
        "voxel_size_world_units": voxel_size,
        "foreground_masks_used": False,
        "source_view_selection": "track_overlap * peaked_parallax_score * lateral_baseline_score * viewing_direction_similarity",
        "depth_bounds_fallback": "expanded projected sparse-point frustum; low-confidence threshold increased",
        "cross_view_validation": "selected geometrically suitable processed reference views, immutable snapshot",
        "per_reference": costs_report,
        "depth_bound_status": bounds_report,
    }
    (args.output / "reconstruction_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nFinished V3.")
    print(f"Reference depth maps: {len(depth_maps)}/{len(reference_images)}")
    print(f"Raw fused points: {raw_count:,}")
    print(f"After voxel downsampling: {voxel_count:,}")
    print(f"After statistical outlier removal: {filtered_count:,}")
    print(f"Unfiltered PLY: {raw_ply_path}")
    print(f"Voxel-downsampled PLY: {voxel_ply_path}")
    print(f"Final PLY: {ply_path}")
    print(f"Report: {args.output / 'reconstruction_report.json'}")


if __name__ == "__main__":
    main()

