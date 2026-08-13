#!/usr/bin/env python3
"""Render every OBJ mesh in a directory to a studio-style PNG screenshot.

The renderer is deliberately headless and only depends on NumPy and Pillow, so
it can be used on machines without an OpenGL display.  It also writes a contact
sheet and a JSON manifest describing every mesh that was read.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data/GOMP_USD/DGN/obj"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--size", type=int, default=900, help="Square PNG size in pixels")
    parser.add_argument("--columns", type=int, default=4, help="Contact-sheet column count")
    return parser.parse_args()


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    triangles: list[list[int]] = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if fields[0] == "v" and len(fields) >= 4:
                vertices.append([float(fields[1]), float(fields[2]), float(fields[3])])
            elif fields[0] == "f" and len(fields) >= 4:
                polygon: list[int] = []
                for token in fields[1:]:
                    vertex_token = token.split("/", 1)[0]
                    index = int(vertex_token)
                    if index < 0:
                        index = len(vertices) + index
                    else:
                        index -= 1
                    if not 0 <= index < len(vertices):
                        raise ValueError(f"{path}:{line_number}: invalid vertex index {token!r}")
                    polygon.append(index)
                for offset in range(1, len(polygon) - 1):
                    triangles.append([polygon[0], polygon[offset], polygon[offset + 1]])

    if not vertices or not triangles:
        raise ValueError(f"{path}: no renderable triangle mesh found")
    return np.asarray(vertices, dtype=np.float64), np.asarray(triangles, dtype=np.int32)


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1.0e-12)


def orient_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Make consistently inverted watertight meshes face outward."""
    tri = vertices[faces]
    signed_volume = float(np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))))
    if signed_volume < 0.0:
        return faces[:, [0, 2, 1]]
    return faces


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    face_vectors = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_vectors)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(lengths, 1.0e-12)


def camera_projection(vertices: np.ndarray, image_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # These DGN assets use Z as their vertical axis.  The oblique view exposes
    # the front, side, and top while remaining easy to compare across objects.
    toward_camera = normalize(np.array([1.45, -2.15, 1.25], dtype=np.float64))
    camera_right = normalize(np.cross(np.array([0.0, 0.0, 1.0]), toward_camera))
    camera_up = normalize(np.cross(toward_camera, camera_right))

    center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    centered = vertices - center
    projected = np.column_stack(
        (centered @ camera_right, centered @ camera_up, centered @ toward_camera)
    )
    span = np.ptp(projected[:, :2], axis=0)
    scale = 0.73 * image_size / max(float(span.max()), 1.0e-12)
    screen = np.empty_like(projected)
    screen[:, 0] = projected[:, 0] * scale + image_size * 0.5
    screen[:, 1] = image_size * 0.51 - projected[:, 1] * scale
    screen[:, 2] = projected[:, 2]
    return screen, toward_camera, center


def rasterize(
    vertices: np.ndarray,
    faces: np.ndarray,
    image_size: int,
    base_color: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    faces = orient_faces(vertices, faces)
    normals = vertex_normals(vertices, faces)
    screen, toward_camera, _ = camera_projection(vertices, image_size)

    rgb = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    alpha = np.zeros((image_size, image_size), dtype=np.uint8)
    z_buffer = np.full((image_size, image_size), -np.inf, dtype=np.float64)

    # A broad studio key light plus a cooler fill light.
    key_light = normalize(np.array([-1.4, -1.8, 2.7], dtype=np.float64))
    fill_light = normalize(np.array([1.8, 0.5, 0.9], dtype=np.float64))

    for face in faces:
        points = screen[face]
        min_x = max(int(math.floor(float(points[:, 0].min()))), 0)
        max_x = min(int(math.ceil(float(points[:, 0].max()))), image_size - 1)
        min_y = max(int(math.floor(float(points[:, 1].min()))), 0)
        max_y = min(int(math.ceil(float(points[:, 1].max()))), image_size - 1)
        if min_x > max_x or min_y > max_y:
            continue

        x0, y0 = points[0, :2]
        x1, y1 = points[1, :2]
        x2, y2 = points[2, :2]
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(float(denominator)) < 1.0e-10:
            continue

        grid_y, grid_x = np.mgrid[min_y : max_y + 1, min_x : max_x + 1]
        sample_x = grid_x + 0.5
        sample_y = grid_y + 0.5
        weight0 = ((y1 - y2) * (sample_x - x2) + (x2 - x1) * (sample_y - y2)) / denominator
        weight1 = ((y2 - y0) * (sample_x - x2) + (x0 - x2) * (sample_y - y2)) / denominator
        weight2 = 1.0 - weight0 - weight1
        inside = (weight0 >= -1.0e-7) & (weight1 >= -1.0e-7) & (weight2 >= -1.0e-7)
        if not np.any(inside):
            continue

        depth = weight0 * points[0, 2] + weight1 * points[1, 2] + weight2 * points[2, 2]
        z_region = z_buffer[min_y : max_y + 1, min_x : max_x + 1]
        visible = inside & (depth > z_region)
        if not np.any(visible):
            continue

        face_normals = normals[face]
        pixel_normals = (
            weight0[..., None] * face_normals[0]
            + weight1[..., None] * face_normals[1]
            + weight2[..., None] * face_normals[2]
        )
        normal_lengths = np.linalg.norm(pixel_normals, axis=2, keepdims=True)
        pixel_normals /= np.maximum(normal_lengths, 1.0e-12)

        # If a source has local winding defects, light its visible side instead
        # of creating inexplicable black patches.
        facing = np.sum(pixel_normals * toward_camera[None, None, :], axis=2) < 0.0
        pixel_normals[facing] *= -1.0
        diffuse = np.maximum(np.sum(pixel_normals * key_light[None, None, :], axis=2), 0.0)
        fill = np.maximum(np.sum(pixel_normals * fill_light[None, None, :], axis=2), 0.0)
        rim = np.power(
            1.0 - np.clip(np.abs(np.sum(pixel_normals * toward_camera[None, None, :], axis=2)), 0.0, 1.0),
            2.2,
        )
        brightness = np.clip(0.40 + 0.52 * diffuse + 0.16 * fill + 0.10 * rim, 0.0, 1.18)
        color = np.clip(base_color[None, None, :] * brightness[..., None], 0.0, 255.0).astype(np.uint8)

        z_region[visible] = depth[visible]
        rgb_region = rgb[min_y : max_y + 1, min_x : max_x + 1]
        alpha_region = alpha[min_y : max_y + 1, min_x : max_x + 1]
        rgb_region[visible] = color[visible]
        alpha_region[visible] = 255

    return rgb, alpha


def studio_background(image_size: int, mask: Image.Image) -> Image.Image:
    y, x = np.mgrid[0:image_size, 0:image_size]
    radial = np.sqrt(((x - image_size * 0.48) / image_size) ** 2 + ((y - image_size * 0.40) / image_size) ** 2)
    brightness = np.clip(250.0 - 29.0 * radial - 10.0 * (y / image_size), 211.0, 250.0)
    background = np.stack((brightness, brightness + 1.5, brightness + 3.5), axis=2)
    background = Image.fromarray(np.clip(background, 0, 255).astype(np.uint8), mode="RGB")

    bounds = mask.getbbox()
    if bounds:
        left, top, right, bottom = bounds
        shadow_layer = Image.new("RGBA", (image_size, image_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(shadow_layer)
        width = max(right - left, 12)
        shadow_y = min(int(bottom + image_size * 0.035), image_size - 8)
        draw.ellipse(
            (
                left + width * 0.08,
                shadow_y - image_size * 0.025,
                right - width * 0.08,
                shadow_y + image_size * 0.025,
            ),
            fill=(35, 45, 58, 82),
        )
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(image_size * 0.022))
        background = Image.alpha_composite(background.convert("RGBA"), shadow_layer).convert("RGB")
    return background


def render_mesh(vertices: np.ndarray, faces: np.ndarray, image_size: int) -> Image.Image:
    rgb, alpha = rasterize(
        vertices,
        faces,
        image_size,
        base_color=np.array([91.0, 154.0, 222.0], dtype=np.float64),
    )
    foreground = Image.fromarray(np.dstack((rgb, alpha)), mode="RGBA")
    mask = Image.fromarray(alpha, mode="L")
    background = studio_background(image_size, mask).convert("RGBA")

    # A soft one-pixel silhouette keeps pale edges readable against the studio background.
    outline_mask = mask.filter(ImageFilter.MaxFilter(5))
    outline = Image.new("RGBA", (image_size, image_size), (35, 57, 78, 0))
    outline.putalpha(outline_mask.point(lambda value: int(value * 0.22)))
    return Image.alpha_composite(Image.alpha_composite(background, outline), foreground).convert("RGB")


def fit_text(draw: ImageDraw.ImageDraw, text: str, width: int, font: ImageFont.ImageFont) -> str:
    if draw.textbbox((0, 0), text, font=font)[2] <= width:
        return text
    suffix = "..."
    shortened = text
    while shortened and draw.textbbox((0, 0), shortened + suffix, font=font)[2] > width:
        shortened = shortened[:-1]
    return shortened + suffix


def make_contact_sheet(
    rendered: list[tuple[str, Path]], output_path: Path, columns: int
) -> None:
    thumb_size = 280
    caption_height = 54
    gap = 14
    rows = math.ceil(len(rendered) / columns)
    sheet_width = gap + columns * (thumb_size + gap)
    sheet_height = gap + rows * (thumb_size + caption_height + gap)
    sheet = Image.new("RGB", (sheet_width, sheet_height), (238, 241, 245))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)

    for index, (name, path) in enumerate(rendered):
        row, column = divmod(index, columns)
        x = gap + column * (thumb_size + gap)
        y = gap + row * (thumb_size + caption_height + gap)
        with Image.open(path) as image:
            thumb = image.convert("RGB").resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x, y))
        label = fit_text(draw, name, thumb_size - 12, font)
        draw.text((x + 6, y + thumb_size + 10), label, fill=(30, 39, 52), font=font)
        draw.text(
            (x + 6, y + thumb_size + 30),
            f"{index + 1:02d} / {len(rendered):02d}",
            fill=(95, 106, 121),
            font=font,
        )
    sheet.save(output_path, quality=95)


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_dir.parent / f"{input_dir.name}_screenshots"
    )
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    if args.size < 128:
        raise ValueError("--size must be at least 128 pixels")
    if args.columns < 1:
        raise ValueError("--columns must be positive")

    obj_paths = sorted(input_dir.glob("*.obj"), key=lambda path: path.name.lower())
    if not obj_paths:
        raise FileNotFoundError(f"No .obj files found in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    rendered: list[tuple[str, Path]] = []
    manifest_items: list[dict[str, object]] = []
    for index, obj_path in enumerate(obj_paths, start=1):
        vertices, faces = load_obj(obj_path)
        bounds_min = vertices.min(axis=0)
        bounds_max = vertices.max(axis=0)
        screenshot_path = output_dir / f"{obj_path.stem}.png"
        render_mesh(vertices, faces, args.size).save(screenshot_path, optimize=True)
        rendered.append((obj_path.stem, screenshot_path))
        manifest_items.append(
            {
                "source": str(obj_path),
                "screenshot": str(screenshot_path),
                "vertices": int(len(vertices)),
                "triangles": int(len(faces)),
                "bounds_min": bounds_min.tolist(),
                "bounds_max": bounds_max.tolist(),
                "dimensions": (bounds_max - bounds_min).tolist(),
            }
        )
        print(f"[{index:02d}/{len(obj_paths):02d}] {obj_path.name} -> {screenshot_path.name}", flush=True)

    contact_sheet_path = output_dir / "contact_sheet.png"
    make_contact_sheet(rendered, contact_sheet_path, args.columns)
    manifest_path = output_dir / "manifest.json"
    manifest = {
        "input_directory": str(input_dir),
        "output_directory": str(output_dir),
        "object_count": len(manifest_items),
        "image_size": [args.size, args.size],
        "objects": manifest_items,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Contact sheet: {contact_sheet_path}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
