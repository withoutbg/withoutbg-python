"""Routed open-weights pipeline (sidecar schema 3, pipeline ``routed``).

Matches the withoutBG reference host (``withoutbg-inference`` ``RoutedPipeline``):
a shared ConvNeXt backbone at 448² yields router logits and features. Fine
strands, soft detail and transparency go to the withoutBG matting graph (Depth
Anything V2 small depth + ConvNeXt-fused matting, reusing those features); hard
opaque objects, flat scenes and vehicles go to BiRefNet at 1024². Only the
selected branch runs; its alpha is bilinearly upsampled to native resolution.
Bundles with a ``stroke_edit`` graph (10.12.4+) also apply Smart brush
strokes to a matte (:meth:`RoutedPipeline.edit_alpha`, ``edit.py``).

Every graph input is a square stretch of the whole working image, float32 RGB
in [0, 1], NCHW; normalization lives inside the graphs. Graphs are resolved and
SHA256-checked lazily, so the BiRefNet graph is fetched only when needed.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
from PIL import Image

from .cuda import CUDA_PROVIDER, defuse_for_cuda

SCHEMA_VERSION = 3
PIPELINE_NAME = "routed"
GRAPHS = ("router", "coarse", "birefnet")
OPTIONAL_GRAPHS = ("stroke_edit",)

SessionFactory = Callable[..., Any]


def _is_bundle_relative(filename: str) -> bool:
    """True for a plain relative path on every OS (no root, drive or ``..``)."""
    for path in (PurePosixPath(filename), PureWindowsPath(filename)):
        if path.anchor or ".." in path.parts or not path.name:
            return False
    return True


def validate_sidecar(sidecar: dict[str, Any]) -> None:
    """Reject anything but a well-formed open-weights ``routed`` bundle."""
    if sidecar.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported open-weights bundle schema")
    pipeline = sidecar.get("pipeline")
    if pipeline == "routed_edge_refine" or "refiner" in sidecar:
        raise ValueError(
            "Edge-refine bundles are withoutBG Enterprise and not supported by this SDK"
        )
    if pipeline != PIPELINE_NAME:
        raise ValueError(f"Unsupported open-weights pipeline: {pipeline!r}")
    for name in GRAPHS + tuple(g for g in OPTIONAL_GRAPHS if g in sidecar):
        spec = sidecar[name]
        if not _is_bundle_relative(spec["file"]):
            raise ValueError("Bundle model paths must be relative to the bundle")
        digest = spec["sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Bundle models require SHA256 checksums")
    router = sidecar["router"]
    if not set(router["birefnet_categories"]) <= set(router["categories"]):
        raise ValueError("BiRefNet categories must be router categories")
    if "stroke_edit" in sidecar and not sidecar["coarse"].get("edit_depth_name"):
        raise ValueError(
            "A stroke_edit bundle needs the coarse graph's edit_depth output"
        )


def fit_max_size(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    """Downscale to fit ``max_width × max_height``, keeping the aspect ratio."""
    w, h = image.size
    ar = w / h
    resize = False
    if w > max_width:
        w, h, resize = max_width, int(max_width / ar), True
    if h > max_height:
        h, w, resize = max_height, int(max_height * ar), True
    return image.resize((w, h)) if resize else image


def _bilinear_axis(src: int, dst: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source indices and weights of torch bilinear (``align_corners=False``)."""
    pos = np.maximum((np.arange(dst) + 0.5) * (src / dst) - 0.5, 0.0)
    i0 = pos.astype(np.int64)
    i1 = np.minimum(i0 + 1, src - 1)
    return i0, i1, (pos - i0).astype(np.float32)


def resize_bilinear(x: np.ndarray, height: int, width: int) -> np.ndarray:
    """``(C, H, W)`` float32 → ``(C, height, width)`` like ``F.interpolate``."""
    _, h, w = x.shape
    if (h, w) == (height, width):
        return x
    r0, r1, rl = _bilinear_axis(h, height)
    c0, c1, cl = _bilinear_axis(w, width)
    rows = x[:, r0] * (1.0 - rl)[:, None] + x[:, r1] * rl[:, None]
    out: np.ndarray = rows[:, :, c0] * (1.0 - cl) + rows[:, :, c1] * cl
    return out


def resize_bicubic_antialias(rgb: np.ndarray, size: int) -> np.ndarray:
    """``(H, W, 3)`` → ``(3, size, size)``; PIL "F" bicubic = torch antialias."""
    return np.stack(
        [
            np.asarray(
                Image.fromarray(np.ascontiguousarray(rgb[..., c], np.float32)).resize(
                    (size, size), Image.Resampling.BICUBIC
                )
            )
            for c in range(3)
        ]
    )


def graph_inputs(
    rgb: np.ndarray,
    graph_spec: dict[str, Any],
    cached: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Graph feeds from native ``(H, W, 3)`` float32 RGB in ``[0, 1]``.

    Feeds already in *cached* (same name, same resize spec) are reused.
    """
    feeds = {}
    for name, spec in graph_spec["inputs"].items():
        if cached is not None and name in cached:
            feeds[name] = cached[name]
            continue
        size = int(spec["size"])
        if spec["interpolation"] == "bicubic" and spec["antialias"]:
            x = resize_bicubic_antialias(rgb, size)
        elif spec["interpolation"] == "bilinear" and not spec["antialias"]:
            chw = rgb.transpose(2, 0, 1)
            # Each output pixel samples a 2x2 block. Keep the contiguous
            # copy when neighboring blocks overlap.
            if min(rgb.shape[:2]) < 2 * size:
                chw = np.ascontiguousarray(chw)
            x = resize_bilinear(chw, size, size)
        else:
            raise ValueError(f"Unsupported resize for {name}: {spec}")
        feeds[name] = np.ascontiguousarray(x[None], dtype=np.float32)
    return feeds


class RoutedPipeline:
    """Router → withoutBG matting or BiRefNet, alpha upsampled to native size."""

    def __init__(
        self,
        sidecar: dict[str, Any],
        resolve_file: Callable[[str], Path],
        providers: list[str] | None = None,
        session_factory: SessionFactory | None = None,
    ) -> None:
        validate_sidecar(sidecar)
        self.sidecar = sidecar
        self.resolve_file = resolve_file
        self.providers = providers or ["CPUExecutionProvider"]
        if session_factory is None:
            import onnxruntime as ort  # type: ignore

            session_factory = ort.InferenceSession
        self.session_factory = session_factory
        self.sessions: dict[str, Any] = {}
        router = sidecar["router"]
        self.categories: list[str] = list(router["categories"])
        self.birefnet_categories = set(router["birefnet_categories"])
        max_w, max_h = sidecar["max_inference_size"]
        self.max_size = (int(max_w), int(max_h))
        self.lock = threading.RLock()

    def _session(self, name: str) -> Any:
        with self.lock:
            if name not in self.sessions:
                spec = self.sidecar[name]
                path = Path(self.resolve_file(spec["file"]))
                digest = hashlib.sha256()
                with path.open("rb") as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != spec["sha256"]:
                    raise ValueError(f"Bundle checksum mismatch: {name}")
                graph: Any = str(path)
                if self.providers[0] == CUDA_PROVIDER:
                    graph = defuse_for_cuda(path) or graph
                session = self.session_factory(graph, providers=self.providers)
                if session.get_providers()[0] != self.providers[0]:
                    raise RuntimeError(f"Requested provider unavailable for {name}")
                self.sessions[name] = session
            return self.sessions[name]

    def preload(self) -> None:
        """Resolve, verify and load every graph so both branches are ready."""
        for name in GRAPHS + tuple(g for g in OPTIONAL_GRAPHS if g in self.sidecar):
            self._session(name)

    @property
    def supports_edit(self) -> bool:
        """True when the bundle ships the Smart brush stroke-edit graph."""
        return "stroke_edit" in self.sidecar

    def _route(
        self, rgb: np.ndarray
    ) -> tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]:
        spec = self.sidecar["router"]
        feeds = graph_inputs(rgb, spec)
        logits, *feats = self._session("router").run(
            [spec["logits_name"], *spec["feature_names"]], feeds
        )
        if logits.shape != (1, len(self.categories)) or not np.isfinite(logits).all():
            raise ValueError("Router output must be finite [1, n_categories] logits")
        category = self.categories[int(np.argmax(logits[0]))]
        return category, feeds, dict(zip(spec["feature_names"], feats, strict=False))

    def _coarse(
        self,
        rgb: np.ndarray,
        feeds: dict[str, np.ndarray],
        feats: dict[str, np.ndarray],
        with_depth: bool = False,
    ) -> Any:
        """Coarse alpha ``(1, 448, 448)``; with *with_depth* also ``edit_depth``."""
        spec = self.sidecar["coarse"]
        # The backbone already resized rgb_matting identically; reuse it.
        coarse_feeds = graph_inputs(rgb, spec, cached=feeds)
        coarse_feeds.update(feats)
        names = [spec["output_name"]] + (
            [spec["edit_depth_name"]] if with_depth else []
        )
        outs = self._session("coarse").run(names, coarse_feeds)
        return (outs[0][0], outs[1]) if with_depth else outs[0][0]

    def _run_editor(self, x: np.ndarray) -> np.ndarray:
        spec = self.sidecar["stroke_edit"]
        out: np.ndarray = self._session("stroke_edit").run(
            [spec["output_name"]], {spec["input_name"]: x}
        )[0]
        return out

    def _birefnet(self, rgb: np.ndarray) -> np.ndarray:
        spec = self.sidecar["birefnet"]
        out: np.ndarray = self._session("birefnet").run(
            [spec["output_name"]], graph_inputs(rgb, spec)
        )[0][0]
        return out

    def estimate_alpha(self, image: Image.Image) -> tuple[Image.Image, dict[str, str]]:
        """``L`` alpha matte at *image*'s size plus ``{"category", "pipeline"}``."""
        orig_size = image.size
        work = fit_max_size(image.convert("RGB"), *self.max_size)
        rgb = np.asarray(work, dtype=np.float32) / 255.0
        h, w = rgb.shape[:2]
        with self.lock:
            category, feeds, feats = self._route(rgb)
            pipeline = "birefnet" if category in self.birefnet_categories else "matting"
            if pipeline == "birefnet":
                coarse = self._birefnet(rgb)
            else:
                coarse = self._coarse(rgb, feeds, feats)
        if coarse.ndim != 3 or coarse.shape[0] != 1 or not np.isfinite(coarse).all():
            raise ValueError(f"{pipeline} output must be finite [1, H, W] alpha")
        alpha = np.clip(resize_bilinear(coarse, h, w), 0.0, 1.0)[0]
        matte = Image.fromarray(np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8))
        if matte.size != orig_size:
            matte = matte.resize(orig_size, Image.Resampling.BILINEAR)
        return matte, {"category": category, "pipeline": pipeline}

    def edit_alpha(
        self,
        image: Image.Image,
        strokes: np.ndarray,
        matte: np.ndarray | None = None,
    ) -> tuple[Image.Image, dict[str, str]]:
        """Apply Smart brush *strokes* (``{0, 0.5, 1}`` at *image*'s size).

        *matte* is the previous matte (float32 ``(H, W)`` in ``[0, 1]``); without
        it the image is matted first. Returns ``(L matte, route)``.
        """
        from .edit import clamp_matte, edit_alpha, net_clamp, resize_nearest

        if not self.supports_edit:
            raise ValueError(
                "This bundle has no stroke-edit graph (Smart brush needs 10.12.4+)"
            )
        orig_size = image.size
        if strokes.shape != (orig_size[1], orig_size[0]):
            raise ValueError(
                f"strokes {strokes.shape} do not match image {orig_size[::-1]}"
            )
        if matte is not None and matte.shape != strokes.shape:
            raise ValueError(
                f"matte {matte.shape} does not match image {orig_size[::-1]}"
            )
        work = fit_max_size(image.convert("RGB"), *self.max_size)
        rgb = np.asarray(work, dtype=np.float32) / 255.0
        h, w = rgb.shape[:2]
        work_strokes = resize_nearest(strokes, h, w)
        with self.lock:
            category, feeds, feats = self._route(rgb)
            coarse, depth = self._coarse(rgb, feeds, feats, with_depth=True)
            if matte is None:
                if category in self.birefnet_categories:
                    coarse = self._birefnet(rgb)
                work_matte = np.clip(resize_bilinear(coarse, h, w), 0.0, 1.0)[0]
            elif matte.shape != (h, w):
                work_matte = resize_bilinear(matte[None].astype(np.float32), h, w)[0]
            else:
                work_matte = matte.astype(np.float32)
            alpha = edit_alpha(
                rgb,
                work_matte,
                work_strokes,
                depth,
                self.sidecar["stroke_edit"],
                self._run_editor,
                resize_bilinear,
            )
        out = Image.fromarray(
            np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8), "L"
        )
        if out.size != orig_size:
            out = clamp_matte(
                out.resize(orig_size, Image.Resampling.BILINEAR), net_clamp(strokes)
            )
        return out, {"category": category, "pipeline": "edit"}
