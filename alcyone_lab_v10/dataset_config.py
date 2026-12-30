"""Dataset inventory, pixel-hash deduplication, and strict object-level split for Alcyone v10.

Locked split (2026-12-01):
  - TRAIN:   NGC7023 (821f BB dust), M33 (279f BB galaxy), M16 (248f LP nebula+dust)
  - HOLDOUT: M45 (160f BB reflection+bright stars),
             NGC7293 (247f LP: benchmark20 pinned as A vs 227f disjoint B)
             [M42 has only 20 pixel-unique frames in archive_lab -> 20f stress eval only, not (A,B)]
  - NOISE BANK: Comet 10P (277f IRCUT S30 Pro 4K — outer sky/star crops only,
                excluding the comet head ROI, for 1.2s-4s synthetic wisp injection)

Hard invariant: for every pair (A, B) generated from any object,
    set(A_frames) & set(B_frames) == set()
    AND set(A_pixel_sha256) & set(B_pixel_sha256) == set()
and zero frame path, basename, pixel hash, or object_id is shared between TRAIN and HOLDOUT.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Sequence

from astropy.io import fits

FITS_EXTENSIONS = (".fit", ".fits", ".fts")


@dataclass(frozen=True)
class ObjectSource:
    object_id: str
    split: str  # "train" | "holdout" | "noise_bank" | "stress_eval"
    filter_band: str  # "IRCUT" | "LP"
    sensor: str
    shape_hw: tuple[int, int]
    exposure_s: float
    source_dirs: tuple[Path, ...]
    pinned_eval_dir: Path | None = None
    notes: str = ""


@dataclass(frozen=True)
class PairSpec:
    pair_id: str
    object_id: str
    split: str
    filter_band: str
    a_frames: tuple[str, ...]
    b_frames: tuple[str, ...]
    a_hashes: tuple[str, ...] = field(default_factory=tuple)
    b_hashes: tuple[str, ...] = field(default_factory=tuple)
    eval_hdr_only: bool = False
    notes: str = ""

    def assert_disjoint(self) -> None:
        a_set = {Path(p).name for p in self.a_frames}
        b_set = {Path(p).name for p in self.b_frames}
        overlap = a_set & b_set
        if overlap:
            raise ValueError(
                f"Disjointness violation in {self.pair_id}: {len(overlap)} "
                f"overlapping frame(s), e.g. {sorted(overlap)[:5]}"
            )
        a_paths = {os.path.normcase(os.path.abspath(p)) for p in self.a_frames}
        b_paths = {os.path.normcase(os.path.abspath(p)) for p in self.b_frames}
        if a_paths & b_paths:
            raise ValueError(
                f"Path overlap in {self.pair_id}: {len(a_paths & b_paths)} overlapping path(s)"
            )
        if self.a_hashes or self.b_hashes:
            if len(self.a_hashes) != len(self.a_frames) or len(self.b_hashes) != len(self.b_frames):
                raise ValueError(f"Hash length mismatch in {self.pair_id}")
            h_overlap = set(self.a_hashes) & set(self.b_hashes)
            if h_overlap:
                raise ValueError(
                    f"Pixel-content overlap in {self.pair_id}: {len(h_overlap)} duplicate pixel hash(es)"
                )


@dataclass(frozen=True)
class SplitManifest:
    version: int
    seed: int
    objects: dict[str, dict[str, Any]]
    pairs: tuple[PairSpec, ...]
    noise_bank_frames: tuple[str, ...] = field(default_factory=tuple)
    stress_eval_frames: tuple[str, ...] = field(default_factory=tuple)


DEFAULT_DATASETS_ROOT = Path("D:/tapcode/datasets")
DEFAULT_ARCHIVE_ROOT = Path("D:/tapcode/archive_lab")


def build_default_sources(
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    archive_root: Path = DEFAULT_ARCHIVE_ROOT,
) -> tuple[ObjectSource, ...]:
    """Return canonical dataset sources matching observed disk layout."""
    return (
        ObjectSource(
            object_id="NGC7023",
            split="train",
            filter_band="IRCUT",
            sensor="Seestar S50 (gain=80)",
            shape_hw=(1080, 1920),
            exposure_s=20.0,
            source_dirs=(datasets_root / "frames_ngc7023_20s",),
            notes="BB dark dust & reflection halo, 4.56h",
        ),
        ObjectSource(
            object_id="M33",
            split="train",
            filter_band="IRCUT",
            sensor="Seestar S30 Pro (gain=200)",
            shape_hw=(2160, 3840),
            exposure_s=30.0,
            source_dirs=(datasets_root / "M33_279_30s",),
            notes="BB spiral galaxy & HII regions, 2.33h",
        ),
        ObjectSource(
            object_id="M16",
            split="train",
            filter_band="LP",
            sensor="Seestar S30 Pro / imx585 (gain=200)",
            shape_hw=(2160, 3840),
            exposure_s=10.0,
            source_dirs=(
                datasets_root / "astro_masters/_stage_eagle_sharp50",
                datasets_root / "astro_masters/_diag_eagle60",
                datasets_root / "astro_masters/_diag_eagle_window",
                datasets_root / "astro_masters/_stage_eagle_sharp25",
            ),
            notes="LP emission + dark dust pillars, deduplicated across diagnostic sets",
        ),
        ObjectSource(
            object_id="M45",
            split="holdout",
            filter_band="IRCUT",
            sensor="Seestar S30 Pro (gain=200)",
            shape_hw=(2160, 3840),
            exposure_s=10.0,
            source_dirs=(
                datasets_root / "astro_masters/_stage_v3/M45",
                archive_root / "alcyone_lab/tmp/h2h/oursin",
            ),
            notes="Blind holdout BB reflection + bright stars (160 unique after pixel-hash dedup)",
        ),
        ObjectSource(
            object_id="NGC7293",
            split="holdout",
            filter_band="LP",
            sensor="Seestar S30 Pro (gain=200)",
            shape_hw=(2160, 3840),
            exposure_s=10.0,
            source_dirs=(
                datasets_root / "NGC7293_benchmark20",
                datasets_root / "frames200",
                datasets_root / "astro_masters/_diag_n7293/n2",
            ),
            pinned_eval_dir=datasets_root / "NGC7293_benchmark20",
            notes="Blind holdout LP: pinned 20f E2E benchmark vs remaining 227 disjoint frames",
        ),
        ObjectSource(
            object_id="M42",
            split="stress_eval",
            filter_band="LP",
            sensor="Seestar S30 Pro (gain=200)",
            shape_hw=(2160, 3840),
            exposure_s=10.0,
            source_dirs=(archive_root / "alcyone_lab/tmp/h2h/m42/in",),
            notes="No-GT 20f HDR stress eval only (42 other files in h2h/m42/in are pixel duplicates)",
        ),
        ObjectSource(
            object_id="Comet10P",
            split="noise_bank",
            filter_band="IRCUT",
            sensor="Seestar S30 Pro (gain=200)",
            shape_hw=(2160, 3840),
            exposure_s=10.0,
            source_dirs=(datasets_root / "astro_drive_data/comet_zip_extract",),
            notes="Outer sky/starfield crops only (exclude comet head) for 1.2-4 sigma synthetic injection",
        ),
    )


def _list_fits_recursive(folder: Path) -> list[Path]:
    """Return sorted FITS files under *folder* (files only; skips output subdirs)."""
    if not folder.exists():
        return []
    out: list[Path] = []
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in FITS_EXTENSIONS:
            out.append(p)
    return sorted(out, key=lambda x: (x.name, str(x)))


def _list_fits_direct(folder: Path) -> list[Path]:
    """Return sorted FITS files directly inside *folder* (ignore output subdirs)."""
    if not folder.exists():
        return []
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in FITS_EXTENSIONS),
        key=lambda x: x.name,
    )


def compute_pixel_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of raw FITS pixel buffer (ignores renamed/re-headered copies)."""
    arr = fits.getdata(path, memmap=False)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()[:24]


def discover_unique_frames(
    source: ObjectSource,
    *,
    dedup_pixels: bool = True,
) -> list[tuple[Path, str]]:
    """Deduplicate raw subframes by basename and raw pixel SHA-256.

    Returns sorted list of ``(Path, pixel_sha256)``.
    """
    by_name: dict[str, Path] = {}
    for src_dir in source.source_dirs:
        candidates = (
            _list_fits_recursive(src_dir)
            if source.object_id == "Comet10P"
            else _list_fits_direct(src_dir)
        )
        for p in candidates:
            by_name.setdefault(p.name, p)

    ordered = [by_name[k] for k in sorted(by_name.keys())]
    if not dedup_pixels:
        return [(p, "") for p in ordered]

    seen_pix: dict[str, Path] = {}
    unique: list[tuple[Path, str]] = []
    for p in ordered:
        pix_h = compute_pixel_sha256(p)
        if pix_h in seen_pix:
            continue
        seen_pix[pix_h] = p
        unique.append((p, pix_h))
    return unique


def _partition_blocks_disjoint(
    frames: Sequence[tuple[Path, str]],
    object_id: str,
    split: str,
    filter_band: str,
    block_b_size: int,
    a_sizes: Sequence[int],
    rng: random.Random,
) -> list[PairSpec]:
    """Create disjoint (A, B) pairs across two symmetric complementary pools."""
    n = len(frames)
    if n < block_b_size + min(a_sizes):
        raise ValueError(f"{object_id}: need >= {block_b_size + min(a_sizes)} frames, got {n}")

    half_even = [(str(frames[i][0]), frames[i][1]) for i in range(0, n, 2)]
    half_odd = [(str(frames[i][0]), frames[i][1]) for i in range(1, n, 2)]

    pairs: list[PairSpec] = []
    configs = [
        ("ev_to_od", list(half_even), list(half_odd)),
        ("od_to_ev", list(half_odd), list(half_even)),
    ]
    for tag, a_pool, b_pool in configs:
        b_target = sorted(b_pool[: min(len(b_pool), block_b_size)], key=lambda x: x[0])
        b_paths = tuple(x[0] for x in b_target)
        b_hashes = tuple(x[1] for x in b_target)
        rng_local = random.Random(rng.randint(0, 2**31 - 1))
        shuffled_a = list(a_pool)
        rng_local.shuffle(shuffled_a)
        cursor = 0
        idx = 0
        for sz in a_sizes:
            if cursor + sz <= len(shuffled_a):
                a_sub = sorted(shuffled_a[cursor : cursor + sz], key=lambda x: x[0])
                cursor += sz
                spec = PairSpec(
                    pair_id=f"{object_id}_{tag}_N{sz}_{idx:02d}",
                    object_id=object_id,
                    split=split,
                    filter_band=filter_band,
                    a_frames=tuple(x[0] for x in a_sub),
                    b_frames=b_paths,
                    a_hashes=tuple(x[1] for x in a_sub),
                    b_hashes=b_hashes,
                    notes=f"Interleaved disjoint split {tag}: |A|={len(a_sub)}, |B|={len(b_target)}",
                )
                spec.assert_disjoint()
                pairs.append(spec)
                idx += 1
        while cursor + 10 <= len(shuffled_a):
            sz = 20 if cursor + 20 <= len(shuffled_a) else 10
            a_sub = sorted(shuffled_a[cursor : cursor + sz], key=lambda x: x[0])
            cursor += sz
            spec = PairSpec(
                pair_id=f"{object_id}_{tag}_N{sz}_{idx:02d}",
                object_id=object_id,
                split=split,
                filter_band=filter_band,
                a_frames=tuple(x[0] for x in a_sub),
                b_frames=b_paths,
                a_hashes=tuple(x[1] for x in a_sub),
                b_hashes=b_hashes,
                notes=f"Additional disjoint chunk {tag}: |A|={len(a_sub)}, |B|={len(b_target)}",
            )
            spec.assert_disjoint()
            pairs.append(spec)
            idx += 1
    return pairs


def _build_ngc7023_pairs(frames: Sequence[tuple[Path, str]], rng: random.Random) -> list[PairSpec]:
    return _partition_blocks_disjoint(
        frames,
        object_id="NGC7023",
        split="train",
        filter_band="IRCUT",
        block_b_size=410,
        a_sizes=(5, 10, 20, 20, 40, 40, 20, 10, 20),
        rng=rng,
    )


def _build_holdout_pairs(
    source: ObjectSource, frames: Sequence[tuple[Path, str]],
) -> list[PairSpec]:
    """Build deterministic holdout pairs: benchmark-pinned for NGC7293."""
    if source.object_id == "NGC7293":
        assert source.pinned_eval_dir is not None
        bench_files = _list_fits_direct(source.pinned_eval_dir)
        bench_names = {p.name for p in bench_files}
        bench_pairs = sorted(
            [(str(p), compute_pixel_sha256(p)) for p in bench_files], key=lambda x: x[0]
        )
        bench_hash_set = {x[1] for x in bench_pairs}
        disjoint_rest = sorted(
            [
                (str(p), h)
                for p, h in frames
                if p.name not in bench_names and h not in bench_hash_set
            ],
            key=lambda x: x[0],
        )
        pairs = [
            PairSpec(
                pair_id="NGC7293_holdout_bench20",
                object_id="NGC7293",
                split="holdout",
                filter_band="LP",
                a_frames=tuple(x[0] for x in bench_pairs),
                b_frames=tuple(x[0] for x in disjoint_rest),
                a_hashes=tuple(x[1] for x in bench_pairs),
                b_hashes=tuple(x[1] for x in disjoint_rest),
                notes="Canonical E2E NGC7293_benchmark20 (20f) vs disjoint 227f target",
            ),
            PairSpec(
                pair_id="NGC7293_holdout_bench10",
                object_id="NGC7293",
                split="holdout",
                filter_band="LP",
                a_frames=tuple(x[0] for x in bench_pairs[:10]),
                b_frames=tuple(x[0] for x in disjoint_rest),
                a_hashes=tuple(x[1] for x in bench_pairs[:10]),
                b_hashes=tuple(x[1] for x in disjoint_rest),
                notes="High-noise 10f subset of benchmark20 vs disjoint 227f target",
            ),
        ]
    elif source.object_id == "M45":
        ordered = sorted([(str(p), h) for p, h in frames], key=lambda x: x[0])
        a20 = ordered[:20]
        b_pool = ordered[20:]
        pairs = [
            PairSpec(
                pair_id="M45_holdout_N20",
                object_id="M45",
                split="holdout",
                filter_band="IRCUT",
                a_frames=tuple(x[0] for x in a20),
                b_frames=tuple(x[0] for x in b_pool),
                a_hashes=tuple(x[1] for x in a20),
                b_hashes=tuple(x[1] for x in b_pool),
                notes="Blind holdout M45 20f reflection+bright stars vs disjoint 140f target",
            ),
            PairSpec(
                pair_id="M45_holdout_N10",
                object_id="M45",
                split="holdout",
                filter_band="IRCUT",
                a_frames=tuple(x[0] for x in a20[:10]),
                b_frames=tuple(x[0] for x in b_pool),
                a_hashes=tuple(x[1] for x in a20[:10]),
                b_hashes=tuple(x[1] for x in b_pool),
                notes="Blind holdout M45 10f vs disjoint 140f target",
            ),
        ]
    else:
        raise ValueError(f"Unexpected holdout pair object: {source.object_id}")

    for spec in pairs:
        spec.assert_disjoint()
    return pairs


def create_split_manifest(
    sources: Sequence[ObjectSource] | None = None,
    *,
    seed: int = 20261201,
) -> SplitManifest:
    """Build complete verified dataset split and pixel-hash disjoint pair schedule."""
    sources = tuple(sources) if sources is not None else build_default_sources()
    rng = random.Random(seed)
    objects_meta: dict[str, dict[str, Any]] = {}
    pairs: list[PairSpec] = []
    noise_bank_frames: list[str] = []
    stress_eval_frames: list[str] = []

    for src in sources:
        unique_frames = discover_unique_frames(src, dedup_pixels=True)
        objects_meta[src.object_id] = {
            "object_id": src.object_id,
            "split": src.split,
            "filter_band": src.filter_band,
            "sensor": src.sensor,
            "shape_hw": list(src.shape_hw),
            "exposure_s": src.exposure_s,
            "unique_frames": len(unique_frames),
            "total_hours": round(len(unique_frames) * src.exposure_s / 3600.0, 3),
            "source_dirs": [str(d) for d in src.source_dirs],
            "notes": src.notes,
        }
        if src.split == "noise_bank":
            noise_bank_frames.extend(str(p) for p, _ in unique_frames)
            continue
        if src.split == "stress_eval":
            stress_eval_frames.extend(str(p) for p, _ in unique_frames)
            continue
        if len(unique_frames) == 0:
            raise FileNotFoundError(
                f"No FITS frames found for {src.object_id} under {src.source_dirs}"
            )
        if src.split == "train":
            if src.object_id == "NGC7023":
                pairs.extend(_build_ngc7023_pairs(unique_frames, rng))
            elif src.object_id == "M33":
                pairs.extend(
                    _partition_blocks_disjoint(
                        unique_frames,
                        object_id="M33",
                        split="train",
                        filter_band="IRCUT",
                        block_b_size=139,
                        a_sizes=(5, 10, 20, 40),
                        rng=rng,
                    )
                )
            elif src.object_id == "M16":
                pairs.extend(
                    _partition_blocks_disjoint(
                        unique_frames,
                        object_id="M16",
                        split="train",
                        filter_band="LP",
                        block_b_size=124,
                        a_sizes=(5, 10, 20, 30),
                        rng=rng,
                    )
                )
            else:
                raise ValueError(f"Unsupported train object: {src.object_id}")
        elif src.split == "holdout":
            pairs.extend(_build_holdout_pairs(src, unique_frames))
        else:
            raise ValueError(f"Unknown split {src.split!r}")

    manifest = SplitManifest(
        version=2,
        seed=seed,
        objects=objects_meta,
        pairs=tuple(pairs),
        noise_bank_frames=tuple(noise_bank_frames),
        stress_eval_frames=tuple(stress_eval_frames),
    )
    verify_manifest_invariants(manifest)
    return manifest


def verify_manifest_invariants(manifest: SplitManifest) -> None:
    """Enforce zero object, basename, or pixel-hash leakage across splits and A ∩ B == ∅."""
    split_names: dict[str, set[str]] = {
        "train": set(), "holdout": set(), "noise_bank": set(), "stress_eval": set(),
    }
    split_hashes: dict[str, set[str]] = {
        "train": set(), "holdout": set(), "noise_bank": set(), "stress_eval": set(),
    }
    split_objects: dict[str, set[str]] = {
        "train": set(), "holdout": set(), "noise_bank": set(), "stress_eval": set(),
    }

    for obj_id, info in manifest.objects.items():
        sp = str(info["split"])
        split_objects.setdefault(sp, set()).add(obj_id)

    for pair in manifest.pairs:
        pair.assert_disjoint()
        obj_split = manifest.objects[pair.object_id]["split"]
        if pair.split != obj_split:
            raise ValueError(f"Split mismatch for {pair.pair_id}: {pair.split} vs {obj_split}")
        for f in (*pair.a_frames, *pair.b_frames):
            split_names[pair.split].add(Path(f).name)
        for h in (*pair.a_hashes, *pair.b_hashes):
            split_hashes[pair.split].add(h)

    for f in manifest.noise_bank_frames:
        split_names["noise_bank"].add(Path(f).name)
    for f in manifest.stress_eval_frames:
        split_names["stress_eval"].add(Path(f).name)

    splits = ("train", "holdout", "noise_bank", "stress_eval")
    for i, a_sp in enumerate(splits):
        for b_sp in splits[i + 1 :]:
            obj_leak = split_objects[a_sp] & split_objects[b_sp]
            if obj_leak:
                raise ValueError(f"Object leakage between {a_sp} and {b_sp}: {obj_leak}")
            frame_leak = split_names[a_sp] & split_names[b_sp]
            if frame_leak:
                raise ValueError(
                    f"Frame leakage between {a_sp} and {b_sp}: {len(frame_leak)} shared name(s)"
                )
            hash_leak = split_hashes[a_sp] & split_hashes[b_sp]
            if hash_leak:
                raise ValueError(
                    f"Pixel-hash leakage between {a_sp} and {b_sp}: {len(hash_leak)} duplicate(s)"
                )


def save_manifest(manifest: SplitManifest, path: Path) -> None:
    verify_manifest_invariants(manifest)
    payload = {
        "version": manifest.version,
        "seed": manifest.seed,
        "objects": manifest.objects,
        "pairs": [asdict(p) for p in manifest.pairs],
        "noise_bank_frames": list(manifest.noise_bank_frames),
        "stress_eval_frames": list(manifest.stress_eval_frames),
    }
    raw = json.dumps(payload, indent=2)
    payload["sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_manifest(path: Path) -> SplitManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs = tuple(
        PairSpec(
            pair_id=p["pair_id"],
            object_id=p["object_id"],
            split=p["split"],
            filter_band=p["filter_band"],
            a_frames=tuple(p["a_frames"]),
            b_frames=tuple(p["b_frames"]),
            a_hashes=tuple(p.get("a_hashes", ())),
            b_hashes=tuple(p.get("b_hashes", ())),
            eval_hdr_only=bool(p.get("eval_hdr_only", False)),
            notes=str(p.get("notes", "")),
        )
        for p in data["pairs"]
    )
    manifest = SplitManifest(
        version=int(data["version"]),
        seed=int(data["seed"]),
        objects=data["objects"],
        pairs=pairs,
        noise_bank_frames=tuple(data.get("noise_bank_frames", ())),
        stress_eval_frames=tuple(data.get("stress_eval_frames", ())),
    )
    verify_manifest_invariants(manifest)
    return manifest
