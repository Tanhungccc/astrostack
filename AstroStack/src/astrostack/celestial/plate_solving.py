"""Deterministic basic plate solving from stars and a local catalog.

This is intentionally a bounded local solver.  It detects bright stars,
matches scale/rotation-invariant triangle signatures against catalog stars,
uses RANSAC to reject false correspondences, and emits an Astropy TAN WCS.
It does not claim blind all-sky solving or remote catalog access.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Iterable

import numpy as np
from astropy.wcs import WCS

from astrostack.registration.star_alignment import detect_stars


@dataclass(frozen=True)
class PlateMatch:
    image_index: int
    catalog_index: int
    pixel: tuple[float, float]
    sky: tuple[float, float]
    residual_arcsec: float


@dataclass(frozen=True)
class PlateSolution:
    wcs: WCS
    matches: tuple[PlateMatch, ...]
    rms_arcsec: float
    confidence: float
    method: str = "triangle-ransac"


def _tangent(catalog: np.ndarray) -> tuple[np.ndarray, float, float]:
    ra0 = float(np.mean(catalog[:, 0]))
    dec0 = float(np.mean(catalog[:, 1]))
    cos_dec = max(np.cos(np.deg2rad(dec0)), 1e-6)
    xy = np.column_stack(
        ((catalog[:, 0] - ra0) * cos_dec, catalog[:, 1] - dec0)
    )
    return xy, ra0, dec0


def _triangles(points: np.ndarray, limit: int = 40) -> Iterable[tuple[tuple[int, int, int], np.ndarray]]:
    count = min(len(points), limit)
    for i in range(count):
        for j in range(i + 1, count):
            for k in range(j + 1, count):
                ids = (i, j, k)
                distances = np.array(
                    [
                        np.linalg.norm(points[i] - points[j]),
                        np.linalg.norm(points[i] - points[k]),
                        np.linalg.norm(points[j] - points[k]),
                    ]
                )
                if distances[0] <= 0 or np.min(distances) <= 0:
                    continue
                sides = np.sort(distances)
                yield ids, np.array([sides[1] / sides[0], sides[2] / sides[0]])


def _fit_affine(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    design = np.column_stack((source, np.ones(len(source))))
    coefficients, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    return coefficients


def _make_wcs(
    coefficients: np.ndarray,
    *,
    ra0: float,
    dec0: float,
    image_shape: tuple[int, int],
) -> WCS:
    height, width = image_shape
    center = np.array([width / 2.0, height / 2.0, 1.0])
    center_tangent = center @ coefficients
    cos_dec = max(np.cos(np.deg2rad(dec0)), 1e-6)
    header = WCS(naxis=2)
    header.wcs.crpix = [width / 2.0, height / 2.0]
    header.wcs.crval = [ra0 + center_tangent[0] / cos_dec, dec0 + center_tangent[1]]
    header.wcs.cd = np.asarray(
        [
            [coefficients[0, 0] / cos_dec, coefficients[1, 0] / cos_dec],
            [coefficients[0, 1], coefficients[1, 1]],
        ],
        dtype=float,
    )
    header.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return header


def solve_plate(
    image: np.ndarray,
    catalog: np.ndarray,
    *,
    max_stars: int = 40,
    triangle_tolerance: float = 0.04,
    residual_tolerance_arcsec: float = 12.0,
    min_matches: int = 4,
) -> PlateSolution:
    """Solve an image against ``catalog[:, (ra_deg, dec_deg, ...)]``.

    The catalog is local input; no network request is performed.  A
    ``ValueError`` is raised when a reliable solution cannot be established.
    """
    image = np.asarray(image)
    catalog = np.asarray(catalog, dtype=float)
    if image.ndim == 3:
        image = np.mean(image[..., :3], axis=-1)
    if image.ndim != 2 or catalog.ndim != 2 or catalog.shape[1] < 2:
        raise ValueError("solve_plate expects a 2D image and an (N, >=2) catalog.")
    if len(catalog) < 3:
        raise ValueError("At least three catalog stars are required.")

    detected = detect_stars(image, threshold_factor=3.0, max_stars=max_stars)
    if len(detected) < 3:
        raise ValueError("Fewer than three image stars were detected.")
    pixels = np.array([(star.x, star.y) for star in detected[:max_stars]], dtype=float)
    sky, ra0, dec0 = _tangent(catalog[:, :2])
    catalog_limit = min(len(catalog), max_stars)
    candidates: list[tuple[float, np.ndarray, tuple[int, int, int], tuple[int, int, int]]] = []
    image_triangles = list(_triangles(pixels, max_stars))
    catalog_triangles = list(_triangles(sky[:catalog_limit], max_stars))
    for image_ids, image_signature in image_triangles:
        for catalog_ids, catalog_signature in catalog_triangles:
            error = float(np.max(np.abs(image_signature - catalog_signature) / catalog_signature))
            if error <= triangle_tolerance:
                candidates.append((error, image_signature, image_ids, catalog_ids))
    candidates.sort(key=lambda item: item[0])

    best: tuple[int, float, np.ndarray, np.ndarray] | None = None
    for _, _, image_ids, catalog_ids in candidates[:200]:
        for ordered_catalog in permutations(catalog_ids):
            source = pixels[list(image_ids)]
            target = sky[list(ordered_catalog)]
            coefficients = _fit_affine(source, target)
            predicted = np.column_stack((pixels, np.ones(len(pixels)))) @ coefficients
            distances = np.linalg.norm(predicted[:, None, :] - sky[None, :catalog_limit, :], axis=2)
            nearest = np.argmin(distances, axis=1)
            residuals = distances[np.arange(len(pixels)), nearest]
            threshold = residual_tolerance_arcsec / 3600.0
            inliers = residuals <= threshold
            count = int(np.count_nonzero(inliers))
            if count < min_matches:
                continue
            refined = _fit_affine(pixels[inliers], sky[nearest[inliers]])
            refined_predicted = np.column_stack((pixels[inliers], np.ones(count))) @ refined
            refined_residuals = np.linalg.norm(
                refined_predicted - sky[nearest[inliers]], axis=1
            )
            rms = float(np.sqrt(np.mean(refined_residuals**2)) * 3600.0)
            score = (count, -rms)
            if best is None or score > (best[0], -best[1]):
                best = (count, rms, refined, nearest)
    if best is None:
        raise ValueError("No reliable triangle/RANSAC plate solution was found.")

    count, rms, coefficients, nearest = best
    predicted = np.column_stack((pixels, np.ones(len(pixels)))) @ coefficients
    residuals = np.linalg.norm(predicted - sky[nearest], axis=1) * 3600.0
    matches = tuple(
        PlateMatch(
            image_index=i,
            catalog_index=int(nearest[i]),
            pixel=(float(pixels[i, 0]), float(pixels[i, 1])),
            sky=(float(catalog[nearest[i], 0]), float(catalog[nearest[i], 1])),
            residual_arcsec=float(residuals[i]),
        )
        for i in range(len(pixels))
        if residuals[i] <= residual_tolerance_arcsec
    )
    wcs = _make_wcs(coefficients, ra0=ra0, dec0=dec0, image_shape=image.shape)
    confidence = min(1.0, count / max(len(pixels), 1)) * np.exp(-rms / 10.0)
    return PlateSolution(
        wcs=wcs,
        matches=matches,
        rms_arcsec=rms,
        confidence=float(confidence),
    )


__all__ = ["PlateMatch", "PlateSolution", "solve_plate"]
