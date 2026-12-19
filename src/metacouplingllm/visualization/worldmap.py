"""
World map rendering for metacoupling framework analysis.

Generates choropleth maps where countries are color-coded by their coupling
type (intracoupling, pericoupling, telecoupling) relative to a focal country.

Uses **geopandas** and **matplotlib** (optional dependencies).  Install
with ``pip install metacouplingllm[viz]``.
"""

from __future__ import annotations

import functools
import os
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from metacouplingllm.knowledge.countries import (
    ISO_ALPHA3_NAMES,
    get_country_name,
    read_names_as_regions,
    reading_names_as_regions,
    resolve_country_code,
)
from metacouplingllm.knowledge.pericoupling import (
    PairCouplingType,
    get_pericoupled_neighbors,
    lookup_pericoupling,
)
from metacouplingllm.knowledge.places import place_readings

if TYPE_CHECKING:
    import geopandas as gpd
    import matplotlib.figure
    import matplotlib.pyplot as plt

    from metacouplingllm.llm.parser import ParsedAnalysis


# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------


def _check_dependencies() -> None:
    """Raise :exc:`ImportError` with install instructions if deps are missing."""
    missing: list[str] = []
    try:
        import geopandas  # noqa: F401
    except ImportError:
        missing.append("geopandas")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        missing.append("matplotlib")
    if missing:
        raise ImportError(
            f"Visualization requires {', '.join(missing)}. "
            f"Install with:  pip install metacouplingllm[viz]"
        )


# ---------------------------------------------------------------------------
# Color scheme
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CouplingColors:
    """Color scheme for metacoupling world maps.

    Override any field to customise the palette.
    """

    intracoupling: str = "#D4E79E"  # light yellow-green (focal country)
    pericoupling: str = "#4CAF50"   # bright green (adjacent)
    telecoupling: str = "#ADD8E6"   # light blue (distant)
    na: str = "#D3D3D3"            # light grey (unknown / not in DB)
    spillover: str = "#D9C7EA"     # light lavender (spillover systems)
    ocean: str = "#DCEEFB"          # light water blue (oceans + Caspian)
    lake: str = "#4A90D9"          # medium-dark blue (lakes overlay)
    border: str = "#888888"         # country border lines
    disputed: str = "#BFBFBF"      # darker grey for disputed territories
    disputed_outline: str = "#4D4D4D"  # darker outline so disputes stay visible
    disputed_hatch: str = "///"    # matplotlib hatch pattern


DEFAULT_COLORS = CouplingColors()


# ---------------------------------------------------------------------------
# World Bank boundary data management
# ---------------------------------------------------------------------------

_WORLD_BANK_ADM0_ENV_VAR = "METACOUPLING_ADM0_SHAPEFILE"
_WORLD_BANK_ADM0_DOWNLOAD_ENV_VAR = "METACOUPLING_ADM0_DOWNLOAD_URL"
_WORLD_BANK_NDLSA_ENV_VAR = "METACOUPLING_NDLSA_SHAPEFILE"
_WORLD_BANK_NDLSA_DOWNLOAD_ENV_VAR = "METACOUPLING_NDLSA_DOWNLOAD_URL"
_WORLD_BANK_ADM0_FILENAMES = (
    "World Bank Official Boundaries - Admin 0_all_layers.gpkg",
    "World Bank Official Boundaries - Admin 0.gpkg",
    "World.Bank.Official.Boundaries.-.Admin.0_all_layers.gpkg",
    "World.Bank.Official.Boundaries.-.Admin.0.gpkg",
)
_WORLD_BANK_NDLSA_FILENAMES = (
    "World Bank Official Boundaries - NDLSA.gpkg",
    "World.Bank.Official.Boundaries.-.NDLSA.gpkg",
)
_WORLD_BANK_ADM0_SHAPEFILE_NAME = "WB_countries_Admin0_10m.shp"
_WORLD_BANK_BOUNDARIES_RELEASE_BASE_URL = (
    "https://github.com/Hanshan-XY/wb-boundaries-data/releases/download/"
    "v2026-05-14"
)
_WORLD_BANK_ADM0_RELEASE_URL = (
    f"{_WORLD_BANK_BOUNDARIES_RELEASE_BASE_URL}/"
    "World.Bank.Official.Boundaries.-.Admin.0_all_layers.gpkg"
)
_WORLD_BANK_ADM0_FALLBACK_DOWNLOAD_URL = (
    "https://datacatalogfiles.worldbank.org/ddh-published/0038272/"
    "DR0046659/wb_countries_admin0_10m.zip"
)
_WORLD_BANK_NDLSA_RELEASE_URL = (
    f"{_WORLD_BANK_BOUNDARIES_RELEASE_BASE_URL}/"
    "World.Bank.Official.Boundaries.-.NDLSA.gpkg"
)
_WORLD_BANK_ADM0_DOWNLOAD_FILENAME = (
    "World.Bank.Official.Boundaries.-.Admin.0_all_layers.gpkg"
)
_WORLD_BANK_ADM0_FALLBACK_DOWNLOAD_FILENAME = "wb_countries_admin0_10m.zip"
_WORLD_BANK_NDLSA_DOWNLOAD_FILENAME = (
    "World.Bank.Official.Boundaries.-.NDLSA.gpkg"
)
_WORLD_BANK_NDLSA_STATUS = "Non-determined legal status area"

def _get_shapefile_cache_dir() -> Path:
    """Return the directory for caching map boundary files.

    Respects the ``METACOUPLING_CACHE_DIR`` environment variable.
    Falls back to ``~/.cache/metacoupling``.
    """
    env = os.environ.get("METACOUPLING_CACHE_DIR")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "metacoupling"


def _get_adm0_cache_dir() -> Path:
    """Return the cache directory for World Bank ADM0 downloads."""
    return _get_shapefile_cache_dir() / "wb_adm0"


def _get_ndlsa_cache_dir() -> Path:
    """Return the cache directory for World Bank NDLSA downloads."""
    return _get_shapefile_cache_dir() / "wb_ndlsa"


def _iter_world_bank_ndlsa_candidates() -> list[Path]:
    """Return likely local paths for a World Bank NDLSA GeoPackage."""
    env_path = os.environ.get(_WORLD_BANK_NDLSA_ENV_VAR)
    cache_dir = _get_shapefile_cache_dir()
    ndlsa_cache_dir = _get_ndlsa_cache_dir()
    cwd = Path.cwd()
    search_roots = (
        cwd,
        cwd / "data",
        cwd / "data" / "shapefiles",
        Path.home() / "Downloads",
        cache_dir,
        cache_dir / "world_bank",
        ndlsa_cache_dir,
    )

    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path).expanduser())

    for root in search_roots:
        for filename in _WORLD_BANK_NDLSA_FILENAMES:
            candidates.append(root / filename)

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = os.path.normcase(str(candidate))
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(candidate)
    return unique


def _find_cached_world_bank_ndlsa() -> Path | None:
    """Return a cached World Bank NDLSA path if available."""
    cache_dir = _get_ndlsa_cache_dir()
    if not cache_dir.exists():
        return None

    for filename in _WORLD_BANK_NDLSA_FILENAMES:
        candidate = cache_dir / filename
        if candidate.exists():
            return candidate

    generic_gpkg = next(cache_dir.rglob("*.gpkg"), None)
    if generic_gpkg is not None:
        return generic_gpkg

    return None


def _iter_world_bank_adm0_candidates() -> list[Path]:
    """Return likely local paths for a World Bank ADM0 GeoPackage."""
    env_path = os.environ.get(_WORLD_BANK_ADM0_ENV_VAR)
    cache_dir = _get_shapefile_cache_dir()
    adm0_cache_dir = _get_adm0_cache_dir()
    cwd = Path.cwd()
    search_roots = (
        cwd,
        cwd / "data",
        cwd / "data" / "shapefiles",
        Path.home() / "Downloads",
        cache_dir,
        cache_dir / "world_bank",
        adm0_cache_dir,
    )

    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path).expanduser())

    for root in search_roots:
        for filename in _WORLD_BANK_ADM0_FILENAMES:
            candidates.append(root / filename)

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = os.path.normcase(str(candidate))
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(candidate)
    return unique


def _find_cached_world_bank_adm0() -> Path | None:
    """Return a cached World Bank ADM0 basemap path if available."""
    cache_dir = _get_adm0_cache_dir()
    if not cache_dir.exists():
        return None

    for filename in _WORLD_BANK_ADM0_FILENAMES:
        candidate = cache_dir / filename
        if candidate.exists():
            return candidate

    shp_candidate = next(
        cache_dir.rglob(_WORLD_BANK_ADM0_SHAPEFILE_NAME),
        None,
    )
    if shp_candidate is not None:
        return shp_candidate

    generic_shp = next(cache_dir.rglob("*.shp"), None)
    if generic_shp is not None:
        return generic_shp

    generic_gpkg = next(cache_dir.rglob("*.gpkg"), None)
    if generic_gpkg is not None:
        return generic_gpkg

    return None


def _download_world_bank_ndlsa() -> Path | None:
    """Download and cache the default World Bank NDLSA GeoPackage."""
    cached = _find_cached_world_bank_ndlsa()
    if cached is not None:
        return cached

    cache_dir = _get_ndlsa_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    download_url = os.environ.get(
        _WORLD_BANK_NDLSA_DOWNLOAD_ENV_VAR,
        _WORLD_BANK_NDLSA_RELEASE_URL,
    )
    filename = Path(download_url).name or _WORLD_BANK_NDLSA_DOWNLOAD_FILENAME
    target_path = cache_dir / filename

    try:
        if not target_path.exists():
            urllib.request.urlretrieve(download_url, target_path)
        return target_path
    except Exception:
        return None


def _download_world_bank_adm0_basemap() -> Path | None:
    """Download and cache the default World Bank ADM0 basemap.

    The current first-run download target is the GitHub-hosted
    ``Admin 0_all_layers`` GeoPackage mirror. If that fails, this falls back
    to the official World Bank ``wb_countries_admin0_10m.zip`` resource.
    If all download attempts fail, ``None`` is returned so the caller can
    fall back gracefully.
    """
    cached = _find_cached_world_bank_adm0()
    if cached is not None:
        return cached

    cache_dir = _get_adm0_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    override_url = os.environ.get(_WORLD_BANK_ADM0_DOWNLOAD_ENV_VAR)
    sources: list[tuple[str, str]] = []
    if override_url:
        filename = Path(override_url).name or _WORLD_BANK_ADM0_DOWNLOAD_FILENAME
        sources.append((override_url, filename))
    else:
        sources.extend([
            (_WORLD_BANK_ADM0_RELEASE_URL, _WORLD_BANK_ADM0_DOWNLOAD_FILENAME),
            (
                _WORLD_BANK_ADM0_FALLBACK_DOWNLOAD_URL,
                _WORLD_BANK_ADM0_FALLBACK_DOWNLOAD_FILENAME,
            ),
        ])

    for download_url, filename in sources:
        target_path = cache_dir / filename
        try:
            if not target_path.exists():
                urllib.request.urlretrieve(download_url, target_path)

            if download_url.lower().endswith(".zip"):
                with zipfile.ZipFile(target_path, "r") as zf:
                    zf.extractall(cache_dir)

            cached = _find_cached_world_bank_adm0()
            if cached is not None:
                return cached
        except Exception:
            continue

    return None


def _resolve_world_basemap_path(
    *,
    custom_shapefile: str | Path | None = None,
    adm0_shapefile: str | Path | None = None,
) -> Path | None:
    """Resolve the preferred country-level basemap path.

    Resolution order:

    1. ``custom_shapefile`` for fully custom user-provided boundaries.
    2. ``adm0_shapefile`` for an explicit World Bank ADM0 file.
    3. A locally available World Bank ADM0 GeoPackage discovered in common
       directories such as ``Downloads`` or the metacoupling cache.
    4. ``None`` when no World Bank ADM0 file is available locally.
    """
    if custom_shapefile is not None:
        return Path(custom_shapefile).expanduser()

    if adm0_shapefile is not None:
        return Path(adm0_shapefile).expanduser()

    for candidate in _iter_world_bank_adm0_candidates():
        if candidate.exists():
            return candidate

    cached = _find_cached_world_bank_adm0()
    if cached is not None:
        return cached

    return None


def _extract_world_bank_disputed_rows(
    world: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame | None:
    """Extract disputed / indeterminate rows from a World Bank layer."""
    if "WB_STATUS" not in world.columns:
        return None

    disputed = world[
        world["WB_STATUS"] == _WORLD_BANK_NDLSA_STATUS
    ].copy()
    if len(disputed) == 0:
        return None
    return disputed


def _load_world_bank_ndlsa_geodataframe() -> gpd.GeoDataFrame | None:
    """Load World Bank NDLSA polygons from a local or downloaded GeoPackage."""
    import geopandas as _gpd

    source_path = None
    for candidate in _iter_world_bank_ndlsa_candidates():
        if candidate.exists():
            source_path = candidate
            break

    if source_path is None:
        source_path = _find_cached_world_bank_ndlsa()

    if source_path is None:
        source_path = _download_world_bank_ndlsa()

    if source_path is None or not source_path.exists():
        return None

    try:
        ndlsa = _gpd.read_file(str(source_path))
    except Exception:
        return None

    if "iso_code" not in ndlsa.columns:
        if "ISO_A3" in ndlsa.columns:
            ndlsa["iso_code"] = ndlsa["ISO_A3"]
        elif "ISO_A3_EH" in ndlsa.columns:
            ndlsa["iso_code"] = ndlsa["ISO_A3_EH"]

    # PR #50: the package and the WB geometry now share current ISO-3
    # codes, so no legacy remap is applied.

    return ndlsa


def _get_world_geodataframe(
    custom_shapefile: str | Path | None = None,
    adm0_shapefile: str | Path | None = None,
) -> gpd.GeoDataFrame:
    """Load a world-countries GeoDataFrame.

    By default, this function prefers a locally available World Bank ADM0
    file (for example ``Admin 0_all_layers.gpkg`` in ``Downloads`` or the
    metacoupling cache). If none is found, it tries to auto-download the
    hosted ``Admin 0_all_layers`` mirror, then the official World Bank
    ``wb_countries_admin0_10m.zip`` basemap into the cache. If
    *custom_shapefile* or *adm0_shapefile* is provided, that file is loaded
    instead.

    Parameters
    ----------
    custom_shapefile:
        Path to a user-provided shapefile (``.shp``), GeoJSON, or
        GeoPackage.  The file must have a column named ``ISO_A3`` or
        ``iso_code`` with ISO alpha-3 country codes.
    adm0_shapefile:
        Path to a World Bank ADM0 GeoPackage to use for country maps.
        Ignored when *custom_shapefile* is provided.

    Returns
    -------
    geopandas.GeoDataFrame
        World countries with a normalised ``iso_code`` column that matches
        this package's ISO alpha-3 conventions.
    """
    import geopandas as _gpd

    source_path = _resolve_world_basemap_path(
        custom_shapefile=custom_shapefile,
        adm0_shapefile=adm0_shapefile,
    )

    if source_path is None and custom_shapefile is None and adm0_shapefile is None:
        source_path = _download_world_bank_adm0_basemap()

    if source_path is None or not source_path.exists():
        raise FileNotFoundError(
            "Country-level maps require World Bank ADM0 boundary data. "
            "metacoupling looks for a local 'Admin 0_all_layers.gpkg' and "
            "then tries the hosted GitHub mirror and official World Bank "
            "Admin 0 10m download."
        )

    world = _gpd.read_file(str(source_path))
    if "iso_code" not in world.columns:
        if "ISO_A3" in world.columns:
            world["iso_code"] = world["ISO_A3"]
        elif "ISO_A3_EH" in world.columns:
            world["iso_code"] = world["ISO_A3_EH"]
        else:
            raise ValueError(
                "Custom shapefile must contain an 'ISO_A3' or "
                "'iso_code' column with ISO alpha-3 country codes."
            )
    # PR #50: package + WB geometry share current ISO-3; no remap needed.
    return world


def _get_disputed_territories_overlay(
    target_crs: object | None = None,
    base_world: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame | None:
    """Return disputed-area polygons for map overlays.

    The overlay is sourced only from World Bank data:

    1. ``base_world`` rows marked with ``WB_STATUS = Non-determined legal
       status area`` when available.
    2. A local or downloaded World Bank ``NDLSA.gpkg`` file.
    3. A local or downloaded World Bank ``Admin 0_all_layers.gpkg`` file
       when it contains NDLSA rows.
    """
    disputed = None

    if base_world is not None:
        disputed = _extract_world_bank_disputed_rows(base_world)

    if disputed is None:
        disputed = _load_world_bank_ndlsa_geodataframe()

    if disputed is None:
        try:
            adm0_world = _get_world_geodataframe()
        except Exception:
            adm0_world = None
        if adm0_world is not None:
            disputed = _extract_world_bank_disputed_rows(adm0_world)

    if disputed is None or len(disputed) == 0:
        return None

    if target_crs is not None and disputed.crs is not None:
        try:
            if disputed.crs != target_crs:
                disputed = disputed.to_crs(target_crs)
        except Exception:
            pass

    return disputed


def _plot_disputed_overlay(
    ax,
    disputed_gdf: gpd.GeoDataFrame | None,
    colors: CouplingColors,
    *,
    zorder: float,
) -> None:
    """Draw disputed polygons with a visible hatch/outline overlay."""
    if disputed_gdf is None or len(disputed_gdf) == 0:
        return

    disputed_gdf.plot(
        ax=ax,
        color=colors.disputed,
        edgecolor="none",
        alpha=0.22,
        zorder=zorder,
    )
    disputed_gdf.plot(
        ax=ax,
        facecolor="none",
        edgecolor=colors.disputed_outline,
        hatch=colors.disputed_hatch * 2,
        linewidth=0.7,
        zorder=zorder + 0.05,
    )


# ---------------------------------------------------------------------------
# Country classification
# ---------------------------------------------------------------------------


def _classify_countries(
    focal_code: str,
    pericoupled_codes: set[str],
    shapefile_codes: set[str],
    db_codes: set[str],
    mentioned_codes: set[str] | None = None,
) -> dict[str, str]:
    """Classify every country in the shapefile by coupling type.

    Parameters
    ----------
    focal_code:
        ISO code of the focal (intracoupling) country.
    pericoupled_codes:
        Codes of countries pericoupled with the focal country.
    shapefile_codes:
        All ISO codes present in the shapefile.
    db_codes:
        All ISO codes known to this package (from ``ISO_ALPHA3_NAMES``).
    mentioned_codes:
        When provided, only countries in this set (or that are pericoupled
        with the focal country) will be classified as telecoupling.
        Countries not in this set are classified as ``"na"`` (grey).
        When ``None``, all DB countries are coloured (legacy behaviour).

    Returns
    -------
    ``{iso_code: "intracoupling"|"pericoupling"|"telecoupling"|"na"}``
    """
    classification: dict[str, str] = {}
    for code in shapefile_codes:
        if code == focal_code:
            classification[code] = "intracoupling"
        elif code in pericoupled_codes:
            classification[code] = "pericoupling"
        elif mentioned_codes is not None:
            # Analysis-driven mode: only color countries mentioned in analysis
            if code in mentioned_codes:
                classification[code] = "telecoupling"
            else:
                classification[code] = "na"
        elif code in db_codes:
            classification[code] = "telecoupling"
        else:
            classification[code] = "na"
    return classification


# ---------------------------------------------------------------------------
# Map rendering
# ---------------------------------------------------------------------------


_FLOW_ARROW_COLORS: dict[str, str] = {
    "matter": "#E53935",       # red
    "material": "#E53935",     # alias
    "capital": "#1E88E5",      # blue
    "financial": "#1E88E5",    # alias
    "information": "#FDD835",  # yellow
    "energy": "#FB8C00",       # orange
    "people": "#8E24AA",       # purple
    "organisms": "#43A047",    # green
}

_FLOW_ARROW_DEFAULT_COLOR = "#555555"


def _get_country_centroid(
    world: gpd.GeoDataFrame, iso_code: str,
) -> tuple[float, float] | None:
    """Return the (x, y) centroid for a country by ISO code.

    Some countries (e.g., GBR) have multiple rows in the shapefile —
    one for the mainland and one for overseas territories (e.g., British
    Sovereign Base Areas on Cyprus). Naively using the first row's
    representative point would place the centroid on Cyprus instead of
    Great Britain. We avoid this by merging all matching geometries
    with ``unary_union`` and then using the representative point of the
    **largest polygon** in the result.
    """
    rows = world.loc[world["iso_code"] == iso_code]
    if rows.empty:
        return None
    # union_all() is the non-deprecated replacement for unary_union
    # (geopandas >= 1.0). Fall back to unary_union for older versions.
    if hasattr(rows.geometry, "union_all"):
        combined = rows.geometry.union_all()
    else:
        combined = rows.geometry.unary_union
    if combined.geom_type == "MultiPolygon":
        # Pick the largest polygon — this is the mainland, not overseas
        # territories or exclaves.
        largest = max(combined.geoms, key=lambda p: p.area)
        pt = largest.representative_point()
    else:
        pt = combined.representative_point()
    return (pt.x, pt.y)


def _get_supranational_centroid(
    world: gpd.GeoDataFrame, iso_codes: list[str],
) -> tuple[float, float] | None:
    """Return the (x, y) centroid for a supranational region.

    The supranational region is defined as the geometric union of all
    member-country polygons in ``iso_codes``.  We use the same
    "representative point of the largest sub-polygon" strategy as
    ``_get_country_centroid`` so the label lands on the visually
    dominant landmass rather than on a small island exclave.
    """
    rows = world.loc[world["iso_code"].isin(iso_codes)]
    if rows.empty:
        return None
    if hasattr(rows.geometry, "union_all"):
        combined = rows.geometry.union_all()
    else:
        combined = rows.geometry.unary_union
    if combined.geom_type == "MultiPolygon":
        largest = max(combined.geoms, key=lambda p: p.area)
        pt = largest.representative_point()
    else:
        pt = combined.representative_point()
    return (pt.x, pt.y)


def _separated_bloc_anchor(
    world: gpd.GeoDataFrame,
    members: list[str],
    anchor: tuple[float, float],
    avoid: list[tuple[float, float]],
    min_sep: float,
) -> tuple[float, float]:
    """Move a bloc's arrow anchor away from another partner's anchor.

    When *anchor* lies within *min_sep* of a point in *avoid* (the anchor
    of a country that is not a member, such as Switzerland inside the EU),
    the anchor moves to the member country whose anchor is nearest the
    centre of the bloc's main landmass among those at least *min_sep* from
    every point in *avoid*.  Otherwise *anchor* is returned unchanged.
    """
    def far_enough(xy):
        return all((xy[0] - a[0]) ** 2 + (xy[1] - a[1]) ** 2 >= min_sep ** 2 for a in avoid)

    if far_enough(anchor):
        return anchor
    rows = world.loc[world["iso_code"].isin(members)]
    if rows.empty:
        return anchor
    combined = rows.geometry.union_all() if hasattr(rows.geometry, "union_all") else rows.geometry.unary_union
    main = max(combined.geoms, key=lambda g: g.area) if combined.geom_type == "MultiPolygon" else combined
    centre = (main.centroid.x, main.centroid.y)
    candidates = []
    for code in sorted(set(members)):
        xy = _get_country_centroid(world, code)
        if xy is not None and far_enough(xy):
            candidates.append(((xy[0] - centre[0]) ** 2 + (xy[1] - centre[1]) ** 2, code, xy))
    return min(candidates)[2] if candidates else anchor


def _resolve_flow_endpoints(
    flow: dict[str, str],
    world: gpd.GeoDataFrame,
) -> tuple[
    tuple[float, float] | None,
    tuple[float, float] | None,
    bool,
]:
    """Resolve source and target centroids from a flow's direction string.

    Returns ``(source_xy, target_xy, is_bidirectional)``.

    A flow may carry a ``target_supranational_members`` or a
    ``source_supranational_members`` field (set by
    ``MetacouplingAssistant`` when the LLM referenced a supranational
    like the EU without listing specific member countries).  When
    present, that endpoint is the union centroid of the listed member
    ISO codes rather than a single country centroid.
    """
    direction = flow.get("direction", "")
    if not direction:
        return None, None, False

    is_bidir = "bidirectional" in direction.lower() or "↔" in direction

    # Extract country names from the direction string
    # Patterns: "Brazil → China", "Bidirectional (Brazil ↔ China)"
    # Remove "Bidirectional" wrapper
    cleaned = re.sub(r"[Bb]idirectional\s*\(?", "", direction)
    cleaned = cleaned.rstrip(")")

    # Split on arrows
    parts = re.split(r"\s*(?:→|->|=>|↔|<->|<=>)\s*", cleaned)
    parts = [p.strip() for p in parts if p.strip()]

    if len(parts) < 2:
        return None, None, is_bidir

    src_name = parts[0]
    tgt_name = parts[1]

    # Handle multi-target: "Brazil → China (and other importers)"
    tgt_name = re.sub(r"\s*\(.*\)", "", tgt_name).strip()

    # Supranational source: the same anchor a supranational target gets
    # below.  The member list comes from the map data, so the bloc's name
    # in the direction string is never resolved as a country.
    src_members = flow.get("source_supranational_members")
    if src_members:
        src_xy = _get_supranational_centroid(world, list(src_members))
    else:
        src_code = resolve_country_code(src_name)
        if not src_code:
            return None, None, is_bidir
        src_xy = _get_country_centroid(world, src_code)
    if src_xy is None:
        return None, None, is_bidir

    # Supranational target: use union centroid of member countries.
    sup_members = flow.get("target_supranational_members")
    if sup_members:
        tgt_xy = _get_supranational_centroid(world, list(sup_members))
        return src_xy, tgt_xy, is_bidir

    # Regular country target: existing path.
    tgt_code = resolve_country_code(tgt_name)
    if not tgt_code:
        return None, None, is_bidir
    tgt_xy = _get_country_centroid(world, tgt_code)
    return src_xy, tgt_xy, is_bidir


def _draw_supranational_highlight(
    ax: object,
    world: gpd.GeoDataFrame,
    flows: list[dict[str, str]],
    classification: dict[str, str],
    colors: CouplingColors,
) -> set[str]:
    """Outline supranational regions referenced by any flow.

    Each flow that carries a ``target_supranational_members`` or
    ``source_supranational_members`` field names a bloc.  Each bloc's
    member polygons are dissolved into one shape (via ``union_all``) so
    internal borders inside the bloc disappear and the union reads as
    one logical region rather than 27 individual telecoupling targets.

    Each bloc's fill color is decided from the focal country's
    adjacency to that bloc, derived from ``classification``:

    - ``pericoupling`` (bright green) when at least one of its members
      is classified ``"pericoupling"`` — i.e. is among the map's
      countries and shares a border with the focal country (e.g.,
      Russia/Norway/Switzerland → EU).
    - ``telecoupling`` (light blue) otherwise — the bloc is distant
      from the focal country (e.g., Brazil/China/Mexico → EU).

    The dissolved fill is fully opaque so it covers whatever per-country
    coloring the base layer assigned to individual members; the user
    sees one unified bloc with one outline.

    Returns the set of member ISO codes that were highlighted, so the
    caller can adjust legend / per-country fills if needed.
    """
    members_to_highlight: set[str] = set()
    sup_names: set[str] = set()
    blocs: list[frozenset[str]] = []
    for flow in flows:
        for side in ("target", "source"):
            members = flow.get(f"{side}_supranational_members")
            if members:
                members_to_highlight.update(members)
                if frozenset(members) not in blocs:
                    blocs.append(frozenset(members))
            name = flow.get(f"{side}_supranational")
            if isinstance(name, str) and name:
                sup_names.add(name)

    if not members_to_highlight:
        return set()

    rows = world.loc[world["iso_code"].isin(members_to_highlight)]
    if rows.empty:
        return set()

    # Decide each bloc's role by intersecting its members with the focal
    # country's pericoupled neighbors (already encoded in
    # ``classification``).  A single shared border with any member is
    # enough to color that whole bloc as pericoupling — this matches the
    # metacoupling-framework convention that the union is treated as a
    # single entity.
    pericoupled_codes = {
        iso for iso, role in classification.items()
        if role == "pericoupling"
    }

    # Dissolve each bloc's member geometries into one shape so internal
    # borders between member states vanish (e.g., the France/Germany
    # line inside the EU bloc).  ``union_all()`` is the modern
    # shapely-backed geopandas operation (replaces the deprecated
    # ``unary_union`` attribute); gpd's ``dissolve()`` would also work
    # but requires a groupby key and returns a GeoDataFrame.
    import geopandas as _gpd
    for bloc in blocs:
        bloc_rows = rows.loc[rows["iso_code"].isin(bloc)]
        if bloc_rows.empty:
            continue
        fill_color = (
            colors.pericoupling if pericoupled_codes & bloc
            else colors.telecoupling
        )
        dissolved_geom = bloc_rows.geometry.union_all()
        dissolved = _gpd.GeoSeries([dissolved_geom], crs=bloc_rows.crs)

        # Drawn above the base coupling fill (zorder=2.5) but below
        # disputed-territory hatching (zorder=3) and flow arrows
        # (zorder=4 in matplotlib's default for FancyArrowPatch).  Full
        # alpha so the bloc fill covers whatever per-country color the
        # base layer assigned to individual members.
        dissolved.plot(
            ax=ax,
            facecolor=fill_color,
            edgecolor=colors.border,
            linewidth=1.2,
            alpha=1.0,
            zorder=2.5,
        )
    return members_to_highlight


def _draw_flow_arrows(
    ax: object,
    world: gpd.GeoDataFrame,
    flows: list[dict[str, str]],
) -> list:
    """Draw curved flow arrows on the map axes.

    Returns legend handles for flow categories.
    """
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyArrowPatch

    drawn_categories: dict[str, str] = {}  # category → color

    # Group flows by (source, target) pair so overlapping arrows between
    # the same country pair are spread apart with increasing curvature.
    pair_counts: dict[tuple, int] = {}

    # A bloc's anchor that falls next to a non-member partner's anchor
    # (the EU's next to Switzerland's) moves to a member country, so the
    # two partners' arrows end apart.
    resolved = [(flow, *_resolve_flow_endpoints(flow, world)) for flow in flows]
    country_ends = set()
    for flow, src_xy, tgt_xy, _ in resolved:
        if src_xy is not None and not flow.get("source_supranational_members"):
            country_ends.add(src_xy)
        if tgt_xy is not None and not flow.get("target_supranational_members"):
            country_ends.add(tgt_xy)
    xmin, _, xmax, _ = world.total_bounds
    min_sep = 0.025 * (xmax - xmin)
    moved: dict[tuple, tuple[float, float]] = {}

    def _bloc_end(members, xy):
        key = (frozenset(members), xy)
        if key not in moved:
            moved[key] = _separated_bloc_anchor(
                world, list(members), xy, sorted(country_ends), min_sep,
            )
        return moved[key]

    for flow, src_xy, tgt_xy, is_bidir in resolved:
        if src_xy is None or tgt_xy is None:
            continue
        if flow.get("source_supranational_members"):
            src_xy = _bloc_end(flow["source_supranational_members"], src_xy)
        if flow.get("target_supranational_members"):
            tgt_xy = _bloc_end(flow["target_supranational_members"], tgt_xy)

        category = flow.get("category", "").lower()
        color = _FLOW_ARROW_COLORS.get(category, _FLOW_ARROW_DEFAULT_COLOR)

        # Track for legend
        cat_label = category.title() if category else "Flow"
        if cat_label not in drawn_categories:
            drawn_categories[cat_label] = color

        # Compute offset for arrows between the same country pair.
        # Use a canonical key (sorted endpoints) so A→B and B→A share
        # the same offset sequence but curve on opposite sides.
        pair_key = (
            min(src_xy, tgt_xy),
            max(src_xy, tgt_xy),
        )
        slot = pair_counts.get(pair_key, 0)
        pair_counts[pair_key] = slot + 1

        # Alternate positive/negative curvature so forward and reverse
        # arrows separate visually.  Base radius 0.15, each additional
        # arrow in the same pair adds 0.10 curvature.
        base_rad = 0.15 + slot * 0.10
        # Reverse arrows (tgt_xy < src_xy canonically) get negative rad
        # to curve on the opposite side.
        if src_xy > tgt_xy:
            base_rad = -base_rad

        # Draw curved arrow
        arrow = FancyArrowPatch(
            posA=src_xy,
            posB=tgt_xy,
            arrowstyle="->" if not is_bidir else "<->",
            connectionstyle=f"arc3,rad={base_rad}",
            color=color,
            linewidth=2.0,
            mutation_scale=15,
            zorder=5,
            alpha=0.8,
        )
        ax.add_patch(arrow)

    # Build flow legend handles
    handles = []
    for cat_label, color in drawn_categories.items():
        handles.append(
            mpatches.FancyArrowPatch(
                (0, 0), (1, 0),
                arrowstyle="->",
                color=color,
                linewidth=2,
            )
            if False  # placeholder — use Line2D instead for legend
            else mpatches.Patch(facecolor=color, edgecolor=color, label=f"{cat_label} Flow")
        )
    return handles


def _render_map(
    world: gpd.GeoDataFrame,
    classification: dict[str, str],
    colors: CouplingColors,
    title: str,
    figsize: tuple[float, float],
    flows: list[dict[str, str]] | None = None,
) -> matplotlib.figure.Figure:
    """Render the classified world map.

    Parameters
    ----------
    world:
        World GeoDataFrame with ``iso_code`` column.
    classification:
        Mapping of ISO codes to coupling type.
    colors:
        Color scheme.
    title:
        Map title.
    figsize:
        Figure size.
    flows:
        Optional list of parsed flow dicts.  When provided, curved arrows
        are drawn on the map showing the direction of each flow.

    Returns a :class:`matplotlib.figure.Figure`.
    """
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as _plt

    fig, ax = _plt.subplots(1, 1, figsize=figsize)

    # Assign coupling type and colour to each geometry
    world = world.copy()
    world["coupling"] = (
        world["iso_code"].map(classification).fillna("na")
    )

    color_map = {
        "intracoupling": colors.intracoupling,
        "pericoupling": colors.pericoupling,
        "telecoupling": colors.telecoupling,
        "spillover": colors.spillover,
        "na": colors.na,
    }
    world["_color"] = world["coupling"].map(color_map)

    # Plot all countries
    world.plot(
        ax=ax,
        color=world["_color"],
        edgecolor=colors.border,
        linewidth=0.5,
    )

    # Overlay disputed territories with hatching using the raw disputed
    # polygons so they remain visible even when the main world layer has
    # been dissolved or merged.
    disputed_gdf = _get_disputed_territories_overlay(world.crs, world)
    _plot_disputed_overlay(ax, disputed_gdf, colors, zorder=3)

    # Highlight supranational regions referenced by any flow before
    # the arrow layer goes on top.  No-op when no flows reference a
    # supranational entity.  ``classification`` and ``colors`` are
    # passed so the highlight can pick pericoupling vs telecoupling
    # fill based on whether any bloc member shares a border with the
    # focal country.
    if flows:
        _draw_supranational_highlight(
            ax, world, flows, classification, colors,
        )

    # Draw flow arrows if flows are provided
    flow_handles: list = []
    if flows:
        flow_handles = _draw_flow_arrows(ax, world, flows)

    # Legend — coupling categories (spillover systems only when the map has any)
    legend_items = [
        mpatches.Patch(
            facecolor=colors.intracoupling,
            edgecolor="black",
            label="Focal system",
        ),
        mpatches.Patch(
            facecolor=colors.pericoupling,
            edgecolor="black",
            label="Pericoupled systems",
        ),
        mpatches.Patch(
            facecolor=colors.telecoupling,
            edgecolor="black",
            label="Telecoupled systems",
        ),
    ]
    if "spillover" in set(classification.values()):
        legend_items.append(
            mpatches.Patch(
                facecolor=colors.spillover,
                edgecolor="black",
                label="Spillover systems",
            )
        )
    legend_items += [
        mpatches.Patch(
            facecolor=colors.na,
            edgecolor="black",
            label="Not in the analysis",
        ),
        mpatches.Patch(
            facecolor=colors.disputed,
            edgecolor=colors.disputed_outline,
            hatch=colors.disputed_hatch * 2,
            label="Disputed / Indeterminate",
        ),
    ]

    # Add flow arrow legend items
    legend_items.extend(flow_handles)

    ax.legend(
        handles=legend_items,
        loc="lower left",
        fontsize=10,
        title="Categories",
        title_fontsize=11,
        frameon=True,
        fancybox=True,
    )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_axis_off()
    ax.set_facecolor(colors.ocean)
    fig.patch.set_facecolor(colors.ocean)
    fig.tight_layout()

    return fig


# ---------------------------------------------------------------------------
# Public API — Function 1: Database-only map
# ---------------------------------------------------------------------------


def plot_focal_country_map(
    focal_country: str,
    *,
    title: str | None = None,
    colors: CouplingColors | None = None,
    figsize: tuple[float, float] = (15, 8),
    custom_shapefile: str | Path | None = None,
    adm0_shapefile: str | Path | None = None,
    mentioned_countries: set[str] | None = None,
    de_facto_borders: bool = False,
    coupling_standard: str = "lenient",
    maritime_adjacency: bool = False,
) -> matplotlib.figure.Figure:
    """Generate a world map colored by coupling type relative to a focal country.

    All countries in the pericoupling database are classified:

    - **Intracoupling** (light yellow-green): the focal country itself.
    - **Pericoupling** (bright green): countries geographically adjacent to
      the focal country according to the database.
    - **Telecoupling** (light blue): countries that are in the database but
      are geographically distant from the focal country.
    - **NA** (grey): countries not in the database.

    Parameters
    ----------
    focal_country:
        Country name or ISO alpha-3 code (e.g., ``"Mexico"`` or ``"MEX"``).
    title:
        Custom map title.  Defaults to ``"Metacoupling Map: {Country Name}"``.
    colors:
        Custom :class:`CouplingColors` instance.  Defaults to the standard
        metacoupling palette.
    figsize:
        Figure size in inches ``(width, height)``.
    custom_shapefile:
        Path to a user-provided shapefile (``.shp``), GeoJSON, or
        GeoPackage to use instead of the default World Bank ADM0 data
        source. The file must contain an ``ISO_A3`` or ``iso_code``
        column. When provided, this takes precedence over
        *adm0_shapefile*.
    adm0_shapefile:
        Path to a World Bank ADM0 GeoPackage for country maps. If omitted,
        metacoupling tries to discover a local ``Admin 0_all_layers.gpkg``
        automatically, then auto-downloads the hosted
        ``Admin 0_all_layers`` mirror and official World Bank Admin 0 10m
        basemap if needed.
    mentioned_countries:
        When provided (typically from a parsed LLM analysis), only
        countries in this set are coloured as telecoupling.
        All other distant countries are grey.  The focal country is always
        included automatically.  When ``None``, the legacy behaviour is
        used (all DB countries are coloured).
    de_facto_borders, coupling_standard, maritime_adjacency:
        Forwarded to the neighbor lookup (see
        :func:`metacouplingllm.knowledge.pericoupling.get_pericoupled_neighbors`).

    Returns
    -------
    matplotlib.figure.Figure
        The rendered map.  Call ``fig.savefig("map.png")`` to save.

    Raises
    ------
    ImportError
        If geopandas or matplotlib are not installed.
    ValueError
        If *focal_country* cannot be resolved to an ISO code.

    Examples
    --------
    >>> fig = plot_focal_country_map("Mexico")
    >>> fig.savefig("mexico_metacoupling.png", dpi=150, bbox_inches="tight")

    >>> # Use a custom base map
    >>> fig = plot_focal_country_map("China", custom_shapefile="my_countries.shp")
    """
    _check_dependencies()

    # Resolve focal country
    focal_code = resolve_country_code(focal_country)
    if focal_code is None:
        raise ValueError(
            f"Could not resolve '{focal_country}' to an ISO country code."
        )

    if colors is None:
        colors = DEFAULT_COLORS

    if title is None:
        title = f"Metacoupling Map: {get_country_name(focal_code)}"

    # Get pericoupled neighbors from the database
    pericoupled = get_pericoupled_neighbors(
        focal_code,
        de_facto_borders=de_facto_borders,
        coupling_standard=coupling_standard,
        maritime_adjacency=maritime_adjacency,
    )

    # Load world shapefile
    world = _get_world_geodataframe(
        custom_shapefile=custom_shapefile,
        adm0_shapefile=adm0_shapefile,
    )

    # Classify every country
    shapefile_codes = set(world["iso_code"].dropna().unique())
    db_codes = set(ISO_ALPHA3_NAMES.keys())
    
    # If mentioned_countries is provided, always include the focal country
    if mentioned_countries is not None:
        mentioned_countries = mentioned_countries | {focal_code}
    
    classification = _classify_countries(
        focal_code, pericoupled, shapefile_codes, db_codes,
        mentioned_codes=mentioned_countries
    )

    return _render_map(world, classification, colors, title, figsize, flows=None)


# ---------------------------------------------------------------------------
# Public API — Function 2: Analysis-based map
# ---------------------------------------------------------------------------


def _extract_countries_from_analysis(
    parsed: ParsedAnalysis,
) -> dict[str, str | None]:
    """Extract country names from a parsed analysis and resolve their codes.

    Returns ``{role: iso_code_or_None}`` for focal, adjacent, sending,
    receiving, and spillover. Only returns one code per role (the first
    resolved).
    """
    result: dict[str, str | None] = {}
    role_texts: dict[str, list[str]] = {
        "focal": [],
        "adjacent": [],
        "sending": [],
        "receiving": [],
        "spillover": [],
    }
    for _, section in parsed.iter_coupling_sections():
        for entry in section.systems:
            role = entry.get("role", "").strip().lower()
            scope = entry.get("system_scope", "").strip().lower()
            map_role = "adjacent" if scope == "adjacent" else role
            if map_role not in role_texts:
                continue
            for key in ("name", "geographic_scope"):
                value = entry.get(key, "")
                if value:
                    role_texts[map_role].append(value)

    for role in ("focal", "adjacent", "sending", "receiving", "spillover"):
        # Try each text for a country match
        code: str | None = None
        for text in role_texts[role]:
            code = resolve_country_code(text, free_text=True)
            if code:
                break
            # Scan sub-chunks
            for chunk in re.split(r"[,;/()]+", text):
                chunk = chunk.strip()
                if chunk:
                    code = resolve_country_code(chunk, free_text=True)
                    if code:
                        break
            if code:
                break
        result[role] = code

    return result


def _extract_all_analysis_countries(
    parsed: ParsedAnalysis,
) -> dict[str, set[str]]:
    """Extract **all** country codes mentioned in the analysis per role.

    Unlike :func:`_extract_countries_from_analysis` (one code per role),
    this function returns *all* codes found in each role's text, as well
    as countries mentioned in the coupling classification and flows.

    Returns
    -------
    ``{role: {iso_codes}}`` where role is ``"sending"``, ``"receiving"``,
    ``"spillover"``, ``"focal"``, ``"adjacent"``, or ``"other"`` (for
    countries found outside role-specific system entries).
    """
    role_codes: dict[str, set[str]] = {
        "focal": set(),
        "adjacent": set(),
        "sending": set(),
        "receiving": set(),
        "spillover": set(),
        "other": set(),
    }

    # --- Systems: scan all text fields for country names ---
    for _, section in parsed.iter_coupling_sections():
        for entry in section.systems:
            role = entry.get("role", "").strip().lower()
            scope = entry.get("system_scope", "").strip().lower()
            map_role = "adjacent" if scope == "adjacent" else role
            if map_role not in role_codes:
                map_role = "other"
            for key, value in entry.items():
                if key in {"role", "system_scope", "system_scope_qualifier"}:
                    continue
                if isinstance(value, str) and value:
                    _scan_text_for_countries(value, role_codes[map_role])

    # --- Flows: direction strings often contain country names ---
    for flow in parsed.iter_flow_entries():
        direction = flow.get("direction", "")
        if direction:
            _scan_text_for_countries(direction, role_codes["other"])
        desc = flow.get("description", "")
        if desc:
            _scan_text_for_countries(desc, role_codes["other"])

    # --- Coupling classification ---
    if parsed.coupling_classification:
        _scan_text_for_countries(
            parsed.coupling_classification, role_codes["other"],
        )

    # --- Cross-coupling interactions / research gaps / grouped content ---
    for item in parsed.cross_coupling_interactions:
        if item:
            _scan_text_for_countries(item, role_codes["other"])
    for gap in parsed.research_gaps:
        if gap:
            _scan_text_for_countries(gap, role_codes["other"])
    for kind in ("causes", "effects"):
        for _section_name, _category, item in parsed.iter_category_items(kind):
            if item:
                _scan_text_for_countries(item, role_codes["other"])

    return role_codes


def _collect_analysis_map_country_codes(
    all_role_codes: dict[str, set[str]],
    focal_code: str,
) -> set[str]:
    """Collect all country codes that should be colored on an analysis map.

    Countries mentioned in sending, receiving, spillover, or other structured
    analysis sections are all retained so the figure matches the narrative more
    closely. The focal country is always included.
    """
    mentioned_codes: set[str] = {focal_code}
    for role in ("focal", "adjacent", "sending", "receiving", "spillover", "other"):
        mentioned_codes.update(all_role_codes.get(role, set()))
    return mentioned_codes


def _scan_text_for_countries(text: str, codes: set[str]) -> None:
    """Scan a text string for country names and add resolved codes to *codes*."""
    # Try the full text first
    code = resolve_country_code(text, free_text=True)
    if code:
        codes.add(code)

    # Split on common delimiters including arrows
    for chunk in re.split(r"[,;/()\[\]]+|→|->|=>|↔|<->|<=>", text):
        chunk = chunk.strip()
        if not chunk or len(chunk) < 3:
            continue
        code = resolve_country_code(chunk, free_text=True)
        if code:
            codes.add(code)

    # Also try individual multi-word segments that might be country names
    # e.g., "Argentina, USA, and other major..." → "Argentina", "USA"
    for chunk in re.split(r"\s+and\s+|\s+or\s+", text):
        chunk = chunk.strip().rstrip(".,;:")
        if chunk:
            code = resolve_country_code(chunk, free_text=True)
            if code:
                codes.add(code)


def _reading_the_analysis_names(func):
    """Run *func*, which draws a map from a parsed analysis, reading a
    country's name that a region elsewhere also has ("Georgia", the US
    state) as the analysis reads it, unless a
    :func:`~metacouplingllm.knowledge.countries.read_names_as_regions` block
    is in force, as it is for ``MetacouplingAssistant``'s automatic map."""

    @functools.wraps(func)
    def wrapper(parsed_analysis, *args, **kwargs):
        if reading_names_as_regions():
            return func(parsed_analysis, *args, **kwargs)
        text = getattr(parsed_analysis, "raw_text", "") or ""
        with read_names_as_regions(place_readings(text)):
            return func(parsed_analysis, *args, **kwargs)

    return wrapper


@_reading_the_analysis_names
def plot_analysis_map(
    parsed_analysis: ParsedAnalysis,
    *,
    focal_role: str = "sending",
    title: str | None = None,
    colors: CouplingColors | None = None,
    figsize: tuple[float, float] = (15, 8),
    custom_shapefile: str | Path | None = None,
    adm0_shapefile: str | Path | None = None,
    extra_mentioned_countries: set[str] | None = None,
    mentioned_countries_override: set[str] | None = None,
    focal_code_override: str | None = None,
    flows: list[dict[str, str]] | None = None,
    de_facto_borders: bool = False,
    coupling_standard: str = "lenient",
    maritime_adjacency: bool = False,
    spillover_countries: set[str] | None = None,
) -> matplotlib.figure.Figure:
    """Generate a world map from a parsed LLM analysis result.

    Extracts countries from the systems identified by the LLM, then colors
    the map based on their relationship to the focal country (determined
    by *focal_role*).  A country's name that a region elsewhere also has
    ("Georgia", the US state) is read as the analysis reads it (see
    :func:`~metacouplingllm.knowledge.places.place_readings`), or as the
    research description and answer read it when ``MetacouplingAssistant``
    draws the map.

    Parameters
    ----------
    parsed_analysis:
        A :class:`~metacouplingllm.llm.parser.ParsedAnalysis` object, typically
        obtained from ``AnalysisResult.parsed``.
    focal_role:
        Which system role to treat as the focal country for coloring.
        Defaults to ``"sending"``.
    title:
        Custom map title.  Defaults to
        ``"Metacoupling Analysis Map: {Country Name}"``.
    colors:
        Custom :class:`CouplingColors` instance.
    figsize:
        Figure size in inches.
    custom_shapefile:
        Path to a user-provided shapefile (``.shp``), GeoJSON, or
        GeoPackage to use instead of the default World Bank ADM0 data
        source. The file must contain an ``ISO_A3`` or ``iso_code``
        column. When provided, this takes precedence over
        *adm0_shapefile*.
    adm0_shapefile:
        Path to a World Bank ADM0 GeoPackage for country maps. If omitted,
        metacoupling tries to discover a local ``Admin 0_all_layers.gpkg``
        automatically, then auto-downloads the hosted
        ``Admin 0_all_layers`` mirror and official World Bank Admin 0 10m
        basemap if needed.
    extra_mentioned_countries:
        Optional validated country codes to color in addition to those
        extracted from the parsed analysis.
    mentioned_countries_override, focal_code_override:
        ISO alpha-3 codes, used as given, that replace the countries
        found in *parsed_analysis*.  They work only together: when
        *focal_code_override* is set and *mentioned_countries_override*
        is not ``None``, the analysis is not scanned for countries, the
        focal country is *focal_code_override*, and only the countries
        in *mentioned_countries_override* are colored besides it (with
        an empty set, only the focal country is); *focal_role* and
        *extra_mentioned_countries* are then ignored.  The automatic
        map (``auto_map=True``, MANUAL §10) passes both.
    flows:
        Optional pre-resolved flow list for arrow rendering. When omitted,
        raw ``parsed_analysis.flows`` are used.
    de_facto_borders, coupling_standard, maritime_adjacency:
        Forwarded to the pair lookup that colors each country (see
        :func:`metacouplingllm.knowledge.pericoupling.lookup_pericoupling`).
    spillover_countries:
        ISO alpha-3 codes of spillover systems, colored in their own
        category ("Spillover systems") unless the country is the focal
        country or one of the countries colored as a partner.  The
        automatic map passes the map-data extraction's spillover countries.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ImportError
        If geopandas or matplotlib are not installed.
    ValueError
        If no countries can be extracted from the analysis.

    Examples
    --------
    >>> result = advisor.analyze("Avocado trade between Mexico, US, Canada")
    >>> fig = plot_analysis_map(result.parsed)
    >>> fig.savefig("avocado_map.png", dpi=150, bbox_inches="tight")
    """
    _check_dependencies()

    if colors is None:
        colors = DEFAULT_COLORS

    # ------------------------------------------------------------------
    # When structured overrides are provided (from second LLM call),
    # skip the regex-based country extraction entirely.
    # ------------------------------------------------------------------
    if focal_code_override and mentioned_countries_override is not None:
        focal_code = focal_code_override
        mentioned_codes = set(mentioned_countries_override)
        if title is None:
            title = (
                f"Metacoupling Analysis Map: "
                f"{get_country_name(focal_code) or focal_code}"
            )
    else:
        # Legacy path: regex extraction from analysis text
        all_role_codes = _extract_all_analysis_countries(parsed_analysis)

        focal_codes = all_role_codes.get(focal_role, set())
        if not focal_codes and focal_role == "sending":
            focal_codes = all_role_codes.get("focal", set())
        focal_code: str | None = None

        if focal_codes:
            focal_code = sorted(focal_codes)[0]
        else:
            single = _extract_countries_from_analysis(parsed_analysis)
            focal_code = single.get(focal_role)
            if focal_code is None and focal_role == "sending":
                focal_code = single.get("focal")

        if focal_code is None:
            for flow in parsed_analysis.iter_flow_entries():
                direction = flow.get("direction", "")
                if not direction:
                    continue
                parts = re.split(r"→|->|=>|↔|<->|<=>", direction)
                if parts:
                    src = re.sub(r"\([^)]*\)", "", parts[0]).strip()
                    code = resolve_country_code(src)
                    if code:
                        focal_code = code
                        break

        if focal_code is None:
            other_codes = all_role_codes.get("other", set())
            if other_codes:
                focal_code = sorted(other_codes)[0]

        if focal_code is None:
            raise ValueError(
                f"Could not resolve a country from the '{focal_role}' "
                f"system. Try a different focal_role or use "
                f"plot_focal_country_map() with an explicit country name."
            )

        if title is None:
            title = (
                f"Metacoupling Analysis Map: "
                f"{get_country_name(focal_code)}"
            )

        mentioned_codes = _collect_analysis_map_country_codes(
            all_role_codes,
            focal_code,
        )
        if extra_mentioned_countries:
            mentioned_codes.update(extra_mentioned_countries)

    # Load world shapefile
    world = _get_world_geodataframe(
        custom_shapefile=custom_shapefile,
        adm0_shapefile=adm0_shapefile,
    )
    shapefile_codes = set(world["iso_code"].dropna().unique())

    # Classify ONLY mentioned countries; everything else is "na"
    classification: dict[str, str] = {}
    for code in shapefile_codes:
        if code == focal_code:
            classification[code] = "intracoupling"
        elif code in mentioned_codes:
            # Determine relationship with focal country from DB
            result = lookup_pericoupling(
                focal_code,
                code,
                de_facto_borders=de_facto_borders,
                coupling_standard=coupling_standard,
                maritime_adjacency=maritime_adjacency,
            )
            if result.pair_type == PairCouplingType.PERICOUPLED:
                classification[code] = "pericoupling"
            else:
                classification[code] = "telecoupling"
        elif spillover_countries and code in spillover_countries:
            classification[code] = "spillover"
        else:
            classification[code] = "na"

    # Extract flows from the parsed analysis for arrow rendering
    if flows is None:
        parsed_flows = list(parsed_analysis.iter_flow_entries())
        flows = parsed_flows if parsed_flows else None

    return _render_map(world, classification, colors, title, figsize, flows=flows)
