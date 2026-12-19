"""Tests for visualization/worldmap.py — metacoupling world map generation."""

from __future__ import annotations

import pytest

# Check if geopandas + matplotlib are available
_viz_available = True
try:
    import geopandas  # noqa: F401
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend — avoids tkinter errors
    import matplotlib.pyplot as plt
except ImportError:
    _viz_available = False

skip_no_viz = pytest.mark.skipif(
    not _viz_available,
    reason="geopandas/matplotlib not installed",
)


from ._helpers import make_parsed_analysis


# ---------------------------------------------------------------------------
# Tests that do NOT require geopandas/matplotlib
# ---------------------------------------------------------------------------


class TestGetPericoupledNeighbors:
    """Test the new get_pericoupled_neighbors() in pericoupling.py."""

    def test_mexico_neighbors_include_usa_and_gtm(self):
        from metacouplingllm.knowledge.pericoupling import get_pericoupled_neighbors

        neighbors = get_pericoupled_neighbors("MEX")
        assert "USA" in neighbors
        assert "GTM" in neighbors
        assert "BLZ" in neighbors  # Belize borders Mexico

    def test_china_has_many_neighbors(self):
        from metacouplingllm.knowledge.pericoupling import get_pericoupled_neighbors

        neighbors = get_pericoupled_neighbors("CHN")
        assert "RUS" in neighbors
        assert "IND" in neighbors
        assert len(neighbors) >= 10  # China borders many countries

    def test_by_name(self):
        from metacouplingllm.knowledge.pericoupling import get_pericoupled_neighbors

        neighbors = get_pericoupled_neighbors("Mexico")
        assert "USA" in neighbors

    def test_unknown_returns_empty(self):
        from metacouplingllm.knowledge.pericoupling import get_pericoupled_neighbors

        assert get_pericoupled_neighbors("Atlantis") == set()

    def test_returns_set_of_strings(self):
        from metacouplingllm.knowledge.pericoupling import get_pericoupled_neighbors

        neighbors = get_pericoupled_neighbors("USA")
        assert isinstance(neighbors, set)
        for code in neighbors:
            assert isinstance(code, str)
            assert len(code) == 3


class TestClassifyCountries:
    """Test the _classify_countries logic (no geopandas needed)."""

    def test_focal_is_intracoupling(self):
        from metacouplingllm.visualization.worldmap import _classify_countries

        result = _classify_countries(
            "MEX",
            {"USA", "GTM"},
            {"MEX", "USA", "GTM", "BRA", "XYZ"},
            {"MEX", "USA", "GTM", "BRA"},
        )
        assert result["MEX"] == "intracoupling"

    def test_pericoupled_is_pericoupling(self):
        from metacouplingllm.visualization.worldmap import _classify_countries

        result = _classify_countries(
            "MEX",
            {"USA", "GTM"},
            {"MEX", "USA", "GTM", "BRA"},
            {"MEX", "USA", "GTM", "BRA"},
        )
        assert result["USA"] == "pericoupling"
        assert result["GTM"] == "pericoupling"

    def test_distant_is_telecoupling(self):
        from metacouplingllm.visualization.worldmap import _classify_countries

        result = _classify_countries(
            "MEX",
            {"USA", "GTM"},
            {"MEX", "USA", "GTM", "BRA"},
            {"MEX", "USA", "GTM", "BRA"},
        )
        assert result["BRA"] == "telecoupling"

    def test_unknown_is_na(self):
        from metacouplingllm.visualization.worldmap import _classify_countries

        result = _classify_countries(
            "MEX",
            {"USA"},
            {"MEX", "USA", "XYZ"},
            {"MEX", "USA"},
        )
        assert result["XYZ"] == "na"


class TestCouplingColors:
    """Test the CouplingColors dataclass."""

    def test_default_colors(self):
        from metacouplingllm.visualization.worldmap import DEFAULT_COLORS

        assert DEFAULT_COLORS.intracoupling.startswith("#")
        assert DEFAULT_COLORS.pericoupling.startswith("#")
        assert DEFAULT_COLORS.telecoupling.startswith("#")
        assert DEFAULT_COLORS.na.startswith("#")
        assert DEFAULT_COLORS.ocean == "#DCEEFB"
        assert DEFAULT_COLORS.lake == "#4A90D9"
        assert DEFAULT_COLORS.disputed == "#BFBFBF"
        assert DEFAULT_COLORS.disputed_outline == "#4D4D4D"
        assert DEFAULT_COLORS.disputed_hatch == "///"

    def test_custom_colors(self):
        from metacouplingllm.visualization.worldmap import CouplingColors

        custom = CouplingColors(intracoupling="#FF0000", pericoupling="#00FF00")
        assert custom.intracoupling == "#FF0000"
        assert custom.pericoupling == "#00FF00"
        # Others should still have defaults
        assert custom.telecoupling == "#ADD8E6"
        assert custom.lake == "#4A90D9"
        assert custom.disputed == "#BFBFBF"
        assert custom.disputed_outline == "#4D4D4D"


class TestWorldBasemapResolution:
    """Tests for country basemap source selection."""

    def test_custom_shapefile_takes_priority(self):
        from pathlib import Path

        from metacouplingllm.visualization.worldmap import _resolve_world_basemap_path

        resolved = _resolve_world_basemap_path(
            custom_shapefile=Path("custom.gpkg"),
            adm0_shapefile=Path("adm0.gpkg"),
        )

        assert resolved == Path("custom.gpkg")

    def test_explicit_adm0_shapefile_is_used(self):
        from pathlib import Path

        from metacouplingllm.visualization.worldmap import _resolve_world_basemap_path

        resolved = _resolve_world_basemap_path(
            adm0_shapefile=Path("adm0.gpkg"),
        )

        assert resolved == Path("adm0.gpkg")

    def test_auto_discovers_world_bank_all_layers_in_downloads(
        self, monkeypatch, tmp_path
    ):
        from pathlib import Path

        from metacouplingllm.visualization.worldmap import _resolve_world_basemap_path

        fake_home = tmp_path / "home"
        downloads = fake_home / "Downloads"
        downloads.mkdir(parents=True)
        expected = downloads / "World Bank Official Boundaries - Admin 0_all_layers.gpkg"
        expected.write_text("placeholder", encoding="utf-8")

        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap.Path.home",
            lambda: fake_home,
        )
        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap.Path.cwd",
            lambda: Path(tmp_path),
        )
        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._get_shapefile_cache_dir",
            lambda: tmp_path / "cache",
        )

        resolved = _resolve_world_basemap_path()

        assert resolved == expected

    def test_uses_cached_downloaded_shapefile(self, monkeypatch, tmp_path):
        from pathlib import Path

        from metacouplingllm.visualization.worldmap import _resolve_world_basemap_path

        cache_dir = tmp_path / "cache" / "wb_adm0" / "WB_countries_Admin0_10m"
        cache_dir.mkdir(parents=True)
        expected = cache_dir / "WB_countries_Admin0_10m.shp"
        expected.write_text("placeholder", encoding="utf-8")

        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap.Path.home",
            lambda: tmp_path / "home",
        )
        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap.Path.cwd",
            lambda: Path(tmp_path),
        )
        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._get_shapefile_cache_dir",
            lambda: tmp_path / "cache",
        )

        resolved = _resolve_world_basemap_path()

        assert resolved == expected

    def test_download_world_bank_adm0_basemap_extracts_zip(
        self, monkeypatch, tmp_path
    ):
        import zipfile
        from pathlib import Path

        from metacouplingllm.visualization.worldmap import (
            _download_world_bank_adm0_basemap,
        )

        source_zip = tmp_path / "source.zip"
        with zipfile.ZipFile(source_zip, "w") as zf:
            zf.writestr(
                "WB_countries_Admin0_10m/WB_countries_Admin0_10m.shp",
                "placeholder",
            )

        def fake_urlretrieve(url, dest):
            Path(dest).write_bytes(source_zip.read_bytes())
            return str(dest), None

        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._get_shapefile_cache_dir",
            lambda: tmp_path / "cache",
        )
        monkeypatch.setenv(
            "METACOUPLING_ADM0_DOWNLOAD_URL",
            "https://example.com/wb_adm0.zip",
        )
        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap.urllib.request.urlretrieve",
            fake_urlretrieve,
        )

        resolved = _download_world_bank_adm0_basemap()

        assert resolved is not None
        assert resolved.name == "WB_countries_Admin0_10m.shp"
        assert resolved.exists()

    def test_download_world_bank_adm0_basemap_saves_direct_gpkg(
        self, monkeypatch, tmp_path
    ):
        from pathlib import Path

        from metacouplingllm.visualization.worldmap import (
            _download_world_bank_adm0_basemap,
        )

        def fake_urlretrieve(url, dest):
            Path(dest).write_text("placeholder", encoding="utf-8")
            return str(dest), None

        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._get_shapefile_cache_dir",
            lambda: tmp_path / "cache",
        )
        monkeypatch.setenv(
            "METACOUPLING_ADM0_DOWNLOAD_URL",
            "https://example.com/World.Bank.Official.Boundaries.-.Admin.0_all_layers.gpkg",
        )
        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap.urllib.request.urlretrieve",
            fake_urlretrieve,
        )

        resolved = _download_world_bank_adm0_basemap()

        assert resolved is not None
        assert (
            resolved.name
            == "World.Bank.Official.Boundaries.-.Admin.0_all_layers.gpkg"
        )
        assert resolved.exists()


@skip_no_viz
class TestDisputedOverlay:
    """Test disputed overlay extraction from World Bank boundary layers."""

    def test_world_bank_all_layers_overlay_is_preferred(self):
        import geopandas as gpd
        from shapely.geometry import Polygon

        from metacouplingllm.visualization.worldmap import (
            _get_disputed_territories_overlay,
        )

        base_world = gpd.GeoDataFrame(
            {
                "NAM_0": ["United States", "Western Sahara"],
                "WB_STATUS": [
                    "Member country",
                    "Non-determined legal status area",
                ],
                "iso_code": ["USA", "ESH"],
                "geometry": [
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                    Polygon([(2, 2), (3, 2), (3, 3), (2, 3)]),
                ],
            },
            geometry="geometry",
            crs="EPSG:4326",
        )

        overlay = _get_disputed_territories_overlay(
            "EPSG:4326",
            base_world=base_world,
        )

        assert overlay is not None
        assert list(overlay["NAM_0"]) == ["Western Sahara"]

    def test_ndlsa_layer_is_used_when_base_world_lacks_status(self, monkeypatch):
        import geopandas as gpd
        from shapely.geometry import Polygon

        from metacouplingllm.visualization.worldmap import (
            _get_disputed_territories_overlay,
        )

        raw = gpd.GeoDataFrame(
            {
                "NAM_0": ["Western Sahara", "Jammu and Kashmir"],
                "WB_STATUS": [
                    "Non-determined legal status area",
                    "Non-determined legal status area",
                ],
                "ISO_A3": ["ESH", None],
                "geometry": [
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                    Polygon([(2, 2), (3, 2), (3, 3), (2, 3)]),
                ],
            },
            geometry="geometry",
            crs="EPSG:4326",
        )

        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._load_world_bank_ndlsa_geodataframe",
            lambda: raw,
        )
        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._get_world_geodataframe",
            lambda: None,
        )

        overlay = _get_disputed_territories_overlay("EPSG:4326")

        assert overlay is not None
        assert set(overlay["NAM_0"]) == {
            "Western Sahara",
            "Jammu and Kashmir",
        }

    def test_adm0_all_layers_fallback_is_used_when_ndlsa_missing(
        self, monkeypatch
    ):
        import geopandas as gpd
        from shapely.geometry import Polygon

        from metacouplingllm.visualization.worldmap import (
            _get_disputed_territories_overlay,
        )

        raw = gpd.GeoDataFrame(
            {
                "NAM_0": ["United States", "Western Sahara"],
                "WB_STATUS": [
                    "Member country",
                    "Non-determined legal status area",
                ],
                "iso_code": ["USA", "ESH"],
                "geometry": [
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                    Polygon([(2, 2), (3, 2), (3, 3), (2, 3)]),
                ],
            },
            geometry="geometry",
            crs="EPSG:4326",
        )

        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._load_world_bank_ndlsa_geodataframe",
            lambda: None,
        )
        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._get_world_geodataframe",
            lambda: raw,
        )

        overlay = _get_disputed_territories_overlay("EPSG:4326")

        assert overlay is not None
        assert list(overlay["NAM_0"]) == ["Western Sahara"]


class TestCheckDependencies:
    """Test dependency checking."""

    @skip_no_viz
    def test_check_succeeds_when_installed(self):
        from metacouplingllm.visualization.worldmap import _check_dependencies

        _check_dependencies()  # should not raise


@skip_no_viz
class TestWorldBankAutoDownload:
    """Tests for first-run World Bank ADM0 auto-download flow."""

    def test_get_world_geodataframe_uses_downloaded_world_bank_data(
        self, monkeypatch
    ):
        import geopandas as gpd
        from shapely.geometry import Point

        from metacouplingllm.visualization.worldmap import _get_world_geodataframe

        calls: dict[str, int] = {"download": 0, "read": 0}

        def fake_download():
            from pathlib import Path

            calls["download"] += 1
            path = Path("downloaded.shp")
            path.write_text("placeholder", encoding="utf-8")
            return path

        def fake_read_file(path):
            calls["read"] += 1
            return gpd.GeoDataFrame(
                {
                    "ISO_A3": ["USA"],
                    "geometry": [Point(0, 0)],
                },
                geometry="geometry",
                crs="EPSG:4326",
            )

        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._resolve_world_basemap_path",
            lambda **kwargs: None,
        )
        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._download_world_bank_adm0_basemap",
            fake_download,
        )
        monkeypatch.setattr(
            "geopandas.read_file",
            fake_read_file,
        )

        world = _get_world_geodataframe()

        assert calls["download"] == 1
        assert calls["read"] == 1
        assert list(world["iso_code"]) == ["USA"]

    def test_get_world_geodataframe_raises_when_world_bank_data_unavailable(
        self, monkeypatch
    ):
        from metacouplingllm.visualization.worldmap import _get_world_geodataframe

        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._resolve_world_basemap_path",
            lambda **kwargs: None,
        )
        monkeypatch.setattr(
            "metacouplingllm.visualization.worldmap._download_world_bank_adm0_basemap",
            lambda: None,
        )

        with pytest.raises(FileNotFoundError):
            _get_world_geodataframe()


# A system headed with a run-on adjacent qualifier.
_RUN_ON_ADJACENT_RESPONSE = (
    "### 1. Coupling Classification\n\n"
    "Pericoupling.\n\n"
    "### 3. Pericoupling Analysis\n\n"
    "#### 3.1 Systems Identification\n\n"
    "**Focal System**: United States Southwest\n\n"
    "**Sending System (adjacent interaction)**: Mexico Border Trade\n"
)


class TestExtractCountriesFromAnalysis:
    """Test country extraction from ParsedAnalysis."""

    def test_extracts_from_nested_systems(self):
        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization.worldmap import (
            _extract_countries_from_analysis,
        )

        analysis = make_parsed_analysis(
            systems={
                "sending": {"name": "Mexico", "geographic_scope": "Michoacan"},
                "receiving": {"name": "United States", "geographic_scope": "California"},
                "spillover": {"name": "Canada"},
            },
        )
        result = _extract_countries_from_analysis(analysis)
        assert result["sending"] == "MEX"
        assert result["receiving"] == "USA"
        assert result["spillover"] == "CAN"

    def test_extracts_from_flat_systems(self):
        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization.worldmap import (
            _extract_countries_from_analysis,
        )

        analysis = make_parsed_analysis(
            systems={
                "sending": "Brazil soybean regions",
                "receiving": "China consumer markets",
            },
        )
        result = _extract_countries_from_analysis(analysis)
        assert result["sending"] == "BRA"
        assert result["receiving"] == "CHN"

    def test_returns_none_for_unresolvable(self):
        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization.worldmap import (
            _extract_countries_from_analysis,
        )

        analysis = make_parsed_analysis(
            systems={
                "sending": "Tropical forests",
                "receiving": "Global markets",
            },
        )
        result = _extract_countries_from_analysis(analysis)
        assert result["sending"] is None
        assert result["receiving"] is None

    def test_places_named_after_a_country_are_not_that_country(self):
        """Until 2026-10-16 "Coal mines of New South Wales" gave the United
        Kingdom ("wales") and "South American markets" the United States."""
        from metacouplingllm.visualization.worldmap import (
            _extract_countries_from_analysis,
        )

        analysis = make_parsed_analysis(
            systems={
                "sending": {
                    "name": "Coal mines of New South Wales",
                    "geographic_scope": "New South Wales, Australia",
                },
                "receiving": {"name": "South American markets"},
            },
        )
        result = _extract_countries_from_analysis(analysis)
        assert result["sending"] == "AUS"
        assert result["receiving"] is None

    def test_run_on_adjacent_scope_is_adjacent(self):
        """Until 2026-10-17 the parser kept "adjacent interaction" whole
        as the scope, which this function compares with "adjacent", so
        Mexico took the sending role."""
        from metacouplingllm.llm.parser import parse_analysis
        from metacouplingllm.visualization.worldmap import (
            _extract_countries_from_analysis,
        )

        result = _extract_countries_from_analysis(
            parse_analysis(_RUN_ON_ADJACENT_RESPONSE)
        )
        assert result["adjacent"] == "MEX"
        assert result["sending"] is None


class TestExtractAllAnalysisCountries:
    """Test the multi-country extraction for analysis-based maps."""

    def test_extracts_multiple_countries_from_geographic_scope(self):
        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization.worldmap import (
            _extract_all_analysis_countries,
        )

        analysis = make_parsed_analysis(
            systems={
                "sending": {
                    "name": "Brazil Soybean Industry",
                    "geographic_scope": "Amazon and Cerrado regions in Brazil",
                },
                "receiving": {
                    "name": "China",
                    "geographic_scope": "Soybean-importing regions within China",
                },
                "spillover": {
                    "name": "Other soy-producing nations",
                    "geographic_scope": "Regions in Argentina, USA",
                },
            },
        )
        result = _extract_all_analysis_countries(analysis)
        assert "BRA" in result["sending"]
        assert "CHN" in result["receiving"]
        assert "ARG" in result["spillover"]
        assert "USA" in result["spillover"]

    def test_extracts_countries_from_flows(self):
        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization.worldmap import (
            _extract_all_analysis_countries,
        )

        analysis = make_parsed_analysis(
            systems={
                "sending": {"name": "Brazil"},
                "receiving": {"name": "China"},
            },
            flows=[
                {"direction": "Brazil → China", "category": "matter"},
                {"direction": "Japan → Brazil", "category": "capital"},
            ],
        )
        result = _extract_all_analysis_countries(analysis)
        assert "BRA" in result["sending"]
        assert "CHN" in result["receiving"]
        # Japan mentioned in flows should appear in "other"
        assert "JPN" in result["other"]

    def test_empty_analysis_returns_empty_sets(self):
        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization.worldmap import (
            _extract_all_analysis_countries,
        )

        analysis = make_parsed_analysis(systems={})
        result = _extract_all_analysis_countries(analysis)
        assert result["sending"] == set()
        assert result["receiving"] == set()
        assert result["spillover"] == set()

    def test_extracts_countries_from_effects_and_suggestions(self):
        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization.worldmap import (
            _extract_all_analysis_countries,
        )

        analysis = make_parsed_analysis(
            systems={
                "sending": {"name": "Brazil"},
                "receiving": {"name": "China"},
                "spillover": {"name": "Argentina"},
            },
            effects={
                "socioeconomic": [
                    "Competitive pressure on soybean producers in the United States.",
                ],
            },
            suggestions=[
                "Consider competitor producers such as the United States and Argentina.",
            ],
        )

        result = _extract_all_analysis_countries(analysis)
        assert "USA" in result["other"]
        assert "ARG" in result["other"]

    def test_places_named_after_a_country_add_no_country(self):
        """Until 2026-10-16 the Gulf of Mexico added Mexico to the map, the
        Indian Ocean India and "Latin American markets" the United States."""
        from metacouplingllm.visualization.worldmap import (
            _extract_all_analysis_countries,
        )

        analysis = make_parsed_analysis(
            systems={
                "sending": {
                    "name": "Louisiana shrimp fishery",
                    "geographic_scope": "Gulf of Mexico coast of Louisiana",
                },
                "receiving": {"name": "Japan"},
            },
            flows=[
                {
                    "direction": "Louisiana → Japan",
                    "category": "matter",
                    "description": (
                        "Shrimp from the Gulf of Mexico, shipped across the "
                        "Indian Ocean"
                    ),
                },
            ],
            effects={
                "socioeconomic": ["Prices fall in Latin American markets."],
            },
        )
        result = _extract_all_analysis_countries(analysis)
        assert "JPN" in result["receiving"]
        found = set().union(*result.values())
        assert not found & {"MEX", "IND", "USA"}

    def test_scan_reads_codes_and_us_only_in_capitals(self):
        """"us" (the pronoun) read as the United States and "Can" as
        Canada's code until 2026-10-16."""
        from metacouplingllm.visualization.worldmap import (
            _scan_text_for_countries,
        )

        codes: set[str] = set()
        _scan_text_for_countries(
            "Data let us compare exports and imports of the US and Can.",
            codes,
        )
        assert codes == {"USA"}
        codes = set()
        _scan_text_for_countries("Interviews allowed us to map Can.", codes)
        assert codes == set()

    def test_run_on_adjacent_scope_is_adjacent(self):
        """Until 2026-10-17 "(adjacent interaction)" put Mexico in the
        sending role (see TestExtractCountriesFromAnalysis)."""
        from metacouplingllm.llm.parser import parse_analysis
        from metacouplingllm.visualization.worldmap import (
            _extract_all_analysis_countries,
        )

        result = _extract_all_analysis_countries(
            parse_analysis(_RUN_ON_ADJACENT_RESPONSE)
        )
        assert result["adjacent"] == {"MEX"}
        assert result["sending"] == set()


class TestCollectAnalysisMapCountryCodes:
    """Test which extracted countries are kept on the analysis map."""

    def test_includes_spillover_countries(self):
        from metacouplingllm.visualization.worldmap import (
            _collect_analysis_map_country_codes,
        )

        all_role_codes = {
            "sending": {"BRA"},
            "receiving": {"CHN"},
            "spillover": {"ARG"},
            "other": {"USA"},
        }

        result = _collect_analysis_map_country_codes(all_role_codes, "BRA")

        assert result == {"BRA", "CHN", "ARG", "USA"}


# ---------------------------------------------------------------------------
# Integration tests that require geopandas + matplotlib
# ---------------------------------------------------------------------------


@skip_no_viz
class TestPlotFocalCountryMap:
    """Integration tests for plot_focal_country_map."""

    def test_returns_figure(self):
        import matplotlib.figure

        from metacouplingllm.visualization import plot_focal_country_map

        fig = plot_focal_country_map("Mexico")
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)

    def test_by_iso_code(self):
        import matplotlib.figure

        from metacouplingllm.visualization import plot_focal_country_map

        fig = plot_focal_country_map("CHN")
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)

    def test_custom_title(self):
        from metacouplingllm.visualization import plot_focal_country_map

        fig = plot_focal_country_map("Brazil", title="Custom Title")
        ax = fig.axes[0]
        assert ax.get_title() == "Custom Title"
        plt.close(fig)

    def test_invalid_country_raises_valueerror(self):
        from metacouplingllm.visualization import plot_focal_country_map

        with pytest.raises(ValueError, match="Could not resolve"):
            plot_focal_country_map("Atlantis")

    def test_custom_figsize(self):
        from metacouplingllm.visualization import plot_focal_country_map

        fig = plot_focal_country_map("USA", figsize=(10, 5))
        w, h = fig.get_size_inches()
        assert abs(w - 10) < 0.5
        assert abs(h - 5) < 0.5
        plt.close(fig)


@skip_no_viz
class TestPlotAnalysisMap:
    """Integration tests for plot_analysis_map."""

    def test_returns_figure(self):
        import matplotlib.figure

        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization import plot_analysis_map

        analysis = make_parsed_analysis(
            systems={
                "sending": {"name": "Mexico", "geographic_scope": "Michoacan"},
                "receiving": {"name": "United States"},
                "spillover": {"name": "Canada"},
            },
        )
        fig = plot_analysis_map(analysis)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)

    def test_raises_if_no_country_found(self):
        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization import plot_analysis_map

        analysis = make_parsed_analysis(
            systems={
                "sending": "Tropical forests",
                "receiving": "Global markets",
            },
        )
        with pytest.raises(ValueError, match="Could not resolve"):
            plot_analysis_map(analysis)

    def test_flat_systems(self):
        import matplotlib.figure

        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization import plot_analysis_map

        analysis = make_parsed_analysis(
            systems={
                "sending": "Ethiopia coffee regions",
                "receiving": "European Markets",
            },
        )
        fig = plot_analysis_map(analysis)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)

    def test_with_flow_arrows(self):
        """Test that flow arrows are drawn on the map."""
        import matplotlib.figure

        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization import plot_analysis_map

        analysis = make_parsed_analysis(
            systems={
                "sending": {"name": "Brazil"},
                "receiving": {"name": "China"},
                "spillover": {"name": "Argentina"},
            },
            flows=[
                {
                    "category": "matter",
                    "direction": "Brazil → China",
                    "description": "Soybeans exported",
                },
                {
                    "category": "capital",
                    "direction": "China → Brazil",
                    "description": "Payment for soybeans",
                },
                {
                    "category": "information",
                    "direction": "Bidirectional (Brazil ↔ China)",
                    "description": "Market signals",
                },
            ],
        )
        fig = plot_analysis_map(analysis)
        assert isinstance(fig, matplotlib.figure.Figure)
        # Check that arrows were added as patches
        ax = fig.axes[0]
        from matplotlib.patches import FancyArrowPatch
        arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        assert len(arrows) == 3
        plt.close(fig)

    def test_no_flows_no_arrows(self):
        """Without flows, no arrows should be drawn."""
        import matplotlib.figure

        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization import plot_analysis_map

        analysis = make_parsed_analysis(
            systems={
                "sending": {"name": "Brazil"},
                "receiving": {"name": "China"},
            },
        )
        fig = plot_analysis_map(analysis)
        assert isinstance(fig, matplotlib.figure.Figure)
        ax = fig.axes[0]
        from matplotlib.patches import FancyArrowPatch
        arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        assert len(arrows) == 0
        plt.close(fig)

    def test_unresolvable_flow_direction_skipped(self):
        """Flows with unresolvable countries should be silently skipped."""
        import matplotlib.figure

        from metacouplingllm.llm.parser import ParsedAnalysis
        from metacouplingllm.visualization import plot_analysis_map

        analysis = make_parsed_analysis(
            systems={
                "sending": {"name": "Brazil"},
                "receiving": {"name": "China"},
            },
            flows=[
                {
                    "category": "matter",
                    "direction": "Atlantis → Narnia",
                    "description": "Fictional trade",
                },
            ],
        )
        fig = plot_analysis_map(analysis)
        assert isinstance(fig, matplotlib.figure.Figure)
        ax = fig.axes[0]
        from matplotlib.patches import FancyArrowPatch
        arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        assert len(arrows) == 0
        plt.close(fig)


@skip_no_viz
class TestSupranationalRendering:
    """Single-region rendering of supranational flow targets."""

    def _eu_flow(self):
        """Build a synthetic flow with target_supranational set so we
        can exercise the rendering path without the LLM in the loop."""
        from metacouplingllm.knowledge.countries import (
            expand_supranational,
        )
        members = expand_supranational("European Union")
        return {
            "category": "matter",
            "direction": "United States → European Union",
            "description": "Pork exports",
            "target_supranational": "European Union",
            "target_supranational_members": list(members),
        }

    def test_supranational_centroid_in_eu_bounding_box(self):
        """``_get_supranational_centroid`` should land inside
        continental Europe."""
        from metacouplingllm.knowledge.countries import (
            expand_supranational,
        )
        from metacouplingllm.visualization.worldmap import (
            _get_supranational_centroid,
            _get_world_geodataframe,
        )

        world = _get_world_geodataframe()
        members = expand_supranational("European Union")
        xy = _get_supranational_centroid(world, members)
        assert xy is not None
        x, y = xy
        # Loose continental-Europe bounding box (longitude -10..40,
        # latitude 35..60).
        assert -10.0 <= x <= 40.0, f"longitude {x} outside Europe"
        assert 35.0 <= y <= 60.0, f"latitude {y} outside Europe"

    def test_eu_arrow_drawn_with_supranational_endpoint(self):
        """A flow with ``target_supranational_members`` produces
        exactly one arrow despite the EU having 27 members."""
        import matplotlib.figure
        from matplotlib.patches import FancyArrowPatch

        # The thin __init__ wrapper doesn't pass `flows` through, so
        # call the underlying implementation directly — matches how
        # `_generate_map` invokes it in core.py.
        from metacouplingllm.visualization.worldmap import (
            plot_analysis_map,
        )

        analysis = make_parsed_analysis(
            systems={
                "sending": {"name": "Michigan, United States"},
                "receiving": {"name": "European Union"},
            },
        )
        fig = plot_analysis_map(
            analysis, flows=[self._eu_flow()],
        )
        assert isinstance(fig, matplotlib.figure.Figure)
        ax = fig.axes[0]
        arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        assert len(arrows) == 1
        plt.close(fig)

    def test_no_supranational_layer_when_no_supranational_flows(self):
        """When no flow carries ``target_supranational_members``,
        ``_draw_supranational_highlight`` is a no-op and returns the
        empty set."""
        import matplotlib.pyplot as _plt

        from metacouplingllm.visualization.worldmap import (
            CouplingColors,
            _draw_supranational_highlight,
            _get_world_geodataframe,
        )

        world = _get_world_geodataframe()
        fig, ax = _plt.subplots()
        members = _draw_supranational_highlight(
            ax, world,
            flows=[{
                "category": "matter",
                "direction": "Brazil → China",
                "description": "",
            }],
            classification={},
            colors=CouplingColors(),
        )
        assert members == set()
        _plt.close(fig)

    def test_supranational_highlight_returns_member_codes(self):
        """When a flow has supranational members, the highlight helper
        returns those member codes (the rendering side-effect drew the
        overlay)."""
        import matplotlib.pyplot as _plt

        from metacouplingllm.knowledge.countries import (
            expand_supranational,
        )
        from metacouplingllm.visualization.worldmap import (
            CouplingColors,
            _draw_supranational_highlight,
            _get_world_geodataframe,
        )

        world = _get_world_geodataframe()
        fig, ax = _plt.subplots()
        members = _draw_supranational_highlight(
            ax, world, flows=[self._eu_flow()],
            classification={},
            colors=CouplingColors(),
        )
        expected = set(expand_supranational("European Union"))
        assert members == expected
        _plt.close(fig)

    def test_supranational_bloc_is_telecoupling_when_focal_not_adjacent(self):
        """Brazil → EU: Brazil shares no border with any EU member, so
        the bloc must render with the telecoupling fill color."""
        import matplotlib.pyplot as _plt
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import PathPatch

        from metacouplingllm.knowledge.countries import expand_supranational
        from metacouplingllm.visualization.worldmap import (
            CouplingColors,
            _draw_supranational_highlight,
            _get_world_geodataframe,
        )

        world = _get_world_geodataframe()
        fig, ax = _plt.subplots()
        # Brazil is focal, no EU member is pericoupled → telecoupling.
        classification = {"BRA": "intracoupling"}
        colors = CouplingColors()
        _draw_supranational_highlight(
            ax, world, flows=[self._eu_flow()],
            classification=classification, colors=colors,
        )
        # Collect facecolors of patches added by the highlight call.
        # geopandas .plot() draws polygons as PathPatch or via
        # PatchCollection; sample both for the telecoupling color.
        seen_fills: list = []
        for coll in ax.collections:
            try:
                seen_fills.extend(coll.get_facecolors().tolist())
            except Exception:
                pass
        # Convert the telecoupling hex to an RGBA tuple for comparison.
        import matplotlib.colors as mcolors
        tele_rgba = mcolors.to_rgba(colors.telecoupling)
        # The dissolved-bloc fill must be present.
        match = any(
            all(abs(a - b) < 1e-6 for a, b in zip(rgba, tele_rgba))
            for rgba in seen_fills
        )
        assert match, (
            f"telecoupling fill {tele_rgba} not found in {seen_fills!r}"
        )
        _plt.close(fig)

    def test_supranational_bloc_is_pericoupling_when_focal_borders_member(self):
        """Russia → EU: Russia shares borders with Finland, Estonia,
        Latvia, Lithuania, Poland.  Even one shared border with any
        EU member must color the whole bloc as pericoupling."""
        import matplotlib.pyplot as _plt
        import matplotlib.colors as mcolors

        from metacouplingllm.visualization.worldmap import (
            CouplingColors,
            _draw_supranational_highlight,
            _get_world_geodataframe,
        )

        world = _get_world_geodataframe()
        fig, ax = _plt.subplots()
        # Russia focal; Finland (FIN) is in EU and shares a border.
        classification = {
            "RUS": "intracoupling",
            "FIN": "pericoupling",  # Finland is the bridging member
            "EST": "pericoupling",  # Estonia too
        }
        colors = CouplingColors()
        _draw_supranational_highlight(
            ax, world, flows=[self._eu_flow()],
            classification=classification, colors=colors,
        )
        seen_fills: list = []
        for coll in ax.collections:
            try:
                seen_fills.extend(coll.get_facecolors().tolist())
            except Exception:
                pass
        peri_rgba = mcolors.to_rgba(colors.pericoupling)
        match = any(
            all(abs(a - b) < 1e-6 for a, b in zip(rgba, peri_rgba))
            for rgba in seen_fills
        )
        assert match, (
            f"pericoupling fill {peri_rgba} not found in {seen_fills!r}"
        )
        _plt.close(fig)

    def test_supranational_bloc_dissolves_internal_borders(self):
        """The 27 EU member geometries are merged into a single
        geometry before plotting, so internal France/Germany/etc.
        borders inside the bloc disappear."""
        import geopandas as _gpd

        from metacouplingllm.knowledge.countries import expand_supranational
        from metacouplingllm.visualization.worldmap import (
            _get_world_geodataframe,
        )

        world = _get_world_geodataframe()
        eu_members = set(expand_supranational("European Union"))
        rows = world.loc[world["iso_code"].isin(eu_members)]
        # Before dissolution: one geometry per member country (some
        # ISO matchers may miss a couple of small members, but it's
        # > 20 separate rows).
        assert len(rows) >= 20, (
            f"expected ~27 EU member rows in shapefile, got {len(rows)}"
        )
        # After dissolution: a single (multi)geometry covering the
        # entire bloc.  This is the operation that erases internal
        # member borders for the highlight overlay.
        dissolved_geom = rows.geometry.union_all()
        dissolved = _gpd.GeoSeries([dissolved_geom], crs=rows.crs)
        assert len(dissolved) == 1
        # Cross-check the dissolved-area magnitude is in the EU
        # ballpark (member areas should mostly add together, not
        # cancel; small loss from shared internal borders only).
        # Use sum of bounds-areas as a rough scale, then check
        # dissolved-area within an order-of-magnitude band.
        total_before = rows.geometry.area.sum()
        total_after = dissolved.geometry.area.sum()
        assert 0.85 * total_before <= total_after <= 1.15 * total_before, (
            f"dissolved area {total_after} not within 15% of "
            f"sum-of-members {total_before}"
        )

    def _eu_source_flow(self):
        """A flow FROM the EU (the payment for the pork in ``_eu_flow``),
        with source_supranational set."""
        from metacouplingllm.knowledge.countries import (
            expand_supranational,
        )
        members = expand_supranational("European Union")
        return {
            "category": "capital",
            "direction": "European Union → United States",
            "description": "Payments for pork",
            "source_supranational": "European Union",
            "source_supranational_members": list(members),
        }

    def test_supranational_source_starts_at_bloc_anchor(self):
        """A flow with ``source_supranational_members`` starts at the
        anchor a supranational target gets and ends at the target
        country."""
        from metacouplingllm.knowledge.countries import (
            expand_supranational,
        )
        from metacouplingllm.visualization.worldmap import (
            _get_country_centroid,
            _get_supranational_centroid,
            _get_world_geodataframe,
            _resolve_flow_endpoints,
        )

        world = _get_world_geodataframe()
        src_xy, tgt_xy, bidir = _resolve_flow_endpoints(
            self._eu_source_flow(), world,
        )
        assert src_xy is not None
        assert src_xy == _get_supranational_centroid(
            world, list(expand_supranational("European Union")),
        )
        assert tgt_xy == _get_country_centroid(world, "USA")
        assert bidir is False

    def test_eu_source_arrow_drawn(self):
        """A flow FROM the EU draws one arrow, like a flow to it."""
        import matplotlib.figure
        from matplotlib.patches import FancyArrowPatch

        from metacouplingllm.visualization.worldmap import (
            plot_analysis_map,
        )

        analysis = make_parsed_analysis(
            systems={
                "sending": {"name": "Michigan, United States"},
                "receiving": {"name": "European Union"},
            },
        )
        fig = plot_analysis_map(
            analysis, flows=[self._eu_source_flow()],
        )
        assert isinstance(fig, matplotlib.figure.Figure)
        ax = fig.axes[0]
        arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        assert len(arrows) == 1
        plt.close(fig)

    def test_supranational_highlight_includes_source_bloc(self):
        """A bloc that appears only as a flow's source is highlighted
        like a bloc target."""
        import matplotlib.pyplot as _plt

        from metacouplingllm.knowledge.countries import (
            expand_supranational,
        )
        from metacouplingllm.visualization.worldmap import (
            CouplingColors,
            _draw_supranational_highlight,
            _get_world_geodataframe,
        )

        world = _get_world_geodataframe()
        fig, ax = _plt.subplots()
        members = _draw_supranational_highlight(
            ax, world, flows=[self._eu_source_flow()],
            classification={},
            colors=CouplingColors(),
        )
        assert members == set(expand_supranational("European Union"))
        _plt.close(fig)

    def test_each_bloc_gets_its_own_fill(self):
        """China focal, flows China -> EU and ASEAN -> China, with Laos
        on the map as a pericoupled neighbour: ASEAN is filled as
        pericoupling and the EU, which no member of borders China, as
        telecoupling.  One bloc's neighbour does not recolour another
        bloc."""
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as _plt

        from metacouplingllm.knowledge.countries import (
            expand_supranational,
        )
        from metacouplingllm.visualization.worldmap import (
            CouplingColors,
            _draw_supranational_highlight,
            _get_world_geodataframe,
        )

        world = _get_world_geodataframe()
        eu = list(expand_supranational("European Union"))
        asean = list(expand_supranational("ASEAN"))
        flows = [
            {
                "category": "matter",
                "direction": "China → European Union",
                "target_supranational": "European Union",
                "target_supranational_members": eu,
            },
            {
                "category": "matter",
                "direction": "ASEAN → China",
                "source_supranational": "ASEAN",
                "source_supranational_members": asean,
            },
        ]
        colors = CouplingColors()
        fig, ax = _plt.subplots()
        members = _draw_supranational_highlight(
            ax, world, flows=flows,
            classification={"CHN": "intracoupling", "LAO": "pericoupling"},
            colors=colors,
        )
        assert members == set(eu) | set(asean)
        fills = [
            tuple(rgba)
            for coll in ax.collections
            for rgba in coll.get_facecolors().tolist()
        ]

        def _has(hex_color):
            want = mcolors.to_rgba(hex_color)
            return any(
                all(abs(a - b) < 1e-6 for a, b in zip(rgba, want))
                for rgba in fills
            )

        assert _has(colors.pericoupling), fills
        assert _has(colors.telecoupling), fills
        _plt.close(fig)


@pytest.mark.parametrize("module", [
    "metacouplingllm.visualization.worldmap",
    "metacouplingllm.visualization.adm1_map",
])
def test_missing_viz_dependency_names_the_installable_package(
    module, monkeypatch,
):
    """The install hint must name the distribution that exists on PyPI
    (``metacouplingllm``), not the pre-rename ``metacoupling``."""
    import importlib
    import sys

    mod = importlib.import_module(module)
    monkeypatch.setitem(sys.modules, "geopandas", None)
    with pytest.raises(
        ImportError, match=r"pip install metacouplingllm\[viz\]",
    ):
        mod._check_dependencies()


class TestMapLegendSpilloverAndBlocAnchor:
    """The country map's legend names, spillover systems and a bloc anchor kept
    apart from a non-member partner (the paper's Fig. 2: the EU and Switzerland)."""

    def _render(self, monkeypatch, spillover):
        from metacouplingllm.visualization import worldmap

        seen = {}
        real = worldmap._render_map

        def capture(world, classification, colors, title, figsize, flows=None):
            seen["classification"] = classification
            return real(world, classification, colors, title, figsize, flows=flows)

        monkeypatch.setattr(worldmap, "_render_map", capture)
        analysis = make_parsed_analysis(systems={"sending": {"name": "Indonesia"}})
        fig = worldmap.plot_analysis_map(
            analysis, focal_code_override="IDN",
            mentioned_countries_override={"IDN", "CHN"},
            spillover_countries=spillover, title="",
        )
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        title = fig.axes[0].get_title()
        plt.close(fig)
        return seen["classification"], labels, title

    def test_legend_names_the_focal_system_and_the_partners(self, monkeypatch):
        _, labels, title = self._render(monkeypatch, {"MYS"})
        assert labels[:5] == ["Focal system", "Pericoupled systems", "Telecoupled systems",
                              "Spillover systems", "Disputed / Indeterminate"]
        assert "NA" not in labels and "Not in the analysis" not in labels
        assert title == ""

    def test_spillover_systems_have_their_own_class(self, monkeypatch):
        classification, _, _ = self._render(monkeypatch, {"MYS", "CHN"})
        assert classification["MYS"] == "spillover"
        assert classification["CHN"] == "telecoupling"  # a partner keeps its color
        assert classification["IDN"] == "intracoupling"

    def test_no_spillover_entry_without_spillover_systems(self, monkeypatch):
        classification, labels, _ = self._render(monkeypatch, None)
        assert "Spillover systems" not in labels
        assert "spillover" not in set(classification.values())

    def test_bloc_anchor_moves_away_from_a_non_member_partner(self):
        from metacouplingllm.knowledge.countries import expand_supranational
        from metacouplingllm.visualization.worldmap import (
            _get_country_centroid,
            _get_supranational_centroid,
            _get_world_geodataframe,
            _separated_bloc_anchor,
        )

        world = _get_world_geodataframe()
        members = expand_supranational("European Union")
        anchor = _get_supranational_centroid(world, members)
        che = _get_country_centroid(world, "CHE")
        xmin, _, xmax, _ = world.total_bounds
        min_sep = 0.025 * (xmax - xmin)
        assert (anchor[0] - che[0]) ** 2 + (anchor[1] - che[1]) ** 2 < min_sep ** 2
        moved = _separated_bloc_anchor(world, members, anchor, [che], min_sep)
        assert (moved[0] - che[0]) ** 2 + (moved[1] - che[1]) ** 2 >= min_sep ** 2
        assert moved in {_get_country_centroid(world, c) for c in members}
        # No conflict: the anchor stays where it is.
        usa = _get_country_centroid(world, "USA")
        assert _separated_bloc_anchor(world, members, anchor, [usa], min_sep) == anchor

