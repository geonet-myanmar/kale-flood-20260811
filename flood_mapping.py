#!/usr/bin/env python3
"""
Sentinel-1 SAR Flood Inundation Mapping -- Permanent Standalone Web Map
=======================================================================
WHY THIS APPROACH
  geemap.addLayer() writes GEE tile-server URLs into the HTML.  Those URLs
  expire after ~2 days, causing layers to go blank.  This script avoids that
  by downloading every layer as a GeoTIFF, converting it to a base64-encoded
  PNG, and embedding the PNG data URI directly inside the folium HTML.
  The resulting file is fully self-contained and never expires.

METHOD
  Change-detection: VV backscatter difference (post - pre, dB).
  Flooded open water causes specular reflection away from the sensor,
  producing a sharp drop in VV backscatter.

DATA      Copernicus Sentinel-1 GRD IW (via Google Earth Engine)
AOI       Inline polygon in Sagaing Region
Pre-flood  2026-07-29  (+/-DATE_WINDOW days)
Post-flood 2026-08-10  (+/-DATE_WINDOW days)
Output     index.html  -- self-contained, never-expiring HTML

DATA AVAILABILITY (checked 2026-08-08)
  Both dates fall on ASCENDING track 143, which images this AOI at effectively
  100% coverage 12 days apart -- an ideal matched pair.  main() still runs a
  pre-flight availability check before starting the larger raster downloads.

RESOLUTION
  The flood mask and permanent-water layers are produced at Sentinel-1's
  native 10 m GRD pixel spacing, and the flood-area statistic is reduced at
  10 m.  Two separate limits shape how that is delivered:

  1. BROWSER DECODE.  A large AOI can exceed 100 Mpx at 10 m.  A
     browser decodes an ImageOverlay to RGBA, so a single merged overlay would
     need ~1 GB of memory and fails outright (iOS Safari caps near 16.7 Mpx).
     Layers are therefore emitted as a GRID OF TILES -- each ~12 Mpx, its own
     ImageOverlay, grouped in a FeatureGroup so the layer control still treats
     the layer as one item.  Tiles are never merged.  This is what makes
     native 10 m renderable at all.

  2. PAGE WEIGHT.  Binary masks compress ~100x, but SAR speckle is nearly
     incompressible (~0.75 bytes/px measured).  So the flood product stays at
     10 m while the SAR VV backdrops -- display context only -- are rendered at
     SAR_DISPLAY_SCALE, derived from AOI extent to hit SAR_TARGET_MPX.  At
     10 m the two backdrops would otherwise add hundreds of megabytes.

      flood / water mask @10 m ->  a few MB   (binary, sparse)
      SAR VV backdrop    @10 m -> 183 MB each (speckle)

REQUIREMENTS
    pip install earthengine-api geemap folium rasterio numpy Pillow

FIRST-TIME GEE SETUP
    1. Sign up at https://earthengine.google.com
    2. Enable the Earth Engine API in a Google Cloud project
    3. Run:  earthengine authenticate
       (or let this script call ee.Authenticate() automatically)
"""

import os
import json
import math
import base64
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import numpy as np
import ee
import geemap
import folium
from folium.plugins import MiniMap, Fullscreen, MousePosition
import rasterio
from PIL import Image

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

# AOI: either a GeoJSON file path (FeatureCollection, Feature or bare geometry)
# or an inline GeoJSON geometry.  Set AOI_GEOJSON = None to use AOI_INLINE.
AOI_GEOJSON = None
AOI_NAME    = "Flood AOI"
AOI_INLINE  = {
    "type": "Polygon",
    "coordinates": [[
        [93.961945, 22.855929],
        [93.961945, 23.252702],
        [94.167938, 23.252702],
        [94.167938, 22.855929],
        [93.961945, 22.855929],
    ]],
}

PRE_FLOOD_DATE  = "2026-07-29"
POST_FLOOD_DATE = "2026-08-10"
DATE_WINDOW     = 3       # +/- days to search for imagery around each target date

FLOOD_DB_THRESH = -3.0    # VV drop (dB) below which pixel is classified flooded
SPECKLE_RADIUS  = 30      # focal-mean kernel radius in metres

# Sentinel-1 orbit pass used for BOTH pre- and post-flood composites.
ORBIT_PASS = "ASCENDING"

# Optional: pin a single Sentinel-1 relative orbit (ground track).
REL_ORBIT = 143

# Your GEE Cloud project ID -- leave "" to let GEE auto-detect from credentials
GEE_PROJECT = "gee-python-419405"

# Native Sentinel-1 GRD IW pixel spacing.
EXPORT_SCALE = 10

# Display scale for the two SAR VV backdrop layers only.
SAR_DISPLAY_SCALE = None
SAR_TARGET_MPX    = 10

# Output parameters
OUTPUT_HTML = "index.html"
TEMP_DIR    = "_gee_tmp"

TILE_TARGET_PX = 12_000_000
DOWNLOAD_WORKERS = 4
LEGEND_START_COLLAPSED = True

DEG_PER_M = 1.0 / 111_320.0   # approx degrees of latitude per metre

# ──────────────────────────────────────────────────────────────────────────────
# 0. AOI LOADING
# ──────────────────────────────────────────────────────────────────────────────

def load_aoi(path: str = None, inline: dict = None, name: str = "") -> dict:
    if path:
        with open(path, encoding="utf-8") as fh:
            gj = json.load(fh)
    elif inline:
        gj = inline
    else:
        raise RuntimeError("Set AOI_GEOJSON to a file path or AOI_INLINE to a geometry.")

    if gj.get("type") == "FeatureCollection":
        features = gj["features"]
    elif gj.get("type") == "Feature":
        features = [gj]
    else:
        features = [{"type": "Feature", "geometry": gj, "properties": {}}]

    if not features:
        raise RuntimeError(f"{path} contains no features.")

    geoms = [f["geometry"] for f in features]
    props = features[0].get("properties", {}) or {}

    ee_geom = ee.Geometry(geoms[0])
    for g in geoms[1:]:
        ee_geom = ee_geom.union(ee.Geometry(g), maxError=1)

    xs, ys = [], []

    def walk(coords):
        if coords and isinstance(coords[0], (int, float)):
            xs.append(coords[0])
            ys.append(coords[1])
        else:
            for c in coords:
                walk(c)

    for g in geoms:
        walk(g["coordinates"])

    bbox = {"west": min(xs), "east": max(xs),
            "south": min(ys), "north": max(ys)}

    name = (name or props.get("Name_EN") or props.get("name")
            or (os.path.splitext(os.path.basename(path))[0] if path else "Area of Interest"))
    townships = [t.get("TS") for t in props.get("Townships", []) if t.get("TS")]

    return {
        "ee_geom":    ee_geom,
        "geojson":    {"type": "FeatureCollection", "features": features},
        "bbox":       bbox,
        "name":       name,
        "townships":  townships,
        "name_mmr":   props.get("Name_MMR", ""),
    }

# ──────────────────────────────────────────────────────────────────────────────
# 1. GEE INITIALISATION
# ──────────────────────────────────────────────────────────────────────────────

def init_gee() -> None:
    kwargs = {"project": GEE_PROJECT} if GEE_PROJECT else {}
    try:
        ee.Initialize(**kwargs)
        print("[OK] GEE initialised.")
    except ee.EEException:
        print("[!] Not authenticated -- running ee.Authenticate() ...")
        ee.Authenticate()
        ee.Initialize(**kwargs)
        print("[OK] GEE initialised.")

# ──────────────────────────────────────────────────────────────────────────────
# 2. SENTINEL-1 RETRIEVAL
# ──────────────────────────────────────────────────────────────────────────────

def load_s1(aoi: ee.Geometry, center_date: str, window: int,
            orbit_pass: str = ORBIT_PASS, rel_orbit=REL_ORBIT) -> ee.Image:
    d_start = ee.Date(center_date).advance(-window, "day")
    d_end   = ee.Date(center_date).advance( window, "day")

    def build(with_pass: bool) -> ee.ImageCollection:
        c = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(aoi)
            .filterDate(d_start, d_end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        )
        if with_pass:
            c = c.filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
        if rel_orbit is not None:
            c = c.filter(ee.Filter.eq("relativeOrbitNumber_start", rel_orbit))
        return c.select(["VV", "VH"])

    col = build(with_pass=True)
    n = col.size().getInfo()

    if n == 0:
        print(f"  [!] WARNING: no {orbit_pass} scenes within +/-{window}d of "
              f"{center_date}. Falling back to BOTH passes...")
        col = build(with_pass=False)
        n = col.size().getInfo()

    if n == 0:
        raise RuntimeError(
            f"No Sentinel-1 data within +/-{window} days of {center_date}."
        )

    track = f", track {rel_orbit}" if rel_orbit is not None else ""
    print(f"  [{center_date}] {n} scene(s) found{track} -> mean composite.")
    return col.mean().clip(aoi)

# ──────────────────────────────────────────────────────────────────────────────
# 2b. PRE-FLIGHT DATA AVAILABILITY CHECK
# ──────────────────────────────────────────────────────────────────────────────

def s1_availability(aoi: ee.Geometry, center_date: str, window: int,
                    orbit_pass: str, rel_orbit) -> tuple:
    d0 = ee.Date(center_date).advance(-window, "day")
    d1 = ee.Date(center_date).advance( window, "day")
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi).filterDate(d0, d1)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
    )
    if rel_orbit is not None:
        col = col.filter(ee.Filter.eq("relativeOrbitNumber_start", rel_orbit))
    col = col.select(["VV"])

    n = col.size().getInfo()
    if n == 0:
        return 0, 0.0
    frac = col.mosaic().mask().reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi, scale=100, maxPixels=1e10
    ).get("VV")
    return n, (ee.Number(frac).getInfo() or 0.0)


def latest_acquisition(aoi: ee.Geometry) -> str:
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .sort("system:time_start", False)
    )
    if col.size().getInfo() == 0:
        return ""
    return ee.Date(col.first().get("system:time_start")).format(
        "YYYY-MM-dd").getInfo()


def preflight(aoi: ee.Geometry) -> None:
    print(f"\n> Pre-flight: checking {ORBIT_PASS} track {REL_ORBIT} availability ...")
    missing = []
    for tag, date in (("pre ", PRE_FLOOD_DATE), ("post", POST_FLOOD_DATE)):
        n, cov = s1_availability(aoi, date, DATE_WINDOW, ORBIT_PASS, REL_ORBIT)
        state = f"{n} scene(s), {cov:.0%} of AOI" if n else "NO DATA"
        print(f"    {tag} {date} (+/-{DATE_WINDOW}d): {state}")
        if n == 0:
            missing.append((tag.strip(), date))
        elif cov < 0.5:
            print(f"        [!] only {cov:.0%} coverage -- most of the AOI "
                  f"cannot be assessed on this date.")

    if missing:
        newest = latest_acquisition(aoi)
        names = ", ".join(f"{t}-flood {d}" for t, d in missing)
        raise SystemExit(
            f"\n[STOP] No Sentinel-1 imagery for: {names}\n"
            f"       Latest acquisition over this AOI: {newest or 'none found'}\n"
        )
    print("    [OK] both dates available.")

# ──────────────────────────────────────────────────────────────────────────────
# 3. SPECKLE FILTERING
# ──────────────────────────────────────────────────────────────────────────────

def speckle_filter(image: ee.Image, radius: int = SPECKLE_RADIUS) -> ee.Image:
    return image.focal_mean(radius=radius, kernelType="circle", units="meters")

# ──────────────────────────────────────────────────────────────────────────────
# 4. FLOOD DETECTION
# ──────────────────────────────────────────────────────────────────────────────

def detect_floods(pre: ee.Image, post: ee.Image,
                  aoi: ee.Geometry,
                  thresh: float = FLOOD_DB_THRESH):
    diff_db = post.select("VV").subtract(pre.select("VV")).rename("VV_change")

    perm_water = (
        ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
        .select("seasonality").gte(4).unmask(0).clip(aoi)
    )

    slope = ee.Terrain.slope(ee.Image("WWF/HydroSHEDS/03VFDEM")).clip(aoi)

    flood_mask = (
        diff_db.lt(thresh)
        .And(perm_water.Not())
        .And(slope.lt(5))
        .rename("flood")
    )
    return flood_mask, perm_water, diff_db

# ──────────────────────────────────────────────────────────────────────────────
# 5. STATISTICS
# ──────────────────────────────────────────────────────────────────────────────

def compute_flood_area_km2(flood_mask: ee.Image, aoi: ee.Geometry,
                           scale: int = EXPORT_SCALE) -> float:
    area = (
        flood_mask
        .multiply(ee.Image.pixelArea())
        .reduceRegion(
            reducer=ee.Reducer.sum(), geometry=aoi,
            scale=scale, maxPixels=1e11,
        )
    )
    return ee.Number(area.get("flood")).divide(1e6).getInfo()


def compute_valid_fraction(flood_mask: ee.Image, aoi: ee.Geometry) -> float:
    frac = (
        flood_mask.mask()
        .reduceRegion(
            reducer=ee.Reducer.mean(), geometry=aoi,
            scale=60, maxPixels=1e10,
        )
    )
    return ee.Number(frac.get("flood")).getInfo() or 0.0

# ──────────────────────────────────────────────────────────────────────────────
# 6. DOWNLOAD GEE IMAGE -> LOCAL GEOTIFF
# ──────────────────────────────────────────────────────────────────────────────

def tile_deg_for(scale: int) -> float:
    return math.sqrt(TILE_TARGET_PX) * scale * DEG_PER_M


def sar_scale_for(bbox: dict) -> int:
    if SAR_DISPLAY_SCALE:
        return SAR_DISPLAY_SCALE
    span_deg2 = (bbox["east"] - bbox["west"]) * (bbox["north"] - bbox["south"])
    pix_deg   = math.sqrt(span_deg2 / (SAR_TARGET_MPX * 1e6))
    return max(EXPORT_SCALE, int(round(pix_deg / DEG_PER_M / 5.0) * 5))


def download_tiles(image: ee.Image, name: str, scale: int, bbox: dict) -> list:
    os.makedirs(TEMP_DIR, exist_ok=True)
    tile_deg = tile_deg_for(scale)

    tile_defs = []
    lat = bbox["south"]
    while lat < bbox["north"]:
        lat_end = min(lat + tile_deg, bbox["north"])
        lon = bbox["west"]
        while lon < bbox["east"]:
            lon_end = min(lon + tile_deg, bbox["east"])
            tile_defs.append((lon, lat, lon_end, lat_end))
            lon = lon_end
        lat = lat_end

    n_tiles = len(tile_defs)
    px = (tile_deg / (scale * DEG_PER_M)) ** 2 / 1e6
    print(f"  {name}: {n_tiles} tile(s) at {scale} m/px "
          f"({tile_deg:.3f} deg, ~{px:.1f} Mpx each) ...")

    paths = [os.path.join(TEMP_DIR, f"{name}_{i:03d}.tif")
             for i in range(1, n_tiles + 1)]

    def download_one(item):
        i, (w, s, e, n) = item
        tile_region = ee.Geometry.Rectangle([w, s, e, n])
        tile_path   = paths[i - 1]

        if os.path.exists(tile_path):
            return i, True
        print(f"    Tile {i}/{n_tiles} ...")
        try:
            geemap.ee_export_image(
                image.clip(tile_region),
                filename=tile_path,
                scale=scale,
                region=tile_region,
                crs="EPSG:4326",
                file_per_band=False,
            )
        except PermissionError:
            if not os.path.exists(tile_path):
                raise
        if not os.path.exists(tile_path):
            raise RuntimeError(
                f"Tile {i}/{n_tiles} download failed for {name}."
            )
        return i, False

    items = list(enumerate(tile_defs, 1))
    with ThreadPoolExecutor(max_workers=min(DOWNLOAD_WORKERS, n_tiles)) as pool:
        futures = [pool.submit(download_one, item) for item in items]
        for future in as_completed(futures):
            future.result()

    print(f"  [OK] {name}: {n_tiles} tile(s) downloaded.")
    return paths

# ──────────────────────────────────────────────────────────────────────────────
# 7. GEOTIFF -> BASE64 PALETTE PNG
# ──────────────────────────────────────────────────────────────────────────────

def _palette_flood() -> list:
    pal = [0, 0, 0, 215, 48, 39]
    return pal + [0, 0, 0] * 254


def _palette_water() -> list:
    pal = [0, 0, 0, 33, 102, 172]
    return pal + [0, 0, 0] * 254


def _palette_gray() -> list:
    pal = []
    for i in range(256):
        pal += [i, i, i]
    return pal


def tiles_to_overlays(paths: list, palette: list, label: str,
                      skip_empty: bool = True) -> list:
    overlays, total_mb, skipped, px = [], 0.0, 0, 0

    for path in paths:
        with rasterio.open(path) as src:
            data = src.read(1)
            b    = src.bounds

        if data.dtype != np.uint8:
            data = np.clip(data, 0, 255).astype(np.uint8)

        px += data.size
        if skip_empty and not data.any():
            skipped += 1
            continue

        img = Image.fromarray(data)
        img = img.convert("P") if img.mode != "P" else img
        img.putpalette(palette)

        buf = BytesIO()
        img.save(buf, format="PNG", optimize=True, transparency=0)
        raw = buf.getvalue()
        total_mb += len(raw) / 1e6

        overlays.append((
            "data:image/png;base64," + base64.b64encode(raw).decode(),
            [[b.bottom, b.left], [b.top, b.right]],
        ))

    note = f", {skipped} empty tile(s) skipped" if skipped else ""
    print(f"    {label:12s} {len(overlays)} tile(s), {px/1e6:,.1f} Mpx total"
          f"  -> {total_mb:.1f} MB PNG{note}")
    return overlays

# ──────────────────────────────────────────────────────────────────────────────
# 8. BUILD PERMANENT STANDALONE FOLIUM MAP
# ──────────────────────────────────────────────────────────────────────────────

def build_map(overlays: dict, stats: dict, aoi_info: dict, output: str) -> None:
    bbox = aoi_info["bbox"]
    cx = (bbox["south"] + bbox["north"]) / 2
    cy = (bbox["west"]  + bbox["east"])  / 2

    m = folium.Map(location=[cx, cy], zoom_start=10, tiles=None)

    folium.TileLayer(
        tiles=("https://server.arcgisonline.com/ArcGIS/rest/services/"
               "World_Imagery/MapServer/tile/{z}/{y}/{x}"),
        attr="Esri World Imagery",
        name="Satellite (Esri)",
        overlay=False, control=True,
    ).add_to(m)
    folium.TileLayer(
        "OpenStreetMap", name="OpenStreetMap",
        overlay=False, control=True,
    ).add_to(m)

    sar_scale = stats["sar_scale"]

    def add_layer(key: str, name: str, opacity: float, show: bool) -> None:
        group = folium.FeatureGroup(name=name, show=show)
        for uri, bounds in overlays[key]:
            folium.raster_layers.ImageOverlay(
                image=uri, bounds=bounds, opacity=opacity,
            ).add_to(group)
        group.add_to(m)

    add_layer("pre_sar",
              f"Pre-flood VV SAR ({PRE_FLOOD_DATE}, {sar_scale} m)", 0.85, False)
    add_layer("post_sar",
              f"Post-flood VV SAR ({POST_FLOOD_DATE}, {sar_scale} m)", 0.85, False)
    add_layer("water",
              f"Permanent Water (JRC, {EXPORT_SCALE} m)", 0.75, True)
    add_layer("flood",
              f"Flood Inundation ({EXPORT_SCALE} m native)", 0.85, True)

    folium.GeoJson(
        aoi_info["geojson"],
        name="AOI Boundary",
        style_function=lambda _: {"color": "yellow", "weight": 2,
                                  "fillOpacity": 0},
        tooltip=aoi_info["name"],
    ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    Fullscreen(position="topright").add_to(m)
    MiniMap(toggle_display=True).add_to(m)
    MousePosition(position="bottomleft", separator=" | ",
                  prefix="Lat / Lon:").add_to(m)

    flood_km2  = stats["flood_km2"]
    aoi_km2    = stats["aoi_km2"]
    valid_frac = stats["valid_frac"]
    pct_aoi    = (flood_km2 / aoi_km2 * 100.0) if aoi_km2 else 0.0

    if valid_frac < 0.995:
        coverage_note = (
            f'<div style="color:#b35806;margin-top:3px">'
            f'&#9888; Analysed area: <b>{valid_frac:.0%}</b> of AOI &mdash; the rest is '
            f'sea, steep terrain, or had no Sentinel-1 data on one of the two '
            f'dates, so it is <b>not</b> assessed (blank &ne; flood-free).</div>'
        )
    else:
        coverage_note = (
            f'<div class="fm-dim" style="margin-top:3px">'
            f'Analysed area: {valid_frac:.0%} of AOI</div>'
        )

    ts_row = (f'Townships: {", ".join(aoi_info["townships"])}<br>'
              if aoi_info["townships"] else "")

    legend_css_js = """
    <style>
      #fm-legend {
        position:fixed; bottom:30px; right:10px; z-index:1000;
        background:rgba(255,255,255,0.94);
        border:1px solid #b8b8b8; border-radius:8px;
        box-shadow:0 2px 8px rgba(0,0,0,0.22);
        font-family:'Segoe UI',Arial,sans-serif;
        font-size:12px; line-height:1.55;
        max-width:262px; overflow:hidden;
      }
      #fm-legend-hdr {
        display:flex; align-items:center; gap:7px;
        padding:6px 10px; cursor:pointer; user-select:none; white-space:nowrap;
      }
      #fm-legend-hdr:hover { background:rgba(0,0,0,0.05); }
      #fm-caret { margin-left:auto; color:#888; font-size:11px; }
      #fm-legend-body {
        padding:8px 11px 10px; border-top:1px solid #e4e4e4;
        max-height:58vh; overflow-y:auto;
      }
      #fm-legend.fm-collapsed #fm-legend-body { display:none; }
      #fm-legend .fm-sw {
        display:inline-block; width:12px; height:12px; border-radius:2px;
        vertical-align:middle; margin-right:6px;
      }
      #fm-legend .fm-sep { height:1px; background:#e4e4e4; margin:6px 0; }
      #fm-legend .fm-dim { color:#999; }
      #fm-legend .fm-kpi {
        display:flex; justify-content:space-between; gap:10px; margin:1px 0;
      }
      #fm-legend .fm-kpi b { white-space:nowrap; }
    </style>
    <script>
      function fmToggleLegend() {
        var el = document.getElementById('fm-legend');
        el.classList.toggle('fm-collapsed');
        document.getElementById('fm-caret').textContent =
          String.fromCharCode(el.classList.contains('fm-collapsed') ? 0x25B8 : 0x25BE);
      }
    </script>
    """

    collapsed_cls = "fm-collapsed" if LEGEND_START_COLLAPSED else ""
    caret_glyph   = "&#9656;" if LEGEND_START_COLLAPSED else "&#9662;"
    track_txt     = f"track {REL_ORBIT}" if REL_ORBIT is not None else "all tracks"

    legend_html = f"""
    <div id="fm-legend" class="{collapsed_cls}">
      <div id="fm-legend-hdr" onclick="fmToggleLegend()"
           title="Click to show / hide the legend">
        <span class="fm-sw" style="background:#d73027;opacity:0.85"></span>
        <b>{flood_km2:,.1f} km&sup2; flooded</b>
        <span id="fm-caret">{caret_glyph}</span>
      </div>
      <div id="fm-legend-body">
        <b>Sentinel-1 Flood Map</b><br>
        <span class="fm-dim">{aoi_info["name"]}</span>
        <div class="fm-sep"></div>
        <div class="fm-kpi"><span>Pre-flood</span><b>{PRE_FLOOD_DATE}</b></div>
        <div class="fm-kpi"><span>Post-flood</span><b>{POST_FLOOD_DATE}</b></div>
        <div class="fm-kpi"><span>Orbit</span><b>{ORBIT_PASS.title()}, {track_txt}</b></div>
        <div class="fm-sep"></div>
        <span class="fm-sw" style="background:#d73027;opacity:0.85"></span>Flood Inundation<br>
        <span class="fm-sw" style="background:#2166ac;opacity:0.75"></span>Permanent Water (JRC)
        <div class="fm-sep"></div>
        <div class="fm-kpi"><span>Flood extent</span><b>{flood_km2:,.1f} km&sup2;</b></div>
        <div class="fm-kpi"><span>Share of AOI</span><b>{pct_aoi:.1f} %</b></div>
        <div class="fm-kpi"><span>AOI area</span><b>{aoi_km2:,.0f} km&sup2;</b></div>
        {coverage_note}
        <div class="fm-sep"></div>
        <div class="fm-kpi"><span>Flood / water</span><b>{EXPORT_SCALE} m native</b></div>
        <div class="fm-kpi"><span>SAR backdrop</span><b>{stats["sar_scale"]} m</b></div>
        <div class="fm-kpi"><span>Flood layer</span><b>{stats["flood_mpx"]:,.0f} Mpx</b></div>
        <div class="fm-sep"></div>
        <span class="fm-dim">
          {ts_row}Threshold : VV &lt; {FLOOD_DB_THRESH} dB<br>
          Speckle filter : {SPECKLE_RADIUS} m radius<br>
          Permanent water excluded (JRC)
        </span>
      </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_css_js + legend_html))

    m.save(output)
    print(f"[OK] Permanent standalone map saved -> {output}")

# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    init_gee()

    aoi_info = load_aoi(AOI_GEOJSON, AOI_INLINE, AOI_NAME)
    aoi      = aoi_info["ee_geom"]
    bbox     = aoi_info["bbox"]
    aoi_km2  = aoi.area(maxError=10).divide(1e6).getInfo()

    sar_scale = sar_scale_for(bbox)
    flood_mpx = ((bbox["east"] - bbox["west"]) * (bbox["north"] - bbox["south"])
                 / (EXPORT_SCALE * DEG_PER_M) ** 2 / 1e6)

    print(f"\n> AOI: {aoi_info['name']}")
    if aoi_info["townships"]:
        print(f"  Townships: {', '.join(aoi_info['townships'])}")
    print(f"  Area: {aoi_km2:,.0f} km2   bbox "
          f"{bbox['west']:.3f},{bbox['south']:.3f} -> "
          f"{bbox['east']:.3f},{bbox['north']:.3f}")
    print(f"  Flood layer at {EXPORT_SCALE} m: {flood_mpx:,.0f} Mpx "
          f"(tiled, never merged)   SAR backdrop: {sar_scale} m")

    preflight(aoi)

    print(f"\n> Loading S1 pre-flood  (+/-{DATE_WINDOW}d of {PRE_FLOOD_DATE}, {ORBIT_PASS}) ...")
    pre_raw  = load_s1(aoi, PRE_FLOOD_DATE,  DATE_WINDOW, ORBIT_PASS)

    print(f"> Loading S1 post-flood (+/-{DATE_WINDOW}d of {POST_FLOOD_DATE}, {ORBIT_PASS}) ...")
    post_raw = load_s1(aoi, POST_FLOOD_DATE, DATE_WINDOW, ORBIT_PASS)

    print("> Applying speckle filter ...")
    pre  = speckle_filter(pre_raw)
    post = speckle_filter(post_raw)

    print("> Detecting flooded pixels ...")
    flood_mask, perm_water, _ = detect_floods(pre, post, aoi)

    print(f"> Computing flood area at {EXPORT_SCALE} m ...")
    flood_km2 = compute_flood_area_km2(flood_mask, aoi)
    print(f"  => Estimated newly inundated area : {flood_km2:,.2f} km2 "
          f"({flood_km2 / aoi_km2 * 100:.1f}% of AOI)")

    valid_frac = compute_valid_fraction(flood_mask, aoi)
    print(f"  => AOI actually analysed          : {valid_frac:.1%}")

    def sar_byte(img: ee.Image) -> ee.Image:
        return (img.select("VV").unitScale(-25, 0)
                .multiply(254).add(1).clamp(1, 255).toByte())

    print("\n> Downloading rasters from GEE ...")
    flood_tiles = download_tiles(flood_mask.toByte(), "flood",  EXPORT_SCALE, bbox)
    water_tiles = download_tiles(perm_water.toByte(), "water",  EXPORT_SCALE, bbox)
    pre_tiles   = download_tiles(sar_byte(pre),       "pre_vv",  sar_scale, bbox)
    post_tiles  = download_tiles(sar_byte(post),      "post_vv", sar_scale, bbox)

    print("> Encoding rasters as base64 palette PNGs ...")
    overlays = {
        "flood":    tiles_to_overlays(flood_tiles, _palette_flood(), "flood"),
        "water":    tiles_to_overlays(water_tiles, _palette_water(), "water"),
        "pre_sar":  tiles_to_overlays(pre_tiles,   _palette_gray(), "pre_vv",
                                      skip_empty=False),
        "post_sar": tiles_to_overlays(post_tiles,  _palette_gray(), "post_vv",
                                      skip_empty=False),
    }

    print("> Building permanent standalone HTML map ...")
    stats = {"flood_km2": flood_km2, "aoi_km2": aoi_km2,
             "valid_frac": valid_frac, "sar_scale": sar_scale,
             "flood_mpx": flood_mpx}
    build_map(overlays, stats, aoi_info, OUTPUT_HTML)

    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    print("[OK] Temporary GeoTIFFs removed.")

    size_mb = os.path.getsize(OUTPUT_HTML) / 1e6
    print(f"\n{'-' * 55}")
    print(f"  Done!  Open  '{OUTPUT_HTML}'  ({size_mb:.1f} MB) in any browser.")
    print(f"  The map is self-contained and never expires.")
    print(f"{'-' * 55}")


if __name__ == "__main__":
    main()