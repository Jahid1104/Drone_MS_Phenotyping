"""
Step 2: plant mask, vegetation indices and zonal statistics per plot.

Run inside QGIS: Plugins > Python Console > Show Editor > Open Script > Run.
QGIS ships with numpy and GDAL, so nothing needs to be installed.

For every flight and every plot polygon the script:
  1. shrinks the polygon inward by SHRINK_PX pixels,
  2. keeps the pixels with NDVI above the threshold AND Green above Blue
     (removes soil, mulch, shadow and the blue marker lines),
  3. calculates the bands and all vegetation indices for every kept pixel,
  4. writes the statistics listed in STATS per plot (the count is the px_count column).

Sub-plots (001a, 001b) are pooled at the pixel level into one plot (001).
Output: one row per plot and flight, one column per index_stat.
"""
import csv
import os
import re

import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()

# ---------------------------------------------------------------- settings
BASE = "/.../.../Drone_MS_Phenotyping/"
OUT_FILE = BASE + "5_Results/1_Zonal_Stats/index_zonalstat.csv"

# one entry per flight: orthomosaic, plot polygons and the NDVI threshold
FLIGHTS = {
    "F1": {"raster": BASE + "3_Orthomosaics/MS_F1_90ft.tif",
           "plots": BASE + "4_Plot_Polygons/MS_plots_F1.gpkg", "ndvi_threshold": 0.13},
    "F2": {"raster": BASE + "3_Orthomosaics/MS_F2_90ft.tif",
           "plots": BASE + "4_Plot_Polygons/MS_plots_F2.gpkg", "ndvi_threshold": 0.13},
    "F3": {"raster": BASE + "3_Orthomosaics/MS_F3_90ft.tif",
           "plots": BASE + "4_Plot_Polygons/MS_plots_F3.gpkg", "ndvi_threshold": 0.13},
    "F4": {"raster": BASE + "3_Orthomosaics/MS_F4_90ft.tif",
           "plots": BASE + "4_Plot_Polygons/MS_plots_F4.gpkg", "ndvi_threshold": 0.13},
}

PLOT_LAYER = "plots"        # table name inside the GeoPackage
ID_FIELD = "plot_id"        # text field with the plot ID (001, 002, 001a, 001b ...)
BAND_INDEX = {"B": 1, "G": 2, "R": 3, "RE": 4, "NIR": 5}   # band order of the orthomosaic
REFLECTANCE_SCALE = 32768   # 16-bit values / 32768 = reflectance; use 1 if already 0-1
SHRINK_PX = 1               # shrink each polygon inward by this many pixels
STATS = ("sum", "mean", "median", "std", "variance", "min", "max", "range")   # count = px_count
# -------------------------------------------------------------------------

INDEX_NAMES = ["NRI", "NGI", "NBI", "NDVI", "ENDVI", "CVI", "EVI", "ExG", "GNDVI",
               "MEVI", "MSR", "NDRE", "SAVI", "OSAVI", "RVI", "LCI", "RECI",
               "NCARI", "RENDVI", "GBNDVI", "NIRENDVI"]
FEATURES = list(BAND_INDEX) + INDEX_NAMES


def plot_no(x):
    """'26HS001a' -> '001'. Sub-plots a and b get the number of their plot."""
    m = re.search(r"(\d+)\s*[abAB]?\s*$", str(x))
    if not m:
        raise ValueError(f"Cannot read a plot number from '{x}'")
    return m.group(1).zfill(3)


def compute_features(b):
    """b: dict of reflectance arrays B, G, R, RE, NIR. Equations follow Table 3 of Li et al. 2025."""
    B, G, R, RE, NIR = b["B"], b["G"], b["R"], b["RE"], b["NIR"]
    s = R + G + B
    with np.errstate(divide="ignore", invalid="ignore"):
        f = {
            "B": B, "G": G, "R": R, "RE": RE, "NIR": NIR,
            "NRI": R / s, "NGI": G / s, "NBI": B / s,
            "NDVI": (NIR - R) / (NIR + R),
            "ENDVI": (RE + G - 2 * B) / (RE + G + 2 * B),
            "CVI": NIR * R / G ** 2,
            "EVI": 2.5 * (NIR - R) / (NIR + 6 * R - 7.5 * B + 1),
            "ExG": (2 * G - R - B) / s,
            "GNDVI": (NIR - G) / (NIR + G),
            "MEVI": 2.5 * (NIR - RE) / (NIR + 6 * RE - 7.5 * G + 1),
            "MSR": (NIR / R - 1) / np.sqrt(NIR / R + 1),
            "NDRE": (NIR - RE) / (NIR + RE),
            "SAVI": 1.5 * (NIR - R) / (NIR + R + 0.5),
            "OSAVI": (NIR - R) / (NIR + R + 0.16),
            "RVI": NIR / R,
            "LCI": (NIR - RE) / (NIR + R),
            "RECI": NIR / RE - 1,
            "NCARI": (RE - R) - 0.2 * (RE + R),
            "RENDVI": (RE - R) / (RE + R),
            "GBNDVI": (NIR - (G + B)) / (NIR + (G + B)),
            "NIRENDVI": ((NIR + RE) / 2 - R) / ((NIR + RE) / 2 + R),
        }
    return f


def memory_vector():
    """In-memory vector data source (the driver is called MEM in new GDAL, Memory in older)."""
    for name in ("MEM", "Memory"):
        drv = ogr.GetDriverByName(name)
        if drv is not None:
            try:
                ds = drv.CreateDataSource("tmp")
            except Exception:
                ds = None
            if ds is not None:
                return ds
    raise RuntimeError("No in-memory vector driver found in this GDAL build")


def burn_polygon(geom, ds, srs, xoff, yoff, w, h):
    """Boolean array (h, w): True for pixels whose center lies inside the polygon."""
    gt = ds.GetGeoTransform()
    mem = gdal.GetDriverByName("MEM").Create("", w, h, 1, gdal.GDT_Byte)
    mem.SetGeoTransform((gt[0] + xoff * gt[1], gt[1], 0, gt[3] + yoff * gt[5], 0, gt[5]))
    mem.SetProjection(ds.GetProjection())
    vds = memory_vector()
    lyr = vds.CreateLayer("p", srs=srs, geom_type=ogr.wkbPolygon)
    feat = ogr.Feature(lyr.GetLayerDefn())
    feat.SetGeometry(geom)
    lyr.CreateFeature(feat)
    gdal.RasterizeLayer(mem, [1], lyr, burn_values=[1])
    return mem.ReadAsArray().astype(bool)


# same definitions as the QGIS Zonal Statistics tool (std and variance are population values)
STAT_FUNCS = {
    "sum": lambda c: c.sum(),
    "mean": lambda c: c.mean(),
    "median": lambda c: np.median(c),
    "std": lambda c: c.std(),
    "variance": lambda c: c.var(),
    "min": lambda c: c.min(),
    "max": lambda c: c.max(),
    "range": lambda c: c.max() - c.min(),
}


def run_flight(flight, cfg):
    ds = gdal.Open(cfg["raster"])
    gt = ds.GetGeoTransform()
    if gt[2] != 0 or gt[4] != 0:
        raise ValueError("The orthomosaic must be north-up (no rotation in the geotransform)")
    nx, ny = ds.RasterXSize, ds.RasterYSize
    thr = cfg["ndvi_threshold"]

    src = ogr.Open(cfg["plots"])
    lyr = src.GetLayerByName(PLOT_LAYER)
    srs = lyr.GetSpatialRef()
    r_srs = osr.SpatialReference(wkt=ds.GetProjection())
    if srs is None or not r_srs.IsSame(srs):
        print(f"[{flight}] WARNING: polygon and raster CRS differ. Set both to the same projected CRS.")

    shrink = SHRINK_PX * abs(gt[1])
    band_ids = list(BAND_INDEX.values())
    pixels, plot_px = {}, {}

    lyr.ResetReading()
    for feat in lyr:
        pid = plot_no(feat.GetField(ID_FIELD))
        geom = feat.GetGeometryRef().Clone()
        if shrink:
            geom = geom.Buffer(-shrink)
        if geom is None or geom.IsEmpty():
            print(f"[{flight}] plot {pid}: polygon is empty after shrinking, skipped")
            continue
        x0, x1, y0, y1 = geom.GetEnvelope()
        xoff = max(int(np.floor((x0 - gt[0]) / gt[1])), 0)
        xend = min(int(np.ceil((x1 - gt[0]) / gt[1])), nx)
        yoff = max(int(np.floor((y1 - gt[3]) / gt[5])), 0)
        yend = min(int(np.ceil((y0 - gt[3]) / gt[5])), ny)
        w, h = xend - xoff, yend - yoff
        if w <= 0 or h <= 0:
            print(f"[{flight}] plot {pid}: polygon is outside the raster, skipped")
            continue

        arr = ds.ReadAsArray(xoff, yoff, w, h).astype("float32")      # (bands, h, w)
        inside = burn_polygon(geom, ds, srs, xoff, yoff, w, h)
        plot_px[pid] = plot_px.get(pid, 0) + int(inside.sum())

        bands = {k: arr[i - 1] / REFLECTANCE_SCALE for k, i in BAND_INDEX.items()}
        valid = inside & np.all(arr[[i - 1 for i in band_ids]] > 0, axis=0)   # 0 = outside the mosaic
        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi = (bands["NIR"] - bands["R"]) / (bands["NIR"] + bands["R"])
        keep = valid & (ndvi > thr) & (bands["G"] > bands["B"])

        feats = compute_features(bands)
        vals = np.column_stack([feats[k][keep] for k in FEATURES])
        vals = vals[np.isfinite(vals).all(axis=1)]
        pixels.setdefault(pid, []).append(vals)

    rows = []
    for pid in sorted(plot_px):
        v = np.vstack(pixels[pid]).astype("float64") if pid in pixels else np.empty((0, len(FEATURES)))
        row = {"plot_no": pid, "Flight": flight, "plot_px": plot_px[pid], "px_count": len(v)}
        for j, name in enumerate(FEATURES):
            col = v[:, j]
            for st in STATS:
                row[f"{name}_{st}"] = STAT_FUNCS[st](col) if len(col) else np.nan
        rows.append(row)
    print(f"[{flight}] {len(rows)} plots, NDVI threshold {thr}")
    return rows


def main():
    columns = ["plot_no", "Flight", "plot_px", "px_count"] + \
              [f"{n}_{s}" for n in FEATURES for s in STATS]
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    with open(OUT_FILE, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for flight, cfg in FLIGHTS.items():
            writer.writerows(run_flight(flight, cfg))
    print("Written:", OUT_FILE)


main()
