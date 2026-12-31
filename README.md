# Drone Multispectral Phenotyping Workflow

Scripts for a UAV multispectral analysis, from orthomosaics and plot polygons to plot-level vegetation indices, SPAD decay rate and heat-tolerance classification. Plant pixels are separated from soil, mulch, shadow and blue marker lines with an NDVI and Green-versus-Blue mask. All vegetation indices are calculated per pixel, and eight statistics (sum, mean, median, standard deviation, variance, min, max, range) are written per plot. The analysis follows Li et al. (2025), *Smart Agricultural Technology* 11, 100996. In this repository, we used tomato heat stress tolerance as an example (about 250 genotypes, 516 plots, 4 flights, MicaSense five-band camera at 90 ft).

The workflow runs in two places:

| Where | What runs there |
| --- | --- |
| Field and Agisoft Metashape | Steps 1 and 2 (image collection and orthomosaics, by hand) |
| QGIS | Step 3 (plot polygons, by hand) and Step 4 (`1_Zonal_Stats_QGIS.py`, in the QGIS Python console) |
| VS Code | Every other Python script: Steps 5 to 8 |

Three tables go into the analysis: `index_zonalstat.csv` (made in Step 4), `spad.csv` (turned into `spad_decay.csv` in Step 5) and `heatsetindex.csv` (fruit set ratio, 0 to 1). Step 6 merges them.

Author: [Md. Jahid Hasan Jone](https://sites.google.com/view/jone-mjh/)

## Workflow

| Step | Script | What it does |
| --- | --- | --- |
| 1 | Drone, by hand | Collects the images in the field |
| 2 | Agisoft Metashape, by hand | Builds a GCP-corrected orthomosaic for each flight |
| 3 | QGIS, by hand | Draws one polygon per plot on the flight 1 orthomosaic, then copies and adjusts the polygons for flights 2 to 4 |
| 4 | `1_Zonal_Stats_QGIS.py` | Shrinks each polygon, keeps plant pixels (NDVI and Green above Blue), calculates 5 bands and 21 indices per pixel, and writes 8 statistics per plot and flight to `index_zonalstat.csv` |
| 5 | `2_SPAD_Decay.py` | Calculates the SPAD decay rate (SDR) of each flight against flight 1 for every plot |
| 6 | `3_Merge_Tables.py` | Merges the three tables, calculates the change rate of every feature statistic from flight 1 (SIVR) and assigns sensitive, moderate and tolerant classes from the heat set index |
| 7 | `4_Figures_and_Tests.py` | SPAD and SDR by class (violin plots), reflectance curves, correlation heat maps, Kruskal-Wallis and pairwise tests |
| 8 | `5_Classification.py` | Uses the plot mean of each feature by default (other statistics can be compared on the training data), then runs DT, RF, SVM and LR classifiers with grid search and recursive feature elimination; overall accuracy, kappa and confusion matrices |

## Requirements

### Agisoft Metashape (Step 2)

Agisoft Metashape Professional 2.x (licensed). Used to build the GCP-corrected orthomosaics.

### QGIS (Steps 3 and 4)

QGIS 4.4.0. It ships with Python, numpy and GDAL, so nothing needs to be installed for `1_Zonal_Stats_QGIS.py`.

### Python (VS Code, on your computer)

Python 3.9 or newer, with the Python extension in VS Code. Steps 5 to 8 need:

```bash
pip install pandas numpy scipy matplotlib seaborn scikit-learn
```

## Folder structure

Create one project folder named `Drone_MS_Phenotyping` (the placeholder paths in the scripts use this spelling). Everything (scripts, input tables, orthomosaics, polygons, results) lives inside it.

```
Drone_MS_Phenotyping/
├── 1_Codes/
│   ├── 1_Zonal_Stats_QGIS.py
│   ├── 2_SPAD_Decay.py
│   ├── 3_Merge_Tables.py
│   ├── 4_Figures_and_Tests.py
│   └── 5_Classification.py
├── 2_Input/
│   ├── spad.csv
│   ├── heatsetindex.csv
│   └── plot_meta.csv
├── 3_Orthomosaics/
│   ├── MS_F1_90ft.tif
│   ├── MS_F2_90ft.tif
│   ├── MS_F3_90ft.tif
│   └── MS_F4_90ft.tif
├── 4_Plot_Polygons/
│   ├── MS_F1_NDVI.tif
│   ├── MS_F2_NDVI.tif
│   ├── MS_F3_NDVI.tif
│   ├── MS_F4_NDVI.tif
│   ├── MS_F1_90ft.qgz
│   ├── MS_F2_90ft.qgz
│   ├── MS_F3_90ft.qgz
│   ├── MS_F4_90ft.qgz
│   ├── MS_plots_F1.gpkg
│   ├── MS_plots_F2.gpkg
│   ├── MS_plots_F3.gpkg
│   └── MS_plots_F4.gpkg
└── 5_Results/
    ├── 1_Zonal_Stats/         (index_zonalstat.csv)
    ├── 2_SPAD_Decay/          (spad_decay.csv)
    ├── 3_Merged/              (model_data.csv)
    ├── 4_Figures_and_Tests/
    │   ├── fig_spad_sdr_by_class.png
    │   ├── fig_reflectance.png
    │   ├── fig_correlations.png
    │   └── tests.csv
    └── 5_Classification/
        ├── fig7_RFE.png
        ├── fig8_confusion.png
        ├── fig9_OA_kappa.png
        ├── table4_selected_features.csv
        ├── model_results.csv
        ├── confusion_metrics.csv
        ├── rfe_scores.csv
        └── stat_selection.csv   (only if STATS_USED = None)
```

To create all the folders at once, run this once from the directory where you want the project:

```bash
mkdir -p Drone_MS_Phenotyping/{1_Codes,2_Input,3_Orthomosaics,4_Plot_Polygons} \
         Drone_MS_Phenotyping/5_Results/{1_Zonal_Stats,2_SPAD_Decay,3_Merged,4_Figures_and_Tests,5_Classification}
```

The orthomosaics are the GCP-corrected GeoTIFFs from Metashape: 5 bands, 16-bit, no alpha band. The empty area around the mosaic can be filled with 0 or with 65535 (the maximum of the 16-bit range), depending on the export. The script treats both values as empty, in every band. A fill of 65535 shows up as a spike at NDVI 0 in the NDVI histogram, because NIR and Red are equal there.

## Step 1: Drone image collection

Drone: DJI Matrice 350 RTK. Camera: MicaSense RedEdge-P (five multispectral bands and one panchromatic band). Flight app: DJI Pilot 2.

We flew at 4, 6, 8 and 10 weeks after transplanting (flights F1 to F4). Each date included RGB images at 60 ft and 90 ft, thermal images at 90 ft and multispectral (MS) images at 90 ft. The steps below are for the MS flight.

**Before the flight**

1. Check the weather. Fly in low wind and steady light (clear sky or even cloud).
2. Charge the drone, controller and camera batteries. Put an empty memory card in the camera.
3. Place 4 ground control points (GCPs), one at each corner of the field.
4. Record the coordinates of each GCP in UTM 17N (EPSG:32617) and save them as `gcp.csv` with the columns `label, easting, northing, altitude`. Keep the GCPs in the same places for all flights.

**Camera setup**

5. Mount the MicaSense camera on the drone and power it on.
6. On a phone or laptop, connect to the camera's Wi-Fi and open `192.168.10.254` in a browser.
7. Open the settings. Choose automatic capture in overlap mode, set the overlap to 80% and the target altitude to the flight altitude (90 ft), and save.
8. Place the reflectance panel flat on the ground. Hold the drone about 1 m above it without casting a shadow on it, and capture the panel image.

**Flight plan (DJI Pilot 2)**

9. Power on the controller and the drone, then open **DJI Pilot 2**.
10. Tap **Flight Route** >> **+** >> **Create a Route** >> **Area Route**.
11. Tap the map to mark the corners of the flight area. Include all 4 GCPs and leave a margin outside the plots. Tap the checkmark.
12. Select the aircraft (Matrice 350 RTK). For the camera, select **Custom Camera** and enter the values from your sensor's integration guide. For the RedEdge-P multispectral bands: sensor 5.02 x 3.75 mm, image 1456 x 1088 pixels, focal length 5.5 mm.
13. Set **Route Altitude** to 27.4 m (90 ft) above the takeoff point.
14. Open **Advanced Settings** and set front overlap to 80% and side overlap to 75%.
15. Tap **Save**.

**Flight**

16. Check the battery, GPS and RTK status.
17. Open the saved route, tap the start (play) button, go through the checklist and start the flight.
18. After landing, open the camera's memory card and check that the images are sharp and cover the whole field.
19. Copy the images to a folder named by flight, for example `F1_MS_90ft`. Include the panel images.

## Step 2: GCP-corrected orthomosaics (Agisoft Metashape)

These steps use Metashape Professional 2.x. Do them once for each flight.

**Add and calibrate the photos**

1. Open Metashape >> File >> Save As >> `MS_F1_90ft.psx`.
2. Workflow >> Add Photos >> open the `F1_MS_90ft` folder >> select the files of the five multispectral bands (names ending `_1` to `_5`) >> Open >> Multi-camera system >> OK. Leave out the panchromatic files (`_6`).
3. Tools >> Calibrate Reflectance >> Locate Panels. Click Select Panel and load or type the reflectance values of your panel for each band. Check Use reflectance panels. Check Use sun sensor if the camera had a light sensor. Click OK.
4. Workflow >> Align Photos >> Accuracy: High >> check Generic preselection and Reference preselection >> OK.

**Add the GCPs**

5. Open the Reference pane (View >> Reference) and click Import Reference. Select `gcp.csv`.
6. Choose WGS 84 / UTM zone 17N (EPSG:32617). Match the columns to label, easting, northing and altitude >> OK. Click **Yes to All** when asked to create new markers.
7. In the Reference pane, right-click a GCP >> Filter Photos by Markers.
8. Double-click a photo and drag the marker to the center of the GCP. The flag turns green. Do this in at least 5 photos for each GCP.
9. Repeat steps 7 and 8 for all GCPs.
10. In the Reference pane, select all cameras >> right-click >> Uncheck. Keep the GCPs checked.
11. Click Optimize Cameras (wand icon) >> keep the default settings >> OK.
12. Check the marker error at the bottom of the Reference pane. If one GCP has a much larger error than the others, correct its marker position and optimize again.

**Build and export**

13. Workflow >> Build Point Cloud >> Quality: Medium >> Depth filtering: Mild >> OK.
14. Workflow >> Build DEM >> Source data: Point cloud >> CRS: WGS 84 / UTM zone 17N (EPSG:32617) >> OK.
15. Workflow >> Build Orthomosaic >> Surface: DEM >> Blending mode: Mosaic >> check Enable hole filling >> OK.
16. File >> Export >> Export Orthomosaic >> Export JPEG/TIFF/PNG. Set CRS to EPSG:32617 and Raster transform to None. Uncheck Write alpha channel >> Export. Save as `3_Orthomosaics/MS_F1_90ft.tif`.
17. Repeat for flights 2 to 4 (`MS_F2_90ft.tif`, `MS_F3_90ft.tif`, `MS_F4_90ft.tif`).

## Before you run anything

**File paths.** Every script has one `BASE` line near the top that starts with the placeholder `/.../.../Drone_MS_Phenotyping/`. Replace `/.../.../` with the folder that holds your `Drone_MS_Phenotyping` project folder. In VS Code, open the `1_Codes` folder, press `Ctrl+Shift+H` (Replace in Files), search for `/.../.../Drone_MS_Phenotyping`, and replace it with your path. Use forward slashes on Windows (for example `D:/Drone_MS_Phenotyping`). In QGIS, edit the `BASE` line of `1_Zonal_Stats_QGIS.py` in the script editor.

**Settings at the top of each script.** Check these before running:

| Script | Setting | Default |
| --- | --- | --- |
| `1_Zonal_Stats_QGIS.py` | `FLIGHTS`: orthomosaic, polygon file and NDVI threshold of each flight | threshold 0.13 |
| | `BAND_INDEX`: band order of the orthomosaic | B, G, R, RE, NIR = bands 1 to 5 |
| | `REFLECTANCE_SCALE` | 32768 (use 1 if the bands are already 0 to 1) |
| | `SHRINK_PX`: inward shrink of each polygon | 1 pixel |
| | `STATS`: statistics written per feature | sum, mean, median, std, variance, min, max, range |
| `2_SPAD_Decay.py` | column names of `spad.csv`, `BASELINE` | `Plot_ID`, `Flight`, `n_plants`, `SPAD`; `F1` |
| `3_Merge_Tables.py` | column names of `heatsetindex.csv` and `plot_meta.csv`, `BASELINE`, `MIN_PX` | `Plot`, `Heat_Set_Index`; `Plot_ID`, `Genotype`; `F1`; 50 |
| `4_Figures_and_Tests.py` | `STAT`, `BASELINE`, `CLASSES` | `mean`; `F1`; sensitive, moderate, tolerant |
| `5_Classification.py` | `FLIGHTS`, `FLIGHT_LABELS`, `STATS_USED`, `STAT_SETS`, `MIN_GAIN`, `SELECT_REPEATS`, `SEEDS` | F2 to F4; F2 to F4; `["mean"]`; 9 sets; 0.02; 3; one seed |

## Name your plots and tables correctly

Plots are numbered 001 to 516. In QGIS, a plot that has to be drawn as two polygons gets a letter, for example `001a` and `001b`. In the field, such a plot was measured as one plot, so `spad.csv` and `heatsetindex.csv` have one row for `001` (one SPAD value, the total number of plants, one heat set index). Write the plot ID the same way in the `plot_id` field of the QGIS polygons, in `spad.csv` and in `heatsetindex.csv`. A prefix such as `26HS001` is fine. The scripts keep the number at the end of the ID (`26HS001a` becomes `001`), so a trailing `a` or `b` joins the polygon to its plot in the field tables.

Every output has one row per plot (or per plot and flight). In Step 4 the pixels of `001a` and `001b` are pooled into one set, so a larger polygon counts for more, and the statistics are calculated on the pooled pixels. Nothing else needs to be combined by hand.

If your field sheets also list the sub-plots as separate rows, Steps 5 and 6 merge them: SPAD as a mean weighted by `n_plants`, `n_plants` as a sum, and the heat set index as a mean.

The input tables:

| File | Columns | Notes |
| --- | --- | --- |
| `spad.csv` | `Plot_ID`, `Flight`, `n_plants`, `SPAD` | One row per plot and flight; flights written `F1` to `F4` |
| `heatsetindex.csv` | `Plot`, `Heat_Set_Index` | Fruit set ratio, 0 to 1; higher means more heat tolerant |
| `plot_meta.csv` (optional) | `Plot_ID`, `Genotype` | Needed if a genotype has more than one plot; see Step 8 |

## Step 3: Orthomosaics and plot polygons (QGIS)

The band order of the MicaSense camera as exported by Metashape is Blue, Green, Red, RedEdge, NIR (bands 1 to 5). Confirm it once with Identify Features on a healthy leaf: NIR is the highest value and RedEdge sits between Red and NIR.

**Flight 1**

1. Project >> New >> Save As `4_Plot_Polygons/MS_F1_90ft.qgz`.
2. Layer >> Add Layer >> Add Raster Layer >> `3_Orthomosaics/MS_F1_90ft.tif`. Double-click the layer >> Information: check the CRS and pixel size. The CRS must be projected in meters (for NC, UTM 17N, EPSG:32617). Set the project CRS to the same one with the CRS button at the bottom right.
3. For a color view in which plants stand out: Layer Properties >> Symbology >> Render type: Multiband color >> Red band 3, Green band 5 (NIR), Blue band 1 (for a true natural-color view use Green band 2) >> Min/Max: Cumulative count cut, 2 to 98% >> Apply.
4. Type an angle (for example `27`) in the Rotation box of the status bar so the plot rows run straight across the screen. This changes only the view.
5. Layer >> Create Layer >> New GeoPackage Layer. Database: `4_Plot_Polygons/MS_plots_F1.gpkg`. Table name: `plots`. Geometry type: Polygon. CRS: same as the project. New field: `plot_id`, Text >> Add to Fields List >> OK.
6. Select `plots` >> click the pencil (Toggle Editing). View >> Toolbars >> check Shape Digitizing Toolbar. Choose Rectangle from 3 points (distance) and draw each plot in three clicks: one corner, the other end of that side along the row, then a point on the far side. Enter the `plot_id` (`001`, `002`, `003a`, `003b`) in the form.
7. After the first polygon, select `plots` >> F7 (Layer Styling): Symbology: Single symbol >> Fill: Simple Line >> Color: red. Labels: Single Labels >> Value: `plot_id` >> size 30, red, Bold >> Buffer: Draw text buffer. This lets you check the other plots against the image.
8. To correct a polygon: Edit >> Edit Geometry >> Vertex Tool (drag a corner), Move Feature(s) or Rotate Feature(s). Check every plot against the image. Click the pencil >> Save, then Project >> Save.

**Flights 2 to 4** (repeat for each)

9. In `4_Plot_Polygons/`, copy `MS_plots_F1.gpkg` and rename the copy `MS_plots_F2.gpkg`.
10. Project >> New >> Save As `MS_F2_90ft.qgz`. Add the flight 2 orthomosaic and set the CRS as in step 2.
11. Do not create a new layer. Layer >> Add Layer >> Add Vector Layer >> `MS_plots_F2.gpkg` >> Add. Rename the layer to `plots` and style it (right-click `plots` in the flight 1 project >> Styles >> Copy Style >> All Style Categories, then Paste Style here).
12. Move the boundaries onto the new orthomosaic with the Vertex Tool. Do not delete or redraw polygons and do not change `plot_id`. Save the edits and the project.

## Step 4: Plant mask and zonal statistics (`1_Zonal_Stats_QGIS.py`)

### Choose the NDVI threshold for each flight

Do this once per flight before running the script.

1. Raster >> Raster Calculator. Output layer: `4_Plot_Polygons/MS_F1_NDVI.tif`, format GeoTIFF. Click `MS_F1_90ft@1` in the Raster Bands list, then Selected Layer Extent. Expression:

   ```
   ("MS_F1_90ft@5" - "MS_F1_90ft@3") / ("MS_F1_90ft@5" + "MS_F1_90ft@3")
   ```

2. Click Identify Features, set Mode: Current layer, select `MS_F1_NDVI`, and read about 10 pixels of each kind: leaf in the middle of a plant, leaf at a plant edge, white mulch, bare soil, shadow. Look at pixels from several plots.
3. Preview a threshold: drag `MS_F1_NDVI` above the orthomosaic >> Layer Properties >> Symbology >> Singleband pseudocolor >> Interpolation: Discrete. Use the green + button to make two rows: Value `0.13` with Opacity 0%, and Value `inf` in red at 60% opacity. Pixels at or below the first value turn transparent and the kept pixels show in red over the image. Change the first value and compare.
4. Write the chosen value into `ndvi_threshold` of that flight in `FLIGHTS`.

The threshold has to sit above the highest value of soil, mulch and shadow and below the clean-leaf values. The script default is 0.13. Confirm in the preview that soil, mulch and shadow are not kept at the value you choose. Use the same value in every flight unless an image clearly needs another one: senescing leaves have a lower NDVI, and a higher threshold in later flights would remove the leaves of the sensitive genotypes.

The Green-above-Blue rule in the script removes the blue marker lines (we used to separate plots from each other), which have Blue above Green. Check this with Identify Features on a few pixels of a line in the orthomosaic.

### Run the script

In QGIS: Plugins >> Python Console >> Show Editor (the notepad icon) >> Open Script >> `1_Zonal_Stats_QGIS.py` >> Run Script.

For every flight, the script:

- reads `3_Orthomosaics/MS_<flight>_90ft.tif` and the `plots` table of `4_Plot_Polygons/MS_plots_<flight>.gpkg`,
- shrinks each polygon inward by one pixel,
- keeps the pixels with NDVI above the threshold **and** Green above Blue,
- calculates the 5 bands and 21 indices for every kept pixel (NRI, NGI, NBI, NDVI, ENDVI, CVI, EVI, ExG, GNDVI, MEVI, MSR, NDRE, SAVI, OSAVI, RVI, LCI, RECI, NCARI, RENDVI, GBNDVI, NIRENDVI),
- writes the statistics in `STATS` for each feature per plot, pooling the pixels of sub-plots.

Writes `5_Results/1_Zonal_Stats/index_zonalstat.csv`: one row per plot and flight, with `plot_no`, `Flight`, `plot_px` (pixels in the shrunken polygons), `px_count` (kept plant pixels) and one column per feature and statistic (`NDVI_mean`, `NDVI_median`, `NDVI_std`, ...). The `px_count` divided by `plot_px` is the canopy cover.

The statistics are `sum`, `mean`, `median`, `std`, `variance`, `min`, `max` and `range`. The count is the `px_count` column, because every feature of a plot has the same pixels. They follow the definitions of the QGIS Zonal Statistics tool, so `std` and `variance` are population values. Steps 5 to 7 use the `mean`. Step 8 also uses the `mean` by default and can compare other statistics if `STATS_USED = None`.

### Check that the orthomosaic is calibrated to reflectance

The ratio indices (NDVI, NDRE, GNDVI, RVI, CVI, ...) give the same result on raw or on calibrated values. The band values themselves, and EVI, MEVI, SAVI, OSAVI and NCARI, are only meaningful (and comparable between flights) on reflectance. If the mosaic was calibrated in Metashape and exported as 16-bit integers, 32768 equals a reflectance of 1 and the default `REFLECTANCE_SCALE = 32768` turns the bands into reflectance inside the script. Check this for every orthomosaic:

1. **Data type.** In QGIS, double-click the orthomosaic >> Information. A calibrated mosaic is either Float32 with values from 0 to about 1 (`REFLECTANCE_SCALE = 1`), or UInt16 with 32768 meaning reflectance 1.0 (`REFLECTANCE_SCALE = 32768`).
2. **Value range.** Paste this into the QGIS Python console (Plugins >> Python Console), with the path of your orthomosaic. It skips the empty area (0 or 65535) and prints the 0.1, 1, 50, 99 and 99.9 percentiles of each band:

   ```python
   from osgeo import gdal
   import numpy as np
   ds = gdal.Open("C:/.../Drone_MS_Phenotyping/3_Orthomosaics/MS_F1_90ft.tif")
   for i, name in enumerate(["B", "G", "R", "RE", "NIR"], start=1):
       a = ds.GetRasterBand(i).ReadAsArray(buf_xsize=ds.RasterXSize // 8, buf_ysize=ds.RasterYSize // 8).astype("float32")
       fill = 100 * (a >= 65535).mean()
       a = a[(a > 0) & (a < 65535)]
       print(name, [int(np.percentile(a, q)) for q in (0.1, 1, 50, 99, 99.9)], "fill (0 or 65535):", round(fill, 2), "%")
   ```

   If the 99.9th percentile is roughly 15000 to 40000 and similar in all five bands, the values fit reflectance stored with 32768 = 1.0 (the brightest surface in the field is white mulch, which reflects about 0.55 to 0.65). A 99.9th percentile near 60000, or very different ranges between the bands, points to raw digital numbers.
3. **Known surfaces.** Read a few pixels with Identify Features, divide by the scale and compare with what the surface should reflect: healthy leaf has Red below about 0.1, Green about 0.1 to 0.15 and NIR about 0.4 to 0.6; white mulch is high and nearly flat across the bands; bare soil rises from Blue to NIR.
4. **A reflectance panel in the mosaic.** If a panel is visible, its pixel values divided by the scale should match the reflectance printed on the panel's calibration sheet for each band.
5. **Same object in all flights.** Read about 20 white mulch pixels in each flight. With a working calibration they stay similar between flights. Large jumps between flights mean the illumination was not corrected.
6. **In Metashape.** Calibration is done with Tools >> Calibrate Reflectance (panels and/or the sun sensor) before the orthomosaic is built. Check the project or the processing notes for that step; a mosaic built without it has raw values.

If a mosaic is not calibrated, use only the ratio indices, leave out EVI, MEVI, SAVI, OSAVI and NCARI, and compare plots only within a flight. The reflectance panel was shot before the flight only, so changes in light during a flight are not corrected; state this as a limitation in the methods.

## Step 5: SPAD decay rate (`2_SPAD_Decay.py`)

Run `2_SPAD_Decay.py` in VS Code (open the file and use Run Python File, or run this in the VS Code terminal):

```bash
python 2_SPAD_Decay.py
```

Reads `2_Input/spad.csv`. For each plot and flight the SPAD decay rate is the percent change from flight 1 using the following equation:

```
SDR = (SPAD_flight - SPAD_F1) / SPAD_F1 * 100
```

A negative SDR is a decline, and SDR is 0 at flight 1. The script prints the plots that have no flight 1 SPAD.

Writes `5_Results/2_SPAD_Decay/spad_decay.csv` with `plot_no`, `Flight`, `n_plants`, `SPAD` and `SDR`.

## Step 6: Merge the three tables (`3_Merge_Tables.py`)

Run `3_Merge_Tables.py` in VS Code (open the file and use Run Python File, or run this in the VS Code terminal):

```bash
python 3_Merge_Tables.py
```

Reads `index_zonalstat.csv`, `spad_decay.csv`, `heatsetindex.csv` and `plot_meta.csv`. It:

- drops plot and flight rows with fewer than `MIN_PX` plant pixels,
- merges the tables on `plot_no` and `Flight`,
- calculates `<feature>_<stat>_SIVR`, the percent change of every feature statistic from flight 1 (equation 2 of Li et al. 2025), for example `NDVI_mean_SIVR`,
- assigns the classes from the heat set index: `sensitive` (0 to 0.4), `moderate` (above 0.4 to 0.7) and `tolerant` (above 0.7), per genotype if `plot_meta.csv` exists, otherwise per plot.

Writes `5_Results/3_Merged/model_data.csv`. The paper does not say how it assigned its three heat-tolerance types, so these cutoffs are our choice. Features close to zero or negative (NCARI most of all) give unstable percent changes, so look at the `_SIVR` columns before modeling. Changes of `std`, `variance` and `range` are only meaningful when the baseline value is not close to zero.

## Step 7: Figures and tests (`4_Figures_and_Tests.py`)

Run `4_Figures_and_Tests.py` in VS Code (open the file and use Run Python File, or run this in the VS Code terminal):

```bash
python 4_Figures_and_Tests.py
```

Reads `5_Results/3_Merged/model_data.csv`. Writes to `5_Results/4_Figures_and_Tests/`:

- `fig_spad_sdr_by_class.png`: violin plots of SPAD and SPAD decline rate (-SDR) by class and flight, with significance brackets (ns, p ≥ 0.05; \* p < 0.05; \*\* p < 0.01; Mann-Whitney, Holm-corrected within each flight)
- `fig_reflectance.png`: mean reflectance of the five bands by class and flight
- `fig_correlations.png`: correlation of every feature with SPAD, of every SIVR with SDR, and of every feature with the heat set index
- `tests.csv`: Kruskal-Wallis test per flight and pairwise Mann-Whitney tests with Holm correction

## Step 8: Classification (`5_Classification.py`)

Run `5_Classification.py` in VS Code (open the file and use Run Python File, or run this in the VS Code terminal):

```bash
python 5_Classification.py
```

Reads `5_Results/3_Merged/model_data.csv` and works in two parts.

**Part 1: zonal statistics.** By default the models use the `mean` (`STATS_USED = ["mean"]`), as in the paper. With `STATS_USED = None`, the script compares nine sets of statistics on the training genotypes only, separately for each trait, and uses the best one if it beats `mean` by more than `MIN_GAIN` kappa.

**Part 2: classification.** With the chosen statistics, the script classifies plots into the three classes with a decision tree (DT), random forest (RF), support vector machine (SVM) and logistic regression (LR), each with all features and after recursive feature elimination (RFE). It uses grid search with 10-fold cross-validation, and reports overall accuracy (OA) and kappa on the held-out 20% of genotypes.

One run does both inputs: the SPAD trait (band and index values on each flight, `SI`) and the SDR trait (their change from flight 1, `SIVR`), for flights 2 to 4. Both use the same plots and the same split. SPAD and SDR are not model inputs.

The split is by genotype. This needs `2_Input/plot_meta.csv` when a genotype has more than one plot. Without it, each plot counts as its own genotype and the accuracy is too high.

The full run takes a long time (the RF grid and RFE). To test the setup first, set `FLIGHTS = ["F2"]` in the script and shorten the RF grid. With one seed, the accuracy changes by several points from one split to another, so use `SEEDS = list(range(10))` for the numbers you report.

Writes to `5_Results/5_Classification/`:

- `fig7_RFE.png`: RFE cross-validation curves, SPAD trait (A to C) and SDR trait (D to F)
- `fig8_confusion.png`: confusion matrices for both traits, with all features and RFE features
- `fig9_OA_kappa.png`: OA and kappa for both traits, with all features and RFE features
- `table4_selected_features.csv`: features kept by RFE for each trait, flight and model
- `model_results.csv`: OA and kappa per trait, flight, model, feature set and seed
- `confusion_metrics.csv`: TP, FP, FN, TN, accuracy, precision, recall, specificity, F1, NPV, FPR, FNR, balanced accuracy and MCC for each class, with a macro average, overall accuracy and kappa; counts are summed over seeds
- `rfe_scores.csv`: cross-validation accuracy for every number of features
- `stat_selection.csv`: only if `STATS_USED = None`

## License

MIT. See `LICENSE`.
