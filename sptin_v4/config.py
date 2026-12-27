# sptin_v4/config.py
"""Every tunable number of SPTinVisualizer V4.0. Change values here only."""

import os

MODALITIES = ("airborne_lidar", "uav_photogrammetry")
# Where everything lives. On Colab (SPTIN_HOME unset): outputs in /content, caches on Drive.
# On any other machine set SPTIN_HOME to one folder: outputs go to <home>/out, caches to <home>/cache.
SPTIN_HOME = os.environ.get("SPTIN_HOME", "")
if SPTIN_HOME:
    OUT_ROOT = os.path.join(SPTIN_HOME, "out")
    CACHE_ROOT = os.path.join(SPTIN_HOME, "cache")
else:
    OUT_ROOT = "/content/sptin_out"
    CACHE_ROOT = "/content/drive/MyDrive/sptin_cache"
CACHE_ROOT = os.environ.get("SPTIN_CACHE", "") or CACHE_ROOT   # e.g. a local folder, to keep big caches off Drive

# ---------- general ----------
CHUNK_POINTS = 2_000_000
GRID_RES_M = 0.25
SCORE_CLIP = 4.0
PROB_EPS = 1e-4
SEED = 0

# ---------- units ----------
ASSUME_METRES_IF_NO_CRS = True

# ---------- grid ----------
GRID_RES_MIN_M = 0.25
GRID_RES_MAX_M = 1.0
GRID_TARGET_PTS_PER_CELL = 4.0
ROUGH_VOXEL_FACTOR = 0.6          # voxel = clip(factor * grid res, ROUGH_VOXEL_M, 0.5)

# ---------- class codes ----------
CLS_UNDECIDED = 0            # internal only, must never be written to a file
CLS_UNCLASSIFIED = 1
CLS_GROUND = 2
CLS_LOW_VEG = 3
CLS_MED_VEG = 4
CLS_HIGH_VEG = 5
CLS_BUILDING = 6
CLS_FENCE = 20
CLS_WIRE = 14                # ASPRS wire - conductor
CLS_TOWER = 15               # ASPRS transmission tower
CLS_POLE = 64                # no ASPRS code for poles; user-definable
CLS_BRIDGE = 17              # ASPRS bridge deck
ALLOWED_OUTPUT_CLASSES = (1, 2, 3, 4, 5, 6, 14, 15, 17, 20, 64)
LEGACY_CLASS_MAP = {64: 1}   # point formats 0-5 hold classes 0-31 only: what classes above 31 become there
VEG_LOW_MAX_HAG = 0.5
VEG_MED_MAX_HAG = 2.0
NOISE_LOW_HAG = -0.5         # non-ground points below this HAG become class 1

# ---------- ground ----------
USE_PROVIDER_GROUND = True
PROVIDER_GROUND_MIN_FRACTION = 0.05
# Aerial-data check (data_check.py): handheld / terrestrial / indoor scans are refused unless allowed
ALLOW_GROUND_BASED = False
AERIAL_CHECK = {"max_density": 1500.0, "layer_gap_m": 1.5, "layer_min_density": 300.0,
                "max_multilayer_share": 0.25}
REQUIRE_PDAL_GROUND = True        # stop if real PDAL SMRF did not run
GROUND_METHOD = "smrf"            # "smrf" (default) or "smrf_or_csf" (old V3.3 union: any roof either filter
                                  # gets wrong is lost -> big flat roofs in dense towns became ground)
PDAL_EXE = os.environ.get("SPTIN_PDAL_EXE", "")   # set -> ground via the PDAL command line (Windows viewer)
SCRATCH_DIR = os.environ.get("SPTIN_SCRATCH", "")  # temporary files (viewer job folder)
GROUND_CACHE_DIR = os.path.join(CACHE_ROOT, "ground")   # "" disables caching
SMRF_WINDOW_M = 60.0              # must exceed the widest building/roof block (PDAL guidance)
# SMRF only removes an object if it rises more than slope x window above its surroundings, so with the
# PDAL default slope 0.15 a 3 m roof block wider than ~20 m is never removed (Multan: joined roofs stayed
# ground). Slope is therefore chosen per file from the measured terrain steepness:
SMRF_SLOPE = "auto"               # or a number to force it
SMRF_SLOPE_FACTOR = 1.5           # slope = clip(factor * terrain_slope + margin, min, max)
                                  # -> Multan 0.037, Ouistreham 0.088, 12 % hill 0.20
SMRF_SLOPE_MARGIN = 0.02
SMRF_SLOPE_MIN = 0.03             # Multan sweep: 0.03 best of 0.15 / 0.08 / 0.05 / 0.03
SMRF_SLOPE_MAX = 0.30
# Drone data on a hill: two more SMRF runs with a small slope take roofs and bushes back out of the ground
# ... and small level islands of "ground" standing this much above the ground all around them (roof tops)
STEEP_GROUND = {"enabled": True, "min_terrain_slope": 0.12,
                "island_max_m2": 400.0, "island_min_m": 2.0, "island_look_m": 12.0, "island_min_lower": 0.95}
SMRF_THRESHOLD = 0.5
SMRF_SCALAR = 1.25               # extra height tolerance per unit of local slope (PDAL default 1.25)

# ---------- point features ----------
ROUGH_K = 20
PCA_K = 16                        # neighbours for normals / planarity / scattering (V3.3 default)
ROUGH_MIN_HAG = 0.3
ROUGH_VOXEL_M = 0.15
ROUGH_RIDGE = 1e-6
EXG_REF_GROUND_PCTL = 40.0        # greenness and texture are measured against the LESS green / LESS textured part of the ground

# ---------- rasters ----------
TOP_LAYER_M = 0.3            # points within this of a cell's highest point are its "top" points
DSM_HOLE_FILL_M = 0.6             # empty raster cells this close to real points take the nearest surface (not ground)
STEP_DROP_M = 1.5
STEP_SEARCH_CELLS = 3
STEP_SEARCH_M = 0.75              # replaces STEP_SEARCH_CELLS in code (keep the old key, stop using it)
PENETRATION_GAP_M = 1.5
PENETRATION_GAP_FRAC = 0.5        # penetration gap = clip(frac * cell height above ground, MIN, PENETRATION_GAP_M)
PENETRATION_GAP_MIN_M = 0.5
PENETRATION_WIN_M = 0.75          # the "top" a point is compared with is the highest point within this window
EXG_MAD_FLOOR = 0.02              # keeps exg_rel units comparable between sites
TEXTURE_MAD_FLOOR = 1.0
PLANE_WIN_M = 1.75                # window for the "smooth surface over ~2 m" measure (DSM local quadric residual)
MULTI_RETURN_WIN_M = 0.75         # neighbourhood for the local multi-return share
TEXTURE_WIN_M = 1.0
TEXTURE_MAX_RES_M = 0.35          # above this grid size, texture is not computed (abstains)

# ---------- map voter ----------
MAP_ENABLED = True
MAP_CACHE_DIR = os.path.join(CACHE_ROOT, "maps")
MAP_BBOX_MARGIN_M = 50.0
MAP_BUFFER_M = 1.0
MAP_MIN_BUILDINGS_IN_BBOX = 3
MAP_DOWNLOAD_TIMEOUT_S = 300
MAP_INSIDE_MIN_FRACTION = 0.5
MAP_INSIDE_SCORE = 2.0
MAP_OUTSIDE_SCORE = -0.7

# ---------- building candidates ----------
CAND_MIN_HAG = 1.0
CAND_MIN_AREA_M2 = 6.0
CAND_SPLIT_JUMP_M = 1.0
CAND_SMOOTH_MAX_ROUGH = {"airborne_lidar": 0.08, "uav_photogrammetry": 0.06}
CAND_ROUGH_REF_VOXEL_M = {"airborne_lidar": 0.15, "uav_photogrammetry": 0.27}   # roughness voxel the limits were tuned at
CAND_INTERIOR_ERODE_CELLS = 4
CAND_INTERIOR_ERODE_M = 1.0       # replaces CAND_INTERIOR_ERODE_CELLS in later phases
CAND_GROW_M = 0.5                 # used in Phase 4: candidates are grown back to the walls after seeding

# ---------- building voters ----------
# A ramp is (x0, x1, score_at_x0, score_at_x1) with x0 < x1. None means the voter abstains.
BUILDING_RAMPS = {
    "roughness": {"airborne_lidar": (0.02, 0.10, 2.0, -2.0),
                  "uav_photogrammetry": (0.02, 0.08, 1.0, -1.0)},
    "step_edge": {"airborne_lidar": (0.2, 0.6, -1.5, 1.5),
                  "uav_photogrammetry": (0.2, 0.6, -1.5, 1.5)},
    "penetration": {"airborne_lidar": (0.03, 0.20, 1.0, -3.0),
                    "uav_photogrammetry": None},
    "ndvi": {"airborne_lidar": (0.10, 0.40, 0.5, -3.0),
             "uav_photogrammetry": (0.10, 0.40, 0.5, -3.0)},
    "exg_rel": {"airborne_lidar": (2.0, 8.0, 0.3, -3.0),
                "uav_photogrammetry": (2.0, 8.0, 0.3, -3.0)},
    "planarity": {"airborne_lidar": (0.045, 0.10, 1.0, -2.5),
                  "uav_photogrammetry": (0.045, 0.10, 1.0, -2.5)},
    "min_width": {"airborne_lidar": (1.2, 2.0, -3.0, 0.0),
                  "uav_photogrammetry": (1.2, 2.0, -3.0, 0.0)},
    "texture": {"airborne_lidar": (2.0, 6.0, 0.3, -1.0),
                "uav_photogrammetry": (2.0, 6.0, 0.3, -1.0)},
    # 3D point tests (point_geometry.py). Ouistreham crop: flat roofs 0.8-1.0 / 1-3 deg,
    # pitched roofs 0.57-0.70 / 5-6.6 deg, trees and hedges mostly < 0.35 / 10-23 deg.
    "pt_flat": {"airborne_lidar": (0.35, 0.75, -2.0, 1.5),
                "uav_photogrammetry": (0.35, 0.75, -2.0, 1.5)},
    # outline right-angledness (candidates.rectilinearity_by_label): roofs 0.6-0.9, bushes 0.1-0.5
    "rectilin": {"airborne_lidar": (0.3, 0.7, -1.5, 1.0),
                 "uav_photogrammetry": (0.3, 0.7, -1.5, 1.0)},
    "pt_disp": {"airborne_lidar": (4.0, 12.0, 1.0, -2.5),
                "uav_photogrammetry": (5.0, 15.0, 1.0, -2.5)},
}
RIBBON_MAX_WIDTH_M = 2.5
RIBBON_MIN_ELONGATION = 8.0
RIBBON_MIN_THINNESS = 10.0       # area / width^2; real buildings in 3 test files max 3.7
RIBBON_THIN_MAX_WIDTH_M = 4.0     # curved/looped strips are measured wider at their corners
EDGE_FRAC_DIST_M = 1.5            # edge_frac = share of an object within 1.5 m of its own outline
RIBBON_EDGE_FRAC = 0.92           # strips 0.91-0.99; real buildings >= 60 m2 max 0.85 (3 test files)
RIBBON_EDGE_MIN_AREA_M2 = 60.0    # small houses are mostly "edge" too
RIBBON_EDGE_MIN_EXG = 2.0         # ... and the strip must look like a hedge (green or rough) or a wall top (thin)
RIBBON_EDGE_MIN_ROUGH = 0.04
RIBBON_EDGE_THIN_WIDTH_M = 1.5
VEHICLE = {
    "max_width_m": 3.3, "min_length_m": 3.5, "max_length_m": 19.0, "min_height_m": 1.3, "max_height_m": 4.5,
    "box_score": -1.0,                 # weak: hit 1 real tiny rooftop structure in Multan
    "long_min_length_m": 6.0,          # <= 3 m wide and >= 6 m long: trailers, containers, caravans
    "long_box_score": -3.0,            # no real building in the 3 test files has this shape
    "dales_ramp": (0.2, 0.6, 0.0, -3.0),   # DALES car+truck share over the object -> up to -3
}
RIBBON_SCORE = -3.0
BUILDING_WEIGHTS = {
    "roughness":   {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "step_edge":   {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    # off for buildings: the vegetation that becomes a building candidate is dense and trimmed (hedges,
    # shrubs), which the laser does not penetrate either; roofs show MORE points below their top (walls,
    # eaves). Report card AUC 0.49 Ouistreham / 0.42 Multan; on Sample PCD it gave every shrub +1.0.
    "penetration": {"airborne_lidar": 0.0, "uav_photogrammetry": 0.0},
    "green":       {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "planarity":   {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "min_width":   {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "ribbon":      {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "map":         {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "dales":       {"airborne_lidar": 0.6, "uav_photogrammetry": 0.3},
    "flair":       {"airborne_lidar": 0.3, "uav_photogrammetry": 0.4},
    "sam3":        {"airborne_lidar": 0.8, "uav_photogrammetry": 0.8},
    "texture":     {"airborne_lidar": 0.0, "uav_photogrammetry": 0.5},   # no separation measured on Ouistreham LiDAR colour
    "pt_flat":     {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "pt_disp":     {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "rectilin":    {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "vehicle_box": {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "vehicle_dales": {"airborne_lidar": 1.0, "uav_photogrammetry": 0.5},
}
# Per-file self-calibration of the noise-dependent building voters (building/calibrate.py)
CALIB = {
    "enabled": True,
    # roof anchors: clearly roofs by colour, size, outline and height
    "roof_max_exg": 1.5, "roof_min_area": 40.0, "roof_min_rectilin": 0.55, "roof_min_height": 2.5,
    # vegetation anchors: clearly green blobs
    "veg_min_exg": 6.0, "veg_max_rectilin": 0.5,
    "dales_roof_min": 0.5, "dales_veg_max": 0.3,   # when DALES exists it must not contradict an anchor
    "min_anchors": 4,
    "roof_quantile": 80,         # this file's clear roofs up to their 80th percentile must score fully as roofs
    "full_strength_sep": 2.0,    # voter at full strength when they are >= 2 spreads apart
    "min_strength": 0.25,
}

# Outline right-angledness only counts on objects big enough to have a real outline (in grid cells):
# vote x0 below MIN side cells, full strength at MIN + FULL side cells (side = sqrt(area) / cell size)
RECTILIN_MIN_SIDE_CELLS = 4.0
RECTILIN_FULL_SIDE_CELLS = 8.0

# Correlated "smooth flat top" voters: their combined POSITIVE vote is capped (building_engine)
SMOOTH_GROUP = ("roughness", "planarity", "pt_flat", "pt_disp")
SMOOTH_GROUP_MAX = 2.5               # dev truth: 2.5 fixes a green bush, no real building lost; full Ouistreham: 5 non-buildings rejected

# Does the data see INTO vegetation? (measured per file, building_engine.see_through_fraction)
SEE_THROUGH_DEPTH_M = 2.0
SEE_THROUGH_MIN = 0.04            # Ouistreham LiDAR 0.11, Multan drone 0.012
SOLID_SURFACE_PT_FLAT_FACTOR = 0.3
MULTI_RETURN_MIN_SHARE = 0.01     # > 1 % of points with several returns -> LiDAR, never "solid-surface"

# 3-way decision on the fused total (IGN-style): confirmed / refuted / uncertain.
# "unknown" = little evidence either way (sum of |votes| small); "contested" = strong votes that cancel.
DECIDE_CONFIRM = 1.5
DECIDE_REFUTE = -1.5
DECIDE_LOW_EVIDENCE = 3.0
# Point-level (3D) geometry tests per candidate (sptin_v4/building/point_geometry.py)
PT_GEOM = {
    "fit_k": 16,                       # neighbours for the local plane fit
    "fit_r_spacings": 4.0,             # fit radius = this many point spacings ...
    "fit_r_min": 0.5, "fit_r_max": 1.5,  # ... clipped to [min, max] metres
    "top_band_m": 0.3,                 # "top" points: within this of the cell's highest point
    # facet flatness: share of ~1.5 m patches whose points lie on one plane (inlier share >= min_inlier)
    "patch_r_m": {"airborne_lidar": 0.75, "uav_photogrammetry": 1.0},
    "patch_tol_m": {"airborne_lidar": 0.10, "uav_photogrammetry": 0.15},
    "patch_min_inlier": 0.8,
    "patch_query_spacing_m": 0.25,
    "min_patches": 8,
    "disp_r_m": {"airborne_lidar": 1.5, "uav_photogrammetry": 2.0},
    "disp_k": 40,
    "min_top_pts": 20,
    "wall_ring_m": 1.0, "wall_min_hag": 0.5, "wall_max_nz": 0.35,
}

BUILDING_PRIOR = -1.0             # a candidate needs total evidence > +1.0 (real roofs on Ouistreham: >= +1.7; shrubs: < +0.7)
UNCERTAIN_ABS_TOTAL = 1.0
CONFLICT_SCORE = 1.5

# ---------- building edge refinement ----------
# Phase 5: per-point building edges (building/edge_refine.py)
PHASE5 = {
    "hole_max_m2": 6.0,          # fill roof holes up to this (skylights, scan gaps) -- never courtyards
    "zone_out_m": 1.0,           # points considered up to 1 m outside the roof outline
    "min_hag_m": 0.3,            # below this a point is ground / ground flare
    "roof_min_hag_m": 1.0,       # points used to build the roof surface
    "roof_cell_quantile": 0.75,  # per-cell roof height = 75th pct of the lower layer (median sank at edges)
    "roof_smooth_m": 0.75,       # median window for the roof surface (1.25 m cut off pitched-roof ridges)
    "noise_interior_m": 1.0,     # roof noise measured >= 1 m inside the outline
    "roof_tol_min_m": 0.15,      # physical floor (tiles, corrugated metal, solar racks)
    "roof_tol_sigmas": 4.5,      # tolerance = max(floor, 4.5 x sigma_roof)
    "eave_out_m": 0.6,           # roof-height points up to 0.6 m outside the outline: eaves / gutters
    "green_exg": 6.0,            # exg_rel >= 6: vegetation colour
    "canopy_min_hag_m": 2.0,     # tree canopy outside the roof
    "branch_reach_m": 1.0,       # an above-roof blob within 1 m of outside canopy "reaches" it
    "branch_exg": 2.0, "branch_rough": 0.05, "branch_vote_share": 0.5,
    "branch_min_rise_m": 0.8,
    "float_gap_m": 0.5,          # above-roof blob whose lowest point is > tol + 0.5 m above the roof: floating    # roughness only marks a blob as branch if it rises >= 0.8 m (ridges: 0.2-0.5)
    "branch_green_share": 0.6,   # clearly green above-roof blob = vegetation even if it reaches nothing
    "wall_in_m": 1.0, "wall_out_m": 0.2,   # wall corridor: 1 m inside to 0.2 m outside the roof edge
    "wall_min_hag_m": 0.3, "wall_max_nz": 0.6,
    "skin_out_m": 1.0, "skin_min_hag_m": 0.4,   # drone sloped wall skins
    "skin_all_drone": True,      # wall skins on for all drone data without echoes (False: only below SEE_THROUGH_MIN)
}
# House parts the building step missed (sptin_v4/building/house_parts.py): drone data with trusted SPT only
HOUSE_PARTS = {"enabled": True, "min_hag_m": 0.5, "touch_m": 0.5}
# Building / vegetation check learned from the file itself (sptin_v4/self_fuser.py), drone data with colour; needs
# lightgbm. A point changes only when the evidence is at least this sure.
SELF_FUSER = {"enabled": True, "sure": 0.85}
# Trained model that adds buildings the rules missed (sptin_v4/building/building_model.py), drone data with colour.
# sure 0.6 and the patch size were chosen on four labelled places and then checked on four other pieces
BUILDING_MODEL = {"enabled": True, "sure": 0.6, "min_m2": 6.0, "wide_m": 2.0, "min_wide_share": 0.3,
                  "plant_sure": 0.8, "plant_min_h": 0.5, "ground_sure": 0.7, "ground_max_h": 1.0}
# Whole objects are judged before they become building (sptin_v4/building/object_judge.py). yes: how sure the judge must be;
# on places it never saw, 0.3 to 0.6 give nearly the same result
OBJECT_JUDGE = {"enabled": True, "yes": 0.4}
# Doubtful buildings saved for the check page (sptin_v4/building/doubts.py), changes no class. unsure: the judge's answers that
# are shown; map_min_m2: mapped houses without a building; rest_*: the second round, other raised things that are no plants
DOUBTS = {"enabled": True, "unsure": (0.15, 0.85), "map_min_m2": 12.0, "rest_min_h": 1.7, "rest_max_plant": 0.3,
          "rest_min_m2": 8.0, "picture_px": 400}
# Roofs built into a hillside that came out as ground (sptin_v4/building/slope_roofs.py), hilly drone files with colour.
# Four test files: 7 level slabs with such a drop, 6 lawns (green 50-79) and 1 roof (green -8)
SLOPE_ROOFS = {"enabled": True, "min_green_trees": 0.7, "cell_m": 0.5, "max_spread_m": 0.06, "max_step_m": 0.05,
               "min_m2": 15.0, "max_m2": 400.0, "max_slope": 0.05, "max_green": 10.0,
               "look_m": 1.5, "min_drop_m": 2.2, "min_drop_share": 0.12, "min_box_share": 0.6, "same_level_m": 0.25}
# Shape before colour in the vegetation step (sptin_v4/vegetation/shape_first.py), drone data with colour, needs lightgbm
SHAPE_FIRST = {"enabled": True, "sure": 0.8, "max_vote": 2.0, "plant_shape": 0.2, "plant_spt": 0.8,
               "green_roof": 0.9, "tree_share": 0.6, "tree_window_m": 1.5}
# Vegetation needs local proof (sptin_v4/vegetation/plant_proof.py), drone data with colour
PLANT_PROOF = {
    "enabled": True,
    "min_green_trees": 0.85, "away_m": 4.0, "min_points": 2000,   # only where trees away from houses are this green
    "voxel_m": 0.5, "max_green": 0.2,            # no proof: this small a share of green points within ~0.75 m
    "sure_green": 0.6, "min_examples": 500,      # trees / buildings the shape model learns from, in the file itself
    "tree_score": 0.6, "tree_min_m2": 5.0,       # a grey patch this tree-like and big stays vegetation (Swiss: trees 0.60-0.84,
    "tree_spt": 0.95,                            # ... or SPT, where reliable, is this sure (trees 0.92-1.0, clutter 0.53-0.90)
    "split_m2": 37.5, "around_m": 1.5,           # ... house clutter 0.44-0.56); larger patches: average around each spot
    "crown_min_m2": 12.0,                        # ... where, in clutter touching a house, a crown is at least this big
    "min_m2": 0.5,                               # smaller grey specks stay as they are
    "touch_m": 0.5, "house_m": 5.0, "house_min_hag_m": 2.0, "above_roof_m": 1.3,   # grey patches that are house parts
}
# Parked cars (sptin_v4/cars.py), drone data with colour: whole cars -> class 1 before the fence step
CARS = {
    "enabled": True, "max_spacing_m": 0.2, "cell_m": 0.2, "min_hag_m": 0.4,
    "min_len_m": 3.3, "max_len_m": 5.8, "min_wid_m": 1.5, "max_wid_m": 2.6,   # outline of the raised part
    "min_fill": 0.7,                             # share of its rectangle that is filled
    "min_top_m": 1.1, "max_top_m": 2.1, "min_median_m": 0.7,
    "min_clear": 0.6,                            # share of the ring around it with nothing raised
    "open_m": 1.0,
}
# Large, high, flat, grey candidates are buildings (sptin_v4/building/grey_blocks.py), drone data with colour
GREY_BLOCKS = {
    "enabled": True, "min_green_trees": 0.6,     # share of green points on what SPT is sure are trees
    "min_area_m2": 10.0, "min_height_m": 2.5, "min_width_m": 2.5,
    "max_exg": 2.0,                              # rejected candidates, Swiss hill: houses -8 to 1.7, plants 5 to 25
    "min_planar": 0.75, "max_disp": 9.0,
    "total": 2.0,                                # clearly above DECIDE_CONFIRM
}
# Thick objects are no fences (sptin_v4/fence/thick_objects.py), drone data with colour, after the fence step
THICK_NOT_FENCE = {
    "enabled": True, "cell_m": 0.25, "min_points": 200,
    "tree_min_wide_m": 2.4, "tree_min_top_m": 2.3,   # widest spot and height of a red or purple tree
    "tree_min_red": 0.03, "tree_min_spt": 0.95,      # (red - green) / sum, and SPT's plant share, averaged (Swiss red trees
                                                     # 0.04-0.19 and ~1.0; walls, roofs, awnings below on one of the two)
    "car_min_wide_m": 1.4, "car_max_wide_m": 3.0, "car_min_len_m": 2.0, "car_max_len_m": 6.0,
    "car_min_top_m": 0.9, "car_max_top_m": 2.2,
}
# Flat roofs / terraces (sptin_v4/building/flat_roofs.py), drone data: a level, smooth, non-green floor is no crown
FLAT_ROOFS = {
    "enabled": True,
    "max_rough": 0.04, "min_nz": 0.95,           # point lies on a smooth, level surface (Swiss terraces; crowns nz 0.77-0.86)
    "cell_min_pts": 2, "cell_min_share": 0.15,   # a cell belongs to a floor with this many / this share of such points
    "min_m2": 3.0, "max_level_m": 0.4,           # a floor is at least this big and level to within this (p10-p90)
    "claim_min_hag_m": 3.0, "touch_m": 0.5,      # undecided floors: this high (vans, sheds stay out) and touching a house
    "gap_m": 2.5,                                # ... with furniture in gaps up to this wide
    "keep_min_hag_m": 2.0,                       # crown check: floors it may not turn into vegetation
    "beside_m": 1.5, "parapet_m": 1.3,           # ... with railings / facades this near, up to this much above the floor
    # rim of grey points beside a house, only where >= rim_min_green_trees of the vegetation away from houses is green
    "rim_enabled": True, "rim_min_green_trees": 0.85, "rim_away_m": 4.0,
    "rim_m": 2.0, "rim_min_hag_m": 2.0,          # this near the house and this high (cars, garden furniture stay out) ...
    "rim_smooth_m": 0.75, "rim_max_green": 0.35, # ... and at most this share of green points around it
    "rim_house_open_m": 2.0, "rim_house_min_m2": 25.0,   # a house = building at least this wide and big
    "rim_tree_m2": 3.0,                          # grey growth this big beyond rim_m is a brown tree: nothing near it is taken
}
EDGE_RING_M = 1.0
ROOF_TOL_M = {"airborne_lidar": 0.30, "uav_photogrammetry": 0.40}
OVERHANG_ABOVE_M = 0.5
FACADE_RING_M = 0.5
FACADE_MAX_NZ = 0.3
PARAPET_MAX_ABOVE_M = 1.5
PARAPET_EDGE_M = 1.0
PARAPET_MAX_NDVI = 0.30
PARAPET_MAX_EXG_REL = 6.0        # exg_rel units (MAD floor 0.02): roofs ~0-3, foliage ~10-25
MIN_POINT_HAG_FOR_BUILDING = 0.3

# ---------- vegetation ----------
VEG_RAMPS = {
    "scattering": {"airborne_lidar": (0.01, 0.08, -1.5, 1.5),
                   "uav_photogrammetry": (0.01, 0.06, -0.3, 0.8)},   # drone plants are smooth skins: smoothness is weak evidence
    "multi_return": {"airborne_lidar": (0.05, 0.20, -0.5, 2.0),
                     "uav_photogrammetry": None},
    "ndvi": {"airborne_lidar": (0.05, 0.30, -0.5, 2.5),
             "uav_photogrammetry": (0.05, 0.30, -0.5, 2.5)},
    # one-sided: green is strong evidence for plant; not green is only weak evidence against
    # (dry, dusty, autumn and leafless plants are not green)
    "exg_rel": {"airborne_lidar": (0.5, 4.0, -0.2, 1.5),
                "uav_photogrammetry": (0.3, 2.5, 0.0, 1.5)},   # drone: colour never votes against a plant
    "texture": {"airborne_lidar": (1.0, 5.0, -0.3, 1.0),
                "uav_photogrammetry": (1.0, 5.0, -0.3, 1.0)},
}
VEG_WEIGHTS = {
    "scattering":   {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "multi_return": {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "green":        {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "dales":        {"airborne_lidar": 0.7, "uav_photogrammetry": 0.5},
    "flair":        {"airborne_lidar": 0.3, "uav_photogrammetry": 0.4},
    "car":          {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "sam3":         {"airborne_lidar": 0.8, "uav_photogrammetry": 0.8},
    "sam3_car":     {"airborne_lidar": 0.8, "uav_photogrammetry": 0.8},
    "texture":      {"airborne_lidar": 0.0, "uav_photogrammetry": 0.5},
    "dales_struct": {"airborne_lidar": 2.0, "uav_photogrammetry": 2.0},
    "shape":        {"airborne_lidar": 0.0, "uav_photogrammetry": 1.0},
    "paint":        {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},   # SPT pole/wire: pylons, masts are not plants
}
# Building vs vegetation referee (sptin_v4/referee.py): both engines judge every accepted building
REFEREE = {
    "enabled": True,
    "min_hag": 1.0, "min_points": 30,
    "veg_min": 1.0,             # an object's median plant score must reach this to be released ...
    "margin": 0.5,              # ... and beat its building score by this much
    # strong building with many strongly plant-like points: release those points. OFF: it ignores the roof
    # surface and punched holes in real roofs (Ouistreham: 8 roofs, 7969 points); crowns over roofs are
    # already handled by the roof-surface test in building/edge_refine.py
    "conflict_release": False,
    "conflict_bld_min": 2.0,
    # large leafy patches inside a building object (crown merged with a roof) are released as a whole
    "region_release": True,
    "region_veg_min": 1.5,      # cell's building points: mean plant score at least this ...
    "region_min_green": 0.6,    # ... and (with colour) at least this share of green points
    "region_min_m2": 25.0,      # connected patch at least this big (scattered mossy roof cells stay roof)
    "region_shape": True,       # ... or whatever its colour, a rounded rough skin (red / flowering / dusty crowns)
    "region_scat_min": 0.012, "region_rough_min": 0.020, "region_min_pts_cell": 3,
    "region_open_m": 0.5,       # opening radius: removes thin edge strips before the area test (colour patches)
    "region_smooth_m": 1.5,     # crown-shape patches: share of curved cells over this window >= 0.5
    "region_max_nz": 0.90,      # crown-shape patches: dome-like tilt (rooftop equipment ~0.95, crowns 0.77-0.86)
    "point_veg_min": 2.5, "conflict_min_share": 0.15,
}
# Colour-free crown check after the classes are assembled (sptin_v4/vegetation/crown_check.py). Only for clouds
# without laser echoes (drone photogrammetry): there SPT calls most crowns building and colour misses dull or
# red crowns. Crown fill = tree_referee_v2 (strict seed gate, roof-underneath test, grey fill near seeds),
# its vegetation->building step off. Spot fill = small building patches ringed by vegetation become vegetation.
CROWN_CHECK = {
    "enabled": True,
    "with_echoes": False,      # lidar: off (adds little; its facet step turned hedge tops into building)
    "tile_m": 200.0, "halo_m": 30.0,
    "params": {},              # overrides for tree_referee_v2 DEFAULTS
    "spot_fill": True, "spot_max_m2": 10.0, "spot_ring_veg": 0.8, "spot_ring_m": 1.0, "spot_cell": 0.5,
    # roof shield + whole-crown decisions (crown_check.tree_objects). Multan crop measurements (1.5 m plane RMS):
    # roofs 0.013-0.025, crowns 0.09-0.13; surface-direction spread D: roofs ~0.00-0.02, crowns 0.04-0.08
    "tree_objects": {"enabled": True, "cell": 0.5, "min_hag": 2.0, "roof_rms": 0.04, "close_m": 1.0,
                     "hole_m2": 36.0, "band_m": 1.5, "min_core_m2": 3.0, "sigma_m": 0.45, "peak_m": 1.5, "min_area": 2.0,
                     "b_pl1": 0.06, "b_D": 0.025, "b_roofshare": 0.3, "b_green": 0.15, "band_pl1": 0.09},
}
VEG_PRIOR = 0.0                   # neutral: a plant needs at least one real plant signal (was +1)
# Paint / plastic: strongly saturated colour that is flat over ~1 m (tarps, cars, painted metal)
PAINT_MIN_SAT = 0.65
PAINT_WIN_M = 0.9
PAINT_SCORE = -1.0
VEG_KEEP_CONTRIB = False          # keep per-voter vegetation contributions in reports (diagnostics only)
VEG_OBJECTS_ENABLED = True        # decide plant / not plant per object (False = per point, the old way)
VEG_OBJ_MIN_HAG = 0.5             # points this high form objects
# "softly green" bar (green_relative: MAD units over roofs + less-green ground). Multan crop: roofs 0%, grey clutter
# 2%, dull crowns 65%, green crowns 94% above 1.0 (strict is_green: dull crowns 14-30%). Used on drone data for the
# object green-share rule and to stop SPT voting against such points.
# Is SPT reliable on trees in this file? Share of clearly green points >= min_hag above ground that SPT calls
# vegetation (Multan drone 11%, Swiss drone 90%). When trusted: the referee's patch rules and the crown check
# never overrule points SPT is >= bld_min sure are building, and soft green does not silence SPT.
SPT_TRUST = {"min_share": 0.6, "min_points": 2000, "min_hag": 3.0, "bld_min": 0.3,
             "min_scatter": 0.03, "min_rough": 0.04}      # only tree-like surfaces are asked (a green roof is not a tree)
VEG_SOFT_GREEN = {"uav_photogrammetry": 1.0}
VEG_OBJ_MIN_GREEN_SHARE = {"uav_photogrammetry": 0.15}   # with RGB: objects with fewer green raised points are not plants (dry/leafless plants then go to class 1)
VEG_OBJ_WHOLE_MAX_M2 = 150.0      # objects up to this footprint get one answer (median vote)
VEG_OBJ_SMOOTH_M = 3.0            # larger objects: plant-vote share over this window, per cell
# Pylon / mast bodies: SPT finds the pole top but calls the lattice body "vegetation". Points under a
# pole top (its footprint grown by POLE_COLUMN_GROW_M), at least POLE_COLUMN_MIN_HAG up and not green,
# are the structure -> class 1.
POLE_COLUMNS_ENABLED = True       # stop-gap until the dedicated wire/pole stage; False = off
POLE_TOP_MIN_PTS = 5              # SPT pole points (p > 0.5) a cell needs to count as a pole top
POLE_COLUMN_GROW_M = 1.0
POLE_COLUMN_MIN_HAG = 1.0
POLE_GREEN_EXG = 1.9              # exg_rel above this (or ndvi above POLE_GREEN_NDVI) = green, never flipped
POLE_GREEN_NDVI = 0.15
CAR_MIN_HAG = 0.8
CAR_MAX_HAG = 3.5
CAR_MIN_LEN_M = 2.5
CAR_MAX_LEN_M = 7.5
CAR_MIN_WIDTH_M = 1.4
CAR_MAX_WIDTH_M = 2.8
CAR_SCORE = -3.0
CAR_MAX_GREEN_SHARE = 0.5         # a car-shaped object with at least this share of green points is foliage

# ---------- fence ----------
FENCE_MAX_HALF_WIDTH_M = {"airborne_lidar": 0.62, "uav_photogrammetry": 0.62}
FENCE_MIN_HEIGHT_M = 0.5
FENCE_MIN_LENGTH_M = 2.5
FENCE_POINT_MIN_HAG = 0.2
FENCE_GOAT_SCORE = 2.5
FENCE_PRIOR = -0.5
FENCE_DALES_MIN_SCORE = -1.0
FENCE_WEIGHTS = {
    "goat":  {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
    "dales": {"airborne_lidar": 0.5, "uav_photogrammetry": 0.3},
    "veto":  {"airborne_lidar": 1.0, "uav_photogrammetry": 1.0},
}
FENCE_SIDE_OFFSET_M = 1.0
FENCE_PARAPET_ROOF_FRAC = 0.5
HEDGE_MIN_THICK_M = 0.5
MESH_MAX_THICK_M = 0.15
HEDGE_MIN_MULTI_RETURN = 0.15
HEDGE_MIN_NDVI = 0.25
HEDGE_MIN_EXG_REL = 6.0
HEDGE_VETO_SCORE = -4.0

# ---------- finalize ----------
SMOOTH_ITERS = 1
SMOOTH_FROZEN = (2, 6, 20)
SMOOTH_K = 8
SMOOTH_MIN_AGREE = 6

# ---------- expert caches (DALES / FLAIR probabilities computed outside this pipeline) ----------
# Each expert writes one (N, k) float16 .npy per input file, in the input's point order.
EXPERT_CACHE_DIRS = (os.path.join(CACHE_ROOT, "experts"),) + (() if SPTIN_HOME else (
    "/content/drive/MyDrive/SPTinVisualizer_v8",
    "/content/work_cache",
    "/content",
))
DALES_PROBS_PATH = "/nonexistent/no_spt.npy" if os.environ.get("SPTIN_NO_SPT") == "1" else None   # SPTIN_NO_SPT=1: run without SPT
_DALES_DOC = None          # explicit path overrides the search, e.g. "/content/drive/MyDrive/x_dales_probs_f16.npy"
FLAIR_PROBS_PATH = None
DALES_CLASS_INDEX = {"ground": 0, "veg": 1, "car": 2, "truck": 3, "wire": 4, "fence": 5, "pole": 6, "building": 7}

# ---------- fence detector (vectorized port of the V3.3 GOAT engine) ----------
FENCE_CAND_MIN_HAG = 0.25
FENCE_CAND_MAX_HAG = 3.8
FENCE_ROOF_SHIELD_M = 0.3         # Phase 5 already labels facades; a wide margin here hid compound walls that touch houses (V3.3 used 0.9)
FENCE_DETECTOR = "shape"          # "shape" (no-roof structures, default), "ridge" (crest + straight lines), "skeleton", "window" or "both"
# --- "shape" engine: a wall is a structure with no roof (thin and long seen from above)
FENCE_SHAPE_MIN_H = 0.5           # structure = raised at least this much
FENCE_SHAPE_MAX_H = 4.0           # ... and walls not taller than this
FENCE_SHAPE_MAX_WIDTH_M = {"airborne_lidar": 1.0, "uav_photogrammetry": 2.0}   # wider than this can hold a roof
FENCE_SHAPE_PLANT_SHARE = 0.5     # a cell is plant when more than this share of its raised points are plant
FENCE_SHAPE_MIN_LEN_M = 2.0       # a wall is at least this long
FENCE_SHAPE_MIN_MEDIAN_H = 0.6    # ... and its top typically this high
FENCE_SHAPE_HUG_M = 1.0           # "next to something taller" distance
FENCE_SHAPE_EDGE_M = 1.5          # pieces mostly within this of the scan's outer edge are cut objects, left alone
FENCE_SHAPE_MAX_CUT = 0.5
FENCE_SHAPE_BAND_M = 0.6          # height band: structure within +-this of a cell's top counts as the same object
FENCE_SHAPE_RIM_DH = 1.0          # a thin rim next to something this much taller is a (smeared) roof edge
FENCE_SHAPE_MAX_HUG = 0.5         # pieces with this share of cells near a building are building edges
FENCE_SHAPE_SPT_FENCE_P = 0.4      # lidar: points SPT calls fence at least this sure are not plant (mesh fences look porous)
FENCE_SHAPE_MESH_MAX_W_M = 1.0    # lidar: a plant-looking thin piece is a mesh fence when no wider than this (or 1.5 cells) ...
FENCE_SHAPE_MESH_MIN_LEN_M = 5.0  # ... at least this long ...
FENCE_SHAPE_MESH_MAX_THICK_M = 0.22   # ... and its points form a sheet this thin (std across, within 1 m): hedges are thicker
FENCE_SHAPE_THICK_R_M = 1.0
FENCE_SHAPE_THICK_SAMPLES = 300
FENCE_SHAPE_MESH_MAX_GREEN = 0.3  # ... and (with RGB) mostly not green
FENCE_SHAPE_MIN_SPAN_M = 1.0      # a wall/fence is a sheet: its points spread at least this much in height ...
FENCE_SHAPE_MIN_SPAN_FRAC = 0.5   # ... or this share of its height for low walls (a wire is a thin band)
FENCE_SHAPE_JOIN_DZ_M = {"airborne_lidar": 0.5, "uav_photogrammetry": None}   # neighbouring thin cells belong to one piece only when their tops differ by at most this (None = off: drone tops too noisy)
FENCE_SHAPE_POINT_MIN_H = 0.25    # wall points: undecided points at least this high in wall cells
# --- ridge detector ---
FENCE_RIDGE_SIDE_MIN_M = 0.6      # a crest must stand above the lowest point between these distances on both sides
FENCE_RIDGE_SIDE_M = {"airborne_lidar": 1.0, "uav_photogrammetry": 1.5}   # drone walls are smeared wider
FENCE_RIDGE_MIN_M = 0.4           # crest height above both sides
FENCE_RIDGE_WEAK_M = {"airborne_lidar": None, "uav_photogrammetry": 0.2}   # hysteresis: weaker crest kept when connected to a strong one (drone walls fade in and out); None = off
FENCE_RIDGE_WEAK_HMAX = 0.35      # ... and at least this high
FENCE_RIDGE_MAX_HAG = 4.0         # walls/fences are not taller than this
FENCE_LINE_MIN_M = 1.5            # shortest straight crest piece
FENCE_LINE_GAP_M = {"airborne_lidar": 0.6, "uav_photogrammetry": 1.0}     # gap allowed inside one Hough line
FENCE_BRIDGE_MAX_M = 4.0          # longest gap joined between collinear pieces when the gap is still raised
FENCE_BRIDGE_OPEN_MAX_M = 1.0     # longest gap joined across open ground (gates and driveways are wider)
FENCE_BRIDGE_MAX_ANGLE_DEG = {"airborne_lidar": 12.0, "uav_photogrammetry": 20.0}
FENCE_BRIDGE_MAX_OFFSET_M = {"airborne_lidar": 0.5, "uav_photogrammetry": 0.8}
FENCE_BRIDGE_RAISED_FRAC = 0.4    # gap counts as raised when its median height >= this share of the lower wall
# --- step 2: cross-section judge (votes start at 0; ramps are (lo, hi, value_at_lo, value_at_hi)) ---
FENCE_XSEC_HALF_M = 1.2           # points this far across a segment are looked at
FENCE_XSEC_TOP_FRAC = 0.6         # top band: HAG >= this share of the crest height
FENCE_XSEC_MIN_PTS = 12           # fewer top-band points: no cross-section (thin vote -1)
FENCE_XSEC_BIN_M = 0.5            # bins along the wall for crest flatness / straightness / coverage
FENCE_XSEC_CREST_FRAC = 0.85      # width is measured on points >= this share of the slice's crest height ...
FENCE_XSEC_WIDTH_WIN_M = 0.8      # ... within this distance of the slice's crest line (10th-90th percentile spread)
FENCE_V_THIN = {"airborne_lidar": (0.35, 0.9, 1.5, -2.0),        # crest width: wall/fence narrow, hedge/shrub wide
                "uav_photogrammetry": (0.5, 1.1, 1.5, -2.0)}     # drone crests are smeared wider
FENCE_V_FLAT_FLOOR = (0.04, 0.15, 1.0, -1.5)      # median crest jump between 0.5 m slices (crisp-lidar floor)
FENCE_V_STRAIGHT_FLOOR = (0.08, 0.25, 0.5, -1.0)  # RMS wander of the crest line (crisp-lidar floor)
FENCE_REF_FACTOR = 1.0            # tolerance = max(floor, this x the roof-edge noise of confirmed buildings)
FENCE_REF_MIN_EDGE_CELLS = 100
FENCE_REF_MAX_M = 0.5             # roof-edge noise above this = not a usable reference (ragged "buildings"); defaults kept
FENCE_REGULAR_CAP = (-1.5, 1.0)   # flat top + straight form one capped regularity vote
# starting score: lidar 0 (shrub lines and hedges must be ruled out by the cross-section); drone +1
# (a crest that passed ridge + straight-line + not-green tests is almost always a wall there, and
# mud/brick walls with steps, junk on top and smeared skins never look textbook-flat)
FENCE_START_SCORE = 0.0           # every segment must earn class 20 (tolerances come from the file's buildings)
FENCE_LEN_M = 2.0                 # minimum wall length ...
FENCE_LEN_TIED_M = 1.2            # ... when tied to a building or other wall pieces
FENCE_V_COVER = (0.4, 0.8, -1.0, 0.5)        # share of 0.5 m bins with a top
FENCE_LOW_WALL_M = 1.0            # walls lower than this ...
FENCE_LOW_WALL_MIN_LEN_M = 4.0    # ... need this length, else
FENCE_LOW_WALL_SCORE = -1.0
FENCE_PLANT_BY_GREEN = {"airborne_lidar": False, "uav_photogrammetry": True}   # "plant-like" = plant score (lidar) or clearly green (drone)
FENCE_V_PLANT_MIN = 1.5           # median plant score at or above this = plant-like top
FENCE_V_PLANT_SCORE = -1.5
FENCE_HEDGE_MIN_WIDTH = 0.35      # green / porous only vetoes when the crest is not paper-thin (chain-link)
FENCE_CALIB_MIN_LEN_M = 2.5       # self-calibration anchors: segments at least this long ...
FENCE_CALIB_MAX_FACTOR = 2.0      # flatness / straightness tolerance may widen to at most this x default
FENCE_CALIB_MAX_WIDTH_FACTOR = 1.5
FENCE_CALIB_MIN_N = 8             # ... and at least this many of them, else defaults stay
SPT_TRUST_IOU_LO = 0.45           # SPT-vs-our-buildings IoU at which SPT weight starts ...
SPT_TRUST_IOU_HI = 0.80           # ... and reaches full weight
FENCE_SPT_WEIGHT = {"airborne_lidar": 1.0, "uav_photogrammetry": 0.3}
FENCE_SPT_CLIP = (-0.2, 2.0)      # nearly one-sided: DALES never saw mud/stone walls, "no fence seen" is not evidence
FENCE_CONT_MAX_M = 6.0            # accepted fence pieces in line are joined over gaps up to this ...
FENCE_CONT_MAX_ANGLE_DEG = {"airborne_lidar": 10.0, "uav_photogrammetry": 20.0}
FENCE_CONT_MAX_OFFSET_M = {"airborne_lidar": 0.4, "uav_photogrammetry": 0.8}
FENCE_CONT_LINE_M = 0.3           # ... when this close to the line ...
FENCE_CONT_MIN_SHARE = 0.5        # ... at least this share of 0.5 m slices of the gap hold a point >= FENCE_MIN_HEIGHT_M
FENCE_JOIN_M = 0.8                # segments meeting at a corner / T-junction (an end this close) form one wall
FENCE_BELOW_ROOF_M = 0.5          # a wall along a roof whose crest is more than this below the roof is a compound wall
FENCE_BSIDE_M = 0.6               # a building this close on either side (>= FENCE_PARAPET_ROOF_FRAC of the length) = building wall
FENCE_SLAB_MIN_HALF_M = 0.2       # points within max(this, 2 sigma_u) + smear of the crest line are the wall
FENCE_SLAB_SMEAR_M = {"airborne_lidar": 0.1, "uav_photogrammetry": 0.35}
FENCE_SLAB_ABOVE_M = 0.2
FENCE_BLOCK_MIN_M = {"airborne_lidar": None, "uav_photogrammetry": 2.0}   # raised blocks at least this wide are not wall points (None = off)
FENCE_ZONE_HALF_M = {"airborne_lidar": 0.4, "uav_photogrammetry": 1.0}   # accepted walls take raised points this far from their line
FENCE_DETECTOR_OLD = "both"           # "window" (V3.3 GOAT 2.25 m window), "skeleton" (thin centre lines) or "both" (union)
# V3.3 GOAT shields, applied to the candidate pool before any shape test
# On lidar a thin fence's colour comes from the photo of what is behind it, and chain-link scatters
# like foliage, so the colour/fluffy shields and the raw-ExG segment check are drone-only; lidar hedges
# are still vetoed by the thick + green / porous hedge test.
FENCE_FOLIAGE_SHIELD = {"airborne_lidar": False, "uav_photogrammetry": True}
FENCE_SHIELD_EXG = 0.055          # raw ExG at or above this = green leaf, never wall
FENCE_SHIELD_SCATTER = 0.28       # fluffy plant volume: scattering at or above this ...
FENCE_SHIELD_PLANT = 1.0          # ... and plant score (log-odds) at or above this
FENCE_SEG_MAX_EXG = 0.045         # a segment whose median raw ExG reaches this is a hedge
FENCE_TOUCH_BLDG_M = 1.25         # a segment this close to a building may be a short stub ...
FENCE_MIN_LENGTH_TOUCH_M = 1.4    # ... of at least this length
# thickness is measured on the top ridge (cells within this of the local top) on drone data, where a
# wall's footprint is smeared by the reconstructed skin; lidar walls do not smear (0 = off)
FENCE_RIDGE_BAND_M = {"airborne_lidar": 0.0, "uav_photogrammetry": 0.35}
FENCE_RIDGE_WIN_M = 1.0           # ... the local top is the highest point within this distance
FENCE_SKIRT_M = 0.6               # points of the wall's smeared skin up to this far beyond the ridge width are wall
FENCE_GROW_HALF_WIDTH_M = 1.0     # centre-line cells up to this half-width join a wall that has an anchor piece (0 = off)
FENCE_ABSORB_M = {"airborne_lidar": 0.2, "uav_photogrammetry": 0.5}   # undecided, non-green raised points this close to a wall join it (drone walls are smeared) ...
FENCE_ABSORB_ABOVE_M = 0.2        # ... if no higher than the wall top + this (0 distance = off)
FENCE_PIECE_MIN_M = 1.0           # straight centre-line piece length kept as wall evidence (segments still need FENCE_MIN_LENGTH_M)
FENCE_BASE_SEARCH_M = 0.6         # look this far to each side of a centre line for points reaching the ground
FENCE_WINDOW_M = 2.25
FENCE_SEED_MIN_CELLS = 5
FENCE_SEED_MIN_HMAX = 0.45
FENCE_MAX_BASE_HAG = 0.75         # the wall must reach down to the ground within the window
FENCE_MAX_TOP_STD_M = 0.58        # uniform top height
FENCE_MIN_LINEARITY = 0.86
FENCE_SEED_MIN_ALONG_M = 1.5
FENCE_CAR_MIN_NZ = 0.72
FENCE_CAR_MIN_WIDTH_M = 0.9
FENCE_CORNER_RESCUE_M = 0.5

# ---------- output ----------
OUTPUT_EXT = "laz"                # "laz" (needs lazrs) or "las"
WRITE_DEBUG_PNGS = True

# ---------- SAM 3 (Phase 9, optional) ----------
SAM3_ENABLED = False
SAM3_TILE_PX = 1008
SAM3_OVERLAP_PX = 128
SAM3_PROMPTS_BUILDING = ("building", "roof")
SAM3_PROMPTS_VEG = ("tree", "bush", "hedge", "grass")
SAM3_PROMPTS_CAR = ("car", "truck")

# --- tidy class 1 after vegetation (sptin_v4/cleanup.py)
TIDY_ENABLED = True
TIDY_TOUCH_M = 0.9                 # "touching a building" distance
TIDY_SCRAP_MAX_AREA_M2 = 10.0      # scraps: smaller than this, touching a building ...
TIDY_SCRAP_ABOVE_ROOF_M = 0.3      # ... and not taller than the roof next to them -> building
TIDY_BLOCK_MIN_AREA_M2 = 10.0      # blocks: standalone, at least this big ...
TIDY_BLOCK_DISK_M = 2.0            # ... wide enough to hold a roof ...
TIDY_BLOCK_MIN_H = 1.5             # ... at least this high ...
TIDY_BLOCK_MAX_H = 8.0
TIDY_BLOCK_MAX_TOP_RANGE_M = 0.5   # ... with a flat top (p90 - median of the top; edges smear lower) -> building

# --- wires (sptin_v4/wires/wire_engine.py)
WIRE_ENABLED = True
WIRE_MIN_HAG = 3.0                 # wire candidates hang at least this high
WIRE_MIN_LINEARITY = 0.6           # ... look like a line (PCA), or SPT says wire/pole with p >= WIRE_SPT_P
WIRE_SPT_P = 0.5
WIRE_CELL_M = 0.5                  # free-hanging test (local air gap): top-view cell size ...
WIRE_ZBIN_M = 0.5                  # ... height bins ...
WIRE_BELOW_MIN_HAG = 0.5           # ... built from non-ground points at least this high ...
WIRE_MAX_RUN_M = 1.5               # ... a wire's run of occupied bins is at most this thick ...
WIRE_GAP_BELOW_M = 1.5             # ... with at least this much empty air below it ...
WIRE_GAP_ABOVE_M = 1.2             # ... and open sky or at least this much air above (stacked conductors)
WIRE_THIN_M = 0.2                  # candidates are thinned to one per this voxel before fitting
WIRE_MAX_GROUP_WIDTH_M = 12.0      # a group occupying more 1 m cells than this x its length is canopy
WIRE_LINK_M = 1.5                  # candidates closer than this form one group
WIRE_MIN_PTS = 10
WIRE_RANSAC_HYP = 256
WIRE_SCORE_PTS = 4000
WIRE_MAX_FITS = 40                 # RANSAC rounds per group
WIRE_TOL_XY_M = 0.25               # line fit tolerance seen from above
WIRE_TOL_Z_M = 0.2                 # parabola fit tolerance seen from the side
WIRE_MIN_SPAN_M = 15.0             # a kept span is at least this long ...
WIRE_COVER_BIN_M = 1.0
WIRE_MIN_COVER = 0.3               # ... with points in at least this share of its 1 m bins ...
WIRE_MAX_ARCH = 1e-4               # ... and does not arch upward (parabola a >= -this) ...
WIRE_MIN_SPAN_HAG = 4.0            # ... and hangs at least this high (median of its points)
WIRE_RECRUIT_M = 0.3               # undecided points this close to a kept curve become wire
WIRE_RECRUIT_MIN_HAG = 1.0
WIRE_SHELL_IN_M = 0.5              # isolation shell around a fitted wire: from this distance ...
WIRE_SHELL_OUT_M = 1.5             # ... to this one
WIRE_MAX_SHELL_RATIO = 5.0         # points in the shell per point on the wire; more = inside vegetation
WIRE_EXTEND_M = 1.0
WIRE_WALK_GAP_M = 4.0              # walking a wire along its curve past its fitted ends: max gap ...
WIRE_WALK_MAX_M = 60.0             # ... and max walk length

# --- wire check (sptin_v4/wires/wire_support.py): drops "wires" that are roof lines or facade tops
WIRE_SUPPORT_ENABLED = True
WIRE_SUP_STEP_M = 0.3              # steps sideways from the line ...
WIRE_SUP_STEPS = 4                 # ... 0.3-0.6, 0.6-0.9, 0.9-1.2, 1.2-1.5 m
WIRE_SUP_MAX_JUMP_M = 0.9          # height change between neighbouring steps (a 60 degree roof: 0.52 m on average)
WIRE_SUP_PIECE_MIN_PTS = 4         # a piece of the line is long enough to expect this many points per step ...
WIRE_SUP_PIECE_MAX_M = 5.0         # ... between 1 m and this
WIRE_SUP_BELOW_M = 1.5             # "under the surface" = this much lower
WIRE_SUP_BELOW_HALF_W_M = 0.75     # (report only) seen_below looks this far to both sides
WIRE_SUP_SEEN_MIN_SHARE = 0.05     # open surface: more than this share of a step's points lies under it (fewer = stray points)
WIRE_SUP_ATTACH_MAX = 0.5          # surface attached along this share of the length: not a wire
WIRE_EDGE_MIN_BUILDING = 0.5       # roof edge: share of building among the decided points beside the line ...
WIRE_EDGE_MAX_LINEARITY = 0.5      # ... median linearity of its own points (5 Swiss roof edges 0.34-0.43) ...
WIRE_EDGE_MAX_SPT = 0.2            # ... and SPT wire / pole on it (same 5: 0.00-0.15); without SPT the other two decide
WIRE_STRIP_MAX_LINEARITY = 0.5      # drone data: a "wire" whose points are not line-like is a strip (gutter, crane arm), whatever SPT says ...
WIRE_STRIP_BESIDE_M = 2.0          # ... and so is a line running along it this close (an edge of the same crane arm)
WIRE_STRIP_CABLE_M = 6.0           # above / below a strip in open air: the cable that holds the arm
WIRE_STRIP_BODY_M = 1.5             # the arm around such a line: undecided points this close go with it
WIRE_STRIP_MAX_GREEN = 0.3         # less green than this: steel, stays unclassified; else later steps decide
WIRE_NO_SIGN_MAX_SPT = 0.05         # drone data: neither line-like (same limit) nor this much SPT wire / pole: not a wire

# --- towers (wire_engine.detect_towers)
TOWER_ENABLED = True
TOWER_ROOF_CHECK = True            # last step, drone data: a tower that is a piece of a building becomes building ...
TOWER_ROOF_MIN_RIM = 0.3           # ... when this share of the cells around it holds building points ...
TOWER_ROOF_MAX_TOP_M = 1.5         # ... and its top is at most this far above that building
BRIDGE_ENABLED = True              # last step: bridge decks among the building points become class 17
BRIDGE_CELL_M = 0.5
BRIDGE_STEP_M = 0.35               # walking from the ground onto the deck: largest height step per 0.5 m
BRIDGE_MIN_H = 2.0                 # deck at least this high above the lowest ground
BRIDGE_MIN_LEN_M = 12.0
BRIDGE_MAX_WIDTH_M = 20.0
BRIDGE_MIN_RATIO = 2.5             # length / width
BRIDGE_MIN_END = 0.35              # share of the 8 m past one end that is ground at deck height
BRIDGE_MIN_SIDES = 0.7             # share of both long sides where the ground is lower
BRIDGE_MAX_ROUGH_M = 0.6           # deck height against a smooth curve along it (80 % of the cells)
BRIDGE_DECK_M = 2.0                # points this far below or above the deck still belong to it
TOWER_SEED_HAG = 6.5               # tower seeds: non-green undecided points this high (yard equipment, fences, brush drop away)
TOWER_SEED_MIN_PTS = 30           # seeds with fewer points are crumbs
TOWER_MAX_GREEN = 0.4              # seed rejected as a plant when more of its high points are green ...
TOWER_MAX_SPT_VEG = 0.9            # ... or SPT mean vegetation probability is higher (lattice steel scores ~0.6, trees ~1.0)
TOWER_MIN_H = 8.0                  # pylon: top at least this high ...
TOWER_PYLON_MAX_MAJOR_M = 35.0     # ... oriented box of the seed at most this long ...
TOWER_PYLON_MAX_MINOR_M = 16.0     # ... and this wide
TOWER_GANTRY_MIN_H = 6.5           # gantry: at least this high ...
TOWER_GANTRY_MAX_MAJOR_M = 50.0    # ... long ...
TOWER_GANTRY_MAX_MINOR_M = 8.0     # ... but narrow (a merged yard is wide in both directions)
TOWER_ATTACH_M = 3.0               # wire ends within this distance count ...
TOWER_MIN_WIRE_ENDS = 2            # ... at least this many, OR
TOWER_MIN_WIRES_THROUGH = 2        # ... at least this many fitted wires passing over it ...
TOWER_REACH_BELOW_WIRE_M = 1.5     # ... with its top at most this far below the lowest passing wire (trees stay below)
TOWER_VOXEL_M = 0.5                # downward growth: voxel size ...
TOWER_GROW_MARGIN_M = 2.0          # ... search box around the seed ...
TOWER_AREA_JUMP = 2.2              # ... a slice more than this x wider than the one above is clutter ...
TOWER_AREA_JUMP_MIN_M2 = 25.0      # ... (only when it is also bigger than this)
TOWER_POINT_MIN_HAG = 0.3
TOWER_MIN_REACH_M = 2.5           # pylon arms reach at least this far from the stem in plan...
TOWER_REACH_FRAC = 0.3            # ...or this share of its height; points farther out are wires leaving it
TOWER_MAX_BASE_HAG = 3.0          # a tower/pole stands on the ground: its lowest point must be at most this high
TOWER_WIRE_EXTEND_M = 30.0         # before towers: points on a wire's curve up to this far past its fitted ends are wire

# --- poles (wire_engine.detect_poles)
POLE_ENABLED = True
POLE_CELL_MIN_HAG = 0.5
POLE_MAX_WIDTH_M = 1.5             # a pole fits in this square seen from above ...
POLE_MIN_H = 4.0                   # ... is at least this tall ...
POLE_MAX_BASE_H = 1.5              # ... and stands from near the ground (has points below this) ...
POLE_MAX_GREEN = 0.3               # ... and is not green
