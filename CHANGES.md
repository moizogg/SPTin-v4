# Classifier v4 changes

Each hand-over to the viewer team: the version in `sptin_v4/version.py`, the files changed, behaviour changes, new dependencies, models or input fields.

## 4.6.0

Base: 4.5.0. No new dependency, no new model.
Files: new `sptin_v4/building/doubts.py`, `tools/check_buildings.py`, `tools/check_page.html`, `tests/test_check_buildings.py`; changed `sptin_v4/building/object_judge.py`, `sptin_v4/building/building_model.py`, `sptin_v4/context.py`, `sptin_v4/run_v4.py`, `sptin_v4/config.py`, `sptin_v4/version.py`, `tools/classify.py`, `tools/classify_tiled.py`, `tools/make_handover.py`, `docs/LOCAL_SETUP.md`.

- **Check page for doubtful buildings** (drone data with colour). The classes of a run are the same as in 4.5.0. In addition every run saves the buildings it is not sure about, and writes `<name>_v4_check.html` next to the LAZ: one page that works offline in any browser. It shows each one from above and in 3D, a person answers yes, no or not sure and gets a short code at the end. Stopping early is fine, the biggest come first.
- **Put the answers in:** `python -m tools.check_buildings apply <name>_v4.laz CODE` writes `<name>_v4_checked.laz`. Only classes change, the first result stays. `<name>_v4_check.npz` must lie beside the LAZ. A code from another result is refused.
- Two rounds. The first has what the program is unsure about, and houses of the building map that the result does not have. The second is optional: other raised things that are no plants, where a few missed sheds hide among walls and cars.
- Tiled runs get one page for the whole cloud. A building on a tile border is asked once and the answer reaches all of it. The backup keeps what the page needs.
- Tested on eight public pieces that the models had not learned, with answers taken from the true classes (82 buildings of 12 m2 or more, 15 ha): missed 14 and wrongly added 9 before; after the first round (102 answers) missed 9, wrongly added 0; after both (159 answers) missed 5, wrongly added 0. Building overlap 83.3 %, then 87.0 %, then 88.9 %.
- Known: the page can only ask about what the program noticed. Three of the 5 that stay missed are less than 1 m high. Clouds without colour get no page.
- The run folder has the new file `doubts.npz` (pictures and points of every doubtful object, for a viewer that wants its own page), `run_summary.json` the new entry `doubts` (`to_check`, `second_round`).
- Switch: `enabled` in `DOUBTS` (`sptin_v4/config.py`).

## 4.5.0

Base: 4.4.1. **New dependencies:** `overturemaps`, `pyarrow`, `shapely` (`tools/setup_local.sh` adds them, also to an existing installation: run it again; Windows: `requirements-windows.txt`). Without them the classifier runs as before, without the map.
Files: new `sptin_v4/building/object_judge.py`, `sptin_v4/models/object_judge.txt.gz` (0.2 MB, must be shipped with the code), `dev/make_training_places.py`, `dev/train_object_judge.py`, `tests/test_object_judge.py`; changed `sptin_v4/building/building_model.py`, `sptin_v4/voters/map_voter.py`, `sptin_v4/config.py`, `sptin_v4/version.py`, `sptin_v4/models/README.md`, `tools/setup_local.sh`, `tools/classify.py`, `tools/classify_tiled.py`, `requirements-windows.txt`.

- **Whole objects are judged** (drone data with colour). The building model looks at 0.25 m cells, where the smooth dome of a tree looks like a roof. Now everything it marks is cut into objects, and a second small trained model decides for each object from its size, outline, flat faces, the drop around it, colour and the building map. It learned from 60 clouds, 48 of them made from 24 Swiss places. It replaces the fixed limits `sure`, `min_m2`, `wide_m` and `min_wide_share`, which are only used when the judge cannot run.
- **The building map works now.** The step that loads building outlines (Overture Maps: OpenStreetMap, Microsoft, Google, Esri) was never installed by the setup, so earlier versions ran without it and only wrote a warning. The run now prints `building map: 124 outlines used` or `NOT USED` with the reason. Outlines are moved by up to 4 m to fit the cloud. The map needs a coordinate system in the file and internet access. It only helps: the judge has learned that maps have gaps and can be old.
- Tiled runs load the outlines once for the whole cloud.
- Tested on places neither model had learned, without SPT: on eight public pieces 95.4 % of the points called building are building (91.4 % before), building overlap 83.3 % (78.7 %), 57 of 76 houses complete (53). Swiss drone pieces: overlap 96.0 % (94.7 %).
- Known: a building that an earlier step made is not judged again, so a dense red tree can stay building. Three small open shelters and sheds that were found before are not any more (63 of 76 found, 66 before). A narrow footbridge right beside a bigger bridge can come out as building.
- The outlines need credit, the run writes `attribution.txt` for that.
- `run_summary.json`: `building_model` has the new entry `object_judge` (`objects`, `buildings`, `map_moved_m`).
- Switch: `enabled` in `OBJECT_JUDGE`; map: `MAP_ENABLED` (`sptin_v4/config.py`).

## 4.4.1

Base: 4.4.0. No new dependency, no new model.
Files: new `sptin_v4/building/last_check.py`; changed `sptin_v4/wires/wire_support.py`, `sptin_v4/run_v4.py`, `sptin_v4/config.py`, `sptin_v4/version.py`, `tools/classify.py`, `tools/classify_tiled.py`, `tools/previews.py`.

- **New output class 17, bridge deck** (the standard LAS code). Long narrow decks among the building points that run on into the ground at one end and have lower ground on both sides. Checked on 6 km2 of the official Swiss city scan: no house taken for a bridge. Many real bridges there are not recognised and stay building. The pieces of a deck that come out as ground stay ground. Switch: `BRIDGE_ENABLED`.
- Drone data: gutters, railings and crane arms are no longer wires. A real wire is a thin line, these are strips. Crane arms that are not green stay unclassified.
- Drone data: a tower that touches a building and does not stick out of it becomes building (`TOWER_ROOF_CHECK`).
- `run_summary.json`: new entries `bridges`, `towers_on_roofs`, `crane_points`; new decisions `strip` and `beside a strip` in `wire_support`.

## 4.4.0

Base: 4.3.0. Drone data with colour only. No new dependency.
Files: changed `sptin_v4/building/building_model.py`, `sptin_v4/models/building_model.txt.gz` (trained again, must be shipped with the code), `sptin_v4/models/README.md`, `sptin_v4/config.py`, `sptin_v4/version.py`.

- The trained model has also learned a Swiss hillside, with classes copied from the official laser scan swissSURFACE3D. Garden walls, red bushes and cars turn into building less often there.
- New: the model also corrects ground against vegetation. Ground becomes vegetation where the model is very sure and the point is more than 0.5 m above the ground around it; vegetation below 1 m becomes ground where the model is sure. Existing buildings, wires, towers and poles still never change.
- Tested with models that never learned the piece (without SPT on the public pieces). Points with the right class: three Swiss pieces 93.2 % in 4.2.5 and 4.3.0, 95.5 % now; eight public pieces 89.2 % in 4.2.5, 92.5 % in 4.3.0, 93.4 % now.
- Known: tall grass can become vegetation (one public village 0.6 points worse than 4.3.0), low hedges can become ground (one in the Multan tile), and in sparse clouds some trees still become building.
- The source of the Swiss classes must be named: "Source: Federal Office of Topography swisstopo".
- Big clouds (`tools/classify_tiled.py`): tiles are sized for the memory the newer steps really use (about up to 0.65 GB per million points), and tiles running side by side share the processor cores, more than three times faster in the test. New `dev/big_picture.py` draws a top view of a big result.
- Fixed: a file or tile without any open ground (a scrap of tree tops at the edge) stopped with `IndexError`. In a tiled run a scrap that still cannot be classified (at most 2,000 points or 0.1 % of the cloud) is left unclassified and reported as `SCRAP` instead of stopping the run.
- `tools/classify_tiled.py --backup DIR`: every finished tile is also copied to DIR, and the same command on a new machine continues from there instead of starting over.
- `run_summary.json`: `building_model` has the new entries `ground_to_vegetation` and `vegetation_to_ground`.
- Settings: `plant_sure`, `plant_min_h`, `ground_sure`, `ground_max_h` in `BUILDING_MODEL`. `plant_sure` 1.0 and `ground_sure` 1.0 switch the new part off.

## 4.3.0

Base: 4.2.5. Drone data with colour only. No new dependency (LightGBM, as before).
Files: new `sptin_v4/building/building_model.py`, `sptin_v4/models/building_model.txt.gz` (1.7 MB, must be shipped with the code), `sptin_v4/models/README.md`; changed `sptin_v4/run_v4.py`, `sptin_v4/config.py`, `sptin_v4/version.py`.

- New last step: a small trained model adds buildings the rules missed. It only turns unclassified, vegetation and fence points into building, and only in patches of at least 6 m2 that are not a thin line. Ground, wires, towers, poles and existing buildings never change.
- Eight labelled pieces from places the model had not learned (without SPT): 65 of 76 houses found, 28 before.
- Known: some trees, garden walls and cars become building, most of all in sparse clouds (about 30 points per m2). Roofs that came out as ground are not covered.
- The model was trained on public data under CC BY-SA 4.0: credit and licence notes in `sptin_v4/models/README.md`.
- Run time: 5 to 75 seconds in the test files (up to 6 M points). Big clouds go through in tiles of 150 m.
- `run_summary.json`: new entry `building_model`.
- Switch: `enabled` in `BUILDING_MODEL` (`sptin_v4/config.py`). Without LightGBM or the model file the step is skipped and the run goes on.

## 4.2.5

Base: 4.2.4. Drone data with colour only. No new dependency (the new step uses LightGBM, as the self fuser does; without it the step is skipped).
Files: new `sptin_v4/vegetation/shape_first.py` and `sptin_v4/building/slope_roofs.py`; changed `sptin_v4/self_fuser.py`, `sptin_v4/vegetation/veg_engine.py`, `sptin_v4/fence/fence_shape.py`, `sptin_v4/fence/fence_v4.py`, `sptin_v4/fence/thick_objects.py`, `sptin_v4/config.py`, `sptin_v4/run_v4.py`, `sptin_v4/version.py`.

- Vegetation step: shape is asked before colour. Right after the buildings are found, a small model learns from the file itself what separates its roofs from its green plants by shape and height. Yellow, brown and faintly green points on roof-like surfaces no longer count as green in the later steps (except the fence step), and shape has a vote of its own on plant or not plant. Clearly green points on a roof-like surface lose their green only when shape is very sure and SPT agrees.
- Fixed: one green or yellow roof could make the classifier stop trusting SPT for the whole file, which also spoiled houses of normal colour. The check now only looks at rough, tree-like surfaces.
- Fixed: autumn-coloured trees came out as fence. The wide, high parts of a fence that are shaped like the trees in the file, and that SPT calls plants, become vegetation, also where the tree touches a wall.
- Fixed: level roofs built into a hillside (garages, terrace houses) came out as ground. A level, compact slab without green, 15 to 400 m2, with a drop of at least 2.2 m along part of its edge becomes building. Runs only in hilly drone files whose trees are green. Known: a paved terrace above a wall that high also becomes building; pitched or uneven roofs that come out as ground are not covered.
- Known: roofs painted leaf green mostly still come out as vegetation.
- `run_summary.json`: new entries `shape_first` and `slope_roofs`; `thick_not_fence` can have `any_colour_trees` and `any_colour_points`.
- Switches: `enabled` in `SHAPE_FIRST` and in `SLOPE_ROOFS` (`sptin_v4/config.py`). The SPT check is set by `min_scatter` and `min_rough` in `SPT_TRUST`.

- Fixed: smooth yellow parts of a building (an awning) came out as high vegetation, because yellow passes the test for green. For yellow, brown and faintly green points the self fuser no longer uses a fixed idea of green: it learns from shape which of these colours are plants in this file. Clearly green points are judged as before.
- A new building patch found by the self fuser that stands alone must not be mostly leaf green (trimmed hedges, dense crowns).
- Yellow awning in the test area: 1 % building before, 66 % now. Its edges beside trees can still be vegetation.
- `run_summary.json`: `self_fuser` has a new entry `unclear_colour` (number of 0.25 m cells judged this way).
- Switch: `COLOUR_FROM_SHAPE` in `sptin_v4/self_fuser.py`.

## 4.2.4

Base: 4.2.3. Everything below runs only on drone data (photogrammetry); airborne lidar skips these steps.

**Behaviour**

- Fixed: on hillsides, roofs, terraces and bushes came out as ground, which then also spoiled the building and vegetation classes above them. Where the terrain is steep (12 % or more) the ground filter now also runs with the hill taken out, and only points that pass both ways stay ground. Level patches standing at least 2 m above the ground all around them (roof tops) are taken out as well.
- Fixed: grey roofs with beams, solar panels or terraces that came out as vegetation. Large, high, smooth blocks without green become building. Runs only where SPT recognises trees reliably and the trees in the file are green.
- Fixed: red and purple trees that came out as fence are now vegetation, and car-sized objects that came out as fence are now unclassified (class 1).
- Wires: a line whose points are not line-like and where SPT sees no wire or pole at all is no longer accepted as a wire. Runs only where SPT recognises trees reliably.
- New last step, the self fuser (`sptin_v4/self_fuser.py`): building and vegetation are checked once more by two small LightGBM models that learn from the sure points of the same file, one from shape and one from colour (plus SPT where it is reliable). Clear mistakes are swapped, mostly green spots on roofs. Wide unclassified or fence blocks at roof height that are shaped like the roofs in the file become building. No outside data, no labels. Drone data with colour only.
- **New dependency: `lightgbm`** (MIT licence, 4.7.0 tested; in `requirements-windows.txt`). Without it the step is skipped, the run goes on and `run_summary.json` says so.
- Swiss hillside test area (160 m, 6.3 M points): ground 2.27 M before, 1.90 M now; building 1.35 M before, 1.57 M now; high vegetation 1.52 M before, 1.79 M now; fence 85,000 before, 37,000 now.
- Multan tile (flat, checked without SPT): 2889 of 419,439 points differ, nearly all vegetation to building on roofs.
- Run time: the ground step takes about 2 to 10 seconds longer on steep files, the self fuser 4 to 35 seconds (6 M points).
- `run_summary.json`: new entries `steep_ground`, `thick_not_fence`, `grey_blocks` and `self_fuser`.
- Switches in `sptin_v4/config.py`: `enabled` in `STEEP_GROUND`, `THICK_NOT_FENCE`, `GREY_BLOCKS` and `SELF_FUSER`; `WIRE_NO_SIGN_MAX_SPT = -1` switches the wire rule off.

**Known open problems (not fixed in this version)**

- Drone data: small green patches can remain on roofs, mostly at edges and on planted terraces. Houses right on top of a steep ridge can still be partly ground.
- Foot bridges and raised walkways can come out as building (there is no bridge class).
- Garden walls and terrace edges can come out as fence. Cars cut by the edge of the file can still be fence.
- Vans can come out as building; small garden sheds as vegetation or unclassified.

## 4.2.3

Base: 4.2.2. Everything below runs only on drone data (photogrammetry); airborne lidar skips these steps.

**Behaviour**

- Fixed: flat roofs and terraces that came out as high vegetation. Level, smooth floors that are not green are kept out of the crown check, and missed terraces join their house. Grey balconies, awnings and railings beside a house become building; this part only runs where SPT recognises trees reliably and the trees in the file are green.
- Fixed: parked cars that came out as part fence, part vegetation. A free-standing, car-sized object that is not green is now taken as a whole and becomes unclassified (class 1; there is no car class). Needs points at most 0.2 m apart.
- Vegetation now needs green close by, not just somewhere in the same connected object. Grey patches leave the vegetation: house parts become building, the rest class 1.
  - Runs only in files where the trees away from houses are at least 85 % green.
  - Brown and red trees are kept by their shape, which is learned from the file itself (its green trees against its buildings), and by SPT where it is reliable. No outside data, no labels.
- Swiss town test area (160 m, 13.5 M points): building 3.49 M before, 3.90 M now; high vegetation 3.33 M before, 2.92 M now; fence 102,000 before, 91,000 now; 9 parked cars found.
- Unclassified goes up (same area: 20,000 before, 98,000 now), because cars and grey clutter are no longer called fence or vegetation.
- Multan tile: 869 of 419,439 points differ, 768 of them now unclassified.
- `run_summary.json`: new entries `flat_roofs`, `parked_cars` and `plant_proof`.
- Switches in `sptin_v4/config.py`: `enabled` in `FLAT_ROOFS`, `CARS` and `PLANT_PROOF`.

**Known open problems (not fixed in this version)**

- Drone data: vans can come out as building; cars close to a wall, a bush or each other can still be partly fence.
- Small objects such as a trampoline or terrace furniture can come out as fence. Small garden sheds can come out as vegetation or unclassified.
- Some balcony edges and planted balconies stay vegetation.
- A small brown or leafless bush right beside a house can become building or unclassified.
- The wire check has not been tried on real power lines in drone data, or on wires that run close along a building.
- A bridge can come out partly building, partly vegetation. Water comes out as ground.

**Files**

- New:
  - `sptin_v4/building/flat_roofs.py`
  - `sptin_v4/cars.py`
  - `sptin_v4/vegetation/plant_proof.py`
- Changed:
  - `sptin_v4/config.py`
  - `sptin_v4/run_v4.py`
  - `sptin_v4/vegetation/crown_check.py`
  - `sptin_v4/version.py`
- Deleted: none.

**Dependencies, models, input fields, class codes:** unchanged.

## 4.2.2

Base: 4.2.1.

**Behaviour**

- Fixed: walls, roof edges and other house parts that came out as vegetation or unclassified in drone data.
  - Wall points next to a roof now join the house in all drone data. Before, this step switched itself off when facades were visible.
  - Leftover pieces that touch a house (dormers, roof edges) join it when SPT sees building there and they are not green. This only runs in files where SPT recognises trees reliably.
  - Swiss town test area (160 m): building points 2.94 M before, 3.53 M now; unclassified 252,000 before, 20,000 now.
  - Unchanged, no point different: three airborne lidar files (Ouistreham and two with power lines) and the Multan tile.
- `run_summary.json`: new entry `house_parts` (points and pieces that joined a house, and pieces standing alone that were left as they were).
- Switches in `sptin_v4/config.py`: `skin_all_drone` in `PHASE5`, and `enabled` in `HOUSE_PARTS`.

**Known open problems (not fixed in this version)**

- Flat-roofed houses in drone data: terraces and light roof borders can still come out as vegetation.
- A brown or leafless tree touching a wall can lose a few points to the house.
- The wire check has not been tried on real power lines in drone data, or on wires that run close along a building.
- Drone data: parked cars can come out as fence (class 20).
- A bridge can come out partly building, partly vegetation. Water comes out as ground.

**Files**

- New: `sptin_v4/building/house_parts.py`
- Changed:
  - `sptin_v4/building/edge_refine.py`
  - `sptin_v4/config.py`
  - `sptin_v4/run_v4.py`
  - `sptin_v4/version.py`
- Deleted: none.

**Dependencies, models, input fields, class codes:** unchanged.

## 4.2.1

Base: 4.2.0.

**Behaviour**

- Fixed: false wires (class 14) along roof edges and ridges in drone data, and the false towers (class 15) they caused. Every wire found is now checked before the tower step: a line that lies on a roof, or runs along the top of a facade, is dropped.
  - Swiss town test area (160 m): 5 false wires and 3 false towers before, none now.
  - Real power lines unchanged: on two airborne lidar files all 109 wires and 24 towers are kept, with no point changed. Ouistreham and the Multan tile are unchanged too.
- `run_summary.json`: new entry `wire_support` lists every wire found and why it was kept or dropped. `wires` has a new count, `dropped_spans`.
- Switch: `WIRE_SUPPORT_ENABLED` in `sptin_v4/config.py`.

**Known open problems (not fixed in this version)**

- Points of the former false towers often come out as vegetation or unclassified instead of building.
- The wire check has not been tried on real power lines in drone data, or on wires that run close along a building.
- Drone data: parked cars can come out as fence (class 20).
- A bridge can come out partly building, partly vegetation. Water comes out as ground.

**Files**

- New: `sptin_v4/wires/wire_support.py`
- Changed:
  - `sptin_v4/config.py`
  - `sptin_v4/wires/wire_engine.py`
  - `sptin_v4/version.py`
- Deleted: none.

**Dependencies, models, input fields, class codes:** unchanged.

## 4.2.0

Base: 4.1.0.

**Behaviour**

- Better trees on drone data (photogrammetry without laser echoes). Airborne lidar is not affected: Ouistreham gives exactly the same result as 4.1.0.
  - Tree crowns merged into a roof are cut out again. Leafy patches and dome-shaped rough patches of 25 m² or more inside a building become vegetation.
  - Crown check: tree crowns next to clear tree seeds are filled in, including grey and shaded parts. Small building spots ringed by trees become vegetation.
  - Whole tree crowns are recognised by their shape (rough, curved surface with some green). This works even when the crown is not very green, as in Multan.
  - Roof protection: large smooth roof surfaces are protected, so none of the above turns real roofs into trees.
  - Each file now measures how far it can trust the SPT model on trees. Where SPT is reliable (Switzerland, Ouistreham), points it calls building are kept as building, which keeps pitched tile roofs intact. Where it is not (Multan), the geometry and colour rules decide.
  - Results: Swiss town test area: 21.7% building (4.1.0: 21.5%), with more trees cut out of roofs. Multan: about 2,000 more crown points correctly vegetation; 429 roof-edge points (0.5%) changed on the Multan tile.
- Faster reading and writing of .laz files, spread over all cores (same points, only faster). This needs the `lazrs` package; without it the classifier reads and writes as before, on one core.
- `run_summary.json`: class shares are now counted after the last vegetation step, so they match the written file.

**Known open problems (not fixed in this version)**

- Drone data: a few house roofs can get false towers (class 15) and false wires (class 14) along ridges.
- Drone data: parked cars can come out as fence (class 20).
- A bridge can come out partly building, partly vegetation. Water comes out as ground.

**Files**

- New: `sptin_v4/vegetation/crown_check.py`
- Changed:
  - `sptin_v4/config.py`
  - `sptin_v4/referee.py`
  - `sptin_v4/run_v4.py`
  - `sptin_v4/vegetation/veg_engine.py`
  - `sptin_v4/parallel.py`
  - `sptin_v4/io_las.py`
  - `sptin_v4/io_out.py`
  - `sptin_v4/version.py`
- Deleted: none.

**Dependencies:** no new required ones. Optional: the `lazrs` package makes .laz reading and writing use all cores.

**Models, input fields, class codes:** unchanged.

## 4.1.0

Base: the first viewer-worker hand-over (worker with SPDALES1 / SPDLAB01, offline by default).

**Behaviour**

- New: building / vegetation referee (`sptin_v4/referee.py`). The vegetation engine now also scores accepted buildings. A building whose plant evidence clearly beats its building evidence is released to vegetation.
  - Fixes trees classified as buildings on drone data: 43 objects on the 61 M point Multan cloud.
  - No change on Ouistreham or the Multan tile.
- Faster, identical output. Spread over all cores:
  - fence bands × raster blocks
  - building normal dispersion

  The tower check no longer rescans the whole grid per tall object. The 61 M point Multan cloud now takes 6.4 min instead of 11.4 min on 12 cores, with 0 of 61,570,404 labels different. Peak memory is 17.0 GB instead of 20.9 GB.
- `labels.json`: `versions.classifier` now comes from `sptin_v4/version.py`. It no longer queries git, which reported the viewer's commit.

**Files**

- New:
  - `sptin_v4/referee.py`
  - `sptin_v4/parallel.py`
  - `sptin_v4/version.py`
  - `CHANGES.md`
- Changed:
  - `sptin_v4/run_v4.py`
  - `sptin_v4/config.py`
  - `sptin_v4/vegetation/veg_engine.py`
  - `sptin_v4/fence/fence_shape.py`
  - `sptin_v4/wires/wire_engine.py`
  - `sptin_v4/building/point_geometry.py`
  - `tools/viewer_worker.py`: the progress function is no longer annotated, so the Cython build needs no exception for it.
- Deleted: none.

**Dependencies, models, input fields, class codes:** unchanged.

**Notes for the build**

- `tools/previews.py` is still imported by the classifier (rasters, run_v4).
- Threads: the worker uses all cores by default. The environment variable `SPTIN_WORKERS=<n>` caps the thread count, for example to leave cores for the viewer.
