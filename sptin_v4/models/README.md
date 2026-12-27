# building_model.txt.gz

Small LightGBM model used by `sptin_v4/building/building_model.py` (version 4.4.0): adds buildings the rules missed and corrects ground against vegetation.

**Training data**

- ODMSemantic3D by the OpenDroneMap contributors, https://github.com/OpenDroneMap/ODMSemantic3D, licence CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Nine labelled drone photo clouds from eight places; `classified2` was left out (almost no labels). Changes made: thinned, cut to 0.25 m cells, roads joined with ground.
- Three pieces of a Swiss drone cloud, classes copied from swissSURFACE3D by `dev/labels_from_swisstopo.py`. Source: Federal Office of Topography swisstopo. Free data, commercial use allowed when the source is named (https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices).

The clouds themselves are not in this repository.

**Licence.** CC BY-SA allows commercial use, asks for credit and that adapted versions are shared under the same licence. Whether a trained model counts as an adapted version is not settled; have it checked before the classifier is sold. Without this file the step is skipped and the classifier works as before.

**Train again.** `dev/train_building_model.py`.

**Scores.** Each piece was tested with a model that never learned from it (the Swiss pieces lie close together, so another Swiss region may score lower). Points with the right class, only ground / plants / buildings counted; the public pieces ran without SPT. Houses: at least 20 m2, found when more than half of the points are building.

| Piece | 4.2.5 | 4.3.0 | 4.4.0 | Houses | found 4.2.5 | found 4.4.0 |
|---|---|---|---|---|---|---|
| Swiss 1 | 89.4 % | 89.5 % | 93.8 % | 6 | 6 | 6 |
| Swiss 2 | 95.9 % | 96.1 % | 97.4 % | 5 | 5 | 5 |
| Swiss 3 | 94.3 % | 94.0 % | 95.3 % | 29 | 29 | 29 |
| Kadluby, 1 | 86.8 % | 95.9 % | 95.7 % | 17 | 3 | 15 |
| JW Cate | 94.2 % | 97.1 % | 97.0 % | 2 | 1 | 2 |
| Waterbury | 87.8 % | 90.7 % | 91.0 % | 13 | 9 | 12 |
| Toledo | 74.6 % | 76.5 % | 81.0 % | 4 | 0 | 4 |
| Kadluby, 2 * | 90.4 % | 96.7 % | 96.1 % | 11 | 1 | 10 |
| Walter * | 98.7 % | 98.9 % | 98.9 % | 15 | 10 | 11 |
| Wietrznia * | 82.6 % | 85.7 % | 88.0 % | 12 | 2 | 10 |
| Aukerman * | 98.5 % | 98.6 % | 99.3 % | 2 | 2 | 2 |

\* not used to choose the settings (`BUILDING_MODEL` in `sptin_v4/config.py`).

# object_judge.txt.gz

Three small LightGBM models, their answers are averaged. Used by `sptin_v4/building/object_judge.py` (version 4.5.0): decides for each whole object the building model marks whether it is a building.

**Training data:** 14,744 outlined objects (each object up to three times, outlined loosely, normally and tightly) from 60 clouds.

- 48 pieces from 24 Swiss places, from old towns to mountain villages, turned into drone-like clouds by `dev/make_training_places.py`. Points and classes from swissSURFACE3D, colours from SWISSIMAGE 10 cm. Source: Federal Office of Topography swisstopo. Free data, commercial use allowed when the source is named.
- The ODMSemantic3D clouds and the three Swiss drone pieces named above, with shares from building models that had not learned the place. Licence and its open question as above.
- Building outlines from the Overture Maps Foundation (OpenStreetMap contributors, Microsoft, Google, Esri Community Maps), only as the share of an object that lies inside an outline.

**Train again.** `dev/train_object_judge.py`.

**Scores.** Tested on each place with a building model and a judge that never learned from it, starting from the same result of the earlier steps, without SPT. Average of the pieces; overlap = shared points / points that are building in either; houses of at least 20 m2, complete = more than 80 % of the points.

| | 4.4.1 | judge, no map | judge and map |
|---|---|---|---|
| 8 public pieces: building overlap | 78.7 % | 83.0 % | 83.4 % |
| ... points called building that are building | 91.4 % | 95.1 % | 95.3 % |
| ... building points found | 85.4 % | 86.8 % | 87.1 % |
| ... houses found / complete, of 76 | 66 / 53 | 64 / 58 | 63 / 57 |
| 3 Swiss drone pieces: building overlap | 94.7 % | 95.8 % | 96.0 % |
| ... houses found / complete, of 40 | 40 / 39 | 40 / 40 | 40 / 40 |

The two or three houses that are no longer found are open sun shades beside a sports field and garden sheds.
