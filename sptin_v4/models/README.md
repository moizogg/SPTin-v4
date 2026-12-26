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
