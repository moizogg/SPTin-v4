# building_model.txt.gz

Small LightGBM model that finds buildings the rules missed (`sptin_v4/building/building_model.py`, version 4.3.0).

**Training data.** ODMSemantic3D by the OpenDroneMap contributors, https://github.com/OpenDroneMap/ODMSemantic3D, licence CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Nine labelled drone photo clouds from eight places; `classified2` was left out (almost no labels). Changes made: thinned, cut to 0.25 m cells, roads joined with ground. The clouds themselves are not in this repository.

**Licence.** CC BY-SA allows commercial use, asks for credit and that adapted versions are shared under the same licence. Whether a trained model counts as an adapted version is not settled; have it checked before the classifier is sold. Without this file the step is skipped and the classifier works as before.

**Train again.** `dev/train_building_model.py`.

**Scores.** Each place was tested with a model that never learned from it. Classifier 4.2.5 without SPT, then with the model on top. Houses: at least 20 m2, found when more than half of the points are building. "Right": share of the building points that really are building.

| Piece | Houses | 4.2.5 | with model | Right with model |
|---|---|---|---|---|
| Kadluby, 1 | 17 | 3 | 15 | 97 % |
| JW Cate | 2 | 1 | 2 | 100 % |
| Waterbury | 13 | 9 | 11 | 93 % |
| Toledo | 4 | 0 | 4 | 60 % |
| Kadluby, 2 | 11 | 1 | 10 | 98 % |
| Walter | 15 | 10 | 11 | 98 % |
| Wietrznia | 12 | 2 | 10 | 89 % |
| Aukerman | 2 | 2 | 2 | 99 % |

The settings (`BUILDING_MODEL` in `sptin_v4/config.py`) were chosen on the first four pieces only.
