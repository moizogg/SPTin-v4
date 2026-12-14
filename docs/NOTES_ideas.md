# Ideas and stop-gaps worth keeping

## Pylon / mast bodies from SPT pole tops (Phase 6, Dec 2026)

**Problem.** SPT (DALES weights) labels only the top of a lattice pylon as `pole`/`wire`; the
lattice body below ~15 m comes out as `vegetation` (cables file: 100% veg at 1-15 m). Our own
vegetation vote also called the body high vegetation (steel lattice scatters points like a crown).

**Rule** (`sptin_v4/vegetation/veg_engine.py: pole_columns`, switch `C.POLE_COLUMNS_ENABLED`):
take the footprint of SPT pole tops (cells with >= `POLE_TOP_MIN_PTS` points with p_pole > 0.5),
grow it by `POLE_COLUMN_GROW_M` (1 m), fill holes; every vegetation point in that column with
HAG >= 1 m that is not green (exg_rel > 1.9 or ndvi > 0.15 = green, never flipped) -> class 1.
Only `pole` is used for the footprint, never `wire`, so trees under spans are untouched.

**Result on "cables PCD las.las"** (8.0 M pts, single return): 38,477 points moved veg -> class 1.
Pylon box by height: 1-5 m 83% class 1, 5-10 m 89%, 10-15 m 96%, 15-30 m 99-100% (before: 0%).
High-veg share 32.0% -> 31.8%; trees beside the pylon stayed green.

**Why it may matter more later.** It is the first "object-from-expert-anchor" rule: an expert finds
a reliable part (the top), geometry extends it to the whole object. The same pattern could drive the
dedicated wire/pole stage, and possibly buildings (SPT-confident patches starting candidates, e.g.
thin-coverage roof M1 on the cables file that geometry never seeded).

**Known risks (not yet guarded).**
1. SPT calls part of a tree `pole` -> a ~1 m column of that tree flips, if not green. Leafless/dry
   trees and files without RGB have no green protection.
2. Non-green bushes right under the crossarms flip.

**Safety checks to add before trusting it widely.**
- A pole-top patch needs enough pole points (e.g. >= 30 per connected footprint, not >= 5 per cell).
- Pole points must sit at the top of their column (median HAG of pole points >= ~0.6 x column max
  HAG); pole points mid-crown are SPT mistakes.
- Measure: run SPT on files without pylons (Ouistreham, Multan, Sample PCD) and check
  `pole_column_points` is ~0.

Related: SPT pole/wire share also votes against vegetation (`dales_struct`, weight 2.0), and the
multi-return vegetation vote is skipped on single-return files.
