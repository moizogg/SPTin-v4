"""Development truth sets (my visual checks of chips/overlays), per candidate id of the saved dev runs."""
OUIST = ("ouistreham_crop", "/home/claude/dev_out/d_new.pkl",
         [3, 19, 24, 44, 50, 34, 93, 58, 71, 67, 23, 42, 75, 79, 82, 4, 21, 32, 55, 116],   # roofs (incl. green roofs)
         [76, 84, 109, 103, 36, 70, 12, 14, 8, 35, 51, 11, 22, 28, 72, 73])               # vegetation + 2 vans
MULTAN = ("multan", "/home/claude/dev_out/multan_d.pkl",
          [1, 2, 3, 6, 7, 8, 9, 12, 13, 15, 16, 18, 21, 24, 27, 29, 33, 34],              # roofs
          [4, 5, 11, 17, 19, 20, 22, 23, 26, 28, 30, 31, 32])                            # tree, bush, clutter piles
FILES = [OUIST, MULTAN]
SAMPLE = ("sample_pcd", "/home/claude/dev_out/sample_d.pkl",
          [5, 6, 7, 8, 10, 11, 14, 15],                                                  # buildings
          [1, 2, 3, 4, 9, 13, 16, 17, 18])                                               # dry shrubs / trees
FILES = [OUIST, MULTAN, SAMPLE]
CTX = {"ouistreham_crop": "/home/claude/dev_out/ctx_p4b.pkl", "multan": "/home/claude/dev_out/multan_ctx.pkl",
       "sample_pcd": "/home/claude/dev_out/sample_ctx.pkl"}
