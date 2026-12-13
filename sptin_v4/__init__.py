import os as _os

# Colab exports MPLBACKEND=module://matplotlib_inline... which separate Python environments
# (e.g. the PDAL env) cannot load. Fall back to the file-only Agg backend.
if _os.environ.get("MPLBACKEND", "").startswith("module://"):
    _os.environ["MPLBACKEND"] = "Agg"
