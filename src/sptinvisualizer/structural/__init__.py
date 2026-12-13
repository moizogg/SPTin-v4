"""SPTinVisualizer v8.5 — Structural Intelligence & Global Classification Refinement.

Provides structure-aware, memory-efficient post-inference refinement reusing
existing DALES SPT and GridNet-HD probability caches:
- Stage A: Sparse PCGrid 2D/3D clustering and corridor topology (`pcgrid_topology`)
- Stage B: Global per-span 3D catenary reconstruction (`catenary_corridor`)
- Stage C: Bottom-up grounded pole & tower instance refinement (`support_instances`)
- Stage D: Sparse superpoint graph CRF/MRF joint inference (`superpoint_graph`, `graph_crf`)
- Stage E: Multi-cue superpoint vegetation evidence (`vegetation_evidence`)
- End-to-end low-RAM pipeline & 4-config ablation runner (`v8_5_pipeline`)
"""

from __future__ import annotations

__all__ = [
    "vegetation_evidence",
    "pcgrid_topology",
    "support_instances",
    "catenary_corridor",
    "superpoint_graph",
    "graph_crf",
    "v8_5_pipeline",
]
