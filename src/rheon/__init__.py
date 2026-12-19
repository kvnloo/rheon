"""
Rheon: Self-Calibrating Manifold Flow, Persistent-Cohomology Cycle, and Cell-Fate Inference.
"""
from .model import Rheon
from .anndata_io import embed_anndata, fit_anndata, project_velocity_to_embedding
from .drivers import score_switch_genes, rank_driver_genes

__version__ = "0.7.0"
__all__ = [
    "Rheon",
    "embed_anndata",
    "fit_anndata",
    "project_velocity_to_embedding",
    "score_switch_genes",
    "rank_driver_genes",
]
