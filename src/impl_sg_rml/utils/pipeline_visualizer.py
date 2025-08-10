"""
utils/pipeline_run.py

Run a pipeline and (optionally) export a static picture of the pipeline DAG
(nodes, datasets, layers, and connections).

Usage:
  python -m impl_sg_rml.utils.pipeline_run \
      --config-path conf/base \
      --pipeline-name data_prep \
      --export graphs/data_prep.png
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import networkx as nx

from impl_sg_rml.core.context import ProjectContext
from impl_sg_rml.core.pipeline import Pipeline, Node
from impl_sg_rml.core.decorators import get_registered_pipelines
from impl_sg_rml.utils.logging_utils import setup_logger


logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Helpers to build a bipartite graph (nodes + datasets) from a Pipeline
# --------------------------------------------------------------------------------------
def _infer_layer(tags: Optional[List[str]]) -> str:
    """Pick a layer name from tags like 'layer:raw', else 'default'."""
    if not tags:
        return "default"
    for t in tags:
        if isinstance(t, str) and t.lower().startswith("layer:"):
            return t.split(":", 1)[1] or "default"
    return "default"


def build_bipartite_graph(pipeline: Pipeline) -> Tuple[nx.DiGraph, Dict[str, str]]:
    """
    Build a NetworkX DiGraph where we include both task nodes and dataset nodes.

    - Task nodes have ids: f"node::{node.name}"
    - Dataset nodes have ids: f"data::{dataset_name}"
    - Edges:
        data -> node (for inputs)
        node -> data (for outputs)

    Returns
    -------
    (graph, layers)
        graph: the constructed graph
        layers: mapping node_id -> layer name (for styling)
    """
    g = nx.DiGraph()
    layers: Dict[str, str] = {}

    for node in pipeline.nodes:
        n_id = f"node::{node.name}"
        g.add_node(n_id, kind="node", label=node.name)
        layers[n_id] = _infer_layer(node.tags)

        # inputs (data -> node)
        for ds in node.inputs:
            d_id = f"data::{ds}"
            if d_id not in g:
                g.add_node(d_id, kind="data", label=ds)
                layers[d_id] = "data"
            g.add_edge(d_id, n_id)

        # outputs (node -> data)
        for ds in node.outputs:
            d_id = f"data::{ds}"
            if d_id not in g:
                g.add_node(d_id, kind="data", label=ds)
                layers[d_id] = "data"
            g.add_edge(n_id, d_id)

    return g, layers


# --------------------------------------------------------------------------------------
# Drawing / exporting
# --------------------------------------------------------------------------------------
def draw_pipeline_graph(
    pipeline: Pipeline,
    out_path: Path,
    layout: str = "dot",
    figsize: Tuple[int, int] = (14, 9),
) -> Path:
    """
    Export a static image (PNG/SVG) of the pipeline DAG using NetworkX.
    If pygraphviz/pydot is installed, 'dot' layout will be used; otherwise
    spring layout is used as a fallback.

    Parameters
    ----------
    pipeline : Pipeline
    out_path : Path
        File to write (.png or .svg recommended)
    layout : str
        'dot' (graphviz) | 'spring'
    figsize : Tuple[int, int]
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    g, layers = build_bipartite_graph(pipeline)

    # Choose layout
    pos: Dict[str, Tuple[float, float]]
    use_graphviz = False
    if layout == "dot":
        try:
            from networkx.drawing.nx_agraph import graphviz_layout  # pygraphviz
            pos = graphviz_layout(g, prog="dot")
            use_graphviz = True
        except Exception:
            try:
                from networkx.drawing.nx_pydot import graphviz_layout as pydot_layout  # pydot
                pos = pydot_layout(g, prog="dot")
                use_graphviz = True
            except Exception:
                logger.warning("Graphviz not available; falling back to spring layout.")
                pos = nx.spring_layout(g, k=0.7, seed=13)
    else:
        pos = nx.spring_layout(g, k=0.7, seed=13)

    # Style
    node_colors = []
    node_sizes = []
    labels = {}
    for n, data in g.nodes(data=True):
        labels[n] = data.get("label", n)
        kind = data.get("kind", "node")
        if kind == "data":
            node_colors.append("#6baed6")  # datasets
            node_sizes.append(900)
        else:
            layer = layers.get(n, "default")
            palette = {
                "raw": "#fd8d3c",
                "intermediate": "#74c476",
                "model": "#9e9ac8",
                "feature": "#31a354",
                "report": "#e377c2",
                "default": "#ffdf70",
            }
            node_colors.append(palette.get(layer, "#ffdf70"))
            node_sizes.append(1100)

    plt.figure(figsize=figsize)
    nx.draw_networkx_edges(g, pos, arrows=True, node_size=node_sizes, alpha=0.35, width=1.5)
    nx.draw_networkx_nodes(g, pos, node_color=node_colors, node_size=node_sizes, linewidths=0.5, edgecolors="#444444")
    nx.draw_networkx_labels(g, pos, labels=labels, font_size=9)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200 if out_path.suffix.lower() == ".png" else None, bbox_inches="tight")
    plt.close()
    logger.info("Pipeline graph exported: %s", out_path)
    return out_path


# --------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------
def run_pipeline(
    config_path: str,
    pipeline_name: str,
    params: Optional[Dict] = None,
    export: Optional[str] = None,
) -> Dict[str, object]:
    """
    Execute a registered pipeline by name. Optionally export a static diagram.

    Returns the pipeline results dictionary.
    """
    setup_logger("pipeline_run")
    pipelines = get_registered_pipelines()
    if pipeline_name not in pipelines:
        raise ValueError(f"Unknown pipeline: {pipeline_name}. Available: {list(pipelines)}")

    with ProjectContext(config_path=config_path) as context:
        logger.info("Starting pipeline '%s' ...", pipeline_name)
        results = context.run(pipeline_name, params or {})

        if export:
            out_path = Path(export)
            draw_pipeline_graph(pipelines[pipeline_name], out_path)

        logger.info("Pipeline '%s' completed.", pipeline_name)
        return results


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run a pipeline and export a static graph.")
    p.add_argument("--config-path", required=True, help="Path to configuration directory (e.g., conf/base)")
    p.add_argument("--pipeline-name", required=True, help="Registered pipeline name")
    p.add_argument("--export", help="Optional output image path (e.g., graphs/pipeline.png)")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    run_pipeline(args.config_path, args.pipeline_name, export=args.export)
