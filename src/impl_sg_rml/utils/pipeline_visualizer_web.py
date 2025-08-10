"""
utils/pipeline_visualizer_web.py

A lightweight interactive web viewer (Flask + Cytoscape.js) to visualize
your registered pipelines — similar vibe to kedro-viz.

Run:
  python -m impl_sg_rml.utils.pipeline_visualizer_web \
      --config-path conf/base \
      --host 0.0.0.0 --port 5001

Open your browser at http://localhost:5001 and pick a pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from flask import Flask, jsonify, request, Response

from impl_sg_rml.core.context import ProjectContext
from impl_sg_rml.core.pipeline import Pipeline
from impl_sg_rml.core.decorators import get_registered_pipelines
from impl_sg_rml.utils.pipeline_run import build_bipartite_graph  # reuse graph builder
from impl_sg_rml.utils.logging_utils import setup_logger


logger = logging.getLogger(__name__)
app = Flask(__name__)

# We keep a global-ish context so you can hot-switch between pipelines
_CTX: Optional[ProjectContext] = None
_PIPELINES: Dict[str, Pipeline] = {}


# --------------------------------------------------------------------------------------
# Flask API
# --------------------------------------------------------------------------------------
@app.route("/api/pipelines", methods=["GET"])
def api_pipelines() -> Response:
    """Return the list of registered pipelines."""
    return jsonify(sorted(list(_PIPELINES.keys())))


@app.route("/api/graph", methods=["GET"])
def api_graph() -> Response:
    """
    Return the graph for a given pipeline in Cytoscape.js format.

    Query params:
      name: pipeline name (required)
    """
    name = request.args.get("name")
    if not name:
        return jsonify({"error": "Missing 'name' query parameter"}), 400
    if name not in _PIPELINES:
        return jsonify({"error": f"Unknown pipeline '{name}'"}), 404

    g, layers = build_bipartite_graph(_PIPELINES[name])

    # Convert to cytoscape elements
    elements: List[Dict] = []
    for n, data in g.nodes(data=True):
        elements.append({
            "data": {
                "id": n,
                "label": data.get("label", n),
                "kind": data.get("kind", "node"),
                "layer": layers.get(n, "default"),
            }
        })
    for u, v in g.edges:
        elements.append({"data": {"id": f"{u}->{v}", "source": u, "target": v}})

    payload = {
        "name": name,
        "elements": elements,
        "stats": {
            "num_task_nodes": sum(1 for _, d in g.nodes(data=True) if d.get("kind") == "node"),
            "num_datasets": sum(1 for _, d in g.nodes(data=True) if d.get("kind") == "data"),
            "num_edges": g.number_of_edges(),
        },
    }
    return jsonify(payload)


@app.route("/", methods=["GET"])
def index() -> Response:
    """Serve a tiny single-file viewer using Cytoscape.js."""
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Pipeline Visualizer</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    html, body {{ height: 100%; margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto; }}
    #topbar {{
      display: flex; align-items: center; gap: 12px; padding: 12px 16px;
      border-bottom: 1px solid #e5e7eb; background: #f9fafb; position: sticky; top:0;
    }}
    #cy {{ width: 100%; height: calc(100% - 58px); }}
    select, button {{
      padding: 8px 10px; border: 1px solid #d1d5db; border-radius: 8px; background: white;
    }}
    .badge {{ display:inline-block; padding:2px 8px; border-radius:9999px; font-size:12px; }}
    .muted {{ color:#6b7280; }}
  </style>
  <script src="https://unpkg.com/cytoscape@3.26.0/dist/cytoscape.min.js"></script>
</head>
<body>
  <div id="topbar">
    <div style="font-weight:700;">Pipeline Visualizer</div>
    <select id="pipelineSelect"></select>
    <span id="stats" class="muted"></span>
    <div style="flex:1"></div>
    <button id="fitBtn">Fit</button>
    <button id="expandBtn">Expand</button>
  </div>
  <div id="cy"></div>
  <script>
    let cy;

    async function fetchPipelines() {{
      const res = await fetch('/api/pipelines');
      const names = await res.json();
      const sel = document.getElementById('pipelineSelect');
      sel.innerHTML = names.map(n => `<option value="${{n}}">${{n}}</option>`).join('');
      if (names.length) loadGraph(names[0]);
      sel.onchange = () => loadGraph(sel.value);
    }}

    function styleForLayer(layer) {{
      const colors = {{
        "data": "#6baed6",
        "raw": "#fd8d3c",
        "intermediate": "#74c476",
        "model": "#9e9ac8",
        "feature": "#31a354",
        "report": "#e377c2",
        "default": "#ffdf70"
      }};
      return colors[layer] || colors["default"];
    }}

    async function loadGraph(name) {{
      const res = await fetch(`/api/graph?name=${{encodeURIComponent(name)}}`);
      const payload = await res.json();
      const elements = payload.elements;

      // Build Cytoscape instance
      if (cy) cy.destroy();
      cy = cytoscape({{
        container: document.getElementById('cy'),
        wheelSensitivity: 0.2,
        elements,
        layout: {{ name: 'dagre', rankDir: 'LR' }},
        style: [
          {{
            selector: 'node[kind = "data"]',
            style: {{
              'shape': 'round-rectangle',
              'background-color': ele => styleForLayer(ele.data('layer')),
              'label': 'data(label)',
              'text-valign': 'center',
              'text-halign': 'center',
              'font-size': 10,
              'padding': '6px',
              'border-width': 1,
              'border-color': '#374151',
              'width': 'label',
              'height': 'label'
            }}
          }},
          {{
            selector: 'node[kind = "node"]',
            style: {{
              'shape': 'round-rectangle',
              'background-color': ele => styleForLayer(ele.data('layer')),
              'label': 'data(label)',
              'text-wrap': 'wrap',
              'text-max-width': 160,
              'font-size': 11,
              'padding': '8px',
              'border-width': 1,
              'border-color': '#111827',
              'width': 'label',
              'height': 'label'
            }}
          }},
          {{
            selector: 'edge',
            style: {{
              'curve-style': 'bezier',
              'target-arrow-shape': 'triangle',
              'width': 1.5,
              'line-color': '#9ca3af',
              'target-arrow-color': '#9ca3af'
            }}
          }},
          {{
            selector: ':selected',
            style: {{
              'border-width': 3,
              'border-color': '#111827',
              'line-color': '#111827',
              'target-arrow-color': '#111827'
            }}
          }}
        ]
      }});

      // Simple layout fallback if dagre not available
      try {{
        await cy.layout({{ name: 'dagre', rankDir: 'LR' }}).run();
      }} catch (e) {{
        cy.layout({{ name: 'breadthfirst', directed: true }}).run();
      }}

      document.getElementById('stats').innerText =
        `tasks: ${{payload.stats.num_task_nodes}}  ·  datasets: ${{payload.stats.num_datasets}}  ·  edges: ${{payload.stats.num_edges}}`;

      cy.on('tap', 'node', (evt) => {{
        const d = evt.target.data();
        alert(`${{d.kind.toUpperCase()}}\\n${{d.label}}\\nlayer: ${{d.layer}}`);
      }});
    }}

    document.getElementById('fitBtn').onclick = () => cy && cy.fit();
    document.getElementById('expandBtn').onclick = () => cy && cy.zoom(cy.zoom() * 1.2);

    fetchPipelines();
  </script>
  <!-- Dagre layout (optional, improves layered look) -->
  <script src="https://unpkg.com/dagre@0.8.5/dist/dagre.min.js"></script>
  <script src="https://unpkg.com/cytoscape-dagre@2.5.0/cytoscape-dagre.js"></script>
</body>
</html>
"""
    return Response(html, mimetype="text/html")


# --------------------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------------------
def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Interactive pipeline visualizer (web).")
    p.add_argument("--config-path", required=True, help="Path to configuration directory (e.g., conf/base)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", default=5001, type=int)
    p.add_argument("--debug", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    global _CTX, _PIPELINES
    args = _parse_args(argv)

    setup_logger("pipeline_visualizer_web")
    _PIPELINES = get_registered_pipelines()

    # Keep a context so we can access parameters/env if needed later
    _CTX = ProjectContext(config_path=args.config_path)
    _CTX.__enter__()  # enter explicitly; we purposefully keep it alive with the webserver

    logger.info("Loaded pipelines: %s", list(_PIPELINES))
    logger.info("Starting server at http://%s:%s", args.host, args.port)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
