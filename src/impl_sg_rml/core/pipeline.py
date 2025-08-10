# src/impl_sg_rml/core/pipeline.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Callable, Dict, Any, Optional, Union
import logging
import networkx as nx
from functools import lru_cache
from hashlib import md5
import pickle
from dataclasses import dataclass
from datetime import datetime

from impl_sg_rml.io.data_catalog import DataCatalog
from impl_sg_rml.core.decorators import log_execution, time_execution

logger = logging.getLogger(__name__)


@dataclass
class Node:
    """
    A pipeline step.

    func must accept the datasets named in `inputs` as keyword args,
    plus a `parameters` dict. It should return either:
      - a dict {output_name: data}, or
      - a single object (then the first `outputs[0]` is used).
    """
    name: str
    func: Callable[..., Any]
    inputs: List[str]
    outputs: List[str]
    tags: Optional[List[str]] = None

    def _compute_cache_key(self, kwargs: Dict[str, Any], parameters: Dict[str, Any]) -> str:
        """Compute cache key based on inputs and parameters."""
        cache_dict = {
            'name': self.name,
            'inputs': kwargs,
            'parameters': parameters
        }
        return md5(pickle.dumps(cache_dict)).hexdigest()
    
    @log_execution
    @time_execution
    @lru_cache(maxsize=128)
    def run(self, catalog: DataCatalog, parameters: Dict[str, Any]) -> Dict[str, Any]:
        # Load inputs from catalog
        kwargs = {inp: catalog.load(inp) for inp in self.inputs}
        # Execute user function
        result = self.func(**kwargs, parameters=parameters)
        # Normalize to dict
        if not isinstance(result, dict):
            result = {self.outputs[0]: result}
        # Save outputs
        for out_name, data in result.items():
            catalog.save(out_name, data)
        return result

@dataclass
class NodeStats:
    start_time: datetime
    end_time: Optional[datetime] = None
    status: str = "pending"
    error: Optional[Exception] = None

class Pipeline:
    """
    A DAG of Nodes connected implicitly via dataset names:
    if node A produces dataset X and node B lists X in inputs → edge A -> B.
    """
    def __init__(self, nodes: List[Node]):
        self.nodes = list(nodes)
        self.graph = self._build_graph()

    def _build_graph(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for node in self.nodes:
            g.add_node(node.name, node=node, inputs=set(node.inputs), outputs=set(node.outputs))
        # create edges by dataset dependency
        for a in self.nodes:
            a_out = set(a.outputs)
            for b in self.nodes:
                if a is b:
                    continue
                if a_out & set(b.inputs):
                    g.add_edge(a.name, b.name)
        # sanity-check DAG
        if not nx.is_directed_acyclic_graph(g):
            raise ValueError("Pipeline contains a cycle. Check node inputs/outputs.")
        return g

    # --------- selection helpers ---------

    def only_nodes(self, node_names: List[str]) -> Pipeline:
        keep = {n for n in node_names}
        filtered = [self.graph.nodes[n]['node'] for n in self.graph.nodes if n in keep]
        return Pipeline(filtered)

    def only_nodes_with_tags(self, tags: List[str]) -> Pipeline:
        tags = set(tags or [])
        filtered = []
        for n in self.graph.nodes:
            node: Node = self.graph.nodes[n]['node']
            if tags & set(node.tags or []):
                filtered.append(node)
        return Pipeline(filtered)

    def from_inputs(self, inputs: List[str]) -> Pipeline:
        """Keep nodes reachable from any node that *consumes* these datasets."""
        seeds = [n for n in self.graph.nodes if set(self.graph.nodes[n]['node'].inputs) & set(inputs)]
        keep = set()
        for s in seeds:
            keep |= set(nx.descendants(self.graph, s)) | {s}
        filtered = [self.graph.nodes[n]['node'] for n in self.graph.nodes if n in keep]
        return Pipeline(filtered)

    def to_outputs(self, outputs: List[str]) -> Pipeline:
        """Keep nodes that eventually produce any of these datasets."""
        producers = [n for n in self.graph.nodes if set(self.graph.nodes[n]['node'].outputs) & set(outputs)]
        keep = set()
        for p in producers:
            keep |= set(nx.ancestors(self.graph, p)) | {p}
        filtered = [self.graph.nodes[n]['node'] for n in self.graph.nodes if n in keep]
        return Pipeline(filtered)

    def describe(self) -> str:
        lines = ["Pipeline:"]
        for n in nx.topological_sort(self.graph):
            node: Node = self.graph.nodes[n]['node']
            lines.append(f"- {node.name}: inputs={node.inputs} -> outputs={node.outputs} tags={node.tags}")
        return "\n".join(lines)

    def validate(self) -> None:
        """Validate pipeline structure and dependencies."""
        # Check for duplicate node names
        names = [node.name for node in self.nodes]
        duplicates = set([x for x in names if names.count(x) > 1])
        if duplicates:
            raise ValueError(f"Duplicate node names found: {duplicates}")

        # Check for undefined datasets
        all_outputs = set()
        for node in self.nodes:
            all_outputs.update(node.outputs)
        
        missing_inputs = set()
        for node in self.nodes:
            for input_dataset in node.inputs:
                if input_dataset not in all_outputs:
                    missing_inputs.add(input_dataset)
        
        if missing_inputs:
            raise ValueError(f"Missing input datasets: {missing_inputs}")


    # --------- execution ---------

    def run(self, catalog: DataCatalog, parameters: Dict[str, Any]) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        self.stats.clear()
        
        for n in nx.topological_sort(self.graph):
            node: Node = self.graph.nodes[n]['node']
            self.stats[node.name] = NodeStats(start_time=datetime.now())
            
            try:
                out = node.run(catalog, parameters)
                results.update(out)
                self.stats[node.name].status = "completed"
            except Exception as e:
                self.stats[node.name].status = "failed"
                self.stats[node.name].error = e
                raise
            finally:
                self.stats[node.name].end_time = datetime.now()
                
        return results

    def get_execution_summary(self) -> str:
        """Generate execution summary with timing and status information."""
        lines = ["Pipeline Execution Summary:"]
        for name, stat in self.stats.items():
            duration = (stat.end_time - stat.start_time).total_seconds() if stat.end_time else 0
            lines.append(f"Node {name}: {stat.status} ({duration:.2f}s)")
            if stat.error:
                lines.append(f"  Error: {str(stat.error)}")
        return "\n".join(lines)


def create_pipeline(*items: Union[Node, Pipeline]) -> Pipeline:
    """Compose nodes and/or sub-pipelines into a single Pipeline."""
    nodes: List[Node] = []
    for it in items:
        if isinstance(it, Node):
            nodes.append(it)
        elif isinstance(it, Pipeline):
            nodes.extend(it.nodes)
        else:
            raise TypeError(f"Unsupported pipeline element: {type(it)}")
    return Pipeline(nodes)
