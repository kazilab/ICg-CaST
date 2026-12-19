"""qAOP graph enrichment from local AOP-Wiki / AOP-DB exports."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Mapping
from typing import Any

import networkx as nx

from ..data_sources.aopwiki import _aopwiki_edges, _attributes, _edge_triples, _edges, _node_id
from ..data_sources.common import DataSourceBundle
from .bundle import CalibrationBundle


def _nodes(
    rows: Iterable[tuple[object, Mapping[str, Any]]], aliases: Mapping[str, str] | None = None
) -> dict[str, dict[str, Any]]:
    nodes: dict[str, dict[str, Any]] = {}
    skipped = 0
    for key, attrs in rows:
        node = _node_id(key, aliases)
        if node is None:
            skipped += 1
            continue
        nodes.setdefault(node, {}).update(_attributes(attrs))
    if skipped:
        warnings.warn(
            f"skipped {skipped} AOP-DB rows with missing or null node IDs",
            RuntimeWarning,
            stacklevel=3,
        )
    return nodes


def _aopdb_nodes(
    aopdb: DataSourceBundle, node_col: str, aliases: Mapping[str, str] | None = None
) -> dict[str, dict[str, Any]]:
    if aopdb.metadata.get("adapter") != "aopdb":
        raise ValueError("aopdb must be a bundle from load_aopdb_export")
    if node_col not in aopdb.data.columns:
        raise ValueError(
            f"AOP-DB bundle missing node column {node_col!r}; available columns: {list(aopdb.data.columns)}"
        )
    rows = aopdb.data.to_dict(orient="records")
    return _nodes(((row.pop(node_col), row) for row in rows), aliases)


def _merge_graph(
    graph: nx.DiGraph,
    edges: Iterable[dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
    provenance: Mapping[str, Any],
) -> nx.DiGraph:
    """Apply normalized records to an owned graph, preserving existing node types."""
    for source, target, attrs in _edge_triples(edges):
        for node in (source, target):
            if node not in graph:
                graph.add_node(node, node_type="enriched", source_name="AOP-Wiki")
        graph.add_edge(source, target)
        edge = graph[source][target]
        edge.update(attrs)
        edge.setdefault("source_name", "AOP-Wiki")
    for node, attrs in nodes.items():
        if node not in graph:
            graph.add_node(node, node_type="enriched")
        graph.nodes[node].update(attrs)
        graph.nodes[node].setdefault("source_name", "AOP-DB")
    if provenance:
        previous = graph.graph.get("provenance", {})
        if isinstance(previous, str):  # GraphML stores nested records as JSON.
            previous = json.loads(previous)
        if not isinstance(previous, Mapping):
            raise ValueError("graph provenance must be a mapping or a JSON object")
        graph.graph["provenance"] = {**previous, **provenance}
    return graph


def _apply_graph_calibration(graph: nx.DiGraph, calibration: CalibrationBundle) -> nx.DiGraph:
    """Normalize records from saved or manually constructed bundles too."""
    calibration.validate_graph_fields()
    return _merge_graph(
        graph,
        _edges(calibration.graph_edges or []),
        _nodes((calibration.graph_node_attributes or {}).items()),
        calibration.provenance,
    )


def enrich_theory_graph(
    base: nx.DiGraph,
    aopwiki: DataSourceBundle | None = None,
    aopdb: DataSourceBundle | None = None,
    node_alias_map: Mapping[str, str] | None = None,
    aopdb_node_column: str = "node_id",
) -> nx.DiGraph:
    """Return a copy of ``base`` enriched with AOP-Wiki edges and AOP-DB metadata.

    Node IDs are trimmed. Rows missing an ID are skipped with a warning.
    Missing attribute values do not overwrite existing metadata.

    Args:
        base: default theory graph from :func:`icg_cast.graph.build_theory_graph`.
        aopwiki: optional AOP-Wiki adapter bundle with ``source`` / ``target``
            columns (legacy ``from`` / ``to`` also accepted). New nodes have
            ``source_name='AOP-Wiki'`` and ``node_type='enriched'``.
        aopdb: optional AOP-DB adapter bundle. Each row's columns are attached
            as node attributes for the node identified by ``aopdb_node_column``.
            Rows referring to unknown nodes are recorded as new ``enriched``
            nodes.
        node_alias_map: optional rename to harmonise external node names with
            the default theory-graph vocabulary (e.g. ``{"DNA adducts":
            "DNA_adducts"}``).

    Returns:
        A new ``nx.DiGraph`` with the enrichment applied. ``base`` is not
        mutated.
    """
    edges = _aopwiki_edges(aopwiki, node_alias_map) if aopwiki is not None else []
    nodes = _aopdb_nodes(aopdb, aopdb_node_column, node_alias_map) if aopdb is not None else {}
    provenance = {}
    if aopwiki is not None:
        provenance["aopwiki"] = dict(aopwiki.provenance)
    if aopdb is not None:
        provenance["aopdb"] = dict(aopdb.provenance)
    return _merge_graph(base.copy(), edges, nodes, provenance)
