"""Local AOP-Wiki export adapter."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from .common import DataSourceBundle, load_table_bundle

_LEGACY_ENDPOINTS = {"source": "from", "target": "to"}


def load_aopwiki_export(path: str | Path) -> DataSourceBundle:
    """Load a user-supplied AOP-Wiki CSV/TSV/JSON export."""
    bundle = load_table_bundle(path, "AOP-Wiki", "aopwiki")
    bundle.metadata["required_columns_for_graph_mapping"] = ["source", "target"]
    return bundle


def _node_id(value: object, aliases: Mapping[str, str] | None) -> str | None:
    if not pd.api.types.is_scalar(value) or pd.isna(value):
        return None
    name = str(value).strip()
    if aliases:
        name = aliases.get(name, name).strip()
    # Older saved bundles can contain already-stringified missing IDs.
    return None if name in {"", "None", "nan", "NaN", "<NA>", "NaT"} else name


def _attributes(row: Mapping[str, Any]) -> dict[str, Any]:
    # Sparse table rows should never erase existing metadata with NaN.
    return {
        key: value for key, value in row.items() if not (pd.api.types.is_scalar(value) and pd.isna(value))
    }


def _edges(
    rows: Sequence[Mapping[str, Any]], aliases: Mapping[str, str] | None = None
) -> Iterator[dict[str, Any]]:
    skipped = 0
    for row in rows:
        edge = _attributes(row)
        for key, legacy in _LEGACY_ENDPOINTS.items():
            if key not in row and legacy in edge:
                edge[key] = edge.pop(legacy)
        source = _node_id(edge.get("source"), aliases)
        target = _node_id(edge.get("target"), aliases)
        if source is None or target is None:
            skipped += 1
            continue
        edge.update(source=source, target=target)
        yield edge
    if skipped:
        warnings.warn(
            f"skipped {skipped}/{len(rows)} calibration graph edges with missing "
            "or null source/target endpoints",
            RuntimeWarning,
            stacklevel=3,
        )


def _aopwiki_edges(
    aopwiki: DataSourceBundle, aliases: Mapping[str, str] | None = None
) -> list[dict[str, Any]]:
    if aopwiki.metadata.get("adapter") != "aopwiki":
        raise ValueError("aopwiki must be a bundle from load_aopwiki_export")
    missing = [
        key for key, old in _LEGACY_ENDPOINTS.items() if key not in aopwiki.data and old not in aopwiki.data
    ]
    if missing:
        raise ValueError(f"AOP-Wiki bundle missing required columns: {missing}")
    return list(_edges(aopwiki.data.to_dict(orient="records"), aliases))


def _edge_triples(rows: Iterable[dict[str, Any]]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield NetworkX edge triples without changing the normalized records."""
    for row in rows:
        attrs = {key: value for key, value in row.items() if key not in _LEGACY_ENDPOINTS}
        yield row["source"], row["target"], attrs


def map_aop_to_theory_graph(aop_export: DataSourceBundle) -> nx.DiGraph:
    """Map a local AOP-Wiki edge list, warning about rows with missing IDs."""
    graph = nx.DiGraph()
    graph.add_edges_from(_edge_triples(_aopwiki_edges(aop_export)))
    nx.set_node_attributes(graph, "AOP-Wiki", "source_name")
    graph.graph["provenance"] = dict(aop_export.provenance)
    return graph
