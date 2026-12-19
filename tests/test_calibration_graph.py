"""Regression tests for direct AOP mapping and both graph calibration routes."""

from __future__ import annotations

import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from icg_cast import CalibrationBundle, build_calibration_bundle, build_theory_graph, export_graph
from icg_cast.calibration import enrich_theory_graph
from icg_cast.data_sources import load_aopdb_export, load_aopwiki_export, map_aop_to_theory_graph


def test_standalone_graph_shares_normalization_but_keeps_its_flat_metadata(tmp_path):
    wiki = tmp_path / "edges.csv"
    wiki.write_text(
        "from,to,score,kind\n X ,Y,0,\nX,Y,,example\nY,Z,,\n,A,1,\nA,  ,2,\n",
        encoding="utf-8",
    )
    export = load_aopwiki_export(wiki)
    original = export.data.copy()
    with pytest.warns(RuntimeWarning, match="skipped 2/5"):
        graph = map_aop_to_theory_graph(export)

    assert set(graph.edges) == {("X", "Y"), ("Y", "Z")}
    assert all(attrs == {"source_name": "AOP-Wiki"} for _, attrs in graph.nodes(data=True))
    assert graph["X"]["Y"] == {"score": 0, "kind": "example"}
    assert graph["Y"]["Z"] == {}
    assert graph.graph["provenance"] == export.provenance
    assert graph.graph["provenance"] is not export.provenance
    pd.testing.assert_frame_equal(export.data, original)


def test_direct_and_bundled_enrichment_match_for_sparse_rows(tmp_path):
    wiki = tmp_path / "edges.csv"
    wiki.write_text("source,target,score\n ROS ,X,0\nX,Y,\n,A,1\nB,  ,1\n", encoding="utf-8")
    db = tmp_path / "nodes.csv"
    db.write_text("node,title,category\nX,first,\n X ,,second\nZ,new,\n,invalid,\n", encoding="utf-8")
    base = build_theory_graph()
    with pytest.warns(RuntimeWarning) as direct_warnings:
        direct = enrich_theory_graph(
            base, load_aopwiki_export(wiki), load_aopdb_export(db), aopdb_node_column="node"
        )
    with pytest.warns(RuntimeWarning) as pipeline_warnings:
        bundle = build_calibration_bundle(aopwiki_path=wiki, aopdb_path=db)

    for messages in (direct_warnings, pipeline_warnings):
        assert any("skipped 2/4" in str(item.message) for item in messages)
        assert any("skipped 1 AOP-DB" in str(item.message) for item in messages)
    assert nx.utils.graphs_equal(direct, build_theory_graph(bundle))
    assert set(direct) - set(base) == {"X", "Y", "Z"}
    assert direct["ROS"]["X"]["score"] == 0
    assert direct["X"]["Y"] == {"source_name": "AOP-Wiki"}
    assert direct.nodes["X"] == {
        "node_type": "enriched",
        "source_name": "AOP-Wiki",
        "title": "first",
        "category": "second",
    }
    assert direct.nodes["Z"]["source_name"] == "AOP-DB"
    assert bundle.graph_edges[0]["source"] == "ROS"
    json.dumps(bundle.to_dict(), allow_nan=False)


def test_missing_edge_columns_fail_on_all_routes(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("source,other\nX,Y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="target"):
        map_aop_to_theory_graph(load_aopwiki_export(path))
    with pytest.raises(ValueError, match="target"):
        enrich_theory_graph(build_theory_graph(), aopwiki=load_aopwiki_export(path))
    with pytest.raises(ValueError, match="target"):
        build_calibration_bundle(aopwiki_path=path)


def test_legacy_endpoint_names_normalize_before_export(tmp_path):
    wiki = tmp_path / "edges.csv"
    wiki.write_text("from,to,confidence\nX,Y,0.5\n", encoding="utf-8")
    bundle = build_calibration_bundle(aopwiki_path=wiki)
    assert bundle.graph_edges == [{"source": "X", "target": "Y", "confidence": 0.5}]
    manual = CalibrationBundle(graph_edges=[{"from": "X", "to": "Y", "confidence": 0.5}])
    assert build_theory_graph(manual)["X"]["Y"] == build_theory_graph(bundle)["X"]["Y"]


def test_manual_bundle_skips_missing_ids_without_mutating_records():
    bundle = CalibrationBundle(
        graph_edges=[
            {"source": "A", "target": pd.NA},
            {"source": None, "target": "B"},
            {"source": " ", "target": "C"},
            {"source": "X", "target": "Y", "source_name": None},
        ],
        graph_node_attributes={"nan": {}, " ": {}, "0": {"value": False}},
    )
    with pytest.warns(RuntimeWarning) as messages:
        graph = build_theory_graph(bundle)
    assert len(messages) == 2
    assert set(graph) - set(build_theory_graph()) == {"0", "X", "Y"}
    assert graph.nodes["0"]["value"] is False
    assert graph["X"]["Y"]["source_name"] == "AOP-Wiki"
    assert bundle.graph_edges[-1] == {"source": "X", "target": "Y", "source_name": None}


def test_graphml_reenrichment_preserves_provenance_and_aliases(tmp_path):
    wiki = tmp_path / "wiki.csv"
    wiki.write_text("source,target\nAlias,X\n", encoding="utf-8")
    db = tmp_path / "db.csv"
    db.write_text("node_id,title\nAlias,example\n", encoding="utf-8")
    aliases = {"Alias": "ROS"}
    base = build_theory_graph()
    base.graph["node_default"] = {"node_type": "unknown"}
    base.nodes["ROS"].update(missing=None, count=np.int64(4), tags=["a", "b"])
    wiki_graph = enrich_theory_graph(base, aopwiki=load_aopwiki_export(wiki), node_alias_map=aliases)
    wiki_graph["ROS"]["X"].update(unknown=pd.NA, observed=np.bool_(True))
    saved = nx.read_graphml(export_graph(wiki_graph, tmp_path)["graphml"])
    enriched = enrich_theory_graph(saved, aopdb=load_aopdb_export(db), node_alias_map=aliases)

    assert enriched.nodes["ROS"]["title"] == "example"
    assert enriched.nodes["ROS"]["node_type"] == base.nodes["ROS"]["node_type"]
    assert enriched.nodes["ROS"]["count"] == 4
    assert json.loads(enriched.nodes["ROS"]["tags"]) == ["a", "b"]
    assert enriched["ROS"]["X"]["observed"] is True
    assert "missing" not in enriched.nodes["ROS"] and "unknown" not in enriched["ROS"]["X"]
    assert "Alias" not in enriched and "title" not in saved.nodes["ROS"]
    assert wiki_graph["ROS"]["X"]["unknown"] is pd.NA
    assert "provenance" not in base.graph
    assert set(json.loads(saved.graph["provenance"])) == {"aopwiki"}
    assert set(enriched.graph["provenance"]) == {"aopwiki", "aopdb"}
    reloaded = nx.read_graphml(export_graph(enriched, tmp_path)["graphml"])
    assert json.loads(reloaded.graph["provenance"]) == enriched.graph["provenance"]
