import pytest
from kedro.pipeline import Pipeline
from matrix import settings
from matrix.pipelines.ingestion.pipeline import create_pipeline as create_ingestion_pipeline
from matrix.pipelines.integration.pipeline import create_pipeline as create_integration_pipeline

# Sources that are part of the KG but ship edges only.
EDGE_ONLY_KG_SOURCES = [
    source["name"]
    for source in settings.DYNAMIC_PIPELINES_MAPPING().get("integration")
    if source.get("integrate_in_kg", True) and not source.get("has_nodes", True)
]


@pytest.fixture(scope="module")
def ingestion() -> Pipeline:
    return create_ingestion_pipeline()


@pytest.fixture(scope="module")
def integration() -> Pipeline:
    return create_integration_pipeline()


def _node(pipeline: Pipeline, name: str):
    return next(node for node in pipeline.nodes if node.name == name)


def _without_transcoding(dataset: str) -> str:
    return dataset.split("@")[0]


def test_arpa_is_an_edge_only_kg_source():
    assert "arpa" in EDGE_ONLY_KG_SOURCES


@pytest.mark.parametrize("source", EDGE_ONLY_KG_SOURCES)
def test_edge_only_source_ingests_edges_but_no_nodes(ingestion, source):
    """
    Given a KG source that ships edges only
    When building the ingestion pipeline
    Then its edges are ingested and no nodes dataset is expected from it
    """
    assert f"ingestion.int.{source}.edges" in ingestion.all_outputs()
    assert f"ingestion.int.{source}.nodes" not in ingestion.all_outputs()
    assert f"ingestion.raw.{source}.nodes@spark" not in ingestion.all_inputs()


@pytest.mark.parametrize("source", EDGE_ONLY_KG_SOURCES)
def test_edge_only_source_infers_its_nodes_from_its_edges(integration, source):
    """
    Given a KG source that ships edges only
    When building the integration pipeline
    Then its transformer gets the edges alone, and the nodes it derives from them drive the
        normalization of both the nodes and the edges
    """
    transform = _node(integration, f"transform_{source}_nodes")
    assert f"ingestion.int.{source}.edges" in transform.inputs
    assert f"ingestion.int.{source}.nodes" not in transform.inputs
    assert {f"integration.int.{source}.nodes", f"integration.int.{source}.edges"} <= set(transform.outputs)

    mapping = f"integration.int.{source}.nodes.nodes_norm_mapping"
    assert mapping in integration.all_outputs()
    assert mapping in _node(integration, f"normalize_{source}_nodes").inputs
    assert mapping in _node(integration, f"normalize_{source}_edges").inputs


@pytest.mark.parametrize("source", EDGE_ONLY_KG_SOURCES)
def test_edge_only_source_contributes_edges_but_no_nodes_to_the_kg(integration, source):
    """
    Given a KG source that ships edges only
    When building the integration pipeline
    Then its edges are unified into the KG, and its derived id list is not unified into the nodes
    """
    assert f"integration.int.{source}.edges.norm@spark" in _node(integration, "create_prm_unified_edges").inputs
    assert f"integration.int.{source}.nodes.norm@spark" not in _node(integration, "create_prm_unified_nodes").inputs


def test_integration_only_reads_ingested_datasets_that_ingestion_writes(ingestion, integration):
    """
    Given the ingestion and integration pipelines built from the same source settings
    When collecting the ingested datasets that integration reads
    Then ingestion writes every one of them
    """
    read = {_without_transcoding(name) for name in integration.all_inputs() if name.startswith("ingestion.int.")}
    written = {_without_transcoding(name) for name in ingestion.all_outputs()}

    assert read - written == set()
