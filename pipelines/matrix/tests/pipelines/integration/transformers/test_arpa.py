import json

import pyspark.sql.types as T
import pytest
from matrix.pipelines.filtering import filters
from matrix.pipelines.integration import nodes
from matrix.pipelines.integration.transformers.arpa import ArpaTransformer
from matrix_pandera.schemas import get_matrix_edge_schema

# Layout of the delivered edge list: the unified edge table of the release it was built against.
DELIVERED_SCHEMA = T.StructType(
    [
        T.StructField("primary_knowledge_sources", T.ArrayType(T.StringType()), True),
        T.StructField("subject", T.StringType(), True),
        T.StructField("predicate", T.StringType(), True),
        T.StructField("object", T.StringType(), True),
        T.StructField("knowledge_level", T.StringType(), True),
        T.StructField("agent_type", T.StringType(), True),
        T.StructField("primary_knowledge_source", T.StringType(), True),
        T.StructField("aggregator_knowledge_source", T.ArrayType(T.StringType()), True),
        T.StructField("publications", T.ArrayType(T.StringType()), True),
        T.StructField("subject_aspect_qualifier", T.StringType(), True),
        T.StructField("subject_direction_qualifier", T.StringType(), True),
        T.StructField("object_aspect_qualifier", T.StringType(), True),
        T.StructField("object_direction_qualifier", T.StringType(), True),
        T.StructField("upstream_data_source", T.ArrayType(T.StringType()), True),
        T.StructField("num_references", T.LongType(), True),
        T.StructField("num_sentences", T.LongType(), True),
    ]
)

BINDS = "biolink:directly_physically_interacts_with"
TREATS = "biolink:treats_or_applied_or_studied_to_treat"
ASSOCIATED = "biolink:gene_associated_with_condition"


def _edge(subject, predicate, obj, knowledge_level, agent_type, primary_knowledge_source, upstream_data_source):
    return (
        [primary_knowledge_source],
        subject,
        predicate,
        obj,
        knowledge_level,
        agent_type,
        primary_knowledge_source,
        [],
        [],
        None,
        None,
        None,
        None,
        [upstream_data_source],
        None,
        None,
    )


@pytest.fixture
def arpa_edges(spark):
    return spark.createDataFrame(
        [
            _edge(
                "CHEBI:1",
                BINDS,
                "NCBIGene:1",
                "prediction",
                "computational_model",
                "psichic_binding_prediction",
                "arpa_insilico",
            ),
            _edge(
                "CHEBI:1",
                TREATS,
                "MONDO:1",
                "statistical_association",
                "manual_agent",
                "claims_off_label_utilization",
                "arpa_rwe",
            ),
            _edge(
                "CHEBI:2",
                TREATS,
                "MONDO:2",
                "statistical_association",
                "manual_agent",
                "claims_off_label_utilization",
                "arpa_rwe",
            ),
            _edge(
                "NCBIGene:2",
                ASSOCIATED,
                "MONDO:2",
                "prediction",
                "text_mining_agent",
                "proteomics_literature_extraction",
                "arpa_proteomics",
            ),
        ],
        schema=DELIVERED_SCHEMA,
    )


@pytest.fixture
def kg_edges(spark):
    """Edges another source already asserts. The first one is also in the ARPA-H edge list."""
    delivered = spark.createDataFrame(
        [
            _edge("CHEBI:1", TREATS, "MONDO:1", "knowledge_assertion", "manual_agent", "infores:drugcentral", "rtxkg2"),
            _edge("CHEBI:3", TREATS, "MONDO:3", "not_provided", "text_mining_agent", "infores:semmeddb", "primekg"),
        ],
        schema=DELIVERED_SCHEMA,
    )
    return ArpaTransformer._conform_edges(delivered)


def test_edges_conform_to_edge_schema(arpa_edges):
    """
    Given an edge list delivered in the unified edge layout of an earlier release
    When transforming it
    Then the edges match the edge schema shared by all sources and keep their provenance
    """
    edges = ArpaTransformer(version="test").transform(edges_df=arpa_edges)["edges"]

    expected_schema = get_matrix_edge_schema()
    assert edges.columns == list(expected_schema.columns.keys())
    assert all(edges.schema[name].dataType == column.type_ for name, column in expected_schema.columns.items())

    assert edges.count() == 4
    binding_edge = edges.filter(edges.predicate == BINDS).collect()[0]
    assert binding_edge.subject == "CHEBI:1"
    assert binding_edge.object == "NCBIGene:1"
    assert binding_edge.knowledge_level == "prediction"
    assert binding_edge.agent_type == "computational_model"
    assert binding_edge.primary_knowledge_source == "psichic_binding_prediction"
    assert binding_edge.upstream_data_source == ["arpa_insilico"]
    assert binding_edge.qualified_predicate is None


def test_nodes_are_the_distinct_edge_endpoints(arpa_edges):
    """
    Given an edge list where one drug appears in several edges
    When transforming it
    Then the nodes are the distinct edge endpoints, used to drive normalization
    """
    nodes_df = ArpaTransformer(version="test").transform(edges_df=arpa_edges)["nodes"]

    assert nodes_df.columns == ["id"]
    assert sorted(row.id for row in nodes_df.collect()) == [
        "CHEBI:1",
        "CHEBI:2",
        "MONDO:1",
        "MONDO:2",
        "NCBIGene:1",
        "NCBIGene:2",
    ]


def test_provenance_survives_unification_and_filtering(spark, arpa_edges, kg_edges, base_config_loader):
    """
    Given ARPA-H edges where one triple is already asserted by another source and three are new
    When unifying the edges and applying the configured deduplication and source filters
    Then the shared triple is one edge carrying both provenances, the new edges are kept,
        and edges from sources outside the keep list are still dropped
    """
    arpa = ArpaTransformer(version="test").transform(edges_df=arpa_edges)["edges"]
    core_id_mapping = spark.createDataFrame([], schema="normalized_id string, core_id string")
    keep_list = base_config_loader["parameters"]["filtering"]["edge_filters"]["filter_sources"]["keep_list"]

    unified = nodes.union_edges(core_id_mapping, kg_edges, arpa)
    deduplicated = filters.DeduplicateEdges().apply(unified)
    filtered = filters.KeepRowsContaining(column="upstream_data_source", keep_list=keep_list).apply(deduplicated)

    edges = {(row.subject, row.predicate, row.object): row for row in filtered.collect()}
    assert set(edges) == {
        ("CHEBI:1", BINDS, "NCBIGene:1"),
        ("CHEBI:1", TREATS, "MONDO:1"),
        ("CHEBI:2", TREATS, "MONDO:2"),
        ("NCBIGene:2", ASSOCIATED, "MONDO:2"),
    }

    merged = edges[("CHEBI:1", TREATS, "MONDO:1")]
    assert set(merged.upstream_data_source) == {"rtxkg2", "arpa_rwe"}
    assert set(merged.primary_knowledge_sources) == {"infores:drugcentral", "claims_off_label_utilization"}
    per_source = json.loads(merged.source_edge_properties)
    assert per_source["claims_off_label_utilization"]["knowledge_level"] == ["statistical_association"]
    assert per_source["infores:drugcentral"]["knowledge_level"] == ["knowledge_assertion"]

    new_rwe = edges[("CHEBI:2", TREATS, "MONDO:2")]
    assert new_rwe.upstream_data_source == ["arpa_rwe"]
    assert new_rwe.primary_knowledge_sources == ["claims_off_label_utilization"]

    new_binding = edges[("CHEBI:1", BINDS, "NCBIGene:1")]
    assert new_binding.upstream_data_source == ["arpa_insilico"]
    assert new_binding.primary_knowledge_sources == ["psichic_binding_prediction"]

    new_association = edges[("NCBIGene:2", ASSOCIATED, "MONDO:2")]
    assert new_association.upstream_data_source == ["arpa_proteomics"]
    assert new_association.primary_knowledge_sources == ["proteomics_literature_extraction"]
