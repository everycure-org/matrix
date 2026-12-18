import logging

import pyspark.sql as ps
import pyspark.sql.functions as f
from matrix_pandera.schemas import get_matrix_edge_schema

from .transformer import Transformer

logger = logging.getLogger(__name__)


class ArpaTransformer(Transformer):
    """Transformer for the ARPA-H edge list.

    The edge list carries the outputs of three ARPA-H subtasks, told apart by `upstream_data_source`:

    - `arpa_proteomics`: gene-disease associations extracted from proteomics literature (gene to
      disease).
    - `arpa_rwe`: off-label utilisation detected in claims data (drug to disease).
    - `arpa_insilico`: PSICHIC+ binding predictions (drug to protein).

    The source ships edges only. They already use KG node identifiers and biolink predicates, so the
    only work left is conforming them to the edge schema shared by all sources.
    """

    def transform(self, edges_df: ps.DataFrame, **kwargs) -> dict[str, ps.DataFrame]:
        edges = self._conform_edges(edges_df)
        # Only used to drive normalization of the edge endpoints. The source describes no nodes, so
        # every endpoint has to be contributed to the KG by another source.
        nodes = edges.select(f.col("subject").alias("id")).union(edges.select(f.col("object").alias("id"))).distinct()
        return {"nodes": nodes, "edges": edges}

    @staticmethod
    def _conform_edges(edges_df: ps.DataFrame) -> ps.DataFrame:
        """Project the edge list onto the edge schema shared by all sources.

        The file is exported in the unified edge layout of an earlier release. Columns that layout
        does not have are filled with nulls, and columns outside the schema are dropped. This drops
        `primary_knowledge_sources` in particular, which is recomputed when edges are unified.

        Args:
            edges_df: Edge list as delivered.

        Returns:
            Edges conforming to the matrix edge schema.
        """
        return edges_df.select(
            *[
                (f.col(name) if name in edges_df.columns else f.lit(None)).cast(column.type_).alias(name)
                for name, column in get_matrix_edge_schema().columns.items()
            ]
        )
