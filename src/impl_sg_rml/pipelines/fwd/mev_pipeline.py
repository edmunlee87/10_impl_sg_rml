from impl_sg_rml.core.pipeline import create_pipeline, Node
from impl_sg_rml.nodes.fwd.mev_node import transform_mev_data, save_transformed_mev_data
from impl_sg_rml.core.decorators import register_pipeline


@register_pipeline("mev")
def create_mev_transformation_pipeline(**kwargs):
    """
    MEV transformation pipeline:
      1) Transform MEV input (lag/diff etc.)
      2) Persist transformed MEV dataset
    """
    return create_pipeline(
        Node(
            name="transform_mev_data",
            func=transform_mev_data,
            inputs=["spark", "mev_data", "params:MEV"],
            outputs="transformed_mev_data",
        ),
        Node(
            name="save_transformed_mev_data",
            func=save_transformed_mev_data,
            inputs=["spark", "transformed_mev_data", "catalog", "params"],
            outputs=None,
        ),
    )
