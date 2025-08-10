from impl_sg_rml.core.pipeline import create_pipeline, Node
from impl_sg_rml.core.decorators import register_pipeline
from impl_sg_rml.nodes.hist.lgd_node import (
    prepare_enhanced_data,
    calculate_cost_columns,
    calculate_lgd,
    save_lgd_results,
    cleanup_temp_views,
)


@register_pipeline("historical_lgd")
def create_historical_lgd_pipeline(**kwargs):
    """
    Historical LGD pipeline:
      1) Prepare enhanced base (joins + windows)
      2) Calculate discounted cost components
      3) Compute LGD (and summary)
      4) Save results & clean temp views
    """
    return create_pipeline(
        Node(
            name="prepare_lgd_base",
            func=prepare_enhanced_data,
            inputs=["spark", "params"],
            outputs=None,  # registers temp views
        ),
        Node(
            name="calculate_costs",
            func=calculate_cost_columns,
            inputs=["spark", "params"],
            outputs=None,  # updates temp views
        ),
        Node(
            name="compute_lgd",
            func=calculate_lgd,
            inputs=["spark", "params"],
            outputs="lgd_summary",
        ),
        Node(
            name="save_lgd_results",
            func=save_lgd_results,
            inputs=["spark", "lgd_summary", "params"],
            outputs=None,
        ),
        Node(
            name="cleanup_lgd_views",
            func=cleanup_temp_views,
            inputs=["spark"],
            outputs=None,
        ),
    )
