from impl_sg_rml.core.pipeline import create_pipeline, Node
from impl_sg_rml.core.decorators import register_pipeline
from impl_sg_rml.nodes.hist.pd_node import (
    prepare_historical_pd_data,
    compute_historical_pd,
    save_historical_pd_results,
    cleanup_historical_pd_data,
)


@register_pipeline("historical_pd")
def create_historical_pd_pipeline(**kwargs):
    """
    Historical PD pipeline:
      1) Prepare historical PD base (load via catalog, register views)
      2) Compute historical PD (SQL aggregation)
      3) Persist results
      4) Clean up temp views
    """
    return create_pipeline(
        Node(
            name="prepare_historical_pd_data",
            func=prepare_historical_pd_data,
            inputs=["spark", "catalog", "params"],
            outputs="ml_base_prepared",
            params={"rep_snap": "rep_snap", "total_wo_period": "total_wo_period"},
        ),
        Node(
            name="compute_historical_pd",
            func=compute_historical_pd,
            inputs=["spark", "catalog", "params"],
            outputs="historical_pd_computed",
        ),
        Node(
            name="save_historical_pd_results",
            func=save_historical_pd_results,
            inputs=["spark", "catalog", "historical_pd_computed", "params"],
            outputs=None,
            params={"overwrite_results": "overwrite_results"},
        ),
        Node(
            name="cleanup_historical_pd_data",
            func=cleanup_historical_pd_data,
            inputs=["spark"],
            outputs=None,
        ),
    )
