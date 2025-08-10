from impl_sg_rml.core.pipeline import create_pipeline, Node
from impl_sg_rml.nodes.ecl.ecl_node import ecl_calculation, summarize_ecl
from impl_sg_rml.core.decorators import register_pipeline


@register_pipeline("ecl_computation")
def create_ecl_pipeline(**kwargs):
    """
    ECL pipeline:
      1) run ECL calculation
      2) summarize results
    """
    return create_pipeline(
        Node(
            name="ecl_calculation_node",
            func=ecl_calculation,
            inputs=["migrated_portfolio_data"],
            outputs="ecl_calculated_data",
        ),
        Node(
            name="summarize_ecl_node",
            func=summarize_ecl,
            inputs=["ecl_calculated_data"],
            outputs="ecl_summary",
        ),
    )
