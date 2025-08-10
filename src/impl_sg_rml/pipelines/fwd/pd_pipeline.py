import logging
from impl_sg_rml.core.pipeline import create_pipeline, Node
from impl_sg_rml.core.decorators import register_pipeline
from impl_sg_rml.users.utils.flpd_utils import (
    apply_bayesian_scaling,
    calculate_marginal_pd,
    transform_report,
    save_pd_results,
)

logger = logging.getLogger(__name__)


@register_pipeline("flpd")
def create_flpd_pipeline(**kwargs):
    """
    Forward-looking PD (FLPD) pipeline:
      1) Apply Bayesian scaling on interpolated pool PD
      2) Calculate marginal PD
      3) Transform PD report to reporting format
      4) Save outputs (spark + success flag)
    """
    return create_pipeline(
        Node(
            name="apply_bayesian_scaling",
            func=apply_bayesian_scaling,
            inputs=["flpd_instance"],
            outputs="bayesian_scaled_pd_data",
        ),
        Node(
            name="calculate_marginal_pd",
            func=calculate_marginal_pd,
            inputs=["flpd_instance"],
            outputs="marginal_pd_data",
        ),
        Node(
            name="transform_flpd_report",
            func=transform_report,
            inputs=["flpd_instance"],
            outputs="flpd_report",
        ),
        Node(
            name="save_flpd_results",
            func=save_pd_results,
            inputs=["spark", "flpd_instance"],
            outputs=None,
        ),
    )
