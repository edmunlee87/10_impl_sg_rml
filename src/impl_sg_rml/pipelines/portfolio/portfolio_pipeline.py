from impl_sg_rml.core.pipeline import create_pipeline, Node
from impl_sg_rml.core.decorators import register_pipeline
from impl_sg_rml.nodes.portfolio.portfolio_node import prepare_portfolio
from impl_sg_rml.nodes.portfolio.pool_migration_node import pool_migration


@register_pipeline("portfolio")
def create_portfolio_pipeline(**kwargs):
    """
    Portfolio pipeline:
      1) Prepare portfolio slice (AIRB exposure + loan depo + IFRS9 stages)
      2) Perform pool migration using FLPD results and UDFs
    """
    return create_pipeline(
        Node(
            name="prepare_portfolio_node",
            func=prepare_portfolio,
            inputs=["spark", "params:start_date", "params:end_date", "params:output_path", "lgd_data"],
            outputs="portfolio_data",
        ),
        Node(
            name="pool_migration",
            func=pool_migration,
            inputs=["portfolio_data", "marginal_pd_data"],
            outputs="migrated_portfolio_data",
            params={"params": "params", "context": "context"},
        ),
    )
