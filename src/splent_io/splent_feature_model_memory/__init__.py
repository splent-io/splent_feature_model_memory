"""model_memory: how much memory a model needs, on the booking form.

Offers the lab's catalogue on reservations' form, works out the RAM of any
other Hugging Face model (so nobody types it) and checks it as it is typed.
"""

from splent_framework.blueprints.base_blueprint import create_blueprint
from splent_framework.hooks.template_hooks import register_template_hook

model_memory_bp = create_blueprint(__name__)


def init_feature(app):
    from splent_io.splent_feature_reservations import (
        register_cached_models,
        register_model_resolver,
        register_model_suggestions,
    )

    from splent_io.splent_feature_model_memory.catalogue import (
        cached,
        resolve,
        suggestions,
    )
    from splent_io.splent_feature_model_memory.hooks import checker

    register_model_suggestions(suggestions)
    register_model_resolver(resolve)
    register_cached_models(cached)
    register_template_hook("reservations.form.model", checker)


def inject_context_vars(app):
    return {}
