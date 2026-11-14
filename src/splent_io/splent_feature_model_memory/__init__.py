"""model_memory: how much memory a model needs, on the booking form.

Offers the lab's catalogue on reservations' form, works out the RAM of any
other Hugging Face model (so nobody types it) and checks it as it is typed.
A pasted Hugging Face link (repo, branch, GGUF folder or file) becomes the
name the machines serve: ``org/model``, ``org/model@branch`` or
``org/repo-GGUF:QUANT``.
"""

from splent_framework.blueprints.base_blueprint import create_blueprint
from flask_babel import lazy_gettext as _l
from splent_framework.hooks.template_hooks import register_template_hook
from splent_framework.nav.menu_registry import register_menu_item

model_memory_bp = create_blueprint(__name__)


def init_feature(app):
    from splent_io.splent_feature_reservations import (
        register_cached_models,
        register_model_normalizer,
        register_model_resolver,
        register_model_suggestions,
    )

    from splent_io.splent_feature_model_memory.catalogue import (
        cached,
        canonical,
        resolve,
        suggestions,
    )
    from splent_io.splent_feature_model_memory.hooks import checker

    register_model_suggestions(suggestions)
    register_model_resolver(resolve)
    register_model_normalizer(canonical)
    register_cached_models(cached)
    register_template_hook("reservations.form.model", checker)
    # Right after «Book»: what can be booked, and what is already downloaded.
    register_menu_item(
        "model_memory_models",
        _l("Available models"),
        endpoint="model_memory.models",
        icon="box",
        section="main",
        order=25,
        match="model_memory.models",
    )


def inject_context_vars(app):
    return {}
