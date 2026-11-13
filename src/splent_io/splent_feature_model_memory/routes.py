from flask import jsonify, request
from flask_babel import gettext as _
from flask_babel import ngettext
from flask_login import login_required

from splent_io.splent_feature_model_memory import model_memory_bp
from splent_io.splent_feature_model_memory.catalogue import estimate


@model_memory_bp.route("/api/model-memory", methods=["GET"])
@login_required
def api_memory():
    from splent_io.splent_feature_reservations.services import nodes_needed

    gb, source = estimate(request.args.get("model", ""))
    if gb is None:
        return jsonify(ok=False, message=source)
    n = nodes_needed(gb)
    from splent_io.splent_feature_reservations import cached_models

    if n is None:
        return jsonify(
            ok=False,
            gb=gb,
            message=_(
                "Needs ≈ %(gb)s GB of RAM and does not fit; try a quantised version.",
                gb=gb,
            ),
        )
    in_cache = request.args.get("model", "").strip().lower() in cached_models()
    if in_cache:
        text = ngettext(
            "≈ %(gb)s GB of RAM · %(num)d machine · cached",
            "≈ %(gb)s GB of RAM · %(num)d machines · cached",
            n,
            gb=gb,
        )
    else:
        text = ngettext(
            "≈ %(gb)s GB of RAM · %(num)d machine · downloaded when it starts",
            "≈ %(gb)s GB of RAM · %(num)d machines · downloaded when it starts",
            n,
            gb=gb,
        )
    return jsonify(ok=True, gb=gb, machines=n, cached=in_cache, message=text)
