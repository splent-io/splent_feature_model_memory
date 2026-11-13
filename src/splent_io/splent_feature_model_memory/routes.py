from flask import jsonify, render_template, request
from flask_babel import gettext as _
from flask_babel import ngettext
from flask_login import login_required

from splent_io.splent_feature_model_memory import model_memory_bp
from splent_io.splent_feature_model_memory.catalogue import CATALOGUE, estimate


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
            "≈ %(gb)s GB of RAM · %(num)d machine · already downloaded",
            "≈ %(gb)s GB of RAM · %(num)d machines · already downloaded",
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


@model_memory_bp.route("/models", methods=["GET"])
@login_required
def models():
    """The catalogue and whatever else the machines have downloaded: what
    each needs, where it is already and a button to book it."""
    from splent_io.splent_feature_reservations import cached_where
    from splent_io.splent_feature_reservations.services import (
        nodes_label,
        nodes_needed,
    )

    where = cached_where()
    rows = []
    for name, gb, note in CATALOGUE:
        rows.append(
            {
                "name": name,
                "gb": gb,
                "machines": nodes_needed(gb),
                "note": note,
                "where": where.pop(name.lower(), None),
            }
        )
    # Downloaded by someone who booked a model not in the catalogue.
    for name, nodes in sorted(where.items()):
        rows.append(
            {"name": name, "gb": None, "machines": None, "note": "", "where": nodes}
        )
    rows.sort(key=lambda r: r["where"] is None)
    return render_template(
        "model_memory/models.html", rows=rows, nodes_label=nodes_label
    )
