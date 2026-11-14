from flask import jsonify, render_template, request
from flask_babel import gettext as _
from flask_babel import ngettext
from flask_login import login_required

from splent_io.splent_feature_model_memory import model_memory_bp
from splent_io.splent_feature_model_memory.catalogue import (
    CATALOGUE,
    canonical_estimate,
    estimate,
    hf_url,
)


@model_memory_bp.route("/api/model-memory", methods=["GET"])
@login_required
def api_memory():
    from splent_io.splent_feature_reservations.services import nodes_needed

    gb, source, name = canonical_estimate(request.args.get("model", ""))
    if gb is None:
        return jsonify(ok=False, message=source)
    n = nodes_needed(gb)
    from splent_io.splent_feature_reservations import cached_models

    if n is None:
        return jsonify(
            ok=False,
            gb=gb,
            model=name,
            message=_(
                "Needs ≈ %(gb)s GB of RAM and does not fit; try a quantised version.",
                gb=gb,
            ),
        )
    in_cache = name.lower() in cached_models()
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
    from splent_io.splent_feature_reservations import registry

    start = (
        registry.start_estimate(name, gb, in_cache)
        if hasattr(registry, "start_estimate")
        else None
    )
    if start:
        text += " · " + (
            _("starts in ~%(num)s min", num=start["minutes"])
            if start["measured"]
            else _("starts in ~%(num)s min (estimate)", num=start["minutes"])
        )
    return jsonify(
        ok=True,
        gb=gb,
        machines=n,
        cached=in_cache,
        model=name,
        message=text,
        start_minutes=start["minutes"] if start else None,
    )


@model_memory_bp.route("/models", methods=["GET"])
@login_required
def models():
    """The catalogue and whatever else the machines have downloaded: what
    each needs, on which machine it is already and a button to book it."""
    from splent_io.splent_feature_reservations import cached_spelling, cached_where
    from splent_io.splent_feature_reservations.services import (
        node_names,
        nodes_needed,
    )

    names = node_names()
    every = list(range(1, len(names) + 1))
    where = cached_where()

    def row(name, gb, note, estimated=False):
        nodes = where.pop(name.lower(), None)
        # A cache that does not say which machine is the shared one: all.
        on = set(every if nodes == [] else nodes or [])
        return {
            "name": name,
            "url": hf_url(name),
            "gb": gb,
            "estimated": estimated,
            "machines": nodes_needed(gb) if gb else None,
            "note": note,
            "on": [n in on for n in every],
            "downloaded": bool(on),
        }

    rows = [row(name, gb, note) for name, gb, note in CATALOGUE]
    # Downloaded by someone who booked a model not in the catalogue: its
    # size comes from Hugging Face, when it answers.
    spelling = cached_spelling()
    for key in sorted(where):
        name = spelling.get(key, key)
        gb, _source = estimate(name)
        rows.append(row(name, gb, "", estimated=gb is not None))
    rows.sort(key=lambda r: (not r["downloaded"], r["gb"] or 10**6))
    return render_template("model_memory/models.html", rows=rows, nodes=names)
