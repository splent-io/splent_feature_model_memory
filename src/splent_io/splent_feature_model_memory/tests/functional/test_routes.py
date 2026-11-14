"""The RAM of a model, worked out for the booking form and enforced when booking."""

import pytest

from splent_framework.db import db
from splent_framework.helpers.test_helpers_auth import login
from splent_io.splent_feature_auth.models import User
from splent_io.splent_feature_model_memory import catalogue


@pytest.fixture(autouse=True)
def no_network(test_app, monkeypatch):
    monkeypatch.setitem(test_app.config, "RESERVATIONS_NODES", "Spark 1,Spark 2")
    monkeypatch.setitem(test_app.config, "RESERVATIONS_NODE_MEMORY_GB", 110)
    monkeypatch.setitem(test_app.config, "MODEL_MEMORY_CACHED", "openai/gpt-oss-120b")

    def fake(model, revision=""):
        if model == "acme/big":
            return {"safetensors": {"parameters": {"BF16": 70_000_000_000}}}
        if model == "acme/nosize":
            return {}
        if model == "acme/Next-GGUF":
            return {
                "siblings": [
                    {"rfilename": "Next-Q4_K_M.gguf", "size": 20_000_000_000},
                    {
                        "rfilename": "IQ4/Next-UD-IQ4_XS-00001-of-00002.gguf",
                        "size": 30_000_000_000,
                    },
                    {
                        "rfilename": "IQ4/Next-UD-IQ4_XS-00002-of-00002.gguf",
                        "size": 30_000_000_000,
                    },
                ]
            }
        return None

    monkeypatch.setattr(catalogue, "fetch_model_info", fake)


@pytest.fixture
def signed_in(test_client):
    with test_client.application.app_context():
        user = User(email="ada@us.es", active=True, role="user")
        user.set_password("test1234")
        db.session.add(user)
        db.session.commit()
    login(test_client, "ada@us.es", "test1234")
    return test_client


def test_the_api_needs_an_account(test_client):
    assert test_client.get("/api/model-memory?model=x/y").status_code == 302


def test_a_catalogue_model_fits_one_machine_and_is_cached(signed_in):
    data = signed_in.get("/api/model-memory?model=openai/gpt-oss-120b").get_json()
    assert data["ok"] and data["gb"] == 80 and data["machines"] == 1 and data["cached"]
    assert data["message"].startswith("≈ 80 GB de RAM · 1 equipo · ya descargado")


def test_hugging_face_sizes_need_both_machines(signed_in):
    data = signed_in.get("/api/model-memory?model=acme/big").get_json()
    # 140 GB of weights * 1.1 + 10
    assert (
        data["ok"]
        and data["gb"] == 164
        and data["machines"] == 2
        and not data["cached"]
    )
    assert data["message"].startswith(
        "≈ 164 GB de RAM · 2 equipos · se descarga al empezar"
    )


def test_a_model_too_big_for_everything_is_not_ok(signed_in, monkeypatch):
    monkeypatch.setattr(
        catalogue,
        "fetch_model_info",
        lambda m, revision="": {
            "safetensors": {"parameters": {"BF16": 200_000_000_000}}
        },
    )
    data = signed_in.get("/api/model-memory?model=acme/huge").get_json()
    assert not data["ok"] and "cuantizada" in data["message"]


def test_unknown_or_unsized_models_say_why(signed_in):
    assert (
        "no existe"
        in signed_in.get("/api/model-memory?model=acme/missing").get_json()["message"]
    )
    assert (
        "cuánto ocupa"
        in signed_in.get("/api/model-memory?model=acme/nosize").get_json()["message"]
    )
    assert (
        "organización/modelo"
        in signed_in.get("/api/model-memory?model=nonsense").get_json()["message"]
    )


def test_the_answers_in_english(signed_in, in_english):
    data = signed_in.get("/api/model-memory?model=openai/gpt-oss-120b").get_json()
    assert data["message"].startswith("≈ 80 GB of RAM · 1 machine · already downloaded")
    data = signed_in.get("/api/model-memory?model=acme/big").get_json()
    assert data["message"].startswith(
        "≈ 164 GB of RAM · 2 machines · downloaded when it starts"
    )
    assert (
        "does not exist"
        in signed_in.get("/api/model-memory?model=acme/missing").get_json()["message"]
    )
    assert (
        "organisation/model"
        in signed_in.get("/api/model-memory?model=nonsense").get_json()["message"]
    )


def test_the_check_says_what_the_start_will_take(signed_in, monkeypatch):
    from splent_io.splent_feature_reservations import registry

    asked = []

    def estimator(models):
        asked.extend(models)
        return {"acme/big": (1500, False), "openai/gpt-oss-120b": (290, True)}

    monkeypatch.setattr(registry, "_estimators", [estimator])
    data = signed_in.get("/api/model-memory?model=acme/big").get_json()
    assert asked == [("acme/big", 164, False)]
    assert data["start_minutes"] == 25
    assert data["message"].endswith(
        "se descarga al empezar · arranca en ~25 min (estimado)"
    )
    data = signed_in.get("/api/model-memory?model=openai/gpt-oss-120b").get_json()
    assert data["message"].endswith("ya descargado · arranca en ~5 min")
    monkeypatch.setattr(registry, "_estimators", [lambda models: {}])
    data = signed_in.get("/api/model-memory?model=acme/big").get_json()
    assert data["start_minutes"] is None and "arranca" not in data["message"]


def test_the_live_check_speaks_the_reader_s_language(signed_in, in_english):
    html = signed_in.get("/book").get_data(as_text=True)
    assert "Searching Hugging Face" in html and "Could not check it." in html
    assert "Buscando en Hugging Face" not in html


def test_the_live_check_in_spanish_by_default(signed_in):
    html = signed_in.get("/book").get_data(as_text=True)
    assert "Buscando en Hugging Face" in html and "No se pudo comprobar." in html


@pytest.fixture
def huge_model():
    """A catalogue entry too big for one machine (the real catalogue has none)."""
    from splent_io.splent_feature_model_memory import catalogue

    entry = ("acme/Huge-200B", 160, "")
    catalogue.CATALOGUE.append(entry)
    yield entry
    catalogue.CATALOGUE.remove(entry)


def test_the_booking_form_lists_the_catalogue_without_a_ram_field(
    signed_in, huge_model
):
    html = signed_in.get("/book").get_data(as_text=True)
    assert 'id="model_pick"' in html and 'value="openai/gpt-oss-120b"' in html
    gpt = html.split('value="openai/gpt-oss-120b"', 1)[1].split("</li>", 1)[0]
    assert (
        '<span class="name">gpt-oss-120b</span><span class="org">openai</span>' in gpt
    )
    assert "80 GB de RAM" in gpt and "descargado" in gpt
    huge = html.split('value="acme/Huge-200B"', 1)[1].split("</li>", 1)[0]
    assert "160 GB de RAM" in huge and "2 equipos" in huge
    assert 'name="memory_gb"' not in html
    assert "Otro de Hugging Face" in html


def _book(client, **data):
    from datetime import timedelta

    from splent_io.splent_feature_reservations import timeutil

    start = timeutil.to_local(timeutil.next_half_hour()) + timedelta(days=1)
    fmt = timeutil.FIELD_FORMAT
    base = {
        "mode": "model",
        "start": start.strftime(fmt),
        "end": (start + timedelta(hours=2)).strftime(fmt),
    }
    base.update(data)
    return client.post("/book", data=base)


def _last():
    from splent_io.splent_feature_reservations.models import Reservation

    return Reservation.query.order_by(Reservation.id.desc()).first()


def test_the_ram_comes_from_the_model_not_from_the_form(signed_in):
    response = _book(signed_in, model_pick="__other__", model="acme/big", memory_gb="1")
    assert response.status_code == 302
    with signed_in.application.app_context():
        r = _last()
        assert (r.model, r.memory_gb, r.node_list) == ("acme/big", 164, [1, 2])


def test_a_catalogue_pick_books_its_size(signed_in):
    assert _book(signed_in, model_pick="openai/gpt-oss-120b").status_code == 302
    with signed_in.application.app_context():
        assert (_last().model, _last().memory_gb) == ("openai/gpt-oss-120b", 80)


def test_a_model_hugging_face_does_not_know_cannot_be_booked(signed_in):
    response = _book(signed_in, model_pick="__other__", model="acme/missing")
    assert response.status_code == 400
    assert "no existe" in response.get_data(as_text=True)
    with signed_in.application.app_context():
        assert _last() is None


def test_the_booking_form_waits_for_the_check_of_a_typed_model(signed_in):
    """The checker reads the model list as radios and tells the form what it
    found, and the form, knowing a feature resolves models, keeps its button
    off until a model typed by hand has been found to exist and fit."""
    html = signed_in.get("/book").get_data(as_text=True)
    assert "reservations:model-check" in html
    assert 'input[name="model_pick"]:checked' in html
    assert "getElementById('model_pick')" not in html
    assert 'id="book-submit"' in html
    assert "var GATE = true;" in html


def test_the_models_page_says_what_is_downloaded_and_where(
    signed_in, monkeypatch, huge_model
):
    import re

    from splent_io.splent_feature_model_memory import catalogue
    from splent_io.splent_feature_reservations import registry

    monkeypatch.setattr(
        registry, "_cached", [lambda: {"Qwen/Qwen3-8B": [2], "acme/extra": [1, 2]}]
    )
    monkeypatch.setattr(
        catalogue,
        "fetch_model_info",
        lambda m, revision="": {"safetensors": {"parameters": {"BF16": 7 * 10**9}}},
    )
    html = signed_in.get("/models").get_data(as_text=True)
    # A column per machine, one for the RAM and one for the machines needed.
    heads = re.findall(r'<th scope="col"[^>]*><button[^>]*>([^<]*)</button></th>', html)
    assert heads[:5] == ["Modelo", "RAM", "Equipos", "Spark 1", "Spark 2"]

    def row(name):
        start = html.index(f'<span class="mm-name">{name}</span>')
        return html[start : html.index("</tr>", start)]

    qwen = re.findall(
        r'data-label="(Spark \d)">\s*(<span class="mm-\w+")', row("Qwen3-8B")
    )
    assert qwen == [
        ("Spark 1", '<span class="mm-no"'),
        ("Spark 2", '<span class="mm-yes"'),
    ]
    assert "28 GB" in row("Qwen3-8B")
    # Not in the catalogue: its size comes from Hugging Face, marked as such.
    assert "≈ 26 GB" in row("extra") and row("extra").count("mm-yes") == 2
    assert row("Huge-200B").count('class="mm-many">2<') == 1
    assert "aún sin descargar" in html
    assert "/book?model=Qwen" in html
    assert 'href="/models"' in html
    # The downloaded ones come first.
    assert html.index("Qwen3-8B") < html.index("gpt-oss-20b")
    # Every column but the button can be sorted, and each row carries what it is sorted by.
    for key in ("name", "gb", "machines", "n1", "n2"):
        assert f'data-sort="{key}"' in html
    assert 'data-name="qwen3-8b" data-text="qwen/qwen3-8b "' in html
    assert 'data-gb="28" data-machines="1" data-n1="0" data-n2="1"' in html


def test_the_models_page_counts_searches_and_pages(signed_in, monkeypatch):
    import re

    from splent_io.splent_feature_model_memory import catalogue
    from splent_io.splent_feature_reservations import registry

    monkeypatch.setattr(registry, "_cached", [lambda: {"acme/extra": [1]}])
    html = signed_in.get("/models").get_data(as_text=True)
    rows = html.count("<tr data-name=")
    assert rows == len(catalogue.CATALOGUE) + 1
    assert re.search(rf'<span class="mm-total"[^>]*>{rows}</span>', html)
    assert 'type="search"' in html and 'placeholder="Buscar"' in html
    # The search also looks at the organisation and the note, in the reader's language.
    assert 'data-text="bsc-lt/salamandra-7b-instruct-2606 hecho para el español' in html
    assert "Ningún modelo coincide." in html
    assert "de N" in html  # the range, «1–10 de 22»
    assert 'class="mm-pager"' in html
    # Each name links to its Hugging Face page, in a new tab.
    assert (
        '<a class="mm-hf" href="https://huggingface.co/Qwen/Qwen3-8B" target="_blank" rel="noopener noreferrer"'
        in html
    )


def test_the_models_page_needs_an_account(test_client):
    assert test_client.get("/models").status_code == 302


GGUF_FOLDER = "https://huggingface.co/acme/Next-GGUF/blob/main/IQ4/Next-UD-IQ4_XS-00001-of-00002.gguf"


def test_a_pasted_link_comes_back_as_the_name_to_book(signed_in):
    from urllib.parse import quote

    data = signed_in.get("/api/model-memory?model=" + quote(GGUF_FOLDER)).get_json()
    assert data["ok"] and data["model"] == "acme/Next-GGUF:UD-IQ4_XS"
    assert data["gb"] == 70 and data["machines"] == 1
    data = signed_in.get(
        "/api/model-memory?model="
        + quote("https://huggingface.co/OpenAI/gpt-oss-120b/tree/main")
    ).get_json()
    assert data["model"] == "openai/gpt-oss-120b" and data["cached"]


def test_a_pasted_link_is_booked_by_its_name(signed_in):
    response = _book(signed_in, model_pick="__other__", model=GGUF_FOLDER)
    assert response.status_code == 302
    with signed_in.application.app_context():
        r = _last()
        assert (r.model, r.memory_gb) == ("acme/Next-GGUF:UD-IQ4_XS", 70)


def test_a_gguf_repo_without_a_quantisation_cannot_be_booked(signed_in):
    response = _book(signed_in, model_pick="__other__", model="acme/Next-GGUF")
    assert response.status_code == 400
    assert "Q4_K_M, UD-IQ4_XS" in response.get_data(as_text=True)
    with signed_in.application.app_context():
        assert _last() is None


def test_the_models_page_links_gguf_names_to_their_repo(signed_in, monkeypatch):
    from splent_io.splent_feature_reservations import registry

    monkeypatch.setattr(registry, "_cached", [lambda: {"acme/Next-GGUF:Q4_K_M": [1]}])
    html = signed_in.get("/models").get_data(as_text=True)
    assert 'href="https://huggingface.co/acme/Next-GGUF"' in html
    assert "acme/Next-GGUF:Q4_K_M" in html
