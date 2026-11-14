"""How much memory a model needs, without asking anyone over the network."""

import io
import json
import urllib.error

import pytest

from splent_io.splent_feature_model_memory import catalogue


@pytest.fixture(autouse=True)
def in_a_request(test_app):
    """The reasons are written in the reader's language, so they are read
    inside a request, in the product's own one unless one is forced."""
    with test_app.test_request_context():
        yield


@pytest.fixture
def hf(monkeypatch):
    answers = {}

    def fake(model):
        answer = answers.get(model)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(catalogue, "fetch_model_info", fake)
    monkeypatch.setattr(catalogue, "_known", {})
    return answers


def test_the_catalogue_is_sane():
    names = [name for name, _, _ in catalogue.CATALOGUE]
    assert len(names) == len({n.lower() for n in names})
    for name, gb, note in catalogue.CATALOGUE:
        assert catalogue.HF_ID.match(name), name
        assert 1 <= gb <= 1000 and isinstance(str(note), str)
    assert catalogue.suggestions()[0] == (names[0], catalogue.CATALOGUE[0][1])


def test_the_catalogue_wins_and_ignores_case(hf):
    hf["openai/gpt-oss-120b"] = RuntimeError("must not be asked")
    assert catalogue.estimate("  OpenAI/GPT-OSS-120B ") == (
        80,
        "catálogo del laboratorio",
    )


@pytest.mark.parametrize(
    "params, gb",
    [
        ({"BF16": 70_000_000_000}, 164),  # 140 GB * 1.1 + 10
        ({"F32": 1_000_000_000}, 15),  # 4.4 + 10 -> 15
        (
            {"F8_E4M3": 100_000_000_000, "BF16": 1_000_000_000},
            123,
        ),  # 102 * 1.1 + 10 = 122.2
        ({"UNKNOWN": 10_000_000_000}, 32),  # unknown types count as 2 bytes
    ],
)
def test_sizes_from_hugging_face(hf, params, gb):
    hf["acme/model"] = {"safetensors": {"parameters": params}}
    got, source = catalogue.estimate("acme/model")
    assert got == gb and source.startswith("Hugging Face")


@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"safetensors": None},
        {"safetensors": {"parameters": []}},
        {"safetensors": {"parameters": {"BF16": "70"}}},
        {"safetensors": {"parameters": {"BF16": True}}},
        {"safetensors": {"parameters": {"BF16": -5}}},
        ["odd"],
    ],
)
def test_answers_without_a_size(hf, answer):
    hf["acme/model"] = answer
    assert catalogue.estimate("acme/model") == (
        None,
        "Hugging Face no dice cuánto ocupa; elige otro.",
    )


def test_unknown_and_unreachable(hf):
    hf["acme/missing"] = None
    hf["acme/down"] = OSError("no route")
    hf["acme/garbled"] = ValueError("bad json")
    assert "no existe" in catalogue.estimate("acme/missing")[1]
    assert "no responde" in catalogue.estimate("acme/down")[1]
    assert "no responde" in catalogue.estimate("acme/garbled")[1]


@pytest.mark.parametrize(
    "name",
    [
        "",
        "gpt",
        "a/b/c",
        "../etc/passwd",
        "acme/ model",
        "acme/m?x=1",
        "/model",
        "acme/",
    ],
)
def test_names_that_are_not_hugging_face_ids_are_not_sent(hf, name):
    hf[name] = RuntimeError("must not be asked")
    gb, why = catalogue.estimate(name)
    assert gb is None and "organización/modelo" in why


def test_fetch_reads_json_and_treats_404_and_401_as_unknown(monkeypatch):
    def opener(status=None, body=b"{}"):
        def urlopen(url, timeout):
            assert url == catalogue.HF_API + "acme/m" and timeout == 8
            if status:
                raise urllib.error.HTTPError(url, status, "x", {}, io.BytesIO())
            return io.BytesIO(body)

        return urlopen

    monkeypatch.setattr(
        catalogue.urllib.request,
        "urlopen",
        opener(body=json.dumps({"id": "acme/m"}).encode()),
    )
    assert catalogue.fetch_model_info("acme/m") == {"id": "acme/m"}
    for status in (401, 404):
        monkeypatch.setattr(catalogue.urllib.request, "urlopen", opener(status))
        assert catalogue.fetch_model_info("acme/m") is None
    monkeypatch.setattr(catalogue.urllib.request, "urlopen", opener(500))
    with pytest.raises(urllib.error.HTTPError):
        catalogue.fetch_model_info("acme/m")


def test_resolve_is_the_estimate_without_its_source(hf):
    hf["acme/model"] = {"safetensors": {"parameters": {"BF16": 10_000_000_000}}}
    hf["acme/missing"] = None
    assert catalogue.resolve("acme/model") == (32, None)
    gb, why = catalogue.resolve("acme/missing")
    assert gb is None and "no existe" in why


def test_the_reasons_in_english(hf):
    from flask_babel import force_locale

    hf["acme/model"] = {"safetensors": {"parameters": {"BF16": 70_000_000_000}}}
    with force_locale("en"):
        assert catalogue.estimate("openai/gpt-oss-120b") == (80, "lab catalogue")
        assert catalogue.estimate("acme/model") == (
            164,
            "Hugging Face: 140 GB of weights + margin",
        )
        assert (
            catalogue.estimate("acme/missing")[1]
            == "That model does not exist on Hugging Face (or it is private)."
        )
        assert (
            catalogue.estimate("nonsense")[1]
            == "Type organisation/model, like Qwen/Qwen3-8B."
        )
    assert catalogue.estimate("acme/model") == (
        164,
        "Hugging Face: 140 GB de pesos + margen",
    )
