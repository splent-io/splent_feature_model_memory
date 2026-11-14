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

    def fake(model, revision=""):
        answer = answers.get(model + (f"@{revision}" if revision else ""))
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
            assert url == catalogue.HF_API + "acme/m?blobs=true" and timeout == 8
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
            == "Type organisation/model, like Qwen/Qwen3-8B, or paste its Hugging Face link."
        )
    assert catalogue.estimate("acme/model") == (
        164,
        "Hugging Face: 140 GB de pesos + margen",
    )


# -- links, branches and GGUF ---------------------------------------------


@pytest.mark.parametrize(
    "text, ref",
    [
        ("acme/m", ("acme/m", "", "", "")),
        ("acme/m:Q4_K_M", ("acme/m", "Q4_K_M", "", "")),
        ("acme/m@v2", ("acme/m", "", "v2", "")),
        ("https://huggingface.co/acme/m", ("acme/m", "", "", "")),
        ("huggingface.co/acme/m/", ("acme/m", "", "", "")),
        ("https://hf.co/acme/m?x=1#top", ("acme/m", "", "", "")),
        ("https://huggingface.co/models/acme/m", ("acme/m", "", "", "")),
        ("https://huggingface.co/acme/m/tree/main", ("acme/m", "", "", "")),
        ("https://huggingface.co/acme/m/tree/v2", ("acme/m", "", "v2", "")),
        (
            "https://huggingface.co/acme/m-GGUF/tree/main/UD-IQ4_XS",
            ("acme/m-GGUF", "", "", "UD-IQ4_XS"),
        ),
        (
            "https://huggingface.co/acme/m-GGUF/resolve/main/m-Q8_0.gguf?download=true",
            ("acme/m-GGUF", "", "", "m-Q8_0.gguf"),
        ),
    ],
)
def test_parse_reads_ids_names_and_links(text, ref):
    assert tuple(catalogue.parse(text)) == ref


@pytest.mark.parametrize(
    "text",
    [
        "https://huggingface.co/datasets/acme/d",
        "https://huggingface.co/spaces/acme/s",
        "https://huggingface.co/acme",
        "https://example.com/acme/m",
        "https://huggingface.co/acme/m/tree/a%20b",
        "acme/m:",
        "acme/m@",
    ],
)
def test_parse_refuses_what_is_not_a_model(text):
    assert catalogue.parse(text) is None


@pytest.mark.parametrize(
    "path, tag",
    [
        ("Qwen3-8B-Q4_K_M.gguf", "Q4_K_M"),
        ("UD-IQ4_XS/Next-UD-IQ4_XS-00001-of-00003.gguf", "UD-IQ4_XS"),
        ("other-name.Q5_K_S.gguf", "Q5_K_S"),
        ("BF16/weights-00002-of-00002.gguf", "BF16"),
        ("mmproj-F16.gguf", None),
        ("README.md", None),
    ],
)
def test_gguf_tags(path, tag):
    assert (
        catalogue.gguf_tag(
            path, "acme/Qwen3-8B-GGUF" if "Qwen3" in path else "acme/Next-GGUF"
        )
        == tag
    )


def _gguf_repo():
    return {
        "siblings": [
            {"rfilename": "README.md", "size": 10},
            {"rfilename": "mmproj-F16.gguf", "size": 9},
            {"rfilename": "Next-Q4_K_M.gguf", "size": 20_000_000_000},
            {
                "rfilename": "UD-IQ4_XS/Next-UD-IQ4_XS-00001-of-00002.gguf",
                "size": 50_000_000_000,
            },
            {
                "rfilename": "UD-IQ4_XS/Next-UD-IQ4_XS-00002-of-00002.gguf",
                "size": 44_000_000_000,
            },
        ]
    }


@pytest.mark.parametrize(
    "text",
    [
        "https://huggingface.co/acme/Next-GGUF/tree/main/UD-IQ4_XS",
        "https://huggingface.co/acme/Next-GGUF/blob/main/UD-IQ4_XS/Next-UD-IQ4_XS-00002-of-00002.gguf",
        "acme/Next-GGUF:ud-iq4_xs",
        "acme/next-gguf:UD-IQ4_XS",
    ],
)
def test_a_gguf_link_becomes_repo_colon_quant(hf, text):
    hf["acme/Next-GGUF"] = hf["acme/next-gguf"] = _gguf_repo()
    gb, source, name = catalogue.canonical_estimate(text)
    assert name.endswith(":UD-IQ4_XS") and name.lower() == "acme/next-gguf:ud-iq4_xs"
    # llama.cpp takes no share up front: 94 GB of weights fit on one GB10.
    assert gb == 104 and source.startswith("Hugging Face: 94 GB")
    assert catalogue.canonical(text) == (name, None)


def test_a_gguf_repo_without_a_quantisation_says_which_there_are(hf):
    hf["acme/Next-GGUF"] = _gguf_repo()
    name, why = catalogue.canonical("https://huggingface.co/acme/Next-GGUF")
    assert name is None
    assert "acme/Next-GGUF:Q4_K_M" in why and "Q4_K_M, UD-IQ4_XS" in why


def test_wrong_quantisations_and_branches(hf):
    hf["acme/Next-GGUF"] = _gguf_repo()
    hf["acme/model"] = {"safetensors": {"parameters": {"BF16": 1_000_000_000}}}
    assert catalogue.canonical("acme/Next-GGUF:Q2_K")[0] is None
    assert catalogue.canonical("acme/Next-GGUF@v2")[0] is None
    assert catalogue.canonical("acme/model:Q4_K_M")[0] is None


def test_a_branch_is_kept_and_sized_from_it(hf):
    hf["acme/model@v2"] = {"safetensors": {"parameters": {"BF16": 10_000_000_000}}}
    assert catalogue.canonical_estimate(
        "https://huggingface.co/acme/model/tree/v2"
    ) == (
        32,
        "Hugging Face: 20 GB de pesos + margen",
        "acme/model@v2",
    )


def test_links_to_the_catalogue_keep_its_spelling(hf):
    hf["qwen/qwen3-8b"] = RuntimeError("must not be asked")
    assert catalogue.canonical("https://huggingface.co/Qwen/Qwen3-8B/tree/main") == (
        "Qwen/Qwen3-8B",
        None,
    )
    assert catalogue.canonical(" qwen/QWEN3-8b ") == ("Qwen/Qwen3-8B", None)


def test_the_answer_is_remembered(hf):
    hf["acme/Next-GGUF"] = _gguf_repo()
    name = catalogue.canonical("acme/Next-GGUF:Q4_K_M")[0]
    hf["acme/Next-GGUF"] = RuntimeError("must not be asked again")
    assert catalogue.estimate(name)[0] == 30


@pytest.mark.parametrize(
    "name, url",
    [
        ("acme/m", "https://huggingface.co/acme/m"),
        ("acme/m-GGUF:Q4_K_M", "https://huggingface.co/acme/m-GGUF"),
        ("acme/m@v2", "https://huggingface.co/acme/m/tree/v2"),
    ],
)
def test_hf_url(name, url):
    assert catalogue.hf_url(name) == url
