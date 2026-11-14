"""How much memory a model needs to be served, roughly.

The lab's catalogue answers for the models people use most. For the rest
the estimate comes from the size of the weights Hugging Face publishes,
plus 10 % and 10 GB for the KV cache and the server.
"""

import json
import math
import re
import urllib.error
import urllib.request

from flask_babel import gettext as _
from flask_babel import lazy_gettext as _l

#: (Hugging Face id, GB to serve it with vLLM, note)
CATALOGUE = [
    ("openai/gpt-oss-20b", 24, _l("fast, good for trying things")),
    ("Qwen/Qwen3.5-0.8B", 12, _l("tiny: what a small model can and cannot do")),
    ("HuggingFaceTB/SmolLM3-3B", 17, _l("small, open data and code")),
    ("ibm-granite/granite-4.2-3b", 19, _l("small")),
    ("microsoft/Phi-4-mini-instruct", 19, _l("small")),
    ("Qwen/Qwen3.5-4B", 21, _l("small and fast, understands images")),
    ("google/gemma-4-E2B-it", 22, _l("small, understands images")),
    ("mistralai/Ministral-3-8B-Instruct-2512", 22, _l("European, good in Spanish")),
    ("allenai/Olmo-3-7B-Instruct", 27, _l("open data and code")),
    ("Qwen/Qwen2.5-Coder-7B-Instruct", 27, _l("for code; the base of the UVL model")),
    ("jagalindo/uvl-qwen2.5-coder-7b-sft-merged", 27, _l("tuned to write UVL models")),
    (
        "BSC-LT/salamandra-7b-instruct-2606",
        28,
        _l("made for Spanish and the other languages of Spain"),
    ),
    ("google/gemma-4-E4B-it", 28, _l("small, understands images")),
    ("Qwen/Qwen3-8B", 28, ""),
    ("meta-llama/Llama-3.1-8B-Instruct", 28, ""),
    ("Qwen/Qwen3.5-9B", 32, _l("understands images")),
    ("google/gemma-4-26B-A4B-it", 67, _l("fast, understands images")),
    ("Qwen/Qwen3.8-27B", 71, _l("understands images")),
    ("google/gemma-4-31B-it", 79, _l("understands images")),
    ("openai/gpt-oss-120b", 80, _l("the most capable that fits on one machine")),
    ("Qwen/Qwen3.6-35B-A3B", 89, _l("fast, understands images")),
]

BYTES_PER_TYPE = {
    "F64": 8,
    "F32": 4,
    "BF16": 2,
    "F16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}
HF_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,95}$")
HF_API = "https://huggingface.co/api/models/"
#: What Hugging Face said about each model already asked for: the weights do
#: not change size, and the models page asks for every downloaded one.
_known: dict[str, int] = {}


def suggestions():
    return [(name, gb) for name, gb, _ in CATALOGUE]


def from_catalogue(model: str):
    for name, gb, note in CATALOGUE:
        if name.lower() == model.lower():
            return gb
    return None


def fetch_model_info(model: str) -> dict | None:
    """Hugging Face's description of a model, None if it does not know it.
    Raises OSError when Hugging Face cannot be reached."""
    try:
        with urllib.request.urlopen(HF_API + model, timeout=8) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code in (401, 404):
            return None
        raise


def _weights_bytes(info) -> int:
    """Bytes of the weights from Hugging Face's answer, 0 when it does not
    say (or says it in a shape this does not understand)."""
    safetensors = info.get("safetensors") if isinstance(info, dict) else None
    params = safetensors.get("parameters") if isinstance(safetensors, dict) else None
    if not isinstance(params, dict):
        return 0
    return sum(
        n * BYTES_PER_TYPE.get(t, 2)
        for t, n in params.items()
        if isinstance(n, int) and not isinstance(n, bool) and n > 0
    )


def estimate(model: str):
    """(gb, where it comes from) or (None, why not), in the reader's language."""
    model = (model or "").strip()
    gb = from_catalogue(model)
    if gb is not None:
        return gb, _("lab catalogue")
    if not HF_ID.match(model):
        return None, _("Type organisation/model, like Qwen/Qwen3-8B.")
    if model.lower() in _known:
        total = _known[model.lower()]
        return _gb(total), _(
            "Hugging Face: %(gb)s GB of weights + margin", gb=f"{total / 1e9:.0f}"
        )
    try:
        info = fetch_model_info(model)
    except (OSError, ValueError):
        return None, _("Hugging Face is not answering; try again in a while.")
    if info is None:
        return None, _("That model does not exist on Hugging Face (or it is private).")
    total = _weights_bytes(info)
    if not total:
        return None, _("Hugging Face does not say how big it is; pick another one.")
    _known[model.lower()] = total
    return _gb(total), _(
        "Hugging Face: %(gb)s GB of weights + margin", gb=f"{total / 1e9:.0f}"
    )


def _gb(total_bytes: int) -> int:
    return math.ceil(total_bytes / 1e9 * 1.1 + 10)


def resolve(model: str):
    """For reservations: (gb, None) or (None, why not)."""
    gb, source = estimate(model)
    return (gb, None) if gb is not None else (None, source)


def cached(app=None) -> list[str]:
    """Models already in the machines' shared cache, from MODEL_MEMORY_CACHED
    (comma separated) until the machines report it themselves."""
    from flask import current_app

    raw = (app or current_app).config.get("MODEL_MEMORY_CACHED", "")
    return [m.strip() for m in str(raw).split(",") if m.strip()]
