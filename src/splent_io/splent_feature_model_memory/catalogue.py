"""How much memory a model needs to be served, roughly.

The lab's catalogue answers for the models people use most. For the rest
the estimate comes from the size of the weights Hugging Face publishes,
plus 10 % and 10 GB for the KV cache and the server (no 10 % for GGUF).

People may type an id or paste any Hugging Face link: ``canonical`` turns
it into the name a booking keeps, which is also what the machines serve:

* ``org/model``: the main branch, served by vLLM;
* ``org/model@branch``: another branch (vLLM ``--revision``);
* ``org/repo-GGUF:QUANT``: one quantisation of a GGUF repo, served by
  llama.cpp (``-hf org/repo-GGUF:QUANT``), where QUANT is the tag of its
  files (``Q4_K_M``, ``UD-IQ4_XS``...), split files and folders included.
"""

import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import NamedTuple

from flask_babel import gettext as _
from flask_babel import lazy_gettext as _l

#: (Hugging Face id, GB to serve it with vLLM, note)
CATALOGUE = [
    ("openai/gpt-oss-20b", 24, _l("fast, good for trying things")),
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
    ("Qwen/Qwen3-Embedding-8B", 32, _l("embeddings for searching documents; API only")),
    ("google/gemma-4-26B-A4B-it", 67, _l("fast, understands images")),
    ("Qwen/Qwen3-Coder-30B-A3B-Instruct", 77, _l("for code, fast")),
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
#: A name as a booking keeps it: id, then a GGUF tag or a branch.
NAME = re.compile(
    r"^(?P<repo>[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,95})"
    r"(?::(?P<quant>[\w.-]{1,60})|@(?P<revision>[\w.-]{1,100}))?$"
)
#: A Hugging Face link, with or without https:// (huggingface.co or hf.co).
LINK = re.compile(
    r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/(?P<path>.*)$", re.I
)
SPLIT = re.compile(r"-\d{5}-of-(\d{5})$", re.I)
QUANT_AT_END = re.compile(r"(?:UD-)?(?:I?Q\d\w*|TQ\d\w*|MXFP4\w*|BF16|F16|F32)$", re.I)
#: What Hugging Face said about each model already asked for: the weights do
#: not change size, and the models page asks for every downloaded one.
_known: dict[str, tuple[int, str]] = {}


class Ref(NamedTuple):
    """What a typed name or a pasted link points at. ``hint`` is the folder
    or file of a link, to find the quantisation from."""

    repo: str
    quant: str = ""
    revision: str = ""
    hint: str = ""

    @property
    def name(self) -> str:
        if self.quant:
            return f"{self.repo}:{self.quant}"
        if self.revision:
            return f"{self.repo}@{self.revision}"
        return self.repo


def parse(text: str):
    """The Ref of an id, a booking name or a Hugging Face link; None when it
    is none of them. Says nothing about whether it exists."""
    text = (text or "").strip()
    link = LINK.match(text)
    if not link:
        m = NAME.match(text)
        if not m:
            return None
        return Ref(m["repo"], m["quant"] or "", m["revision"] or "")
    path = link["path"].split("#")[0].split("?")[0].strip("/")
    parts = [urllib.parse.unquote(p) for p in path.split("/") if p]
    if parts and parts[0] == "models":
        parts = parts[1:]
    if parts and parts[0] in ("datasets", "spaces", "collections", "papers"):
        return None
    if len(parts) < 2 or not HF_ID.match(f"{parts[0]}/{parts[1]}"):
        return None
    repo = f"{parts[0]}/{parts[1]}"
    if len(parts) >= 4 and parts[2] in ("tree", "blob", "resolve"):
        revision = parts[3] if parts[3] != "main" else ""
        if revision and not re.fullmatch(r"[\w.-]{1,100}", revision):
            return None
        return Ref(repo, "", revision, "/".join(parts[4:]))
    return Ref(repo)


def gguf_tag(path: str, repo: str):
    """The quantisation a GGUF file of ``repo`` belongs to, as llama.cpp's
    ``-hf repo:TAG`` names it: what follows the model's name in the file
    (``Qwen3-8B-Q4_K_M.gguf`` → ``Q4_K_M``, split parts and folders
    included). None for what is not a model file (mmproj, other files)."""
    file = path.rsplit("/", 1)[-1]
    if not file.lower().endswith(".gguf") or "mmproj" in file.lower():
        return None
    stem = SPLIT.sub("", file[:-5])
    base = re.sub(r"[-_.]gguf$", "", repo.split("/", 1)[-1], flags=re.I)
    if stem.lower().startswith(base.lower() + "-") and len(stem) > len(base) + 1:
        return stem[len(base) + 1 :]
    found = QUANT_AT_END.search(stem)
    if found:
        return found.group(0)
    folder = path.rsplit("/", 2)[-2] if "/" in path else ""
    return folder or stem


def gguf_quants(repo: str, files) -> dict[str, int]:
    """Each quantisation in a repo's file list ([{rfilename, size}...]) and
    the bytes of its files."""
    out = {}
    for f in files or []:
        if not isinstance(f, dict):
            continue
        path = str(f.get("rfilename") or "")
        tag = gguf_tag(path, repo)
        if tag:
            size = f.get("size")
            ok = isinstance(size, int) and not isinstance(size, bool) and size > 0
            out[tag] = out.get(tag, 0) + (size if ok else 0)
    return out


def _pick_quant(ref: Ref, quants: dict[str, int]):
    """The tag the Ref asks for, as the repo spells it; None if none fits."""
    by_lower = {tag.lower(): tag for tag in quants}
    if ref.quant:
        return by_lower.get(ref.quant.lower())
    hint = ref.hint.strip("/")
    if not hint:
        return None
    if hint.lower().endswith(".gguf"):
        tag = gguf_tag(hint, ref.repo)
        return by_lower.get((tag or "").lower())
    # A folder: the tag its files have, or the folder's own name.
    folder = hint.rsplit("/", 1)[-1]
    return by_lower.get(folder.lower())


def suggestions():
    return [(name, gb) for name, gb, _ in CATALOGUE]


def from_catalogue(model: str):
    for name, gb, note in CATALOGUE:
        if name.lower() == model.lower():
            return gb
    return None


def fetch_model_info(model: str, revision: str = "") -> dict | None:
    """Hugging Face's description of a model (with the size of each file),
    None if it does not know it. Raises OSError when Hugging Face cannot be
    reached."""
    path = model + (f"/revision/{urllib.parse.quote(revision)}" if revision else "")
    try:
        with urllib.request.urlopen(
            HF_API + path + "?blobs=true", timeout=8
        ) as response:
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


def canonical(text: str):
    """(the name a booking keeps, None) for what was typed or pasted, or
    (None, why not) in the reader's language. Asks Hugging Face for GGUF
    repos and branches (to find the quantisation and check it is there);
    a plain id goes as it is typed."""
    gb, why, name = _look(text)
    return (name, None) if name else (None, why)


def estimate(model: str):
    """(gb, where it comes from) or (None, why not), in the reader's language."""
    gb, why, _name = _look(model)
    return gb, why


def canonical_estimate(text: str):
    """(gb, where it comes from, name a booking keeps) or (None, why not,
    None): the estimate and the name in one look."""
    return _look(text)


def _look(text: str):
    """(gb, source, name) or (None, why not, None)."""
    text = (text or "").strip()
    ref = parse(text)
    if ref is None:
        return (
            None,
            _(
                "Type organisation/model, like Qwen/Qwen3-8B, or paste its Hugging Face link."
            ),
            None,
        )
    if not (ref.quant or ref.revision or ref.hint):
        for name, gb, _note in CATALOGUE:
            if name.lower() == ref.repo.lower():
                return gb, _("lab catalogue"), name
    key = ref.name.lower() if not ref.hint else None
    if key and key in _known:
        total, name = _known[key]
        return _gb(total, name), _source(total), name
    try:
        info = fetch_model_info(ref.repo, ref.revision)
    except (OSError, ValueError):
        return None, _("Hugging Face is not answering; try again in a while."), None
    if info is None:
        return (
            None,
            _("That model does not exist on Hugging Face (or it is private)."),
            None,
        )
    if not isinstance(info, dict):
        return (
            None,
            _("Hugging Face does not say how big it is; pick another one."),
            None,
        )
    quants = gguf_quants(ref.repo, info.get("siblings"))
    # A repo with both kinds of weights is GGUF only when that is asked for.
    if quants and (ref.quant or _pick_quant(ref, quants) or not _weights_bytes(info)):
        if ref.revision:
            return None, _("GGUF models are taken from the main branch."), None
        tag = _pick_quant(ref, quants)
        if tag is None:
            return (
                None,
                _(
                    "Choose a quantisation: paste the link of its folder or file, "
                    "or add it after a colon (%(example)s). This repo has: %(quants)s.",
                    example=f"{ref.repo}:{_suggested(quants)}",
                    quants=", ".join(sorted(quants)),
                ),
                None,
            )
        total, ref = quants[tag], Ref(ref.repo, tag)
    else:
        if ref.quant:
            return (
                None,
                _("That repo has no GGUF files; type it without the colon."),
                None,
            )
        ref = Ref(ref.repo, "", ref.revision)
        total = _weights_bytes(info)
    if not total:
        return (
            None,
            _("Hugging Face does not say how big it is; pick another one."),
            None,
        )
    _known[ref.name.lower()] = (total, ref.name)
    return _gb(total, ref.name), _source(total), ref.name


def _suggested(quants: dict[str, int]) -> str:
    for tag in ("Q4_K_M", "UD-Q4_K_XL", "Q4_K_XL"):
        if tag in quants:
            return tag
    return sorted(quants)[0]


def _source(total: int) -> str:
    return _("Hugging Face: %(gb)s GB of weights + margin", gb=f"{total / 1e9:.0f}")


def hf_url(name: str) -> str:
    """The Hugging Face page of a booking name (the repo, or the branch)."""
    ref = parse(name)
    if ref is None:
        return "https://huggingface.co/"
    url = f"https://huggingface.co/{ref.repo}"
    return url + (f"/tree/{ref.revision}" if ref.revision else "")


def _gb(total_bytes: int, name: str = "") -> int:
    """vLLM takes its share of the memory up front: the weights, 10 % and
    10 GB. llama.cpp (GGUF, ``org/repo:QUANT``) only what it uses: the
    weights and 10 GB for the KV cache and the server (measured: the 94 GB
    of Qwen3.8-Flash-Next UD-IQ4_XS start in 1 min 45 s on one GB10)."""
    if ":" in name:
        return math.ceil(total_bytes / 1e9 + 10)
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
