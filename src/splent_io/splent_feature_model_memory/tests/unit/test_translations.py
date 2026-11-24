"""The Spanish catalogue is complete, compiled and extracted from the code."""

from pathlib import Path

from babel.messages.mofile import read_mo
from babel.messages.pofile import read_po

TRANSLATIONS = Path(__file__).resolve().parents[2] / "translations"
PO = TRANSLATIONS / "es" / "LC_MESSAGES" / "messages.po"
MO = PO.with_suffix(".mo")
POT = TRANSLATIONS / "messages.pot"


def _read(path, locale=None):
    with open(path, "rb") as f:
        return read_po(f, locale=locale)


def _ids(catalog):
    return {m.id for m in catalog if m.id}


def test_every_message_is_translated_and_none_is_fuzzy():
    catalog = _read(PO, "es")
    untranslated = [
        m.id
        for m in catalog
        if m.id
        and (not m.string or (isinstance(m.string, tuple) and not all(m.string)))
    ]
    fuzzy = [m.id for m in catalog if m.id and m.fuzzy]
    assert untranslated == [] and fuzzy == []


def _messages(catalog):
    def forms(value):
        return tuple(value) if isinstance(value, (tuple, list)) else (value,)

    return {
        (m.context, forms(m.id)): forms(m.string)
        for m in catalog
        if m.id and not m.fuzzy
    }


def test_the_compiled_catalogue_is_up_to_date():
    """The compiled catalogue says what the source says. Compared by
    content, not by the files' dates: git keeps no dates, so a fresh
    checkout may write the .mo a moment before the .po."""
    assert MO.is_file()
    with open(MO, "rb") as f:
        compiled = read_mo(f)
    assert _messages(compiled) == _messages(_read(PO, "es"))


def test_the_catalogue_matches_the_template():
    assert _ids(_read(PO, "es")) == _ids(_read(POT))
