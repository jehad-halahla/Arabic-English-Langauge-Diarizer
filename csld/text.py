"""Word-level language tags from code-switched transcripts.

All the corpora we use write English words in Latin script and Arabic words in
Arabic script, so a word's language can be read from its script. Rules:

* A word with any Latin letter is English, including Arabic clitics attached
  to an English stem ("الـAssistant", "ال+faculty", "هال[Ego]"): stage 1 labels
  mixed words by the stem's language.
* A word with Arabic letters and no Latin letters is Arabic. English loanwords
  written in Arabic script ("إيليفين") are therefore Arabic; corpus guidelines
  such as ArzEn's use Arabic script for loanwords pronounced the Arabic way.
* Words with neither (digits, symbols) are neutral. ``resolve_neutral`` gives
  them the language of their neighbours.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ARABIC_RANGES = "؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿"
# letters only: Arabic punctuation (، ؛ ؟) and Arabic-Indic digits share the block but carry no language
_ARABIC = re.compile("[\u0620-\u064A\u066E-\u06D3\u06D5\u06FA-\u06FF\u0750-\u077F\u08A0-\u08C9\uFB50-\uFDFF\uFE70-\uFEFC]")
_ARABIC_PUNCT = re.compile("[\u060C\u061B\u061F\u066A-\u066D\u06D4]")
_LATIN = re.compile(r"[A-Za-zÀ-ɏ]")
# a word: letters/digits plus joiners that can sit inside a word
_WORD = re.compile(rf"[\w{ARABIC_RANGES}'’+\-.@&]+")
_STRIP = "'’+-.@&\u0640"  # \u0640 is the tatweel joiner
_MARKUP = re.compile(r"<[^>]*>|[\[\](){}«»\"“”]")  # <UNK>, [brackets], quotes
# a short Arabic clitic written straight onto a bracketed English span: "هال[Ego]"
_CLITIC_BRACKET = re.compile(rf"(?:(?<=\s)|^)([{ARABIC_RANGES}]{{1,4}})\[")
_DEFINITE = {"ال", "الـ", "ال+", "الـ+"}


@dataclass(frozen=True)
class Word:
    text: str
    lang: str | None  # "ar", "en" or None for neutral tokens


def script_language(token: str) -> str | None:
    if _LATIN.search(token):
        return "en"
    if _ARABIC.search(token):
        return "ar"
    return None


def tag_words(transcript: str) -> list[Word]:
    """Split a transcript into words and tag each with a language (or None)."""
    text = _ARABIC_PUNCT.sub(" ", _MARKUP.sub(" ", _CLITIC_BRACKET.sub(r"\1", transcript)))
    tokens = [t.strip(_STRIP) for t in _WORD.findall(text)]
    tokens = [t for t in tokens if t]
    words: list[Word] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        # a stand-alone Arabic article before an English word belongs to it: "ال faculty"
        if tok in _DEFINITE and i + 1 < len(tokens) and script_language(tokens[i + 1]) == "en":
            words.append(Word(tok.rstrip("+") + tokens[i + 1], "en"))
            i += 2
            continue
        words.append(Word(tok, script_language(tok)))
        i += 1
    return words


def resolve_neutral(words: list[Word]) -> list[Word]:
    """Give neutral words (digits etc.) a language from their neighbours.

    If the nearest tagged words on both sides agree, use that language;
    otherwise use the previous one, or the next one at the start.
    Words stay neutral only if nothing in the utterance is tagged.
    """
    langs = [w.lang for w in words]
    out = []
    for i, w in enumerate(words):
        if w.lang is not None:
            out.append(w)
            continue
        prev = next((langs[j] for j in range(i - 1, -1, -1) if langs[j]), None)
        nxt = next((langs[j] for j in range(i + 1, len(langs)) if langs[j]), None)
        out.append(Word(w.text, prev or nxt))
    return out


def switch_count(words: list[Word]) -> int:
    langs = [w.lang for w in words if w.lang]
    return sum(a != b for a, b in zip(langs, langs[1:]))
