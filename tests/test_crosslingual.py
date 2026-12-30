import pytest

from src.common.schemas import Chunk, RetrievedChunk
from src.crosslingual.arabic_norm import detect_lang, normalize_arabic
from src.crosslingual.retriever import CrossLingualRetriever, rrf_fuse
from src.crosslingual.translate import QueryTranslator, clean_translation
from src.generation.llm_client import LLMResponse


def hit(cid, rank=1):
    chunk = Chunk(id=cid, text=cid, source="wikipedia_fr", doc_title="D")
    return RetrievedChunk(chunk=chunk, score=1.0 / rank, rank=rank)


class RecordingRetriever:
    def __init__(self, by_query=None):
        self.by_query = by_query or {}
        self.queries = []

    def search(self, query, k=10):
        self.queries.append(query)
        return self.by_query.get(query, [hit("x#0")])[:k]


class FakeLLM:
    model = "fake"

    def __init__(self, text="Quel est le traitement ?"):
        self.text = text
        self.calls = 0

    def generate(self, system, user, **kw):
        self.calls += 1
        return LLMResponse(text=self.text, model="ollama:fake", latency_s=0.0)


# --- Arabic normalisation and detection ----------------------------------------------
def test_normalize_arabic_steps():
    assert normalize_arabic("أَعْرَاض إِسهال آلام") == "اعراض اسهال الام"
    assert normalize_arabic("مستشفى") == "مستشفي"
    assert normalize_arabic("ســكري ١٥٠") == "سكري 150"
    assert normalize_arabic("حرارة") == "حرارة"  # ta marbuta kept by default
    assert normalize_arabic("حرارة", ta_marbuta=True) == "حراره"
    assert normalize_arabic("أَ", diacritics=False, alef=False) == "أَ"


@pytest.mark.parametrize(
    "text, lang",
    [
        ("ما هو علاج الربو؟", "ar"),
        ("Quel est le traitement de la crise d'asthme ?", "fr"),
        ("What is the treatment of an asthma attack?", "en"),
        ("Score d'Apgar ?", "fr"),
        ("Which mutation causes sickle cell disease?", "en"),
        ("ما هو دور الـ salbutamol ؟", "ar"),
    ],
)
def test_detect_lang(text, lang):
    assert detect_lang(text) == lang


# --- translation ---------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, clean",
    [
        ("Traduction : « Quel est le traitement ? »", "Quel est le traitement ?"),
        ('"Quel est le traitement ?"\n\nNote: I kept the drug name.', "Quel est le traitement ?"),
        ("   ", ""),
    ],
)
def test_clean_translation(raw, clean):
    assert clean_translation(raw) == clean


def test_translator_caches_on_disk(tmp_path):
    path = tmp_path / "t.json"
    llm = FakeLLM()
    assert QueryTranslator(llm, cache_path=path).translate("ما هو العلاج؟") == llm.text
    again = QueryTranslator(llm, cache_path=path)
    assert again.translate("ما هو العلاج؟") == llm.text and llm.calls == 1


def test_translator_falls_back_to_original_on_empty_output():
    assert QueryTranslator(FakeLLM(""), cache_path=None).translate("سؤال") == "سؤال"


# --- retriever -----------------------------------------------------------------------
def make(mode, base=None, llm=None, **kw):
    base = base or RecordingRetriever()
    translator = QueryTranslator(llm or FakeLLM(), cache_path=None)
    return CrossLingualRetriever(base, translator, mode=mode, **kw), base


def test_direct_searches_query_as_written():
    r, base = make("direct")
    r.search("ما هو العلاج؟")
    assert base.queries == ["ما هو العلاج؟"]


def test_translate_searches_translation_only():
    r, base = make("translate")
    r.search("What is the treatment?")
    assert base.queries == ["Quel est le traitement ?"] and r.last_queries == base.queries


def test_french_query_is_never_translated():
    llm = FakeLLM()
    r, base = make("both", llm=llm)
    r.search("Quel est le traitement de l'asthme ?")
    assert base.queries == ["Quel est le traitement de l'asthme ?"] and llm.calls == 0


def test_both_fuses_original_and_translation():
    base = RecordingRetriever(
        {
            "What is the treatment?": [hit("a#0"), hit("b#0", 2)],
            "Quel est le traitement ?": [hit("b#0"), hit("c#0", 2)],
        }
    )
    r, _ = make("both", base=base)
    assert [h.chunk.id for h in r.search("What is the treatment?", k=3)] == ["b#0", "a#0", "c#0"]


def test_arabic_normalisation_applied_before_search():
    r, base = make("direct", normalize_ar=True)
    r.search("ما هي أعراض الحُمّى؟")
    assert base.queries == ["ما هي اعراض الحمي؟"]


def test_translation_modes_need_a_translator():
    with pytest.raises(ValueError):
        CrossLingualRetriever(RecordingRetriever(), None, mode="translate")


def test_rrf_fuse_ranks():
    fused = rrf_fuse([[hit("a#0"), hit("b#0", 2)], [hit("b#0")]], k=5)
    assert [(h.chunk.id, h.rank) for h in fused] == [("b#0", 1), ("a#0", 2)]


class SeqLLM:
    model = "fake"

    def __init__(self, *texts):
        self.texts = list(texts)
        self.users = []

    def generate(self, system, user, **kw):
        self.users.append(user)
        return LLMResponse(text=self.texts.pop(0), model="ollama:fake", latency_s=0.0)


@pytest.mark.parametrize(
    "source, translation, ok",
    [
        ("What is the SAMU number in Tunisia?", "Quel est le numéro du SAMU en Tunisie ?", True),
        ("What is the SAMU number in Tunisia?", "Le numéro du SAMU en Tunisie est le 190.", False),
        (
            "ما العناصر الخمسة لمقياس أبغار؟",
            "ما العناصر الخمسة التي يقيمها مقياس أبغار هي :",
            False,
        ),
        ("Score d'Apgar", "Score d'Apgar", True),  # not a question: no "?" required
        ("Which test?", "Which test is used?", False),  # still English
        ("Which test?", "", False),
    ],
)
def test_is_valid_translation(source, translation, ok):
    assert QueryTranslator(FakeLLM(), cache_path=None).is_valid(source, translation) is ok


def test_answer_instead_of_translation_is_retried():
    llm = SeqLLM("Le numéro du SAMU en Tunisie est le 190.", "Quel est le numéro du SAMU ?")
    t = QueryTranslator(llm, cache_path=None)
    assert t.translate("What is the SAMU number?") == "Quel est le numéro du SAMU ?"
    assert t.last_status == "retried" and "Do NOT answer" in llm.users[1]


def test_two_bad_outputs_fall_back_to_the_original_query():
    t = QueryTranslator(SeqLLM("C'est 190.", "190."), cache_path=None)
    assert t.translate("What is the SAMU number?") == "What is the SAMU number?"
    assert t.last_status == "fallback"


def test_old_cache_entries_are_checked(tmp_path):
    path = tmp_path / "t.json"
    first = QueryTranslator(FakeLLM(), cache_path=path)
    good, bad = "What is the treatment?", "What is the SAMU number?"
    first._cache = {first._key(good): "Quel est le traitement ?", first._key(bad): "C'est 190."}
    first._save()
    llm = SeqLLM("Quel est le numéro du SAMU ?")
    t = QueryTranslator(llm, cache_path=path)
    assert t.translate(good) == "Quel est le traitement ?" and llm.users == []
    assert t.translate(bad) == "Quel est le numéro du SAMU ?" and len(llm.users) == 1


def test_detect_lang_can_abstain():
    assert detect_lang("150 G/L", default=None) is None
    assert detect_lang("150 G/L") == "fr"
