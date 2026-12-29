"""Offline tests for Wikipedia XML dump extraction and wikitext cleaning."""

from pathlib import Path

from src.ingestion.wiki_extract import (
    clean_wikitext,
    coverage_report,
    extract_categories,
    infer_module,
    is_medical_article,
    iter_wiki_dump,
    load_documents,
    save_documents,
)

SAMPLE_XML = """\
<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.10/">
  <page>
    <title>Diabète de type 2</title>
    <ns>0</ns>
    <revision>
      <text>{{Infobox Maladie
        | nom = Diabète
        | image = {{Exemple|nested}}
      }}
      <!-- commentaire interne -->
      Le '''diabète de type 2''' est une [[maladie métabolique]] chronique&lt;ref name="who"&gt;OMS 2024&lt;/ref&gt;.
      [[Fichier:Glucose.png|thumb|Schéma [[chimique]]]]

      == Diagnostic ==
      La glycémie à jeun ≥ 7,0 mmol/L confirme le diagnostic&lt;ref/&gt; et l'HbA1c ≥ 6,5 % est utilisée.
      {{citation|texte important à ignorer}}

      == Traitement ==
      La [[metformine]] reste le traitement de première intention.
      * Mesures hygiéno-diététiques
      * Activité physique régulière

      == Notes et références ==
      Texte bibliographique à supprimer.

      == Voir aussi ==
      * [[Diabète de type 1]]

      [[Catégorie:Diabète]]
      [[Catégorie:Endocrinologie]]
      </text>
    </revision>
  </page>
  <page>
    <title>Redirection asthme</title>
    <ns>0</ns>
    <redirect title="Asthme" />
    <revision><text>#REDIRECT [[Asthme]]</text></revision>
  </page>
  <page>
    <title>Discussion:Diabète</title>
    <ns>1</ns>
    <revision><text>Page de discussion [[Catégorie:Médecine]]</text></revision>
  </page>
  <page>
    <title>Club de football</title>
    <ns>0</ns>
    <revision><text>Un club de sport très ancien. [[Catégorie:Football]]</text></revision>
  </page>
</mediawiki>
"""


def test_clean_wikitext_preserves_headings_and_strips_markup():
    raw = (
        "{{Infobox|a={{b}}}}\n"
        "<!-- secret -->Le '''salbutamol''' traite l'[[asthme bronchique|asthme]]<ref>ref</ref>.\n"
        "[[Fichier:Inhaler.png|thumb|Un [[aérosol]]]]\n\n"
        "== Traitement ==\n"
        "* Dose initiale : 200 µg\n\n"
        "== Notes et références ==\n"
        "Ignored citation text.\n"
        "[[Catégorie:Pneumologie]]\n"
    )
    cleaned = clean_wikitext(raw)
    assert "Infobox" not in cleaned
    assert "secret" not in cleaned
    assert "ref" not in cleaned
    assert "Inhaler.png" not in cleaned
    assert "Ignored citation text" not in cleaned
    assert "Catégorie" not in cleaned
    assert "Le salbutamol traite l'asthme." in cleaned
    assert "## Traitement" in cleaned
    assert "- Dose initiale : 200 µg" in cleaned


def test_clean_wikitext_self_closing_ref_before_paired_ref():
    raw = 'Phrase A<ref name="a" /> et phrase B importante<ref>source B</ref>.'
    cleaned = clean_wikitext(raw)
    assert cleaned == "Phrase A et phrase B importante."


def test_extract_categories_and_medical_filter():
    cats = extract_categories(
        "Texte [[Catégorie:Cardiologie|A]] [[Catégorie:Cardiologie]] [[Category:Heart]]"
    )
    assert cats == ["Cardiologie", "Heart"]
    assert is_medical_article("HTA", ["Cardiologie"]) is True
    assert is_medical_article("Ligue 1", ["Football"]) is False


def test_infer_module():
    assert infer_module("Hypertension artérielle", ["Cardiologie"]) == "cardiologie"
    assert infer_module("Crise d'asthme", ["Maladie respiratoire"]) == "pneumologie"
    assert infer_module("Sujet inconnu", []) is None


def test_iter_wiki_dump_filters_and_roundtrips_jsonl(tmp_path: Path):
    dump_path = tmp_path / "mini.xml"
    dump_path.write_text(SAMPLE_XML, encoding="utf-8")

    docs = list(iter_wiki_dump(dump_path, lang="fr", version="2026-11", min_chars=80))
    assert len(docs) == 1
    doc = docs[0]
    assert doc.id == "wiki:Diabète_de_type_2"
    assert doc.source == "wikipedia_fr"
    assert doc.version == "2026-11"
    assert doc.module == "endocrinologie"
    assert "## Diagnostic" in doc.text
    assert "## Traitement" in doc.text
    assert "Notes et références" not in doc.text
    assert "Voir aussi" not in doc.text
    assert "7,0 mmol/L" in doc.text
    assert doc.categories == ["Diabète", "Endocrinologie"]

    out_path = tmp_path / "docs.jsonl"
    assert save_documents(docs, out_path) == 1
    loaded = load_documents(out_path)
    assert loaded[0].id == doc.id
    assert coverage_report(loaded) == {"endocrinologie": 1}
