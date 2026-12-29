# Questions d'évaluation ouvertes

Un fichier par langue et par autrice : `open_questions/{fr,en,ar}_{rihem,hiba}.jsonl`.

`*_rihem.jsonl` : 50 questions par langue sur l'hématologie, la pédiatrie, la neurologie et les
urgences, dont 9 non répondables (18 %).

> **Statut : brouillon à relire.** Questions, réponses et traductions doivent être vérifiées par
> l'autrice, puis par le clinicien, avant le run sur le test. Les réponses suivent Wikipédia,
> qui n'est pas une référence médicale validée.

## Format

Schéma `Question` partagé, plus deux champs :

- `qid` : identifiant commun aux trois langues (`HEM01`). `id` ajoute la langue (`HEM01-fr`).
- `gold_passage` : `doc_id`, `section` et `quote`, une citation exacte du corpus. Elle est
  convertie en `gold_chunk_ids` au moment de l'évaluation (`src/eval/gold_passages.py`), donc les
  mêmes questions servent aux deux chunkings.

Une question non répondable n'a ni `gold_answer` ni `gold_passage`. Le corpus peut citer le
médicament, mais pas la dose demandée.

## Split

15 dev / 35 test, identique dans les trois langues. Par module, les 3 questions répondables dont
le SHA-256 du `qid` est le plus petit vont en dev, plus 3 non répondables tous modules confondus.

## Limite

Un seul passage est annoté par question. Si un autre passage contient aussi la réponse, il compte
comme une erreur : Hit@k et MRR sont donc des bornes basses.
