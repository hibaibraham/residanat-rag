# Contrat d'API (R20)

Backend FastAPI de l'assistant. Responsable : Rihem. Utilisé par le frontend (H20).

```bash
uvicorn app.backend.main:app --port 8000
```

- Base locale : `http://localhost:8000`. Documentation interactive : `/docs`.
- CORS ouvert pour `localhost` et `127.0.0.1`, quel que soit le port.
- Le backend sert l'interface web (`app/frontend/`) sur `/`.
- Une question en anglais ou en arabe est traduite en français par le modèle local avant la recherche.

## `POST /ask` : question libre

```json
{"question": "Quel est le traitement de la crise d'asthme ?", "lang": "fr"}
```

| Champ | Type | Règle |
|---|---|---|
| `question` | texte | obligatoire, 1 à 4000 caractères |
| `lang` | `fr`, `en`, `ar`, `darija` | langue de la réponse, `fr` par défaut |

## `POST /mcq` : QCM

Mêmes champs, plus `options` : 2 à 5 propositions, clés `A` à `E`.

```json
{"question": "Énoncé", "options": {"A": "Salbutamol", "B": "Aspirine"}, "lang": "fr"}
```

## Réponse (identique pour les deux routes)

```json
{
  "answer": "Le salbutamol inhalé [wiki:Asthme#2].",
  "selected_options": [],
  "refused": false,
  "refusal_reason": null,
  "citations": ["wiki:Asthme#2"],
  "sources": [
    {
      "id": "wiki:Asthme#2", "title": "Asthme", "section": "Traitement", "page": null,
      "url": "https://fr.wikipedia.org/wiki/Asthme", "source": "wikipedia_fr",
      "version": "rev123", "text": "...", "rank": 1, "score": 0.93, "cited": true
    }
  ],
  "model": "ollama:llama3.1:8b",
  "latency_s": 8.4,
  "disclaimer": "Prototype de recherche pour la révision. Ne constitue pas un avis médical."
}
```

À savoir pour l'interface :

- Les citations apparaissent dans `answer` sous la forme `[id]`. L'`id` correspond à `sources[].id`.
- `sources` contient tous les passages fournis au modèle. `cited` indique ceux qu'il a cités.
- `score` dépend du retriever : il sert à classer, ce n'est pas une probabilité.
- `selected_options` reste vide pour `/ask`.
- `disclaimer` doit toujours être affiché.
- Un refus est une réponse normale (HTTP 200) avec `refused: true` et un message dans la langue demandée.

| `refusal_reason` | Signification |
|---|---|
| `no_context` | aucun passage trouvé |
| `low_score` | meilleur score sous le seuil |
| `model_refused` | le modèle juge le contexte insuffisant |
| `no_valid_citation` | réponse sans citation valide, donc écartée |
| `unparsable` | sortie QCM illisible |

## Erreurs et état

| Code | Cas |
|---|---|
| 422 | entrée invalide (question vide, langue inconnue, moins de 2 options) |
| 503 | modèle de langue indisponible (Ollama arrêté) |

`GET /health` renvoie `{"status": "ok", "model": "llama3.1:8b"}` une fois les modèles chargés.
