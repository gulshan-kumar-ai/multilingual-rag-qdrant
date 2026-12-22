# Evaluation report: embedder `hashing`, generator `extractive`

Date: 2026-12-22 · Questions: 24 · Corpus: `data/corpus` (synthetic handbook, EN + IT)

## Retrieval (document level)

| Mode | Subset | n | hit@1 | hit@3 | MRR@5 |
|---|---|---|---|---|---|
| dense | all | 24 | 0.792 | 0.833 | 0.826 |
| dense | same_language | 19 | 0.947 | 1.0 | 0.965 |
| dense | cross_lingual | 5 | 0.2 | 0.2 | 0.3 |
| sparse | all | 24 | 0.792 | 0.792 | 0.802 |
| sparse | same_language | 19 | 1.0 | 1.0 | 1.0 |
| sparse | cross_lingual | 5 | 0.0 | 0.0 | 0.05 |
| hybrid | all | 24 | 0.833 | 0.833 | 0.854 |
| hybrid | same_language | 19 | 1.0 | 1.0 | 1.0 |
| hybrid | cross_lingual | 5 | 0.2 | 0.2 | 0.3 |

## Answers (hybrid retrieval)

Answer contains the expected fact: **79.2%**

| Stage | p50 ms | p95 ms |
|---|---|---|
| embed | 0.08 | 0.12 |
| retrieve | 0.6 | 0.7 |
| generate | 0.11 | 0.14 |
| total | 0.81 | 0.89 |

### Failed answers

- `q01` How many days in advance do I need to submit a travel request? → All business travel must be approved in advance by the employee's line manager through the travel request form. [1]
- `q21` Per quanti giorni all'anno posso lavorare da un altro paese UE? → Ogni dipendente a tempo pieno matura 26 giorni di ferie all'anno, oltre a 32 ore di permessi retribuiti (ROL). [2]
- `q22` Entro quando va completata la formazione sulla sicurezza informatica? → Nella prima settimana sono obbligatori il corso sulla sicurezza sul lavoro (4 ore) e il corso sulla protezione dei dati personali (GDPR, 2 ore). [3]
- `q23` How many paid leave days do I get for my wedding? → Employees in eligible roles may work remotely up to three days per week. [1]
- `q24` What is the value of the daily meal voucher? → The daily meal allowance is 45 euros in Italy and 60 euros abroad. [2]
