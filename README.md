# Hybrid Book Recommender System (NCF + LLM)
Questo progetto implementa un sistema di raccomandazione ibrido che combina la precisione del **Deep Learning** con la capacità di ragionamento semantico dei **Large Language Models (LLM)**. Il sistema è progettato per risolvere il problema del *Cold Start* e fornire spiegazioni personalizzate in linguaggio naturale.

## Architettura del Sistema
Il motore di raccomandazione (```RecSysEngine```) opera seguendo una logica di routing intelligente:

1. **Warm Start (NCF)**: Se l'utente è noto al sistema, viene utilizzato un modello **Neural Collaborative Filtering (NCF)** pre-addestrato per generare raccomandazioni basate sulla cronologia storica (massima velocità).
2. **Cold Start & Semantic Search (LLM Reranking)**: Se l'utente è nuovo o esprime una richiesta specifica (*nuance*), il sistema attiva una pipeline in due fasi:

    - **Retrieval**: Il ```CandidateScorer``` seleziona i 20 libri più pertinenti tramite scoring pesato (popolarità + filtri).
    - **Ranking**: L'LLM (**Llama 3.3 via Fireworks AI**) analizza i candidati, seleziona i Top-K e genera una motivazione personalizzata per ogni consiglio.

## Struttura del Progetto
- ```app/```: Logica dell'interfaccia API (FastAPI, Schemi Pydantic e Orchestrazione).
- ```src/```: Moduli core del sistema (NCF, LLM Reranker, Candidate Scorer).
- ```data/```: Contiene il modello addestrato (```.pth```) e i metadati dei libri (```.csv```).

## Installazione
1. **Clona la repository** ed entra nella cartella:
```Bash
cd backend_recsys
```

2. **Crea un ambiente virtuale** (consigliato):
```Bash
python -m venv venv
source venv/bin/activate  # Su Windows: venv\Scripts\activate
```

3. **Installa le dipendenze**:
```Bash
pip install -r requirements.txt
```

4. **Configura le variabili d'ambiente**: Crea un file ```.env``` nella root del progetto e inserisci la tua API Key:
```Plaintex
FIREWORKS_API_KEY=tua_chiave_qui
```

## Utilizzo
Avvia il server di sviluppo tramite **Uvicorn**:
```Bash
uvicorn app.main:app --reload
```
L'API sarà disponibile all'indirizzo ```http://127.0.0.1:8000```. Puoi consultare la documentazione interattiva (Swagger) su ```http://127.0.0.1:8000/docs```.

## Endpoint Principale
**POST** ```/recommend``` Accetta un JSON con:
- ```user_id```: ID utente (opzionale).
- ```anchor_titles```: Lista di titoli di riferimento.
- ```user_nuance```: Richiesta specifica (es. "vorrei qualcosa di più cupo").
- ```top_k```: Numero di risultati desiderati.