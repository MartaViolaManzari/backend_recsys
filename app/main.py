import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

# import dei nostri moduli
from app.schemas import RecommendationRequest, RecommendationResponse
from app.services.engine import RecSysEngine

# configurazione minima del logging per vedere cosa succede nel terminale
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestisce il ciclo di vita dell'applicazione.
    Carica il motore di raccomandazione all'avvio (modelli e dati)
    e libera le risorse allo spegnimento.
    """
    logger.info("Inizializzazione RecSys Engine in corso...")
    try:
        # attacchiamo l'engine allo stato dell'app per evitarne la ri-creazione
        app.state.recsys_engine = RecSysEngine()
        logger.info("RecSys Engine caricato con successo.")
    except Exception as e:
        logger.error(f"Errore critico durante l'avvio: {e}")
        raise e
    
    yield

    logger.info("Spegnimento dell'API: rilascio risorse in corso...")

# definizione dell'app FastAPI
app = FastAPI(
    title="Book RecSys API", 
    description="API ibrida NCF + LLM per raccomandazioni librarie personalizzate.",
    version="1.0", 
    lifespan=lifespan
)

# --- CONFIGURAZIONE CORS ---
# fondamentale per permettere al frontend di chiamare l'API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In produzione andrebbe limitato ai domini autorizzati
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    """Endpoint di controllo stato."""
    return {
        "status": "online", 
        "message": "Book Recommender API is active",
        "version": app.version
    }

@app.post("/recommend", response_model=RecommendationResponse)
def get_recommendations(payload: RecommendationRequest):
    """
    Endpoint principale: riceve le preferenze dell'utente e
    restituisce una lista di libri raccomandati con spiegazioni.
    """
    # recupero l'engine dallo stato dell'app
    engine: RecSysEngine = getattr(app.state, "recsys_engine", None)

    if not engine:
        raise HTTPException(status_code=500, detail="Il motore di raccomandazione non è pronto.")
    
    try:
        # generazione delle raccomandazioni tramite l'engine ibrido
        result = engine.generate_recommendations(payload)
        return result
    except Exception as e:
        logger.error(f"Errore durante la generazione dei consigli: {e}")
        raise HTTPException(status_code=500, detail="Errore interno durante l'elaborazione.")