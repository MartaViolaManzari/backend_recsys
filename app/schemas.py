from pydantic import BaseModel, Field
from typing import List, Optional, Tuple

# Modello per la richiesta che arriva dal Frontend
class RecommendationRequest(BaseModel):
    anchor_titles: List[str] = Field(default=[], description="Titoli di libri scelti come base per la raccomandazione")
    user_id: Optional[int] = Field(None, description="ID utente per il recupero della cronologia (Warm Start)")
    user_nuance: Optional[str] = Field("", description="Richiesta specifica dell'utente in linguaggio naturale")
    preferred_categories: Optional[List[str]] = Field(default=[], description="Generi letterari preferiti")
    preferred_authors: Optional[List[str]] = Field(default=[], description="Autori preferiti")
    year_range: Optional[Tuple[int, int]] = Field(None, description="Intervallo di anni di pubblicazione (min, max)")
    top_k: int = Field(5, description="Numero di raccomandazioni desiderate")

# Modello per il singolo libro raccomandato
class BookRecommendation(BaseModel):
    book_id: int
    title: str
    author: str
    year: int
    category: str
    description: str
    score: float
    # usiamo 'llm_reason' per coerenza con l'output dell'engine ibrido
    llm_reason: Optional[str] = Field(None, description="Spiegazione personalizzata generata dall'AI")

# modello per la risposta finale dell'API
class RecommendationResponse(BaseModel):
    results: List[BookRecommendation]
    processing_time: float = Field(..., description="Tempo di elaborazione in secondi")
    model_used: str = Field(..., description="Indica se è stata usata la NCF o l'LLM Reranker")