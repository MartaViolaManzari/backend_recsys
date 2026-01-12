import time
import sys
import os

# Aggiungo la cartella 'src' al path di sistema per poter importare i moduli core.
# questo permette di tenere separata la logica della API dalla logica algoritmica.
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from candidate_scorer_v2 import CandidateScorer
from llm_reranker_v2 import LLMReranker
from ncf_recommender import NCFRecommender

class RecSysEngine:
    def __init__(self):
        print("Inizializzazione RecSys Engine...")
        # carico tutti i moduli necessari all'avvio
        self.scorer = CandidateScorer()
        self.reranker = LLMReranker()
        self.ncf = NCFRecommender()

    def generate_recommendations(self, request_data):
        """
        Punto di ingresso unico per le raccomandazioni.
        Decide autonomamente se procedere con Warm Start (NCF) o Cold Start (LLM).
        """
        start_time = time.time()
        
        # --- LOGICA DI INSTRADAMENTO ---
        # se l'utente è noto e non ci sono richieste testuali specifiche (nuance),
        # diamo priorità al modello neurale (Warm Start).
        if self.ncf.is_user_known(request_data.user_id) and not request_data.user_nuance:
            print(f"User {request_data.user_id} riconosciuto. Esecuzione Warm Start (NCF)...")
            final_recs = self.ncf.recommend(
                user_id=request_data.user_id,
                top_k=request_data.top_k
            )
            model_info = "NCF (Neural Collaborative Filtering)"
        else:
            # --- COLD START ---
            # se l'utente è nuovo o ha inserito una 'nuance', usiamo la pipeline LLM.
            print("Esecuzione Cold Start (LLM)...")

            # 1. Candidate Generation (Retrieval)
            # recuperiamo un pool di 20 candidati per dare all'LLM abbastanza scelta.
            candidates = self.scorer.get_top_candidates(
                anchor_titles=request_data.anchor_titles,
                preferred_authors=request_data.preferred_authors,
                preferred_categories=request_data.preferred_categories,
                year_range=request_data.year_range,
                top_k=20
            )

            # 2. Reranking semantico (LLM)
            # l'LLM seleziona i migliori dal pool e genera le spiegazioni
            final_recs = self.reranker.rerank_candidates(
                candidates=candidates,
                anchor_titles=request_data.anchor_titles,
                user_nuance=request_data.user_nuance,
                preferred_authors=request_data.preferred_authors,
                preferred_categories=request_data.preferred_categories,
                preferred_years=request_data.year_range,
                top_k=request_data.top_k
            )
            model_info = f"Hybrid LLM Reranker ({self.reranker.model_id.split('/')[-1]})"

        return {
            "results": final_recs,
            "processing_time": time.time() - start_time,
            "model_used": model_info
        }