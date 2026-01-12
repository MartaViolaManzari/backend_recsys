import pandas as pd
import numpy as np
import os
import re

# --- CONFIGURAZIONE PERCORSI ---
BASE_FILE_NAME = 'book_rich_metadata.csv'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
METADATA_PATH = os.path.join(BASE_DIR, '..', 'data', 'processed', BASE_FILE_NAME)

class CandidateScorer:
    def __init__(self):
        print("Inizializzazione Candidate Scorer...")
        # carico il dataset processato con i metadati arricchiti
        self.df = pd.read_csv(METADATA_PATH)

        # normalizzazione popolarità (Min-Max Scaling)
        # portiamo i valori tra 0 e 1 per avere una base di punteggio equa per tutti i libri
        min_pop = self.df['popularity_score'].min()
        max_pop = self.df['popularity_score'].max()
        self.df['norm_popularity'] = (self.df['popularity_score'] - min_pop) / (max_pop - min_pop)

        print(f"Dataset pronto: {len(self.df)} libri caricati.")

    def get_top_candidates(self, anchor_titles, preferred_authors=None, preferred_categories=None, year_range=None, top_k=50):
        """
        Calcola un punteggio di pertinenza e restituisce i candidati migliori per il reranking LLM.
        Applica una logica di diversificazione per non mostrare sempre e solo i soliti bestseller.
        """ 
        if preferred_authors is None: preferred_authors = []
        if preferred_categories is None: preferred_categories = []

        # 1. Analisi degli "Anchor Books" (libri di partenza scelti dall'utente)
        anchor_ids_to_exclude = []
        derived_authors = []

        for title in anchor_titles:
            # ricerca flessibile del titolo per trovare il book_id e l'autore
            match = self.df[self.df['title'].str.contains(re.escape(title), case=False, na=False)]
            if not match.empty:
                row = match.iloc[0]
                anchor_ids_to_exclude.append(row['book_id'])
                if row['clean_author'] != 'Unknown':
                    derived_authors.append(row['clean_author'])
        
        # uniamo gli autori preferiti esplicitamente con quelli derivati dagli anchor books
        all_target_authors = list(set(preferred_authors + derived_authors))

        # 2. Inizializzazione punteggio finale
        # partiamo dalla popolarità normalizzata
        candidates = self.df.copy()
        candidates['final_score'] = candidates['norm_popularity'] * 1.0

        # 3. applicazione bonus (logica pesata)
        # bonus autore: se è tra i preferiti o l'autore dell'anchor book
        if all_target_authors:
            mask_author = candidates['clean_author'].isin(all_target_authors)
            candidates.loc[mask_author, 'final_score'] += 0.5

        # bonus categoria: forte segnale di pertinenza semantica
        if preferred_categories:
            mask_cat = candidates['simple_category'].isin(preferred_categories)
            candidates.loc[mask_cat, 'final_score'] += 0.3

        # bonus temporale: per soddisfare preferenze su epoche specifiche
        if year_range:
            min_year, max_year = year_range
            mask_year = (candidates['year'] >= min_year) & (candidates['year'] <= max_year)
            candidates.loc[mask_year, 'final_score'] += 0.2

        # 4. Esclusione libri già noti (evitiamo di consigliare ciò che l'utente ha già letto/scelto)
        if anchor_ids_to_exclude:
            candidates = candidates[candidates['book_id'].isin(anchor_ids_to_exclude) == False]

        # 5. DIVERSIFICAZIONE DEI RISULTATI
        # ordiniamo per punteggio
        candidates = candidates.sort_values('final_score', ascending=False)

        # prendiamo una quota di "safe picks" (i migliori in assoluto)
        num_safe = max(1, int(top_k * 0.4))
        safe_picks = candidates.head(num_safe)

        # il resto dei posti lo riempiamo con "diverse picks" campionati da un pool più ampio
        # questo evita che l'LLM veda sempre gli stessi 20 libri in ogni test
        needed_random = top_k - len(safe_picks)
        if needed_random > 0:
            pool_factor = 3 # ampiezza del pool di esplorazione
            pool_start = num_safe
            pool_end = pool_start + (needed_random * pool_factor)

            exploration_pool = candidates.iloc[pool_start : pool_end]
            sample_size = min(len(exploration_pool), needed_random)

            # campionamento casuale dal pool dei "buoni ma non ottimi"
            diverse_picks = exploration_pool.sample(n=sample_size).sort_values('final_score', ascending=False)
            final_pool = pd.concat([safe_picks, diverse_picks]).drop_duplicates(subset=['book_id'])
        else:
            final_pool = safe_picks

        # riempimento di emergenza se non arriviamo a top_k (raro, ma per sicurezza)
        if len(final_pool) < top_k:
            remaining = top_k - len(final_pool)
            current_ids = final_pool['book_id'].tolist()
            extras = candidates[~candidates['book_id'].isin(current_ids)].head(remaining)
            final_pool = pd.concat([final_pool, extras])

        # 6. formattazione output per il modulo LLM
        results = []
        for _, row in final_pool.iterrows():
            results.append({
                'book_id': row['book_id'],
                'title': row['title'],
                'author': row['clean_author'],
                'year': row['year'],
                'category': row['simple_category'],
                'description': row['description'],
                'score': row['final_score']
            })
        
        return results

# --- BLOCCO DI TEST ---
if __name__ == "__main__":
    scorer = CandidateScorer()
    # eseguo un test rapido
    test_recs = scorer.get_top_candidates(["The Hobbit"], preferred_categories=["Fiction"], top_k=5)
    print(f"Test completato. Trovati {len(test_recs)} candidati.")
    for r in test_recs:
        print(f"- {r['title']} (Score: {r['score']})")