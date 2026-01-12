import json
import re
import random
from openai import OpenAI
from typing import List, Dict, Tuple
import os
from dotenv import load_dotenv

# Caricamento configurazioni da file .env
load_dotenv()

# recupero della chiave API e definizione del modello di default (Llama 3.3 via Fireworks)
FIREWORKS_API_KEY = os.getenv("FIREWORKS_API_KEY")
DEFAULT_MODEL_ID = "accounts/fireworks/models/llama-v3p3-70b-instruct"

class LLMReranker:
    def __init__(self, model_id=None):
        """
        Inizializza il client per le chiamate all'LLM.
        Permette di passare un model_id diverso per fare test comparativi (es: GPT vs Llama).
        """
        self.model_id = model_id if model_id else DEFAULT_MODEL_ID
        
        if not FIREWORKS_API_KEY:
            print("WARNING: FIREWORKS_API_KEY mancante nel file .env")
            
        # inizializzazione client OpenAI-compatible
        self.client = OpenAI(
            base_url="https://api.fireworks.ai/inference/v1",
            api_key=FIREWORKS_API_KEY
        )
    
    def _construct_user_narrative(self, anchors: List[str], authors: List[str], categories: List[str], years: Tuple[int, int]) -> str:
        """
        Converte i dati strutturati (liste e filtri) in un testo discorsivo.
        Questo aiuta l'LLM a capire meglio il contesto rispetto a un semplice JSON.
        """
        parts = [f"The user loves these specific books: {', '.join(anchors)}."]

        if authors:
            parts.append(f" They specifically enjoy authors like: {', '.join(authors)}.")

        if categories:
            parts.append(f" They are looking for books in these categories: {', '.join(categories)}.")

        if years:
            parts.append(f" They prefer books published between {years[0]} and {years[1]}.")

        return " ".join(parts)
    
    def rerank_candidates(self, candidates: List[Dict],
                          anchor_titles: List[str],
                          user_nuance: str = "",
                          preferred_authors: List[str] = None,
                          preferred_categories: List[str] = None,
                          preferred_years: Tuple[int, int] = None,
                          top_k=5, debug=False) -> List[Dict]:
        """
        Riceve i candidati dalla fase di scoring e il riordina usando l'LLM.
        """
        if not candidates: 
            return []

        # mischio i candidati per neutralizzare il position bias del modello
        candidates_shuffled = candidates.copy()
        random.shuffle(candidates_shuffled)
        
        # creazione del profilo utente "narrativo"
        user_profile_text = self._construct_user_narrative(
            anchor_titles, preferred_authors, preferred_categories, preferred_years
        )
        if user_nuance:
            user_profile_text += f"\nIMPORTANT - USER SPECIFIC REQUEST: '{user_nuance}'. Pay attention to this constraint!"

        # riduco i dati dei candidati per risparmiare token e focus del modello
        candidates_min = []
        for c in candidates_shuffled:
            candidates_min.append({
                "id": c['book_id'],
                "title": c['title'],
                "author": c['author'],
                "cat": c.get('category', 'Unknown'),
                "desc": (c['description'][:300] + "...") if isinstance(c['description'], str) else "N/A"
            })

        # configurazione del sistema di prompting
        system_prompt = f"""
        You are an expert, enthusiastic Librarian AI talking directly to a reader.

        ### GOAL
        Analyze the USER PROFILE and select the TOP {top_k} book from the CANDIDATES list.

        ### CRITERIA
        1. **Revelance**: Prioritize books that match the "Vibe" and Style.
        2. **Diversity**: Don't just pick 3 books by the same author unless requested.
        
        ### STYLE GUIDELINES
        * **NO SUMMARIES**: Don't explain what the book is. Explain WHY it fits.
        * **CONNECT THE DOTS**: Use phrases like "Since you loved X...", "This shares the same atmosphere as..."
        * **TONE**: Warm, personal ("You", "Your").

        ### ONE-SHOT EXAMPLE (Learn from this!)

        **User Profile:** "Loves *The Hunger Games*. Looking for survival stories but more psychological."
        **Candidates:** *Battle Royale* (Koushun Takami)

        **GOOD REASONING (output this):**
        "If you loved the high-stakes survival of the Hunger Games, you have to read the original inspiration for the genre! It takes the arena concept but makes it grittier and psychologically darker."

        **BAD REASONING (avoid this):**
        "Battle Royale is a book about students fighting to death. It is similar to Hunger Games."

        ### OUTPUT FORMAT
        RETURN ONLY a JSON object (No markdown, no intro text):
        {{
            "recommendations": [
            {{"id": 123, "reason": "Persuasive, connection-based reason."}},
            {{"id": 456, "reason": "Reason why this is the #2 match..."}},
            ...
            ]
        }}

        ### INPUT DATA
        """

        user_message = f"""
        USER PROFILE: {user_profile_text}

        CANDIDATES (Random order):
        {candidates_min}
        """

        try:
            # Chiamata al modello con enforcing del formato JSON
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=0.1,    # bassa temperatura per maggiore determinismo
                max_tokens=800,
                response_format={"type": "json_object"}
            )

            content = response.choices[0].message.content

            # parsing robusto: cerco di caricare il JSON, con fallback regex se sporco
            try:
                parsed_data = json.loads(content)
            except json.JSONDecodeError:
                match = re.search(r'\{.*\}', content, re.DOTALL)
                parsed_data = json.loads(match.group()) if match else None
                
            if not parsed_data:
                raise ValueError("LLM response format invalid")
            
            # recupero la lista di raccomandazioni (gestendo chiavi diverse se il modello sbaglia)
            selected_items = parsed_data.get("recommendations", [])
            if not selected_items and isinstance(parsed_data, dict):
                # fallback: se il modello ha usato una chiave diversa, cerco la prima lista disponibile
                for v in parsed_data.values():
                    if isinstance(v, list):
                        selected_items = v
                        break

            # ricostruisco l'oggetto finale unendo i dati originali con le motivazioni dell'LLM
            final_recommendations = []
            for item in selected_items:
                llm_id = str(item.get('id')).strip()
                original = next((c for c in candidates if str(c['book_id']).strip() == llm_id), None)
                
                if original:
                    final_recommendations.append({
                        **original,
                        'llm_reason': item.get('reason', 'Best match found.')
                    })

            # se per qualche motivo il mapping fallisce, uso i primi candidati come fallback
            if not final_recommendations:
                return self._fallback(candidates, top_k)
            
            return final_recommendations[:top_k]
        
        except Exception as e:
            print(f"Errore durante il reranking LLM: {e}")
            return self._fallback(candidates, top_k)
        
    def _fallback(self, candidates: List[Dict], top_k: int) -> List[Dict]:
        """Gestisce i casi di errore API o parsing fallito."""
        result = []
        for c in candidates[:top_k]:
            c_copy = c.copy()
            c_copy['llm_reason'] = "Selected based on high popularity and category match (AI Fallback)."
            result.append(c_copy)
        return result