# 📚 Hybrid Book Recommender System (NCF + LLM)

This project implements a hybrid recommendation system that bridges the precision of **Deep Learning** with the semantic reasoning capabilities of **Large Language Models (LLMs)**. Originally developed within an Edutech context, the architecture is specifically designed to solve the *Cold Start* problem and provide highly personalized, natural-language explanations for its suggestions. 

The system was trained and validated utilizing a dense dataset comprising Amazon Books metadata and user reviews.

## ⚙️ System Architecture

The recommendation engine (`RecSysEngine`) operates on an intelligent routing logic depending on the user's state:

1. **Warm Start (NCF)**: If the user has an established history within the system, a pre-trained **Neural Collaborative Filtering (NCF)** model generates rapid recommendations based on historical interaction data (maximizing retrieval speed).
2. **Cold Start & Semantic Search (LLM Re-ranking)**: If the user is new to the system or provides a highly specific request (a *nuance*), a multi-stage pipeline is triggered:
    - **Retrieval & Diversification**: The `CandidateScorer` selects an initial pool of relevant books by prioritizing items based on metadata bonuses. This is immediately followed by a diversification phase to ensure variety.
    - **Re-ranking**: An LLM (**Llama 3.3 via Fireworks AI**) analyzes the filtered candidates, selects the definitive Top-K items, and generates a personalized, context-aware rationale for each recommendation.

## 🗂️ Project Structure

- `app/`: API interface logic (FastAPI, Pydantic schemas, and workflow orchestration).
- `src/`: Core system modules (NCF models, LLM Re-ranker, Candidate Scorer).
- `data/`: Contains the trained model weights (`.pth`) and reference metadata (`.csv`).

## 🚀 Installation

1. **Clone the repository** and navigate to the project folder:
```bash
git clone <repository_url>
cd backend_recsys
```

2. **Create a virtual environment** (Recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

3. **Install the dependecies**:
```bash
pip install -r requirements.txt
```

4. **Configure Environment Variables**: Create a `.env` file in the root directory and add your Fireworks API Key:
```plaintext
FIREWORKS_API_KEY=your_api_key_here
```

## 💻 Usage

Start the development server using **Uvicorn**:

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`. You can access the interactive Swagger documentation at `http://127.0.0.1:8000/docs`.

## 🔌 Main Endpoint

**POST `/recommend`**

Accepts a JSON payload containing:

- `user_id`: Unique user identifier (optional).
- `anchor_titles`: A list of reference titles the user already likes.
- `user_nuance`: A specific semantic request (e.g., "I'm looking for something with a darker atmosphere").
- `top_k`: The number of desired recommendations to return.
