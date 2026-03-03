""" # 🚀 SHL Assessment Recommendation System

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![FAISS](https://img.shields.io/badge/FAISS-VectorSearch-orange)
![LLM](https://img.shields.io/badge/Gemini-LLM-purple)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

An AI-powered semantic recommendation engine that helps hiring managers identify the most relevant SHL assessments based on job descriptions, queries, or job URLs.

---

## 📌 Overview

Traditional keyword-based search fails to capture role intent.  
This system uses a **Retrieval-Augmented Generation (RAG)** pipeline combining:

-  Dense vector similarity search (FAISS)
-  LLM-based query expansion & reranking
-  Constraint-aware filtering (duration, remote, etc.)

The result: **Accurate, balanced, top-10 assessment recommendations.**

---

## 🏗 Architecture


Query / JD Text / URL
↓
Constraint Parser
↓
LLM Query Expansion (Gemini)
↓
FAISS Vector Search (Top-50)
↓
Constraint Filtering
↓
LLM Reranking (Type Balancing)
↓
Top 5–10 Recommendations (JSON)


---

## ⚡ Quick Start

### 1️⃣ Install Dependencies
```bash
pip install -r requirements.txt
2️⃣ Add API Key

Create .env file:

GEMINI_API_KEY=your_key_here

Get free key: https://ai.google.dev

3️⃣ Add Dataset
Gen_AI_Dataset.xlsx → data/dataset.xlsx
4️⃣ Scrape SHL Catalog
python scraper/scrape_catalog.py
5️⃣ Build Embeddings

Local:

python scraper/build_embeddings.py local

Gemini:

python scraper/build_embeddings.py gemini YOUR_KEY
6️⃣ Run Server
python run_server.py

Open:

http://localhost:8000
📡 API Endpoints
Endpoint	Method	Description
/health	GET	Service health check
/recommend	POST	Get recommendations
/docs	GET	Swagger UI
Example Request
{
  "query": "Java backend developer",
  "top_k": 10
}
📊 Evaluation

Run:

python evaluation/evaluate.py

Generates:

data/test_predictions.csv

Metric used: Mean Recall@10

📂 Project Structure
shl_recommender/
├── api/
├── scraper/
├── evaluation/
├── frontend/
├── data/
├── run_server.py
├── requirements.txt
└── .env.example
"""