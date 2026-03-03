"""
SHL Assessment Recommendation Engine
RAG pipeline: query expansion → vector search → constraint filter → LLM rerank
"""

import os
import re
import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional

DATA_DIR = Path(__file__).parent.parent / "data"
EMBEDDINGS_FILE = DATA_DIR / "embeddings.pkl"

_instance = None


class SHLRecommender:

    def __init__(self):
        self.assessments = []
        self.embeddings = []
        self.norm_vecs = None
        self.index = None
        self.index_type = 'numpy'
        self.provider = 'local'
        self.embed_model = None
        self.llm = None
        self.llm_type = None

        self._load()
        self._init_embedder()
        self._init_llm()

    # ── Load ─────────────────────────────────────────────────────

    def _load(self):
        if not EMBEDDINGS_FILE.exists():
            raise FileNotFoundError(
                "Embeddings not found. Run:\n"
                "  python scraper/scrape_catalog.py\n"
                "  python scraper/build_embeddings.py local"
            )
        print("Loading embeddings...")
        with open(EMBEDDINGS_FILE, 'rb') as f:
            d = pickle.load(f)
        self.assessments = d['assessments']
        self.embeddings = d['embeddings']
        self.norm_vecs = d['norm_vecs']
        self.index = d['index']
        self.index_type = d['index_type']
        self.provider = d['provider']
        print(f"Loaded {len(self.assessments)} assessments ({self.provider} embeddings)")

    # ── Embedder ─────────────────────────────────────────────────

    def _init_embedder(self):
        if self.provider == 'local':
            try:
                from sentence_transformers import SentenceTransformer
                self.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
            except Exception as e:
                print(f"Embedder init failed: {e}")
        elif self.provider == 'gemini':
            try:
                import google.generativeai as genai
                genai.configure(api_key=os.getenv('GEMINI_API_KEY', ''))
                self.embed_model = genai
            except Exception as e:
                print(f"Gemini embedder failed: {e}")

    def _embed_query(self, text: str) -> np.ndarray:
        if self.provider == 'local' and self.embed_model:
            vec = self.embed_model.encode([text])[0].astype(np.float32)
        elif self.provider == 'gemini' and self.embed_model:
            result = self.embed_model.embed_content(
                model="models/text-embedding-004",
                content=text,
                task_type="retrieval_query"
            )
            vec = np.array(result['embedding'], dtype=np.float32)
        else:
            raise ValueError("No embedding model available")

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    # ── LLM ──────────────────────────────────────────────────────

    def _init_llm(self):
        key = os.getenv('GEMINI_API_KEY', '')
        if key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=key)
                self.llm = genai.GenerativeModel('gemini-2.0-flash')
                self.llm_type = 'gemini'
                print("LLM: Gemini ready")
                return
            except Exception as e:
                print(f"Gemini LLM failed: {e}")

        key = os.getenv('OPENAI_API_KEY', '')
        if key:
            try:
                from openai import OpenAI
                self.llm = OpenAI(api_key=key)
                self.llm_type = 'openai'
                print("LLM: OpenAI ready")
                return
            except Exception as e:
                print(f"OpenAI LLM failed: {e}")

        print("No LLM configured — using vector-only retrieval")

    def _ask_llm(self, prompt: str, max_tokens: int = 400) -> str:
        if not self.llm:
            return ""
        try:
            if self.llm_type == 'gemini':
                return self.llm.generate_content(prompt).text.strip()
            elif self.llm_type == 'openai':
                r = self.llm.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=0.2
                )
                return r.choices[0].message.content.strip()
        except Exception as e:
            print(f"LLM call failed: {e}")
        return ""

    # ── Pipeline steps ───────────────────────────────────────────

    def _parse_constraints(self, query: str) -> Dict:
        q = query.lower()
        c = {'max_duration': None, 'min_duration': None}

        for pat in [
            r'(?:max|maximum|within|under|less than|no more than|at most|completed in)\s*(?:of\s*)?(\d+)\s*min',
            r'(\d+)\s*min(?:ute)?s?\s*(?:max|maximum|limit|or less|cap)',
        ]:
            m = re.search(pat, q)
            if m:
                c['max_duration'] = int(m.group(1))
                break

        for pat in [
            r'(?:min|minimum|at least|longer than|more than)\s*(?:of\s*)?(\d+)\s*min',
            r'(\d+)\s*min(?:ute)?s?\s*(?:long|minimum|at least)',
        ]:
            m = re.search(pat, q)
            if m:
                c['min_duration'] = int(m.group(1))
                break

        return c

    def _expand_query(self, query: str) -> str:
        if not self.llm:
            return query

        prompt = f"""You are an expert HR assessment consultant at SHL.
Given a hiring query, write an expanded description (4-6 sentences) that includes:
1. The role being hired for and seniority level
2. Technical skills required (programming languages, tools, domain knowledge)
3. Behavioral and soft skills needed (leadership, communication, teamwork, etc.)
4. Relevant SHL assessment types: Ability/Aptitude (A), Knowledge/Skills (K), Personality/Behavior (P), Competencies (C), Simulations (S)
5. Any time or format constraints mentioned

Query: {query}

Expanded description (plain text, no bullet points):"""

        expanded = self._ask_llm(prompt, max_tokens=300)
        if expanded and len(expanded) > 50:
            print(f"  Query expanded: {expanded[:120]}...")
            return expanded
        return query

    def _vector_search(self, query_vec: np.ndarray, top_k: int = 40) -> List[int]:
        if self.index_type == 'faiss':
            import faiss
            q = query_vec.reshape(1, -1).copy()
            faiss.normalize_L2(q)
            _, idxs = self.index.search(q, top_k)
            return idxs[0].tolist()
        else:
            scores = self.norm_vecs @ query_vec
            return np.argsort(-scores)[:top_k].tolist()

    def _filter(self, candidates: List[Dict], constraints: Dict) -> List[Dict]:
        filtered = []
        for a in candidates:
            d = a.get('duration')
            if constraints['max_duration'] and d and d > constraints['max_duration']:
                continue
            if constraints['min_duration'] and d and d < constraints['min_duration']:
                continue
            filtered.append(a)
        return filtered if len(filtered) >= 5 else candidates

    def _rerank(self, query: str, candidates: List[Dict], top_n: int) -> List[Dict]:
        if not self.llm or len(candidates) <= top_n:
            return candidates[:top_n]

        lines = []
        for i, c in enumerate(candidates[:30]):
            types = ','.join(c.get('test_types', [])) or '?'
            dur = c.get('duration') or '?'
            lines.append(f"{i+1}. {c['name']} | Types:{types} | Duration:{dur}min")

        prompt = f"""You are an SHL assessment expert. Select the best {top_n} assessments for this query.

Rules:
- Return ONLY {top_n} comma-separated numbers like: 3,1,7,2,9,4,8,5,6,10
- If query needs both technical AND soft skills, balance K-type and P-type results
- Respect duration constraints strictly
- Rank by relevance to the specific role

Query: {query}

Candidates:
{chr(10).join(lines)}

Best {top_n} (numbers only, comma-separated):"""

        resp = self._ask_llm(prompt, max_tokens=80)
        numbers = re.findall(r'\d+', resp)

        seen = set()
        selected = []
        for n in numbers:
            idx = int(n) - 1
            if 0 <= idx < len(candidates[:30]) and idx not in seen:
                seen.add(idx)
                selected.append(candidates[idx])

        if len(selected) >= 5:
            remaining = [c for i, c in enumerate(candidates) if i not in seen]
            selected.extend(remaining[:max(0, top_n - len(selected))])
            return selected[:top_n]

        return candidates[:top_n]

    # ── Main recommend ────────────────────────────────────────────

    def recommend(self, query: str, top_k: int = 10) -> List[Dict]:
        top_k = max(1, min(10, top_k))
        print(f"\nQuery: {query[:100]}...")

        constraints = self._parse_constraints(query)
        print(f"Constraints: {constraints}")

        expanded = self._expand_query(query)
        query_vec = self._embed_query(expanded)

        idxs = self._vector_search(query_vec, top_k=50)
        candidates = [self.assessments[i] for i in idxs if i < len(self.assessments)]

        filtered = self._filter(candidates, constraints)
        final = self._rerank(query, filtered, top_n=top_k)

        results = []
        for a in final[:top_k]:
            results.append({
                'name': a.get('name', ''),
                'url': a.get('url', ''),
                'remote_testing': a.get('remote_testing', False),
                'adaptive_support': a.get('adaptive', False),
                'duration': a.get('duration'),
                'test_types': a.get('test_types', []),
                'description': (a.get('meta_description') or a.get('description', ''))[:250]
            })

        print(f"Returning {len(results)} recommendations")
        return results


def get_recommender() -> SHLRecommender:
    global _instance
    if _instance is None:
        _instance = SHLRecommender()
    return _instance
