"""
Build vector embeddings for all assessments and save FAISS index
Usage:
    python scraper/build_embeddings.py local
    python scraper/build_embeddings.py gemini YOUR_API_KEY
    python scraper/build_embeddings.py openai YOUR_API_KEY
"""

import json
import os
import pickle
import sys
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
ASSESSMENTS_FILE = DATA_DIR / "assessments.json"
EMBEDDINGS_FILE = DATA_DIR / "embeddings.pkl"


def build_text(a):
    """Build rich text representation of an assessment"""
    parts = []
    parts.append(f"Assessment Name: {a.get('name', '')}")

    type_map = {
        'A': 'Ability and Aptitude — cognitive reasoning tests',
        'B': 'Biodata and Situational Judgement tests',
        'C': 'Competency-based assessments',
        'D': 'Development and 360-degree feedback',
        'E': 'Assessment Exercises and work samples',
        'K': 'Knowledge and Skills tests — technical expertise',
        'P': 'Personality and Behavior assessments — traits and work style',
        'S': 'Simulations and realistic job previews'
    }
    types = a.get('test_types', [])
    if types:
        parts.append("Test Types: " + ", ".join(type_map.get(t, t) for t in types))

    if a.get('duration'):
        parts.append(f"Duration: {a['duration']} minutes")

    desc = a.get('meta_description') or a.get('description', '')
    if desc:
        parts.append(f"Description: {desc[:600]}")

    full = a.get('full_description', '')
    if full and len(full) > len(desc):
        parts.append(f"Details: {full[:1000]}")

    skills = a.get('skills_mentioned', [])
    if skills:
        parts.append(f"Skills covered: {', '.join(skills)}")

    if a.get('remote_testing'):
        parts.append("Remote testing available online")

    if a.get('adaptive'):
        parts.append("Adaptive testing with IRT")

    return '\n'.join(parts)


def embed_local(texts):
    from sentence_transformers import SentenceTransformer
    print("Loading sentence-transformers model (first run downloads ~80MB)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    vecs = model.encode(texts, batch_size=32, show_progress_bar=True)
    return vecs.tolist()


def embed_gemini(texts, api_key):
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    embeddings = []
    batch = 10
    for i in range(0, len(texts), batch):
        chunk = texts[i:i+batch]
        print(f"  Gemini batch {i//batch+1}/{(len(texts)-1)//batch+1}...")
        try:
            result = genai.embed_content(
                model="models/text-embedding-004",
                content=chunk,
                task_type="retrieval_document"
            )
            embeddings.extend(result['embedding'])
        except Exception as e:
            print(f"  Error: {e} — using zeros")
            embeddings.extend([[0.0]*768]*len(chunk))
        import time; time.sleep(0.5)
    return embeddings


def embed_openai(texts, api_key):
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    embeddings = []
    batch = 50
    for i in range(0, len(texts), batch):
        chunk = texts[i:i+batch]
        print(f"  OpenAI batch {i//batch+1}...")
        resp = client.embeddings.create(model="text-embedding-3-small", input=chunk)
        embeddings.extend([e.embedding for e in resp.data])
        import time; time.sleep(0.2)
    return embeddings


def build_index(embeddings):
    vecs = np.array(embeddings, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vecs = vecs / norms

    try:
        import faiss
        dim = vecs.shape[1]
        index = faiss.IndexFlatIP(dim)
        faiss.normalize_L2(vecs)
        index.add(vecs)
        print(f"FAISS index built: {index.ntotal} vectors, dim={dim}")
        return index, 'faiss', vecs
    except ImportError:
        print("FAISS not found — using numpy fallback")
        return None, 'numpy', vecs


def main():
    provider = sys.argv[1] if len(sys.argv) > 1 else 'local'
    api_key = sys.argv[2] if len(sys.argv) > 2 else None

    print(f"\n{'='*55}")
    print(f"  Building Embeddings — provider: {provider}")
    print(f"{'='*55}\n")

    with open(ASSESSMENTS_FILE, encoding='utf-8') as f:
        assessments = json.load(f)
    print(f"Loaded {len(assessments)} assessments")

    texts = [build_text(a) for a in assessments]

    if provider == 'gemini' and api_key:
        embeddings = embed_gemini(texts, api_key)
    elif provider == 'openai' and api_key:
        embeddings = embed_openai(texts, api_key)
    else:
        embeddings = embed_local(texts)

    index, index_type, norm_vecs = build_index(embeddings)

    payload = {
        'assessments': assessments,
        'texts': texts,
        'embeddings': embeddings,
        'norm_vecs': norm_vecs,
        'index': index,
        'index_type': index_type,
        'provider': provider,
        'dim': len(embeddings[0]) if embeddings else 0
    }

    with open(EMBEDDINGS_FILE, 'wb') as f:
        pickle.dump(payload, f)

    print(f"\n✅ Saved embeddings to {EMBEDDINGS_FILE}")


if __name__ == '__main__':
    main()
