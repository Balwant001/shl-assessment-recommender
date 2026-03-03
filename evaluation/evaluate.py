"""
Evaluation Script
- Computes Mean Recall@10 on train set
- Generates predictions CSV for test set
"""

import pandas as pd
import sys
import os
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))
from api.recommender import SHLRecommender


def normalize(url: str) -> str:
    url = url.strip().rstrip('/')
    url = url.replace('/solutions/products/product-catalog/', '/products/product-catalog/')
    url = url.replace('https://www.shl.com', '').replace('http://www.shl.com', '')
    return url.lower()


def recall_at_k(predicted, relevant, k=10):
    if not relevant:
        return 0.0
    hits = len(set(predicted[:k]) & set(relevant))
    return hits / len(relevant)


def run_evaluation(rec, train_df, k=10):
    groups = defaultdict(list)
    for _, row in train_df.iterrows():
        groups[row['Query']].append(row['Assessment_url'])

    recalls = []
    for query, rel_urls in groups.items():
        print(f"\nQuery: {query[:80]}...")
        results = rec.recommend(query, top_k=k)
        pred = [normalize(r['url']) for r in results]
        rel = [normalize(u) for u in rel_urls]
        r = recall_at_k(pred, rel, k)
        recalls.append(r)
        print(f"  Recall@{k}: {r:.3f}  ({len(set(pred)&set(rel))}/{len(rel)} hits)")

    mean = sum(recalls) / len(recalls) if recalls else 0
    print(f"\n{'='*50}")
    print(f"Mean Recall@{k}: {mean:.4f}")
    return mean


def generate_predictions(rec, test_df, out_path, k=10):
    rows = []
    for i, row in test_df.iterrows():
        query = row['Query']
        print(f"\nTest {i+1}: {query[:80]}...")
        results = rec.recommend(query, top_k=k)
        for r in results:
            rows.append({'query': query, 'Assessment_url': r['url']})

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"\n✅ Predictions saved to {out_path}")
    return df


def main():
    DATA_DIR = Path(__file__).parent.parent / "data"
    dataset = DATA_DIR / "dataset.xlsx"

    if not dataset.exists():
        print(f"Dataset not found at {dataset}")
        print("Please copy Gen_AI_Dataset.xlsx to data/dataset.xlsx")
        return

    print("Loading recommender...")
    rec = SHLRecommender()

    xl = pd.ExcelFile(dataset)
    train = xl.parse('Train-Set')
    test = xl.parse('Test-Set')

    print(f"Train: {train['Query'].nunique()} queries | Test: {len(test)} queries")

    print("\n" + "="*50)
    print("TRAIN SET EVALUATION")
    run_evaluation(rec, train)

    print("\n" + "="*50)
    print("GENERATING TEST PREDICTIONS")
    generate_predictions(rec, test, DATA_DIR / "test_predictions.csv")


if __name__ == '__main__':
    main()
