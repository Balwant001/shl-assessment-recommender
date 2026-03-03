"""
SHL Assessment Catalog Scraper
Crawls the SHL product catalog and saves all Individual Test Solutions
"""

import requests
from bs4 import BeautifulSoup
import json
import time
import re
import os
from urllib.parse import urljoin

BASE_URL = "https://www.shl.com"
CATALOG_URL = "https://www.shl.com/solutions/products/product-catalog/"
DATA_DIR = os.path.join(os.path.dirname(__file__), "../data")
OUTPUT_FILE = os.path.join(DATA_DIR, "assessments.json")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def fetch(url, params=None):
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, params=params, timeout=30)
            r.raise_for_status()
            return r.text
        except Exception as e:
            print(f"  Retry {attempt+1}: {e}")
            time.sleep(2)
    return None


def parse_duration(text):
    if not text:
        return None
    m = re.search(r'(\d+)\s*(?:min|minute)', text, re.IGNORECASE)
    if m:
        v = int(m.group(1))
        if 1 <= v <= 300:
            return v
    return None


def extract_type_codes(text):
    found = re.findall(r'(?<!\w)([ABCDEKPS])(?!\w)', text)
    return list(dict.fromkeys(found))


def scrape_page(html):
    soup = BeautifulSoup(html, 'html.parser')
    items = []

    for a in soup.find_all('a', href=re.compile(r'/product-catalog/view/')):
        href = a.get('href', '')
        url = urljoin(BASE_URL, href)
        name = a.get_text(strip=True)
        if not name:
            continue

        row = a.find_parent('tr')
        if row:
            cells = [td.get_text(strip=True) for td in row.find_all(['td', 'th'])]
            row_text = ' '.join(cells)
            remote = any(c in ['Yes', 'yes'] or '●' in c for c in cells[1:4]) if len(cells) > 1 else False
            adaptive = any(c in ['Yes', 'yes'] or '●' in c for c in cells[2:5]) if len(cells) > 2 else False
            duration = None
            for cell in cells:
                d = parse_duration(cell)
                if d:
                    duration = d
                    break
        else:
            row_text = name
            remote = False
            adaptive = False
            duration = None

        items.append({
            'name': name,
            'url': url,
            'description': row_text[:500],
            'test_types': extract_type_codes(row_text),
            'duration': duration,
            'remote_testing': remote,
            'adaptive': adaptive,
        })

    return items


def enrich(assessment):
    """Fetch detail page for richer description and metadata"""
    html = fetch(assessment['url'])
    if not html:
        return assessment

    soup = BeautifulSoup(html, 'html.parser')
    text = soup.get_text(' ', strip=True)

    meta = soup.find('meta', attrs={'name': 'description'})
    if meta and meta.get('content'):
        assessment['meta_description'] = meta['content']

    assessment['full_description'] = text[:3000]

    if not assessment.get('duration'):
        assessment['duration'] = parse_duration(text)

    if not assessment.get('remote_testing'):
        assessment['remote_testing'] = 'remote testing' in text.lower()

    skills = ['verbal', 'numerical', 'inductive', 'deductive', 'personality',
               'java', 'python', 'sql', 'excel', 'leadership', 'sales',
               'customer', 'cognitive', 'reasoning', 'mechanical', 'attention',
               'javascript', 'agile', 'data', 'analytics', 'communication']
    assessment['skills_mentioned'] = [s for s in skills if s in text.lower()]

    return assessment


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    all_assessments = {}

    print("=" * 55)
    print("  SHL Assessment Catalog Scraper")
    print("=" * 55)

    start = 0
    consecutive_no_new = 0

    while True:
        params = {'start': start, 'type': 1}
        print(f"Fetching start={start}...")
        html = fetch(CATALOG_URL, params=params)

        if not html:
            print("  Failed to fetch. Stopping.")
            break

        items = scrape_page(html)
        new_count = 0
        for item in items:
            if item['url'] not in all_assessments:
                all_assessments[item['url']] = item
                new_count += 1

        print(f"  {len(items)} found, {new_count} new — total unique: {len(all_assessments)}")

        if new_count == 0:
            consecutive_no_new += 1
            if consecutive_no_new >= 2:
                print("No new items. Done.")
                break
        else:
            consecutive_no_new = 0

        start += 12
        time.sleep(0.5)

        if start > 5000:
            break

    print(f"\nEnriching {len(all_assessments)} assessments with detail pages...")
    enriched = {}
    for i, (url, a) in enumerate(all_assessments.items()):
        print(f"  [{i+1}/{len(all_assessments)}] {a['name'][:60]}")
        enriched[url] = enrich(a)
        time.sleep(0.3)

    assessments = list(enriched.values())

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(assessments, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Saved {len(assessments)} assessments to {OUTPUT_FILE}")
    if len(assessments) >= 377:
        print("✅ Meets 377+ requirement!")
    else:
        print(f"⚠️  Got {len(assessments)} — expected 377+")

    return assessments


if __name__ == '__main__':
    main()
