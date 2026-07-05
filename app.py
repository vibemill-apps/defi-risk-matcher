import os
import json
import math
from collections import Counter
from flask import Flask, render_template, request, jsonify, session

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')

# ---------- TF-IDF implementation (helpers) ----------
def tokenize(text):
    """Simple tokenizer: lowercase, split on non-alphanumeric."""
    import re
    tokens = re.findall(r'\w+', text.lower())
    return tokens

def compute_tf(tokens):
    """Term frequency (raw count)."""
    return Counter(tokens)

def compute_idf(documents):
    """Inverse document frequency: log(N / df) + 1"""
    N = len(documents)
    idf = {}
    df = Counter()
    for doc in documents:
        seen = set(doc.keys())
        for term in seen:
            df[term] += 1
    for term, count in df.items():
        idf[term] = math.log(N / count) + 1
    return idf

def vectorize(tf, idf):
    """Convert TF to TF-IDF vector using precomputed IDF."""
    vec = {}
    for term, freq in tf.items():
        vec[term] = freq * idf.get(term, 0)
    return vec

def cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two sparse vectors."""
    dot = 0.0
    norm1 = 0.0
    norm2 = 0.0
    for term, val in vec1.items():
        norm1 += val * val
        if term in vec2:
            dot += val * vec2[term]
    for val in vec2.values():
        norm2 += val * val
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (math.sqrt(norm1) * math.sqrt(norm2))

# ---------- Load catalog ----------
CATALOG_PATH = os.path.join(os.path.dirname(__file__), 'static', 'catalog.json')
FEEDBACK_PATH = os.path.join(os.path.dirname(__file__), 'static', 'feedback.json')

def load_catalog():
    with open(CATALOG_PATH, 'r') as f:
        return json.load(f)

def load_feedback():
    if not os.path.exists(FEEDBACK_PATH):
        return {}
    with open(FEEDBACK_PATH, 'r') as f:
        return json.load(f)

def save_feedback(feedback):
    with open(FEEDBACK_PATH, 'w') as f:
        json.dump(feedback, f, indent=2)

def build_documents(catalog):
    """Create a text document for each strategy by concatenating its tags, name, and description."""
    docs = []
    for item in catalog:
        text = item['name'] + ' ' + ' '.join(item['tags']) + ' ' + item['description']
        docs.append(tokenize(text))
    return docs

# Precompute TF-IDF vectors for catalog (on startup)
catalog = load_catalog()
documents = build_documents(catalog)
idf = compute_idf(documents)
vectors = [vectorize(doc, idf) for doc in documents]

# ---------- Routes ----------
@app.route('/')
def index():
    # Get unique tags from catalog for the form
    all_tags = set()
    for item in catalog:
        all_tags.update(item['tags'])
    return render_template('index.html', tags=sorted(all_tags))

@app.route('/recommend', methods=['POST'])
def recommend():
    # Parse user input
    risk = request.form.get('risk', 'medium')
    selected_tags = request.form.getlist('tags')
    asset_types = request.form.getlist('asset_types')  # optional
    # Build user query text
    query_text = risk + ' ' + ' '.join(selected_tags) + ' ' + ' '.join(asset_types)
    query_tokens = tokenize(query_text)
    query_tf = compute_tf(query_tokens)
    query_vec = vectorize(query_tf, idf)

    # Load feedback to adjust scores
    feedback = load_feedback()

    # Compute similarity scores
    scored = []
    for i, item in enumerate(catalog):
        sim = cosine_similarity(query_vec, vectors[i])
        # Apply feedback boost (if any)
        item_id = str(item['id'])
        if item_id in feedback:
            boost = feedback[item_id]['boost']  # e.g., +0.2 for thumbs up, -0.2 for down
            sim += boost
        scored.append((sim, item))

    # Sort descending
    scored.sort(key=lambda x: x[0], reverse=True)
    # Take top 5
    top5 = [item for _, item in scored[:5]]

    return render_template('index.html', tags=sorted(set(t for item in catalog for t in item['tags'])), results=top5)

@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.get_json()
    item_id = str(data['item_id'])
    action = data['action']  # 'up' or 'down'
    feedback = load_feedback()
    if item_id not in feedback:
        feedback[item_id] = {'upvotes': 0, 'downvotes': 0, 'boost': 0.0}
    if action == 'up':
        feedback[item_id]['upvotes'] += 1
        feedback[item_id]['boost'] += 0.1
    elif action == 'down':
        feedback[item_id]['downvotes'] += 1
        feedback[item_id]['boost'] -= 0.1
    save_feedback(feedback)
    return jsonify(success=True)

if __name__ == '__main__':
    app.run(debug=True)
# nudge
# good enough
# idk
# good enough
