# r/relationship_advice: Featured Visuals

This repository analyzes 2009-2022 posts from r/relationship_advice. The README focuses on two flagship visuals and the concrete mechanics used to produce them.

## Featured Visuals

### 2022 Word Cloud

![2022 Word Cloud](2022_wordcloud.png)

**What it shows**: The most frequent tokens in 2022 posts, sized by frequency to surface dominant themes in that year.

**How it is generated (mechanics)**
- **Source data**: `relationship_advice_submissions_parsed1.csv` (raw text + timestamps).
- **Temporal slicing**: Parse `created` as datetime and extract `year`, then group by year and concatenate all `text` for each year.
- **WordCloud parameters** (from `graph.ipynb`):
  - `width=1200`, `height=600`
  - `max_words=100`, `relative_scaling=0.5`, `min_font_size=10`
  - `background_color=#F6F8FA`, `colormap=plasma`
- **Rendering**: `matplotlib` figure size `(12, 8)` at `DPI=150`, `imshow(..., interpolation='bilinear')`, axis hidden, year-labeled title.

### Subreddit Embedding Animation (Labeled, 500 sample, GMM)

![Subreddit Embedding Animation](subreddit_embedding_animation_labeled_500_guassianclustering.gif)

**What it shows**: Month-by-month movement of semantic clusters in a 2D embedding space. Each dot is a post sampled from that month, colored by cluster.

**How it is generated (mechanics)**
- **Embedding creation** (`embeddings_body.py`):
  - Clean text: URL stripping, whitespace normalization, HTML entity decoding, non-ASCII removal, lowercasing.
  - Anonymization: replace `u/` and `r/` mentions; spaCy NER replaces PERSON entities with `<NAME>`; generic IDs replaced with `<ID>`.
  - Sentence embeddings: `sentence-transformers/all-MiniLM-L6-v2` produces 384-d vectors.
  - Output: `relationship_advice_submissions_parsed2.csv` with `embeddings` column.
- **Monthly sampling** (`graph.ipynb`):
  - Read `relationship_advice_submissions_parsed2.csv` in chunks.
  - Filter out `[deleted]`/`[removed]` and keep `score > 5`.
  - Create `year_month` and sample up to `MAX_POSTS_PER_MONTH=500` with `random_state=42`.
- **Clustering (high-D)**:
  - Gaussian Mixture Model, `n_components=6`, `covariance_type='full'`, `random_state=42`.
- **Projection to 2D**:
  - UMAP with `n_neighbors=20`, `min_dist=0.1`, `metric='cosine'`, `random_state=42`.
- **Animation**:
  - Group by `year_month` to build frames.
  - Fixed axis limits from global min/max; consistent colors via `tab20`.
  - `matplotlib.animation.FuncAnimation` with `interval=600ms`, `DPI=150`, scatter size `s=10`.
  - Saved via Pillow writer to GIF.

## Where to Look in the Code

- `graph.ipynb`: word cloud generation, UMAP projection, GMM clustering, and GIF assembly.
- `embeddings_body.py`: text cleaning, anonymization, and embedding generation.

## Recreate the Two Visuals (high level)

1. Run `embeddings_body.py` to build `relationship_advice_submissions_parsed2.csv`.
2. Open `graph.ipynb` and run the word cloud and animation sections.

The exact parameters above match the assets in this repository.
