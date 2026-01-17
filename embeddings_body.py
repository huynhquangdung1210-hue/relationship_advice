import pandas as pd
import re
from sentence_transformers import SentenceTransformer
import numpy as np
import re
import pandas as pd
import spacy
from sentence_transformers import SentenceTransformer
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ----------------------
# Load spaCy model for NER
# ----------------------
nlp = spacy.load("en_core_web_sm")
print("Loaded spaCy model")
# ----------------------
# Cleaning function
# ----------------------
def clean_text(txt):
    if not isinstance(txt, str):
        return ''
    # Remove deleted / removed posts (handled separately, but keep check)
    if txt in ['[deleted]', '[removed]']:
        return ''
    
    # Basic cleaning
    txt = re.sub(r'http\S+', '', txt)               # Remove URLs
    txt = re.sub(r'\n+', ' ', txt)                  # Replace newlines
    txt = re.sub(r'\s+', ' ', txt)                  # Reduce multiple spaces
    txt = re.sub(r'&amp;', '&', txt)                # Decode HTML entities
    txt = re.sub(r'&lt;', '<', txt)
    txt = re.sub(r'&gt;', '>', txt)
    txt = re.sub(r'[^\x00-\x7F]+', '', txt)        # Remove non-ASCII characters
    
    # Replace usernames (u/username) and subreddit mentions (r/subreddit)
    txt = re.sub(r'u\/\w+', '<USER>', txt)
    txt = re.sub(r'r\/\w+', '<SUBREDDIT>', txt)
    
    # Named Entity Recognition: Replace PERSON names (OPTIMIZED)
    # Process with spaCy (limit text length to prevent freezing)
    if len(txt) < 100000:  # Skip extremely long texts
        doc = nlp(txt[:50000])  # Limit to first 50k chars for performance
        
        # Collect all PERSON entities with their positions (reverse order to maintain indices)
        replacements = []
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                replacements.append((ent.start_char, ent.end_char, ent.text))
        
        # Apply replacements in reverse order to maintain string indices
        for start, end, _ in sorted(replacements, key=lambda x: x[0], reverse=True):
            txt = txt[:start] + "<NAME>" + txt[end:]
    
    # Replace simple personal IDs / generic IDs
    txt = re.sub(r'\b[a-zA-Z0-9_]{2,}\d+\b', "<ID>", txt)
    
    # Strip leading/trailing spaces
    txt = txt.strip()
    
    # Optional: lowercase everything
    txt = txt.lower()
    return txt

# ----------------------
# Example: filter and clean the DataFrame
# ----------------------
def preprocess_df(df):
    print("Start preprocessing")
    print(f"Initial rows: {len(df):,}")
    
    # Remove deleted/removed or NaN posts
    df = df[~df['text'].isin(['[deleted]', '[removed]'])]
    df = df[df['text'].notna()]
    print(f"After filtering deleted/NaN: {len(df):,}")
    
    # Apply cleaning function with progress tracking
    print("\nCleaning text and removing names...")
    total = len(df)
    batch_size = 1000
    cleaned_texts = []
    
    for i in range(0, total, batch_size):
        batch_end = min(i + batch_size, total)
        batch = df['text'].iloc[i:batch_end]
        
        # Process batch
        batch_cleaned = batch.apply(clean_text)
        cleaned_texts.extend(batch_cleaned.tolist())
        
        # Progress update every batch
        progress = batch_end / total * 100
        print(f"  Progress: {batch_end:,}/{total:,} posts ({progress:.1f}%)")
    
    df['clean_text'] = cleaned_texts
    
    # Remove very short posts (optional)
    before_length_filter = len(df)
    df = df[df['clean_text'].str.split().str.len() > 3]
    print(f"\nAfter removing short posts (<4 words): {len(df):,} (removed {before_length_filter - len(df):,})")
    print("Finish preprocessing\n")
    return df

# Load your CSV
print("=" * 60)
print("LOADING DATA")
print("=" * 60)
df = pd.read_csv("relationship_advice_submissions_parsed1.csv")

# Clean 'selftext'
print("=" * 60)
print("PREPROCESSING")
print("=" * 60)
df = preprocess_df(df)

# Load model
print("=" * 60)
print("GENERATING EMBEDDINGS")
print("=" * 60)
print(f"Loading sentence transformer model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print(f"✓ Model loaded\n")

# Get embeddings for cleaned text as numpy array
print(f"Encoding {len(df):,} posts to embeddings...")
embeddings = model.encode(df['clean_text'].tolist(), show_progress_bar=True)

# Save embeddings as list in new column converted to strings (because csv can't directly store arrays)
print(f"\n✓ Embeddings generated!\n")

print("=" * 60)
print("SAVING RESULTS")
print("=" * 60)
print("Converting embeddings to list format...")
df['embeddings'] = [emb.tolist() for emb in embeddings]

# Save to new CSV
print(f"Saving to 'relationship_advice_submissions_parsed2.csv'...")
df.to_csv("relationship_advice_submissions_parsed2.csv", index=False)
print(f"✓ Saved {len(df):,} posts with embeddings")
print("\n" + "=" * 60)
print("COMPLETE!")
print("=" * 60)