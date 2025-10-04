import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from langdetect import detect, LangDetectException # For language detection
from tqdm.auto import tqdm # Progress bar

# --- Configuration ---
INPUT_CSV_PATH = 'questionsv4.csv' # Your original file with 'questions', 'answers' columns
OUTPUT_CSV_PATH = 'processed_data_v2.csv' # Output file for the cleaned data

# Preprocessing Options
REMOVE_STOPWORDS = True  # Set to False to keep stop words
LEMMATIZE = True       # Set to False to skip lemmatization

## --- NLTK Setup ---
try:
    nltk.data.find('corpora/wordnet')
except LookupError: # Corrected exception type
    nltk.download('wordnet')
try:
    nltk.data.find('corpora/stopwords')
except LookupError: # Corrected exception type
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError: # Corrected exception type
    nltk.download('punkt')

stop_words = set(stopwords.words('english')) if REMOVE_STOPWORDS else set()
lemmatizer = WordNetLemmatizer() if LEMMATIZE else None

# --- Preprocessing Functions ---

def standardize_units(text):
    """Standardizes common units and dosages found in the text."""
    # Convert ml/litre, ml/liter etc. to mlperl
    text = re.sub(r'(\d+(\.\d+)?)\s*(ml|milli litre|milli liter)\s*/\s*(l|lit|litre|liter)\b', r'\1mlperl ', text, flags=re.IGNORECASE)
    # Convert tsf/liter etc. to tsfperl
    text = re.sub(r'(\d+(\.\d+)?)\s*(tsf|teaspoonful)\s*/\s*(l|lit|litre|liter)\b', r'\1tsfperl ', text, flags=re.IGNORECASE)
     # Convert g/kg, gm/kg etc. to gperkg
    text = re.sub(r'(\d+(\.\d+)?)\s*(g|gm|gram)\s*/\s*(kg|kilogram)\b', r'\1gperkg ', text, flags=re.IGNORECASE)
    # Convert kg/hac/yr etc. to kgperhacyr
    text = re.sub(r'(\d+(\.\d+)?)\s*(kg|kilogram)\s*/\s*(hac|hectare)\s*/\s*(yr|year)\b', r'\1kgperhacyr ', text, flags=re.IGNORECASE)
    # Standardize percentages: 5 % -> 5percent
    text = re.sub(r'(\d+(\.\d+)?)\s*(%|percent)\b', r'\1percent ', text, flags=re.IGNORECASE)
    # Standardize common weight/volume units: 10 gm -> 10g, 2.5 kg -> 2.5kg, 10 ltr -> 10l
    text = re.sub(r'(\d+(\.\d+)?)\s*(gm|gram)\b', r'\1g ', text, flags=re.IGNORECASE)
    text = re.sub(r'(\d+(\.\d+)?)\s*(kg|kilogram)\b', r'\1kg ', text, flags=re.IGNORECASE)
    text = re.sub(r'(\d+(\.\d+)?)\s*(ml|milli litre|milli liter)\b', r'\1ml ', text, flags=re.IGNORECASE)
    text = re.sub(r'(\d+(\.\d+)?)\s*(l|ltr|litre|liter)\b', r'\1l ', text, flags=re.IGNORECASE)
    # Standardize ppm
    text = re.sub(r'(\d+(\.\d+)?)\s*ppm\b', r'\1ppm ', text, flags=re.IGNORECASE)
     # Standardize mt*mt spacing like 2mt*2mt -> 2x2mt
    text = re.sub(r'(\d+(\.\d+)?)\s*mt\s*\*\s*(\d+(\.\d+)?)\s*mt', r'\1x\3mt ', text, flags=re.IGNORECASE)
     # Standardize cm dimensions like 30cm -> 30cm
    text = re.sub(r'(\d+(\.\d+)?)\s*(cm|centimeter|centimetre)\b', r'\1cm ', text, flags=re.IGNORECASE)
     # Standardize meter
    text = re.sub(r'(\d+(\.\d+)?)\s*(m|meter|metre)\b', r'\1m ', text, flags=re.IGNORECASE)
    # Standardize quintal/bigha
    text = re.sub(r'(\d+(\.\d+)?)\s*(q|quintal|quintle)\s*/\s*bigha\b', r'\1qperbigha ', text, flags=re.IGNORECASE)
    # Standardize hr
    text = re.sub(r'(\d+(\.\d+)?)\s*(hr|hour|hours)\b', r'\1hr ', text, flags=re.IGNORECASE)

    # Handle cases like 2-3ml -> 2to3ml (prevents hyphen removal issues)
    text = re.sub(r'(\d+)\s*-\s*(\d+)\s*(ml|g|kg|percent|cm|m|l|day|days|month|months|year|years|hr)\b', r'\1to\2\3 ', text, flags=re.IGNORECASE)
    # Handle @ like @2ml -> at2ml
    text = re.sub(r'@\s*(\d+)', r'at\1', text)


    return text

def preprocess_text(text):
    """Applies cleaning steps to a single text string."""
    if not isinstance(text, str):
        return "" # Return empty string for non-string inputs

    # 1. Lowercase
    text = text.lower()

    # 2. Standardize units (BEFORE removing punctuation)
    text = standardize_units(text)

    # 3. Remove URLs (optional, good practice)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

    # 4. Remove HTML tags (if any)
    text = re.sub(r'<.*?>', ' ', text)

    # 5. Remove punctuation carefully
    # Keep alphanumeric, spaces, and hyphens/dots potentially within words/numbers
    # Remove characters not explicitly kept.
    # Preserving specific patterns like chemical names (e.g., ir-50, dithane-m-45) is tricky.
    # A simpler approach is to remove most punctuation after standardizing units.
    # Replace punctuation with space to avoid merging words.
    text = re.sub(f'[{re.escape(string.punctuation)}]', ' ', text)
    # Or, keep only alphanumeric and spaces:
    # text = re.sub(r'[^a-z0-9\s]', '', text) # This is more aggressive

    # 6. Remove numbers that are not part of standardized units/codes (optional)
    # This is tricky; might remove important numbers like variety names (ir-50).
    # Let's skip this for now, as dosages/codes were handled.

    # 7. Tokenize (needed for stop words and lemmatization)
    tokens = nltk.word_tokenize(text)

    # 8. Remove Stop Words (Optional)
    if REMOVE_STOPWORDS:
        tokens = [word for word in tokens if word not in stop_words]

    # 9. Lemmatize (Optional)
    if LEMMATIZE and lemmatizer:
        tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # 10. Remove short tokens (optional, e.g., length 1 or 2)
    tokens = [word for word in tokens if len(word) > 1] # Adjust length as needed

    # 11. Join back and clean whitespace
    text = ' '.join(tokens)
    text = re.sub(r'\s+', ' ', text).strip()

    return text

# --- Main Script ---
print(f"Loading data from {INPUT_CSV_PATH}...")
try:
    # Try loading with specific columns first
    df = pd.read_csv(INPUT_CSV_PATH, usecols=['questions', 'answers'])
except ValueError:
    print("Columns 'questions' or 'answers' not found, loading all columns...")
    df = pd.read_csv(INPUT_CSV_PATH)
    if 'questions' not in df.columns or 'answers' not in df.columns:
         # Check if 'processed_questions' exists and rename if originals missing
         if 'processed_questions' in df.columns and 'processed_answers' in df.columns:
             print("Using existing 'processed_questions' and 'processed_answers' as input.")
             df.rename(columns={'processed_questions':'questions', 'processed_answers': 'answers'}, inplace=True)
         else:
            raise ValueError("Could not find required 'questions'/'answers' columns.")


print(f"Initial rows: {len(df)}")

# Drop rows with missing values in essential columns
df.dropna(subset=['questions', 'answers'], inplace=True)
df['questions'] = df['questions'].astype(str)
df['answers'] = df['answers'].astype(str)
print(f"Rows after dropping NA: {len(df)}")

# Language Filtering
print("Filtering non-English rows (this may take a while)...")
rows_to_drop = []
tqdm.pandas(desc="Language Detection")
for index, row in df.iterrows():
    try:
        # Detect language on both question and answer
        q_lang = detect(row['questions'])
        a_lang = detect(row['answers'])
        if q_lang != 'en' or a_lang != 'en':
            rows_to_drop.append(index)
    except LangDetectException:
        # Treat detection error as non-English or problematic data
        # print(f"Warning: Language detection failed for row {index}. Dropping.")
        rows_to_drop.append(index)
    except Exception as e:
        print(f"Unexpected error processing row {index}: {e}")
        rows_to_drop.append(index)


if rows_to_drop:
    print(f"Dropping {len(rows_to_drop)} non-English or problematic rows...")
    df.drop(rows_to_drop, inplace=True)
    print(f"Rows after language filtering: {len(df)}")
else:
    print("No non-English rows detected or dropped.")


# Apply Preprocessing
print("Applying text preprocessing to questions...")
tqdm.pandas(desc="Processing Questions")
df['processed_questions'] = df['questions'].progress_apply(preprocess_text)

print("Applying text preprocessing to answers...")
tqdm.pandas(desc="Processing Answers")
df['processed_answers'] = df['answers'].progress_apply(preprocess_text)

# Final check for empty processed strings
df = df[df['processed_questions'].str.strip().astype(bool)]
df = df[df['processed_answers'].str.strip().astype(bool)]
print(f"Rows after removing empty processed strings: {len(df)}")

# Save processed data
print(f"Saving processed data to {OUTPUT_CSV_PATH}...")
# Select only necessary columns for the final output if desired
# df_output = df[['questions', 'answers', 'processed_questions', 'processed_answers']]
df.to_csv(OUTPUT_CSV_PATH, index=False)

print("Preprocessing finished successfully!")