# Agricultural Chatbot - Hybrid Retrieval System

## 📋 Project Overview

This project implements an advanced **hybrid question-answering chatbot** specialized for agricultural queries in English. It combines **TF-IDF** (lexical matching) and **BERT embeddings** (semantic understanding) to provide accurate answers to farming-related questions.

### Key Features
- 🌾 **Agricultural Domain Expertise**: Trained on a curated dataset of farming questions and answers
- 🔄 **Hybrid Retrieval System**: Combines TF-IDF and BERT for optimal performance
- 🎯 **High Accuracy**: Achieves 75.8% Accuracy@1 and 91.7% Recall@5
- ⚡ **GPU Acceleration**: Supports CUDA and MPS (Apple Silicon) for fast inference
- 📊 **Comprehensive Evaluation**: Multiple metrics including Precision, Recall, F1-score

---

## 🏗️ Project Structure

```
chatfarmer/
├── chatbot.py                          # Main chatbot interface
├── model_implementation2.py            # Training & evaluation pipeline
├── preprocess_data.py                  # Data preprocessing script
├── requirements.txt                    # Python dependencies
├── questionsv4.csv                     # Raw agricultural Q&A dataset
├── processed_data_v2.csv               # Cleaned dataset
├── train_data_final.csv                # Training data
├── tfidf_vectorizer_final.joblib       # TF-IDF vectorizer model
├── train_tfidf_final.npz               # TF-IDF matrix (sparse format)
├── train_bert_embeddings_final.pt      # Pre-computed BERT embeddings
├── performance_metrics_final.json      # Evaluation metrics
├── nlp_confidence_dist_048.png         # Confidence distribution plot
├── rapport.md                          # Detailed methodology (French)
├── TEST.ipynb                          # Jupyter notebook for experiments
└── output/                             # Training outputs & checkpoints
    └── multi-qa-mpnet-base-dot-v1_integrated_*/
        ├── final_model_state/          # Saved model
        ├── checkpoints/                # Training checkpoints
        ├── eval/                       # Evaluation results
        └── plots/                      # Training visualizations
```

---

## 🔧 Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (optional, but recommended)
- 8GB+ RAM

### Setup

1. **Clone or download the project**
```bash
cd chatfarmer
```

2. **Create virtual environment**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Dependencies
- `pandas` - Data manipulation
- `numpy` - Numerical operations
- `scikit-learn` - TF-IDF vectorization and metrics
- `sentence-transformers` - BERT embeddings
- `torch` - PyTorch for neural networks
- `matplotlib`, `seaborn` - Visualization
- `joblib` - Model serialization
- `nltk` - Text preprocessing
- `langdetect` - Language detection

---

## 🚀 Quick Start

### 1. Run the Chatbot

```bash
python chatbot.py
```

**Example interaction:**
```
Utilisation du device : cpu
Chargement des hyperparamètres depuis .\performance_metrics_final.json...
Hyperparamètres chargés.

Chargement des composants du modèle...
HybridRetriever initialisé.
  Poids TF-IDF : 0.60
  Poids BERT : 0.40
  Température (pour scaling classement) : 0.10

--- Chatbot Agricole Initialisé ---
Posez une question ! Tapez 'quit' ou 'exit' pour terminer.

Vous : What is the best fertilizer for rice?

Bot : For rice cultivation, apply nitrogen fertilizer in three splits...
  (Score de confiance : 0.8945)
  (Question correspondante : 'fertilizer recommendation rice crop')
```

### 2. Data Preprocessing

To preprocess new agricultural data:

```bash
python preprocess_data.py
```

**What it does:**
- Loads raw data from `questionsv4.csv`
- Filters non-English entries
- Standardizes agricultural units (ml/l, g/kg, percentages, etc.)
- Removes stopwords and applies lemmatization
- Saves cleaned data to `processed_data_v2.csv`

### 3. Train/Retrain the Model

```bash
python model_implementation2.py
```

**Training pipeline:**
1. Loads preprocessed data
2. Initializes TF-IDF vectorizer and BERT model
3. Generates embeddings for all training questions
4. Performs hyperparameter tuning (optional)
5. Evaluates on test set
6. Saves all model components

---

## 📊 Model Performance

### Current Metrics (from `performance_metrics_final.json`)

| Metric | Value |
|--------|-------|
| **Accuracy@1** | 75.8% |
| **Precision@1** | 100.0% |
| **Recall@1** | 75.8% |
| **F1-Score@1** | 86.2% |
| **Recall@5** | 91.7% |

**Key Parameters:**
- **BERT Model**: `all-mpnet-base-v2`
- **TF-IDF Weight**: 0.6
- **BERT Weight**: 0.4
- **Temperature**: 0.1
- **Similarity Threshold**: 0.48
- **Evaluation K**: 5
- **TF-IDF Max Features**: 20,000

---

## 🧠 How It Works

### 1. Hybrid Retrieval Architecture

The system uses a **weighted combination** of two similarity measures:

```python
Combined_Score = (0.6 × TF-IDF_Similarity) + (0.4 × BERT_Similarity)
```

**TF-IDF Component:**
- Captures keyword/term importance
- Effective for technical terms (crop names, chemicals)
- Uses n-grams (1-2) with 20,000 features
- Fast computation with sparse matrices

**BERT Component:**
- Captures semantic meaning
- Handles paraphrased or differently worded questions
- Uses `all-mpnet-base-v2` (768-dimensional embeddings)
- Normalized embeddings for efficient cosine similarity

### 2. Temperature Scaling

An optional temperature parameter (T=0.1) is applied to ranking scores:

```python
Scaled_Score = exp(Similarity / T) / Σ exp(Similarity / T)
```

- Low temperature (< 1): Emphasizes top matches
- High temperature (> 1): Flattens distribution

### 3. Processing Pipeline

```
User Query
    ↓
[Preprocessing]
- Lowercase
- Unit standardization
- Punctuation removal
- Tokenization
- Stop word removal
- Lemmatization
    ↓
[TF-IDF Vectorization] → TF-IDF Similarity Scores
    ↓                            ↓
[BERT Encoding] → BERT Similarity Scores
    ↓                            ↓
              [Hybrid Scorer]
                     ↓
              Combined Ranking
                     ↓
         Retrieve Best Match(es)
                     ↓
            Return Answer
```

---

## 📖 Detailed Documentation

### Configuration Files

#### `performance_metrics_final.json`
Contains model hyperparameters and evaluation metrics:
```json
{
    "bert_model_name": "all-mpnet-base-v2",
    "tfidf_weight": 0.6,
    "bert_weight": 0.4,
    "temperature": 0.1,
    "evaluation_k": 5,
    "evaluation_similarity_threshold": 0.48,
    "test_set_accuracy@1": 0.758,
    "test_set_recall@5": 0.917
}
```

### Key Scripts

#### `chatbot.py`
- Loads pre-trained model components
- Implements `HybridRetriever` class
- Provides interactive command-line interface
- Returns answers with confidence scores

#### `model_implementation2.py`
- Complete training pipeline
- Hyperparameter tuning support
- Multi-device support (CUDA/MPS/CPU)
- Evaluation with multiple metrics
- Visualization of results

#### `preprocess_data.py`
- Agricultural domain-specific text cleaning
- Language filtering (English only)
- Unit standardization regex patterns
- NLTK-based NLP preprocessing

### Data Files

**Input:**
- `questionsv4.csv`: Raw Q&A pairs (columns: `questions`, `answers`)

**Intermediate:**
- `processed_data_v2.csv`: Cleaned data with `processed_questions` and `processed_answers`

**Model Artifacts:**
- `tfidf_vectorizer_final.joblib`: Fitted scikit-learn TfidfVectorizer
- `train_tfidf_final.npz`: Sparse TF-IDF matrix (SciPy format)
- `train_bert_embeddings_final.pt`: PyTorch tensor (N × 768)
- `train_data_final.csv`: Training data for answer lookup

---

## 🔬 Advanced Usage

### Customizing Hyperparameters

Edit the configuration in `model_implementation2.py`:

```python
# Model Selection
BERT_MODEL_NAME = 'all-mpnet-base-v2'  # Or 'msmarco-distilbert-base-tas-b'

# Vectorization
TFIDF_MAX_FEATURES = 20000
TFIDF_NGRAM_RANGE = (1, 2)

# Evaluation
EVAL_SIMILARITY_THRESHOLD = 0.48  # Lower = more recall, less precision

# Retrieval Weights
TFIDF_WEIGHTS_TUNE = [0.2, 0.3, 0.4, 0.5, 0.6]
TEMPERATURES_TUNE = [0.1, 0.2, 0.5, 0.7]
```

### Using Different BERT Models

Compatible models from `sentence-transformers`:
- `all-mpnet-base-v2` ✅ (current, best overall)
- `msmarco-distilbert-base-tas-b` (faster, search-optimized)
- `all-MiniLM-L6-v2` (lightweight, faster inference)
- `paraphrase-multilingual-mpnet-base-v2` (multilingual support)

### GPU Acceleration

The system automatically detects available hardware:
```python
# CUDA (NVIDIA)
if torch.cuda.is_available():
    device = 'cuda'

# MPS (Apple Silicon)
elif torch.backends.mps.is_available():
    device = 'mps'

# CPU fallback
else:
    device = 'cpu'
```

### Batch Processing

For processing multiple queries:
```python
from chatbot import HybridRetriever, load_components, load_hyperparameters

# Load once
params = load_hyperparameters('performance_metrics_final.json')
components = load_components(params)
retriever = HybridRetriever(*components, **params)

# Process multiple queries
queries = ["How to grow tomatoes?", "Best pesticide for rice?"]
for query in queries:
    idx, score, question = retriever.get_most_similar(query, n=1)
    answer = train_df.iloc[idx]['processed_answers']
    print(f"Q: {query}\nA: {answer}\nConfidence: {score:.4f}\n")
```

---

## 📈 Evaluation Methodology

### Metrics Explained

1. **Accuracy@1**: Percentage of queries where the top result is correct
2. **Precision@1**: Of all positive predictions, how many were correct
3. **Recall@1**: Of all actual positives, how many were found
4. **F1@1**: Harmonic mean of Precision and Recall
5. **Recall@K**: Percentage where correct answer is in top-K results

### Semantic Similarity Threshold

The system uses BERT embeddings to evaluate answer semantic similarity:
- Threshold = 0.48 (configurable)
- Compares predicted answer embedding with true answer embedding
- Accounts for paraphrased but semantically equivalent answers

### Confidence Analysis

The confidence score (unscaled combined similarity) indicates prediction reliability:
- **High confidence (> 0.8)**: Very reliable prediction
- **Medium confidence (0.5-0.8)**: Generally reliable
- **Low confidence (< 0.5)**: May need human verification

Visualized in `nlp_confidence_dist_048.png`

---

## 🛠️ Troubleshooting

### Common Issues

**1. File Not Found Errors**
```bash
FileNotFoundError: [Errno 2] No such file or directory: '...'
```
**Solution**: Ensure all required files exist in the project root:
- `train_data_final.csv`
- `tfidf_vectorizer_final.joblib`
- `train_tfidf_final.npz`
- `train_bert_embeddings_final.pt`
- `performance_metrics_final.json`

**2. Out of Memory (OOM)**
```
RuntimeError: CUDA out of memory
```
**Solution**: Reduce batch size or use CPU:
```python
# In model_implementation2.py
BERT_BATCH_SIZE = 32  # Reduce from 64
device = 'cpu'  # Force CPU usage
```

**3. NLTK Data Missing**
```
LookupError: Resource 'stopwords' not found
```
**Solution**: Download NLTK data:
```python
import nltk
nltk.download('wordnet')
nltk.download('stopwords')
nltk.download('punkt')
```

**4. Slow Inference**
- Use GPU if available (CUDA/MPS)
- Reduce `TFIDF_MAX_FEATURES`
- Consider switching to lighter BERT model (`all-MiniLM-L6-v2`)

---

## 🔄 Workflow for New Data

1. **Prepare CSV**: Format with `questions` and `answers` columns
2. **Preprocess**: Run `preprocess_data.py`
3. **Train**: Run `model_implementation2.py`
4. **Evaluate**: Check metrics in `performance_metrics_final.json`
5. **Deploy**: Use `chatbot.py` for inference

---

## 📚 References & Acknowledgments

### Models & Frameworks
- **Sentence-Transformers**: [sentence-transformers.net](https://www.sbert.net/)
- **BERT**: Devlin et al. (2019) - [arxiv.org/abs/1810.04805](https://arxiv.org/abs/1810.04805)
- **MPNet**: Song et al. (2020) - [arxiv.org/abs/2004.09297](https://arxiv.org/abs/2004.09297)

### Key Libraries
- PyTorch: [pytorch.org](https://pytorch.org/)
- Scikit-learn: [scikit-learn.org](https://scikit-learn.org/)
- Hugging Face: [huggingface.co](https://huggingface.co/)

---

## 📝 License & Citation

This project is for educational and research purposes.

**If you use this code, please cite:**
```
Agricultural Chatbot with Hybrid Retrieval
Combining TF-IDF and BERT for Agricultural Question Answering
2025
```

---

## 👥 Contributing

Potential improvements:
- [ ] Add multilingual support
- [ ] Implement conversational context tracking
- [ ] Add web interface (Flask/Streamlit)
- [ ] Integrate with external agricultural databases
- [ ] Fine-tune domain-specific BERT model
- [ ] Add clarification module for ambiguous queries

---

## 📞 Support

For issues, questions, or improvements:
1. Check the `rapport.md` for detailed methodology (in French)
2. Review training logs in `output/*/integrated_training.log`
3. Examine evaluation metrics in `performance_metrics_final.json`
4. Test with `TEST.ipynb` notebook

---

## 🎯 Performance Tips

### For Best Results:
1. **Use GPU** for 10-50x faster processing
2. **Tune threshold** based on your use case:
   - Lower threshold (0.4): More recall, less precision
   - Higher threshold (0.6): More precision, less recall
3. **Balance weights**: Adjust `tfidf_weight` and `bert_weight` based on:
   - Technical queries: Higher TF-IDF weight
   - Semantic queries: Higher BERT weight
4. **Monitor confidence**: Filter low-confidence predictions

---

**Version**: 1.0  
**Last Updated**: 2025  
**Status**: Production-ready for agricultural domain Q&A

---

*Built with ❤️ for helping farmers with AI-powered agricultural assistance*
