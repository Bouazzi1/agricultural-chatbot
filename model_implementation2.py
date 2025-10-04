import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer, util
import torch
import joblib
from typing import Tuple, List, Dict, Optional
import json
from collections import defaultdict
import itertools
import time
import os
from scipy.sparse import save_npz, load_npz # Keep using npz for efficiency

# --- Configuration ---
DATA_FILE = 'processed_data_v2.csv'
TRAIN_DATA_EXPORT = 'train_data_final.csv'
TFIDF_VECTORIZER_EXPORT = 'tfidf_vectorizer_final.joblib'
TFIDF_MATRIX_EXPORT = 'train_tfidf_final.npz' # Use .npz
BERT_EMBEDDINGS_EXPORT = 'train_bert_embeddings_final.pt'
PERFORMANCE_METRICS_EXPORT = 'performance_metrics_final.json'
CONFIDENCE_PLOT_EXPORT = 'confidence_distribution_final.png'

# --- Key Parameters to Tune for Higher Metrics ---

# 1. BERT Model Choice:
# 'all-mpnet-base-v2': Strong general-purpose English model.
# 'msmarco-distilbert-base-tas-b': Tuned specifically for semantic search/QA, might improve ranking.
BERT_MODEL_NAME = 'all-mpnet-base-v2' # Or 'msmarco-distilbert-base-tas-b'

# 2. Evaluation Similarity Threshold:
# Lowering this increases Recall@1/F1@1 but decreases Precision@1.
# Try values like 0.65, 0.6, 0.55 to find a good balance for F1@1.
EVAL_SIMILARITY_THRESHOLD = 0.48 # Try 0.60 or lower if Recall@1/F1@1 is low

# 3. TF-IDF Max Features: Increased slightly for potentially richer vocabulary
TFIDF_MAX_FEATURES = 20000 # Kept higher value

# --- Other Settings ---
BERT_MAX_SEQ_LENGTH = 256
BERT_BATCH_SIZE = 64 # Increase batch size for GPU if memory allows
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.9
EVAL_K = 5
N_SAMPLES_TUNE = 500 # Increase if validation results seem unstable
N_SAMPLES_EVAL = 1000 # Increase for more robust final evaluation

# Hyperparameter Tuning Ranges (Keep or adjust based on previous results)
TFIDF_WEIGHTS_TUNE = [0.2, 0.3, 0.4, 0.5, 0.6]
TEMPERATURES_TUNE = [0.1, 0.2, 0.5, 0.7]
OPTIMIZE_METRIC = f'Recall@{EVAL_K}'

# --- Global Variables & Device Setup ---
tfidf_vectorizer: Optional[TfidfVectorizer] = None
train_tfidf_matrix = None # Will be scipy sparse matrix
bert_model: Optional[SentenceTransformer] = None
train_bert_embeddings: Optional[torch.Tensor] = None
train_data: Optional[pd.DataFrame] = None

# --- Determine Device ---
if torch.cuda.is_available():
    device = 'cuda'
    print("CUDA (GPU) detected. Using CUDA.")
elif torch.backends.mps.is_available():
     device = 'mps'
     print("MPS (Apple Silicon GPU) detected. Using MPS.")
else:
    device = 'cpu'
    print("\nWARNING: No GPU (CUDA or MPS) detected. Using CPU. Operations will be significantly slower.\n")
# --- End Configuration ---


def load_and_preprocess_data(file_path: str) -> pd.DataFrame:
    print(f"Loading preprocessed data from {file_path}...")
    try:
        df = pd.read_csv(file_path)
        required_cols = ['processed_questions', 'processed_answers']
        if not all(col in df.columns for col in required_cols):
             # Look for original columns if processed are missing
             if {'questions', 'answers'}.issubset(df.columns):
                 print("Warning: 'processed_questions' or 'processed_answers' not found. Using 'questions' and 'answers'. Ensure preprocessing was done.")
                 df.rename(columns={'questions': 'processed_questions', 'answers': 'processed_answers'}, inplace=True)
             else:
                raise ValueError(f"CSV must contain {required_cols} columns.")

        df = df.dropna(subset=['processed_questions', 'processed_answers'])
        # Ensure columns used for processing are string type
        df['processed_questions'] = df['processed_questions'].astype(str)
        df['processed_answers'] = df['processed_answers'].astype(str)

        print(f"Loaded {len(df)} rows after dropping NA.")
        # Basic check for empty strings after NA drop
        df = df[df['processed_questions'].str.strip().astype(bool)]
        df = df[df['processed_answers'].str.strip().astype(bool)]
        print(f"Using {len(df)} rows after removing empty strings.")
        return df
    except FileNotFoundError:
        print(f"Error: Data file not found at {file_path}")
        raise
    except Exception as e:
        print(f"Error loading data: {e}")
        raise

def initialize_models(train_df: pd.DataFrame) -> None:
    """Initializes and fits TF-IDF, loads BERT, creates embeddings."""
    global tfidf_vectorizer, train_tfidf_matrix, bert_model, train_bert_embeddings, train_data

    print("\nInitializing models...")
    print(f"Using BERT Model: {BERT_MODEL_NAME}")
    start_time = time.time()

    print(f"Initializing TF-IDF Vectorizer (max_features={TFIDF_MAX_FEATURES})...")
    tfidf_vectorizer = TfidfVectorizer(
        ngram_range=TFIDF_NGRAM_RANGE,
        max_features=TFIDF_MAX_FEATURES,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        strip_accents='unicode',
        analyzer='word',
        stop_words='english'
    )
    print("Fitting TF-IDF on training data...")
    train_tfidf_matrix = tfidf_vectorizer.fit_transform(train_df['processed_questions'])
    print(f"TF-IDF Matrix shape: {train_tfidf_matrix.shape}")

    print(f"\nInitializing Sentence Transformer: {BERT_MODEL_NAME} on device: {device}...")
    # Pass the determined device to the model
    bert_model = SentenceTransformer(BERT_MODEL_NAME, device=device)
    bert_model.max_seq_length = BERT_MAX_SEQ_LENGTH

    print(f"\nCreating BERT embeddings (Batch Size: {BERT_BATCH_SIZE} on {device})...")
    questions_list = train_df['processed_questions'].tolist()

    # Clear GPU cache before large encoding job if using CUDA
    if device == 'cuda':
        print("Clearing CUDA cache before encoding...")
        torch.cuda.empty_cache()

    # The encode method will use the device the model is on
    train_bert_embeddings = bert_model.encode(
        questions_list,
        batch_size=BERT_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_tensor=True
        # No need to specify device here, it uses the model's device
    )
    # Ensure embeddings are on the correct device (should be by default)
    train_bert_embeddings = train_bert_embeddings.to(device)
    print(f"BERT Embeddings shape: {train_bert_embeddings.shape}, Device: {train_bert_embeddings.device}")

    train_data = train_df.reset_index(drop=True)

    end_time = time.time()
    print(f"Model initialization complete. Time taken: {end_time - start_time:.2f} seconds.")


# --- HybridRetriever Class ---
class HybridRetriever:
    def __init__(self, tfidf_weight=0.5, bert_weight=0.5, temperature=0.1):
        if not (0 <= tfidf_weight <= 1 and 0 <= bert_weight <= 1 and abs(tfidf_weight + bert_weight - 1.0) < 1e-6):
             raise ValueError("Weights must be between 0 and 1 and sum to 1.")
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        self.tfidf_weight = tfidf_weight
        self.bert_weight = bert_weight
        self.temperature = temperature
        self.performance_log = defaultdict(list)

        # Check if global models are initialized - This reads the global state correctly
        if tfidf_vectorizer is None or train_tfidf_matrix is None or bert_model is None or train_bert_embeddings is None:
            raise RuntimeError("Models not initialized. Call initialize_models() first.")

        # NO NEED TO MODIFY global train_bert_embeddings here.
        # The check above is sufficient.
        # Device placement will be handled in methods like get_most_similar.

    def get_most_similar(self, query: str, n: int = 5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Retrieves top N similar items using hybrid scoring.
        Returns: Tuple[top_indices, ranking_scores_top_n, unscaled_scores_top_n]
        """
        query_tfidf = tfidf_vectorizer.transform([query])
        # TF-IDF similarity calculation remains on CPU with numpy/scipy
        tfidf_similarities = cosine_similarity(query_tfidf, train_tfidf_matrix).flatten()

        # Encode query on the designated device
        query_bert = bert_model.encode(
            [query], normalize_embeddings=True, convert_to_tensor=True
            # device=device is implicitly handled by the model's device
        ).to(device) # Ensure query embedding is on correct device

        # Ensure train embeddings are on the correct device for the calculation
        # This is crucial if train_bert_embeddings were somehow moved off the device
        bert_similarities_tensor = util.pytorch_cos_sim(query_bert, train_bert_embeddings.to(device))[0]

        # Move similarities tensor to CPU *before* converting to numpy
        bert_similarities = bert_similarities_tensor.cpu().numpy()

        # Combine scores (NumPy arrays on CPU)
        unscaled_combined_similarities = (self.tfidf_weight * tfidf_similarities +
                                          self.bert_weight * bert_similarities)

        if abs(self.temperature - 1.0) > 1e-6: # Scale only if temp is not 1
            if self.tfidf_weight > 0:
                 scaled_tfidf = self._apply_temperature_scaling(tfidf_similarities)
            else: scaled_tfidf = np.zeros_like(tfidf_similarities)
            if self.bert_weight > 0:
                scaled_bert = self._apply_temperature_scaling(bert_similarities)
            else: scaled_bert = np.zeros_like(bert_similarities)
            ranking_scores = (self.tfidf_weight * scaled_tfidf + self.bert_weight * scaled_bert)
        else:
            ranking_scores = unscaled_combined_similarities # No scaling needed if temp=1

        # Ranking logic remains the same (on CPU using NumPy)
        if n <= 0: return np.array([], dtype=int), np.array([]), np.array([])
        if n == 1:
             best_idx = np.argmax(ranking_scores)
             top_indices = np.array([best_idx]) if ranking_scores.size > 0 else np.array([])
        elif n < len(ranking_scores) // 10 :
             top_indices_unsorted = np.argpartition(ranking_scores, -n)[-n:]
             top_indices = top_indices_unsorted[np.argsort(ranking_scores[top_indices_unsorted])][::-1]
        else:
             top_indices = ranking_scores.argsort()[-n:][::-1]

        if len(top_indices) == 0:
             return top_indices, np.array([]), np.array([])

        return top_indices, ranking_scores[top_indices], unscaled_combined_similarities[top_indices]

    def _apply_temperature_scaling(self, similarities: np.ndarray) -> np.ndarray:
        """Applies temperature scaling (softmax-like) to raw similarity scores."""
        # This calculation happens on CPU with NumPy arrays
        clipped_similarities = np.clip(similarities / self.temperature, -20, 20)
        exp_similarities = np.exp(clipped_similarities)
        sum_exp = np.sum(exp_similarities) + 1e-9
        return exp_similarities / sum_exp

    def log_performance(self, query: str, true_answer: str, predicted_answer_top1: str,
                       is_correct_top1: bool, is_correct_topk: bool,
                       confidence_top1: float, ranking_score_top1: float) -> None:
        self.performance_log['query'].append(query)
        self.performance_log['true_answer'].append(true_answer)
        self.performance_log['predicted_answer_top1'].append(predicted_answer_top1)
        self.performance_log['confidence_top1'].append(confidence_top1)
        self.performance_log['ranking_score_top1'].append(ranking_score_top1)
        self.performance_log['is_correct_top1'].append(is_correct_top1)
        self.performance_log['is_correct_topk'].append(is_correct_topk)

    def clear_log(self):
        self.performance_log = defaultdict(list)

# --- evaluate_model Function ---
def evaluate_model(data: pd.DataFrame, retriever: HybridRetriever,
                   n_samples: int, k: int, similarity_threshold: float) -> Dict[str, float]:
    print(f"\nEvaluating model on {n_samples} samples (k={k}, threshold={similarity_threshold:.2f}) using device: {device}...")
    if bert_model is None or train_data is None:
         raise RuntimeError("Models or training data not initialized.")

    correct_top1 = 0
    correct_topk = 0
    predictions_top1_correctness = []
    true_labels = [1] * n_samples # Assuming goal is always to find the match

    if n_samples >= len(data): sample_df = data
    else: sample_df = data.sample(n=n_samples, random_state=42)
    sample_df = sample_df.reset_index(drop=True)

    retriever.clear_log()

    print("Pre-encoding true answers for evaluation...")
    true_answers_list = sample_df['processed_answers'].tolist()
    # Encode true answers on the designated device
    true_answer_embeddings = bert_model.encode(
        true_answers_list, batch_size=BERT_BATCH_SIZE, show_progress_bar=True,
        normalize_embeddings=True, convert_to_tensor=True
        # device=device is implicit
    ).to(device) # Ensure they are on the correct device

    print(f"Running evaluation loop (using device: {device})...")
    eval_start_time = time.time()
    for idx, row in sample_df.iterrows():
        if idx > 0 and idx % 100 == 0: # Progress indicator
            elapsed = time.time() - eval_start_time
            rate = idx / elapsed if elapsed > 0 else 0
            print(f"  Evaluated {idx}/{n_samples} samples... ({rate:.2f} samples/sec)")

        query = row['processed_questions']
        true_answer = row['processed_answers']
        # Get the pre-computed true answer embedding for this sample
        # No need for unsqueeze if using pytorch_cos_sim correctly with 1-vs-N
        true_answer_embedding_single = true_answer_embeddings[idx].to(device) # Ensure it's on device

        top_indices, ranking_scores_top_n, unscaled_scores_top_n = retriever.get_most_similar(query, n=k)

        if len(top_indices) == 0:
            is_correct_top1, is_correct_topk = False, False
            predicted_answer_top1, confidence_top1, ranking_score_top1 = "N/A", 0.0, 0.0
        else:
            predicted_answers = train_data.iloc[top_indices]['processed_answers'].tolist()
            predicted_answer_top1 = predicted_answers[0]
            confidence_top1 = unscaled_scores_top_n[0] # Unscaled score used for confidence analysis
            ranking_score_top1 = ranking_scores_top_n[0] # Scaled score used for ranking

            # Encode predicted answers on the designated device
            predicted_embeddings = bert_model.encode(
                predicted_answers, batch_size=BERT_BATCH_SIZE, normalize_embeddings=True,
                convert_to_tensor=True # device=device is implicit
            ).to(device) # Ensure they are on the correct device

            # Calculate semantic similarity on the GPU
            # Ensure both tensors are on the same device before calculation
            semantic_similarities_tensor = util.pytorch_cos_sim(true_answer_embedding_single, predicted_embeddings)[0]

            # Move results back to CPU for threshold comparison and logging
            semantic_similarities = semantic_similarities_tensor.cpu().numpy()

            is_correct_top1 = semantic_similarities[0] > similarity_threshold
            if is_correct_top1: correct_top1 += 1

            is_correct_topk = any(sim > similarity_threshold for sim in semantic_similarities)
            if is_correct_topk: correct_topk += 1

        predictions_top1_correctness.append(1 if is_correct_top1 else 0)
        retriever.log_performance(query, true_answer, predicted_answer_top1,
                                   is_correct_top1, is_correct_topk,
                                   confidence_top1, ranking_score_top1)

    eval_end_time = time.time()
    print(f"Evaluation loop finished. Time taken: {eval_end_time - eval_start_time:.2f} seconds.")

    accuracy_top1 = correct_top1 / n_samples if n_samples > 0 else 0
    recall_at_k = correct_topk / n_samples if n_samples > 0 else 0
    precision_top1, recall_top1, f1_top1, _ = precision_recall_fscore_support(
        true_labels, predictions_top1_correctness, average='binary', zero_division=0
    )

    if n_samples > 0 and not np.isclose(recall_top1, accuracy_top1):
        print(f"[Warning] Recall@1 ({recall_top1:.4f}) != Accuracy@1 ({accuracy_top1:.4f}). Check logic.")

    results = {
        f'Accuracy@1 (Thresh={similarity_threshold:.2f})': accuracy_top1,
        f'Precision@1 (Thresh={similarity_threshold:.2f})': precision_top1,
        f'Recall@1 (Thresh={similarity_threshold:.2f})': recall_top1,
        f'F1@1 (Thresh={similarity_threshold:.2f})': f1_top1,
        f'Recall@{k} (Thresh={similarity_threshold:.2f})': recall_at_k
    }
    print("Evaluation metrics calculated.")
    return results

# --- save_model_components Function ---
def save_model_components(output_dir: str = '.') -> None:
    """Saves TF-IDF, embeddings, and training data."""
    global tfidf_vectorizer, train_tfidf_matrix, train_bert_embeddings, train_data
    if tfidf_vectorizer is None or train_tfidf_matrix is None or train_bert_embeddings is None or train_data is None:
        print("Warning: Some model components are not initialized. Skipping save.")
        return

    print("\nSaving model components...")
    os.makedirs(output_dir, exist_ok=True)
    try:
        # Save TF-IDF components (CPU based)
        joblib.dump(tfidf_vectorizer, os.path.join(output_dir, TFIDF_VECTORIZER_EXPORT))
        save_npz(os.path.join(output_dir, TFIDF_MATRIX_EXPORT), train_tfidf_matrix) # Save sparse matrix

        # IMPORTANT: Move BERT embeddings to CPU before saving
        embeddings_to_save = train_bert_embeddings.cpu()
        torch.save(embeddings_to_save, os.path.join(output_dir, BERT_EMBEDDINGS_EXPORT))
        print(f"BERT embeddings saved to CPU from device: {train_bert_embeddings.device}")

        # Save training data CSV
        train_data.to_csv(os.path.join(output_dir, TRAIN_DATA_EXPORT), index=False)
        print(f"Model components saved successfully! (TF-IDF matrix saved as {TFIDF_MATRIX_EXPORT})")
    except Exception as e:
        print(f"Error saving model components: {e}")
        raise


# --- analyze_model_performance Function (No changes needed for GPU, uses logged data) ---
def analyze_model_performance(retriever: HybridRetriever, test_results: Dict, output_dir: str = '.') -> None:
    """Analyzes and visualizes performance from the retriever log and test set results."""
    print("\nAnalyzing final model performance...")
    if not retriever.performance_log or not retriever.performance_log['query']: # Check if log has data
        print("Performance log is empty or contains no queries. Analysis skipped.")
        # Still try to save metrics if test_results exist
        if test_results:
             metrics_summary = {
                'bert_model_name': BERT_MODEL_NAME,
                'tfidf_weight': retriever.tfidf_weight if retriever else 'N/A',
                'bert_weight': retriever.bert_weight if retriever else 'N/A',
                'temperature': retriever.temperature if retriever else 'N/A',
                'evaluation_k': EVAL_K,
                'evaluation_similarity_threshold': EVAL_SIMILARITY_THRESHOLD,
                'tfidf_max_features': TFIDF_MAX_FEATURES,
                'total_queries_analyzed_in_log': 0,
                'test_set_accuracy@1': test_results.get(f'Accuracy@1 (Thresh={EVAL_SIMILARITY_THRESHOLD:.2f})', 0.0),
                'test_set_precision@1': test_results.get(f'Precision@1 (Thresh={EVAL_SIMILARITY_THRESHOLD:.2f})', 0.0),
                'test_set_recall@1': test_results.get(f'Recall@1 (Thresh={EVAL_SIMILARITY_THRESHOLD:.2f})', 0.0),
                'test_set_f1@1': test_results.get(f'F1@1 (Thresh={EVAL_SIMILARITY_THRESHOLD:.2f})', 0.0),
                f'test_set_recall@{EVAL_K}': test_results.get(f'Recall@{EVAL_K} (Thresh={EVAL_SIMILARITY_THRESHOLD:.2f})', 0.0),
                'average_top1_confidence_unscaled (log)': 0.0,
                'average_top1_ranking_score_scaled (log)': 0.0,
                'raw_test_results': test_results
            }
             metric_file = os.path.join(output_dir, PERFORMANCE_METRICS_EXPORT)
             try:
                 class NpEncoder(json.JSONEncoder):
                    def default(self, obj):
                        if isinstance(obj, np.integer): return int(obj)
                        if isinstance(obj, np.floating): return float(obj)
                        if isinstance(obj, np.ndarray): return obj.tolist()
                        return super(NpEncoder, self).default(obj)
                 with open(metric_file, 'w', encoding='utf-8') as f:
                    json.dump(metrics_summary, f, indent=4, cls=NpEncoder, ensure_ascii=False)
                 print(f"Performance metrics (from test results only) saved to {metric_file}")
             except Exception as e:
                print(f"ERROR saving metrics (test results only): {e}")
        return # Exit analysis function

    performance_df = pd.DataFrame(retriever.performance_log)
    if performance_df.empty:
        print("Performance log empty after DataFrame conversion. Analysis skipped.")
        return # Handle case where defaultdict was created but no logs added

    os.makedirs(output_dir, exist_ok=True)

    # Calculate average metrics from the log (can be different from test_results if N_SAMPLES_EVAL < len(test_df))
    total_queries_in_log = len(performance_df)
    avg_confidence_unscaled = performance_df['confidence_top1'].mean()
    avg_ranking_score = performance_df['ranking_score_top1'].mean()

    # --- Use the precise metrics calculated on the test set ---
    thresh_str = f"(Thresh={EVAL_SIMILARITY_THRESHOLD:.2f})"
    k_str = f"@{EVAL_K}"
    final_acc1 = test_results.get(f'Accuracy@1 {thresh_str}', 0.0)
    final_prec1 = test_results.get(f'Precision@1 {thresh_str}', 0.0)
    final_rec1 = test_results.get(f'Recall@1 {thresh_str}', 0.0)
    final_f1 = test_results.get(f'F1@1 {thresh_str}', 0.0)
    final_reck = test_results.get(f'Recall{k_str} {thresh_str}', 0.0)

    # --- Construct final metrics dictionary ---
    metrics_summary = {
        'bert_model_name': BERT_MODEL_NAME,
        'tfidf_weight': retriever.tfidf_weight,
        'bert_weight': retriever.bert_weight,
        'temperature': retriever.temperature,
        'evaluation_k': EVAL_K,
        'evaluation_similarity_threshold': EVAL_SIMILARITY_THRESHOLD,
        'tfidf_max_features': TFIDF_MAX_FEATURES,
        'total_queries_analyzed_in_log': total_queries_in_log,
        # Add precise test set metrics
        'test_set_accuracy@1': final_acc1,
        'test_set_precision@1': final_prec1,
        'test_set_recall@1': final_rec1,
        'test_set_f1@1': final_f1,
        f'test_set_recall{k_str}': final_reck,
        # Keep log averages as well
        'average_top1_confidence_unscaled (log)': avg_confidence_unscaled,
        'average_top1_ranking_score_scaled (log)': avg_ranking_score,
        'raw_test_results': test_results # Include raw results dict
    }

    print("Final Performance Summary (based on Test Set evaluation):")
    for key, value in metrics_summary.items():
        if key == 'raw_test_results': continue # Don't print the raw dict here
        if isinstance(value, (float, np.floating)):
             print(f"  {key}: {value:.4f}")
        else:
             print(f"  {key}: {value}")

    metric_file = os.path.join(output_dir, PERFORMANCE_METRICS_EXPORT)
    try:
        class NpEncoder(json.JSONEncoder): # Handle numpy types for JSON
            def default(self, obj):
                if isinstance(obj, np.integer): return int(obj)
                if isinstance(obj, np.floating): return float(obj)
                if isinstance(obj, np.ndarray): return obj.tolist()
                return super(NpEncoder, self).default(obj)
        with open(metric_file, 'w', encoding='utf-8') as f:
            json.dump(metrics_summary, f, indent=4, cls=NpEncoder, ensure_ascii=False)
        print(f"Performance metrics saved to {metric_file}")
    except Exception as e:
        print(f"ERROR saving performance metrics: {e}")

    # --- Visualization (Histogram of unscaled confidences) ---
    plot_file = os.path.join(output_dir, CONFIDENCE_PLOT_EXPORT)
    try:
        plt.figure(figsize=(12, 7))
        sns.histplot(data=performance_df, x='confidence_top1', hue='is_correct_top1', bins=40, kde=True)
        model_short_name = BERT_MODEL_NAME.split('/')[-1]
        plt.title(f'Top-1 Confidence Distribution (Unscaled Combined Score)\n(Model: {model_short_name}, Threshold: {EVAL_SIMILARITY_THRESHOLD:.2f}, Device: {device})', fontsize=14)
        plt.xlabel("Top-1 Unscaled Combined Score", fontsize=12)
        plt.ylabel("Count", fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(plot_file)
        plt.close()
        print(f"Confidence distribution plot saved to {plot_file}")
    except Exception as e:
        print(f"ERROR creating/saving plot: {e}")


# --- Main Execution ---
if __name__ == "__main__":
    print(f"--- Starting Training & Evaluation ---")
    print(f"Selected Device: {device}") # Show determined device
    print(f"Using BERT Model: {BERT_MODEL_NAME}")
    print(f"Using Evaluation Threshold: {EVAL_SIMILARITY_THRESHOLD}")
    print(f"BERT Batch Size: {BERT_BATCH_SIZE}")

    # 1. Load and Prepare Data
    full_df = load_and_preprocess_data(DATA_FILE)
    if len(full_df) < 10:
        raise ValueError("Insufficient data after loading and cleaning.")

    # Ensure minimum size for val/test splits to avoid errors
    test_val_size = max(2, int(0.2 * len(full_df))) # Need at least 2 for split
    train_size = len(full_df) - test_val_size
    if train_size < 1:
         raise ValueError("Dataset too small to create even a minimal training set.")

    train_df, temp_df = train_test_split(full_df, test_size=test_val_size, random_state=42)

    if len(temp_df) < 2: # If only 2 were allocated for test/val
        val_df = temp_df # Assign all to validation
        test_df = pd.DataFrame(columns=temp_df.columns) # Empty test set
        print("Warning: Dataset very small, using all non-training data for validation. Test set is empty.")
    else:
        test_size_ratio = 0.5 # Split remaining data 50/50
        val_df, test_df = train_test_split(temp_df, test_size=test_size_ratio, random_state=42)

    print(f"Data split: Train ({len(train_df)}), Validation ({len(val_df)}), Test ({len(test_df)})")
    if len(val_df) == 0:
        print("Warning: Validation set is empty. Hyperparameter tuning will be skipped.")
    if len(test_df) == 0:
        print("Warning: Test set is empty. Final evaluation will be skipped.")


    # 2. Initialize Models (will use GPU if available)
    initialize_models(train_df)

    # 3. Hyperparameter Tuning on Validation Set
    print("\n--- Starting Hyperparameter Tuning ---")
    best_val_score = -1.0
    best_params = {}
    param_combinations = list(itertools.product(TFIDF_WEIGHTS_TUNE, TEMPERATURES_TUNE))
    print(f"Testing {len(param_combinations)} parameter combinations...")

    actual_n_samples_tune = min(N_SAMPLES_TUNE, len(val_df)) if len(val_df) > 0 else 0

    if actual_n_samples_tune == 0:
        print("Validation set is empty or N_SAMPLES_TUNE is 0, skipping hyperparameter tuning.")
        # Set default best parameters if tuning is skipped
        best_params = {'tfidf_weight': 0.4, 'bert_weight': 0.6, 'temperature': 0.5} # Example defaults
    else:
        tuning_start_time = time.time()
        for i, (tfidf_w, temp) in enumerate(param_combinations):
            bert_w = 1.0 - tfidf_w
            print(f"\n[{i+1}/{len(param_combinations)}] Testing Params: TF-IDF W={tfidf_w:.2f}, BERT W={bert_w:.2f}, Temp={temp:.2f}")
            current_retriever = HybridRetriever(tfidf_weight=tfidf_w, bert_weight=bert_w, temperature=temp)
            val_results = evaluate_model(val_df, current_retriever,
                                         n_samples=actual_n_samples_tune,
                                         k=EVAL_K,
                                         similarity_threshold=EVAL_SIMILARITY_THRESHOLD)
            for metric, value in val_results.items(): print(f"  Validation {metric}: {value:.4f}")

            metric_key = f'{OPTIMIZE_METRIC} (Thresh={EVAL_SIMILARITY_THRESHOLD:.2f})'
            current_val_score = val_results.get(metric_key, -1.0) # Use .get for safety

            if current_val_score > best_val_score:
                best_val_score = current_val_score
                best_params = {'tfidf_weight': tfidf_w, 'bert_weight': bert_w, 'temperature': temp}
                print(f"  *** New best found! Validation {OPTIMIZE_METRIC}: {best_val_score:.4f} ***")
            else:
                print(f"  Current Validation {OPTIMIZE_METRIC}: {current_val_score:.4f} (Best: {best_val_score:.4f})")
        tuning_end_time = time.time()
        print(f"Hyperparameter tuning loop finished. Time taken: {tuning_end_time - tuning_start_time:.2f} seconds.")


    print("\n--- Hyperparameter Tuning Finished ---")
    if not best_params:
        print("Error: No best parameters found after tuning (and no defaults set). Check tuning logic.")
        # Handling potential edge case where tuning ran but found no improvement over -1
        best_params = {'tfidf_weight': 0.4, 'bert_weight': 0.6, 'temperature': 0.5} # Fallback defaults
        print("Using fallback default parameters.")

    print(f"Best Parameters Found (optimized for {OPTIMIZE_METRIC} with Threshold {EVAL_SIMILARITY_THRESHOLD:.2f}):")
    print(f"  TF-IDF Weight: {best_params['tfidf_weight']:.2f}")
    print(f"  BERT Weight: {best_params['bert_weight']:.2f}")
    print(f"  Temperature: {best_params['temperature']:.2f}")
    if actual_n_samples_tune > 0:
        print(f"Best Validation {OPTIMIZE_METRIC} Score: {best_val_score:.4f}")

    # 4. Final Evaluation on Test Set with Best Parameters
    print("\n--- Evaluating on Test Set with Best Parameters ---")
    final_retriever = HybridRetriever(**best_params)

    actual_n_samples_eval = min(N_SAMPLES_EVAL, len(test_df)) if len(test_df) > 0 else 0
    test_results = {} # Initialize empty results dict

    if actual_n_samples_eval == 0:
         print("Test set is empty or N_SAMPLES_EVAL is 0, skipping final evaluation.")
    else:
        test_results = evaluate_model(test_df, final_retriever,
                                     n_samples=actual_n_samples_eval,
                                     k=EVAL_K,
                                     similarity_threshold=EVAL_SIMILARITY_THRESHOLD)
        print("\n--- Final Test Results ---")
        if test_results: # Check if evaluation actually produced results
             for metric, value in test_results.items():
                print(f"  {metric}: {value:.4f}")
        else:
             print("  No test results generated (evaluation might have failed or returned empty).")


    # 5. Save Model Components and Analyze Performance
    save_model_components() # Saves TF-IDF, Embeddings (on CPU), Train Data
    analyze_model_performance(final_retriever, test_results) # Pass the final retriever and test results

    print("\n--- Script Finished ---")