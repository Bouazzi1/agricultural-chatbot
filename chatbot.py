# coding: utf-8
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util
import torch
import joblib
from typing import Tuple, Dict, Optional
import json
import os
import time
from scipy.sparse import load_npz # For loading the sparse matrix

# --- Configuration (MUST match paths used in the training script) ---
MODEL_DIR = '.' # Directory where components are saved
# !! Vérifiez que ces noms correspondent EXACTEMENT à ceux sauvegardés par votre dernier script d'entraînement !!
TRAIN_DATA_PATH = os.path.join(MODEL_DIR, 'train_data_final.csv')
TFIDF_VECTORIZER_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer_final.joblib')
TFIDF_MATRIX_PATH = os.path.join(MODEL_DIR, 'train_tfidf_final.npz') # Utilise .npz
BERT_EMBEDDINGS_PATH = os.path.join(MODEL_DIR, 'train_bert_embeddings_final.pt')
PERFORMANCE_METRICS_PATH = os.path.join(MODEL_DIR, 'performance_metrics_final.json')
# --- Fin Configuration ---

# --- Configuration du Device ---
# Préférer CPU pour l'inférence simple sauf si un GPU est disponible et configuré
device = 'cpu'
# Décommenter pour essayer le GPU si disponible :
# if torch.cuda.is_available(): device = 'cuda'
# elif torch.backends.mps.is_available(): device = 'mps'
print(f"Utilisation du device : {device}")
# ---

# --- Classe HybridRetriever (Adaptée pour l'inférence) ---
class HybridRetriever:
    def __init__(self,
                 tfidf_vectorizer: TfidfVectorizer,
                 train_tfidf_matrix, # Devrait être une matrice sparse
                 bert_model: SentenceTransformer,
                 train_bert_embeddings: torch.Tensor,
                 train_df: pd.DataFrame, # Nécessaire pour récupérer la réponse
                 tfidf_weight: float,
                 bert_weight: float,
                 temperature: float): # Température pour la logique de classement

        if not (0 <= tfidf_weight <= 1 and 0 <= bert_weight <= 1 and abs(tfidf_weight + bert_weight - 1.0) < 1e-6):
             raise ValueError("Les poids doivent être entre 0 et 1 et sommer à 1.")
        if temperature <= 0: raise ValueError("La température doit être positive.")

        self.tfidf_vectorizer = tfidf_vectorizer
        self.train_tfidf_matrix = train_tfidf_matrix
        self.bert_model = bert_model
        # Mettre les embeddings sur le bon device pour l'inférence
        self.train_bert_embeddings = train_bert_embeddings.to(device)
        self.train_df = train_df # Stocker le DataFrame
        self.tfidf_weight = tfidf_weight
        self.bert_weight = bert_weight
        self.temperature = temperature

        print("HybridRetriever initialisé.")
        print(f"  Poids TF-IDF : {self.tfidf_weight:.2f}")
        print(f"  Poids BERT : {self.bert_weight:.2f}")
        print(f"  Température (pour scaling classement) : {self.temperature:.2f}")

    def get_most_similar(self, query: str, n: int = 1) -> Tuple[Optional[int], Optional[float], Optional[str]]:
        """
        Trouve la question la plus similaire et retourne son index, score, et texte.

        Args:
            query (str): Question de l'utilisateur.
            n (int): Nombre de meilleurs résultats à considérer (typiquement 1).

        Returns:
            Tuple[Optional[int], Optional[float], Optional[str]]:
                - index: Index de la meilleure question dans train_df.
                - score: Score de similarité combiné non-normalisé du meilleur match.
                - matched_question: Texte de la meilleure question trouvée.
                Retourne (None, None, None) si pas de match ou erreur.
        """
        start_time = time.time()
        try:
            # 1. Similarité TF-IDF
            query_tfidf = self.tfidf_vectorizer.transform([query])
            tfidf_similarities = cosine_similarity(query_tfidf, self.train_tfidf_matrix).flatten()

            # 2. Similarité BERT
            query_bert = self.bert_model.encode(
                [query], normalize_embeddings=True, convert_to_tensor=True, device=device
            )
            bert_similarities_tensor = util.pytorch_cos_sim(query_bert, self.train_bert_embeddings)[0]
            bert_similarities = bert_similarities_tensor.cpu().numpy()

            # 3. Score Combiné Non-Normalisé (pour la confiance affichée)
            unscaled_combined_similarities = (self.tfidf_weight * tfidf_similarities +
                                              self.bert_weight * bert_similarities)

            # 4. Score de Classement (utilisant potentiellement la température)
            # Répliquer la logique du training pour la cohérence du classement
            if abs(self.temperature - 1.0) > 1e-6:
                if self.tfidf_weight > 0: scaled_tfidf = self._apply_temperature_scaling(tfidf_similarities)
                else: scaled_tfidf = np.zeros_like(tfidf_similarities)
                if self.bert_weight > 0: scaled_bert = self._apply_temperature_scaling(bert_similarities)
                else: scaled_bert = np.zeros_like(bert_similarities)
                ranking_scores = (self.tfidf_weight * scaled_tfidf + self.bert_weight * scaled_bert)
            else:
                ranking_scores = unscaled_combined_similarities

            # 5. Obtenir le Top N basé sur le Score de Classement
            if n <= 0: return None, None, None
            if n == 1:
                 best_idx = np.argmax(ranking_scores)
                 top_indices = np.array([best_idx]) if ranking_scores.size > 0 else np.array([])
            elif n < len(ranking_scores) // 10 :
                 top_indices_unsorted = np.argpartition(ranking_scores, -n)[-n:]
                 top_indices = top_indices_unsorted[np.argsort(ranking_scores[top_indices_unsorted])][::-1]
            else:
                 top_indices = ranking_scores.argsort()[-n:][::-1]

            # 6. Retourner les informations du meilleur match
            if len(top_indices) > 0:
                best_match_index = top_indices[0]
                # Score de confiance = score combiné *non-normalisé* du meilleur match
                best_match_score = unscaled_combined_similarities[best_match_index]
                matched_question = self.train_df.iloc[best_match_index]['processed_questions']
                end_time = time.time()
                print(f"  (Temps recherche similarité : {end_time - start_time:.3f}s)")
                return best_match_index, best_match_score, matched_question
            else:
                print("  (Aucun index correspondant trouvé)")
                return None, None, None

        except Exception as e:
            print(f"Erreur durant la recherche de similarité : {e}")
            return None, None, None

    # Mise à l'échelle par température (utilisée si temp != 1 pour le classement)
    def _apply_temperature_scaling(self, similarities: np.ndarray) -> np.ndarray:
        clipped = np.clip(similarities / self.temperature, -20, 20)
        exp_sim = np.exp(clipped)
        return exp_sim / (np.sum(exp_sim) + 1e-9) # Normalisation sur tout le dataset


# --- Fonctions de Chargement ---
def load_hyperparameters(path: str) -> Dict:
    """Charge les hyperparamètres depuis le fichier JSON."""
    print(f"Chargement des hyperparamètres depuis {path}...")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier d'hyperparamètres non trouvé : {path}")
    try:
        with open(path, 'r', encoding='utf-8') as f:
            params = json.load(f)
        # Vérifier les paramètres requis pour le retriever
        required_params = ['tfidf_weight', 'bert_weight', 'temperature', 'bert_model_name']
        if not all(p in params for p in required_params):
            raise ValueError(f"Paramètres requis manquants dans {path}: {required_params}")
        print("Hyperparamètres chargés.")
        return params
    except Exception as e:
        print(f"Erreur lors du chargement des hyperparamètres : {e}")
        raise

def load_components(params: Dict) -> Tuple:
    """Charge tous les composants nécessaires du modèle."""
    print("\nChargement des composants du modèle...")
    start_load = time.time()
    loaded_components = {}
    try:
        # Charger Vectoriseur TF-IDF
        print(f"  Chargement Vectoriseur TF-IDF : {TFIDF_VECTORIZER_PATH}")
        if not os.path.exists(TFIDF_VECTORIZER_PATH): raise FileNotFoundError(TFIDF_VECTORIZER_PATH)
        loaded_components['tfidf_vectorizer'] = joblib.load(TFIDF_VECTORIZER_PATH)

        # Charger Matrice TF-IDF (Sparse .npz)
        print(f"  Chargement Matrice TF-IDF : {TFIDF_MATRIX_PATH}")
        if not os.path.exists(TFIDF_MATRIX_PATH): raise FileNotFoundError(TFIDF_MATRIX_PATH)
        loaded_components['train_tfidf_matrix'] = load_npz(TFIDF_MATRIX_PATH)

        # Charger Modèle BERT
        bert_model_name = params['bert_model_name']
        print(f"  Chargement Modèle BERT ({bert_model_name}) vers {device}...")
        loaded_components['bert_model'] = SentenceTransformer(bert_model_name, device=device)

        # Charger Embeddings BERT
        print(f"  Chargement Embeddings BERT : {BERT_EMBEDDINGS_PATH}")
        if not os.path.exists(BERT_EMBEDDINGS_PATH): raise FileNotFoundError(BERT_EMBEDDINGS_PATH)
        try: # Essayer de charger directement sur le device cible
             loaded_components['train_bert_embeddings'] = torch.load(BERT_EMBEDDINGS_PATH, map_location=device)
        except Exception: # Si échec (ex: modèle sauvegardé sur GPU, chargé sur CPU), charger sur CPU puis déplacer
             print(f"    Chargement direct sur {device} échoué, chargement sur CPU puis transfert...")
             loaded_components['train_bert_embeddings'] = torch.load(BERT_EMBEDDINGS_PATH, map_location='cpu').to(device)

        # Charger Données d'Entraînement (pour lookup des réponses)
        print(f"  Chargement Données d'Entraînement : {TRAIN_DATA_PATH}")
        if not os.path.exists(TRAIN_DATA_PATH): raise FileNotFoundError(TRAIN_DATA_PATH)
        # Charger uniquement les colonnes nécessaires
        loaded_components['train_df'] = pd.read_csv(TRAIN_DATA_PATH, usecols=['processed_questions', 'processed_answers'])
        loaded_components['train_df'] = loaded_components['train_df'].reset_index(drop=True)

        end_load = time.time()
        print(f"Composants chargés avec succès. Temps pris : {end_load - start_load:.2f} secondes.")

        # Retourner dans l'ordre attendu par l'initialiseur du Retriever
        return (loaded_components['tfidf_vectorizer'], loaded_components['train_tfidf_matrix'],
                loaded_components['bert_model'], loaded_components['train_bert_embeddings'],
                loaded_components['train_df'])

    except FileNotFoundError as fnf_error:
        print(f"\nERREUR : Fichier composant non trouvé - {fnf_error}")
        print("Vérifiez que les chemins dans la section CONFIGURATION sont corrects et que les fichiers existent.")
        raise SystemExit(1) # Quitter si un composant essentiel manque
    except Exception as e:
        print(f"\nERREUR lors du chargement des composants : {e}")
        raise SystemExit(1)


# --- Fonction Principale du Chat ---
def run_chat():
    try:
        # 1. Charger Hyperparamètres
        hyperparams = load_hyperparameters(PERFORMANCE_METRICS_PATH)

        # 2. Charger Composants du Modèle
        tfidf_vectorizer, train_tfidf_matrix, bert_model, train_bert_embeddings, train_df = load_components(hyperparams)

        # 3. Initialiser le Retriever
        retriever = HybridRetriever(
            tfidf_vectorizer=tfidf_vectorizer,
            train_tfidf_matrix=train_tfidf_matrix,
            bert_model=bert_model,
            train_bert_embeddings=train_bert_embeddings,
            train_df=train_df, # Passer le dataframe pour lookup
            tfidf_weight=hyperparams['tfidf_weight'],
            bert_weight=hyperparams['bert_weight'],
            temperature=hyperparams['temperature']
        )

        print("\n--- Chatbot Agricole Initialisé ---")
        print("Posez une question ! Tapez 'quit' ou 'exit' pour terminer.")

        # 4. Boucle de Chat
        while True:
            try:
                query = input("\nVous : ")
                if query.lower() in ['quit', 'exit', 'q']:
                    print("Bot : Au revoir !")
                    break
                if not query.strip(): # Ignorer entrée vide
                    continue

                # 5. Obtenir la question la plus similaire
                best_match_index, best_match_score, matched_question = retriever.get_most_similar(query, n=1)

                # 6. Récupérer et afficher la réponse
                if best_match_index is not None:
                    answer = train_df.iloc[best_match_index]['processed_answers']
                    print(f"\nBot : {answer}")
                    # Afficher optionnellement la confiance et la question matchée
                    print(f"  (Score de confiance : {best_match_score:.4f})")
                    print(f"  (Question correspondante : '{matched_question}')")
                else:
                    # Message si aucune réponse pertinente n'est trouvée
                    print("\nBot : Désolé, je n'ai pas trouvé de réponse pertinente.")

            except KeyboardInterrupt: # Permettre Ctrl+C pour quitter
                 print("\nBot : Au revoir !")
                 break
            except Exception as loop_error:
                 print(f"\nUne erreur est survenue dans la boucle de chat : {loop_error}")
                 # Décider s'il faut continuer ou arrêter
                 # break


    except SystemExit: # Gérer les erreurs de chargement qui provoquent SystemExit
         print("Arrêt du programme suite à une erreur de chargement.")
    except Exception as main_error:
        print(f"\n--- ERREUR FATALE ---")
        print(f"Impossible d'initialiser ou de lancer le chatbot : {main_error}")
        print("Vérifiez que tous les fichiers composants existent au bon endroit :")
        print(f"  - {TRAIN_DATA_PATH}")
        print(f"  - {TFIDF_VECTORIZER_PATH}")
        print(f"  - {TFIDF_MATRIX_PATH} (doit être .npz)")
        print(f"  - {BERT_EMBEDDINGS_PATH}")
        print(f"  - {PERFORMANCE_METRICS_PATH}")


if __name__ == "__main__":
    run_chat()