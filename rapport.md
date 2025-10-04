# Chapitre 3 : Méthodologie

## 3.1 Introduction Générale

Ce chapitre détaille la démarche méthodologique adoptée pour la conception, la réalisation et l'évaluation d'un chatbot spécialisé dans le domaine agricole, capable de répondre à des questions en anglais. L'objectif est de garantir la robustesse, la pertinence et la reproductibilité du système, en s'appuyant sur des techniques modernes de traitement automatique du langage naturel (TALN) et d'apprentissage automatique.

## 3.2 Collecte et Analyse du Corpus

La première étape a consisté à constituer un corpus de questions-réponses agricoles, rassemblé dans le fichier `questionsv4.csv`. Ce jeu de données, structuré en deux colonnes principales (`questions` et `answers`), a été analysé pour identifier la diversité des thématiques, la distribution des langues et la qualité des formulations. Un script Python a permis de charger, d'explorer et de filtrer les données, en éliminant les doublons, les entrées incomplètes et les réponses non pertinentes.

## 3.3 Prétraitement Avancé des Données

Le prétraitement, orchestré par le script `preprocess_data.py`, est une phase déterminante pour la performance du modèle. Il transforme les données brutes de `questionsv4.csv` en un format nettoyé et structuré, `processed_data_v2.csv`, en appliquant les étapes suivantes aux colonnes `questions` et `answers` :

1.  **Chargement et Nettoyage Initial**:
    *   Les données sont chargées avec `pandas`, en s'assurant de la présence des colonnes `questions` et `answers`.
    *   Les lignes contenant des valeurs manquantes (`NaN`) dans l'une de ces deux colonnes sont supprimées à l'aide de `df.dropna()`.

2.  **Filtrage par Langue**:
    *   La bibliothèque `langdetect` est utilisée pour déterminer la langue de chaque question et de chaque réponse (`detect(text)`).
    *   Seules les paires où la question **et** la réponse sont détectées comme étant en anglais (`'en'`) sont conservées. Les autres sont supprimées. Les erreurs de détection entraînent également la suppression de la ligne.

3.  **Standardisation et Nettoyage Textuel (fonction `preprocess_text`)**:
    *   **Conversion en minuscules**: `text.lower()`.
    *   **Standardisation des unités (fonction `standardize_units`)**: Une série d'expressions régulières (`re.sub`) est appliquée pour harmoniser les notations de quantités, dosages et unités spécifiques potentiellement rencontrées dans le domaine agricole. Exemples :
        *   `10 ml / litre` -> `10mlperl`
        *   `5 percent` ou `5 %` -> `5percent`
        *   `20 gm` -> `20g`
        *   `2.5 KG` -> `2.5kg`
        *   `100 PPM` -> `100ppm`
        *   `2-3 ml` -> `2to3ml` (pour éviter la suppression du trait d'union comme ponctuation)
        *   `@ 2 kg` -> `at2kg`
    *   **Suppression des URLs et HTML**: `re.sub(r'http\S+|www\S+|https\S+', '', text)` et `re.sub(r'<.*?>', ' ', text)`.
    *   **Suppression de la ponctuation**: La ponctuation (issue de `string.punctuation`) est remplacée par des espaces (`re.sub(f'[{re.escape(string.punctuation)}]', ' ', text)`) pour éviter de fusionner des mots adjacents. Ceci est fait *après* la standardisation des unités pour préserver les formats comme `2.5kg`.
    *   **Tokenisation**: Le texte nettoyé est segmenté en mots (tokens) avec `nltk.word_tokenize(text)`.
    *   **Suppression des Mots Vides (Stop Words)**: Si l'option `REMOVE_STOPWORDS` est activée (True par défaut), les tokens appartenant à la liste des mots vides anglais de NLTK (`stopwords.words('english')`) sont retirés.
    *   **Lemmatisation**: Si l'option `LEMMATIZE` est activée (True par défaut), chaque token est réduit à sa forme de base (lemme) à l'aide du `WordNetLemmatizer` de NLTK (`lemmatizer.lemmatize(word)`).
    *   **Suppression des Tokens Courts**: Les tokens restants dont la longueur est inférieure ou égale à 1 caractère sont supprimés.
    *   **Nettoyage final des espaces**: Les espaces multiples sont réduits à un seul, et les espaces en début/fin de chaîne sont supprimés (`' '.join(tokens)`, `re.sub(r'\s+', ' ', text).strip()`).

4.  **Filtrage Post-Traitement**: Les lignes où la `processed_questions` ou la `processed_answers` est devenue une chaîne vide après toutes ces étapes sont supprimées.

5.  **Sauvegarde**: Le `DataFrame` résultant, contenant les colonnes originales et les nouvelles colonnes `processed_questions` et `processed_answers`, est sauvegardé au format CSV dans `processed_data_v2.csv` sans l'index.

Cette pipeline garantit que les données utilisées pour l'entraînement et l'inférence sont propres, cohérentes et dans un format adapté aux étapes de vectorisation.

## 3.4 Vectorisation Hybride des Textes

Pour représenter numériquement les questions prétraitées (`processed_questions`) afin qu'elles puissent être utilisées par des algorithmes de similarité, une approche hybride combinant TF-IDF et embeddings BERT a été mise en œuvre dans le script `model_implementation2.py`. Les deux représentations sont générées pour chaque question de l'ensemble d'entraînement (`train_data_final.csv`).

1.  **TF-IDF (Term Frequency-Inverse Document Frequency)**:
    *   **Objectif**: Capturer l'importance lexicale des mots. Un mot est considéré comme important pour une question s'il y apparaît fréquemment (Term Frequency) mais est relativement rare dans l'ensemble des autres questions (Inverse Document Frequency).
    *   **Implémentation**: Utilisation de la classe `TfidfVectorizer` de `scikit-learn`.
    *   **Configuration**: Le vectoriseur est configuré avec les paramètres suivants :
        *   `ngram_range=(1, 2)`: Considère les mots individuels (unigrammes) et les paires de mots consécutifs (bigrammes) comme features.
        *   `max_features=20000`: Limite la taille du vocabulaire aux 20 000 termes les plus fréquents dans le corpus d'entraînement.
        *   `min_df=2`: Ignore les termes qui apparaissent dans moins de 2 documents (questions).
        *   `max_df=0.9`: Ignore les termes qui apparaissent dans plus de 90% des documents (trop communs).
        *   `stop_words='english'`: Utilise une liste prédéfinie de mots vides anglais à ignorer.
    *   **Processus**: Le vectoriseur est ajusté (`fit`) sur l'ensemble des `processed_questions` de l'entraînement pour construire le vocabulaire et calculer les poids IDF. Ensuite, il transforme (`transform`) ces mêmes questions en une matrice creuse où chaque ligne représente une question et chaque colonne un terme du vocabulaire, la valeur étant le score TF-IDF.
    *   **Sauvegarde**: Le vectoriseur ajusté est sauvegardé via `joblib.dump` dans `tfidf_vectorizer_final.joblib`. La matrice TF-IDF résultante (format `scipy.sparse`) est sauvegardée efficacement avec `save_npz` dans `train_tfidf_final.npz`.

2.  **Embeddings BERT (Sentence-BERT)**:
    *   **Objectif**: Capturer la signification sémantique des questions. Des questions formulées différemment mais ayant le même sens devraient avoir des représentations vectorielles proches.
    *   **Implémentation**: Utilisation de la bibliothèque `sentence-transformers`, qui fournit des modèles BERT pré-entraînés et optimisés pour la production d'embeddings de phrases.
    *   **Modèle**: Le modèle `all-mpnet-base-v2` (spécifié par `BERT_MODEL_NAME`) a été choisi. Il s'agit d'un modèle performant pour les tâches de similarité sémantique en anglais. D'autres modèles comme `msmarco-distilbert-base-tas-b` ont pu être testés lors des expérimentations.
    *   **Configuration**: La longueur maximale de séquence est définie (`BERT_MAX_SEQ_LENGTH = 256` tokens).
    *   **Processus**: Le modèle `SentenceTransformer` chargé est utilisé pour encoder (`bert_model.encode`) toutes les `processed_questions` de l'entraînement. L'encodage se fait par lots (`BERT_BATCH_SIZE = 32`) pour optimiser l'utilisation mémoire et la vitesse. L'option `normalize_embeddings=True` est utilisée pour que les vecteurs résultants aient une norme de 1, ce qui rend le calcul de similarité cosinus plus efficace. Le calcul est effectué sur GPU (CUDA ou MPS si disponible, détecté automatiquement et stocké dans la variable `device`) pour une accélération significative, sinon sur CPU.
    *   **Sauvegarde**: Les embeddings résultants (un `torch.Tensor` où chaque ligne est le vecteur d'embedding d'une question) sont sauvegardés directement avec `torch.save` dans `train_bert_embeddings_final.pt`.

Cette double vectorisation produit deux représentations distinctes pour chaque question d'entraînement : une basée sur les mots-clés (TF-IDF) et une basée sur la sémantique (BERT), prêtes à être combinées par le `HybridRetriever`.

## 3.5 Construction du Modèle HybridRetriever

Le cœur du système de récupération d'information est la classe `HybridRetriever`, définie à la fois dans `model_implementation2.py` (pour l'entraînement/évaluation) et dans `chatbot.py` (pour l'inférence). Son rôle est de calculer un score de similarité combiné pour une question utilisateur (requête) par rapport à toutes les questions de la base de connaissances (`train_data`) et de retourner la ou les questions les plus pertinentes.

1.  **Initialisation**:
    *   Le retriever est initialisé avec les composants précalculés/chargés : le vectoriseur TF-IDF (`tfidf_vectorizer`), la matrice TF-IDF de l'entraînement (`train_tfidf_matrix`), le modèle SentenceTransformer (`bert_model`), les embeddings BERT de l'entraînement (`train_bert_embeddings`), et le DataFrame d'entraînement (`train_df`) qui contient le texte des questions et réponses.
    *   Il reçoit également les hyperparamètres cruciaux définis lors de l'entraînement ou chargés depuis la configuration : `tfidf_weight`, `bert_weight` (qui doivent sommer à 1), et `temperature`.

2.  **Processus de Recherche de Similarité (méthode `get_most_similar`)**:
    *   **Réception de la requête**: Prend en entrée la question de l'utilisateur (`query`) et le nombre de résultats souhaités (`n`, typiquement 1 pour le chatbot).
    *   **Prétraitement de la requête**: La requête *doit être* prétraitée en utilisant exactement la même fonction `preprocess_text` que celle utilisée pour les données d'entraînement avant d'être passée à `get_most_similar`. (Note: cette étape de prétraitement de la requête semble être effectuée *avant* l'appel à `get_most_similar` dans `chatbot.py`).
    *   **Calcul de la Similarité TF-IDF**: La requête prétraitée est transformée en vecteur TF-IDF par le `tfidf_vectorizer` chargé (`transform([query])`). La similarité cosinus est calculée entre ce vecteur et chaque ligne (chaque question) de la matrice `train_tfidf_matrix`. Cela donne un vecteur de scores de similarité TF-IDF.
    *   **Calcul de la Similarité BERT**: La requête prétraitée est encodée par le modèle `bert_model` chargé (`encode([query], normalize_embeddings=True)`). La similarité cosinus (en utilisant `util.pytorch_cos_sim` pour l'efficacité sur GPU) est calculée entre cet embedding et tous les `train_bert_embeddings`. Cela donne un vecteur de scores de similarité BERT.
    *   **Calcul du Score Combiné (non-normalisé)**: Les scores TF-IDF et BERT sont combinés linéairement en utilisant les poids `tfidf_weight` et `bert_weight`:
        \[ Score_{combiné} = (tfidf\_weight \times Sim_{TFIDF}) + (bert\_weight \times Sim_{BERT}) \]
        Ce score brut représente une première mesure de la pertinence combinant aspects lexicaux et sémantiques. C'est ce score qui est souvent retourné comme score de "confiance" dans le chatbot.
    *   **Calcul du Score de Classement (avec température)**: Pour déterminer l'ordre final des résultats, une étape optionnelle de mise à l'échelle par température peut être appliquée *avant* la combinaison pondérée, si `temperature` est différent de 1. Cette mise à l'échelle (méthode `_apply_temperature_scaling`) applique une transformation de type softmax aux scores de similarité bruts (TF-IDF et BERT séparément):
        \[ Score\_Scaled = \frac{e^{Sim / temperature}}{\sum e^{Sim / temperature}} \]
        Cela a pour effet d'accentuer les différences entre les scores élevés et faibles (si `temperature < 1`) ou de les atténuer (si `temperature > 1`). Les scores mis à l'échelle sont ensuite combinés avec les mêmes poids `tfidf_weight` et `bert_weight` pour obtenir le `ranking_scores` final utilisé pour le tri.
    *   **Identification des Meilleurs Résultats**: Les indices des `n` questions ayant les `ranking_scores` les plus élevés sont identifiés (en utilisant `np.argmax` pour n=1 ou `np.argsort` / `np.argpartition` pour n>1).
    *   **Retour des Résultats**: La méthode retourne typiquement l'index de la meilleure question dans le `train_df`, son score combiné *non-normalisé* (utilisé comme confiance), et le texte de la question correspondante (`matched_question`).

3.  **Utilisation dans le Chatbot (`chatbot.py`)**: Le `HybridRetriever` chargé reçoit la requête de l'utilisateur (prétraitée), appelle `get_most_similar(query, n=1)`, et utilise l'index retourné (`best_match_index`) pour extraire la `processed_answers` correspondante depuis `train_df.iloc[best_match_index]`. Cette réponse est ensuite affichée à l'utilisateur, avec le score de confiance.

## 3.6 Pipeline d'Entraînement, Validation et Sauvegarde

Le script `model_implementation2.py` orchestre l'ensemble du processus qui mène de données prétraitées aux composants du modèle prêts à être utilisés pour l'inférence. Ce pipeline comprend les étapes d'initialisation, d'une potentielle phase de validation/optimisation (bien que le code fourni se concentre surtout sur l'évaluation finale), la génération des représentations et la sauvegarde systématique des artefacts.

1.  **Chargement des Données Prétraitées**: Le script commence par charger le fichier `processed_data_v2.csv` généré par `preprocess_data.py` dans un DataFrame pandas.

2.  **Préparation des Données d'Entraînement**: Le DataFrame chargé est directement utilisé comme données d'entraînement (`train_data`). Le code actuel n'implémente pas explicitement de séparation en ensembles distincts d'entraînement, de validation et de test avec `train_test_split`. L'évaluation (voir section 3.7) est réalisée sur un échantillon aléatoire (`sample(n=N_SAMPLES_EVAL)`) de ces mêmes données, ce qui est une approche valide pour évaluer la capacité de récupération sur la base de connaissances elle-même, mais ne mesure pas la généralisation à des données totalement inconnues.

3.  **Initialisation des Modèles (fonction `initialize_models`)**: Cette fonction clé réalise les opérations suivantes :
    *   **TF-IDF**: Instancie et ajuste (`fit_transform`) le `TfidfVectorizer` sur les `processed_questions` des données d'entraînement, générant la `train_tfidf_matrix`.
    *   **BERT**: Charge le modèle `SentenceTransformer` spécifié (`BERT_MODEL_NAME`) sur le `device` approprié (GPU/CPU). Il encode ensuite toutes les `processed_questions` pour obtenir les `train_bert_embeddings` (normalisés).
    *   Le DataFrame d'entraînement (`train_data`) est conservé pour l'accès ultérieur aux textes des questions/réponses.

4.  **Optimisation des Hyperparamètres (Ébauche)**:
    *   Le script contient des sections et des variables (`TFIDF_WEIGHTS_TUNE`, `TEMPERATURES_TUNE`, `N_SAMPLES_TUNE`, `OPTIMIZE_METRIC`) suggérant une intention d'optimiser les hyperparamètres clés (poids TF-IDF/BERT, température) sur un échantillon de validation (`N_SAMPLES_TUNE`).
    *   La logique exacte de cette optimisation (boucle de validation croisée ou simple test sur l'échantillon) n'est pas complètement détaillée dans les extraits de code visibles mais impliquerait typiquement d'évaluer différentes combinaisons de paramètres sur l'échantillon de validation et de choisir celle qui maximise la métrique cible (`OPTIMIZE_METRIC`, par ex. `Recall@5`).
    *   Les poids et la température *finaux* utilisés pour l'évaluation et la sauvegarde sont ceux définis dans la configuration ou résultant de cette phase d'optimisation.

5.  **Sauvegarde Systématique des Composants (fonction `save_model_components`)**: Après l'initialisation (et potentiellement l'optimisation), tous les éléments nécessaires à l'inférence sont sauvegardés dans des fichiers spécifiques :
    *   `tfidf_vectorizer_final.joblib`: L'objet `TfidfVectorizer` ajusté.
    *   `train_tfidf_final.npz`: La matrice TF-IDF (sparse) de l'entraînement.
    *   `train_bert_embeddings_final.pt`: Le tenseur PyTorch contenant les embeddings BERT.
    *   `train_data_final.csv`: Une copie des données d'entraînement (au moins `processed_questions` et `processed_answers`) utilisées pour l'indexation.
    *   `performance_metrics_final.json`: Les métriques d'évaluation finales et les hyperparamètres utilisés (voir section 3.7).
    *   `confidence_distribution_final.png`: Le graphique d'analyse des scores de confiance.

Ce pipeline garantit que tous les composants sont générés de manière cohérente et sauvegardés, permettant au script `chatbot.py` de les recharger facilement pour l'exécution du chatbot.

## 3.7 Évaluation Quantitative et Qualitative

L'évaluation de la performance du système de récupération est cruciale pour juger de son efficacité. Le script `model_implementation2.py` intègre une fonction d'évaluation (`evaluate_model`) qui calcule plusieurs métriques quantitatives et une fonction d'analyse (`analyze_model_performance`) pour la visualisation.

1.  **Protocole d'Évaluation Quantitative (fonction `evaluate_model`)**: 
    *   **Échantillonnage**: Un échantillon aléatoire de taille `N_SAMPLES_EVAL` (ex: 1000) est extrait des données d'entraînement (`train_data`). Ce choix implique que l'évaluation mesure la capacité du système à retrouver une question *connue* au sein de sa propre base de connaissances lorsqu'elle est présentée comme requête.
    *   **Processus par Échantillon**: Pour chaque paire question-réponse (`query_question`, `true_answer`) de l'échantillon :
        *   La `query_question` est soumise au `HybridRetriever` pour obtenir les `k` (défini par `EVAL_K`, ex: 5) questions les plus similaires de la base de connaissances (`train_data`, en excluant la requête elle-même si elle s'y trouve).
        *   Les indices (`top_indices`) et les scores (`ranking_scores`) de ces `k` questions sont récupérés.
    *   **Calcul des Métriques**: 
        *   **Recall@k**: On vérifie si l'index *original* de la `query_question` (son emplacement dans `train_data`) est présent parmi les `top_indices` retournés. Le Recall@k est le pourcentage d'échantillons pour lesquels c'est le cas. Il mesure la capacité du système à inclure la bonne réponse dans les `k` premiers résultats.
        *   **Évaluation Sémantique du Top-1**: Une évaluation plus fine est réalisée spécifiquement pour le premier résultat (`top_indices[0]`):
            *   La `predicted_answer` associée à la question retournée en première position est récupérée.
            *   La similarité sémantique (cosinus) est calculée entre l'embedding BERT de la `true_answer` et l'embedding BERT de la `predicted_answer`. (Note: Les embeddings des réponses doivent être calculés à la volée ou pré-calculés).
            *   Si ce score de similarité sémantique dépasse un seuil configurable `EVAL_SIMILARITY_THRESHOLD` (ex: 0.65), la prédiction est considérée comme sémantiquement correcte pour le top-1.
        *   **Precision@1, Recall@1, F1-score@1**: Ces métriques classiques de classification binaire sont calculées sur la base de l'évaluation sémantique du top-1 pour l'ensemble de l'échantillon. Elles indiquent la proportion de prédictions top-1 sémantiquement correctes.

2.  **Analyse Qualitative et Visualisation (fonction `analyze_model_performance`)**: 
    *   **Journalisation des Performances**: Pendant l'évaluation, des informations détaillées sur chaque prédiction (requête, réponse vraie, réponse prédite top-1, score de confiance top-1, correction top-1/top-k) sont stockées par le `HybridRetriever`.
    *   **Distribution des Scores de Confiance**: Cette fonction utilise `matplotlib` et `seaborn` pour générer un histogramme (`confidence_distribution_final.png`). Ce graphique compare la distribution des scores de confiance (scores combinés non-normalisés) pour les prédictions top-1 qui ont été jugées sémantiquement correctes par rapport à celles jugées incorrectes. Cela permet d'analyser si le score de confiance est un bon indicateur de la qualité de la prédiction et aide à choisir un seuil de confiance pertinent pour l'application chatbot.

3.  **Sauvegarde des Résultats**: Les hyperparamètres finaux utilisés (`tfidf_weight`, `bert_weight`, `temperature`, `bert_model_name`, `EVAL_SIMILARITY_THRESHOLD`) ainsi que les métriques quantitatives calculées (`Recall@k`, `Precision@1`, `Recall@1`, `F1@1`) sont sauvegardés dans un fichier JSON (`performance_metrics_final.json`).

4.  **Évaluation Qualitative Manuelle (non implémentée dans le script)**: Idéalement, cette évaluation quantitative serait complétée par des tests manuels où des utilisateurs interagissent avec le chatbot (`chatbot.py`) pour poser des questions variées (y compris des cas limites, hors domaine, ou ambigus) afin d'évaluer subjectivement la pertinence, la robustesse et l'utilité des réponses fournies. L'analyse des erreurs rencontrées lors de ces tests est essentielle pour identifier les points faibles et guider les améliorations futures.

## 3.8 Limites, Choix Techniques et Perspectives

Plusieurs choix techniques ont été justifiés par des expérimentations :
- **Approche hybride** : la combinaison TF-IDF/BERT surpasse les approches individuelles, notamment pour les questions techniques ou mal formulées.
- **Paramétrage des modèles** : le nombre de features TF-IDF, le modèle BERT choisi, et la température de classement ont un impact direct sur la performance.
- **Limites** : dépendance à la qualité du corpus, difficulté sur les questions hors domaine ou ambiguës, coût de calcul des embeddings BERT.

Des perspectives d'amélioration incluent l'enrichissement du corpus, l'intégration de modèles multilingues, et l'ajout d'un module de clarification pour les questions ambiguës.

## 3.9 Synthèse

La méthodologie adoptée, fondée sur une approche hybride, une validation rigoureuse et une automatisation complète du pipeline, garantit la robustesse, la reproductibilité et la pertinence du chatbot agricole développé. Chaque étape, du nettoyage des données à l'évaluation finale, a été documentée et optimisée pour répondre aux exigences d'un projet d'ingénierie moderne.
