# Guide d'équipe : qui fait quoi, comment, et quand c'est « fini »

Projet commun **NLP × Explainable AI** (PGE4, aivancity) : *Detecting Fake News with NLP: Building,
Evaluating and Auditing a Misinformation Classifier*.

Ce guide se lit **avec le dépôt ouvert à côté**. Il explique le projet, ce que chacun doit produire,
dans quels fichiers, avec quels réglages, et comment savoir qu'une tâche est terminée.

| Rôle | Nom | Bloc |
|---|---|---|
| **Personne A** | Ali SIDIBE | Données, prétraitement, baselines classiques, LIME |
| **Personne B** | ABDOURAMANE Issa | BiLSTM + GloVe, DistilBERT, bonus LLM, XAI des modèles boîte noire |
| **Personne C** | Vakaramoko DIOMANDE | Évaluation, robustesse, analyse d'erreurs, ELI5, notebook XAI |

---

## Sommaire

1. [Le projet en une page](#1-le-projet-en-une-page)
2. [Les données](#2-les-données)
3. [Conventions communes (à lire par tous)](#3-conventions-communes-à-lire-par-tous)
4. [Personne A : Ali SIDIBE](#4-personne-a--ali-sidibe)
5. [Personne B : ABDOURAMANE Issa](#5-personne-b--abdouramane-issa)
6. [Personne C : Vakaramoko DIOMANDE](#6-personne-c--vakaramoko-diomande)
7. [Dépendances et planning](#7-dépendances-et-planning)
8. [Livrables, notation et soutenance](#8-livrables-notation-et-soutenance)
9. [Pièges connus](#9-pièges-connus)
10. [Checklist finale](#10-checklist-finale)

---

## 1. Le projet en une page

**Ce qu'on construit :** un classifieur qui dit si une déclaration ou un article est vrai ou faux.

**Ce qu'on doit prouver :** un score élevé ne veut pas dire que le modèle *comprend* la véracité.
Il peut s'appuyer sur des **raccourcis** : le style (majuscules, ponctuation), le sujet, l'orateur,
ou des marques de la source (par exemple « (Reuters) » au début des vrais articles). La partie XAI
sert à **détecter ces raccourcis**.

**La logique en 3 temps :**

```
CONSTRUIRE (A1-A5)  ->  ÉVALUER (A6-A7)  ->  AUDITER (B1-B2)
modèles de plus en      scores, robustesse,     LIME, ELI5 : sur quoi le
plus complexes          erreurs, généralisation modèle s'appuie-t-il vraiment ?
```

**Les modèles, du plus simple au plus complexe :**

| Niveau | Modèle | Responsable |
|---|---|---|
| 0 | Classe majoritaire (baseline triviale) | A |
| 1 | TF-IDF + LogReg / SVM linéaire / Naive Bayes | A |
| 2 | BiLSTM + GloVe | B |
| 3 | DistilBERT fine-tuné | B |
| Bonus | LLM en zero-shot / few-shot | B |

Pour chaque niveau, on doit répondre à la question : **est-ce que le gain vaut le coût ?**
(temps d'entraînement, temps d'inférence, taille du modèle).

---

## 2. Les données

Rien n'est mis sur GitHub. **Chacun lance une seule fois `notebooks/00_download_data.ipynb`** :
il télécharge LIAR (site de l'auteur) et ISOT (Kaggle, via `kagglehub`, sans compte), les range dans
`data/raw/` et vérifie le nombre de lignes. Options dans la 1re cellule : WELFake et GloVe (pour B).

### 2.1 LIAR (obligatoire, jeu principal)

- **Contenu :** environ 12 800 déclarations politiques courtes (une phrase), annotées par PolitiFact.
- **Source :** archive officielle `liar_dataset.zip` de William Yang Wang (UCSB), téléchargée par le notebook 00.
- **Lecture :** `sep="\t"`, `header=None`, `quoting=csv.QUOTE_NONE` et `dtype={"label": str}`
  (sinon pandas peut lire `true` / `false` comme des booléens). Voir la fonction `read_liar` du notebook 00.
- **Fichiers :** `train.tsv` (10 269), `valid.tsv` (1 284), `test.tsv` (1 283). **On garde ce split officiel.**
- **Colonnes (TSV sans en-tête, 14 colonnes) :**

| # | Colonne | Exemple / remarque |
|---|---|---|
| 1 | id | `2635.json` |
| 2 | label | `pants-fire`, `false`, `barely-true`, `half-true`, `mostly-true`, `true` |
| 3 | statement | le texte à classer |
| 4 | subject | `economy,jobs` |
| 5 | speaker | `barack-obama` |
| 6 | job title | |
| 7 | state | |
| 8 | party | `democrat`, `republican`… |
| 9-13 | credit history | 5 compteurs : barely-true, false, half-true, mostly-true, pants-fire |
| 14 | context | lieu ou support de la déclaration |

- **Version binaire (à justifier dans le rapport) :** on propose
  `{pants-fire, false, barely-true}` → **faux (0)** et `{half-true, mostly-true, true}` → **vrai (1)**.
  C'est le découpage le plus courant ; l'écrire noir sur blanc et montrer la nouvelle répartition des classes.
- **On fait les deux :** 6 classes **et** binaire. Le binaire est obligatoire pour LIME (B1).

### 2.2 Jeu « articles » (obligatoire, généralisation) : ISOT par défaut

- **Contenu :** environ 44 000 articles (`True.csv` environ 21 000, `Fake.csv` environ 23 000),
  colonnes `title, text, subject, date`.
- **Source :** copie Kaggle « Fake and Real News Dataset » (`clmentbisaillon/fake-and-real-news-dataset`), téléchargée par le notebook 00.
- **Pas de split officiel :** A le construit (voir 4.1).
- **Alternative :** WELFake (`title, text, label`). Vérifier la convention du label (0/1) dans la
  documentation avant de l'utiliser.
- **Décision d'équipe :** on prend **ISOT** sauf si A trouve un problème bloquant pendant l'exploration.

### 2.3 Ce qu'il ne faut pas oublier

- La colonne `subject` d'ISOT **n'a pas les mêmes valeurs** pour les vrais et les faux articles :
  l'utiliser reviendrait à donner la réponse au modèle. **Ne pas l'utiliser comme feature.**
- Les vrais articles ISOT commencent souvent par `VILLE (Reuters) -` : c'est **l'artefact principal**
  à montrer, puis à retirer (voir A2 et A6).

---

## 3. Conventions communes (à lire par tous)

### 3.1 Organisation du dépôt

```
data/raw/            fichiers téléchargés (ignorés par git)
data/processed/      splits nettoyés produits par A (ignorés par git)
notebooks/           un notebook par étape, sorties gardées
src/                 code partagé, importé par les notebooks
results/             tableaux de résultats (CSV, versionnés)
results/predictions/ prédictions de chaque modèle (CSV, versionnés)
figures/             graphiques pour les slides (PNG)
docs/                ce guide
```

**Notebooks prévus :**

| Notebook | Responsable |
|---|---|
| `00_download_data.ipynb` | déjà prêt : à lancer une fois par chacun |
| `01_exploration.ipynb` | A |
| `02_baselines.ipynb` | A |
| `03_bilstm_glove.ipynb` | B |
| `04_transformer.ipynb` | B |
| `04b_llm_bonus.ipynb` | B |
| `05_evaluation.ipynb` | C |
| `06_xai.ipynb` | C (assemble les parties XAI de A et B) |

Dans chaque notebook, la première cellule contient :

```python
import sys; sys.path.append("..")
from src.config import set_seed, SEED, DATA_RAW, DATA_PROCESSED, RESULTS, FIGURES
set_seed()
```

### 3.2 Seed

**Une seule seed pour tout le projet : `SEED = 42`** (dans `src/config.py`). Appeler `set_seed()` au début
de chaque notebook. Quand on répète une expérience sur plusieurs seeds (transformer, LIME), on utilise
`42, 43, 44` (et `45, 46` si 5 seeds), et on l'écrit dans le notebook.

### 3.3 Format des prédictions (très important pour C)

Chaque modèle, sur chaque jeu de test, écrit **un CSV** :

```
results/predictions/<dataset>_<setting>_<model>.csv
```

- `<dataset>` : `liar6`, `liar2` (binaire), `isot`
- `<setting>` (réglages utilisés par A dans `02_baselines`) :
  - `text` : texte seul ;
  - `textstrip` : texte sans les marques de source (ISOT, `strip_source=True`) ;
  - `textmeta` : texte + orateur, parti, État, sujet, **sans** historique (LIAR, réglage de référence) ;
  - `textmetahist` : texte + métadonnées **avec** historique (LIAR, **contient la fuite du label**) ;
  - `meta` / `metahist` : métadonnées seules, sans / avec historique (LIAR).
- `<model>` : `majority`, `tfidf_lr`, `tfidf_svm`, `tfidf_nb`, `tfidf_char_lr` (et `_svm`, `_nb`), `lr` / `svm` (métadonnées seules),
  `bilstm_glove`, `distilbert`, `llm_zeroshot`, `llm_fewshot`

Exemple : `results/predictions/liar2_text_tfidf_lr.csv`

**Colonnes obligatoires :**

| Colonne | Contenu |
|---|---|
| `id` | identifiant de l'exemple (l'`id` de LIAR, ou l'index du split ISOT) |
| `y_true` | label réel (entier) |
| `y_pred` | label prédit (entier) |
| `proba_0`, `proba_1`, … | probabilité de chaque classe (une colonne par classe) |

Pour un SVM linéaire sans probabilité, on écrit le score de décision : `score_1` en binaire, `score_0` … `score_5`
en 6 classes (c'est ce que fait `02_baselines`). **C : le code d'évaluation doit accepter `proba_*` ou `score_*`.**

Une fonction commune `save_predictions(df, dataset, setting, model)` sera ajoutée dans `src/utils.py`
(par C, au début), pour que tout le monde écrive exactement le même format.

### 3.4 Format des métriques

Tous les scores vont dans **un seul fichier** `results/metrics.csv`, une ligne par
(jeu de données, réglage, modèle, seed) :

```
dataset, setting, model, seed, accuracy, macro_f1, f1_class_0, f1_class_1, ..., roc_auc,
train_time_s, infer_time_s, n_params
```

C écrit la fonction `compute_metrics(...)` dans `src/evaluate.py`. A et B l'utilisent pour remplir leurs lignes.

**Métrique principale : macro-F1.** Les classes ne sont pas équilibrées (surtout en 6 classes) :
l'accuracy favoriserait la classe majoritaire. Le justifier dans la présentation.

### 3.5 Git

1. Toujours partir d'un `main` à jour :
   ```
   git checkout main
   git pull
   git checkout -b <type>/<sujet>
   ```
   Exemples de noms de branche : `data/liar-loader`, `model/bilstm`, `eval/robustness`, `xai/lime`.
2. Ajouter **seulement les fichiers voulus** (jamais `git add .`) :
   ```
   git add notebooks/02_baselines.ipynb src/data.py results/metrics.csv
   git commit -m "Baselines TF-IDF on LIAR (text and text+meta)"
   git push -u origin <branche>
   ```
3. Ouvrir une **Pull Request** sur GitHub. **Un autre membre la relit** avant le merge. Relire une PR,
   c'est aussi apprendre la partie de l'autre pour l'oral.
4. **Jamais** de données, d'embeddings (GloVe) ni de modèles entraînés sur GitHub : le `.gitignore` les bloque déjà.
5. Des commits **petits et fréquents**, avec un message clair. La note individuelle tient compte de l'historique.

### 3.6 Environnement

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch s'installe à part, depuis pytorch.org, avec la version CUDA de sa machine. Les modèles lourds
(DistilBERT) tournent chez B, qui a un GPU. Colab est une alternative.

### 3.7 Modèles entraînés

`models/` n'est pas sur GitHub. Pour récupérer les modèles de A (`tfidf_lr_liar2.joblib`, etc., utilisés par
LIME, ELI5 et la robustesse), relancer `02_baselines.ipynb` : c'est rapide, car les hyperparamètres trouvés sont
gardés dans `results/best_params.json` (`RETUNE = False`).

**Tailles des données, pour vérifier son installation :** `python -m src.data` doit afficher LIAR 10 269 / 1 284 / 1 283
et ISOT 27 045 / 5 796 / 5 796 (après déduplication).

---

## 4. Personne A : Ali SIDIBE

**Bloc :** données, exploration, prétraitement, baselines classiques, LIME, importance des métadonnées.
**Tout le monde dépend de ta partie 4.1 : c'est la première chose à livrer.**

### 4.1 Chargement et split des données (`src/data.py`) : **priorité n° 1**

Fonctions à écrire :

```python
load_liar(split="train", binary=False)    # -> DataFrame avec les 14 colonnes nommées + label entier
load_isot()                               # -> DataFrame (title, text, date, label) + split train/valid/test
```

- **LIAR :** lire les 3 TSV, nommer les colonnes (tableau 2.1), encoder le label
  (6 classes : 0 = pants-fire … 5 = true ; binaire : mapping 2.1).
- **ISOT :**
  1. Concaténer `True.csv` (label 1) et `Fake.csv` (label 0).
  2. Supprimer les textes vides.
  3. **Dédupliquer AVANT de splitter** : doublons exacts sur `text` (et sur `title + text`), puis noter combien
     d'articles ont été retirés.
  4. Split **stratifié 70 / 15 / 15** avec `SEED`.
  5. Sauver les ids de chaque split dans `data/processed/isot_split.csv` pour que tout le monde ait
     exactement le même découpage. **Ce fichier est versionné** (il ne contient que des identifiants) :
     `load_isot()` le relit au lieu de refaire le split.
- Vérifier : aucun texte du test n'apparaît dans le train (après normalisation des espaces et de la casse).

**Fini quand :** `from src.data import load_liar, load_isot` marche pour tous les membres, que les tailles
des splits sont affichées et que la PR est mergée.

### 4.2 A1 : exploration (`01_exploration.ipynb`)

Pour **LIAR et ISOT** :

- **Répartition des classes :** comptes et pourcentages, en 6 classes et en binaire.
- **Longueur des textes :** en mots et en caractères (histogramme par classe).
- **Vocabulaire :** taille, mots les plus fréquents par classe.
- **Données manquantes et doublons :** valeurs manquantes, doublons exacts, **quasi-doublons**
  (par exemple TF-IDF + similarité cosinus > 0,9, sur un échantillon si c'est trop long).
- **Répartitions disponibles :** `subject`, `speaker`, `party` (LIAR) ; `subject` et `date` (ISOT).
  **Les vrais et les faux articles ISOT ont-ils les mêmes dates ?**
- **Biais et artefacts (la partie la plus importante) :** pour chaque classe, mesurer :
  - la proportion de textes qui contiennent « Reuters », « (Reuters) » ou un motif `VILLE (Reuters) -` ;
  - la proportion de MAJUSCULES, de `!`, de `?`, d'URL, de mentions `@`, de « via », « Featured image » ;
  - les premiers mots les plus fréquents de chaque classe (ex. : « WASHINGTON (Reuters) » contre autre chose).

  → Un tableau **« artefacts suspects »** avec, pour chacun, la fréquence dans chaque classe.

**Livrables :** le notebook, 3 à 5 figures dans `figures/` (répartition des classes, longueurs, artefacts),
et le tableau des artefacts dans `results/artifacts.csv`.

### 4.3 A2 : prétraitement et ablations (`src/preprocess.py`)

Écrire une fonction configurable :

```python
preprocess(text, lower=True, remove_urls=True, remove_numbers=False,
           remove_punct=False, remove_stopwords=False, lemmatize=False,
           strip_source=False)   # strip_source : retire "VILLE (Reuters) -" et marques de source
```

**Ablation obligatoire :** avec le **même modèle** (TF-IDF + LogReg), on change **une option à la fois**
et on note le macro-F1 sur la **validation** :

| Variante | LIAR binaire | ISOT |
|---|---|---|
| Texte brut | | |
| + minuscules | | |
| + suppression des URL / nombres | | |
| + suppression de la ponctuation | | |
| + suppression des stopwords | | |
| + lemmatisation | | |
| + `strip_source` (ISOT) | | |

**À commenter :** dans ce projet, **le « bruit » peut être un signal**. Par exemple, la ponctuation et les
majuscules aident peut-être à détecter les faux articles. Si enlever quelque chose fait baisser le score,
c'est peut-être un **raccourci** que le modèle utilisait : le noter pour C et pour l'XAI.

**Livrables :** `src/preprocess.py`, tableau `results/ablation_preprocessing.csv`, et le **choix final de
prétraitement** écrit clairement en haut de `02_baselines.ipynb` (B et C réutilisent ce choix).

### 4.4 A3 : baselines classiques (`02_baselines.ipynb`)

**Représentations :**
- TF-IDF sur les **mots**, avec n-grammes (1, 2) ;
- TF-IDF sur les **caractères**, avec n-grammes (2, 5), `analyzer="char_wb"`. Elle sert à C pour
  l'analyse au niveau des caractères.

**Classifieurs (au moins 2, on en fait 3) :** `LogisticRegression`, `LinearSVC`, `MultinomialNB`.

**Réglage des hyperparamètres :**
- `GridSearchCV` avec **validation croisée stratifiée à 5 plis, sur le train uniquement** ;
- grilles : `C` dans [0.01, 0.1, 1, 10] (LogReg, SVM), `alpha` dans [0.1, 0.5, 1] (NB), `min_df` dans [1, 2, 5],
  `max_features` dans [None, 50 000] ;
- `scoring="f1_macro"`, `class_weight="balanced"` pour LogReg et SVM ;
- le test n'est utilisé **qu'une fois**, à la fin.

**Baseline triviale :** `DummyClassifier(strategy="most_frequent")` sur chaque jeu.

**Texte seul vs texte + métadonnées (LIAR, obligatoire) :**
- Construire un `ColumnTransformer` :
  - TF-IDF sur `statement` ;
  - OneHot sur `speaker`, `party`, `state` et `subject` (ce dernier découpé sur les virgules) ;
  - les 5 compteurs d'historique de crédibilité, standardisés.
- Comparer **4 réglages :** texte seul, texte + métadonnées **sans** historique, texte + métadonnées
  **avec** historique, métadonnées seules.
- **Garder le pipeline sklearn complet** (préprocesseur + modèle) : il sert pour la PermutationImportance (4.6).

**Livrables :**
- les CSV de prédictions au format 3.3, pour **tous** les modèles et réglages, sur `liar6`, `liar2` et `isot` ;
- les lignes correspondantes dans `results/metrics.csv` ;
- le **meilleur modèle TF-IDF + LogReg sur LIAR binaire**, sauvé dans `models/tfidf_lr_liar2.joblib`
  (il sert pour B1, pour C et pour ELI5) ;
- les hyperparamètres retenus, écrits dans le notebook.

### 4.5 B1 : exercice LIME (section de `06_xai.ipynb`, ou `06a_lime.ipynb` que C intégrera)

**Question : LIME est-il fiable sur un modèle qu'on sait déjà expliquer exactement ?**
Modèle : TF-IDF (mots) + LogReg sur **LIAR binaire**.

1. **Explication exacte.** Pour une phrase, la contribution d'un mot = `coef_[mot] × valeur_tfidf(mot)`.
   Les 6 mots de plus grande contribution (en valeur absolue) forment la **vérité de référence**.
2. **Choix des exemples.** 10 phrases du test : **5 bien classées et 5 mal classées**, avec les **deux classes
   représentées** dans chaque groupe. Fixer la sélection (seed) et sauver les ids.
3. **LIME.** Faire tourner `LimeTextExplainer` sur chaque phrase, avec `num_features=6`, `num_samples=2000`
   et `random_state=42`. **Afficher le texte surligné pour 2 exemples** dans le notebook
   (`exp.show_in_notebook(text=True)`).
4. **Stabilité.**
   - Relancer LIME sur les 10 phrases avec **5 seeds** (42 à 46).
   - Pour chaque phrase, compter combien des **5 premiers mots** restent les mêmes dans tous les runs.
   - Recommencer avec `num_samples=500`.
5. **Accord avec la méthode exacte.** Pour chaque phrase, mesurer le recouvrement entre le top 5 de LIME et
   le top 5 exact (nombre de mots en commun sur 5).
6. **Tableau final :**

| id | bien classé ? | recouvrement LIME/exact (2000) | stabilité top 5 (2000) | stabilité top 5 (500) |
|---|---|---|---|---|

7. **Paragraphe d'interprétation**, qui répond aux **3 questions du sujet** :
   - LIME trouve-t-il les mêmes mots importants que la méthode exacte ?
   - Est-il moins fiable avec moins d'échantillons ?
   - Les mots importants parlent-ils de **véracité**, ou bien de **sujet, de style ou de l'orateur** ?

### 4.6 PermutationImportance sur les métadonnées (section de `06_xai.ipynb`)

Sur le pipeline **texte + métadonnées** (4.4), **sur la validation** :

- permuter **une colonne d'origine à la fois** : `statement`, `speaker`, `party`, `subject`, et le **groupe des
  5 compteurs d'historique** (les permuter ensemble) ;
- mesurer la baisse de macro-F1, sur **10 répétitions** ;
- outil : `eli5.sklearn.PermutationImportance`, demandé par le sujet. Si ELI5 pose problème,
  `sklearn.inspection.permutation_importance` fait la même chose ; dans ce cas, le dire.

**À discuter :** si l'historique de crédibilité domine tout, le modèle prédit **« qui parle »**, pas **« ce qui
est dit »**. De plus, dans LIAR, les compteurs d'historique **peuvent inclure la déclaration elle-même** :
c'est une **fuite du label**. Le vérifier (par exemple : l'historique du speaker a-t-il +1 dans la catégorie
du label ?) et conclure.

**Livrables :** un graphique `figures/permutation_importance_liar.png` et un paragraphe de discussion.

---

## 5. Personne B : ABDOURAMANE Issa

**Bloc :** modèles neuronaux (BiLSTM + GloVe, DistilBERT), bonus LLM, XAI des modèles boîte noire.
On démarre dès que `src/data.py` (A) est mergé. En attendant, préparer le code sur un petit échantillon.

### 5.1 A4 : BiLSTM + GloVe (`03_bilstm_glove.ipynb`)

Base : le TP6 (LSTM + GloVe sur les tweets).

- **Embeddings :** GloVe pré-entraîné. Pour ISOT (articles), `glove-wiki-gigaword-300` convient mieux que
  `glove-twitter-200`, et l'un ou l'autre convient pour LIAR. **Justifier le choix.**
- **Tokenisation :** celle choisie par A en A2 (minuscules, sans URL…), avec un vocabulaire construit
  **sur le train seulement**.
- **Mots hors vocabulaire :**
  - index 0 = padding, index 1 = `<UNK>` ;
  - les mots du train absents de GloVe reçoivent un petit vecteur aléatoire ;
  - **mesurer et reporter le taux de mots hors vocabulaire** (part des tokens du test inconnus de GloVe).
- **Modèle :**
  - `nn.Embedding` initialisé avec GloVe ;
  - BiLSTM (1 ou 2 couches, `hidden=128`), qu'on combine en concaténant le dernier état des deux directions,
    ou avec un max-pooling ;
  - dropout 0,3, puis une couche linéaire et la loss `CrossEntropy` (avec des poids de classe pour LIAR 6 classes).
- **Longueur maximale :** LIAR 64 tokens (les déclarations sont courtes : le vérifier avec le percentile 95
  mesuré par A) ; ISOT 400 tokens.
- **Expérience obligatoire : embeddings figés vs fine-tunés** (`freeze=True` / `False`). Comparer le
  macro-F1 et le surapprentissage (courbes train / val).
- **Entraînement :**
  - Adam, `lr=1e-3` ;
  - early stopping sur le macro-F1 de validation (patience 3), 20 époques maximum ;
  - 3 seeds (42, 43, 44), en reportant la moyenne ± l'écart-type.

**Livrables :**
- les prédictions au format 3.3 (`bilstm_glove`, avec la meilleure variante, figée ou fine-tunée, indiquée) ;
- les lignes dans `results/metrics.csv`, avec le temps d'entraînement, le temps d'inférence et le nombre
  de paramètres ;
- les courbes d'apprentissage dans `figures/`.

### 5.2 A5 : DistilBERT fine-tuné (`04_transformer.ipynb`, entraînement possible via `src/train_transformer.py`)

- **Modèle :** `distilbert-base-uncased`, avec `AutoModelForSequenceClassification`.
- **Hyperparamètres à documenter et justifier** (tableau dans le notebook) :

| Paramètre | Valeur proposée | Justification |
|---|---|---|
| learning rate | 2e-5 (essayer 3e-5, 5e-5) | plage recommandée pour le fine-tuning de BERT |
| batch size | 16 (LIAR), 8 à 16 (ISOT) | mémoire GPU |
| époques | 4 maximum, avec early stopping (patience 2, sur le macro-F1 de validation) | les transformers surapprennent vite |
| longueur max | 128 (LIAR), 512 (ISOT) | percentile 95 des longueurs en tokens |
| warmup | 10 % des pas | stabilité du début d'entraînement |
| weight decay | 0,01 | standard |
| seeds | 42, 43, 44 | variance entre runs |

- **Textes longs (ISOT, obligatoire à justifier) :** comparer au moins 2 stratégies :
  1. **Troncature** : les 512 premiers tokens.
  2. **Head + tail** : les 128 premiers et les 382 derniers tokens.
  3. (Optionnel) **Découpage en chunks** de 512 tokens, avec moyenne des probabilités.

  **Attention :** la troncature garde le début de l'article, donc le `VILLE (Reuters) -`. Faire aussi tourner
  la meilleure stratégie sur le texte **avec `strip_source`** (A2) pour mesurer la dépendance à l'artefact.
- **Jeux :** `liar2`, `liar6` et `isot`.

**Livrables :**
- les prédictions au format 3.3 (`distilbert`) ;
- les métriques, avec les temps et le nombre de paramètres ;
- les meilleurs checkpoints dans `models/` (non versionné) ;
- le tableau des hyperparamètres dans le notebook.

### 5.3 Bonus : LLM en zero-shot / few-shot (`04b_llm_bonus.ipynb`)

**Seul bonus du sujet :** comparer DistilBERT à un LLM qui n'a pas été entraîné sur nos données, en
discutant **coût et fiabilité**.

- **Échantillon :** 300 phrases du **test LIAR binaire**, stratifiées (les ids sont sauvés).
- **LLM :** un modèle ouvert local via `transformers` (par exemple un modèle instruct de 1 à 8 milliards de
  paramètres qui tient sur le GPU), ou une API si on en a une. Noter le nom exact et la version.
- **Prompts :**
  - *Zero-shot :* « Is the following political statement true or false? Answer with one word: TRUE or FALSE.
    Statement: … »
  - *Few-shot :* le même prompt avec **4 exemples du train** (2 vrais, 2 faux) placés avant.
  - Température 0 (sorties reproductibles) ; toute réponse qui n'est pas TRUE / FALSE est comptée comme invalide.
- **Mesures :**
  - le macro-F1 sur les 300 phrases, comparé à **DistilBERT sur les mêmes 300 phrases** ;
  - le **taux de réponses invalides** ;
  - la **stabilité** : relancer 2 fois avec une température de 0,7 et mesurer le % de réponses qui changent ;
  - le **coût** : temps par phrase, et coût en € si c'est une API.
- **Discussion :** le LLM « sait » peut-être des choses sur certaines déclarations connues (connaissances
  externes), ce qui rend la comparaison inégale. Il peut aussi avoir vu PolitiFact pendant son
  entraînement : c'est une **contamination**.

**Livrables :** les prédictions `liar2_text_llm_zeroshot.csv` et `..._llm_fewshot.csv` (proba vide si
indisponible), le tableau coût / score / fiabilité, et une slide.

### 5.4 XAI des modèles boîte noire (section de `06_xai.ipynb`, à coordonner avec C)

- **Outil :** `eli5.lime.TextExplainer` (surrogate LIME) sur **DistilBERT** (ou le BiLSTM), avec les
  **mêmes exemples** que C utilise pour `show_prediction` (au moins 10).
- Écrire une fonction `predict_proba(list_of_texts) -> np.array` qui enveloppe le modèle (tokenizer + softmax).
- Pour chaque exemple, faire `te.fit(text, predict_proba)`, puis lire **`te.metrics_`** :
  `mean_KL_divergence` (plus c'est bas, mieux c'est) et `score` (accord du surrogate, plus c'est haut, mieux c'est).
- **Seuil de fidélité :** proposer par exemple `score ≥ 0,80` **et** `mean_KL_divergence ≤ 0,05`.
  **Justifier** ce seuil, par exemple en regardant la distribution des scores obtenus. Les explications
  sous le seuil sont **signalées ou écartées**, et on dit combien.
- **Niveau caractère :** sur quelques articles ISOT, utiliser `TextExplainer(char_based=True)` pour voir si la
  ponctuation, les majuscules ou « (Reuters) » ressortent. À faire avec C (voir 6.4).

**Livrables :** le tableau de fidélité (`results/fidelity_textexplainer.csv`) et 2 ou 3 explications
affichées dans le notebook.

---

## 6. Personne C : Vakaramoko DIOMANDE

**Bloc :** évaluation, robustesse, analyse d'erreurs, discussion, ELI5, assemblage du notebook XAI.
Au début, en attendant les modèles : écrire les outils communs (6.1) et préparer les tests de robustesse
sur la baseline de A.

### 6.1 Outils communs (`src/evaluate.py`, `src/utils.py`) : à faire en premier

```python
save_predictions(df, dataset, setting, model)      # écrit le CSV au format 3.3
compute_metrics(y_true, y_pred, proba=None)         # accuracy, macro-F1, F1 par classe,
                                                    # precision/recall, ROC-AUC et PR-AUC (binaire)
append_metrics(row_dict)                            # ajoute une ligne à results/metrics.csv
plot_confusion(y_true, y_pred, labels, path)        # matrice de confusion normalisée par ligne
```

**Fini quand :** A et B peuvent les importer. Prévenir l'équipe dès que c'est mergé.

### 6.2 A6 : évaluation rigoureuse (`05_evaluation.ipynb`)

**a) Tableau général.** À partir de `results/metrics.csv` : un tableau par jeu, avec les modèles en lignes et
accuracy, macro-F1, F1 par classe, ROC-AUC / PR-AUC (binaire) en colonnes. Le **justifier** : macro-F1
comme métrique principale.

**b) Matrices de confusion** du meilleur modèle de chaque niveau, sur `liar6`, `liar2` et `isot`
(dans `figures/`). En 6 classes, regarder si les erreurs se font **entre classes voisines**
(par exemple half-true contre mostly-true).

**c) Généralisation entre jeux (obligatoire pour la note « généralisation ») :**
- entraîner sur LIAR binaire et tester sur ISOT, puis l'inverse (avec TF-IDF + LogReg ; avec DistilBERT
  si B a le temps) ;
- s'attendre à une **forte chute** : la mesurer et l'expliquer, ce qui se relie à la comparaison des
  mots clés en ELI5 (6.4).

**d) Tests de robustesse.** Pour chaque perturbation, mesurer **la baisse de macro-F1** et le
**taux de prédictions qui changent** (flip rate), au minimum sur TF-IDF + LogReg, BiLSTM et DistilBERT :

| Perturbation | Comment | Jeux |
|---|---|---|
| Fautes de frappe | inverser ou supprimer des caractères dans 5 % puis 10 % des mots | les deux |
| Négation | insérer « not » après le premier verbe auxiliaire (is → is not…), sur 50 phrases | LIAR |
| Paraphrase | 30 phrases réécrites à la main (ou avec un LLM, puis vérifiées) en gardant le sens | LIAR |
| Retrait des artefacts de source | supprimer `VILLE (Reuters) -`, « Reuters », « via », « Featured image » | ISOT |
| Mise en forme | tout en minuscules, et suppression de la ponctuation `!` et `?` | ISOT |

**Ce qu'on veut montrer :**
- si **retirer « (Reuters) »** fait s'effondrer le score sur ISOT, le modèle avait appris la source, pas la véracité ;
- si **la négation ne change pas la prédiction**, le modèle ne lit pas le sens.

**e) Analyse qualitative des erreurs (au moins 30 exemples).**
- Prendre au moins **30 erreurs** du meilleur modèle, des deux jeux et des deux sens (faux positifs et faux
  négatifs), en incluant des **erreurs très confiantes** (proba > 0,9).
- Les **catégoriser à la main** dans `results/error_analysis.csv` (colonnes
  `id, dataset, texte, y_true, y_pred, proba, catégorie, commentaire`). Catégories du sujet :

| Catégorie | Exemple de signe |
|---|---|
| Ambiguïté | la déclaration est à moitié vraie |
| Sarcasme / satire | ton ironique, titre satirique |
| Contexte manquant | « il a dit ça hier », chiffre sans période |
| Besoin de connaissances externes | vérifier un chiffre précis demande une source |
| Erreur d'annotation | le label semble faux |
| Raccourci du modèle | prédiction guidée par le style, la source ou le sujet |

- Faire un **comptage par catégorie**, puis écrire un paragraphe : **qu'est-ce qui peut se résoudre avec le
  texte seul, et qu'est-ce qui ne le peut pas ?**
- Garder ces ids : ils servent aussi pour les explications locales en ELI5 (6.4).

### 6.3 A7 : discussion (section finale de `05_evaluation.ipynb` + slides)

- **Tableau coût / performance**, un modèle par ligne : macro-F1, temps d'entraînement, temps d'inférence
  pour 1000 textes, nombre de paramètres, matériel. **Est-ce que DistilBERT vaut le coût face à TF-IDF ?**
- **Limites du texte seul :** vérifier un fait demande des sources externes, les affirmations évoluent dans
  le temps, et les jeux couvrent une période et des thèmes précis.
- **Éthique :**
  - **faux positifs** : du contenu légitime étiqueté « faux », donc un risque de censure ;
  - **faux négatifs** : de la désinformation qui passe ;
  - **biais d'annotation** (PolitiFact choisit quelles déclarations vérifier) ;
  - **double usage** (apprendre à contourner le détecteur).

### 6.4 B2 : exercices ELI5 (`06_xai.ipynb`)

Modèles : ceux de A (TF-IDF + LogReg, TF-IDF + SVM, mots et caractères), sauvés dans `models/`.

1. **Poids globaux.**
   - `eli5.show_weights(model, vec=vectorizer, top=20)` sur le **meilleur modèle linéaire**, pour LIAR binaire
     et ISOT : les **20 features les plus positives et les 20 plus négatives par classe**, en mots et en
     caractères.
   - **Classer à la main** chaque feature du top dans une catégorie : **véracité**, **style**, **sujet** ou
     **artefact de source**.
   - Donner **la proportion de chaque catégorie** dans un tableau et un graphique. C'est une des slides clés.
2. **Comparaison entre modèles.** Comparer le top 20 de **LogReg et SVM** entraînés sur les mêmes features :
   quels mots sont **stables** dans les deux (intersection, Jaccard) et lesquels ne le sont pas ? Les features
   stables sont plus crédibles.
3. **Explications locales.**
   - `eli5.show_prediction(model, doc, vec=vectorizer)` sur **au moins 10 exemples du test** : des
     prédictions justes, des **erreurs très confiantes**, et des exemples de l'analyse d'erreurs (6.2 e).
   - Commenter : **les mots surlignés ont-ils du sens pour un humain ?**
4. **Modèles boîte noire.** Fait par B (5.4) sur les **mêmes exemples** : intégrer ses résultats et le
   tableau de fidélité.
5. **Raccourcis au niveau des caractères.** Avec B : `TextExplainer(char_based=True)` sur quelques
   exemples (surtout ISOT), pour trouver la ponctuation, les majuscules ou la mise en forme que les mots ne
   montrent pas.
6. **Métadonnées.** Intégrer la PermutationImportance de A (4.6).
7. **Comparaison entre jeux.** `show_weights` sur le modèle LIAR et sur le modèle ISOT : les top features
   sont-elles les mêmes ? Utiliser cette comparaison pour **expliquer la chute de performance** du test
   croisé (6.2 c).

### 6.5 Assemblage du notebook XAI (`06_xai.ipynb`) : livrable obligatoire

Le sujet demande **un notebook XAI dédié, avec les sorties gardées**, qui contient :
- les classements globaux des features ;
- les exemples expliqués ;
- les résultats après masquage des raccourcis (shortcut masking) ;
- les tableaux de **fidélité** et de **stabilité**.

Structure proposée :

```
1. Introduction : les questions de l'audit
2. B1 LIME vs méthode exacte (A)
3. ELI5 : poids globaux et catégories (C)
4. ELI5 : comparaison LogReg vs SVM (C)
5. ELI5 : explications locales (C)
6. Modèles boîte noire : TextExplainer + fidélité (B)
7. Raccourcis au niveau des caractères (B + C)
8. Métadonnées : PermutationImportance (A)
9. Comparaison LIAR vs ISOT (C)
10. Masquage des raccourcis : scores avant / après retrait des artefacts (A2 + A6)
11. Conclusion de l'audit
```

**Exécuter le notebook en entier avant le rendu** (Kernel → Restart & Run All) et **garder les sorties**.

---

## 7. Dépendances et planning

### 7.1 Qui attend qui

```
A : src/data.py ──┬──> A : exploration, ablations, baselines ──> A : LIME, PermutationImportance
                  │                       │
                  ├──> B : BiLSTM, DistilBERT, LLM ──┐
                  │                                  ├──> C : évaluation complète, ELI5, notebook XAI
C : src/evaluate.py ────────────────────────────────┘
```

- **Bloquant n° 1 :** `src/data.py` (A) et `src/evaluate.py` (C). À livrer **en premier**.
- **Bloquant n° 2 :** le modèle TF-IDF + LogReg LIAR binaire (A). Il sert à LIME, à ELI5 et aux tests de robustesse.
- Les prédictions de B arrivent ensuite. C peut tout préparer sur la baseline de A en attendant.

### 7.2 Planning par phases (à caler sur la date de soutenance)

| Phase | A (Ali) | B (Issa) | C (Vakaramoko) |
|---|---|---|---|
| **1. Fondations** | `src/data.py`, splits, exploration | environnement GPU, GloVe téléchargé, squelettes BiLSTM / DistilBERT sur un échantillon | `src/evaluate.py`, `src/utils.py`, scripts de perturbation |
| **2. Modèles** | ablations, baselines, texte vs métadonnées | BiLSTM (figé vs fine-tuné), DistilBERT (LIAR puis ISOT) | évaluation des baselines, test croisé, robustesse sur TF-IDF |
| **3. Audit** | LIME (B1), PermutationImportance | bonus LLM, TextExplainer + fidélité | ELI5 complet, 30 erreurs, robustesse sur tous les modèles |
| **4. Synthèse** | slides de sa partie | slides de sa partie | assemblage du notebook XAI, discussion A7, slides de sa partie |
| **5. Répétition** | tous : répétition orale, questions croisées | tous | tous |

---

## 8. Livrables, notation et soutenance

### 8.1 Livrables

- **Dépôt GitHub :**
  - code propre et reproductible ;
  - README (installation, exécution, résultats principaux) ;
  - `requirements.txt` ;
  - seeds fixées ;
  - **commits de chaque membre**.
- **Notebook XAI** avec les sorties gardées (6.5).
- **Slides pour la soutenance :** démarche, résultats, analyse critique, **contributions individuelles**.

### 8.2 Barème (proposition du sujet)

| Critère | Points | Principalement porté par |
|---|---|---|
| Qualité du pipeline NLP et rigueur expérimentale | 5 | A, B |
| Analyse d'erreurs, généralisation, discussion critique | 2 | C |
| Partie XAI | 5 | C, avec A (LIME) et B (boîte noire) |
| Qualité du code et reproductibilité (Git) | 2 | tous |
| Soutenance (clarté, réponses aux questions, répartition) | 6 | tous |

La note individuelle peut être ajustée selon les **commits** et les **réponses aux questions**.

### 8.3 Soutenance : 15 min de présentation, puis 10 min de questions individuelles

**Proposition de déroulé :**

| Temps | Contenu | Qui |
|---|---|---|
| 1 min 30 | Problème, question centrale, les deux jeux de données | A |
| 2 min 30 | Exploration, artefacts trouvés, prétraitement, baselines, texte vs métadonnées | A |
| 3 min | BiLSTM, DistilBERT, textes longs, bonus LLM, coût vs gain | B |
| 3 min | Évaluation : tableau, robustesse, test croisé, analyse d'erreurs | C |
| 4 min | Audit XAI : LIME (A), ELI5 et raccourcis (C), boîte noire et fidélité (B) | A, C, B |
| 1 min | Conclusion : ce que le texte seul peut et ne peut pas faire, éthique, contributions | B |

**Chacun doit pouvoir répondre sur tout le projet.** Avant la soutenance, chacun explique sa partie aux deux
autres. Questions probables :
- Pourquoi le macro-F1 ?
- Comment évitez-vous les fuites de données ?
- Pourquoi DistilBERT plutôt que BERT ?
- Qu'est-ce que LIME, et pourquoi n'est-il pas stable ?
- Quelle différence entre LIME et SHAP ?
- Qu'est-ce que la fidélité d'un surrogate ?
- Pourquoi le score chute-t-il d'un jeu à l'autre ?

---

## 9. Pièges connus

1. **ISOT est « trop facile » (environ 99 %).** C'est attendu et c'est le cœur du sujet : le prouver
   (artefacts, XAI), puis montrer le score après le retrait des artefacts.
2. **La colonne `subject` d'ISOT trahit le label.** Ne pas l'utiliser comme feature.
3. **Les compteurs d'historique de LIAR** peuvent contenir le label de la déclaration : c'est une fuite à
   vérifier et à discuter (4.6).
4. **Dédupliquer avant de splitter** pour ISOT, sinon des copies du test se retrouvent dans le train.
5. **Ne régler les hyperparamètres que sur le train ou la validation.** Le test sert **une seule fois**.
6. **ELI5** n'est plus très maintenu et peut ne pas fonctionner avec les versions récentes de scikit-learn.
   **Tester l'installation dès la phase 1.** Si ça casse, essayer une version plus ancienne de scikit-learn
   dans un environnement séparé, et l'écrire dans le README.
7. **LIME est aléatoire :** toujours fixer `random_state`, et noter `num_samples`.
8. **Chiffres arrondis :** reporter la moyenne ± l'écart-type sur les seeds quand c'est possible, et ne pas
   conclure sur des écarts plus petits que l'écart-type.
9. **Garder les sorties des notebooks** (le notebook XAI surtout). Ne pas les vider avant de commit.

---

## 10. Checklist finale

**Personne A (Ali)**
- [ ] `src/data.py` : LIAR (6 classes + binaire) et ISOT (dédupliqué, split sauvé)
- [ ] `01_exploration.ipynb` + figures + `results/artifacts.csv`
- [ ] `src/preprocess.py` + `results/ablation_preprocessing.csv`
- [ ] `02_baselines.ipynb` : classe majoritaire, LogReg, SVM, NB, mots et caractères, réglage par validation croisée
- [ ] Texte seul vs texte + métadonnées (4 réglages)
- [ ] Prédictions au format commun + lignes dans `metrics.csv`
- [ ] B1 LIME : 10 exemples, 2 affichés, stabilité sur 5 seeds × 2000 / 500, recouvrement avec la méthode exacte, paragraphe
- [ ] PermutationImportance sur les métadonnées + discussion de la fuite

**Personne B (Issa)**
- [ ] `03_bilstm_glove.ipynb` : taux de mots hors vocabulaire, figé vs fine-tuné, 3 seeds
- [ ] `04_transformer.ipynb` : tableau des hyperparamètres, LIAR et ISOT, troncature vs head + tail, test avec `strip_source`
- [ ] `04b_llm_bonus.ipynb` : zero-shot et few-shot, invalides, stabilité, coût
- [ ] Prédictions + métriques (avec temps et nombre de paramètres)
- [ ] TextExplainer sur la boîte noire + tableau de fidélité + seuil justifié

**Personne C (Vakaramoko)**
- [ ] `src/evaluate.py`, `src/utils.py`
- [ ] `05_evaluation.ipynb` : tableaux, matrices de confusion, test croisé, robustesse (5 perturbations)
- [ ] `results/error_analysis.csv` : au moins 30 erreurs catégorisées + paragraphe
- [ ] Discussion A7 : coût / performance, limites, éthique
- [ ] ELI5 : poids globaux + catégories, LogReg vs SVM, au moins 10 explications locales, caractères, LIAR vs ISOT
- [ ] `06_xai.ipynb` assemblé, exécuté en entier, sorties gardées

**Tous**
- [ ] README complété avec les résultats principaux
- [ ] Chacun a des commits et des PR relues
- [ ] Slides : démarche, résultats, analyse critique, contributions individuelles
- [ ] Une répétition complète + des questions croisées
