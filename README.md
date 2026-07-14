# Movie Recommendation System using Content-Based and Collaborative Filtering

An end-to-end Machine Learning Mini-Project suitable for a 3rd-year Artificial Intelligence and Machine Learning (AI & ML) curriculum.

---

## 1. Project Overview & Objectives
The objective of this project is to develop a hybrid movie recommendation system that suggests films to users based on their historical rating profiles, movie genre associations, plot descriptions, and keyword tags. Recommender systems are crucial in modern web platforms (e.g., Netflix, YouTube, Amazon) to address information overload and enhance user engagement.

This project implements:
1. **Content-Based Filtering (CBF):** Recommends items similar to movies a user has liked in the past by extracting semantic features from text using **TF-IDF Vectorization** and measuring similarity with **Cosine Similarity**.
2. **Collaborative Filtering (CF):** Predicts ratings for unrated movies by analyzing rating patterns. We implement:
   - **User-Based KNN (K-Nearest Neighbors):** Finds similar users and recommends items they rated highly. Incorporates user mean centering to neutralize rating scale bias.
   - **Item-Based KNN:** Recommends movies that have received similar rating vectors across the user base.
   - **Matrix Factorization (Funk SVD):** Decomposes the user-movie rating matrix into dense low-rank user/movie latent embedding matrices using **Stochastic Gradient Descent (SGD)**.
3. **Cold-Start Resolver:** Suggests top-rated movies in preferred genres using a **Bayesian Weighted Average** for new users with no history.
4. **Interactive Dashboard:** A premium dark glassmorphic web dashboard built using **Flask**, **HTML5/CSS3**, and **JavaScript** to visualize recommendations and model metrics.

---

## 2. Directory & Project Structure
```text
movie_recommender/
│
├── dataset/                     # Generated data files (CSV format)
│   ├── movies.csv               # Movie metadata (movieId, title, genres, description, keywords)
│   └── ratings.csv              # User interactions (userId, movieId, rating, timestamp)
│
├── model/                       # Serialized trained model artifacts
│   ├── tfidf_vectorizer.pkl     # Fitted TF-IDF Vectorizer
│   ├── tfidf_sim.pkl            # TF-IDF Cosine Similarity Matrix
│   ├── count_vectorizer.pkl     # Fitted Count Vectorizer
│   ├── count_sim.pkl            # Count Cosine Similarity Matrix
│   ├── svd_model.pkl            # Trained Funk SVD model weights
│   ├── knn_user_model.pkl       # Fitted User-Based KNN matrices
│   ├── knn_item_model.pkl       # Fitted Item-Based KNN matrices
│   ├── evaluation_metrics.json  # RMSE and MAE validation scores (JSON format)
│   └── evaluation_plots/        # Performance comparison bar charts
│       └── model_comparison.png
│
├── static/                      # Web assets
│   ├── css/
│   │   └── style.css            # Glassmorphic dark styling
│   ├── js/
│   │   └── app.js               # Autocomplete, tab toggle & AJAX fetch logic
│   └── plots/
│       └── model_comparison.png # Copy of evaluation plot for web dashboard
│
├── templates/
│   └── index.html               # Main dashboard UI HTML
│
├── collaborative.py             # Custom ML models (FunkSVD, KNN User & Item)
├── generate_dataset.py          # Script generating 50 movies & 100 structured user profiles
├── train.py                     # Training script: pre-computes TF-IDF & fits CF models
├── recommend.py                 # Core recommendation engine inference functions
├── evaluate.py                  # Evaluation console print utility (RMSE, MAE metrics)
├── predict.py                   # Command-line interface prediction tool
├── requirements.txt             # Python project dependencies
└── README.md                    # Project report and setup instructions
```

---

## 3. Dataset Explanation & Preprocessing
To enable 100% out-of-the-box offline operation without downloading large zip files, `generate_dataset.py` builds an enriched MovieLens-like dataset containing:
- **`dataset/movies.csv`:** Contains 50 movies spanning Sci-Fi, Action, Romance, Drama, Comedy, Crime, and Animation. Column features are:
  - `movieId` (Unique Integer ID)
  - `title` (Movie name)
  - `genres` (Pipe-separated categories, e.g., `Action|Adventure|Sci-Fi`)
  - `description` (Plot synopsis)
  - `keywords` (Key space-separated tags, e.g., `space galaxy alien team`)
- **`dataset/ratings.csv`:** Contains 2,250 rating records (scale 1.0 to 5.0) from 100 users.

### User taste profiles
To ensure collaborative filtering learns actual latent clusters, users are generated with specific taste profiles:
- **Profile 1 (Sci-Fi/Action lover):** Rates Action/Sci-Fi movies high (4.0-5.0 stars), Romance/Drama movies low (1.0-2.5 stars).
- **Profile 2 (Romance/Drama lover):** Rates Romance/Drama high, Action/Sci-Fi low.
- **Profile 3 (Animation/Family fan):** Rates Animation/Family high, Thrillers low.
- **Profile 4 (Crime/Thriller buff):** Rates Crime/Thrillers high, Animation low.
- **Profile 0 (General Cinephile):** Rates movies randomly across all genres.

### Preprocessing Pipeline (`train.py`)
1. **Handling Missing Values:** Missing fields are filled with empty strings.
2. **Text Cleaning:** Pipe separators (`|`) in genres are replaced by spaces. All fields (`genres`, `description`, `keywords`) are combined into a single text document (`combined_features`), stripped of punctuation, and lowercased.
3. **Removing Duplicates:** Duplicate movies based on titles are checked and dropped.
4. **Data Normalization:** Ratings are kept in their explicit boundaries $[1.0, 5.0]$. For User-KNN, user rating bias is removed by subtracting the user's mean rating during similarity calculations.

---

## 4. Algorithm & Mathematical Formulations

```mermaid
graph TD
    Input["Input Query (Movie or User)"] --> Select{"Choose Recommender Mode"}
    
    Select -->|Movie Title| Content["Content-Based (TF-IDF + Cosine Sim)"]
    Select -->|Movie Title| ItemCF["Item-Based Collaborative Filtering (KNN)"]
    Select -->|User ID| UserCF["User-Based Collaborative Filtering (SVD or KNN)"]
    Select -->|Preferred Genre| GenreCold["Cold-Start Recommender (Bayesian Weighted Average)"]
    
    Content --> Output1["Suggests movies with similar plot & genres"]
    ItemCF --> Output2["Suggests movies with similar rating patterns"]
    UserCF --> Output3["Predicts unrated movies based on user/neighborhood profiles"]
    GenreCold --> Output4["Suggests top-rated movies of selected genre"]
```

### 4.1 Content-Based Filtering
Convert the textual features into high-dimensional numerical vectors using **TF-IDF**:
$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$
- $\text{TF}(t, d)$ (Term Frequency): Relative frequency of term $t$ in combined movie document $d$.
- $\text{IDF}(t, D)$ (Inverse Document Frequency): $\log\left(\frac{1 + |D|}{1 + df(t)}\right) + 1$, where $|D|$ is total movies (50) and $df(t)$ is count of movies containing $t$.

Similarity between movies $i$ and $j$ is calculated using **Cosine Similarity**:
$$\text{Sim}_{\text{Content}}(i, j) = \cos(\theta) = \frac{\vec{V}_i \cdot \vec{V}_j}{\|\vec{V}_i\| \|\vec{V}_j\|}$$

### 4.2 Collaborative Filtering (User-Based KNN with Means)
Predicts rating $r_{u,i}$ for user $u$ on movie $i$. To adjust for user rating scale differences (e.g., critical users who average 3.0 vs. lenient users who average 4.5), ratings are mean-centered:
$$\hat{r}_{u,i} = \mu_u + \frac{\sum_{v \in N_i(u)} \text{sim}(u, v) \cdot (r_{v,i} - \mu_v)}{\sum_{v \in N_i(u)} |\text{sim}(u, v)|}$$
- $\mu_u, \mu_v$ represent user means.
- $N_i(u)$ represents user $u$'s neighbors who rated movie $i$.
- $\text{sim}(u,v)$ is the Cosine Similarity computed on mean-centered rating rows:
  $$\text{sim}(u, v) = \frac{\sum_{j} (r_{u,j} - \mu_u)(r_{v,j} - \mu_v)}{\sqrt{\sum_{j} (r_{u,j} - \mu_u)^2} \sqrt{\sum_{j} (r_{v,j} - \mu_v)^2}}$$

### 4.3 Collaborative Filtering (Item-Based KNN)
Predicts rating $r_{u,i}$ by taking a weighted average of ratings user $u$ gave to movies similar to $i$:
$$\hat{r}_{u,i} = \frac{\sum_{j \in N_u(i)} \text{sim}(i, j) \cdot r_{u,j}}{\sum_{j \in N_u(i)} |\text{sim}(i, j)|}$$
- $N_u(i)$ represents movies rated by user $u$ that are similar to movie $i$.
- $\text{sim}(i,j)$ is the cosine similarity between rating vectors (columns) of movies $i$ and $j$.

### 4.4 Matrix Factorization (Funk SVD)
The rating matrix is decomposed into lower-dimensional user matrix $P$ ($U \times F$) and item matrix $Q$ ($I \times F$), where $F$ is the latent factors size (set to 15). The rating prediction is:
$$\hat{r}_{u,i} = \mu + b_u + b_i + P_u \cdot Q_i^T$$
- $\mu$: Global rating average.
- $b_u, b_i$: User bias and movie bias.
- $P_u, Q_i$: Latent factor vectors of size $F$.

We minimize the regularized squared error:
$$\min_{P, Q, b} \sum_{(u,i) \in \mathcal{R}} (r_{u,i} - \hat{r}_{u,i})^2 + \lambda (\|P_u\|_2^2 + \|Q_i\|_2^2 + b_u^2 + b_i^2)$$
Using Stochastic Gradient Descent (SGD) with learning rate $\gamma$ and regularization parameter $\lambda$, parameters are updated iteratively for each rating $r_{u,i}$ with error $e_{u,i} = r_{u,i} - \hat{r}_{u,i}$:
$$b_u \leftarrow b_u + \gamma (e_{u,i} - \lambda b_u)$$
$$b_i \leftarrow b_i + \gamma (e_{u,i} - \lambda b_i)$$
$$P_u \leftarrow P_u + \gamma (e_{u,i} Q_i - \lambda P_u)$$
$$Q_i \leftarrow Q_i + \gamma (e_{u,i} P_u - \lambda Q_i)$$

### 4.5 Cold Start Bayesian Weighted Rating
For movies matching a queried genre $g$, average ratings can be biased by items with very few ratings. We apply the Bayesian Weighted Average:
$$W = \frac{v \cdot R + m \cdot C}{v + m}$$
- $R$: Average rating of the movie.
- $v$: Number of ratings for the movie.
- $m$: Minimum ratings threshold (set to 2).
- $C$: Global average rating across all movies.

---

## 5. Implementation Workflow & Source Code

### 5.1 Project Setup & Run Instructions
Follow these steps to run the application:

1. **Install Dependencies:**
   Make sure Python 3.8+ is installed. Execute:
   ```bash
   pip install -r requirements.txt
   ```
2. **Generate the Dataset:**
   Create the workspace directories and generate the movie metadata and user ratings:
   ```bash
   python generate_dataset.py
   ```
3. **Train the Recommendation Models:**
   Train the content-based vectors and collaborative filtering models, evaluate accuracy on the test split, and generate charts:
   ```bash
   python train.py
   ```
4. **Evaluate Model Metrics:**
   Display accuracy statistics directly in the terminal:
   ```bash
   python evaluate.py
   ```
5. **Test via Terminal CLI:**
   Retrieve recommendations for a movie:
   ```bash
   python predict.py --movie "Avatar"
   ```
   Retrieve recommendations for a user:
   ```bash
   python predict.py --user 1
   ```
6. **Start the Web Dashboard:**
   Launch the Flask web app:
   ```bash
   python app.py
   ```
   Open your browser and navigate to **`http://127.0.0.1:5000/`** to interact with the glassmorphic dashboard!

---

## 6. Experimental Results & Analysis

The collaborative models were trained on 80% of the rating records and evaluated on the remaining 20% test subset.

### 6.1 Performance Evaluation Summary
Below are the RMSE and MAE errors computed on the test set:

| Algorithm / Model | RMSE (Root Mean Squared Error) | MAE (Mean Absolute Error) |
| :--- | :---: | :---: |
| **User-Based KNN (Normalized Means)** | **0.7174** | **0.5331** |
| **Item-Based KNN** | 0.8245 | 0.6233 |
| **SVD Matrix Factorization (SGD)** | 0.8807 | 0.6940 |

*Analysis:*
- **User-Based KNN** achieved the lowest prediction error ($RMSE = 0.7174$), demonstrating that matching users with similar taste profiles is highly effective in this dataset due to the distinct user archetypes.
- **SVD Matrix Factorization** ($RMSE = 0.8807$) represents ratings in a compressed 15-dimensional latent space. SVD generalizes user preferences effectively, avoiding overfitting.

### 6.2 Sample CLI Outputs
#### Movie Similarity Query: `python predict.py --movie "Avatar"`
```text
============================================================
 1. CONTENT-BASED RECOMMENDATIONS (TF-IDF)
============================================================
Query Parameter: Avatar
Recommendation Method: Content-Based (TFIDF)
------------------------------------------------------------
No.  | Movie Title                         | Cosine Sim
------------------------------------------------------------
1    | Star Trek                           | 0.0970
2    | WALL-E                              | 0.0946
3    | Guardians of the Galaxy             | 0.0913
4    | Interstellar                        | 0.0809
5    | Star Wars: Episode IV - A New Hope  | 0.0799
------------------------------------------------------------
```
*Analysis:* The content-based filter recommends other Sci-Fi space exploration movies.

#### User Profile Query: `python predict.py --user 1`
```text
============================================================
 1. COLLABORATIVE FILTERING (SVD MATRIX FACTORIZATION)
============================================================
Query Parameter: 1
Recommendation Method: User-Based Collaborative Filtering (SVD)
------------------------------------------------------------
No.  | Movie Title                         | Pred Rating
------------------------------------------------------------
1    | Spider-Man: Into the Spider-Verse   | 4.37
2    | WALL-E                              | 4.24
3    | Terminator 2: Judgment Day          | 4.15
4    | Star Wars: Episode IV - A New Hope  | 4.05
5    | Coco                                | 3.99
------------------------------------------------------------
```
*Analysis:* Since User 1 has a Sci-Fi/Action taste profile, SVD successfully recommends top Sci-Fi and Action blockbusters the user has not rated yet.

---

## 7. Project Conclusion & Future Scope
This project successfully demonstrates an end-to-end Machine Learning pipeline for a hybrid Movie Recommendation System using:
1. TF-IDF and Cosine Similarity for Content-Based filtering.
2. Custom KNN and Funk SVD algorithms for Collaborative Filtering.
3. A glassmorphic web interface showing live predictions and evaluation charts.

### Future Scope
- **Deep Learning Embeddings:** Utilizing deep neural collaborative filtering (NCF) or transformer-based sequence architectures (e.g., BST) to capture temporal dependencies.
- **Session-Based Recommendations:** Incorporating real-time session clicks instead of static explicit rating entries.
- **Multi-Criteria Recommendations:** Incorporating external metadata such as directors, lead actors, and production budgets.
