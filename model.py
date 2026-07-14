"""
Model Architecture Specifications
Movie Recommendation System using Content-Based and Collaborative Filtering

This file details the mathematical formulas, architectures, and models 
developed for the recommender system. It serves as an architectural index.
"""

from collaborative import FunkSVD, CustomKNNUser, CustomKNNItem

def get_model_specifications():
    """
    Returns text documentation detailing the architectural design 
    and equations for each model component in this mini-project.
    """
    spec = """
    ===================================================================================
                         RECOMMENDER SYSTEM MODEL SPECIFICATIONS
    ===================================================================================
    
    1. CONTENT-BASED FILTERING MODEL
       -----------------------------------------------------------------------------
       - Objective: Recommends movies matching the query movie's textual properties.
       - Feature Space: Enriches movies with Genres, Plot Description, and Keywords.
       - Vectorization: TF-IDF (Term Frequency-Inverse Document Frequency)
         * Equation: TF-IDF(t, d, D) = TF(t, d) * IDF(t, D)
           where TF(t, d) is the count of term 't' in movie metadata soup 'd'.
           where IDF(t, D) = log( (1 + |D|) / (1 + df(t)) ) + 1.
       - Metric: Cosine Similarity
         * Equation: CosineSimilarity(A, B) = (A . B) / (||A|| * ||B||)
           Calculates the spatial angle between high-dimensional word vectors.
           
    2. COLLABORATIVE FILTERING (USER-BASED KNN)
       -----------------------------------------------------------------------------
       - Objective: Predicts ratings for unseen items based on similar user habits.
       - Algorithm: KNN with Normalized Means (Pearson Baseline)
       - Similarity: Cosine Similarity on mean-centered ratings to neutralize scale bias.
       - Prediction Formula:
         r_hat(u, i) = mu_u + [ Sum_{v in N_i(u)} sim(u, v) * (r(v, i) - mu_v) ] / Sum_{v in N_i(u)} |sim(u, v)|
         where mu_u is user u's average rating, N_i(u) is user u's nearest neighbors 
         who rated item i, and sim(u,v) is the similarity between users.
         
    3. COLLABORATIVE FILTERING (ITEM-BASED KNN)
       -----------------------------------------------------------------------------
       - Objective: Suggests movies matching the co-rating history of the query movie.
       - Similarity: Cosine Similarity on item rating vectors.
       - Prediction Formula:
         r_hat(u, i) = [ Sum_{j in N_u(i)} sim(i, j) * r(u, j) ] / Sum_{j in N_u(i)} |sim(i, j)|
         where N_u(i) are items rated by user u that are most similar to item i.
         
    4. COLLABORATIVE FILTERING (MATRIX FACTORIZATION - SVD)
       -----------------------------------------------------------------------------
       - Objective: Learns dense user-item embeddings in latent vector space.
       - Algorithm: Funk SVD trained via Stochastic Gradient Descent (SGD)
       - Prediction Formula:
         r_hat(u, i) = mu + b_u + b_i + P_u . Q_i^T
         where mu is global average, b_u is user bias, b_i is item bias.
         where P_u is user latent vector, Q_i is item latent vector.
       - Optimization Cost Function (with L2 Regularization):
         Loss = Sum_{u,i in Train} (r(u,i) - r_hat(u,i))^2 + lambda * (||P_u||^2 + ||Q_i||^2 + b_u^2 + b_i^2)
         SGD updates biases and latent vectors with learning rate gamma and regularization lambda.
    ===================================================================================
    """
    return spec

if __name__ == "__main__":
    print(get_model_specifications())
