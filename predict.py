import argparse
from recommend import (
    recommend_content_based,
    recommend_item_collaborative,
    recommend_user_collaborative,
    recommend_by_genre
)

def print_section_header(title):
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)

def display_results(results, score_label="Score"):
    if "error" in results:
        print(f"Error: {results['error']}")
        return
        
    print(f"Query Parameter: {results.get('query_movie') or results.get('query_user') or results.get('query_genre')}")
    print(f"Recommendation Method: {results['method']}")
    print("-" * 60)
    print(f"{'No.':<4} | {'Movie Title':<35} | {score_label:<10}")
    print("-" * 60)
    
    for idx, rec in enumerate(results['recommendations'], 1):
        print(f"{idx:<4} | {rec['title']:<35} | {rec['score']:<10}")
    print("-" * 60)

def main():
    parser = argparse.ArgumentParser(
        description="Command Line Inference for Movie Recommendation System."
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--movie", 
        type=str, 
        help="Find recommendations similar to a movie title (Content-Based & Item-Collaborative)."
    )
    group.add_argument(
        "--user", 
        type=int, 
        help="Generate personalized suggestions for a User ID using Collaborative Filtering (SVD & KNN)."
    )
    group.add_argument(
        "--genre", 
        type=str, 
        help="Find top rated movies within a specific genre (Cold-Start popularity)."
    )
    
    parser.add_argument(
        "--limit", 
        type=int, 
        default=5, 
        help="Number of recommendations to retrieve (default: 5)."
    )
    
    args = parser.parse_args()
    
    if args.movie:
        # Run Content-Based (TF-IDF)
        print_section_header("1. CONTENT-BASED RECOMMENDATIONS (TF-IDF)")
        res_cb = recommend_content_based(args.movie, top_n=args.limit, method='tfidf')
        display_results(res_cb, "Cosine Sim")
        
        # Run Item-Based Collaborative
        print_section_header("2. ITEM-BASED COLLABORATIVE FILTERING (KNN)")
        res_item = recommend_item_collaborative(args.movie, top_n=args.limit)
        display_results(res_item, "Rating Corr")
        
    elif args.user:
        # Run User-Based SVD
        print_section_header("1. COLLABORATIVE FILTERING (SVD MATRIX FACTORIZATION)")
        res_svd = recommend_user_collaborative(args.user, top_n=args.limit, method='svd')
        display_results(res_svd, "Pred Rating")
        
        # Run User-Based KNN
        print_section_header("2. COLLABORATIVE FILTERING (USER-BASED KNN)")
        res_knn = recommend_user_collaborative(args.user, top_n=args.limit, method='knn')
        display_results(res_knn, "Pred Rating")
        
    elif args.genre:
        # Run Genre-Based
        print_section_header("GENRE-BASED POPULARITY RANKING (COLD-START)")
        res_genre = recommend_by_genre(args.genre, top_n=args.limit)
        display_results(res_genre, "Weighted Avg")

if __name__ == "__main__":
    main()
