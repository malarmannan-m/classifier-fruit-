import os
import json
import pandas as pd
import numpy as np

METRICS_PATH = 'model/evaluation_metrics.json'
PLOT_PATH = 'model/evaluation_plots/model_comparison.png'

def main():
    print("=" * 60)
    print("  MOVIE RECOMMENDATION SYSTEM: MODEL EVALUATION REPORT")
    print("=" * 60)
    
    if not os.path.exists(METRICS_PATH):
        print("Error: Evaluation metrics not found. Please train models first using 'python train.py'.")
        return
        
    with open(METRICS_PATH, 'r') as f:
        metrics = json.load(f)
        
    print("\n1. Summary of Accuracy Metrics (on 20% unseen test split):")
    print("-" * 55)
    print(f"{'Algorithm / Model':<25} | {'RMSE (Error)':<12} | {'MAE (Error)':<12}")
    print("-" * 55)
    for model_name, scores in metrics.items():
        print(f"{model_name:<25} | {scores['RMSE']:<12.4f} | {scores['MAE']:<12.4f}")
    print("-" * 55)
    
    print("\n2. Metrics Explanation:")
    print("   a. RMSE (Root Mean Squared Error):")
    print("      Measures the average magnitude of rating prediction errors.")
    print("      It penalizes larger errors more heavily. Formula:")
    print("      RMSE = sqrt( mean( (y_true - y_pred)^2 ) )")
    print("   b. MAE (Mean Absolute Error):")
    print("      Measures the average absolute difference between predicted and actual ratings.")
    print("      It treats all errors equally. Formula:")
    print("      MAE = mean( abs(y_true - y_pred) )")
    print("\n   Note: A lower value for both RMSE and MAE indicates higher prediction accuracy.")
    
    print("\n3. Visual Chart:")
    if os.path.exists(PLOT_PATH):
        print(f"   Comparison bar chart saved successfully at:")
        print(f"   {os.path.abspath(PLOT_PATH)}")
    else:
        print("   Warning: Visual plot not found. Run 'python train.py' to generate it.")
        
    print("\n4. Performance Analysis:")
    # Determine the best model based on RMSE
    best_model = min(metrics.keys(), key=lambda k: metrics[k]["RMSE"])
    print(f"   - The best performing model on this dataset is: **{best_model}** (lowest RMSE).")
    print("   - SVD (Matrix Factorization) captures latent factors representing movie genres and user tastes.")
    print("   - User-KNN matches users with similar tastes based on mean-centered ratings.")
    print("   - Item-KNN evaluates rating similarities between movies directly.")
    print("=" * 60)

if __name__ == "__main__":
    main()
