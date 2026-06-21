from pathlib import Path
import pandas as pd


class ExplainabilityEngine:

    def __init__(self, results_dir):

        self.results_dir = Path(results_dir)

    def load_feature_importance(self):

        file_path = (
            self.results_dir /
            "shap" /
            "feature_importance.csv"
        )

        if not file_path.exists():

            print(
                f"\n[ERROR] Missing file: {file_path}"
            )

            return None

        return pd.read_csv(file_path)

    def summary(self, top_n=5):

        df = self.load_feature_importance()

        if df is None:
            return

        print("\n===== EXPLAINABILITY SUMMARY =====")

        print(f"Top {top_n} Important Features:\n")

        for _, row in df.head(top_n).iterrows():

            print(
                f"{row['Feature']:<15}"
                f"{row['Importance']:.4f}"
            )

        print("==================================\n")