from pathlib import Path
import pandas as pd


class MetricsEngine:

    def __init__(self, results_dir):

        self.results_dir = Path(results_dir)

    def load_metrics(self):

        file_path = (
            self.results_dir /
            "metrics" /
            "final_metrics.csv"
        )

        if not file_path.exists():

            print(
                f"\n[ERROR] Missing file: {file_path}"
            )

            return None

        return pd.read_csv(file_path)

    def summary(self):

        df = self.load_metrics()

        if df is None:
            return

        print("\n===== METRICS SUMMARY =====")

        for _, row in df.iterrows():

            print(
                f"{row['Metric']:<35}"
                f"{row['Value']}"
            )

        print("===========================\n")