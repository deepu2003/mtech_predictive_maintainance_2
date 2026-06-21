from pathlib import Path


class FrozenResultsEngine:

    def __init__(self, results_dir):

        self.results_dir = Path(results_dir)

    def load(self):

        file_path = (
            self.results_dir /
            "frozen_results_v2.txt"
        )

        if not file_path.exists():

            print(
                f"\n[ERROR] Missing file: {file_path}"
            )

            return None

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as f:

            return f.read()

    def summary(self):

        content = self.load()

        if content is None:
            return

        print("\n===== FROZEN RESULTS =====\n")

        print(content)

        print("\n==========================\n")