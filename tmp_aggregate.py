import os
import json
import pandas as pd

results_dir = r"d:\CSRE MTech IITB\2SEM2\GNR638 Intro DL\GNR638_Assignments\Assgn2\results_from_server"

with open("summary_results.txt", "w", encoding="utf-8") as f:
    for scenario in [1, 2, 3, 4, 5]:
        s_dir = os.path.join(results_dir, f"scenario{scenario}", "report")
        f.write(f"\n================ SCENARIO {scenario} ================\n")
        csv_path = os.path.join(s_dir, "results.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            f.write(df.to_string() + "\n")
        else:
            f.write(f"No CSV found at {csv_path}\n")
            
        # Also check metrics JSONs per model
        models = ["resnet50", "densenet121", "efficientnet_b0"]
        for m in models:
            m_path = os.path.join(results_dir, f"scenario{scenario}", m, "metrics", "metrics.json")
            if os.path.exists(m_path):
                f.write(f"\n--- {m} Metrics ---\n")
                with open(m_path, "r") as jf:
                    data = json.load(jf)
                    f.write(json.dumps(data, indent=2) + "\n")
