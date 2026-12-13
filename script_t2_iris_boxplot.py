from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

iris = sns.load_dataset("iris")
iris_long = iris.melt(
    id_vars="species",
    var_name="feature",
    value_name="value"
)

plt.figure(figsize=(6, 4))
sns.boxplot(
    data=iris_long,
    x="feature",
    y="value",
    hue="species",
    palette="Set2"
)

plt.xlabel("Feature")
plt.ylabel("Measurement")
plt.title("Iris feature distributions by species")
plt.xticks(rotation=15)
plt.tight_layout()

output_dir = Path("data_out")
output_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(output_dir / "iris_boxplot.png", dpi=300, bbox_inches="tight")
plt.show()