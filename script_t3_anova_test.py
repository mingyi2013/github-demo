from pathlib import Path

import pandas as pd
import seaborn as sns
from scipy import stats

iris = sns.load_dataset("iris")
features = iris.select_dtypes(include="number").columns
species_names = iris["species"].unique()

results = pd.DataFrame({
    "species": species_names,
    "n": [iris.loc[iris["species"] == species].shape[0] for species in species_names],
})

for feature in features:
    groups = [
        iris.loc[iris["species"] == species, feature].dropna()
        for species in species_names
    ]
    anova_p_value = stats.f_oneway(*groups).pvalue

    for species, values in zip(species_names, groups):
        n = len(values)
        mean = values.mean()
        std = values.std(ddof=1)
        margin = stats.t.ppf(0.975, df=n - 1) * std / (n ** 0.5)

        row = results["species"] == species
        results.loc[row, f"{feature}_mean"] = mean
        results.loc[row, f"{feature}_std"] = std
        results.loc[row, f"{feature}_ci95_lower"] = mean - margin
        results.loc[row, f"{feature}_ci95_upper"] = mean + margin
        results.loc[row, f"{feature}_anova_p_value"] = anova_p_value

p_value_cols = results.filter(regex="_anova_p_value$").columns
numeric_cols = results.select_dtypes(include="number").columns
other_numeric_cols = numeric_cols.difference(p_value_cols)

results[other_numeric_cols] = results[other_numeric_cols].round(2)
results[p_value_cols] = results[p_value_cols].round(6)

output_dir = Path("data_out")
output_dir.mkdir(parents=True, exist_ok=True)
results.to_csv(output_dir / "iris_species_statistics.csv", index=False)

print(f"Results saved to {output_dir / 'iris_species_statistics.csv'}")