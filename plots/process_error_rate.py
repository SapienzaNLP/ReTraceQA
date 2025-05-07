import matplotlib.pyplot as plt
import seaborn as sns

# Apply a clean theme
sns.set_theme(style="whitegrid")

# Model names
models = [
    "Llama-3.2-1B-Instruct",
    "Llama-3.2-3B-Instruct",
    "Llama-3.1-8B-Instruct",
    "Qwen2.5-1.5B-Instruct",
    "Qwen2.5-3B-Instruct",
    "Qwen2.5-7B-Instruct",
    "Phi-4-mini-instruct"
]

# Hypothetical error rates (you can replace these with real values)
error_rates = [22, 25, 26, 21, 30, 23, 5]

# Set figure size and font scale
plt.figure(figsize=(10, 6))
sns.set_context("talk")

# Create horizontal barplot
sns.barplot(
    y=models,
    x=error_rates,
    palette="coolwarm"
)

# Labeling
plt.xlabel("Process Error Rate (%)", fontsize=12)
plt.ylabel("Model", fontsize=12)
plt.title("Error Rate in CommonsenseQA", fontsize=14, weight='bold')
plt.grid(axis='x', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('plots/img/process_error_rate.pdf', dpi=300)