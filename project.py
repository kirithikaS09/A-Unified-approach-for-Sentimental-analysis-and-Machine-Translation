import torch
import pandas as pd
import matplotlib.pyplot as plt
from tabulate import tabulate
from transformers import AutoTokenizer, AutoModelForSequenceClassification, MarianMTModel, MarianTokenizer

sentiment_model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
sentiment_tokenizer = AutoTokenizer.from_pretrained(sentiment_model_name)
sentiment_model = AutoModelForSequenceClassification.from_pretrained(sentiment_model_name, num_labels=3)

translation_models = {
    "French": "Helsinki-NLP/opus-mt-en-fr",
    "Spanish": "Helsinki-NLP/opus-mt-en-es",
    "German": "Helsinki-NLP/opus-mt-en-de",
    "Italian": "Helsinki-NLP/opus-mt-en-it",
    "Dutch": "Helsinki-NLP/opus-mt-en-nl",
    "Portuguese": "Helsinki-NLP/opus-mt-en-ROMANCE",
    "Russian": "Helsinki-NLP/opus-mt-en-ru",
    "Chinese": "Helsinki-NLP/opus-mt-en-zh",
    "Hindi": "Helsinki-NLP/opus-mt-en-hi"
}

translation_tokenizers = {
    lang: MarianTokenizer.from_pretrained(model) for lang, model in translation_models.items()
}
translation_instances = {
    lang: MarianMTModel.from_pretrained(model) for lang, model in translation_models.items()
}

def analyze_sentiment(text):
    inputs = sentiment_tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        outputs = sentiment_model(**inputs)
    scores = torch.nn.functional.softmax(outputs.logits, dim=1).squeeze().tolist()
    labels = ["Negative", "Neutral", "Positive"]
    sentiment = labels[scores.index(max(scores))]
    return sentiment, scores

def translate_text(text, target_language):
    tokenizer = translation_tokenizers[target_language]
    model = translation_instances[target_language]
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    translated_tokens = model.generate(**inputs, max_length=512)
    translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
    return translated_text

input_file = "input_texts.csv"
df = pd.read_csv(input_file)

if "Text" not in df.columns:
    raise ValueError("CSV file must have a column named 'Text'")

results = []
translations = []

for idx, row in df.iterrows():
    input_text = row["Text"]

    # Perform Sentiment Analysis on Original Text
    sentiment, scores = analyze_sentiment(input_text)

    # Translate Text into Languages
    translated_texts = {lang: translate_text(input_text, lang) for lang in translation_models.keys()}

    # Save Sentiment Results
    results.append({
        "Text": input_text,
        "Sentiment": sentiment,
        "Negative": round(scores[0], 2),
        "Neutral": round(scores[1], 2),
        "Positive": round(scores[2], 2),
    })

    # Save Translations
    translations.append({"Text": input_text, **translated_texts})

# Create DataFrames
results_df = pd.DataFrame(results)
translations_df = pd.DataFrame(translations)

# Save to CSV
results_df.to_csv("sentiment_results.csv", index=False)
translations_df.to_csv("translations.csv", index=False)

# Print Sentiment Analysis Results
print("\nSentiment Analysis Results:\n")
print(tabulate(results_df, headers="keys", tablefmt="grid"))

# Print Translations
print("\nTranslations:\n")
for idx, row in translations_df.iterrows():
    print(f"Original Text: {row['Text']}")
    for lang in translation_models.keys():
        print(f"  {lang}: {row[lang]}")
    print("-" * 50)

# Plot Highest Sentiment Score
plt.figure(figsize=(8, 5))
colors = {"Negative": "red", "Neutral": "gray", "Positive": "green"}

for idx, row in results_df.iterrows():
    highest_label = max(["Negative", "Neutral", "Positive"], key=lambda x: row[x])
    highest_score = row[highest_label]
    plt.bar(idx, highest_score, color=colors[highest_label], width=0.4, label=f"Input {idx + 1} ({highest_label})")

plt.xticks(range(len(results_df)), [f"Input {i+1}" for i in range(len(results_df))], rotation=45)
plt.ylabel("Highest Sentiment Score")
plt.title("Highest Sentiment Score per Input")
plt.tight_layout()
plt.show()
