
from datasets import load_dataset
from datasets.features import features
from transformers import AutoTokenizer

# Compatibility fix for legacy List feature metadata
features._FEATURE_TYPES["List"] = features.Sequence

# Load the dataset
dataset = load_dataset("ljvmiranda921/tlunified-ner")

# SEA-LION ModernBERT tokenizer
model_name = "aisingapore/SEA-LION-ModernBERT-300M"

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    use_fast=True
)

# Select a sample sentence
example = dataset["train"][0]

tokens = example["tokens"]
labels = example["ner_tags"]

label_names = dataset["train"].features["ner_tags"].feature.names

# Tokenize pre-split words
encoded = tokenizer(
    tokens,
    is_split_into_words=True,
    truncation=True,
    max_length=256
)

# Map subtokens to original words
word_ids = encoded.word_ids()

print(f"Model: {model_name}")
print(f"Fast tokenizer: {tokenizer.is_fast}")
print(f"Original words: {len(tokens)}")
print(f"Subword tokens: {len(encoded['input_ids'])}")

print("\nTOKEN ALIGNMENT EXAMPLE")

previous_word_id = None

for token_id, word_id in zip(
    encoded["input_ids"],
    word_ids
):
    subtoken = tokenizer.convert_ids_to_tokens(token_id)

    if word_id is None:
        label = "IGNORED"
    elif word_id != previous_word_id:
        label = label_names[labels[word_id]]
    else:
        label = "IGNORED"

    print(
        f"{subtoken:<20} "
        f"Word ID: {str(word_id):<6} "
        f"Label: {label}"
    )

    previous_word_id = word_id
