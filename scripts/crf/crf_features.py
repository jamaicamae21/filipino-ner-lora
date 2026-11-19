
def word_shape(word):
    """Convert a word into a simplified character pattern."""
    shape = []

    for char in word:
        if char.isupper():
            symbol = "X"
        elif char.islower():
            symbol = "x"
        elif char.isdigit():
            symbol = "d"
        else:
            symbol = char

        if not shape or shape[-1] != symbol:
            shape.append(symbol)

    return "".join(shape)


def word2features(tokens, i):
    """Extract lexical, orthographic, and contextual features."""
    word = tokens[i]

    features = {
        "bias": 1.0,
        "word.lower": word.lower(),
        "word.shape": word_shape(word),
        "word.isupper": word.isupper(),
        "word.istitle": word.istitle(),
        "word.isdigit": word.isdigit(),
        "word.prefix2": word[:2].lower(),
        "word.prefix3": word[:3].lower(),
        "word.suffix2": word[-2:].lower(),
        "word.suffix3": word[-3:].lower(),
        "word.length": len(word),
    }

    if i > 0:
        previous = tokens[i - 1]

        features.update({
            "-1:word.lower": previous.lower(),
            "-1:word.istitle": previous.istitle(),
            "-1:word.isupper": previous.isupper(),
            "-1:word.shape": word_shape(previous),
        })
    else:
        features["BOS"] = True

    if i < len(tokens) - 1:
        following = tokens[i + 1]

        features.update({
            "+1:word.lower": following.lower(),
            "+1:word.istitle": following.istitle(),
            "+1:word.isupper": following.isupper(),
            "+1:word.shape": word_shape(following),
        })
    else:
        features["EOS"] = True

    return features


def sentence2features(tokens):
    """Extract features for every token in a sentence."""
    return [
        word2features(tokens, i)
        for i in range(len(tokens))
    ]


def sentence2labels(tag_ids, label_names):
    """Convert integer BIO labels into label strings."""
    return [
        label_names[tag_id]
        for tag_id in tag_ids
    ]


if __name__ == "__main__":
    example_tokens = [
        "Sinabi", "ng", "MMDA", "kay", "Fernando", "."
    ]

    example_features = sentence2features(example_tokens)

    print(f"Number of tokens: {len(example_tokens)}")
    print(f"Number of feature dictionaries: {len(example_features)}")

    print("\nFeatures for 'MMDA':")
    for key, value in example_features[2].items():
        print(f"{key}: {value}")

    assert len(example_features) == len(example_tokens)
    assert example_features[2]["word.isupper"] is True

    print("\nCRF feature extraction: PASS")
