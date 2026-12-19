import re

import keras
import numpy as np

from src.data.image_utils import IMAGE_STAT_NAMES

_GENERIC_NAME_RE = re.compile(
    r"(no name|unnamed|unknown|kitty|kitten|puppy|puppies|dog|cat|male|female|baby|babies)",
    re.IGNORECASE,
)
_CONTACT_RE = re.compile(r"(call|sms|whatsapp|contact|email|01[0-9])", re.IGNORECASE)
_URGENT_RE = re.compile(r"(urgent|rescue|stray|abandon|injur|sick|blind|limp|paraly)", re.IGNORECASE)


def adapt_tabular_layers(train_df, cfg):
    """Fit all in-graph Keras preprocessing layers strictly on the training split."""
    layers = {}
    cont_cols = list(cfg["features"]["continuous"])
    cat_int_cols = list(cfg["features"]["categorical_int"])
    cat_str_cols = list(cfg["features"]["categorical_str"])

    norm = keras.layers.Normalization(axis=-1, name="cont_norm")
    norm.adapt(train_df[cont_cols].to_numpy(dtype="float32"))
    layers["cont_norm"] = norm

    age_bins = list(cfg["features"]["age_bins"])
    layers["age_disc"] = keras.layers.Discretization(bin_boundaries=age_bins, name="age_discretizer")
    layers["age_enc"] = keras.layers.CategoryEncoding(
        num_tokens=len(age_bins) + 1,
        output_mode="one_hot",
        name="age_bin_onehot",
    )

    for col in cat_int_cols:
        vals = train_df[col].to_numpy(dtype="int32").reshape(-1, 1)
        lookup = keras.layers.IntegerLookup(output_mode="int", name=f"int_lookup_{col}")
        lookup.adapt(vals)
        enc = keras.layers.CategoryEncoding(
            num_tokens=lookup.vocabulary_size(),
            output_mode="one_hot",
            name=f"cat_enc_{col}",
        )
        layers[f"int_lookup_{col}"] = lookup
        layers[f"cat_enc_{col}"] = enc

    for col in cat_str_cols:
        vals = train_df[col].fillna("Unknown").astype(str).to_numpy().reshape(-1, 1)
        lookup = keras.layers.StringLookup(output_mode="int", name=f"str_lookup_{col}")
        lookup.adapt(vals)
        layers[f"str_lookup_{col}"] = lookup

    layers["breed_color_hash"] = keras.layers.Hashing(
        num_bins=int(cfg["features"]["hashed_cross_bins"]),
        name="hash_breed_color",
    )
    return layers


def compute_engineered_tabular_numpy(df):
    """Exact NumPy mirror of EngineeredTabularFeatures (used to .adapt() Normalization & for fair LightGBM)."""
    age = np.maximum(df["Age"].to_numpy("float32"), 0.0)
    fee = np.maximum(df["Fee"].to_numpy("float32"), 0.0)
    photo = np.maximum(df["PhotoAmt"].to_numpy("float32"), 0.0)
    qty = np.maximum(df["Quantity"].to_numpy("float32"), 1.0)
    vid = np.maximum(df["VideoAmt"].to_numpy("float32"), 0.0)

    b1 = df["Breed1Name"].fillna("Unknown").astype(str)
    b2 = df["Breed2Name"].fillna("None").astype(str)
    has_b2 = (b2 != "None").to_numpy("float32")
    is_mixed = ((b1 == "Mixed Breed") | (b2 == "Mixed Breed")).to_numpy("float32")
    is_pure = ((b1 != "Mixed Breed") & ((b2 == "None") | (b1 == b2))).to_numpy("float32")

    num_colors = (
        (df["Color1"].to_numpy("int32") > 0).astype("float32")
        + (df["Color2"].to_numpy("int32") > 0).astype("float32")
        + (df["Color3"].to_numpy("int32") > 0).astype("float32")
    )
    care_score = (
        (df["Vaccinated"].to_numpy("int32") == 1).astype("float32")
        + (df["Dewormed"].to_numpy("int32") == 1).astype("float32")
        + (df["Sterilized"].to_numpy("int32") == 1).astype("float32")
    )
    care_unknown = (
        (df["Vaccinated"].to_numpy("int32") == 3).astype("float32")
        + (df["Dewormed"].to_numpy("int32") == 3).astype("float32")
        + (df["Sterilized"].to_numpy("int32") == 3).astype("float32")
    )
    age_exact_yr = ((age > 0.0) & (np.mod(age, 12.0) == 0.0)).astype("float32")

    nm = df["Name"].fillna("").astype(str).str.strip()
    nm_bytes = nm.str.encode("utf-8").str.len().to_numpy("float32")
    nm_missing = (nm_bytes == 0.0).astype("float32")
    nm_generic = nm.apply(lambda s: 1.0 if _GENERIC_NAME_RE.search(s) else 0.0).to_numpy("float32")
    nm_digit = nm.str.contains(r"[0-9]", regex=True).to_numpy("float32")
    has_img = df["has_image"].to_numpy("float32")

    return np.stack(
        [
            np.log1p(age),
            np.log1p(fee),
            (fee == 0.0).astype("float32"),
            (age <= 3.0).astype("float32"),
            (age >= 48.0).astype("float32"),
            age_exact_yr,
            np.log1p(photo),
            (vid > 0.0).astype("float32"),
            np.log1p(qty),
            (qty > 1.0).astype("float32"),
            np.log1p(fee / qty),
            has_b2,
            is_mixed,
            is_pure,
            num_colors,
            care_score,
            care_unknown,
            nm_missing,
            np.log1p(nm_bytes),
            nm_generic,
            nm_digit,
            has_img,
        ],
        axis=-1,
    )


def compute_engineered_text_numpy(df):
    """Exact NumPy mirror of EngineeredTextStats (used to .adapt() Normalization & for hybrid LightGBM)."""
    desc = df["Description"].fillna("").astype(str).str.strip()
    desc_bytes = desc.str.encode("utf-8").str.len().to_numpy("float32")
    word_approx = (
        desc.apply(lambda s: len(re.sub(r"[^\s]+", "", s)) + (1 if len(s) > 0 else 0)).to_numpy("float32")
    )
    has_excl = desc.str.contains("!", regex=False).to_numpy("float32")
    has_digit = desc.str.contains(r"[0-9]", regex=True).to_numpy("float32")
    has_contact = desc.apply(lambda s: 1.0 if _CONTACT_RE.search(s) else 0.0).to_numpy("float32")
    has_urgent = desc.apply(lambda s: 1.0 if _URGENT_RE.search(s) else 0.0).to_numpy("float32")

    return np.stack(
        [
            np.log1p(desc_bytes),
            np.log1p(word_approx),
            has_excl,
            has_digit,
            has_contact,
            has_urgent,
        ],
        axis=-1,
    )


def adapt_engineered_tabular_norm(train_df):
    feats = compute_engineered_tabular_numpy(train_df)
    norm = keras.layers.Normalization(axis=-1, name="eng_tab_norm")
    norm.adapt(feats)
    return norm


def adapt_engineered_text_norm(train_df):
    feats = compute_engineered_text_numpy(train_df)
    norm = keras.layers.Normalization(axis=-1, name="eng_text_norm")
    norm.adapt(feats)
    return norm


def adapt_image_stats_norm(train_df):
    norm = keras.layers.Normalization(axis=-1, name="img_stats_norm")
    if all(col in train_df.columns for col in IMAGE_STAT_NAMES):
        arr = train_df[IMAGE_STAT_NAMES].to_numpy(dtype="float32")
    else:
        arr = np.zeros((max(2, len(train_df)), len(IMAGE_STAT_NAMES)), dtype="float32")
    norm.adapt(arr)
    return norm


def adapt_text_vectorizer(train_df, cfg):
    vec = keras.layers.TextVectorization(
        max_tokens=int(cfg["text"]["max_tokens"]),
        output_mode="int",
        output_sequence_length=int(cfg["text"]["sequence_length"]),
        name="desc_vectorizer",
    )
    vec.adapt(train_df["Description"].fillna("").astype(str).to_numpy())
    return vec


def adapt_tfidf_vectorizer(train_df, cfg):
    vec = keras.layers.TextVectorization(
        max_tokens=int(cfg["text"].get("tfidf_tokens", 5000)),
        ngrams=2,
        output_mode="tf_idf",
        name="desc_tfidf",
    )
    vec.adapt(train_df["Description"].fillna("").astype(str).to_numpy())
    return vec


def load_glove_index(glove_txt_path):
    embeddings = {}
    with open(glove_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            embeddings[parts[0]] = np.asarray(parts[1:], dtype="float32")
    return embeddings


def build_glove_matrix(vocab, glove_index, emb_dim=300, seed=42):
    rng = np.random.default_rng(seed)
    mat = rng.normal(0.0, 0.05, size=(len(vocab), emb_dim)).astype("float32")
    mat[0] = 0.0
    hits = 0
    for i, word in enumerate(vocab):
        vec = glove_index.get(word)
        if vec is not None and len(vec) == emb_dim:
            mat[i] = vec
            hits += 1
    return mat, hits


def build_tabular_preprocessor_graph(cfg, adapted_layers):
    cont_cols = list(cfg["features"]["continuous"])
    cat_int_cols = list(cfg["features"]["categorical_int"])
    cat_str_cols = list(cfg["features"]["categorical_str"])
    hash_bins = int(cfg["features"]["hashed_cross_bins"])

    inputs = {}
    encoded_parts = []

    cont_inputs = []
    for col in cont_cols:
        inp = keras.Input(shape=(1,), dtype="float32", name=col)
        inputs[col] = inp
        cont_inputs.append(inp)

    cont_concat = keras.layers.Concatenate(name="cont_concat")(cont_inputs)
    encoded_parts.append(adapted_layers["cont_norm"](cont_concat))

    age_bucket = adapted_layers["age_disc"](inputs["Age"])
    age_onehot = adapted_layers["age_enc"](age_bucket)
    encoded_parts.append(keras.layers.Flatten(name="age_bin_flat")(age_onehot))

    for col in cat_int_cols:
        inp = keras.Input(shape=(1,), dtype="int32", name=col)
        inputs[col] = inp
        idx = adapted_layers[f"int_lookup_{col}"](inp)
        oh = adapted_layers[f"cat_enc_{col}"](idx)
        encoded_parts.append(keras.layers.Flatten(name=f"cat_flat_{col}")(oh))

    for col in cat_str_cols:
        inp = keras.Input(shape=(1,), dtype="string", name=col)
        inputs[col] = inp
        lookup = adapted_layers[f"str_lookup_{col}"]
        idx = lookup(inp)
        vocab_size = lookup.vocabulary_size()
        if vocab_size <= 24:
            oh = keras.layers.CategoryEncoding(
                num_tokens=vocab_size,
                output_mode="one_hot",
                name=f"str_onehot_{col}",
            )(idx)
            encoded_parts.append(keras.layers.Flatten(name=f"str_flat_{col}")(oh))
        else:
            emb_dim = min(16, max(4, int(round(np.sqrt(vocab_size)))))
            emb = keras.layers.Embedding(vocab_size, emb_dim, name=f"str_emb_{col}")(idx)
            encoded_parts.append(keras.layers.Flatten(name=f"str_emb_flat_{col}")(emb))

    cross_inp = keras.Input(shape=(1,), dtype="string", name="BreedColorCross")
    inputs["BreedColorCross"] = cross_inp
    hashed = adapted_layers["breed_color_hash"](cross_inp)
    hash_emb = keras.layers.Embedding(hash_bins, 12, name="hash_cross_emb")(hashed)
    encoded_parts.append(keras.layers.Flatten(name="hash_cross_flat")(hash_emb))

    tabular_features = keras.layers.Concatenate(name="tabular_encoded")(encoded_parts)
    return inputs, tabular_features
