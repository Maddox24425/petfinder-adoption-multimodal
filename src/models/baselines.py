import keras

from src.models.layers import (
    AdditiveAttention,
    CoralOrdinalHead,
    EngineeredPetFeatures,
    EnsureNonEmptyTokens,
    MCDropout,
)
from src.models.preprocessing import (
    adapt_engineered_norm,
    adapt_tabular_layers,
    adapt_text_vectorizer,
    adapt_tfidf_vectorizer,
    build_glove_matrix,
    build_tabular_preprocessor_graph,
)


def make_output_head(target_mode, num_classes=5, name="output_head"):
    if target_mode == "coral":
        return CoralOrdinalHead(num_classes=num_classes, name=name)
    if target_mode == "softmax":
        return keras.layers.Dense(num_classes, activation="softmax", name=name)
    raise ValueError(f"Unsupported target_mode: {target_mode}")


def build_sequential_tabular_head(
    input_dim,
    hidden_units=160,
    dropout_rate=0.35,
    mc_dropout_rate=0.35,
    target_mode="coral",
    num_classes=5,
):
    return keras.Sequential(
        [
            keras.Input(shape=(input_dim,), name="tabular_vec_in"),
            keras.layers.Dense(hidden_units, use_bias=False, name="tab_seq_dense1"),
            keras.layers.BatchNormalization(name="tab_seq_bn1"),
            keras.layers.Activation("relu", name="tab_seq_act1"),
            keras.layers.Dropout(dropout_rate, name="tab_seq_drop1"),
            keras.layers.Dense(hidden_units // 2, use_bias=False, name="tab_seq_dense2"),
            keras.layers.BatchNormalization(name="tab_seq_bn2"),
            keras.layers.Activation("relu", name="tab_seq_act2"),
            MCDropout(mc_dropout_rate, name="tab_seq_mcdrop"),
            make_output_head(target_mode, num_classes, name="output_head"),
        ],
        name="tabular_sequential_classifier",
    )


def build_tabular_baseline(
    cfg,
    train_df,
    target_mode="coral",
    hidden_units=160,
    dropout_rate=0.35,
    mc_dropout_rate=0.35,
):
    adapted = adapt_tabular_layers(train_df, cfg)
    inputs, tab_vec = build_tabular_preprocessor_graph(cfg, adapted)
    desc_input = keras.Input(shape=(1,), dtype="string", name="Description")

    eng_raw = EngineeredPetFeatures(name="engineered_features")(
        [
            inputs["Age"],
            inputs["Fee"],
            inputs["PhotoAmt"],
            inputs["Quantity"],
            inputs["VideoAmt"],
            desc_input,
            inputs["Breed2Name"],
        ]
    )
    eng_norm = adapt_engineered_norm(train_df)(eng_raw)
    tab_all = keras.layers.Concatenate(name="tab_plus_eng")([tab_vec, eng_norm])

    head = build_sequential_tabular_head(
        input_dim=int(tab_all.shape[-1]),
        hidden_units=hidden_units,
        dropout_rate=dropout_rate,
        mc_dropout_rate=mc_dropout_rate,
        target_mode=target_mode,
        num_classes=int(cfg["project"]["num_classes"]),
    )
    all_inputs = {**inputs, "Description": desc_input}
    return keras.Model(inputs=all_inputs, outputs=head(tab_all), name=f"tabular_baseline_{target_mode}")


def build_vision_branch(
    cfg,
    weights="imagenet",
    backbone_name=None,
    projection_dim=None,
    dropout_rate=0.35,
):
    image_size = int(cfg["vision"]["image_size"])
    proj_dim = projection_dim or int(cfg["vision"]["projection_dim"])
    bb_name = backbone_name or cfg["vision"].get("backbone", "EfficientNetV2S")

    image_input = keras.Input(shape=(image_size, image_size, 3), dtype="float32", name="image")
    has_image_input = keras.Input(shape=(1,), dtype="float32", name="has_image")

    backbone_cls = getattr(keras.applications, bb_name)
    backbone = backbone_cls(
        include_top=False,
        weights=weights,
        input_tensor=image_input,
        include_preprocessing=True,
    )
    backbone_layer_names = [layer.name for layer in backbone.layers if layer.name != "image"]
    for layer in backbone.layers:
        layer.trainable = False

    x = keras.layers.GlobalAveragePooling2D(name="vision_gap")(backbone.output)
    x = keras.layers.Dropout(dropout_rate, name="vision_gap_drop")(x)
    x = keras.layers.Dense(proj_dim, use_bias=False, name="vision_proj_dense")(x)
    x = keras.layers.BatchNormalization(name="vision_proj_bn")(x)
    x = keras.layers.Activation("relu", name="vision_proj_act")(x)
    x = keras.layers.Dropout(dropout_rate * 0.8, name="vision_proj_drop")(x)

    # Zero out CNN features when a listing has no pet photo.
    gated = keras.layers.Multiply(name="vision_gated")([x, has_image_input])
    return {"image": image_input, "has_image": has_image_input}, gated, backbone_layer_names


def build_vision_baseline(
    cfg,
    target_mode="coral",
    weights="imagenet",
    backbone_name=None,
    projection_dim=None,
    dropout_rate=0.35,
    mc_dropout_rate=0.35,
):
    inputs, gated, backbone_names = build_vision_branch(
        cfg,
        weights=weights,
        backbone_name=backbone_name,
        projection_dim=projection_dim,
        dropout_rate=dropout_rate,
    )
    x = keras.layers.Concatenate(name="vision_fused")([gated, inputs["has_image"]])
    x = MCDropout(mc_dropout_rate, name="vision_mcdrop")(x)
    outputs = make_output_head(target_mode, int(cfg["project"]["num_classes"]))(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name=f"vision_baseline_{target_mode}")
    return model, backbone_names


def build_text_branch(
    cfg,
    seq_vectorizer,
    tfidf_vectorizer,
    desc_input=None,
    glove_index=None,
    lstm_units=None,
    dropout_rate=0.35,
    freeze_glove=True,
):
    emb_dim = int(cfg["text"]["embedding_dim"])
    rnn_units = lstm_units or int(cfg["text"]["lstm_units"])
    vocab = seq_vectorizer.get_vocabulary()

    if desc_input is None:
        desc_input = keras.Input(shape=(1,), dtype="string", name="Description")

    tokens = EnsureNonEmptyTokens(name="desc_nonempty_tokens")(seq_vectorizer(desc_input))
    if glove_index is not None:
        glove_mat = build_glove_matrix(vocab, glove_index, emb_dim=emb_dim)
        emb = keras.layers.Embedding(
            len(vocab),
            emb_dim,
            mask_zero=True,
            embeddings_initializer=keras.initializers.Constant(glove_mat),
            trainable=not freeze_glove,
            name="desc_emb",
        )(tokens)
    else:
        emb = keras.layers.Embedding(len(vocab), emb_dim, mask_zero=True, name="desc_emb")(tokens)

    s = keras.layers.Dropout(dropout_rate, name="desc_emb_drop")(emb)
    # Keep recurrent_dropout=0.0 so GPU training uses fast cuDNN LSTM kernels.
    s = keras.layers.Bidirectional(
        keras.layers.LSTM(rnn_units, return_sequences=True, recurrent_dropout=0.0),
        name="desc_bilstm",
    )(s)
    s = AdditiveAttention(units=rnn_units, name="desc_attention")(s)
    s = keras.layers.Dropout(dropout_rate, name="desc_drop")(s)

    tf_x = keras.layers.Flatten(name="tfidf_flat")(tfidf_vectorizer(desc_input))
    tf_x = keras.layers.Dropout(0.55, name="tfidf_drop")(tf_x)
    tf_x = keras.layers.Dense(48, use_bias=False, name="tfidf_dense")(tf_x)
    tf_x = keras.layers.BatchNormalization(name="tfidf_bn")(tf_x)
    tf_x = keras.layers.Activation("relu", name="tfidf_act")(tf_x)
    tf_x = keras.layers.Dropout(0.4, name="tfidf_drop2")(tf_x)

    comb = keras.layers.Concatenate(name="text_concat")([s, tf_x])
    comb = keras.layers.Dense(64, use_bias=False, name="desc_proj_dense")(comb)
    comb = keras.layers.BatchNormalization(name="desc_proj_bn")(comb)
    text_emb = keras.layers.Activation("relu", name="desc_proj_act")(comb)
    return {"Description": desc_input}, text_emb


def build_text_baseline(
    cfg,
    train_df,
    target_mode="coral",
    glove_index=None,
    lstm_units=None,
    dropout_rate=0.35,
    mc_dropout_rate=0.35,
):
    seq_vec = adapt_text_vectorizer(train_df, cfg)
    tfidf_vec = adapt_tfidf_vectorizer(train_df, cfg)
    inputs, text_emb = build_text_branch(
        cfg,
        seq_vec,
        tfidf_vec,
        glove_index=glove_index,
        lstm_units=lstm_units,
        dropout_rate=dropout_rate,
    )
    x = MCDropout(mc_dropout_rate, name="text_mcdrop")(text_emb)
    outputs = make_output_head(target_mode, int(cfg["project"]["num_classes"]))(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=f"text_baseline_{target_mode}")
