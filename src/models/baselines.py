import keras

from src.data.image_utils import NUM_IMAGE_STATS
from src.models.layers import (
    AdditiveAttention,
    CoralOrdinalHead,
    EngineeredTabularFeatures,
    EngineeredTextStats,
    EnsureNonEmptyTokens,
    ExtractPrimaryFeatureMap,
    FlattenPhotos,
    MCDropout,
    SafePhotoMask,
    SublinearUnitNorm,
    UnflattenPhotoVectors,
)
from src.models.preprocessing import (
    adapt_engineered_tabular_norm,
    adapt_engineered_text_norm,
    adapt_image_stats_norm,
    adapt_tabular_layers,
    adapt_text_vectorizer,
    adapt_tfidf_vectorizer,
    build_glove_matrix,
    build_tabular_preprocessor_graph,
)


def make_output_head(target_mode, num_classes=5, heteroscedastic=True, name="output_head"):
    if target_mode == "coral":
        return CoralOrdinalHead(
            num_classes=num_classes,
            heteroscedastic=heteroscedastic,
            name=name,
        )
    if target_mode == "softmax":
        return keras.layers.Dense(num_classes, activation="softmax", name=name)
    raise ValueError(f"Unsupported target_mode: {target_mode}")


def build_tabular_inputs_and_features(cfg, train_df):
    """Pure structured tabular + Name preprocessing graph (shared by Tabular-only & Multimodal)."""
    adapted = adapt_tabular_layers(train_df, cfg)
    tab_inputs, tab_vec = build_tabular_preprocessor_graph(cfg, adapted)
    name_input = keras.Input(shape=(1,), dtype="string", name="Name")
    has_image_input = keras.Input(shape=(1,), dtype="float32", name="has_image")

    eng_raw = EngineeredTabularFeatures(name="engineered_tabular_features")(
        [
            tab_inputs["Age"],
            tab_inputs["Fee"],
            tab_inputs["PhotoAmt"],
            tab_inputs["Quantity"],
            tab_inputs["VideoAmt"],
            tab_inputs["Breed1Name"],
            tab_inputs["Breed2Name"],
            tab_inputs["Color1"],
            tab_inputs["Color2"],
            tab_inputs["Color3"],
            tab_inputs["Vaccinated"],
            tab_inputs["Dewormed"],
            tab_inputs["Sterilized"],
            name_input,
            has_image_input,
        ]
    )
    eng_norm = adapt_engineered_tabular_norm(train_df)(eng_raw)
    tab_all = keras.layers.Concatenate(name="tab_plus_eng")([tab_vec, eng_norm])
    all_inputs = {**tab_inputs, "Name": name_input, "has_image": has_image_input}
    return all_inputs, tab_all, eng_norm


def build_sequential_tabular_head(
    input_dim,
    hidden_units=160,
    dropout_rate=0.35,
    mc_dropout_rate=0.30,
    target_mode="coral",
    heteroscedastic=True,
    num_classes=5,
):
    """Keras Sequential API tabular classifier with multi-layer MC Dropout."""
    return keras.Sequential(
        [
            keras.Input(shape=(input_dim,), name="tabular_vec_in"),
            keras.layers.Dense(hidden_units, use_bias=False, name="tab_seq_dense1"),
            keras.layers.BatchNormalization(name="tab_seq_bn1"),
            keras.layers.Activation("relu", name="tab_seq_act1"),
            MCDropout(dropout_rate, name="tab_seq_mcdrop1"),
            keras.layers.Dense(hidden_units // 2, use_bias=False, name="tab_seq_dense2"),
            keras.layers.BatchNormalization(name="tab_seq_bn2"),
            keras.layers.Activation("relu", name="tab_seq_act2"),
            MCDropout(mc_dropout_rate, name="tab_seq_mcdrop2"),
            make_output_head(target_mode, num_classes, heteroscedastic=heteroscedastic, name="output_head"),
        ],
        name="tabular_sequential_classifier",
    )


def build_tabular_baseline(
    cfg,
    train_df,
    target_mode="coral",
    heteroscedastic=True,
    hidden_units=160,
    dropout_rate=0.35,
    mc_dropout_rate=0.30,
):
    inputs, tab_all, _ = build_tabular_inputs_and_features(cfg, train_df)
    head = build_sequential_tabular_head(
        input_dim=int(tab_all.shape[-1]),
        hidden_units=hidden_units,
        dropout_rate=dropout_rate,
        mc_dropout_rate=mc_dropout_rate,
        target_mode=target_mode,
        heteroscedastic=heteroscedastic,
        num_classes=int(cfg["project"]["num_classes"]),
    )
    return keras.Model(inputs=inputs, outputs=head(tab_all), name=f"tabular_baseline_{target_mode}")


def build_vision_encoder(
    cfg,
    train_df=None,
    weights="imagenet",
    backbone_name=None,
    has_image_input=None,
):
    """Shared CNN backbone over up to M=3 pet photos pooled by mask-aware AdditiveAttention."""
    image_size = int(cfg["vision"]["image_size"])
    max_photos = int(cfg["vision"].get("max_photos", 3))
    bb_name = backbone_name or cfg["vision"].get("backbone", "EfficientNetV2S")

    images_input = keras.Input(shape=(max_photos, image_size, image_size, 3), dtype="float32", name="images")
    image_mask_input = keras.Input(shape=(max_photos,), dtype="float32", name="image_mask")
    if has_image_input is None:
        has_image_input = keras.Input(shape=(1,), dtype="float32", name="has_image")
    image_stats_input = keras.Input(shape=(NUM_IMAGE_STATS,), dtype="float32", name="image_stats")

    backbone_cls = getattr(keras.applications, bb_name)
    raw_backbone = backbone_cls(
        include_top=False,
        weights=weights,
        input_shape=(image_size, image_size, 3),
        include_preprocessing=True,
    )
    backbone = keras.Model(
        inputs=raw_backbone.input,
        outputs=raw_backbone.output,
        name="vision_backbone",
    )
    backbone.trainable = False

    # Single batched CNN call over (B * M, H, W, 3) is 3x faster to trace & execute than an M-way loop.
    flat_imgs = FlattenPhotos(name="flatten_photos")(images_input)
    flat_fmaps = keras.layers.Identity(name="primary_conv_features")(backbone(flat_imgs))
    flat_gaps = keras.layers.GlobalAveragePooling2D(name="vision_slot_gap")(flat_fmaps)

    if max_photos == 1:
        pooled_cnn = flat_gaps
    else:
        stacked = UnflattenPhotoVectors(max_photos=max_photos, name="unflatten_photo_features")(flat_gaps)
        stacked = keras.layers.Dropout(0.35, name="vision_pre_attn_drop")(stacked)
        safe_mask = SafePhotoMask(name="safe_photo_mask")(image_mask_input)
        pooled_cnn = AdditiveAttention(units=64, name="vision_photo_attention")(stacked, mask=safe_mask)

    stats_norm_layer = (
        adapt_image_stats_norm(train_df)
        if train_df is not None
        else keras.layers.Normalization(axis=-1, name="img_stats_norm")
    )
    stats_norm = stats_norm_layer(image_stats_input)
    stats_gated = keras.layers.Multiply(name="img_stats_gated")([stats_norm, has_image_input])

    vision_raw = keras.layers.Concatenate(name="vision_raw_anchor")([pooled_cnn, stats_gated])
    vision_inputs = {
        "images": images_input,
        "image_mask": image_mask_input,
        "has_image": has_image_input,
        "image_stats": image_stats_input,
    }
    return vision_inputs, vision_raw, backbone.name


def build_vision_baseline(
    cfg,
    train_df=None,
    target_mode="coral",
    heteroscedastic=True,
    weights="imagenet",
    backbone_name=None,
    projection_dim=None,
    dropout_rate=0.35,
    mc_dropout_rate=0.30,
):
    proj_dim = projection_dim or int(cfg["vision"]["projection_dim"])
    inputs, vision_raw, backbone_submodel_name = build_vision_encoder(
        cfg,
        train_df=train_df,
        weights=weights,
        backbone_name=backbone_name,
    )

    v_in = keras.Input(shape=(int(vision_raw.shape[-1]),), name="vis_head_raw_in")
    hi_in = keras.Input(shape=(1,), name="vis_head_has_img_in")
    x = MCDropout(dropout_rate, name="vision_gap_mcdrop")(v_in)
    x = keras.layers.Dense(proj_dim, use_bias=False, name="vision_proj_dense")(x)
    x = keras.layers.BatchNormalization(name="vision_proj_bn")(x)
    x = keras.layers.Activation("relu", name="vision_proj_act")(x)
    x = MCDropout(mc_dropout_rate, name="vision_proj_mcdrop")(x)
    gated = keras.layers.Multiply(name="vision_gated")([x, hi_in])
    fused = keras.layers.Concatenate(name="vision_fused")([gated, hi_in])
    out = make_output_head(
        target_mode,
        int(cfg["project"]["num_classes"]),
        heteroscedastic=heteroscedastic,
        name="output_head",
    )(fused)
    stochastic_head = keras.Model(inputs=[v_in, hi_in], outputs=out, name="stochastic_mlp_head")

    outputs = stochastic_head([vision_raw, inputs["has_image"]])
    model = keras.Model(inputs=inputs, outputs=outputs, name=f"vision_baseline_{target_mode}")
    return model, backbone_submodel_name


def build_text_encoders(
    cfg,
    train_df,
    seq_vectorizer,
    tfidf_vectorizer,
    desc_input=None,
    name_input=None,
    glove_index=None,
    lstm_units=None,
    dropout_rate=0.35,
    freeze_glove=True,
):
    """Deterministic text encoders (GloVe BiLSTM+Attention, normalized TF-IDF, lexical stats)."""
    emb_dim = int(cfg["text"]["embedding_dim"])
    rnn_units = lstm_units or int(cfg["text"]["lstm_units"])
    vocab = seq_vectorizer.get_vocabulary()

    if desc_input is None:
        desc_input = keras.Input(shape=(1,), dtype="string", name="Description")
    if name_input is None:
        name_input = keras.Input(shape=(1,), dtype="string", name="Name")

    tokens = EnsureNonEmptyTokens(name="desc_nonempty_tokens")(seq_vectorizer(desc_input))
    if glove_index is not None:
        glove_mat, hits = build_glove_matrix(vocab, glove_index, emb_dim=emb_dim)
        print(f"GloVe {emb_dim}d vocab hit rate: {hits}/{len(vocab)} ({hits / max(1, len(vocab)) * 100:.1f}%)")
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

    s = keras.layers.SpatialDropout1D(min(0.4, dropout_rate), name="desc_spatial_drop")(emb)
    # Keep recurrent_dropout=0.0 so GPU training uses fast cuDNN LSTM kernels.
    s = keras.layers.Bidirectional(
        keras.layers.LSTM(rnn_units, return_sequences=True, recurrent_dropout=0.0),
        name="desc_bilstm",
    )(s)
    seq_anchor = AdditiveAttention(units=rnn_units, name="desc_attention")(s)

    tfidf_raw = keras.layers.Flatten(name="tfidf_flat")(tfidf_vectorizer(desc_input))
    tfidf_anchor = SublinearUnitNorm(name="tfidf_sublinear_unitnorm")(tfidf_raw)

    text_stats_raw = EngineeredTextStats(name="engineered_text_stats")(desc_input)
    text_stats_anchor = adapt_engineered_text_norm(train_df)(text_stats_raw)

    text_inputs = {"Description": desc_input, "Name": name_input}
    return text_inputs, seq_anchor, tfidf_anchor, text_stats_anchor


def build_text_baseline(
    cfg,
    train_df,
    target_mode="coral",
    heteroscedastic=True,
    glove_index=None,
    lstm_units=None,
    dropout_rate=0.35,
    mc_dropout_rate=0.30,
):
    seq_vec = adapt_text_vectorizer(train_df, cfg)
    tfidf_vec = adapt_tfidf_vectorizer(train_df, cfg)
    inputs, seq_anchor, tfidf_anchor, stats_anchor = build_text_encoders(
        cfg,
        train_df,
        seq_vec,
        tfidf_vec,
        glove_index=glove_index,
        lstm_units=lstm_units,
        dropout_rate=dropout_rate,
    )

    s_in = keras.Input(shape=(int(seq_anchor.shape[-1]),), name="txt_seq_in")
    tf_in = keras.Input(shape=(int(tfidf_anchor.shape[-1]),), name="txt_tfidf_in")
    st_in = keras.Input(shape=(int(stats_anchor.shape[-1]),), name="txt_stats_in")

    s = MCDropout(dropout_rate, name="desc_mcdrop")(s_in)
    tf_x = MCDropout(0.60, name="tfidf_mcdrop1")(tf_in)
    tf_x = keras.layers.Dense(64, use_bias=False, name="tfidf_dense")(tf_x)
    tf_x = keras.layers.BatchNormalization(name="tfidf_bn")(tf_x)
    tf_x = keras.layers.Activation("relu", name="tfidf_act")(tf_x)
    tf_x = MCDropout(mc_dropout_rate, name="tfidf_mcdrop2")(tf_x)

    comb = keras.layers.Concatenate(name="text_concat")([s, tf_x, st_in])
    comb = keras.layers.Dense(80, use_bias=False, name="desc_proj_dense")(comb)
    comb = keras.layers.BatchNormalization(name="desc_proj_bn")(comb)
    comb = keras.layers.Activation("relu", name="desc_proj_act")(comb)
    comb = MCDropout(mc_dropout_rate, name="text_head_mcdrop")(comb)
    out = make_output_head(
        target_mode,
        int(cfg["project"]["num_classes"]),
        heteroscedastic=heteroscedastic,
        name="output_head",
    )(comb)
    stochastic_head = keras.Model(inputs=[s_in, tf_in, st_in], outputs=out, name="stochastic_mlp_head")

    outputs = stochastic_head([seq_anchor, tfidf_anchor, stats_anchor])
    return keras.Model(inputs=inputs, outputs=outputs, name=f"text_baseline_{target_mode}")
