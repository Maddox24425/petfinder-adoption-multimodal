import keras

from src.models.baselines import (
    build_tabular_inputs_and_features,
    build_text_encoders,
    build_vision_encoder,
    make_output_head,
)
from src.models.layers import MCDropout
from src.models.preprocessing import adapt_text_vectorizer, adapt_tfidf_vectorizer


def build_multimodal_model(
    cfg,
    train_df,
    target_mode="coral",
    heteroscedastic=None,
    weights="imagenet",
    glove_index=None,
    backbone_name=None,
    tabular_units=None,
    vision_proj_dim=None,
    text_lstm_units=None,
    fusion_units=None,
    dropout_rate=None,
    mc_dropout_rate=None,
):
    tr = cfg["training"]
    t_units = int(tabular_units or tr.get("tabular_units", 160))
    v_proj = int(vision_proj_dim or cfg["vision"]["projection_dim"])
    f_units = int(fusion_units or tr["fusion_units"])
    drop = float(dropout_rate if dropout_rate is not None else tr["dropout_rate"])
    mc_drop = float(mc_dropout_rate if mc_dropout_rate is not None else tr["mc_dropout_rate"])
    het = bool(
        heteroscedastic if heteroscedastic is not None else tr.get("heteroscedastic_coral", True)
    )

    # 1. Deterministic encoders (computed once during inference before fast vectorized MC passes)
    tab_inputs, tab_all, eng_tab_norm = build_tabular_inputs_and_features(cfg, train_df)

    vision_inputs, vision_raw, backbone_submodel_name = build_vision_encoder(
        cfg,
        train_df=train_df,
        weights=weights,
        backbone_name=backbone_name,
        has_image_input=tab_inputs["has_image"],
    )

    seq_vec = adapt_text_vectorizer(train_df, cfg)
    tfidf_vec = adapt_tfidf_vectorizer(train_df, cfg)
    desc_input = keras.Input(shape=(1,), dtype="string", name="Description")
    _, text_seq_anchor, text_tfidf_anchor, text_stats_anchor = build_text_encoders(
        cfg,
        train_df,
        seq_vec,
        tfidf_vec,
        desc_input=desc_input,
        name_input=tab_inputs["Name"],
        glove_index=glove_index,
        lstm_units=text_lstm_units,
        dropout_rate=drop,
    )

    # 2. Stochastic multi-branch MLP + Wide-and-Deep Fusion Head (multi-layer MC Dropout across all branches)
    in_tab_all = keras.Input(shape=(int(tab_all.shape[-1]),), name="head_tab_all")
    in_eng_tab = keras.Input(shape=(int(eng_tab_norm.shape[-1]),), name="head_eng_tab")
    in_vis_raw = keras.Input(shape=(int(vision_raw.shape[-1]),), name="head_vis_raw")
    in_txt_seq = keras.Input(shape=(int(text_seq_anchor.shape[-1]),), name="head_txt_seq")
    in_txt_tfidf = keras.Input(shape=(int(text_tfidf_anchor.shape[-1]),), name="head_txt_tfidf")
    in_txt_stats = keras.Input(shape=(int(text_stats_anchor.shape[-1]),), name="head_txt_stats")
    in_has_img = keras.Input(shape=(1,), name="head_has_img")

    # Tabular MLP
    t = keras.layers.Dense(t_units, use_bias=False, name="tab_dense1")(in_tab_all)
    t = keras.layers.BatchNormalization(name="tab_bn1")(t)
    t = keras.layers.Activation("relu", name="tab_act1")(t)
    t = MCDropout(drop, name="tab_mcdrop1")(t)
    t = keras.layers.Dense(t_units // 2, use_bias=False, name="tab_dense2")(t)
    t = keras.layers.BatchNormalization(name="tab_bn2")(t)
    t = keras.layers.Activation("relu", name="tab_act2")(t)
    tab_emb = MCDropout(mc_drop * 0.8, name="tab_mcdrop2")(t)

    # Vision projection MLP (gated by has_image)
    v = MCDropout(drop, name="vision_gap_mcdrop")(in_vis_raw)
    v = keras.layers.Dense(v_proj, use_bias=False, name="vision_proj_dense")(v)
    v = keras.layers.BatchNormalization(name="vision_proj_bn")(v)
    v = keras.layers.Activation("relu", name="vision_proj_act")(v)
    v = MCDropout(mc_drop * 0.8, name="vision_proj_mcdrop")(v)
    vision_emb = keras.layers.Multiply(name="vision_gated")([v, in_has_img])

    # Text projection MLP
    s = MCDropout(drop, name="desc_mcdrop")(in_txt_seq)
    tf_x = MCDropout(0.60, name="tfidf_mcdrop1")(in_txt_tfidf)
    tf_x = keras.layers.Dense(64, use_bias=False, name="tfidf_dense")(tf_x)
    tf_x = keras.layers.BatchNormalization(name="tfidf_bn")(tf_x)
    tf_x = keras.layers.Activation("relu", name="tfidf_act")(tf_x)
    tf_x = MCDropout(mc_drop, name="tfidf_mcdrop2")(tf_x)
    tx = keras.layers.Concatenate(name="text_concat")([s, tf_x, in_txt_stats])
    tx = keras.layers.Dense(80, use_bias=False, name="desc_proj_dense")(tx)
    tx = keras.layers.BatchNormalization(name="desc_proj_bn")(tx)
    tx = keras.layers.Activation("relu", name="desc_proj_act")(tx)
    text_emb = MCDropout(mc_drop * 0.8, name="text_proj_mcdrop")(tx)

    # Wide-and-Deep fusion head
    fused = keras.layers.Concatenate(name="fused_embedding")(
        [tab_emb, in_eng_tab, vision_emb, text_emb, in_txt_stats, in_has_img]
    )
    x = keras.layers.Dense(f_units, use_bias=False, name="fusion_dense")(fused)
    x = keras.layers.BatchNormalization(name="fusion_bn")(x)
    x = keras.layers.Activation("relu", name="fusion_act")(x)
    x = MCDropout(mc_drop, name="fusion_mc_dropout")(x)
    head_out = make_output_head(
        target_mode,
        int(cfg["project"]["num_classes"]),
        heteroscedastic=het,
        name="output_head",
    )(x)

    stochastic_head = keras.Model(
        inputs=[in_tab_all, in_eng_tab, in_vis_raw, in_txt_seq, in_txt_tfidf, in_txt_stats, in_has_img],
        outputs=head_out,
        name="stochastic_mlp_head",
    )

    outputs = stochastic_head(
        [
            tab_all,
            eng_tab_norm,
            vision_raw,
            text_seq_anchor,
            text_tfidf_anchor,
            text_stats_anchor,
            tab_inputs["has_image"],
        ]
    )

    all_inputs = {**tab_inputs, **vision_inputs, "Description": desc_input}
    model = keras.Model(inputs=all_inputs, outputs=outputs, name=f"multimodal_{target_mode}")
    return model, backbone_submodel_name


def set_backbone_unfreeze(model, backbone_ref, unfreeze_top_n):
    """Unfreeze top N layers of the CNN backbone while keeping every BatchNormalization layer frozen."""
    if not backbone_ref:
        return 0

    if isinstance(backbone_ref, str):
        backbone = model.get_layer(backbone_ref)
        backbone.trainable = True
        backbone_layers = list(backbone.layers)
    else:
        name_to_layer = {layer.name: layer for layer in model.layers}
        backbone_layers = [name_to_layer[n] for n in backbone_ref if n in name_to_layer]

    for layer in backbone_layers:
        layer.trainable = False

    if unfreeze_top_n <= 0:
        if isinstance(backbone_ref, str):
            model.get_layer(backbone_ref).trainable = False
        return 0

    unfrozen = 0
    for layer in backbone_layers[-int(unfreeze_top_n) :]:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
            continue
        layer.trainable = True
        unfrozen += 1
    return unfrozen


def set_mc_dropout_enabled(model, enabled: bool) -> None:
    """Recursively toggle MCDropout stochasticity (used to keep Grad-CAM 100% deterministic)."""
    for layer in model.layers:
        if isinstance(layer, MCDropout):
            layer.mc_enabled = bool(enabled)
        elif hasattr(layer, "layers"):
            set_mc_dropout_enabled(layer, enabled)


def slice_encoder_and_head(model):
    """Return (deterministic_encoder, stochastic_head) using public Keras 3 layer outputs."""
    layer_names = {layer.name for layer in model.layers}

    if "stochastic_mlp_head" in layer_names:
        head = model.get_layer("stochastic_mlp_head")
        anchor_sets = [
            [
                "tab_plus_eng",
                "eng_tab_norm",
                "vision_raw_anchor",
                "desc_attention",
                "tfidf_sublinear_unitnorm",
                "eng_text_norm",
                "has_image",
            ],
            ["vision_raw_anchor", "has_image"],
            ["desc_attention", "tfidf_sublinear_unitnorm", "eng_text_norm"],
        ]
        for anchors in anchor_sets:
            if all(n in layer_names for n in anchors):
                outs = [model.get_layer(n).output for n in anchors]
                return keras.Model(inputs=model.inputs, outputs=outs), head

    if "tabular_sequential_classifier" in layer_names and "tab_plus_eng" in layer_names:
        head = model.get_layer("tabular_sequential_classifier")
        return keras.Model(inputs=model.inputs, outputs=model.get_layer("tab_plus_eng").output), head

    # Backwards compatibility for legacy v1 .keras models.
    fusion_chain = ["fusion_dense", "fusion_bn", "fusion_act", "fusion_mc_dropout", "output_head"]
    if "fused_embedding" in layer_names and all(n in layer_names for n in fusion_chain):
        fused_tensor = model.get_layer("fused_embedding").output
        encoder = keras.Model(inputs=model.inputs, outputs=fused_tensor)
        fused_in = keras.Input(shape=(int(fused_tensor.shape[-1]),), name="fast_fused_in")
        x = fused_in
        for name in fusion_chain:
            x = model.get_layer(name)(x)
        return encoder, keras.Model(inputs=fused_in, outputs=x)

    return None
