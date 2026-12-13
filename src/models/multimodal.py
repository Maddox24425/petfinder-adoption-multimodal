import keras

from src.models.baselines import build_text_branch, build_vision_branch, make_output_head
from src.models.layers import EngineeredPetFeatures, MCDropout
from src.models.preprocessing import (
    adapt_engineered_norm,
    adapt_tabular_layers,
    adapt_text_vectorizer,
    adapt_tfidf_vectorizer,
    build_tabular_preprocessor_graph,
)


def build_multimodal_model(
    cfg,
    train_df,
    target_mode="coral",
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
    t_units = tabular_units or int(tr.get("tabular_units", 160))
    f_units = fusion_units or int(tr["fusion_units"])
    drop = dropout_rate if dropout_rate is not None else float(tr["dropout_rate"])
    mc_drop = mc_dropout_rate if mc_dropout_rate is not None else float(tr["mc_dropout_rate"])

    # Branch 1: Tabular + in-graph EngineeredPetFeatures
    adapted_tab = adapt_tabular_layers(train_df, cfg)
    tab_inputs, tab_vec = build_tabular_preprocessor_graph(cfg, adapted_tab)
    desc_input = keras.Input(shape=(1,), dtype="string", name="Description")

    eng_raw = EngineeredPetFeatures(name="engineered_features")(
        [
            tab_inputs["Age"],
            tab_inputs["Fee"],
            tab_inputs["PhotoAmt"],
            tab_inputs["Quantity"],
            tab_inputs["VideoAmt"],
            desc_input,
            tab_inputs["Breed2Name"],
        ]
    )
    eng_norm = adapt_engineered_norm(train_df)(eng_raw)
    tab_all = keras.layers.Concatenate(name="tab_plus_eng")([tab_vec, eng_norm])

    t = keras.layers.Dense(t_units, use_bias=False, name="tab_dense1")(tab_all)
    t = keras.layers.BatchNormalization(name="tab_bn1")(t)
    t = keras.layers.Activation("relu", name="tab_act1")(t)
    t = keras.layers.Dropout(drop, name="tab_drop1")(t)
    t = keras.layers.Dense(t_units // 2, use_bias=False, name="tab_dense2")(t)
    t = keras.layers.BatchNormalization(name="tab_bn2")(t)
    tab_emb = keras.layers.Activation("relu", name="tab_act2")(t)

    # Branch 2: Vision (EfficientNetV2 + has_image mask)
    vision_inputs, vision_emb, backbone_layer_names = build_vision_branch(
        cfg,
        weights=weights,
        backbone_name=backbone_name,
        projection_dim=vision_proj_dim,
        dropout_rate=drop,
    )

    # Branch 3: Text (GloVe + BiLSTM + Masked Attention + TF-IDF bigrams)
    seq_vec = adapt_text_vectorizer(train_df, cfg)
    tfidf_vec = adapt_tfidf_vectorizer(train_df, cfg)
    _, text_emb = build_text_branch(
        cfg,
        seq_vec,
        tfidf_vec,
        desc_input=desc_input,
        glove_index=glove_index,
        lstm_units=text_lstm_units,
        dropout_rate=drop,
    )

    # Wide-and-Deep style fusion head (keeps normalized domain signals accessible to the head)
    fused = keras.layers.Concatenate(name="fused_embedding")(
        [tab_emb, eng_norm, vision_emb, text_emb, vision_inputs["has_image"]]
    )
    x = keras.layers.Dense(f_units, use_bias=False, name="fusion_dense")(fused)
    x = keras.layers.BatchNormalization(name="fusion_bn")(x)
    x = keras.layers.Activation("relu", name="fusion_act")(x)
    x = MCDropout(mc_drop, name="fusion_mc_dropout")(x)
    outputs = make_output_head(target_mode, int(cfg["project"]["num_classes"]), name="output_head")(x)

    all_inputs = {**tab_inputs, **vision_inputs, "Description": desc_input}
    model = keras.Model(inputs=all_inputs, outputs=outputs, name=f"multimodal_{target_mode}")
    return model, backbone_layer_names


def set_backbone_unfreeze(model, backbone_layer_names, unfreeze_top_n):
    """Unfreeze top N backbone layers while keeping all backbone BatchNormalization layers frozen."""
    name_to_layer = {layer.name: layer for layer in model.layers}
    backbone_layers = [name_to_layer[n] for n in backbone_layer_names if n in name_to_layer]
    for layer in backbone_layers:
        layer.trainable = False

    if unfreeze_top_n <= 0:
        return 0

    unfrozen = 0
    for layer in backbone_layers[-unfreeze_top_n:]:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
            continue
        layer.trainable = True
        unfrozen += 1
    return unfrozen
