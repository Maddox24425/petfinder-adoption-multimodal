| Model | Val / OOF QWK | Test QWK | Test Macro-F1 | Test Accuracy | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LightGBM Fair Tabular (Single Fold) | 0.3895 | 0.3483 | 0.2921 | 0.3387 | 1.0501 |
| LightGBM Fair Tabular (5-Fold CV) | 0.3755 | 0.3711 | 0.2894 | 0.3602 | 0.9588 |
| LightGBM Rich Serving-Safe (5-Fold CV) | 0.3875 | 0.3909 | 0.3001 | 0.3324 | 0.9512 |
| Tabular-only (Keras Sequential) | 0.3814 | 0.3515 | 0.3014 | 0.3418 | 0.9875 |
| Vision-only (Multi-Photo EfficientNetV2S) | 0.3440 | 0.3322 | 0.2716 | 0.3092 | 0.9973 |
| Text-only (GloVe 300d + BiLSTM + NormTFIDF) | 0.2139 | 0.1525 | 0.1761 | 0.2394 | 1.2040 |
| Full Multimodal v2 (Best Fold 1, Served .keras) | 0.4652 | 0.4075 | 0.3086 | 0.3588 | 0.9159 |
| Full Multimodal + LightGBM Blend (Served, a=0.59) | 0.4824 | 0.4144 | 0.3013 | 0.3691 | 0.8877 |
| 5-Fold Multimodal Keras Ensemble | 0.4187 | 0.4140 | 0.3034 | 0.3602 | 0.9092 |
| 5-Fold Multimodal + LightGBM Stack (a=0.61) | 0.4307 | 0.4171 | 0.3029 | 0.3566 | 0.8908 |
