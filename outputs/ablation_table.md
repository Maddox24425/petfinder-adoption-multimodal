| Model | Val QWK | Test QWK | Test Macro-F1 | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| LightGBM (Tabular Ref) | 0.4046 | 0.3583 | 0.2902 | 0.3472 |
| Tabular-only (Sequential) | 0.4016 | 0.3523 | 0.2805 | 0.3369 |
| Vision-only (EfficientNetV2S) | 0.3582 | 0.3119 | 0.2639 | 0.3060 |
| Text-only (GloVe+BiLSTM+Attn+TFIDF) | 0.2128 | 0.1542 | 0.1974 | 0.2309 |
| Full Multimodal (CORAL + Stage 2) | 0.4468 | 0.4066 | 0.2908 | 0.3494 |
