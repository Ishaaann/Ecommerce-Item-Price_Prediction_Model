## I am currently in process of improving this model
# 🏷️ Multimodal Product Price Prediction

This project focuses on predicting product prices from a large-scale multimodal dataset, which combined textual product descriptions and corresponding product images. The effort was part of a competitive machine learning challenge, utilizing a dataset comprising **75,000 training samples** and **75,000 test samples**.

## 📊 Performance and Evaluation

The primary evaluation metric for this task was the **Symmetric Mean Absolute Percentage Error (SMAPE)**.

| Metric | Score Achieved | Rank (Peak) |
| :--- | :--- | :--- |
| **SMAPE** | **50.032** | **182** |

While the final score did not meet the performance threshold of the top-tier competitors (top 50 scoring below 45), the result represents a robust foundational effort and a significant learning experience for the team.

## ⚙️ Modeling Strategy and Key Findings

Our initial approach involved leveraging multimodal architectures to extract features from both text and image modalities.

### Initial Multimodal Strategy (QWEN)

* **Model:** QWEN for combined text and image feature extraction.
* **Outcome:** Early experimentation with the image modality, specifically using the QWEN framework, revealed a significant challenge. The image features introduced considerable **noise** and did not generalize effectively across the diverse product categories, leading to performance degradation.

### Pivoted Unimodal Strategy (Text-Only)

* **Decision:** Due to the instability of the image features, the team pivoted the focus exclusively to the **text modality** (product descriptions).
* **Best Model:** A **DistilBERT-based model** was employed for sequence processing and feature extraction, which demonstrated the most stable and performant results among the unimodal experiments. 
* **Result:** This text-only focus resulted in a slight, yet measurable, improvement in the final SMAPE score compared to the initial multimodal attempts.
