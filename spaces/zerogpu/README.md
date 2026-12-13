---
title: IndoBERT-RCNN Stunting Inference
sdk: gradio
sdk_version: 5.49.1
python_version: 3.12.12
app_file: app.py
---

Inference API for the CURE-IndoBERT Vercel application. The Space loads its
private checkpoint from Kaggle using the `KAGGLE_API_TOKEN` Space secret.

The public `/predict` API accepts a JSON array containing up to 32 clinical
notes and returns one label and confidence per note. Do not send identifying
information.
