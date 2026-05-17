# Part 3: NLP Sequence Modeling

## Project Objective
This project builds a basic Natural Language Processing pipeline for a text classification dataset. The goal is to understand how raw text is cleaned, converted into numerical vectors, and used in machine learning and sequence-based deep learning models.

The project compares a traditional text vectorization approach using TF-IDF with a sequence-based deep learning architecture using an Embedding layer and LSTM.

## Dataset
Dataset Source: https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing

Relevant dataset folder:

```text
part_3_nlp_sequence_modeling/
└── customer_support_text_classification.csv
```

Note: The dataset file is not included in this repository. Please download it from the shared Google Drive folder and place it in the same directory as the notebook before running.

## Problem Type
This is a supervised text classification problem. Each text record represents a customer support message, and the model learns to classify the message into one of the available target categories.

## Tasks Covered

1. Dataset understanding
   - Number of records
   - Target labels/classes
   - Sample text records
   - Average text length
   - Class distribution

2. Text preprocessing
   - Lowercasing
   - Removing unnecessary symbols and special characters
   - Tokenization
   - Stopword removal
   - Padding/truncating for sequence models

3. Text vectorization
   - TF-IDF vectorization
   - Tokenizer-based sequences
   - Explanation of why text must be converted into numerical vectors

4. Baseline model
   - Logistic Regression with TF-IDF
   - Evaluation using accuracy, precision, recall, and F1-score

5. Sequence model
   - Embedding layer
   - LSTM layer
   - Dense output layer
   - Sparse categorical crossentropy loss
   - Accuracy-based evaluation

6. Attention and Transformer reflection
   - Why RNNs struggle with long-term dependencies
   - How LSTMs improve memory
   - What attention solves
   - Why transformers are important in modern NLP and Generative AI

## Repository Structure

```text
part-3-nlp-sequence-modeling/
│
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── model_evaluation.csv
    ├── model_evaluation.png
    └── sample_predictions.txt
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TensorFlow/Keras

## How to Run

1. Download the dataset from the Google Drive link.
2. Place `customer_support_text_classification.csv` in the project folder.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Open and run the notebook:

```bash
jupyter notebook notebook.ipynb
```

## Model Summary

The baseline model uses TF-IDF vectorization with Logistic Regression. This approach converts each text document into a numerical vector based on word importance.

The sequence model uses tokenized word sequences, an Embedding layer, and an LSTM layer. This allows the model to consider word order and sequence patterns, which traditional Bag of Words or TF-IDF methods do not fully capture.

## Submission
Submit only the public GitHub repository link for Part 3.
