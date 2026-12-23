# Bayan – Bilingual Citizen Feedback Analysis System

**Developed by:** Rand Alrabiah  
**Program:** Natural Language Processing with Transformers | SDAIA Academy

## Project Overview

Bayan is a bilingual NLP system that analyzes citizen feedback in Arabic and English, including Arabic dialects. It combines traditional machine learning and pretrained Transformer models to convert unstructured feedback into structured information.

## Problem Description

Citizen feedback can contain different topics, sentiments, dialects, and personal information. Manually reviewing large volumes of messages is time-consuming and can make it difficult to identify recurring issues.

Bayan helps organize this feedback by classifying messages, masking common types of personal information, extracting named entities, and retrieving similar cases.

The project also includes extractive question answering as an extension.

## Dataset and Models Used

The project uses the Bayan feedback dataset provided by SDAIA Academy, containing 12,000 original records. Missing values, empty messages, and duplicate texts were removed before splitting the data.

- Training Set: 70%
- Validation Set: 15%
- Testing Set: 15%

The training set contained 8,046 records.

| Component | Model or Method |
|---|---|
| Preprocessing and PII Masking | Unicode Normalization and Regular Expressions (`bayan-preproc-v1`) |
| Baseline Classification | TF-IDF + LinearSVC |
| Topic Classification | `bert-base-multilingual-cased` |
| Sentiment Analysis | `bert-base-multilingual-cased` |
| Dialect-Aware Classification | Multilingual BERT with Gulf dialect oversampling |
| Named Entity Recognition | `Davlan/xlm-roberta-base-ner-hrl` |
| Semantic Search | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Vector Index | FAISS |
| Re-ranking | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Extractive Question Answering | `deepset/xlm-roberta-base-squad2` |

Multilingual BERT was selected because it supports both Arabic and English. TF-IDF with LinearSVC provides a traditional classification baseline, while multilingual embeddings and a Cross-Encoder support semantic search and relevance-based re-ranking.

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Epochs | 2 |
| Batch Size | 8 |
| Learning Rate | 2e-5 |
| Maximum Token Length | 128 |
| Random Seed | 42 |

## Workflow / Architecture

```text
Citizen Feedback (Arabic / English)
                 |
                 v
     Preprocessing and PII Masking
                 |
                 v
Topic Classification | Sentiment Analysis | NER
                 |
                 v
     Semantic Search (15 Candidates)
                 |
                 v
       Re-ranking (Top 3 Results)
                 |
                 v
       Structured JSON Response
```

The JSON response includes:

- Masked feedback text
- Predicted topic
- Predicted sentiment
- Named entity types and positions
- Similar-case identifiers and relevance scores

A separate extractive question-answering component retrieves answers from service documents and can abstain when an answer is unavailable.

## Results and Evaluation

### Classification Results

The classification models were evaluated using Accuracy and Macro-F1 on the held-out test set.

| Task | Model | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Topic | TF-IDF + SVM | 80.5% | 80.4% |
| Topic | Multilingual BERT | **88.9%** | **89.4%** |
| Sentiment | TF-IDF + SVM | 88.3% | 88.1% |
| Sentiment | Multilingual BERT | **90.6%** | **90.4%** |

Multilingual BERT outperformed the baseline in both classification tasks.

- Topic Classification Macro-F1 improved by 9.0 percentage points.
- Sentiment Classification Macro-F1 improved by 2.3 percentage points.

### Dialect-Aware Evaluation

| Model | Gulf Macro-F1 | Test Examples |
|---|---:|---:|
| Original BERT | 86.5% | 406 |
| Dialect-Aware BERT | 86.3% | 406 |

Gulf dialect examples were oversampled in the training set only, increasing their representation from 24.9% to 39.9%.

However, the dialect-aware model did not outperform the original BERT model. Its Macro-F1 decreased slightly by 0.2 percentage points.

### PII Masking

The preprocessing function successfully masked phone and ID patterns in the synthetic test example. Comprehensive PII recall was not established, and the current implementation may not detect all types of personal information.

### Named Entity Recognition

A pretrained multilingual NER model was used to demonstrate the extraction of named entities such as people, organizations, and locations.

### Semantic Search and Re-ranking

The FAISS index contained 8,046 training documents. The system retrieved 15 candidate documents and used a Cross-Encoder to return the top three results.

Re-ranking changed the order of the retrieved results. However, retrieval quality was evaluated qualitatively rather than through quantitative retrieval metrics.

### Question Answering

The extractive question-answering model successfully answered a question about service operating hours.

For the unanswerable question, the model correctly returned `None`, demonstrating its ability to abstain when the requested information was unavailable.

Both tested examples were successful, but a larger evaluation is needed to establish overall QA performance.

## Technologies Used

- Python
- Google Colab
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Sentence Transformers
- Scikit-learn
- Pandas
- NumPy
- FAISS
- Matplotlib
- Regular Expressions (Regex)
- JSON

## How to Run the Project

1. Open the Bayan project notebook in Google Colab.
2. Enable a GPU from Runtime > Change runtime type.
3. Install the required libraries using the notebook's installation cells.
4. Restart the session if required after updating dependencies.
5. Mount Google Drive.
6. Update the dataset path to the authorized Bayan CSV location.
7. Run the remaining notebook cells in order.
8. Train and evaluate the classification models.
9. Test the integrated Bayan system and question-answering component.
10. Review the final evaluation results.

Access to the authorized Bayan dataset is required. The dataset is not included in this repository due to privacy and data-sharing restrictions.

## Limitations and Future Improvements

### Limitations

- Regex-based PII masking may not detect all sensitive information.
- Classification performance may vary across languages and dialects.
- Gulf dialect oversampling did not improve classification performance in this experiment.
- NER may incorrectly identify or miss named entities.
- Semantic search may retrieve irrelevant results.
- Question-answering performance was evaluated using only two examples.

### Future Improvements

- Develop more comprehensive PII detection methods.
- Improve Arabic dialect representation.
- Experiment with alternative multilingual models.
- Optimize model hyperparameters using validation data.
- Improve classification performance through error analysis.
- Evaluate NER using entity-level F1-score.
- Evaluate semantic search using Recall@K and MRR.
- Expand question-answering evaluation using more answerable and unanswerable questions.

## SDAIA Academy GitHub Repository

[GitHub Repository Link](https://github.com/SDAIAAcademy)

## Acknowledgment

This project was developed as part of the Natural Language Processing with Transformers program at SDAIA Academy.
