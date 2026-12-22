# Master Evaluation Report: Generative LLMs vs. Domain-Adapted Encoders
> Evaluation uses held-out articles. Saved scores may cover different test sets.

**Total Models Evaluated:** 14

## Part 1: Global Benchmark Leaderboard (SQuAD 2.0 Evaluation)
> Leaderboards rank by HasAns BERTScore. Paired scores are shown as Overall / HasAns (answerable articles).

| Model                    | Method        | Doc Count   | Abstention (NoAns)   | Missed Answer Rate   | Span F1     | Labeled Span F1   | SQuAD Token F1   | BERTScore   |
|:-------------------------|:--------------|:------------|:---------------------|:---------------------|:------------|:------------------|:-----------------|:------------|
| ConfliBERT cont-uncased  | Fine-tuned    | 1488        | 0.78                 | 0.09                 | 0.66 / 0.55 | 0.66 / 0.53       | 0.69 / 0.59      | 0.68 / 0.59 |
| ConfliBERT scr-cased     | Fine-tuned    | 1488        | 0.76                 | 0.1                  | 0.66 / 0.56 | 0.65 / 0.55       | 0.68 / 0.60      | 0.68 / 0.59 |
| ConfliBERT cont-cased    | Fine-tuned    | 1488        | 0.7                  | 0.09                 | 0.62 / 0.54 | 0.62 / 0.53       | 0.65 / 0.59      | 0.64 / 0.58 |
| BERT Base uncased        | Fine-tuned    | 1488        | 0.75                 | 0.13                 | 0.64 / 0.54 | 0.64 / 0.53       | 0.67 / 0.58      | 0.66 / 0.57 |
| Gemma 4 E4B              | Raw (NT)      | 1581        | 0.41                 | 0.01                 | 0.45 / 0.49 | 0.44 / 0.47       | 0.48 / 0.56      | 0.48 / 0.56 |
|                          | Raw (T)       | 1581        | 0.68                 | 0.04                 | 0.58 / 0.48 | 0.57 / 0.47       | 0.61 / 0.54      | 0.61 / 0.54 |
|                          | Cookbook (NT) | 1581        | 0.48                 | 0.02                 | 0.47 / 0.46 | 0.46 / 0.44       | 0.50 / 0.52      | 0.50 / 0.52 |
|                          | Cookbook (T)  | 1581        | 0.51                 | 0.02                 | 0.48 / 0.44 | 0.47 / 0.42       | 0.50 / 0.50      | 0.50 / 0.50 |
| ConfliBERT scr-uncased   | Fine-tuned    | 1488        | 0.82                 | 0.14                 | 0.67 / 0.52 | 0.66 / 0.50       | 0.69 / 0.56      | 0.69 / 0.55 |
| GPT-OSS 20B              | Raw (T)       | 1581        | 0.65                 | 0.01                 | 0.55 / 0.45 | 0.55 / 0.45       | 0.58 / 0.51      | 0.59 / 0.54 |
|                          | Raw (NT)      | 1581        | 0.63                 | 0.01                 | 0.54 / 0.45 | 0.54 / 0.45       | 0.57 / 0.51      | 0.58 / 0.54 |
|                          | Cookbook (T)  | 1581        | 0.63                 | 0.01                 | 0.35 / 0.08 | 0.33 / 0.02       | 0.36 / 0.10      | 0.36 / 0.10 |
|                          | Cookbook (NT) | 1581        | 0.65                 | 0.02                 | 0.37 / 0.08 | 0.34 / 0.02       | 0.38 / 0.10      | 0.38 / 0.10 |
| Nemotron 3 Nano Omni 33B | Raw (T)       | 1581        | 0.58                 | 0.01                 | 0.52 / 0.45 | 0.51 / 0.44       | 0.55 / 0.53      | 0.56 / 0.54 |
|                          | Raw (NT)      | 1581        | 0.39                 | 0.01                 | 0.43 / 0.47 | 0.42 / 0.45       | 0.46 / 0.53      | 0.46 / 0.53 |
|                          | Cookbook (NT) | 1581        | 0.57                 | 0.01                 | 0.51 / 0.46 | 0.50 / 0.44       | 0.55 / 0.53      | 0.55 / 0.53 |
|                          | Cookbook (T)  | 1581        | 0.67                 | 0.02                 | 0.55 / 0.43 | 0.54 / 0.42       | 0.58 / 0.50      | 0.58 / 0.50 |
| BERT Base cased          | Fine-tuned    | 1488        | 0.86                 | 0.23                 | 0.68 / 0.49 | 0.67 / 0.47       | 0.69 / 0.52      | 0.69 / 0.51 |
| Mistral Nemo 12B         | Raw (NT)      | 1581        | 0.58                 | 0.04                 | 0.51 / 0.43 | 0.50 / 0.42       | 0.53 / 0.48      | 0.53 / 0.49 |
|                          | Cookbook (NT) | 1581        | 0.55                 | 0.04                 | 0.46 / 0.37 | 0.46 / 0.37       | 0.49 / 0.44      | 0.50 / 0.45 |
| Llama 3.1 8B             | Raw (NT)      | 1581        | 0.03                 | 0                    | 0.21 / 0.39 | 0.20 / 0.38       | 0.25 / 0.48      | 0.25 / 0.48 |
|                          | Cookbook (NT) | 1581        | 0.04                 | 0                    | 0.22 / 0.39 | 0.21 / 0.37       | 0.26 / 0.48      | 0.26 / 0.48 |
| Mistral 7B               | Cookbook (NT) | 1581        | 0.52                 | 0.04                 | 0.45 / 0.38 | 0.45 / 0.37       | 0.48 / 0.44      | 0.48 / 0.45 |
|                          | Raw (NT)      | 1581        | 0.55                 | 0.06                 | 0.46 / 0.38 | 0.46 / 0.37       | 0.49 / 0.43      | 0.49 / 0.43 |
| Gemma 3 4B               | Raw (NT)      | 1581        | 0.01                 | 0.03                 | 0.17 / 0.34 | 0.17 / 0.32       | 0.21 / 0.41      | 0.21 / 0.42 |
|                          | Cookbook (NT) | 1581        | 0.1                  | 0.03                 | 0.18 / 0.26 | 0.18 / 0.26       | 0.21 / 0.33      | 0.23 / 0.36 |
| Vicuna 13B               | Raw (NT)      | 1581        | 0.28                 | 0.03                 | 0.28 / 0.29 | 0.28 / 0.27       | 0.31 / 0.34      | 0.31 / 0.34 |
|                          | Cookbook (NT) | 1581        | 0.01                 | 0                    | 0.02 / 0.04 | 0.02 / 0.03       | 0.03 / 0.05      | 0.03 / 0.05 |
| ConfliBERT scr-cased     | Pretrained    | 1581        | 0.94                 | 0.49                 | 0.53 / 0.13 | 0.53 / 0.13       | 0.56 / 0.18      | 0.55 / 0.17 |
| ConfliBERT scr-uncased   | Pretrained    | 1581        | 0.91                 | 0.47                 | 0.52 / 0.12 | 0.52 / 0.12       | 0.54 / 0.17      | 0.53 / 0.16 |
| BERT Base cased          | Pretrained    | 1581        | 0.89                 | 0.46                 | 0.48 / 0.08 | 0.48 / 0.08       | 0.50 / 0.12      | 0.50 / 0.12 |
| BERT Base uncased        | Pretrained    | 1581        | 0.89                 | 0.47                 | 0.48 / 0.08 | 0.48 / 0.08       | 0.51 / 0.12      | 0.51 / 0.12 |
| ConfliBERT cont-uncased  | Pretrained    | 1581        | 0.63                 | 0.44                 | 0.35 / 0.08 | 0.35 / 0.07       | 0.39 / 0.14      | 0.38 / 0.12 |
| ConfliBERT cont-cased    | Pretrained    | 1581        | 0.91                 | 0.55                 | 0.50 / 0.07 | 0.50 / 0.07       | 0.51 / 0.11      | 0.51 / 0.11 |

---

## Part 2: Task Complexity Breakdown

### Question 1 Leaderboard (Weapon & Force Extraction)
| Model                    | Method        | Doc Count   | Abstention (NoAns)   | Missed Answer Rate   | Span F1     | Labeled Span F1   | SQuAD Token F1   | BERTScore   |
|:-------------------------|:--------------|:------------|:---------------------|:---------------------|:------------|:------------------|:-----------------|:------------|
| ConfliBERT cont-uncased  | Fine-tuned    | 763         | 0.69                 | 0.06                 | 0.62 / 0.60 | 0.62 / 0.60       | 0.65 / 0.64      | 0.65 / 0.64 |
| ConfliBERT scr-cased     | Fine-tuned    | 763         | 0.67                 | 0.06                 | 0.62 / 0.61 | 0.62 / 0.61       | 0.65 / 0.65      | 0.64 / 0.64 |
| ConfliBERT cont-cased    | Fine-tuned    | 763         | 0.77                 | 0.08                 | 0.63 / 0.59 | 0.63 / 0.59       | 0.66 / 0.63      | 0.65 / 0.62 |
| BERT Base uncased        | Fine-tuned    | 763         | 0.85                 | 0.12                 | 0.63 / 0.57 | 0.63 / 0.57       | 0.66 / 0.61      | 0.66 / 0.61 |
| ConfliBERT scr-uncased   | Fine-tuned    | 763         | 0.71                 | 0.11                 | 0.59 / 0.56 | 0.59 / 0.56       | 0.62 / 0.60      | 0.62 / 0.59 |
| Gemma 4 E4B              | Raw (T)       | 811         | 0.28                 | 0                    | 0.46 / 0.50 | 0.46 / 0.50       | 0.51 / 0.56      | 0.51 / 0.56 |
|                          | Raw (NT)      | 811         | 0.11                 | 0                    | 0.42 / 0.49 | 0.42 / 0.49       | 0.47 / 0.56      | 0.47 / 0.56 |
|                          | Cookbook (NT) | 811         | 0.11                 | 0                    | 0.40 / 0.47 | 0.40 / 0.47       | 0.45 / 0.54      | 0.45 / 0.53 |
|                          | Cookbook (T)  | 811         | 0.01                 | 0                    | 0.36 / 0.44 | 0.36 / 0.44       | 0.40 / 0.50      | 0.40 / 0.50 |
| BERT Base cased          | Fine-tuned    | 763         | 0.88                 | 0.22                 | 0.59 / 0.52 | 0.59 / 0.52       | 0.62 / 0.55      | 0.61 / 0.54 |
| Nemotron 3 Nano Omni 33B | Raw (NT)      | 811         | 0.01                 | 0                    | 0.39 / 0.48 | 0.39 / 0.48       | 0.44 / 0.54      | 0.43 / 0.54 |
|                          | Raw (T)       | 811         | 0.07                 | 0                    | 0.37 / 0.44 | 0.37 / 0.44       | 0.43 / 0.52      | 0.44 / 0.53 |
|                          | Cookbook (T)  | 811         | 0.02                 | 0                    | 0.36 / 0.44 | 0.36 / 0.44       | 0.42 / 0.51      | 0.42 / 0.52 |
|                          | Cookbook (NT) | 811         | 0.01                 | 0                    | 0.36 / 0.45 | 0.36 / 0.45       | 0.42 / 0.52      | 0.42 / 0.52 |
| GPT-OSS 20B              | Raw (NT)      | 811         | 0.1                  | 0                    | 0.37 / 0.44 | 0.37 / 0.44       | 0.42 / 0.49      | 0.44 / 0.53 |
|                          | Raw (T)       | 811         | 0.13                 | 0                    | 0.38 / 0.44 | 0.38 / 0.44       | 0.42 / 0.49      | 0.45 / 0.52 |
|                          | Cookbook (NT) | 811         | 0                    | 0                    | 0.01 / 0.01 | 0.01 / 0.01       | 0.01 / 0.02      | 0.02 / 0.02 |
|                          | Cookbook (T)  | 811         | 0                    | 0                    | 0.01 / 0.01 | 0.01 / 0.01       | 0.01 / 0.01      | 0.01 / 0.01 |
| Mistral Nemo 12B         | Raw (NT)      | 811         | 0.02                 | 0                    | 0.37 / 0.45 | 0.37 / 0.45       | 0.40 / 0.50      | 0.41 / 0.51 |
|                          | Cookbook (NT) | 811         | 0                    | 0                    | 0.31 / 0.39 | 0.31 / 0.39       | 0.37 / 0.46      | 0.37 / 0.47 |
| Llama 3.1 8B             | Raw (NT)      | 811         | 0                    | 0                    | 0.31 / 0.39 | 0.31 / 0.39       | 0.38 / 0.48      | 0.38 / 0.47 |
|                          | Cookbook (NT) | 811         | 0.01                 | 0                    | 0.31 / 0.38 | 0.31 / 0.38       | 0.39 / 0.48      | 0.38 / 0.47 |
| Mistral 7B               | Cookbook (NT) | 811         | 0                    | 0                    | 0.32 / 0.40 | 0.32 / 0.40       | 0.37 / 0.46      | 0.38 / 0.47 |
|                          | Raw (NT)      | 811         | 0.01                 | 0                    | 0.32 / 0.40 | 0.32 / 0.40       | 0.37 / 0.46      | 0.37 / 0.46 |
| Gemma 3 4B               | Raw (NT)      | 811         | 0.05                 | 0.04                 | 0.27 / 0.33 | 0.27 / 0.33       | 0.33 / 0.40      | 0.34 / 0.41 |
|                          | Cookbook (NT) | 811         | 0                    | 0                    | 0.26 / 0.32 | 0.26 / 0.32       | 0.32 / 0.40      | 0.33 / 0.41 |
| Vicuna 13B               | Raw (NT)      | 811         | 0.01                 | 0.01                 | 0.24 / 0.29 | 0.24 / 0.29       | 0.27 / 0.34      | 0.28 / 0.34 |
|                          | Cookbook (NT) | 811         | 0                    | 0                    | 0.02 / 0.03 | 0.02 / 0.03       | 0.03 / 0.04      | 0.03 / 0.04 |
| ConfliBERT scr-cased     | Pretrained    | 811         | 0.69                 | 0.39                 | 0.26 / 0.16 | 0.26 / 0.16       | 0.31 / 0.21      | 0.30 / 0.21 |
| ConfliBERT scr-uncased   | Pretrained    | 811         | 0.56                 | 0.36                 | 0.23 / 0.15 | 0.23 / 0.15       | 0.27 / 0.20      | 0.26 / 0.19 |
| BERT Base uncased        | Pretrained    | 811         | 0.45                 | 0.35                 | 0.16 / 0.09 | 0.16 / 0.09       | 0.21 / 0.15      | 0.21 / 0.15 |
| BERT Base cased          | Pretrained    | 811         | 0.45                 | 0.34                 | 0.16 / 0.09 | 0.16 / 0.09       | 0.20 / 0.14      | 0.20 / 0.14 |
| ConfliBERT cont-cased    | Pretrained    | 811         | 0.58                 | 0.46                 | 0.19 / 0.09 | 0.19 / 0.09       | 0.22 / 0.13      | 0.22 / 0.13 |
| ConfliBERT cont-uncased  | Pretrained    | 811         | 0.54                 | 0.47                 | 0.17 / 0.07 | 0.17 / 0.07       | 0.21 / 0.13      | 0.20 / 0.12 |

### Question 2 Leaderboard (Infrastructure Damage & Categorization)
| Model                    | Method        | Doc Count   | Abstention (NoAns)   | Missed Answer Rate   | Span F1     | Labeled Span F1   | SQuAD Token F1   | BERTScore   |
|:-------------------------|:--------------|:------------|:---------------------|:---------------------|:------------|:------------------|:-----------------|:------------|
| GPT-OSS 20B              | Raw (T)       | 770         | 0.79                 | 0.06                 | 0.74 / 0.51 | 0.73 / 0.49       | 0.75 / 0.60      | 0.75 / 0.60 |
|                          | Raw (NT)      | 770         | 0.76                 | 0.05                 | 0.72 / 0.51 | 0.71 / 0.48       | 0.73 / 0.61      | 0.73 / 0.59 |
|                          | Cookbook (T)  | 770         | 0.79                 | 0.08                 | 0.72 / 0.42 | 0.66 / 0.09       | 0.74 / 0.53      | 0.74 / 0.50 |
|                          | Cookbook (NT) | 770         | 0.82                 | 0.1                  | 0.74 / 0.39 | 0.68 / 0.05       | 0.76 / 0.51      | 0.76 / 0.48 |
| Nemotron 3 Nano Omni 33B | Cookbook (NT) | 770         | 0.71                 | 0.06                 | 0.67 / 0.50 | 0.66 / 0.42       | 0.69 / 0.58      | 0.69 / 0.58 |
|                          | Raw (T)       | 770         | 0.71                 | 0.06                 | 0.67 / 0.49 | 0.66 / 0.42       | 0.69 / 0.58      | 0.68 / 0.56 |
|                          | Raw (NT)      | 770         | 0.49                 | 0.06                 | 0.47 / 0.40 | 0.45 / 0.28       | 0.49 / 0.50      | 0.49 / 0.48 |
|                          | Cookbook (T)  | 770         | 0.84                 | 0.12                 | 0.75 / 0.37 | 0.74 / 0.31       | 0.76 / 0.42      | 0.76 / 0.40 |
| Gemma 4 E4B              | Raw (NT)      | 770         | 0.48                 | 0.04                 | 0.48 / 0.48 | 0.46 / 0.37       | 0.49 / 0.53      | 0.50 / 0.55 |
|                          | Cookbook (T)  | 770         | 0.64                 | 0.13                 | 0.60 / 0.44 | 0.58 / 0.33       | 0.61 / 0.48      | 0.61 / 0.49 |
|                          | Cookbook (NT) | 770         | 0.58                 | 0.11                 | 0.55 / 0.40 | 0.53 / 0.31       | 0.55 / 0.44      | 0.56 / 0.47 |
|                          | Raw (T)       | 770         | 0.78                 | 0.2                  | 0.71 / 0.41 | 0.69 / 0.30       | 0.72 / 0.44      | 0.72 / 0.45 |
| Llama 3.1 8B             | Raw (NT)      | 770         | 0.03                 | 0                    | 0.10 / 0.43 | 0.09 / 0.35       | 0.12 / 0.50      | 0.12 / 0.50 |
|                          | Cookbook (NT) | 770         | 0.05                 | 0.01                 | 0.12 / 0.43 | 0.10 / 0.33       | 0.13 / 0.49      | 0.13 / 0.50 |
| Gemma 3 4B               | Raw (NT)      | 770         | 0                    | 0                    | 0.07 / 0.39 | 0.05 / 0.29       | 0.08 / 0.46      | 0.08 / 0.46 |
|                          | Cookbook (NT) | 770         | 0.12                 | 0.14                 | 0.10 / 0.00 | 0.10 / 0.00       | 0.10 / 0.00      | 0.12 / 0.11 |
| BERT Base uncased        | Fine-tuned    | 725         | 0.72                 | 0.14                 | 0.66 / 0.38 | 0.64 / 0.29       | 0.67 / 0.44      | 0.67 / 0.42 |
| BERT Base cased          | Fine-tuned    | 725         | 0.86                 | 0.27                 | 0.76 / 0.34 | 0.75 / 0.27       | 0.77 / 0.39      | 0.77 / 0.38 |
| ConfliBERT cont-cased    | Fine-tuned    | 725         | 0.69                 | 0.12                 | 0.62 / 0.32 | 0.61 / 0.25       | 0.63 / 0.37      | 0.63 / 0.37 |
| ConfliBERT scr-cased     | Fine-tuned    | 725         | 0.79                 | 0.28                 | 0.70 / 0.33 | 0.69 / 0.27       | 0.71 / 0.38      | 0.71 / 0.37 |
| Mistral Nemo 12B         | Raw (NT)      | 770         | 0.73                 | 0.24                 | 0.65 / 0.33 | 0.65 / 0.28       | 0.66 / 0.38      | 0.66 / 0.37 |
|                          | Cookbook (NT) | 770         | 0.69                 | 0.25                 | 0.62 / 0.30 | 0.61 / 0.26       | 0.63 / 0.36      | 0.63 / 0.36 |
| ConfliBERT scr-uncased   | Fine-tuned    | 725         | 0.85                 | 0.28                 | 0.75 / 0.31 | 0.74 / 0.23       | 0.76 / 0.37      | 0.76 / 0.36 |
| ConfliBERT cont-uncased  | Fine-tuned    | 725         | 0.8                  | 0.25                 | 0.71 / 0.31 | 0.70 / 0.23       | 0.72 / 0.37      | 0.72 / 0.35 |
| Mistral 7B               | Cookbook (NT) | 770         | 0.65                 | 0.24                 | 0.59 / 0.28 | 0.58 / 0.22       | 0.60 / 0.34      | 0.60 / 0.33 |
|                          | Raw (NT)      | 770         | 0.68                 | 0.35                 | 0.61 / 0.25 | 0.59 / 0.19       | 0.62 / 0.30      | 0.61 / 0.29 |
| Vicuna 13B               | Raw (NT)      | 770         | 0.35                 | 0.12                 | 0.33 / 0.28 | 0.32 / 0.18       | 0.35 / 0.34      | 0.34 / 0.33 |
|                          | Cookbook (NT) | 770         | 0.01                 | 0.01                 | 0.03 / 0.09 | 0.02 / 0.02       | 0.03 / 0.11      | 0.03 / 0.11 |
| ConfliBERT cont-uncased  | Pretrained    | 770         | 0.65                 | 0.29                 | 0.55 / 0.10 | 0.55 / 0.07       | 0.57 / 0.19      | 0.56 / 0.15 |
| BERT Base uncased        | Pretrained    | 770         | 1                    | 0.99                 | 0.82 / 0.01 | 0.82 / 0.00       | 0.82 / 0.01      | 0.82 / 0.01 |
| BERT Base cased          | Pretrained    | 770         | 1                    | 1                    | 0.82 / 0.00 | 0.82 / 0.00       | 0.82 / 0.00      | 0.82 / 0.00 |
| ConfliBERT cont-cased    | Pretrained    | 770         | 1                    | 0.99                 | 0.82 / 0.00 | 0.82 / 0.00       | 0.82 / 0.00      | 0.82 / 0.00 |
| ConfliBERT scr-cased     | Pretrained    | 770         | 1                    | 1                    | 0.82 / 0.00 | 0.82 / 0.00       | 0.82 / 0.00      | 0.82 / 0.00 |
| ConfliBERT scr-uncased   | Pretrained    | 770         | 1                    | 1                    | 0.82 / 0.00 | 0.82 / 0.00       | 0.82 / 0.00      | 0.82 / 0.00 |

## Prediction runtime

Prediction time covers the current held-out articles. Hardware: NVIDIA H200 NVL.

| Model | Q | Method | Test articles | Prediction time | Workflow time | Articles/sec |
|---|---:|---|---:|---:|---:|---:|
| BERT Base cased | 1 | Fine-tuned | 763 | 13.2 s | 42.2 s | 57.74 |
| BERT Base uncased | 1 | Fine-tuned | 763 | 13.4 s | 35.1 s | 57.14 |
| ConfliBERT cont-cased | 1 | Fine-tuned | 763 | 13.4 s | 39.1 s | 57.06 |
| ConfliBERT cont-uncased | 1 | Fine-tuned | 763 | 13.2 s | 40.4 s | 57.69 |
| ConfliBERT scr-cased | 1 | Fine-tuned | 763 | 12.7 s | 40.2 s | 60.01 |
| ConfliBERT scr-uncased | 1 | Fine-tuned | 763 | 13.3 s | 43.8 s | 57.52 |
| BERT Base cased | 2 | Fine-tuned | 725 | 11.1 s | 28.9 s | 65.53 |
| BERT Base uncased | 2 | Fine-tuned | 725 | 11.2 s | 26.7 s | 64.60 |
| ConfliBERT cont-cased | 2 | Fine-tuned | 725 | 11.1 s | 26.4 s | 65.07 |
| ConfliBERT cont-uncased | 2 | Fine-tuned | 725 | 11.8 s | 28.7 s | 61.45 |
| ConfliBERT scr-cased | 2 | Fine-tuned | 725 | 10.7 s | 28.2 s | 67.98 |
| ConfliBERT scr-uncased | 2 | Fine-tuned | 725 | 14.6 s | 31.4 s | 49.71 |

Workflow time adds the recorded durations for training, validation tuning, and prediction from the same run, where applicable.

---

## Part 3: Graphical Diagnostics

### Section 3.1: Overall Comparisons (LLMs vs. Extractive Encoders)

> Compares the best setup of each model architecture (ConfliBERT, BERT-base, and generative LLMs), ranked by extraction quality (BERTScore F1).

![Figure 1: Overall Ranking: ConfliBERT vs. Generative LLMs](./assets/fig5_head_to_head_showdown.png)

> Left: Accuracy vs. knowing when to abstain on empty texts (avoiding hallucinations). Right: Does extracting more spans improve quality?

![Figure 2: Model Reliability and Output Length](./assets/fig2_hallucination_and_verbosity.png)

> Shows how accuracy drops when models must not only extract the text span, but also assign its correct category.

![Figure 3: Question 2: Finding Text vs. Labeling Categories](./assets/fig3_classification_accuracy_drop.png)

### Section 3.2: LLM Prompting & Reasoning

> Compares Raw against Cookbook prompts across generative models without thinking tokens.

![Figure 4: Prompt Strategy Impact: Raw vs. Cookbook](./assets/fig1_prompt_engineering_impact.png)

> Compares whether reasoning tokens (Thinking mode) or prompt strategy (Raw vs. Cookbook) help more on Q1 (simpler) vs. Q2 (complex).

![Figure 5: Thinking Models vs. Prompt Strategy](./assets/fig4_reasoning_vs_prompting.png)

### Section 3.3: ConfliBERT & BERT Diagnostics

> Compares general-domain BERT-base against conflict-pretrained ConfliBERT (Continual & Scratch) on Question 1 and Question 2.

![Figure 6: Pretraining Impact: General BERT vs. Conflict ConfliBERT](./assets/fig_b1_pretraining_impact.png)

> Shows whether preserving letter case (acronyms and proper nouns) improves exact text match (Span F1) over lowercase-only models.

![Figure 7: Case Sensitivity: Cased vs. Uncased Models](./assets/fig_b2_casing_impact.png)
