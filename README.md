# Airline Tweet Sentiment with BERT

Classifies tweets about US airlines as **negative, neutral or positive** by fine-tuning a pre-trained BERT model in PyTorch.

## Approach

- Text cleaning (mentions, URLs), BERT tokenisation with `[CLS]`/`[SEP]`, padding and attention masks.
- **Head-only fine-tuning**: the BERT backbone is frozen and only the classification head is trained, which is fast and fits a small GPU.
- Class-weighted cross-entropy, because 63% of tweets are negative.

## Results (validation, 1,464 tweets)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.89 | 0.74 | 0.81 |
| Neutral | 0.50 | 0.65 | 0.56 |
| Positive | 0.65 | 0.80 | 0.72 |
| **Accuracy / Macro F1** | | | **0.73 / 0.70** |

Reported from the notebook output.

## What I would do next

Unfreezing the top encoder layers (or full fine-tuning with a small learning rate) is the obvious next step, since a frozen backbone limits how much the model adapts to airline-specific language. Neutral is the hardest class and would benefit most.

## Data

[Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (Figure Eight / CrowdFlower, CC BY-NC-SA 4.0), in `tweets_data/`.
