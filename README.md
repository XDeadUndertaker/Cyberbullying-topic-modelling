# Topic modelling of cyberbullying tweets

What kinds of abuse appear in cyberbullying tweets, and can a model find them **without being told the categories**? This project compares four topic modelling methods on 9,000 tweets, then checks the topics against the dataset's own labels.

> **Content warning:** the data is real online abuse. The notebook and some charts contain racist, sexist and other offensive words. Tweet text is hidden and no tweets are stored in this repository.

## Main result

**BERTopic with HDBSCAN** gave the best overall balance. It found 8 topics:

![Map of all tweets, coloured by topic](figures/fig12_cluster_map.png)

| Topic | Share of tweets | Most common label | Share of topic with that label |
|---|---|---|---|
| School bullying | 22.9% | age | 70% |
| Islam and terrorism | 20.6% | religion | 79% |
| General Twitter chatter | 16.8% | other cyberbullying | 51% |
| Racial slurs and insults | 14.8% | ethnicity | 86% |
| Rape and gay jokes | 9.5% | gender | 92% |
| My Kitchen Rules (TV show) | 6.8% | not cyberbullying | 69% |
| Women and sexism | 6.0% | gender | 74% |
| Anti-Obama retweet chain | 2.6% | ethnicity | 82% |

- 98% of religion tweets and 96% of age tweets each landed in one topic.
- Gender-based abuse split into two different kinds.
- "Other cyberbullying" and "not cyberbullying" were hard to separate.
- The My Kitchen Rules topic probably comes from how the tweets were collected, not from bullying itself.

## Model comparison

| Model | Topics | Coherence | Diversity | NMI | ARI | Largest topic | Average rank |
|---|---|---|---|---|---|---|---|
| **BERTopic + HDBSCAN** | 8 | 0.632 | 0.800 | **0.529** | **0.491** | 22.9% | **1.8** |
| BERTopic + K-means | 11 | 0.620 | 0.773 | 0.500 | 0.392 | **16.1%** | 2.4 |
| TF-IDF + K-means | 4 | **0.647** | 0.850 | 0.439 | 0.201 | 64.2% | 2.6 |
| LDA | 7 | 0.565 | **0.929** | 0.289 | 0.195 | 44.7% | 3.2 |

- **Coherence:** do a topic's top words appear together in tweets?
- **Diversity:** do the topics use different words?
- **NMI and ARI:** how well do the topics match the labels?
- **Largest topic:** smaller is better, because one huge topic says little.

Coherence alone would have picked TF-IDF + K-means, which puts 64% of tweets into a single topic. That is why five measures were used.

## How it works

1. **Clean** 47,692 tweets: remove links and usernames, duplicates, non-English tweets, and 1,526 tweets that appeared with two different labels.
2. **Sample** 1,500 tweets from each of the 6 classes. 8,972 had enough words to model.
3. **Tune** each model, training every setting with 3 random seeds. The setting with the highest average coherence wins, if it has at least 4 topics and diversity of at least 0.7.
4. **Pick the middle run** of the three, not the luckiest one.
5. **Compare** the four final models on five measures.
6. **Check stability** by rebuilding each model on 80% of the tweets and testing on the other 20%. NMI changed by at most 0.021.

![Tuning curves](figures/fig02_tuning.png)

## Limits

- **The labels helped choose the winner.** They were not used for training or tuning, but NMI and ARI count for two of the five measures. Without them, BERTopic + HDBSCAN ties with TF-IDF + K-means (average rank 2.33 each).
- **The result depends partly on the random seed.** At the chosen setting, two runs found 8 topics and one found 5. ARI was 0.49 in the first two and 0.31 in the third.
- **New tweets are not always placed.** In the 80/20 check, 11.5% of unseen tweets did not fit any topic.
- **Near-duplicates remain.** The Anti-Obama topic is mostly variations of one abusive retweet.
- **Topic names are my own judgement**, based on top words and example tweets.
- **The sample is not real life.** It has equal numbers from each class, so the topic sizes do not show how common each kind of abuse is on Twitter.
- **This is not a moderation tool.** It describes themes in a dataset. It should not be used to judge people or single tweets.

## Run it

Made with Python 3.11.

1. Download `cyberbullying_tweets.csv` from [Kaggle](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification) and put it in this folder.
2. Install the packages and open the notebook:

```
pip install -r requirements.txt
jupyter notebook topic_modelling.ipynb
```

3. Choose **Run > Run All Cells**. It takes roughly 15 to 45 minutes on a laptop. The first run needs internet to download the language model.

Example tweets are hidden unless you set `SHOW_TWEETS = True` in Cell 3. If you do, clear the outputs before sharing the notebook. Results can differ slightly on another computer.

## Files

| Path | What it is |
|---|---|
| `topic_modelling.ipynb` | The full analysis with results |
| `figures/` | All 15 charts |
| `results/` | Scores for every setting and seed tried |

## Data and references

- Dataset: andrewmvd, *Cyberbullying Classification*, [Kaggle](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification). It is not included here, because it contains usernames and abusive text.
- J. Wang, K. Fu and C.-T. Lu, "SOSNet: A graph convolutional network approach to fine-grained cyberbullying detection," *IEEE Int. Conf. Big Data*, 2020, pp. 1699-1708.
- M. Grootendorst, "BERTopic: Neural topic modeling with a class-based TF-IDF procedure," [arXiv:2203.05794](https://arxiv.org/abs/2203.05794), 2022.

## Use of AI

This started as a university machine learning project. AI tools helped prepare this public version: hiding tweet text, adding the label-free and seed checks, and writing this README.
