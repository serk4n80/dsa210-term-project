# istanbul-trend-lifetimes

**How long does a Twitter trend live in Istanbul, and does the 2023 election period change that?**
Survival analysis of Istanbul's trending-topic lists, Jul 2022 – Jun 2023.

## Data
[#Secim2023 dataset](https://doi.org/10.7910/DVN/QJA1ZW) (Sabancı University VRL lab, Harvard Dataverse): Twitter trend lists for Istanbul, one snapshot every 8–15 minutes (46,302 snapshots, ~49 trends each).
Raw files are not included here (download `trends/Istanbul_YYYY-MM.jsons` from Dataverse). The derived table `data/episodes_features.csv.gz` is included.

## Method
1. **Episodes.** A trend's lifetime = time from first to last appearance on the list. Gaps shorter than 60 min count as the same episode. Observation breaks at data gaps > 30 min (right-censored); episodes already running at a segment start are dropped (left-censored).
2. **Features.** Hashtag or plain phrase, political topic (keyword list), start hour, weekend, number of words, entry rank, and period (before the 6 Feb earthquake / 6 Feb–31 Mar / 1 Apr–14 May / after the first round on 14 May).
3. **Models.** Kaplan–Meier curves and a Cox proportional-hazards model (`lifelines`), 134k episodes.

## Results
Median trend lifetime is about 2.1 hours; a few last more than a day.

![KM](figures/km_curves.png)

![HR](figures/hazard_ratios.png)

* **Hashtags die faster:** median 1.6 h vs 2.4 h for plain phrases; hazard ratio ≈ 1.4.
* **No shortening near the election:** trends lived slightly *longer* after the earthquake and around the election than before (hazard ratios 0.91–0.97).
* **Political trends are not clearly different** (HR ≈ 0.98, borderline).
* **The model is weak** (concordance 0.58): these features explain only a small part of trend lifetimes.

## Limitations
Keyword-based political label (some errors); Istanbul only (a May-2023 check showed ~80% trend overlap with Konya); observational, so correlations only; samples every 8–15 min.

## Reproduce
```bash
pip install -r requirements.txt
python src/build_episodes.py data/raw data/episodes.csv     # raw Istanbul_*.jsons in data/raw
python src/features_and_model.py                            # features + model summary
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

## Credit
Najafi et al., "First public dataset to study 2023 Turkish general election", *Scientific Reports* 14, 8794 (2024). Dataset: CC0.
