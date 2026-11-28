# istanbul-trend-lifetimes

**How long does a Twitter trend live in Istanbul, and does the 2023 election period change that?**
Survival analysis of Istanbul's trending-topic lists, 30 Jun 2022 – 30 Jun 2023.

## Data
[#Secim2023 dataset](https://doi.org/10.7910/DVN/QJA1ZW) (Sabancı University VRL lab, Harvard Dataverse): Twitter trend lists for Istanbul, one snapshot every 8–15 minutes (46,302 snapshots, ~49 trends each).
Raw files are not included here (download `trends/Istanbul_YYYY-MM.jsons` from Dataverse). The derived table `data/episodes_features.csv.gz` is included.

## Method
1. **Episodes.** A trend's lifetime = time from first to last appearance on the list. Gaps shorter than 60 min count as the same episode. Observation breaks at data gaps > 30 min (right-censored); episodes already running at a segment start are dropped (left-censored).
2. **Features.** Hashtag or plain phrase, political topic (keyword list), start hour, weekend, number of words, entry rank, and period (before the 6 Feb earthquake / 6 Feb–31 Mar / 1 Apr–14 May / after the first round on 14 May).
3. **Models.** Kaplan–Meier curves and a Cox proportional-hazards model (`lifelines`), 134k episodes. The same trend often re-enters the list (only ~45k distinct names), so standard errors are clustered by trend name.
4. **Checks.** Proportional-hazards test (Schoenfeld residuals); a model stratified by night and entry-rank quintile; and a refit on data from 31 Oct 2022 on, because the snapshot interval changed over time (~15 min → 10 min on 31 Oct 2022 → ~8 min from Feb 2023).

## Results
Median trend lifetime (Kaplan–Meier) is about 2.1 hours; a few last more than a day.

![KM](figures/km_curves.png)

![HR](figures/hazard_ratios.png)

* **Hashtags die faster:** median 1.6 h vs 2.4 h for plain phrases; hazard ratio ≈ 1.4. Holds in all checks.
* **Entry rank matters most:** each place lower on entry raises the hazard by ~1.4%; a trend entering at #50 ends about **2× as fast** as one entering at #1.
* **No robust election-period effect.** With all data, trends lived slightly *longer* after the earthquake and around the election (HR 0.92–0.97). Using only months with comparable 10/8-min sampling, the direction flips (HR 1.04–1.10). The effect is small and depends on the baseline, so we cannot say trends got longer or shorter.
* **Political trends are not different** (HR ≈ 0.98, p ≈ 0.2).
* **The model is weak** (concordance 0.58): these features explain only a small part of trend lifetimes.

![Period sensitivity](figures/period_sensitivity.png)

## Limitations
* Keyword-based political label, not validated against hand labels (some errors).
* Proportional hazards fails for entry rank, night and number of words; the stratified model gives the same conclusions for the other variables.
* Sampling interval changes over time and overlaps with the period boundaries (see above).
* Istanbul only (a May-2023 check showed ~80% trend overlap with Konya).
* Observational, so correlations only; periods overlap with other events (e.g. Twitter/X platform changes in 2023).

## Reproduce
```bash
pip install -r requirements.txt
python src/build_episodes.py data/raw data/episodes.csv     # raw Istanbul_*.jsons in data/raw
python src/features_and_model.py                            # features + models + checks (run from repo root)
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

## Credit
Najafi et al., "First public dataset to study 2023 Turkish general election", *Scientific Reports* 14, 8794 (2024). Dataset: CC0.
