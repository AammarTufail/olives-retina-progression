# Presenting this project in the interview (5 minutes)

## The one-sentence pitch
"I built a reproducible pipeline that turns open longitudinal OCT data into image embeddings, models how
visual acuity changes per eye with mixed-effects models, and tests whether baseline imaging strata predict
who progresses, the same chain your group needs for trial stratification."

## Slide-by-slide (use the figures in `results/figures/`)
1. **Question & data** – OLIVES: open, longitudinal OCT + BCVA from two trials. Why: few open longitudinal
   retinal datasets exist; it lets me show the whole chain end-to-end.
2. **QC first** (`qc_overview.png`) – visits per eye, missingness, patients with two eyes, and the
   *trial probe*: if embeddings predict the trial too well, I treat clusters with caution.
3. **Longitudinal model** (`longitudinal.png`) – ΔBCVA ~ time + baseline BCVA + imaging PCs + PC×time,
   random intercept and slope per eye. Report the average slope (letters per year, 95% CI), the SD of
   eye-specific slopes (heterogeneity) and whether imaging improves held-out prediction.
4. **Stratification** (`stratification.png`) – clusters from baseline features only; k chosen by silhouette
   *and* bootstrap stability; validated on later slopes (not circular).
5. **What I'd do with your data** – EyeConic-style multi-site imaging: RETFound features, eye nested in
   patient, interval-censored time-to-event for conversion endpoints, leave-one-site-out validation,
   and sample-size estimates for enrichment designs.

## Questions you should expect, and short answers
- *Why ΔBCVA and not BCVA?* Removes between-eye baseline differences; adjusting for baseline BCVA handles
  regression to the mean.
- *Why random slopes?* Eyes progress at different speeds; the slope SD quantifies that and is exactly
  what enrichment exploits.
- *Both eyes of one patient?* Splits are by patient; next step is eye nested in patient (or one study eye).
- *Isn't the sample tiny?* Yes, ≈96 eyes, so I report uncertainty and keep models simple; the point is the
  pipeline, which scales to EyeConic-sized data.
- *Is this disease relevant?* DR/DME, not GA or Stargardt. Same methods, different biology; I would never
  transfer the estimates.
- *Why not fine-tune a network?* With this n, frozen embeddings + linear models are more reproducible
  and less prone to overfitting; fine-tuning makes sense with more labelled data.
- *How do you know clusters are real?* Bootstrap ARI, minimum cluster size, agreement with outcomes not
  used to build them, and the site probe.

## Before the interview
- Run `labels` mode at least, and `full` mode if time allows; put the HTML report and repo link on your CV.
- Replace any demo numbers you mention with the numbers from your own run.
- Be ready to open `src/retprog/steps/s06_longitudinal.py` and explain the formula line by line.
