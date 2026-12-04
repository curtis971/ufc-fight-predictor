# Feature ablation of the current Glicko model

Date: 2026-11-27. Code: `src/ablation.py` (`python src/ablation.py`).
This is a report, **not a promotion test**: nothing was removed from the real model.

Each row refits the current recipe (corner-neutral logistic regression, no
intercept, trained on both corner orderings) without one input. It is scored on
the same walk-forward folds (2022 to Aug 2026, 2,357 fights) and compared with
the current model by paired bootstrap (2,000 resamples, seed 20261126). Each was
run once.

- **Difference** = log loss without the feature minus the current model's
  0.6373. **Positive = removing it hurts**, so the feature helps.
- **Years better** = test years (of 5) where the model *without* it had lower log loss.
- **"Adds nothing"** = the difference is under 0.001 in size AND the 95% interval includes 0.
- The rating group is the Glicko rating alone: its rating deviation is not a model input.

Current model: log loss 0.6373, accuracy 63.68%.

## Remove one feature

| Removed | Log loss | Difference | 95% interval | Years better | Accuracy | Reading |
|---|---|---|---|---|---|---|
| Age | 0.6599 | +0.0225 | +0.0167 to +0.0281 | 0 | 60.42% | matters (removing it clearly hurts) |
| Glicko rating | 0.6524 | +0.0151 | +0.0087 to +0.0212 | 0 | 61.90% | matters (removing it clearly hurts) |
| Sig. strikes absorbed / min | 0.6386 | +0.0013 | -0.0004 to +0.0030 | 1 | 63.81% | small, uncertain |
| Takedowns / 15 min | 0.6383 | +0.0010 | -0.0007 to +0.0027 | 1 | 63.26% | small, uncertain |
| Southpaw vs orthodox | 0.6378 | +0.0005 | -0.0008 to +0.0018 | 3 | 63.47% | adds nothing |
| Takedown defense | 0.6378 | +0.0005 | -0.0006 to +0.0016 | 2 | 63.85% | adds nothing |
| Striking defense | 0.6377 | +0.0004 | -0.0010 to +0.0017 | 1 | 63.47% | adds nothing |
| Striking accuracy | 0.6377 | +0.0004 | -0.0001 to +0.0009 | 1 | 63.51% | adds nothing |
| Days since last fight | 0.6375 | +0.0002 | -0.0002 to +0.0006 | 1 | 63.94% | adds nothing |
| Sig. strikes landed / min | 0.6375 | +0.0002 | -0.0008 to +0.0011 | 2 | 63.56% | adds nothing |
| Height (in) | 0.6373 | -0.0000 | -0.0002 to +0.0001 | 2 | 63.77% | adds nothing |
| Takedown accuracy | 0.6370 | -0.0003 | -0.0011 to +0.0005 | 3 | 63.94% | adds nothing |
| Reach (in) | 0.6367 | -0.0007 | -0.0021 to +0.0008 | 4 | 63.64% | adds nothing |
| Finish rate | 0.6366 | -0.0007 | -0.0015 to +0.0000 | 4 | 64.06% | adds nothing |

## Keep only the Glicko rating

| Model | Log loss | Difference | 95% interval | Years better | Accuracy |
|---|---|---|---|---|---|
| Glicko rating alone | 0.6709 | +0.0336 | +0.0260 to +0.0410 | 0 | 57.45% |

<!-- The reading below was written by hand after the single run. -->

## Reading

- **Two features carry the model: age and the Glicko rating.** Removing either one
  clearly hurts, and in all 5 test years. Removing age costs the most (+0.0225 log
  loss, 3.3 points of accuracy); removing the rating costs +0.0151 and 1.8 points.
  A likely reason age matters this much: the rating only reflects past results,
  while age hints at where a fighter is heading. This run doesn't test that.
- **The other features add something together.** The rating alone scores 0.6709
  and 57.45% accuracy, 0.0336 log loss and 6.2 points worse than the full model,
  and worse in all 5 years. Most of that gap is age (see above).
- **Possible small contributors:** strikes absorbed per minute (+0.0013) and
  takedowns per 15 minutes (+0.0010). Removing either made the model worse in 4 of
  5 years, but both intervals include 0, so the gains are not clearly established.
- **"Adds nothing" on its own:** the other ten features (days since last fight,
  finish rate, height, reach, strikes landed per minute, striking accuracy and
  defense, takedown accuracy and defense, and the southpaw-vs-orthodox edge). Each
  changes log loss by less than 0.001 and has an interval that includes 0.
  - Finish rate and reach go slightly the other way: the model without each was
    better in 4 of 5 years. Finish rate's interval only just reaches 0
    (−0.0015 to +0.0000).
  - With 15 comparisons, one or two results that close are to be expected by
    chance. Nothing was removed, and this run was not set up to test removals.

**Caution: features are correlated.** Removing one feature at a time only shows
what that feature adds *on top of all the others*. When two features carry the
same information, such as height and reach, or striking accuracy and strikes
landed per minute, each can look useless alone because the other covers for it,
even if removing both together would hurt. So "adds nothing" here means
"adds nothing that the remaining features don't already provide". It does not
mean the stat is unrelated to winning. Testing that would take removing groups of
related features together, which this run did not do.
