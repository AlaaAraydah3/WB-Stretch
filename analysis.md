## PART 1 

## Which hyperparameters have the largest impact on F1 score?

The most important hyperparameter was max_depth, followed by n_estimators, while min_samples_split had less impact.

## Is there a clear “sweet spot,” or does performance plateau across a range of values?

The best result happened at max_depth = 5 and n_estimators = 200, which shows there is a clear sweet spot for model performance. After this point, increasing complexity does not improve F1, so performance mostly plateaus instead of getting better.

## Does the grid search suggest the model is more at risk of underfitting or overfitting for this dataset?

This suggests the model is slightly more affected by underfitting than overfitting, because shallow trees perform worse, but deeper trees do not help much.

## Would you expand the grid in any direction based on these results? If so, where and why?
Based on this, expanding the grid slightly for more trees (higher n_estimators) could be useful, but increasing depth further is not necessary.

## PART 2

The decision tree shows more difference between training (inner) and testing (outer) performance in terms of reliability, even though the numbers are similar (0.478 inner and 0.478 outer). The random forest is more stable, with scores around 0.499 (inner) and 0.501 (outer). This makes sense because random forests reduce variance by combining many trees, while a single decision tree is more sensitive and less stable.

The GridSearchCV result for random forest is fairly trustworthy, because the difference between 0.5017 (GridSearchCV) and 0.501 (nested CV) is very small. But it is still slightly optimistic. For the decision tree, the score is less reliable because the model is weaker and more sensitive to changes in data. Nested cross-validation is important because it separates tuning and testing. It works like a true final test set, so it gives a more honest estimate of how the model will perform on new unseen data.