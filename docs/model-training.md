# Training and evaluation

## Splits

A salted hash of the corporation id assigns train (60%), validation (20%) or test
(20%). A corporation never changes split, so a deployed model was not fitted on
the rows later used to compare it with a candidate. With an external test file
(course profile) history is split 75/25 into train and validation.

Because assignment is by hash, split proportions and class balance are only
approximate. Stratification is applied inside cross-validation.

## Fitting

Median imputation, `log1p`, standard scaling, then the model. Hyperparameters come
from a small grid scored by average precision with stratified, grouped folds on
the training split only. The decision threshold maximizes F1 on out-of-fold
training scores. Seeds are fixed.

Validation is used by the promotion gates. Test is reported and never gates.
Note that validation rows recur across retrains, so over many retrains the gate
can become optimistic. Refresh the salt and re-baseline periodically.

## Calibration

Brier score and expected calibration error are recorded and Brier is gated. No
post-hoc calibrator is fitted. Treat scores as rankings unless calibration has
been checked on your data.

## Class balance

`class_weight` is part of the logistic regression grid. No resampling is applied.
