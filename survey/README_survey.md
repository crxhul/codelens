# Ground-truth survey (do this FIRST, it is the slowest step)

Use a **validated** instrument, not one you invent:
* **Copenhagen Burnout Inventory (CBI), personal-burnout subscale** (Kristensen et al., 2005; free to use; get the official wording from the original paper), or
* **PSS-10** (Perceived Stress Scale; Cohen et al., 1983).

Scoring (CBI): map the 5 answer options to 0/25/50/75/100 and average the items -> a 0-100 score (higher = more burnout).
Check the scoring rules against the official source before you cite them.

Put the result in `survey_scores_template.csv` format (`author` = volunteer_id, `survey` = score).
Collect the questionnaire at about the SAME TIME as the end of the commit window you analyse (the model scores the last 14 active days).
Target: 30-50 volunteers; 25 is a bare minimum for a meaningful Spearman correlation.
