# Replication plan for command ranking

Recorded on 22 December 2026 after opening the first 12 fits and before training this group. The earlier comparison and its [decision criteria](confirmation.md) stay unchanged. These are additional tests.

## Motivation

Relative ranking was the only primary method to pass the first short-choice test. It failed the history control. Whole visits improved on goal reversals in 12 of 12 fits, yet ordinary and delayed scores won in only six and seven fits, with small increases in some failures. A method could perform better by combining the command forecasts differently, without needing a new record of its own forecast errors. The ordinary correction already has access to recent reward, so removing the additional record does **not** disable adaptation.

The training bodies return an endpoint reward after each 80 ms command. The held-out controller ordinarily sees an average over four 20 ms simulator ticks. A second question is whether matching that timing changes the ranking benefit.

## Design

Fresh seeds 1020–1031. Use 180000–180095 for driving and the shared choice histories, eight starts for each new base network. Keep the 65,536 menus, 2,048 post-training updates, parameter shapes, seeds, proposal draws, and the original command pair loss fixed. Only the averaging or noise treatment changes the generated data. The pretrained network is identical within each fit. Every variant receives the same current menu, containing **both** initial and corrected forecasts. Test five ways of training the existing relative ranking rule plus the unmodified Live baseline.

- **Rank** repeats the original endpoint recipe.
- **Menu** uses exactly that dataset with the extra 16-row history blanked in training and evaluation. The same number of weights are allocated. Some input weights become inactive.
- **Average** uses the actual and reported four-tick averages instead of endpoint reward in the generated visits, including the hidden changes. This changes both targets and the history the visiting controller encounters.
- **Average menu** blanks the 16-row history on the same averaged data.
- **Noisy** uses the variable reliability treatment from the [data experiment](diversity-plan.md) with the original endpoint recipe. This asks whether robustness on corrupted reports transfers to ordinary and changing goals.

## Readout

Repeat the 160 ms decision tests for agreement with the previous finding. Keep the main and extra bodies separate. For a history claim, require gains over the re-trained menu-only control and over the matched history shuffle with the exact same current menu. The main replication contrasts are Rank vs Live for main decision cost, Rank vs Live for 20-second reversal reward and Rank vs Menu for that reversal reward. For each, require at least ten paired improvements, a favorable mean with a paired 95% interval excluding zero and a one-sided sign test below 0.05 after Holm across these three. Bootstrap at the fit level with 20,000 draws and seed 10209. Report all other tests as exploratory, including average vs endpoint and noise. Check the same whole-visit guards as before. Results from distinct cohorts stand separately. No default can change without directly testing the installed controller.

## Additional paired test

Added after the first cable evaluation, before running the replication on cable. Repeat all six methods with the same cable generator and the new 1020–1031 seeds. On identical surprises check absolute reward and compare lost reward against each model's own clean control. A better baseline can raise absolute reward even when the response to a false report deteriorates. These comparisons are exploratory and do not enter the three primary tests.
