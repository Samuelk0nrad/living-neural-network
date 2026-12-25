# Can the same controller learn to use unfamiliar reward signals?

Recorded on 23 December after the original [transfer comparison](external-design.md), the first six feedback blocks for Visible, Changing and Mixed, and the first pass of Physics and Direct on the [common starts](crossed-design.md). No training for this study or scored evaluation on the six larger tasks preceded this plan. We inspected task dimensions and timed two off-study calls on larger bodies without examining their scores. These tests are separate from the registered A–H comparisons.

## Motivation

Physics and Direct both used the external reward effectively on some tasks. In other tasks they rarely encountered a useful signal. The Reacher intervention illustrates an important distinction. If both copies receive zero until the first success, muting the reward can change how well they use that success. It cannot change whether they find it.

Our practice worlds had a strong convention. Reward was nearly always dense and signed. A score of zero often had the same meaning on otherwise unrelated bodies. The controller might have learned a brittle association between the number and how it should drive. We want to see whether it can **learn** to work with different signals. There is no transformation of reward at inference. The new data change the messages in training, without changing the optimization objective or adding components to the network.

## A controlled training comparison

Start with the same twelve post-training parents used for [the goal study](utility-design.md), 201260 through 201271. Keep the entire Mixed continuation with hidden goal changes in 20% of worlds. Reuse its exact file as the baseline. Train three more versions with the same streams, physical world draws, motor noise, 3,072 updates, 64 lives per update, 80 events per life and 101,640 weights. Let r be the actual reward.

| Training | Feedback received by the controller |
| --- | --- |
| Mixed | r, the original training distribution |
| Affine | In half the lives use a × r + b. Draw a uniformly from 0.25 to 1, then b uniformly from −(1 − a) to +(1 − a). |
| Sparse | In half the lives use max(0, (r − t) / (1 − t)), with t uniform from −0.8 to 0.8. |
| Varied | Both independent interventions. When both apply, first make the message sparse, then change its scale and offset. |

Parameters stay fixed for a lifetime. On missing observations, return zero after any transformation. The initial reward message is still zero. The interventions use five independent, otherwise unused uniform draws from the alternative-action tape. All lie on odd events. The matched schedule only uses even events for prediction queries. Reserve these draws explicitly and test their independence from the commands used for teaching. We never transform the sensor readings, body, optimization return, target of a counterfactual comparison or reward used to score an evaluation. The prediction target remains the actual next reward relative to the most recent available message. This provides dense training information even when the network gets sparse experiences. It does not show that learning from sparse rewards alone works.

## What to measure

* The main transfer test is the [six larger tasks](unseen-design.md) on new bodies. These have 15–44 observed scalars and four to six motors. None contributed to the choice of these interventions. Compare Affine, Sparse and Varied to Mixed on the equal-domain score, also showing the individual tasks and the zero and random controls. The other fourteen external tasks informed the design and are diagnostics.
* Repeat the four [reward messages](response-design.md) with the same starts on both project bodies and the original external tasks. Measure native reward and the result of muting it. Compare the chance of any positive reward on the external suite. Keep all tasks, including failures.
* Use eight fresh starts per training block beginning at 870000 + 8 × block for all eleven project bodies and four hidden reversals. Keep the main and supplementary bodies separate. Compare the mean of the ten seconds following the hidden reversal with truthful versus stale feedback. Report absolute scores as well as differences to Mixed.

Use the 12 matched training blocks as the unit for all differences. Show descriptive 95% bootstrap intervals and positive counts, with every treatment included. These exploratory interventions cannot qualify or select a deployed model. Stronger transfer could reflect a change in exploration or motion even if the network does not identify the feedback transformation. Separate the ability to reach a first signal from performance after that signal.

## Reproduction

The command line uses 1240–1251 as the common block identifiers, matching [the external trials](external-design.md). They map in order to the independent parents 201260–201271. The actual training seed and the file identity are preserved.

```sh
"$gpu" -m "$r.response_learning" --train --resume
"$py" -m "$r.response_learning" --evaluate --resume --jobs 6
"$py" -m "$r.response_learning" --replay --jobs 6
"$bench" -m "$r.response_scale" --replay --cases affine sparse varied --jobs 6
"$bench" -m "$r.unseen" --replay --jobs 6
```

[Results](feedback.md) · [Larger bodies](unseen.md) · [All feedback messages](external.md)
