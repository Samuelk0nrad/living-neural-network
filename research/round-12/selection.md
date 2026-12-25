# Choosing what to repeat across twelve independent fits

[Selection and follow-up protocol](consequence-design.md) · [Independent results](consequences.md) · [Small changes to commands](corrections.md)

Thirty-two fresh starts at 339000–339031 compare a single development fit per candidate. All pilots descend from W. CM received the same amount of extra steering practice as the candidates without any forecast objective. W and CM are references. A high score here only nominates a method for an independent test.

**Steering** is DF3072 (broad real), which had the highest unassisted reward among eligible methods. **Reader** is CX3072 (history joint order), selected for how much its forecast would help on W’s identical histories. 14 eligible methods matched or beat CM’s reward. Only these were considered for Reader.

The first three columns after the method describe unassisted 20 s control. Fixed gain compares the command with the highest private estimate among seven proposed actions to the action W issued, measured over 160 ms with W responding to new readings. Own gain uses each model’s actual actions, states and responses. A positive fixed gain can coexist with a negative own gain if W left more room for improvement. Neither changes the actual action during a visit.

| Pilot | Method | Reward | 0 ms | 40 ms | Fixed gain | Own gain | Fixed order | Own order |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DF3072 | broad real | 0.305420 | 0.338795 | 0.272046 | -0.0010196 | -0.0014170 | 0.69918 | 0.68752 |
| CE3072 | joint amplify | 0.302365 | 0.328292 | 0.276437 | -0.0002228 | -0.0009946 | 0.73086 | 0.72129 |
| DN3072 | rescaled real | 0.301498 | 0.327157 | 0.275839 | -0.0050699 | -0.0054437 | 0.51714 | 0.50677 |
| CO3072 | joint effect | 0.297007 | 0.316726 | 0.277289 | -0.0046297 | -0.0054235 | 0.54836 | 0.55442 |
| CI3072 | joint own slope | 0.296726 | 0.319435 | 0.274017 | -0.0002071 | -0.0010866 | 0.72378 | 0.72994 |
| CA3072 | real slope | 0.296266 | 0.317112 | 0.275420 | -0.0002930 | -0.0008311 | 0.71501 | 0.70501 |
| CQ3072 | history joint slope | 0.294801 | 0.318393 | 0.271209 | -0.0002920 | -0.0006083 | 0.72189 | 0.73161 |
| CU3072 | history amplify | 0.294061 | 0.315503 | 0.272618 | 0.0000556 | -0.0011342 | 0.73429 | 0.72728 |
| CF3072 | prepare slope | 0.292736 | 0.309632 | 0.275839 | -0.0000424 | -0.0013012 | 0.73868 | 0.72598 |
| CX3072 | history joint order | 0.292052 | 0.307953 | 0.276151 | 0.0003762 | -0.0005886 | 0.74926 | 0.74593 |
| CV3072 | history joint amplify | 0.290938 | 0.316748 | 0.265128 | -0.0001879 | -0.0010970 | 0.72546 | 0.72014 |
| CP3072 | history joint effect | 0.290771 | 0.298491 | 0.283051 | -0.0046271 | -0.0052824 | 0.54891 | 0.55152 |
| DM3072 | rescaled base | 0.290075 | 0.308044 | 0.272106 | -0.0043063 | -0.0055228 | 0.54128 | 0.51286 |
| CW3072 | joint order | 0.289938 | 0.290894 | 0.288981 | -0.0001383 | -0.0005315 | 0.73326 | 0.74348 |
| CM3072 | motor only | 0.288623 | 0.308763 | 0.268483 | -0.0068373 | -0.0077134 | 0.44224 | 0.43093 |
| BX3072 | amplify | 0.288478 | 0.308730 | 0.268225 | -0.0009479 | -0.0013000 | 0.70255 | 0.70223 |
| DE3072 | broad base | 0.288143 | 0.309235 | 0.267052 | -0.0003595 | -0.0011316 | 0.72097 | 0.69924 |
| BY3072 | slope | 0.287710 | 0.305907 | 0.269513 | -0.0003861 | -0.0010580 | 0.71151 | 0.72118 |
| DI3072 | near base | 0.285912 | 0.299128 | 0.272695 | -0.0059571 | -0.0065295 | 0.48465 | 0.47243 |
| DO3072 | rescaled self | 0.285823 | 0.309872 | 0.261774 | -0.0045777 | -0.0055505 | 0.54074 | 0.50542 |
| BV3072 | sensitive effect | 0.283699 | 0.307561 | 0.259836 | -0.0049582 | -0.0061931 | 0.50542 | 0.48427 |
| CD3072 | prepare amplify | 0.283591 | 0.297888 | 0.269293 | -0.0003750 | -0.0005744 | 0.72980 | 0.73279 |
| DD3072 | strong | 0.283507 | 0.290426 | 0.276588 | 0.0003995 | -0.0006049 | 0.75402 | 0.75779 |
| DG3072 | broad self | 0.283109 | 0.320503 | 0.245715 | -0.0007246 | -0.0013616 | 0.70721 | 0.70437 |
| DA3072 | history joint focus | 0.282634 | 0.303228 | 0.262039 | -0.0000674 | -0.0009461 | 0.73616 | 0.71200 |
| CN3072 | history effect | 0.282584 | 0.304250 | 0.260919 | -0.0051461 | -0.0052813 | 0.50411 | 0.51926 |
| CH3072 | prepare own slope | 0.281111 | 0.303399 | 0.258824 | 0.0000071 | -0.0007798 | 0.73006 | 0.72767 |
| BO3072 | later effect | 0.279822 | 0.299509 | 0.260134 | -0.0049200 | -0.0058484 | 0.51459 | 0.48842 |
| DC3072 | order | 0.279163 | 0.290538 | 0.267788 | -0.0004617 | -0.0010503 | 0.71300 | 0.71953 |
| CR3072 | history joint own slope | 0.278415 | 0.305231 | 0.251599 | -0.0005162 | -0.0010004 | 0.72120 | 0.70876 |
| BZ3072 | own slope | 0.278024 | 0.299617 | 0.256431 | -0.0001575 | -0.0013572 | 0.72161 | 0.71409 |
| CG3072 | joint slope | 0.276395 | 0.301813 | 0.250977 | -0.0004310 | -0.0009172 | 0.71930 | 0.71178 |
| W3072 | online | 0.276072 | 0.283824 | 0.268320 | -0.0061215 | -0.0061215 | 0.47716 | 0.47716 |
| CY3072 | joint strong | 0.273119 | 0.291567 | 0.254672 | 0.0002937 | -0.0000490 | 0.73853 | 0.73017 |
| DJ3072 | near real | 0.270832 | 0.291640 | 0.250025 | -0.0058834 | -0.0065412 | 0.48037 | 0.47545 |
| CZ3072 | history joint strong | 0.264101 | 0.277966 | 0.250235 | 0.0005942 | -0.0005605 | 0.76039 | 0.73163 |
| DK3072 | near self | 0.260078 | 0.273688 | 0.246468 | -0.0053826 | -0.0061258 | 0.50129 | 0.47918 |

Both order columns are weighted by the absolute difference in reward. Fixed and own use the same history conventions as the gain columns. Ordering all pairs correctly is harder than recognizing just the best alternative. A high average can also hide costly mistakes on a small number of decisions.
