# Can measured outcomes teach when to compute?

[Registered comparison](depth-return-design.md) · [Gradient diagnosis](depth-audit.md) · [Earlier timing test](private-timing.md)

These twelve paired runs keep the network and every real 40 ms packet fixed in timing. A silent update writes memory after sending a command. Net reward deducts 0.0025 per update per packet. The seven main bodies and four additional bodies receive separate scores.

## Did the gradient help?

Each row subtracts the named comparison from Measured's own requests. Fixed depths and matched exchanges use exactly its weights. Metered and Reassigned have their own learned requests. Practice received the same driving experience without silent updates.

| Comparison | Net difference | 95% interval | Better / 12 | Adjusted p | Pass | Extra bodies, difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Metered | -0.01230 | [-0.03062, +0.00487] | 4 | 1.00000 | No | -0.05690 |
| Reassigned | -0.01367 | [-0.02665, +0.00063] | 3 | 1.00000 | No | -0.01288 |
| Matched exchanges | -0.00022 | [-0.01134, +0.01131] | 6 | 1.00000 | No | -0.01289 |
| Zero calls | +0.02722 | [+0.00385, +0.05033] | 9 | 0.43799 | No | -0.11182 |
| One call | +0.07729 | [+0.02745, +0.13381] | 9 | 0.43799 | No | +0.08627 |
| Two calls | +0.19970 | [+0.09760, +0.31403] | 12 | 0.00171 | Yes | +0.21525 |
| Practice | -0.02462 | [-0.04137, -0.00652] | 2 | 1.00000 | No | -0.01606 |

The seven tests share a multiplicity correction. Transfer and the following checks are descriptive.

## Seven main bodies

With all private updates disabled, Measured minus Practice was -0.05184 with a 95% interval of [-0.07423, -0.02778].

| Training | Schedule | Updates per packet | Physical | Net | Net, 0 ms lag | Net, 40 ms lag | Failures per visit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Metered | Requested | 0.5760 | +0.25222 | +0.25078 | +0.27048 | +0.23108 | 3.560 |
| Metered | Matched exchanges | 0.5760 | +0.24689 | +0.24545 | +0.25817 | +0.23274 | 3.585 |
| Metered | Shuffled | 0.5760 | +0.23450 | +0.23306 | +0.24885 | +0.21727 | 3.617 |
| Metered | Even spacing | 0.5760 | +0.25396 | +0.25252 | +0.26360 | +0.24145 | 3.516 |
| Metered | Matched age | 0.5760 | +0.24324 | +0.24180 | +0.25498 | +0.22862 | 3.585 |
| Metered | Zero calls | 0.0000 | +0.23877 | +0.23877 | +0.24840 | +0.22914 | 3.715 |
| Metered | One call | 1.0000 | +0.19695 | +0.19445 | +0.23150 | +0.15741 | 3.519 |
| Metered | Two calls | 2.0000 | +0.04609 | +0.04109 | +0.11764 | -0.03547 | 3.839 |
| Measured | Requested | 0.9408 | +0.24083 | +0.23848 | +0.24896 | +0.22799 | 3.565 |
| Measured | Matched exchanges | 0.9408 | +0.24105 | +0.23870 | +0.25628 | +0.22111 | 3.570 |
| Measured | Shuffled | 0.9408 | +0.23611 | +0.23376 | +0.25218 | +0.21534 | 3.597 |
| Measured | Even spacing | 0.9408 | +0.23739 | +0.23504 | +0.25769 | +0.21238 | 3.524 |
| Measured | Matched age | 0.9408 | +0.23853 | +0.23618 | +0.25411 | +0.21824 | 3.577 |
| Measured | Zero calls | 0.0000 | +0.21125 | +0.21125 | +0.21584 | +0.20667 | 3.853 |
| Measured | One call | 1.0000 | +0.16369 | +0.16119 | +0.20328 | +0.11910 | 3.551 |
| Measured | Two calls | 2.0000 | +0.04378 | +0.03878 | +0.10300 | -0.02545 | 3.722 |
| Practice | Zero calls | 0.0000 | +0.26309 | +0.26309 | +0.28984 | +0.23635 | 3.523 |
| Parent | Zero calls | 0.0000 | +0.24318 | +0.24318 | +0.25559 | +0.23076 | 3.525 |
| Reassigned | Requested | 0.7788 | +0.25410 | +0.25215 | +0.27187 | +0.23243 | 3.525 |
| Reassigned | Matched exchanges | 0.7788 | +0.25913 | +0.25718 | +0.27912 | +0.23525 | 3.526 |
| Reassigned | Shuffled | 0.7788 | +0.25307 | +0.25113 | +0.27108 | +0.23117 | 3.510 |
| Reassigned | Even spacing | 0.7788 | +0.25718 | +0.25523 | +0.27469 | +0.23578 | 3.490 |
| Reassigned | Matched age | 0.7788 | +0.25919 | +0.25724 | +0.28191 | +0.23257 | 3.514 |
| Reassigned | Zero calls | 0.0000 | +0.21428 | +0.21428 | +0.22620 | +0.20235 | 3.805 |
| Reassigned | One call | 1.0000 | +0.13825 | +0.13575 | +0.19735 | +0.07415 | 3.685 |
| Reassigned | Two calls | 2.0000 | -0.01680 | -0.02180 | +0.05671 | -0.10030 | 3.835 |

The three exchanges kept each visit’s count histogram and each instant’s distribution of counts. The fraction of entries moved was Metered 47.9%, Measured 33.2%, Reassigned 21.1%.

## Four additional bodies

With all private updates disabled, Measured minus Practice was +0.09576 with a 95% interval of [+0.03822, +0.15020].

| Training | Schedule | Updates per packet | Physical | Net | Net, 0 ms lag | Net, 40 ms lag | Failures per visit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Metered | Requested | 0.5471 | +0.04656 | +0.04519 | +0.07872 | +0.01166 | 0.000 |
| Metered | Matched exchanges | 0.5471 | +0.04474 | +0.04337 | +0.08061 | +0.00613 | 0.000 |
| Metered | Shuffled | 0.5471 | +0.04521 | +0.04384 | +0.09699 | -0.00930 | 0.000 |
| Metered | Even spacing | 0.5471 | +0.04160 | +0.04023 | +0.08533 | -0.00486 | 0.000 |
| Metered | Matched age | 0.5471 | +0.04470 | +0.04333 | +0.07677 | +0.00989 | 0.000 |
| Metered | Zero calls | 0.0000 | +0.13227 | +0.13227 | +0.16614 | +0.09840 | 0.000 |
| Metered | One call | 1.0000 | -0.08593 | -0.08843 | -0.04687 | -0.12998 | 0.000 |
| Metered | Two calls | 2.0000 | -0.25531 | -0.26031 | -0.22005 | -0.30056 | 0.000 |
| Measured | Requested | 0.9384 | -0.00936 | -0.01171 | +0.02642 | -0.04983 | 0.000 |
| Measured | Matched exchanges | 0.9384 | +0.00353 | +0.00118 | +0.03835 | -0.03598 | 0.000 |
| Measured | Shuffled | 0.9384 | -0.00414 | -0.00649 | +0.03241 | -0.04538 | 0.000 |
| Measured | Even spacing | 0.9384 | -0.00884 | -0.01119 | +0.03398 | -0.05635 | 0.000 |
| Measured | Matched age | 0.9384 | -0.00396 | -0.00631 | +0.02911 | -0.04173 | 0.000 |
| Measured | Zero calls | 0.0000 | +0.10012 | +0.10012 | +0.11976 | +0.08047 | 0.000 |
| Measured | One call | 1.0000 | -0.09547 | -0.09797 | -0.05658 | -0.13937 | 0.000 |
| Measured | Two calls | 2.0000 | -0.22196 | -0.22696 | -0.16827 | -0.28565 | 0.000 |
| Practice | Zero calls | 0.0000 | +0.00435 | +0.00435 | +0.05386 | -0.04515 | 0.000 |
| Parent | Zero calls | 0.0000 | -0.00348 | -0.00348 | +0.02022 | -0.02717 | 0.000 |
| Reassigned | Requested | 0.7950 | +0.00316 | +0.00117 | +0.04242 | -0.04008 | 0.000 |
| Reassigned | Matched exchanges | 0.7950 | +0.01075 | +0.00876 | +0.04545 | -0.02793 | 0.000 |
| Reassigned | Shuffled | 0.7950 | -0.00291 | -0.00490 | +0.04172 | -0.05151 | 0.000 |
| Reassigned | Even spacing | 0.7950 | +0.00562 | +0.00363 | +0.04560 | -0.03833 | 0.000 |
| Reassigned | Matched age | 0.7950 | +0.00030 | -0.00168 | +0.03968 | -0.04305 | 0.000 |
| Reassigned | Zero calls | 0.0000 | +0.08749 | +0.08749 | +0.11835 | +0.05663 | 0.000 |
| Reassigned | One call | 1.0000 | -0.14013 | -0.14263 | -0.10655 | -0.17871 | 0.000 |
| Reassigned | Two calls | 2.0000 | -0.25706 | -0.26206 | -0.22230 | -0.30182 | 0.000 |

The three exchanges kept each visit’s count histogram and each instant’s distribution of counts. The fraction of entries moved was Metered 46.2%, Measured 33.2%, Reassigned 21.8%.
