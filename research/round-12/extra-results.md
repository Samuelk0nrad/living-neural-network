# Can extra sensor practice protect familiar control?

[Round 12](README.md) · [Initial visits](local-study/visits/extra-initial-26.json.gz) · [Range visits](local-study/visits/extra-rays-26.json.gz)

**Practice with two sine waves improved control on polar, tracker and tray when eight waves were added at test time.** With the cost objective, extra-sine beat extra-shared on their average reward by +0.8052 without delay (16/16 starts) and +0.6270 with a 40 ms delay (16/16). On the original readings that average fell at both delays.

**Flight remained fragile.** With eight waves every flight crashed at least once, across the parent and all 32 continuations. With the original sensors, every cost continuation earned less than the parent at both delays. The parent completed 9/16 flights without a crash at 0 ms and 7/16 at 40 ms. The best cost continuations, extra-shared and rays-ray, each cleared 4 of 32 flights across both delays.

Splitting the attention weights reduced mean original flight reward in all three cost comparisons at both delays. With auxiliary forecast practice the pattern varied. For example, under steady, extra-twin improved over extra-shared on original flight at both delays.

## What changed

One training seed (2416000) and one [parent](flight-budget/models/long_run-1241.npz) were used for all eight screens. Each screen continued training for 768 goal updates under four objectives. Plain used reward alone. Cost also penalized squared changes in sensor readings with weight 0.25. Slight and steady added a forecast loss with weight 0.01 to plain and cost respectively. Tables show simulator reward, with higher values better.

Extra-shared and extra-twin used the original sensors. Extra-sine and extra-both added two sine waves. Rays-ray used 12 rotating wall ranges in flight. Rays-both and rays-split combined those ranges and two waves. Rays-noise used two readings from other lives, two filtered motor echoes, one constant and two waves. Extra channels appeared every other training cycle. Extra-twin, extra-both and rays-split learned separate sensor weights for pooling memory and combining motor votes. The other controllers shared these weights.

[extra-shared](local-study/screens/extra-shared-a.json.gz) · [extra-twin](local-study/screens/extra-twin-a.json.gz) · [extra-sine](local-study/screens/extra-sine-a.json.gz) · [extra-both](local-study/screens/extra-both-a.json.gz) · [rays-ray](local-study/screens/rays-ray-a.json.gz) · [rays-both](local-study/screens/rays-both-a.json.gz) · [rays-split](local-study/screens/rays-split-a.json.gz) · [rays-noise](local-study/screens/rays-noise-a.json.gz)

The frozen controllers each saw the same 16 public starts (5210000–5210015) at each delay. Each visit lasted 10 seconds with a command every 40 ms. Original used the native readings. The other settings appended signed sine waves, planar wall ranges, the last two motor values or constants. The suffix counts added channels. Only the drone had range tests.

## How to read the tables

In the first table parentheses count crash-free flights out of 16. The next table shows the original scores for polar, tracker and tray, then their equally weighted mean in each setting. In all difference tables parentheses count starts with higher reward out of 16, averaging those three bodies within each start for Other. Flight and Other without a suffix use original readings. Clear + / − counts starts that became crash-free or lost that status on the original drone. The training mixture comparisons hold the attention type and training budget fixed.

## 0 ms motor delay

### Planar flight with direct rotor control

| Cost or reference | original | sine1 | sine8 | rays12 | rays26 | echo2 | constant8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Parent | +0.2352 (9) | -0.4620 (1) | -0.8162 (0) | -0.2581 (3) | -0.4088 (2) | +0.4114 (11) | +0.0930 (8) |
| Zero | -0.7962 (0) | -0.7962 (0) | -0.7962 (0) | -0.7962 (0) | -0.7962 (0) | -0.7962 (0) | -0.7962 (0) |
| extra-shared | -0.1841 (4) | -0.5032 (0) | -0.8073 (0) | -0.4706 (1) | -0.5942 (1) | -0.0313 (7) | -0.3786 (3) |
| extra-twin | -0.3022 (3) | -0.6907 (0) | -0.8320 (0) | -0.5215 (0) | -0.6186 (0) | -0.1861 (3) | -0.4192 (2) |
| extra-sine | -0.2776 (2) | -0.4338 (1) | -0.6950 (0) | -0.6546 (0) | -0.7651 (0) | -0.3969 (1) | -0.4255 (0) |
| extra-both | -0.2982 (2) | -0.4035 (2) | -0.6775 (0) | -0.6844 (0) | -0.7359 (0) | -0.3405 (1) | -0.5934 (0) |
| rays-ray | -0.2569 (3) | -0.7641 (0) | -0.8082 (0) | -0.3397 (1) | -0.5612 (0) | -0.0621 (5) | -0.4036 (3) |
| rays-both | -0.4309 (1) | -0.6279 (0) | -0.7553 (0) | -0.6479 (0) | -0.7318 (0) | -0.4525 (2) | -0.5473 (0) |
| rays-split | -0.4763 (2) | -0.6642 (0) | -0.7526 (0) | -0.7122 (0) | -0.6866 (0) | -0.3929 (2) | -0.5961 (0) |
| rays-noise | -0.4153 (1) | -0.5895 (0) | -0.7648 (0) | -0.6722 (0) | -0.7716 (0) | -0.4515 (1) | -0.6023 (0) |

### Other familiar bodies

| Cost or reference | Polar | Tracker | Tray | original | sine1 | sine8 | echo2 | constant8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Parent | +0.6551 | +0.8671 | +0.5396 | +0.6873 | +0.0553 | -0.7822 | +0.6672 | +0.4818 |
| Zero | -0.7620 | -0.4200 | -0.7581 | -0.6467 | -0.6467 | -0.6467 | -0.6467 | -0.6467 |
| extra-shared | +0.6460 | +0.8495 | +0.4458 | +0.6471 | +0.2368 | -0.5096 | +0.5316 | +0.4658 |
| extra-twin | +0.5715 | +0.7915 | +0.1939 | +0.5190 | +0.0613 | -0.6888 | +0.5123 | +0.3815 |
| extra-sine | +0.4344 | +0.7688 | +0.1339 | +0.4457 | +0.4398 | +0.2957 | +0.4326 | +0.2454 |
| extra-both | +0.3562 | +0.8358 | +0.1583 | +0.4501 | +0.4354 | +0.2705 | +0.4287 | +0.0948 |
| rays-ray | +0.5298 | +0.7666 | +0.1586 | +0.4850 | +0.1556 | -0.5342 | +0.4549 | +0.2182 |
| rays-both | +0.7163 | +0.8323 | +0.2359 | +0.5948 | +0.5285 | +0.3537 | +0.6259 | +0.3694 |
| rays-split | +0.3591 | +0.7737 | +0.1869 | +0.4399 | +0.4776 | +0.4199 | +0.4721 | +0.3109 |
| rays-noise | +0.5795 | +0.8503 | +0.2867 | +0.5722 | +0.4981 | +0.3835 | +0.4908 | +0.3238 |

### Paired reward differences

| Cost minus parent | Flight | Clear + / − | Flight sine8 | Flight rays12 | Flight rays26 | Other | Other sine8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| extra-shared | -0.4193 (5) | 0 / 5 | +0.0089 (9) | -0.2125 (6) | -0.1854 (6) | -0.0402 (4) | +0.2726 (15) |
| extra-twin | -0.5375 (4) | 2 / 8 | -0.0158 (6) | -0.2634 (2) | -0.2097 (4) | -0.1683 (2) | +0.0934 (12) |
| extra-sine | -0.5128 (3) | 1 / 8 | +0.1212 (15) | -0.3965 (3) | -0.3563 (4) | -0.2416 (1) | +1.0779 (16) |
| extra-both | -0.5334 (2) | 0 / 7 | +0.1387 (13) | -0.4263 (2) | -0.3270 (1) | -0.2372 (2) | +1.0526 (16) |
| rays-ray | -0.4921 (4) | 0 / 6 | +0.0080 (9) | -0.0816 (7) | -0.1524 (6) | -0.2023 (2) | +0.2480 (14) |
| rays-both | -0.6661 (2) | 0 / 8 | +0.0609 (10) | -0.3898 (3) | -0.3230 (3) | -0.0925 (4) | +1.1358 (16) |
| rays-split | -0.7115 (1) | 0 / 7 | +0.0636 (13) | -0.4541 (2) | -0.2778 (3) | -0.2474 (3) | +1.2020 (16) |
| rays-noise | -0.6505 (2) | 0 / 8 | +0.0514 (12) | -0.4141 (4) | -0.3628 (2) | -0.1151 (5) | +1.1657 (16) |

| Training mixtures at cost | Flight | Clear + / − | Flight sine8 | Flight rays12 | Flight rays26 | Other | Other sine8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| extra-sine − extra-shared | -0.0935 (7) | 1 / 3 | +0.1123 (11) | -0.1840 (8) | -0.1709 (5) | -0.2014 (3) | +0.8052 (16) |
| extra-both − extra-twin | +0.0041 (9) | 1 / 2 | +0.1545 (15) | -0.1628 (4) | -0.1173 (3) | -0.0689 (8) | +0.9592 (16) |
| rays-ray − extra-shared | -0.0728 (8) | 1 / 2 | -0.0009 (8) | +0.1309 (12) | +0.0330 (8) | -0.1621 (3) | -0.0246 (5) |
| rays-both − extra-sine | -0.1533 (6) | 0 / 1 | -0.0604 (7) | +0.0068 (10) | +0.0333 (10) | +0.1492 (12) | +0.0580 (10) |
| rays-both − rays-ray | -0.1740 (6) | 0 / 2 | +0.0529 (9) | -0.3082 (3) | -0.1706 (5) | +0.1098 (14) | +0.8878 (16) |
| rays-split − extra-both | -0.1781 (3) | 1 / 1 | -0.0751 (5) | -0.0278 (7) | +0.0492 (12) | -0.0102 (6) | +0.1494 (11) |
| rays-noise − extra-sine | -0.1376 (8) | 1 / 2 | -0.0699 (6) | -0.0176 (6) | -0.0065 (5) | +0.1265 (12) | +0.0878 (10) |

| Split minus shared attention at cost | Flight | Clear + / − | Flight sine8 | Flight rays12 | Flight rays26 | Other | Other sine8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| extra-twin − extra-shared | -0.1182 (6) | 2 / 3 | -0.0247 (3) | -0.0509 (9) | -0.0244 (8) | -0.1281 (5) | -0.1792 (3) |
| extra-both − extra-sine | -0.0205 (10) | 1 / 1 | +0.0175 (7) | -0.0297 (8) | +0.0293 (8) | +0.0044 (10) | -0.0252 (6) |
| rays-split − rays-both | -0.0454 (6) | 1 / 0 | +0.0027 (9) | -0.0643 (4) | +0.0452 (10) | -0.1549 (6) | +0.0662 (8) |

| Steady minus cost | Flight | Clear + / − | Flight sine8 | Flight rays12 | Flight rays26 | Other | Other sine8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| extra-shared | -0.0515 (7) | 1 / 4 | +0.0046 (9) | -0.1137 (6) | -0.1284 (6) | -0.0896 (6) | -0.0130 (7) |
| extra-twin | +0.2865 (12) | 4 / 2 | +0.0154 (10) | +0.0474 (7) | -0.0427 (9) | +0.0822 (11) | +0.2536 (15) |
| extra-sine | -0.1531 (5) | 0 / 2 | +0.0508 (8) | -0.0187 (8) | +0.0130 (8) | +0.0084 (13) | -0.0089 (9) |
| extra-both | -0.0409 (5) | 0 / 2 | -0.0195 (6) | +0.0148 (10) | -0.0214 (6) | +0.1796 (14) | +0.1787 (12) |
| rays-ray | +0.2547 (12) | 3 / 1 | +0.0010 (7) | +0.1465 (12) | +0.2012 (11) | -0.0051 (9) | -0.0858 (6) |
| rays-both | +0.2398 (10) | 1 / 1 | +0.0146 (8) | -0.0026 (9) | -0.0329 (6) | +0.0301 (11) | -0.0461 (9) |
| rays-split | +0.0185 (10) | 1 / 2 | +0.0111 (8) | +0.0159 (6) | -0.0270 (8) | +0.2041 (11) | -0.0120 (10) |
| rays-noise | -0.1274 (5) | 0 / 1 | +0.0085 (8) | -0.0487 (8) | -0.0017 (6) | -0.0641 (8) | -0.1531 (3) |

## 40 ms motor delay

### Planar flight with direct rotor control

| Cost or reference | original | sine1 | sine8 | rays12 | rays26 | echo2 | constant8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Parent | +0.0307 (7) | -0.5136 (0) | -0.8098 (0) | -0.4984 (1) | -0.6204 (1) | +0.0435 (5) | +0.0380 (6) |
| Zero | -0.7962 (0) | -0.7962 (0) | -0.7962 (0) | -0.7962 (0) | -0.7962 (0) | -0.7962 (0) | -0.7962 (0) |
| extra-shared | -0.5011 (0) | -0.7079 (0) | -0.8209 (0) | -0.6711 (0) | -0.7671 (0) | -0.5027 (1) | -0.5416 (0) |
| extra-twin | -0.6596 (0) | -0.7898 (0) | -0.8300 (0) | -0.7140 (0) | -0.6989 (0) | -0.5043 (1) | -0.6884 (0) |
| extra-sine | -0.4612 (0) | -0.6224 (0) | -0.7570 (0) | -0.7542 (0) | -0.7963 (0) | -0.5749 (0) | -0.6429 (0) |
| extra-both | -0.6489 (0) | -0.6181 (0) | -0.7578 (0) | -0.7497 (0) | -0.7836 (0) | -0.6595 (0) | -0.6693 (0) |
| rays-ray | -0.4819 (1) | -0.7582 (0) | -0.8272 (0) | -0.5850 (0) | -0.6826 (0) | -0.5895 (0) | -0.5341 (0) |
| rays-both | -0.5664 (0) | -0.6139 (1) | -0.7733 (0) | -0.7086 (0) | -0.7812 (0) | -0.6129 (0) | -0.6310 (0) |
| rays-split | -0.5906 (0) | -0.6804 (0) | -0.7510 (0) | -0.7169 (0) | -0.7453 (0) | -0.6803 (0) | -0.7107 (0) |
| rays-noise | -0.6305 (0) | -0.6944 (0) | -0.7715 (0) | -0.7045 (0) | -0.7850 (0) | -0.6359 (0) | -0.6678 (0) |

### Other familiar bodies

| Cost or reference | Polar | Tracker | Tray | original | sine1 | sine8 | echo2 | constant8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Parent | +0.5465 | +0.8535 | +0.5268 | +0.6423 | +0.0592 | -0.7231 | +0.6318 | +0.5910 |
| Zero | -0.7620 | -0.4200 | -0.7581 | -0.6467 | -0.6467 | -0.6467 | -0.6467 | -0.6467 |
| extra-shared | +0.6167 | +0.8352 | +0.3631 | +0.6050 | +0.1981 | -0.3883 | +0.5860 | +0.3045 |
| extra-twin | +0.5326 | +0.7811 | +0.1474 | +0.4870 | -0.0615 | -0.6573 | +0.3979 | +0.3694 |
| extra-sine | +0.2444 | +0.8144 | +0.0372 | +0.3653 | +0.3546 | +0.2387 | +0.3000 | +0.0783 |
| extra-both | +0.2718 | +0.8479 | +0.2488 | +0.4562 | +0.3847 | +0.1751 | +0.4652 | +0.1196 |
| rays-ray | +0.5514 | +0.8155 | +0.2197 | +0.5289 | +0.0810 | -0.5557 | +0.4106 | +0.4660 |
| rays-both | +0.4564 | +0.8241 | +0.1842 | +0.4882 | +0.4150 | +0.2913 | +0.5190 | +0.4095 |
| rays-split | +0.4272 | +0.7454 | +0.2226 | +0.4651 | +0.4169 | +0.2053 | +0.4273 | +0.2535 |
| rays-noise | +0.4478 | +0.8164 | +0.2733 | +0.5125 | +0.3863 | +0.2343 | +0.4624 | +0.2061 |

### Paired reward differences

| Cost minus parent | Flight | Clear + / − | Flight sine8 | Flight rays12 | Flight rays26 | Other | Other sine8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| extra-shared | -0.5318 (3) | 0 / 7 | -0.0111 (8) | -0.1726 (5) | -0.1467 (2) | -0.0373 (5) | +0.3347 (15) |
| extra-twin | -0.6903 (1) | 0 / 7 | -0.0202 (4) | -0.2156 (2) | -0.0785 (7) | -0.1552 (2) | +0.0658 (12) |
| extra-sine | -0.4919 (3) | 0 / 7 | +0.0528 (13) | -0.2558 (2) | -0.1759 (3) | -0.2769 (0) | +0.9617 (16) |
| extra-both | -0.6796 (1) | 0 / 7 | +0.0520 (12) | -0.2513 (2) | -0.1631 (3) | -0.1861 (1) | +0.8981 (16) |
| rays-ray | -0.5126 (4) | 0 / 6 | -0.0174 (5) | -0.0866 (5) | -0.0621 (6) | -0.1134 (3) | +0.1673 (13) |
| rays-both | -0.5971 (2) | 0 / 7 | +0.0365 (11) | -0.2101 (3) | -0.1608 (3) | -0.1540 (2) | +1.0144 (16) |
| rays-split | -0.6213 (3) | 0 / 7 | +0.0588 (11) | -0.2185 (2) | -0.1248 (4) | -0.1772 (3) | +0.9284 (16) |
| rays-noise | -0.6612 (1) | 0 / 7 | +0.0383 (12) | -0.2061 (3) | -0.1646 (3) | -0.1298 (2) | +0.9574 (16) |

| Training mixtures at cost | Flight | Clear + / − | Flight sine8 | Flight rays12 | Flight rays26 | Other | Other sine8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| extra-sine − extra-shared | +0.0399 (9) | 0 / 0 | +0.0639 (13) | -0.0831 (4) | -0.0292 (7) | -0.2397 (3) | +0.6270 (16) |
| extra-both − extra-twin | +0.0107 (7) | 0 / 0 | +0.0722 (13) | -0.0357 (6) | -0.0846 (1) | -0.0309 (6) | +0.8323 (16) |
| rays-ray − extra-shared | +0.0193 (8) | 1 / 0 | -0.0063 (7) | +0.0861 (9) | +0.0846 (12) | -0.0761 (6) | -0.1674 (4) |
| rays-both − extra-sine | -0.1052 (4) | 0 / 0 | -0.0164 (7) | +0.0456 (9) | +0.0151 (9) | +0.1229 (14) | +0.0527 (6) |
| rays-both − rays-ray | -0.0846 (8) | 0 / 1 | +0.0539 (10) | -0.1236 (5) | -0.0986 (4) | -0.0406 (9) | +0.8471 (16) |
| rays-split − extra-both | +0.0583 (8) | 0 / 0 | +0.0068 (6) | +0.0328 (11) | +0.0383 (9) | +0.0089 (10) | +0.0303 (9) |
| rays-noise − extra-sine | -0.1692 (3) | 0 / 0 | -0.0145 (7) | +0.0497 (12) | +0.0113 (8) | +0.1472 (11) | -0.0043 (9) |

| Split minus shared attention at cost | Flight | Clear + / − | Flight sine8 | Flight rays12 | Flight rays26 | Other | Other sine8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| extra-twin − extra-shared | -0.1584 (4) | 0 / 0 | -0.0091 (7) | -0.0429 (10) | +0.0682 (11) | -0.1180 (3) | -0.2689 (3) |
| extra-both − extra-sine | -0.1877 (3) | 0 / 0 | -0.0009 (9) | +0.0045 (7) | +0.0127 (6) | +0.0908 (12) | -0.0636 (4) |
| rays-split − rays-both | -0.0242 (7) | 0 / 0 | +0.0223 (11) | -0.0083 (8) | +0.0359 (8) | -0.0231 (9) | -0.0860 (8) |

| Steady minus cost | Flight | Clear + / − | Flight sine8 | Flight rays12 | Flight rays26 | Other | Other sine8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| extra-shared | +0.1124 (11) | 1 / 0 | +0.0074 (6) | -0.0775 (4) | +0.0255 (9) | -0.0844 (7) | -0.1898 (3) |
| extra-twin | +0.4087 (11) | 3 / 0 | +0.0410 (12) | +0.0380 (8) | -0.0030 (8) | +0.0974 (12) | +0.2506 (14) |
| extra-sine | -0.0986 (6) | 0 / 0 | +0.0062 (7) | +0.1375 (7) | +0.0308 (9) | +0.0889 (11) | +0.0765 (11) |
| extra-both | +0.0456 (10) | 0 / 0 | +0.0278 (10) | +0.0404 (12) | +0.0169 (9) | +0.1158 (13) | +0.0943 (12) |
| rays-ray | +0.1571 (10) | 1 / 0 | +0.0075 (7) | +0.1366 (10) | +0.0691 (10) | -0.0268 (8) | -0.0529 (6) |
| rays-both | +0.0656 (9) | 0 / 0 | +0.0149 (8) | -0.0315 (7) | -0.0100 (6) | +0.1178 (10) | -0.0378 (9) |
| rays-split | +0.0776 (8) | 0 / 0 | -0.0271 (8) | +0.0392 (11) | -0.0131 (9) | +0.0427 (10) | +0.2239 (8) |
| rays-noise | -0.0294 (9) | 0 / 0 | -0.0211 (7) | -0.0497 (5) | +0.0353 (10) | +0.0172 (7) | -0.0591 (5) |

## Limits and reproduction

These are familiar public bodies and one training seed. The two delays reuse starts. Mean differences and win counts describe these visits only. A smaller loss from adding channels can reflect poorer original control. The training mixtures also change wiring, and the range inputs differ between training and visits. This pilot cannot establish transfer to new bodies or explain how a controller used any particular reading.

Checked 25,344 archived rows. Both files repeat the identical parent and zero-command controls, leaving 23,936 unique rows. Run `python -m lab.continual.loop.extra_results` to regenerate this page without replay. Add `--json` for all four objectives, each body, comparisons with the original sensors, paired gains and losses, crash counts and source digests.
