# Transferring frequent goal changes to a second simulator

[Protocol](frequency-transfer-design.md) · [Project bodies](frequency.md) · [Overview](README.md)

We kept the same controller weights across both suites. Each task had 96 paired starts at each delay. Scores average the native reward over eight seconds and weight each domain equally within its suite. Intervals resample twelve training blocks. The interaction subtracts the Changing advantage over Mixed after short training from the same advantage after long training. All differences are descriptive.

## Fourteen original tasks

| Method | Equal domains | Equal tasks | 0 ms | 40 ms | First half | Last half | Motor power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 0.093064 | 0.111887 | 0.090478 | 0.095650 | 0.092219 | 0.093909 | 0.450723 |
| Long | 0.081460 | 0.103217 | 0.082143 | 0.080777 | 0.083112 | 0.079808 | 0.512893 |
| Short mixed | 0.094710 | 0.113697 | 0.098375 | 0.091045 | 0.091605 | 0.097815 | 0.471641 |
| Short changing | 0.081361 | 0.101591 | 0.080891 | 0.081831 | 0.084316 | 0.078407 | 0.516805 |
| Long mixed | 0.083006 | 0.107048 | 0.086166 | 0.079846 | 0.083790 | 0.082222 | 0.527209 |
| Long changing | 0.072477 | 0.089881 | 0.074058 | 0.070895 | 0.075614 | 0.069340 | 0.547728 |

| Comparison | Mean difference [95% interval] | Improved blocks |
| --- | ---: | ---: |
| Long changing − Short changing | -0.008885 [-0.016086, -0.002013] | 2 / 12 |
| Long changing − Long mixed | -0.010529 [-0.022610, -0.000432] | 5 / 12 |
| Long changing − Long | -0.008983 [-0.018907, 0.000034] | 4 / 12 |
| Short changing − Short mixed | -0.013349 [-0.021343, -0.006134] | 1 / 12 |
| Long − Short | -0.011604 [-0.020351, -0.002065] | 3 / 12 |
| Long mixed − Short mixed | -0.011704 [-0.023902, -0.000969] | 4 / 12 |
| Interaction | 0.002820 [-0.010643, 0.016348] | 7 / 12 |

| Method | Acrobot | Ball in cup | Cartpole | Finger | Pendulum | Point mass | Reacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 0.003233 | 0.122591 | 0.179273 | 0.138056 | 0.040521 | 0.069973 | 0.097799 |
| Long | 0.002464 | 0.067812 | 0.209294 | 0.088628 | 0.048021 | 0.086780 | 0.067220 |
| Short mixed | 0.003604 | 0.119180 | 0.184105 | 0.139470 | 0.038581 | 0.084107 | 0.093926 |
| Short changing | 0.003680 | 0.102135 | 0.162924 | 0.135603 | 0.034792 | 0.041313 | 0.089082 |
| Long mixed | 0.003135 | 0.074779 | 0.211780 | 0.104887 | 0.043229 | 0.073852 | 0.069382 |
| Long changing | 0.003544 | 0.085508 | 0.166487 | 0.098993 | 0.043398 | 0.059407 | 0.050000 |

## Six tasks with larger bodies

| Method | Equal domains | Equal tasks | 0 ms | 40 ms | First half | Last half | Motor power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 0.052166 | 0.060820 | 0.053545 | 0.050787 | 0.048927 | 0.055405 | 0.562249 |
| Long | 0.048994 | 0.055638 | 0.047214 | 0.050774 | 0.048579 | 0.049410 | 0.637866 |
| Short mixed | 0.052221 | 0.060218 | 0.051588 | 0.052854 | 0.049259 | 0.055183 | 0.585669 |
| Short changing | 0.051151 | 0.059541 | 0.050326 | 0.051976 | 0.048975 | 0.053327 | 0.602027 |
| Long mixed | 0.050032 | 0.057806 | 0.047407 | 0.052657 | 0.048426 | 0.051637 | 0.635536 |
| Long changing | 0.050823 | 0.057763 | 0.049791 | 0.051856 | 0.049543 | 0.052104 | 0.638744 |

| Comparison | Mean difference [95% interval] | Improved blocks |
| --- | ---: | ---: |
| Long changing − Short changing | -0.000327 [-0.004193, 0.003199] | 6 / 12 |
| Long changing − Long mixed | 0.000792 [-0.001343, 0.002495] | 9 / 12 |
| Long changing − Long | 0.001829 [0.000327, 0.003377] | 9 / 12 |
| Short changing − Short mixed | -0.001070 [-0.004036, 0.002345] | 4 / 12 |
| Long − Short | -0.003172 [-0.009022, 0.001943] | 7 / 12 |
| Long mixed − Short mixed | -0.002189 [-0.007735, 0.003280] | 6 / 12 |
| Interaction | 0.001862 [-0.002561, 0.005625] | 8 / 12 |

| Method | Cheetah | Fish | Hopper | Manipulator |
| --- | ---: | ---: | ---: | ---: |
| Short | 0.051818 | 0.154084 | 0.002173 | 0.000588 |
| Long | 0.057435 | 0.135569 | 0.002282 | 0.000690 |
| Short mixed | 0.055379 | 0.150187 | 0.002238 | 0.001080 |
| Short changing | 0.051322 | 0.150530 | 0.002111 | 0.000640 |
| Long mixed | 0.052587 | 0.144494 | 0.002213 | 0.000832 |
| Long changing | 0.059329 | 0.140947 | 0.002336 | 0.000682 |
