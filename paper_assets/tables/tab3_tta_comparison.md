| Pair | Zero-Adapt | TTN | Shallow AdaBN | Global AQR | Input 1D Lab |
|---|---|---|---|---|---|
| O$\to$O | 0.473 | 0.427 | 0.466 | 0.442 | 0.472 |
| S$\to$S | 0.477 | 0.437 | 0.453 | 0.445 | 0.473 |
| H$\to$H | 0.488 | 0.435 | 0.467 | 0.459 | 0.484 |
| O$\to$S | 0.223 | 0.282 (+23\%) | 0.274 (+20\%) | 0.218 (-2\%) | 0.337 (+46\%) |
| S$\to$O | 0.225 | 0.305 (+32\%) | 0.303 (+31\%) | 0.241 (+6\%) | 0.355 (+51\%) |
| S$\to$X | 0.249 | 0.325 (+33\%) | 0.331 (+36\%) | 0.278 (+13\%) | 0.368 (+52\%) |
| H$\to$O | 0.287 | 0.362 (+37\%) | 0.383 (+48\%) | 0.295 (+4\%) | 0.423 (+68\%) |
| H$\to$E | 0.420 | 0.388 (-46\%) | 0.410 (-15\%) | 0.408 (-17\%) | 0.383 (-53\%) |

TTN uses batch BN statistics on a deterministically shuffled stream (gamma 0.2); Shallow AdaBN blends global target statistics (gamma 0.2); AQR uses beta 1.0; input alignment maps Lab quantiles.
