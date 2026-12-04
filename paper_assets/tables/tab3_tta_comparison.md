| Pair | Zero-Adapt | TTN | Shallow AdaBN | Global AQR | Input 1D Lab |
|---|---|---|---|---|---|
| O$\to$O | 0.478 | 0.428 | 0.437 | 0.445 | 0.472 |
| S$\to$S | 0.468 | 0.408 | 0.430 | 0.432 | 0.464 |
| H$\to$H | 0.488 | 0.435 | 0.467 | 0.459 | 0.486 |
| O$\to$S | 0.184 | 0.258 (+25\%) | 0.222 (+13\%) | 0.166 (-6\%) | 0.317 (+45\%) |
| S$\to$O | 0.182 | 0.289 (+37\%) | 0.266 (+29\%) | 0.202 (+7\%) | 0.349 (+58\%) |
| S$\to$X | 0.252 | 0.314 (+29\%) | 0.310 (+27\%) | 0.266 (+6\%) | 0.363 (+51\%) |
| H$\to$O | 0.287 | 0.362 (+37\%) | 0.383 (+48\%) | 0.295 (+4\%) | 0.421 (+67\%) |
| H$\to$E | 0.420 | 0.388 (-46\%) | 0.410 (-14\%) | 0.408 (-17\%) | 0.394 (-37\%) |

TTN uses batch BN statistics on a deterministically shuffled stream (gamma 0.2); Shallow AdaBN blends global target statistics (gamma 0.2); AQR uses beta 1.0; input alignment maps Lab quantiles.
