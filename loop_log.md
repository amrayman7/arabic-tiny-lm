# Self-training loop log

start: from `ckpt_01670.npz`, held-out loss **2.0349**

| round | lr | steps | train loss (last 10) | held-out before | held-out after | kept? |
|---|---|---|---|---|---|---|
| 1 | 6.0e-04 | 144 | 1.822 | 2.0349 | 2.0245 | yes |

**loop stopped**: time cap (1.45 min) reached. best held-out loss **2.0245** from `ckpt_loop_01.npz`, 1 rounds, 0.8 min this run.
| 2 | 6.0e-04 | 172 | 1.841 | 2.0245 | 2.0106 | yes |

**loop stopped**: time cap (1.4 min) reached. best held-out loss **2.0106** from `ckpt_loop_02.npz`, 2 rounds, 0.9 min this run.
| 3 | 6.0e-04 | 206 | 1.791 | 2.0106 | 1.9971 | yes |

**loop stopped**: time cap (1.35 min) reached. best held-out loss **1.9971** from `ckpt_loop_03.npz`, 3 rounds, 1.1 min this run.
| 4 | 6.0e-04 | 247 | 1.793 | 1.9971 | 1.9914 | yes |

**loop stopped**: round cap (4) reached. best held-out loss **1.9914** from `ckpt_loop_04.npz`, 4 rounds, 1.2 min this run.
