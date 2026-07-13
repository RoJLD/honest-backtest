# honest-backtest

**Honest-inference statistics for backtests.** A small, dependency-light toolkit for the questions that
separate a real edge from a data-snooped one:

- **Is this Sharpe real, or the best of N noisy trials?** — Deflated Sharpe Ratio (DSR),
  Probabilistic Sharpe Ratio (PSR), expected-maximum-Sharpe haircut.
- **How likely is my selection procedure to be overfit?** — Probability of Backtest Overfitting (PBO)
  via Combinatorially-Symmetric Cross-Validation (CSCV).
- **Is forecast A actually better than forecast B?** — the Diebold-Mariano test (HAC-corrected),
  with QLIKE for volatility forecasts.
- **Do my many tests survive multiple-comparison control under dependence?** — Romano-Wolf stepdown
  (FWER), White's Reality Check (data-snooping), Benjamini-Hochberg (FDR).

Pure `numpy` / `scipy` / `pandas`, no other dependencies. Extracted and generalized from a private
quant-research program whose main empirical result was a stack of *disciplined negatives* — these are the
gates that made those negatives trustworthy.

## Install

```bash
pip install -e .
```

## Examples

**Deflated Sharpe + PBO — is the best of 20 strategies real?**
```python
import numpy as np
from honest_backtest import deflated_sharpe_ratio, pbo

rng = np.random.default_rng(0)
M = rng.normal(0, 0.01, size=(500, 20))          # 20 pure-noise strategies, 500 periods
best = M[:, M.mean(0).argmax()]                  # the "winner" you'd be tempted to trade
sr_var = float((M.mean(0) / M.std(0, ddof=1)).var(ddof=1))
print("DSR:", round(deflated_sharpe_ratio(best, n_trials=20, sr_variance=sr_var)["dsr"], 3))  # ~low
print("PBO:", round(pbo(M)["pbo"], 3))           # ~0.5 -> no real skill
```

**Diebold-Mariano — is model A's forecast better?**
```python
import numpy as np
from honest_backtest import diebold_mariano

rng = np.random.default_rng(1)
loss_a = np.abs(rng.normal(0.5, 0.2, 400))       # smaller loss
loss_b = np.abs(rng.normal(0.8, 0.2, 400))       # larger loss
print("p(A better):", round(diebold_mariano(loss_a, loss_b, h=1)["p_value_a_better"], 4))
```

**Romano-Wolf — which of K statistics survive FWER control under dependence?**
```python
import numpy as np
from honest_backtest import romano_wolf

rng = np.random.default_rng(2)
K = 10
stats = rng.normal(0, 1, K); stats[0] = 3.5      # one genuinely large statistic
boot = rng.normal(0, 1, size=(2000, K))          # centred bootstrap draws under the null
print("reject:", romano_wolf(stats, boot, alpha=0.05)["reject"])
```

## API

`deflated_sharpe_ratio`, `probabilistic_sharpe_ratio`, `expected_max_sharpe`, `gaussian_dsr`, `pbo`,
`build_return_matrix` · `qlike`, `diebold_mariano` · `romano_wolf`, `reality_check`,
`benjamini_hochberg` · `block_resample_idx`, `ci_from_bootstrap`.

## References

- Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*, J. Portfolio Management.
- Bailey, Borwein, López de Prado & Zhu (2015), *The Probability of Backtest Overfitting*, J. Computational Finance.
- Diebold & Mariano (1995), *Comparing Predictive Accuracy*, J. Business & Economic Statistics.
- White (2000), *A Reality Check for Data Snooping*, Econometrica.
- Romano & Wolf (2005), *Stepwise Multiple Testing as Formalized Data Snooping*, Econometrica.

## License

MIT © 2026 Robin Denis. Research software — not investment advice.
