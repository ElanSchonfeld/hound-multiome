"""Fit the real HOUND readout and check its count predictions using generated inputs."""
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from convex_head import ConvexHead, predict


def main():
    rng = np.random.default_rng(42)
    cells, peaks, programs, features = 96, 32, 3, 4
    h = rng.normal(size=(cells, programs))
    z = rng.normal(size=(peaks, features))
    offset = np.zeros(cells)
    # Plant a cell-by-peak interaction. Use no labels, barcodes or fitted lab parameters.
    rates = np.exp(0.4 * np.outer(h[:, 0], z[:, 0]))
    counts = sparse.csr_matrix(rng.poisson(rates))
    head = ConvexHead(h, offset, [z[:16], z[16:]], counts)
    initial_loss, _ = head.objective(head.initial())
    fit = head.fit()
    fitted = predict(fit.x, programs, features, h, offset, z)
    assert fit.success and fit.fun < initial_loss
    correlation = np.corrcoef(fitted.ravel(), rates.ravel())[0, 1]
    assert correlation > 0.85
    print(f'Synthetic fit passed. Correlation with the planted rate: {correlation:.3f}')


if __name__ == '__main__':
    main()
