# DS107 - Computational Thinking Final Project

## Overview
This project implements and compares differentially private (DP) algorithms for simple linear regression, based on the paper "Differentially Private Simple Linear Regression." The goal is to explore how differential privacy can be applied to linear regression, ensuring privacy of the data while maintaining prediction accuracy.

## Project Structure
- `DPGradDescent.py`: Implements several DP gradient descent algorithms (Pure DP, zCDP, Approximate zCDP) for linear regression.
- `DPTheilSen.py`: Implements DP versions of the robust Theil-Sen estimator using exponential mechanism, wide exponential, and smooth sensitivity.
- `DPNoisyStat.py`: Implements a simple DP noisy statistics approach for linear regression.
- `DPMed.py`: Implements DP median mechanisms used by the Theil-Sen estimators.
- `demo.ipynb`: Demonstrates the use of all implemented DP algorithms on synthetic data and compares their predictions.
- `experiment.ipynb`: Provides further experiments and visualizations comparing the algorithms under different settings.

## How to Use
1. **Run the Notebooks**: Open `demo.ipynb` or `experiment.ipynb` in Jupyter or VS Code. Execute the cells to generate synthetic data, run the DP algorithms, and compare their outputs.
2. **Modify Parameters**: You can change parameters such as privacy budget (`epsilon`), number of samples (`n`), or noise variance to see how the algorithms perform under different privacy and data settings.
3. **Compare Results**: The notebooks print and plot the predictions of each algorithm, allowing you to compare their accuracy and privacy trade-offs.

## Algorithms Implemented
- **DP Gradient Descent**: Three variants (Pure DP, zCDP, Approximate zCDP) using different noise mechanisms for privacy.
- **DP Theil-Sen**: Robust regression using DP median mechanisms (exponential, wide, smooth sensitivity).
- **DP Noisy Statistics**: Adds Laplace noise to OLS statistics for a simple DP baseline.

## Notes
- All experiments use synthetic data for reproducibility and privacy.
- The code is modular, so you can easily add new DP algorithms or modify existing ones.

## References
- [Differentially Private Simple Linear Regression (original paper)](https://arxiv.org/abs/xxxx.xxxxx)

---
For questions or contributions, please contact the project maintainers.

