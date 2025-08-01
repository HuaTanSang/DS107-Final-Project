
# Differentially Private Noisy Statistics for Linear Regression
# x, y: input data arrays
# xm, ym: means of x and y
# n: number of samples
# eps: privacy budget
# xnew: new x values to predict
import numpy as np

def NoisyStat(x, y, xm, ym, n, eps, xnew):
    delta = (1 - 1/n)  # Sensitivity adjustment
    eps = eps/3.0      # Split privacy budget
    # Add Laplace noise to numerator and denominator
    l1 = np.random.laplace(0., 3 * delta/eps, 1)
    l2 = np.random.laplace(0., 3 * delta/eps, 1)
    nvar_x = np.dot(x-xm, x-xm)
    nvar_xy = np.dot(x-xm, y-ym)
    # Avoid division by zero or negative denominator
    if nvar_x + l2 <= 0: 
        return None 
    # Compute noisy slope
    alpha = (nvar_xy + l1) / (nvar_x + l2) 
    delta_3 = (1 /n) * (1 + np.abs(alpha))
    # Add Laplace noise to intercept
    l3 = np.random.laplace(0, 3 * delta_3 / eps)
    beta = (y.mean() - alpha * xm) + l3 
    # Return noisy prediction
    return alpha * xnew + beta


