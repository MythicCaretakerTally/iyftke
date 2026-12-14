"""Pricing models.

black_scholes      closed-form generalized Black-Scholes-Merton (step 1)
binomial           Cox-Ross-Rubinstein tree, European & American (step 2)
monte_carlo        GBM simulation, variance reduction (step 2)
finite_difference  Crank-Nicolson PDE solver, European & American (step 2)

Coming next: barrier / digital / Asian / lookback options (step 3),
Black-76 & Bachelier for rates (step 4).
"""
