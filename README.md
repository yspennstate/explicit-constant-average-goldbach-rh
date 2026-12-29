# An explicit constant in the average Goldbach formula on the Riemann hypothesis

Yitzchak Shmalo

Assuming the Riemann hypothesis, the error term F(N) in Fujii's formula for the number of Goldbach
representations of the integers up to N, counted with von Mangoldt weights, satisfies
|F(N)| <= 338 N log^3 N for every integer N >= 2.

- `main.pdf`, `main.tex`: the paper.
- `code/cert_iv.py`: certifies the numerical inequalities of the proofs in exact integer arithmetic
  (standard library only) and writes `cert_iv.log`.
- `code/rigorous_table.py`: the values in Table 1. Run `python rigorous_table.py --runmin --parseval 3 4 6 8 10 12 15 20 30`.
- `code/constants.py`, `code/selberg_bound.py`: the constants of the two mean value bounds.
- `code/checks_primes.py`: comparisons with the primes up to 2.2 million.
- `code/*.out`: the output of these programs. The table and the prime checks need NumPy.
