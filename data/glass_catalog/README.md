# Glass catalog

Sellmeier coefficients (SCHOTT catalog data) pulled from
[refractiveindex.info](https://refractiveindex.info/) -- never typed from
memory. Each JSON records its source and retrieval date. Current glasses:

| Glass | Role | Retrieved |
|---|---|---|
| N-BK7 | crown | 2026-09-14 |
| N-F2 | flint (pairs with N-BK7 in `achromatic_doublet`) | 2026-10-10 |
| F2 | classic flint (contains lead) | 2026-10-10 |
| N-SF5 | dense flint | 2026-10-10 |

Format note: refractiveindex.info's "formula 2" lists `0 B1 C1 B2 C2 B3 C3`
(the leading 0 is a constant term, absent here); the loader in
`python/optics/materials.py` maps these to B1..B3, C1..C3 (um^2).
