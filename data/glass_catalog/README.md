# Glass catalog

Sellmeier coefficients for common optical glasses (N-BK7, N-SF11, etc.),
pulled from [refractiveindex.info](https://refractiveindex.info/) (SCHOTT
catalog data) at implementation time. Each entry should record its source
URL and retrieval date alongside the coefficients — see
`materials.py`'s `SellmeierGlass` docstring for why these aren't
hand-typed from memory.
