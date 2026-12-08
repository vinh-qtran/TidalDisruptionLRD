# TidalDisruptionLRD

TidalDisruptionLRD is a Python package for calculating tidal disruption event
(TDE) rates from the stellar density profile around a massive black hole. The
calculation assumes a spherically symmetric stellar system with an isotropic
velocity distribution. You can use a built-in power-law or Dehnen profile,
including a Dehnen profile with a central cusp, or supply your own radial
density law by subclassing `BaseProfile` and implementing
`_get_stellar_rho_bins(r_bins)`.

In the accompanying paper, we apply this calculation to Little Red Dots to
explore how the predicted TDE rate depends on black hole mass and the
surrounding stellar population. We also estimate how often new quasi-periodic
eruption (QPE) systems form by counting stars that cross the photosphere of a
black hole’s gas envelope. See
[_Weighing Little Red Dots with Transient Events_ (Tran et al. 2026, PDF)](https://arxiv.org/pdf/2609.00113).

## Run the rate analysis

Use Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Clone the
repository to get the package, observational tables, and precomputed rate grids
together.

```sh
git clone https://github.com/vinh-qtran/TidalDisruptionLRD.git
cd TidalDisruptionLRD
uv sync --locked --group dev
cd nbs
uv run --with jupyterlab jupyter lab Ms_Mbh_tde_rate.ipynb
```

In JupyterLab, run the cells in order. Keep the notebook working directory at
`nbs/` so the relative paths `tdes/` and `../data/` resolve. The notebook reads
the bundled rate grids, so you can leave the grid-generation cells commented
out.

The notebook plots the observed black hole and stellar masses, maps the
predicted rates across those masses, and compares the population rates for three
black hole–stellar mass relations. The dictionaries `tde_rates` and `qpe_rates`
give the predicted rates per year per square degree. The plotting cells display
the figures and save PDFs one directory above the repository. To save them
elsewhere, edit the `plt.savefig(...)` paths.

## Repository contents

| Path                                                   | Contents                                                                                                                                                                                                  |
| ------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [src/tidaldisruptionlrd/](src/tidaldisruptionlrd/)     | Python implementation. `stellar_distribution.py` defines the stellar density profiles, `tde_rate.py` computes loss-cone rates, and `all_sky.py` combines rate grids with host populations.                |
| [nbs/Ms_Mbh_tde_rate.ipynb](nbs/Ms_Mbh_tde_rate.ipynb) | Main analysis notebook for mass relations, TDE and QPE rate maps, and rates per square degree.                                                                                                            |
| [nbs/test.ipynb](nbs/test.ipynb)                       | Additional calculations and plots of stellar density profiles, stellar flux into the loss cone, and relaxation times.                                                                                     |
| [nbs/tdes/](nbs/tdes/)                                 | Precomputed Python pickle files. The `tde_env_` grids use the gas-envelope crossing criterion for QPE systems. The other grids use the tidal disruption criterion.                                        |
| [data/](data/)                                         | CSV inputs. `LRD_Mbh_Ms/` contains black hole and stellar mass comparison data, `Greene25/` contains a luminosity function, and `Inayoshi24/` contains obscured and unobscured black hole mass functions. |

## Citation

If you use the code, cite the version you ran using the DOI on its Zenodo
release record. The software citation metadata are in
[CITATION.cff](CITATION.cff). For the model assumptions and their scientific
interpretation, cite the accompanying paper,
[_Weighing Little Red Dots with Transient Events_](https://arxiv.org/pdf/2609.00113).

## License

The software is distributed under the [MIT License](LICENSE).
