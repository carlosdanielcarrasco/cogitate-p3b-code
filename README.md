# Goal-directed evaluation evokes target-like parietal activity

Analysis scripts for Carlos Daniel Carrasco’s reanalysis of COGITATE Experiment 1.

## Analyses

- `analysis/figure1` and `analysis/figure2`: waveform estimates, sensor-pattern comparisons, and matched-image contrasts.
- `analysis/contrast_timing` and `analysis/response_timing`: held-out onset, offset, and button-press models and timing controls.
- `analysis/figure4`: regional analyses and atlas definitions.
- `analysis/decoding`: linear discriminant models, cross-condition temporal generalization, and activation-pattern refitting.

Python scripts use the import layout of the original analysis. From the repository root, set the module search path before running a script:

```sh
export PYTHONPATH="$(find "$PWD/analysis" -type d | paste -sd : -)"
python analysis/contrast_timing/run_contrasts.py --help
```

The analyses require prepared epochs, event metadata, or source-space estimates generated separately from the source recordings. The repository provides analysis scripts and atlas definitions for inspection.

Group-level data to reproduce the reported results will be made publicly available upon publication.

## Source recordings

Obtain the recordings and data-use terms through the [COGITATE Experiment 1 data release](https://www.arc-cogitate.com/data-bundles/).

| Input | Consortium archive |
| --- | --- |
| Raw M-EEG, needed for response trigger recovery | [10.17617/1.wqa3-wk71](https://doi.org/10.17617/1.wqa3-wk71) |
| M-EEG BIDS data and event tables | [10.17617/1.nzwp-7j89](https://doi.org/10.17617/1.nzwp-7j89) |
| Original iEEG recordings | [10.17617/1.cqyn-9a87](https://doi.org/10.17617/1.cqyn-9a87) |
| iEEG BIDS data | [10.17617/1.6qpg-gz82](https://doi.org/10.17617/1.6qpg-gz82) |

Data collection and sharing were provided by the COGITATE Project, led by Lucia Melloni, Liad Mudrik, and Michael Pitts and funded by the Templeton World Charity Foundation and the Max Planck Society. The Neural Circuits, Consciousness and Cognition Laboratory at the Max Planck Institute for Empirical Aesthetics disseminated the data. See the [consortium paper](https://doi.org/10.1038/s41586-025-08888-1) and [data-use terms](https://static1.squarespace.com/static/61f262cfcd052a5ddde15b2c/t/65953ddcbed6e1152988659b/1704279517341/Cogitate_ToU_v1.pdf).
