# Antibody-Drug Conjugate Embeddings

**Authors:** [James Bannon](https://github.com/jbannon)

**Contact:** [bhklab.jamesbannon@gmail.com](mailto:bhklab.jamesbannon@gmail.com)

**Description:** Constructing Neural Embeddings of the content from the ADCDB

--------------------------------------

[![pixi-badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json&style=flat-square)](https://github.com/prefix-dev/pixi)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&style=flat-square)](https://github.com/astral-sh/ruff)
[![Built with Material for MkDocs](https://img.shields.io/badge/mkdocs--material-gray?logo=materialformkdocs&style=flat-square)](https://github.com/squidfunk/mkdocs-material)

![GitHub last commit](https://img.shields.io/github/last-commit/bhklab/adc-embeddings?style=flat-square)
![GitHub issues](https://img.shields.io/github/issues/bhklab/adc-embeddings?style=flat-square)
![GitHub pull requests](https://img.shields.io/github/issues-pr/bhklab/adc-embeddings?style=flat-square)
![GitHub contributors](https://img.shields.io/github/contributors/bhklab/adc-embeddings?style=flat-square)
![GitHub release (latest by date)](https://img.shields.io/github/v/release/bhklab/adc-embeddings?style=flat-square)

## Set Up

### Prerequisites

Pixi is required to run this project.
If you haven't installed it yet, [follow these instructions](https://pixi.sh/latest/)



### Installation

Once you have installed pixi on your local machine, the project's pixi environment must be installed. To do this, perform the following steps: 

1. Clone this repository to your local machine
2. Navigate to the project directory
3. Set up the environment using Pixi:

```bash
pixi install
```


### Data Access

To fully run the analysis, you need to download the raw data from the [ADCdb Release on ORCESTRA](https://www.orcestra.ca/annotations/6a19d2e56bbfd95deb76d203). Download the following files into the `data/rawdata` directory:

- `antibody_metadata.tsv`
- `colData.tsv`
- `linker_metadata.tsv`
- `payload_metadata.tsv`
- `substance_mechanisms.tsv`
- `substance_metatadata.tsv`



### Running the Analysis

Once the data has been downloaded locally and the pixi environment has been run, navigate to the `workflow/scripts` folder and run
`pixi run "python3 make_embeddings.py"` 
followed by
`pixi run "python3 embedding_qc.py"`

