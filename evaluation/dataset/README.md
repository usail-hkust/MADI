# Evaluation Datasets

The evaluation datasets are publicly released with the ChatTS project and are
**not** included in this repository.

- `dataset_a.json` (synthetic understanding) and `dataset_b.json` (real-world
  understanding + reasoning): download from Zenodo (CC BY 4.0):
  <https://doi.org/10.5281/zenodo.14349206>
- `dataset_mcq100.json` / `dataset_mcq250.json`: MCQ reasoning subsets built
  from the [TSandLanguage](https://github.com/behavioral-data/TSandLanguage)
  dataset (MCQ_2_TS split). We do not redistribute them; they can be converted
  from the original TSandLanguage release with the same schema as
  `dataset_a.json` (`timeseries`, `cols`, `question`, `answer`, `attributes`,
  `ability_types`; `ability_types` set to `["MCQ2"]`).

Place the files here:

```
evaluation/dataset/dataset_a.json
evaluation/dataset/dataset_b.json
evaluation/dataset/dataset_mcq100.json   # optional
evaluation/dataset/dataset_mcq250.json   # optional
```

Download the two evaluation JSON files from the Zenodo release page
(<https://doi.org/10.5281/zenodo.14349206>, CC BY 4.0) and save them as
`evaluation/dataset/dataset_a.json` and `evaluation/dataset/dataset_b.json`.
