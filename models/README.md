# models/

This folder is the deployable bundle. The notebook (section 9) creates it and verifies it. Download `models_bundle.zip` from the
`brain_tumor_outputs` folder and unzip it here, so this folder contains:

| File | Purpose |
| --- | --- |
| `best_model.keras` | the chosen model; **the Streamlit app loads this** |
| `class_names.json` | class order: output 0, 1, 2 ... = these names in this order |
| `preprocessing_config.json` | image size and resize mode (the app reads it) |
| `best_model_info.json` | which model, why it was chosen, validation and test metrics, library versions |
| `custom_cnn.keras`, `mobilenetv2.keras`, `resnet50v2.keras`, `efficientnetb0.keras` | the four trained models |
| `bundle_manifest.json` | file sizes, SHA-256 checksums, library versions |

## Match the library versions
`.keras` files must be loaded by a compatible TensorFlow/Keras. The notebook prints the exact pins and saves them to
`requirements_pins.txt`; put those lines into `requirements.txt` before deploying.

## GitHub file size limit
GitHub rejects files over 100 MB and warns above 50 MB. The notebook prints each file's real size and flags problems. If a file is too big:
* Git LFS: `git lfs install` then `git lfs track "*.keras"`, commit `.gitattributes`, then add the models; or
* commit only `best_model.keras` + the small JSON files and attach the other models to a GitHub Release, linking them in the README.

Note that `best_model.keras` is a second copy of one of the four models, so it counts twice.
