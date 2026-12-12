# UI Upgrade Changelog

The existing research project code and saved experiment artifacts are retained. The following UI/support files were added:

- `streamlit_app.py` — multi-page research dashboard and inference interface.
- `requirements.txt` — lightweight UI dependencies.
- `requirements-ml.txt` — optional TensorFlow dependency for model training/inference.
- `START_APP.bat` / `START_APP.ps1` — Windows launchers.
- `INSTALL_ML.bat` — optional TensorFlow installation helper.
- `.streamlit/config.toml` — dark visual theme.
- `APP_GUIDE.md` — installation and feature guide.
- `OLLAMA_SETUP.md` — optional local AI assistant setup.

The Streamlit app reads the experiment CSVs and figures already present under `results/`. It also checks whether raw data, processed arrays, model checkpoints, and the fitted scaler are available before enabling inference.
