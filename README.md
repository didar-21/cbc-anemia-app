# Anemia stage without Hb: Streamlit app

1. In Colab, run the whole notebook. Section 24 creates `My Research/outputs_final/streamlit/` with:
   - `model_bundle.joblib`
   - `requirements.txt` (exact library versions)
2. Put these files in one folder: `app.py`, `model_bundle.joblib`, and that `requirements.txt`.
3. Run it on your own computer to test: `pip install -r requirements.txt` then `streamlit run app.py`.
4. Deploy on Streamlit Community Cloud:
   - Push the folder to a GitHub repository.
   - Go to share.streamlit.io, sign in with GitHub and click **Create app**.
   - Choose the repository, branch `main`, main file `app.py`.
   - Under **Advanced settings**, choose the same Python version that Section 24 printed.
   - Click **Deploy**.

The bundle contains no patient rows (only the fitted models, the decision rules and the median of each input).

## Files

- `app.py`: HemaLens, the page (sidebar pages: one report, many reports as CSV, from a photo, about; English and Bangla)
- `core.py`: model code, the same functions as the notebook, plus the batch CSV checks
- `i18n.py`: every interface string in English and Bangla
- `report.py`: the one-page PDF/PNG result
- `ocr.py`: reads a report photo with Tesseract. Hb from the photo only feeds the printed-Hb check, never the model. Run `python ocr.py` for its self-check
- `packages.txt`: tells Streamlit Cloud to install Tesseract
