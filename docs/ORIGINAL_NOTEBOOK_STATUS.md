# Status of the original LegalBERT notebook

The original Colab notebook (`Combined_LegalBERT_Hitesh.ipynb`) was reviewed while preparing this runnable repository.

- The notebook contains code that initializes `nlpaueb/legal-bert-base-uncased` for multi-label classification.
- The training code splits the `Sections` column on commas and treats the resulting fragments as labels.
- The supplied CSV has 109 rows and contains inconsistent section strings (for example, empty fragments, trailing punctuation, and concatenated numbers).
- No saved fine-tuned model checkpoint or tokenizer files were supplied with the notebook and CSV.
- A later notebook cell assigns a TF-IDF `NearestNeighbors` object to the variable `model`, reusing the name previously used for the LegalBERT model.

For these reasons, the app in this repository uses a separate, transparent TF-IDF case-retrieval baseline. It does not claim that the LegalBERT model has been trained, saved, or deployed.

The original notebook can be added separately as research history if desired, but it should be clearly labelled experimental and should not be presented as the executable model behind this app.
