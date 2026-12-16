# Fine-tuning CAMeLBERT on BAREC sentence readability

**Author:** Kesser Ali Karim

This repository is a Google Colab notebook that fine-tunes CAMeLBERT on the public BAREC sentence-level readability data and scores the run with the official shared-task metric. It is application material for the Junior Research Scientist post in Dr Nizar Habash's CAMeL Lab at NYU Abu Dhabi.

The notebook is the experiment. This README is how to run it, what it asks you to supply, what it computes, and what it does not claim.

**Results appear only after you run the notebook.** Nothing in this repository is a training score. The code cells have been parsed as Python. They have not been trained, and this file does not report accuracy, QWK, or any other metric from a run.

[Open the notebook in Colab](https://colab.research.google.com/github/kesserk/barec-camelbert/blob/main/barec_camelbert_readability.ipynb)

## Open it in Colab

1. Open the link above, or in Colab choose **File → Upload notebook** and select `barec_camelbert_readability.ipynb`.
2. Choose **Runtime → Change runtime type → GPU**, then save. The training cell stops if CUDA is missing.
3. Read the configuration cell at the top. The shipped values are a short smoke run (`EPOCHS = 1`, `MAX_SAMPLES = 256`).
4. Choose **Runtime → Run all**.

For a run on the full released splits, edit the configuration cell before running:
- `EPOCHS = 6`
- `MAX_SAMPLES = None`
- `GRAD_ACCUM_STEPS = 4` (with `BATCH_SIZE = 16`, the effective batch is 64)
- `MAX_LENGTH = 256`

Elmadani, Habash, and Taha-Thomure (2025) fine-tuned for six epochs at learning rate `5e-5` with batch size 64, and kept the epoch with the lowest evaluation loss. The notebook uses that learning rate and that selection rule. Their paper applied the batch of 64 directly; the gradient accumulation above is only a way to reach the same effective batch on a smaller GPU. They do not state a fine-tuning weight decay, so the notebook uses `0.0`.

The first run downloads the CAMeLBERT checkpoint and the corpus into the Colab machine. The notebook installs `transformers`, `datasets`, `accelerate`, `scikit-learn`, and `pandas`. It leaves Colab's existing PyTorch install alone.

## What you must supply

- A Colab GPU runtime.
- Network access to Hugging Face, so the notebook can download the checkpoint and the corpus.

You do not upload dataset files. You do not need a Hugging Face token for these public files. If the download fails, the notebook stops with a message and does not continue.

## How to obtain the BAREC sentence data

The corpus is **not** in this repository.
The notebook loads the dataset the official evaluation script loads:

- Dataset id: `CAMeL-Lab/BAREC-Shared-Task-2025-sent`
- Page: https://huggingface.co/datasets/CAMeL-Lab/BAREC-Shared-Task-2025-sent
- Licence: **CC BY-SA 4.0**
- Call used by the notebook: `datasets.load_dataset("CAMeL-Lab/BAREC-Shared-Task-2025-sent")`

That release is public. On 3 October 2026 the Hugging Face API listed it as not gated and not private. The files in the dataset repo are `train.csv`, `dev.csv`, and `test.csv`. `datasets` exposes `dev.csv` as the split named `validation`, which is the split name requested by [`scripts/eval.py`](https://github.com/CAMeL-Lab/barec-shared-task-2025/blob/main/scripts/eval.py).

The later public release, [`CAMeL-Lab/BAREC-Shared-Task-2026-sent`](https://huggingface.co/datasets/CAMeL-Lab/BAREC-Shared-Task-2026-sent), is also CC BY-SA 4.0. On 3 October 2026 its train, validation, and test tables matched the 2025 release on every column, in the same order. Its dataset card points at the same evaluation script. The default dataset id stays on the 2025 id because that is the id in `eval.py`. The 2026 blind test is not in either public dataset. It was released only to registered participants.

Released split sizes on that date:

| Split in `datasets` | Shared-task name | Sentences |
| --- | --- | --- |
| `train` | Train | 54,845 |
| `validation` | Dev | 7,310 |
| `test` | Public test | 7,286 |
The splits are the ones published with the corpus. The notebook does not cut its own train, dev, and test sets. `MAX_SAMPLES` only caps rows inside those splits for a smoke run, and the notebook says when a score is from that cap.

Do not copy the csv or parquet files into this repository. Do not point the notebook at a handmade substitute. A missing download, a missing split, or a missing column is a hard stop.

## What the notebook computes

Sentence-level readability on the `Sentence` field. The label is `Readability_Level_19`, the integers 1 through 19. The head is trained as 19 classes (ids 0 through 18) and mapped back to 1 through 19 before scoring.

The primary number is quadratic weighted kappa, the main ranking metric on the [2025](https://barec.camel-lab.com/sharedtasks2025) and [2026](https://barec.camel-lab.com/sharedtask2026), shared-task pages. The implementation is the one in the official script: `sklearn.metrics.cohen_kappa_score(..., weights="quadratic")`.

The same cell also prints the rest of that script's report:

- 19-level accuracy
- accuracy within one level
- average absolute distance (mean absolute error on the 1–19 labels)
- accuracy after collapsing both gold and prediction with the script's maps to 7, 5, and 3 levels

Those maps are copied from `scripts/eval.py` and checked, at load time, against `Readability_Level_7`, `Readability_Level_5`, and `Readability_Level_3`. A disagreement stops the run.

Gradient updates use the train split only. The epoch with the lowest validation cross-entropy is reloaded. The public test split is then scored once. Test loss does not choose the epoch.
The validation errors are broken down by gold readability level, using the names in the `Readability_Level` column (including the file's own spelling `8-Ha`). The notebook also prints a confusion count table and a few large misses so the sentences can be read in the session. Those sentences are not written into the repository.

## Genre

The shared-task sentence table has no column named `genre`. The columns are:

`ID`, `Sentence`, `Word_Count`, `Readability_Level`, `Readability_Level_19`, `Readability_Level_7`, `Readability_Level_5`, `Readability_Level_3`, `Annotator`, `Document`, `Source`, `Book`, `Author`, `Domain`, `Text_Class`.

The notebook looks for `genre` when it loads the file. If the column is absent, it says so and does not build a genre table. It does not relabel `Domain`, `Source`, `Book`, or `Text_Class` as genre.

`Domain` and `Text_Class` are real fields, and the notebook tabulates errors under those names. On this release, `Domain` is `Arts & Humanities`, `STEM`, or `Social Sciences`, and `Text_Class` is the readership group `Foundational`, `Advanced`, or `Specialized`. The code reads those values from the file rather than from a hard-coded list.

Elmadani, Habash, and Taha-Thomure (2025) describe the corpus as covering a range of genres and list cross-genre analysis as later work. That is a statement about the collection, not a column in the shared-task sentence file.

## Why this checkpoint

The model id is [`CAMeL-Lab/bert-base-arabic-camelbert-msa`](https://huggingface.co/CAMeL-Lab-bert-base-arabic-camelbert-msa).

- It is the public CAMeLBERT Modern Standard Arabic model from Inoue, Alhafni, Baimukan, Bouamor, and Habash (2021). The model card describes it as the MSA variant, pretrained on 107GB / 12.6 billion words, and licenses the checkpoint as Apache 2.0.
- The shared-task sentence card describes the language as Arabic (Modern Standard Arabic). The MSA pretraining data is the CAMeLBERT variant that matches that language.
- Elmadani, Habash, and Taha-Thomure (2025) fine-tuned this variant, which they call CamelBERT-msa, on BAREC, including a cross-entropy setup. This notebook starts from that same public pretrained checkpoint and trains a new 19-way head with cross-entropy.
- It does not start from [`CAMeL-Lab/readability-camelbert-word-CE`](https://huggingface.co/CAMeL-Lab/readability-camelbert-word-CE). That checkpoint is already a BAREC fine-tune.
- The text it trains on is the `Sentence` column. BAREC Corpus v1.0 also publishes `Word`, `Lex`, `D3Tok`, and `D3Lex` variants. Those columns are not in the shared-task sentence file, and the notebook does not invent them. The paper's CamelBERT-msa numbers used those input variants. This notebook is the shared-task sentence setup, not a rerun of the `Word` column.

## What this repository does not claim

- It does not contain results. Scores exist only in the Colab output after a run, and in `outputs/summary.json` on that machine.
- A smoke run (`MAX_SAMPLES` set) is not the official full-split score. `eval.py` rejects a prediction file whose IDs are not the whole Dev or Test split.
- The notebook is not a CodaBench submission, and the public test split is not the 2026 blind test.
- It does not report or reproduce the numbers published in the BAREC paper.
- It does not score document-level readability. In BAREC, a document's level is the level of its hardest sentence. That is a separate task.
- It does not attribute an affiliation or a prior BAREC system to the author.

## License

The notebook, this README, and the other files written for this repository are under the MIT license. See [LICENSE](LICENSE).

The BAREC corpus is not covered by that MIT license. The sentence releases above are **CC BY-SA 4.0**, as stated on their Hugging Face cards. CAMeLBERT-MSA is Apache 2.0, as stated on its model card. Downloading those artifacts at runtime does not relicense them, and this repository does not redistribute them.
`outputs/` is gitignored. Leave checkpoints, `summary.json`, and any dataset files out of git.

## References

- Khalid N. Elmadani, Nizar Habash, and Hanada Taha-Thomure. 2025. [A Large and Balanced Corpus for Fine-grained Arabic Readability Assessment](https://aclanthology.org/2025.findings-acl.842/). Findings of ACL 2025.
- Nizar Habash, Hanada Taha-Thomure, Khalid N. Elmadani, Zeina Zeino, and Abdallah Abushmaes. 2025. [Guidelines for Fine-grained Sentence-level Arabic Readability Annotation](https://aclanthology.org/2025.law-1.30/). LAW-XIX.
- Go Inoue, Bashar Alhafni, Nurpeiis Baimukan, Houda Bouamor, and Nizar Habash. 2021. [The Interplay of Variant, Size, and Task Type in Arabic Pre-trained Language Models](https://arxiv.org/abs/2103.06678). Proceedings of the Sixth Arabic Natural Language Processing Workshop.
- Official local scorer: https://github.com/CAMeL-Lab/barec-shared-task-2025
- Shared task pages: https://barec.camel-lab.com/sharedtask2025 and https://barec.camel-lab.com/sharedtask2026
