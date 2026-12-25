# Direct versus Indonesian-Pivot Machine Translation among Six Javanese Dialects

Code, configurations, and result files for the group project paper by Group 12, Department of Statistics, Institut Teknologi Sepuluh Nopember.

**Task.** Machine translation (NLP). We compare direct translation with two-step translation through Indonesian for 30 directions among six Javanese dialects: Arekan (`ark`), Mataraman (`mtr`), Muria (`mra`), Ngapak (`ngp`), Osing (`osg`), and Tengger (`tng`).

**Main result.** Direct translation scored higher than the pivot for all five systems in all 30 directions, by 5.28 to 20.64 chrF. Copying the source unchanged already scored 60.93 chrF, so every score should be read against that baseline.

## Team

- Safira Aulia Rohma
- Alifia Hamida Yasmin
- Jevika Dinda Olivia
- Nadya Putri Adelia

## Repository structure

| Path | Content |
|---|---|
| `src/01_pipeline_kaggle.ipynb` | Full pipeline: audit, splits, training, inference, evaluation, statistics |
| `src/dmt_code/` | The pipeline modules as plain Python files, extracted from the notebook for reading |
| `src/02_additional_analysis_H2_H3.ipynb` | Added analyses: copy-chrF closeness (H2) and local-word tests (H3) |
| `src/reproduce_results.py` | Rebuilds the result tables and Figures 2 and 3 from `results/` |
| `configs/experiment_config.json` | Model, training, inference, and statistics settings |
| `configs/qwen_system_prompt.txt` | System prompt for Qwen3-8B |
| `configs/fold_assignment.csv` | Utterance, video, speaker, group, and fold identifiers (no text) |
| `configs/video_sources.csv` | Title and link of the source videos |
| `results/` | Scores, tests, and annotation summaries (no text) |
| `paper/` | Final paper (Word source and PDF) |

## Reproduce the tables and figures (CPU)

```bash
pip install -r requirements.txt
python src/reproduce_results.py
```

Output goes to `results/tables/` and `results/figures/`.

| Paper item | Source files |
|---|---|
| Table III | `configs/fold_assignment.csv` |
| Table VI, Fig. 2 | `macro_seed_summary.csv`, `paired_tests_macro_*.csv`, `by_direction_pooled.csv`, `delta_by_direction.csv` |
| Table VII | `macro_by_fold.csv`, `sensitivity_delta_summary.csv`, `delta_by_direction.csv` |
| Fig. 3 | `delta_by_direction.csv`, `by_direction_pooled.csv` |
| First pivot step (Section V-C) | `pivot_stage1.csv` |
| Table VIII | `human_eval_*.csv`, `localword_summary.csv`, `h3_uji_kata_lokal.csv` |
| Table IX | `h2_mantel.csv`, `h2_copy_chrf.csv`, `swadesh_proximity.csv` |
| Local-word numbers in Sections V-F to V-H | `localword_detail.csv` |
| Agreement on the speaker sheets (Section VI) | `agreement_P1_P2.csv` |

The figures show the same values as the paper, but their styling differs slightly. Tables I, II, IV, and V are descriptive, and Table X contains corpus text, so the script does not build them.

## Run the full pipeline (GPU)

The full run needs the corpus and the speaker sheets, which are not in this repository.

1. Open `src/01_pipeline_kaggle.ipynb` on Kaggle with accelerator **GPU T4 x2** and internet on.
2. Attach the input files as a Kaggle dataset.
3. Add your own `KAGGLE_USERNAME` and `KAGGLE_KEY` as Kaggle Secrets if you want automatic backups.
4. Choose **Run All**. Finished steps are skipped, so an interrupted run can be resumed in a new session.

Steps 12 to 16 use sheets filled in by native speakers and stay blocked until the sheets are returned and confirmed in the configuration.

## Systems, seeds, and hardware

| System | Checkpoint | Seeds | Recorded time |
|---|---|---|---|
| NLLB-200 | `facebook/nllb-200-distilled-600M` | 42, 123, 2026 | 10.6 h |
| mBART-50 | `facebook/mbart-large-50-many-to-many-mmt` | 42, 123, 2026 | 10.0 h |
| mT5-small | `google/mt5-small` | 42, 123, 2026 | 6.6 h |
| Moses | 42 phrase-based systems per fold | deterministic | 1.1 h |
| Qwen3-8B | `Qwen/Qwen3-8B`, five-shot | 42 | 9.2 h |

Each system ran on three folds that keep speakers and videos apart. Hardware: Kaggle, two NVIDIA T4 GPUs (15 GB each), Python 3.13. Three seeds were planned for Qwen3-8B, but only seed 42 was completed.

## Data

The corpus has 8,266 utterances (8,280 collected, 14 duplicates removed) from 60 public YouTube videos. The recordings were first transcribed with an AI tool, and native speakers then checked the transcripts. Two native speakers per dialect prepared the translations by hand, without machine translation or AI tools. The creators have not given explicit permission for redistribution, so this repository contains no transcripts, translations, model outputs, or completed speaker sheets.

The videos were found on YouTube in mid to late November 2026 by searching for the name of each dialect, with queries such as "dialek Tengger" and "dialek Osing". Upload date was not a criterion. They include vlogs, short films, comedy sketches, school dramas, traditional theater, sermons, and a song, so some of the speech is scripted.

The title and link of each video are listed in `configs/video_sources.csv`.

The notes in the speaker sheets (Swadesh lists and checks of transcripts and references) cite corpus counts and online dictionaries, so the entries may not rest on speaker intuition alone. Results that use these sheets, mainly H2, are exploratory. The main comparison (H1) does not use them.

## AI assistance

ChatGPT (OpenAI) and Claude (Anthropic) helped with the experiment code and with the text of the paper. An AI tool also produced the first draft of the transcripts. Claude also helped prepare this repository. The authors take full responsibility for the content.

## License

The code is released under the MIT License (see `LICENSE`). The license does not cover the corpus or the pretrained models, which have their own licenses.
