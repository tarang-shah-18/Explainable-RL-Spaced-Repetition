# Dataset and Data Management

This project integrates the **Duolingo Second Language Acquisition Dataset** containing historical review trajectories of users learning languages.

## Data Directory Layout

```
data/
├── raw/
│   ├── duolingo_mock.csv          # Mock dataset for pipeline verification
│   └── learning_traces.13m.csv    # Full Duolingo dataset (1.3 GB, contains 13M logs)
│
├── processed/
│   ├── duolingo_processed.csv     # Normalized chronologically sorted logs
│   ├── learner_profiles.csv       # Learner demographic profiles (fit distributions)
│   └── synthetic_population.csv   # Synthetically sampled populations
│
├── intermediate/                  # Temporary cache storage for ETL chunks
└── metadata/                      # Schema parameters and cohort metadata
```

---

## ETL Pipeline (`data/dataset_loader.py`)

The ETL process loads, cleans, normalizes, and extracts chronological trajectories from raw interaction traces.

1. **Clean:** Drops malformed rows and ensures required columns exist (`user_id`, `lexeme_id`, `timestamp`, `p_recall`).
2. **Process Timestamps:** Converts UNIX timestamps to relative delta review intervals (in days) per learner-item pair.
3. **Extract History:** Outputs a standardized CSV with the schema:
   `[learner_id, item_id, timestamp, response_correct]`

### Running the ETL Pipeline
To parse the raw traces (ensure `learning_traces.13m.csv` is placed in `data/raw/`):
```bash
python data/dataset_loader.py
```
Outputs are written to `data/processed/duolingo_processed.csv`.
