#pythonfile

imports european [[time series]] (fetched from FRED, saved to `data/processed/`)

excludes series with short history (`EXCLUDED_SERIES`, imported and used by [[main.py]])

transform with [[make_stationary]]

when run directly, "if __name__ == "__main__"" is true -> data will get fetched again

Feeds the raw series that [[main.py]] loads, groups by variable type, and passes into [[make_stationary]] before handing off to [[evaluation.py]].