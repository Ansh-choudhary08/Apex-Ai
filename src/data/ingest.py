"""Data ingestion module for loading raw Kaggle CSV, cleaning index columns, and storing as Parquet."""

import argparse
from pathlib import Path

import pandas as pd

from src.utils import load_config, setup_logger

logger = setup_logger("src.data.ingest")


def ingest_raw_data(
    raw_path: str | Path,
    output_path: str | Path,
    id_column: str | None = "Unnamed: 0",
) -> pd.DataFrame:
    """Ingest raw CSV file, drop extraneous index column, and save as Parquet in interim storage.

    Args:
        raw_path: Path to the raw CSV file.
        output_path: Destination path for the converted Parquet file.
        id_column: Name of the index/ID column to drop if present.

    Returns:
        Cleaned pandas DataFrame.

    Raises:
        FileNotFoundError: If the raw CSV file cannot be located.
        ValueError: If the ingested dataset is empty.
    """
    input_file = Path(raw_path)
    destination_file = Path(output_path)

    if not input_file.is_file():
        logger.error("Raw data file does not exist at: %s", input_file.resolve())
        raise FileNotFoundError(f"Raw data file not found at: {input_file.resolve()}")

    logger.info("Reading raw data from: %s", input_file.resolve())
    df = pd.read_csv(input_file)

    if df.empty:
        logger.error("Ingested DataFrame from %s is empty", input_file)
        raise ValueError(f"Dataset at {input_file} contains zero rows.")

    initial_shape = df.shape
    logger.info("Raw dataset successfully loaded. Initial dimensions: %s", initial_shape)

    # Drop index column if present
    if id_column and id_column in df.columns:
        logger.info("Dropping extraneous index column: '%s'", id_column)
        df = df.drop(columns=[id_column])
    else:
        logger.info("No index column '%s' found or specified to drop.", id_column)

    # Ensure interim directory exists
    destination_file.parent.mkdir(parents=True, exist_ok=True)

    # Persist as Parquet using pyarrow engine
    logger.info("Writing ingested dataset to Parquet: %s", destination_file.resolve())
    df.to_parquet(destination_file, index=False, engine="pyarrow")

    logger.info(
        "Ingestion complete. Saved %d rows and %d columns to: %s",
        df.shape[0],
        df.shape[1],
        destination_file.resolve(),
    )
    return df


def main() -> None:
    """CLI entry point for data ingestion."""
    parser = argparse.ArgumentParser(description="Ingest raw CSV dataset into interim Parquet format.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to project YAML configuration.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    raw_path = config["data"]["raw_path"]
    interim_path = config["data"].get(
        "interim_path",
        Path(config["data"]["interim_dir"]) / "cs_training.parquet",
    )
    id_column = config["data"].get("id_column", "Unnamed: 0")

    ingest_raw_data(raw_path=raw_path, output_path=interim_path, id_column=id_column)


if __name__ == "__main__":
    main()
