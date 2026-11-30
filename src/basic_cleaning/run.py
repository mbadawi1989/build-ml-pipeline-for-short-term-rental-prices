#!/usr/bin/env python
"""Download a W&B artifact, perform basic cleaning, and log the result."""

import argparse
import logging

import pandas as pd
import wandb


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def go(args):
    run = wandb.init(job_type="basic_cleaning")
    run.config.update(args)

    # Download input artifact. This will also log that this script is using this
    # particular version of the artifact.
    logger.info("Downloading input artifact %s", args.input_artifact)
    artifact_local_path = run.use_artifact(args.input_artifact).file()
    df = pd.read_csv(artifact_local_path)
    logger.info("Loaded %d rows", len(df))

    # Drop price outliers (inclusive range agreed with stakeholders)
    idx = df["price"].between(args.min_price, args.max_price)
    df = df[idx].copy()
    logger.info(
        "Filtered prices to [%s, %s]: %d rows kept", args.min_price, args.max_price, len(df)
    )

    # Convert last_review from string to datetime
    df["last_review"] = pd.to_datetime(df["last_review"])
    logger.info("Converted last_review to datetime")

    # Drop listings outside the NYC geographical boundaries
    idx = df["longitude"].between(-74.25, -73.50) & df["latitude"].between(40.5, 41.2)
    df = df[idx].copy()
    logger.info("Removed listings outside NYC boundaries: %d rows kept", len(df))

    # NOTE: missing values are intentionally NOT imputed here; the inference
    # pipeline handles them so the same logic applies at prediction time.

    logger.info("Saving cleaned data to clean_sample.csv")
    df.to_csv("clean_sample.csv", index=False)

    artifact = wandb.Artifact(
        args.output_artifact,
        type=args.output_type,
        description=args.output_description,
    )
    artifact.add_file("clean_sample.csv")
    logger.info("Uploading artifact %s to W&B", args.output_artifact)
    run.log_artifact(artifact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic data cleaning")

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="Name of the raw input artifact in W&B, including version or alias (e.g. sample.csv:latest)",
        required=True,
    )
    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name of the cleaned output artifact to create in W&B (e.g. clean_sample.csv)",
        required=True,
    )
    parser.add_argument(
        "--output_type",
        type=str,
        help="Type of the output artifact (e.g. clean_sample)",
        required=True,
    )
    parser.add_argument(
        "--output_description",
        type=str,
        help="Description of the output artifact",
        required=True,
    )
    parser.add_argument(
        "--min_price",
        type=float,
        help="Minimum nightly price to keep (inclusive)",
        required=True,
    )
    parser.add_argument(
        "--max_price",
        type=float,
        help="Maximum nightly price to keep (inclusive)",
        required=True,
    )

    args = parser.parse_args()
    go(args)
