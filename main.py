from __future__ import annotations

import math
from pathlib import Path
import polars as pl

INPUT_PATH = Path("/home/giulio/Scrivania/room_occupancy/Occupancy_Estimation.csv")
OUTPUT_PATH = INPUT_PATH.with_name(f"{INPUT_PATH.stem}_normalized.csv")

EXPECTED_ROWS = 10_129
METADATA_COLS = ("Date", "Time")
CONTINUOUS_COLS = (
    "S1_Temp",
    "S2_Temp",
    "S3_Temp",
    "S4_Temp",
    "S1_Light",
    "S2_Light",
    "S3_Light",
    "S4_Light",
    "S1_Sound",
    "S2_Sound",
    "S3_Sound",
    "S4_Sound",
    "S5_CO2",
    "S5_CO2_Slope",
)
PIR_COLS = ("S6_PIR", "S7_PIR")
TARGET_COL = "Room_Occupancy_Count"
EXPECTED_COLUMNS = [*METADATA_COLS, *CONTINUOUS_COLS, *PIR_COLS, TARGET_COL]

SCHEMA_OVERRIDES = {
    **{col: pl.String for col in METADATA_COLS},
    **{col: pl.Float64 for col in CONTINUOUS_COLS},
    **{col: pl.Int64 for col in PIR_COLS},
    TARGET_COL: pl.Int64,
}


def validate_dataframe(df: pl.DataFrame) -> None:
    if df.columns != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected schema.\nExpected: {EXPECTED_COLUMNS}\nGot:      {df.columns}"
        )

    if df.height != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {df.height}.")

    if df.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ValueError("Dataset contains null values.")

    has_empty_meta = df.select(
        pl.any_horizontal(
            [pl.col(col).str.strip_chars() == "" for col in METADATA_COLS]
        ).any()
    ).item()
    if has_empty_meta:
        raise ValueError("Metadata columns ('Date', 'Time') contain empty values.")

    non_finite = df.select(
        [(~pl.col(col).is_finite()).any().alias(col) for col in CONTINUOUS_COLS]
    ).row(0, named=True)
    bad_finite = [col for col, invalid in non_finite.items() if invalid]
    if bad_finite:
        raise ValueError(f"Non-finite values found in columns: {bad_finite}")

    for col in PIR_COLS:
        if df.select((~pl.col(col).is_in([0, 1])).any()).item():
            raise ValueError(f"Column '{col}' contains values outside {{0, 1}}.")

    if df.select((~pl.col(TARGET_COL).is_in([0, 1, 2, 3])).any()).item():
        raise ValueError(f"Column '{TARGET_COL}' contains values outside {{0, 1, 2, 3}}.")


def normalize_dataset(input_path: Path, output_path: Path) -> None:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output path must differ from input path.")

    if not input_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: '{input_path}'")

    df = pl.read_csv(input_path, schema_overrides=SCHEMA_OVERRIDES)
    validate_dataframe(df)

    means = df.select([pl.col(col).mean().alias(col) for col in CONTINUOUS_COLS]).row(
        0, named=True
    )
    stds = df.select(
        [pl.col(col).std(ddof=0).alias(col) for col in CONTINUOUS_COLS]
    ).row(0, named=True)

    bad_stds = [
        col
        for col, s in stds.items()
        if s is None or not math.isfinite(s) or s == 0.0
    ]
    if bad_stds:
        raise ValueError(f"Zero or non-finite standard deviation in: {bad_stds}")

    df_norm = df.with_columns(
        [
            ((pl.col(col) - means[col]) / stds[col]).alias(col)
            for col in CONTINUOUS_COLS
        ]
    )

    df_norm.write_csv(output_path)

    counts = df_norm.select(
        (pl.col(TARGET_COL) == 0).sum().alias("class_0"),
        (pl.col(TARGET_COL) > 0).sum().alias("class_1"),
    ).row(0, named=True)
    norm_means = df_norm.select(
        [pl.col(col).mean().alias(col) for col in CONTINUOUS_COLS]
    ).row(0, named=True)
    norm_stds = df_norm.select(
        [pl.col(col).std(ddof=0).alias(col) for col in CONTINUOUS_COLS]
    ).row(0, named=True)

    print(f"Saved: {output_path}")
    print(f"Rows: {df_norm.height} (class_0={counts['class_0']}, class_1={counts['class_1']})")
    print(f"Max |mean|:  {max(abs(v) for v in norm_means.values()):.3e}")
    print(f"Max |std-1|: {max(abs(v - 1.0) for v in norm_stds.values()):.3e}")


if __name__ == "__main__":
    normalize_dataset(INPUT_PATH, output_path=OUTPUT_PATH)
