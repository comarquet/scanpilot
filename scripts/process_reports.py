import pandas as pd
import os

input_path = os.path.join("assets", "new-reports.ods")
output_path = os.path.join("assets", "processed_reports.csv")

print(f"Reading {input_path}...")

try:
    df = pd.read_excel(input_path, engine="odf")

    print("Available columns:", df.columns.tolist())

    col_name = "Clinical information data (Pseudo reports)"

    if col_name in df.columns:
        df["done"] = df[col_name].fillna("").astype(str).apply(lambda x: len(x) > 100)

        print("\nFull DataFrame:")
        print(df)

        df.to_csv(output_path, index=False)
        print(f"\nFile saved: {output_path}")
    else:
        print(f"\nError: Column '{col_name}' does not exist in the file.")
        print("Columns found:", df.columns.tolist())

except ImportError:
    print(
        "\nMISSING DEPENDENCY: The 'odfpy' library is required to read .ods files with pandas."
    )
except Exception as e:
    print(f"\nAn error occurred: {e}")
