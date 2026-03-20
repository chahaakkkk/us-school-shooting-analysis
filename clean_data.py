"""
School Shooting Dataset - Data Cleaning Script
Cleans INCIDENT, SHOOTER, VICTIM, WEAPON CSVs and saves cleaned versions.
"""

import pandas as pd
import numpy as np
import re
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────

def replace_null_strings(df):
    """Replace literal 'null' or 'N/A' or 'No Data' or 'No Suspect' strings with NaN."""
    return df.replace(
        to_replace=["null", "N/A", "No Data", "No Suspect", "No suspect to charge",
                    "No Suspect to Charge", "No suspect", "Unknown", ""],
        value=np.nan,
    )


def strip_whitespace(df):
    """Strip leading/trailing whitespace from all string columns."""
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    return df


def standardize_age(series):
    """
    Convert age column to numeric where possible.
    Non-numeric labels (Teen, Adult, Child, Minor) → categorical codes stored
    in a companion _age_group column; original column becomes float (NaN for labels).
    Returns (numeric_series, group_series).
    """
    label_map = {
        "teen": "Teen",
        "adult": "Adult",
        "child": "Child",
        "minor": "Minor",
    }
    numeric_vals = []
    group_vals = []

    for val in series:
        if pd.isna(val) or str(val).strip() == "":
            numeric_vals.append(np.nan)
            group_vals.append(np.nan)
        else:
            s = str(val).strip().lower()
            if s in label_map:
                numeric_vals.append(np.nan)
                group_vals.append(label_map[s])
            else:
                try:
                    numeric_vals.append(float(s))
                    group_vals.append(np.nan)
                except ValueError:
                    numeric_vals.append(np.nan)
                    group_vals.append(str(val).strip())

    return pd.Series(numeric_vals, index=series.index), pd.Series(group_vals, index=series.index)


def clean_bool_col(series):
    """
    Standardize Yes/No columns to True/False/NaN.
    """
    mapping = {"yes": True, "no": False}
    return series.str.strip().str.lower().map(mapping)


# ─────────────────────────────────────────────
# Clean INCIDENT
# ─────────────────────────────────────────────

def clean_incident():
    print("Cleaning INCIDENT.csv ...")
    df = pd.read_csv(os.path.join(BASE_DIR, "INCIDENT.csv"), low_memory=False)
    df = strip_whitespace(df)

    # Replace null strings
    df = replace_null_strings(df)

    # Remove <br><br> and HTML-like tags from text columns
    text_cols = ["Summary", "Narrative", "Situation", "Targets"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].str.replace(r"<br\s*/?>", " ", regex=True).str.strip()

    # Shots_Fired: 99 / 999 are placeholders for "unknown / many"
    if "Shots_Fired" in df.columns:
        df["Shots_Fired"] = pd.to_numeric(df["Shots_Fired"], errors="coerce")
        df.loc[df["Shots_Fired"].isin([99, 999]), "Shots_Fired"] = np.nan

    # Number_News: 999 = unknown large number
    if "Number_News" in df.columns:
        df["Number_News"] = pd.to_numeric(df["Number_News"], errors="coerce")
        df.loc[df["Number_News"] == 999, "Number_News"] = np.nan

    # Standardize boolean-like columns
    bool_cols = [
        "During_School", "Accomplice", "Hostages", "Barricade",
        "Officer_Involved", "Bullied", "Domestic_Violence",
        "Gang_Related", "Preplanned", "Active_Shooter_FBI"
    ]
    for col in bool_cols:
        if col in df.columns:
            df[col] = clean_bool_col(df[col].astype(str))

    # Parse Date to datetime
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Reliability → numeric
    if "Reliability" in df.columns:
        df["Reliability"] = pd.to_numeric(df["Reliability"], errors="coerce")

    out_path = os.path.join(BASE_DIR, "INCIDENT_clean.csv")
    df.to_csv(out_path, index=False)
    print(f"  → Saved: {out_path}  |  rows: {len(df)}  |  cols: {len(df.columns)}")
    return df


# ─────────────────────────────────────────────
# Clean SHOOTER
# ─────────────────────────────────────────────

def clean_shooter():
    print("Cleaning SHOOTER.csv ...")
    df = pd.read_csv(os.path.join(BASE_DIR, "SHOOTER.csv"), low_memory=False)
    df = strip_whitespace(df)
    df = replace_null_strings(df)

    # Age: split into numeric age + age_group label
    df["age_numeric"], df["age_group"] = standardize_age(df["age"])
    df.drop(columns=["age"], inplace=True)
    df.rename(columns={"age_numeric": "age"}, inplace=True)

    # Standardize gender
    if "gender" in df.columns:
        df["gender"] = df["gender"].str.strip().str.title()

    # Standardize race
    if "race" in df.columns:
        df["race"] = df["race"].str.strip().str.title()

    # Boolean columns
    bool_cols = ["shooterdied", "minorchargedadult"]
    for col in bool_cols:
        if col in df.columns:
            df[col] = clean_bool_col(df[col].astype(str))

    out_path = os.path.join(BASE_DIR, "SHOOTER_clean.csv")
    df.to_csv(out_path, index=False)
    print(f"  → Saved: {out_path}  |  rows: {len(df)}  |  cols: {len(df.columns)}")
    return df


# ─────────────────────────────────────────────
# Clean VICTIM
# ─────────────────────────────────────────────

def clean_victim():
    print("Cleaning VICTIM.csv ...")
    df = pd.read_csv(os.path.join(BASE_DIR, "VICTIM.csv"), low_memory=False)
    df = strip_whitespace(df)
    df = replace_null_strings(df)

    # Age: split into numeric + label
    df["age_numeric"], df["age_group"] = standardize_age(df["age"])
    df.drop(columns=["age"], inplace=True)
    df.rename(columns={"age_numeric": "age"}, inplace=True)

    # Standardize gender
    if "gender" in df.columns:
        df["gender"] = df["gender"].str.strip().str.title()

    # Standardize race
    if "race" in df.columns:
        df["race"] = df["race"].str.strip().str.title()

    # Standardize injury to title case
    if "injury" in df.columns:
        df["injury"] = df["injury"].str.strip().str.title()

    out_path = os.path.join(BASE_DIR, "VICTIM_clean.csv")
    df.to_csv(out_path, index=False)
    print(f"  → Saved: {out_path}  |  rows: {len(df)}  |  cols: {len(df.columns)}")
    return df


# ─────────────────────────────────────────────
# Clean WEAPON
# ─────────────────────────────────────────────

def clean_weapon():
    print("Cleaning WEAPON.csv ...")
    df = pd.read_csv(os.path.join(BASE_DIR, "WEAPON.csv"), low_memory=False)
    df = strip_whitespace(df)
    df = replace_null_strings(df)

    # Drop weapondetails if fully empty
    if "weapondetails" in df.columns:
        non_null = df["weapondetails"].notna().sum()
        if non_null == 0:
            df.drop(columns=["weapondetails"], inplace=True)
            print("  → Dropped 'weapondetails' (100% empty)")

    # Standardize weapontype and weaponcaliber to title case
    for col in ["weapontype", "weaponcaliber"]:
        if col in df.columns:
            df[col] = df[col].str.strip().str.title()

    out_path = os.path.join(BASE_DIR, "WEAPON_clean.csv")
    df.to_csv(out_path, index=False)
    print(f"  → Saved: {out_path}  |  rows: {len(df)}  |  cols: {len(df.columns)}")
    return df


# ─────────────────────────────────────────────
# Summary report
# ─────────────────────────────────────────────

def print_null_summary(name, df):
    print(f"\n── {name} null summary ──")
    null_counts = df.isnull().sum()
    null_pct = (null_counts / len(df) * 100).round(1)
    summary = pd.DataFrame({"null_count": null_counts, "null_%": null_pct})
    summary = summary[summary["null_count"] > 0].sort_values("null_%", ascending=False)
    if summary.empty:
        print("  No nulls remaining.")
    else:
        print(summary.to_string())


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  SCHOOL SHOOTING DATASET — DATA CLEANING")
    print("=" * 55)

    inc = clean_incident()
    sho = clean_shooter()
    vic = clean_victim()
    wep = clean_weapon()

    print("\n" + "=" * 55)
    print("  NULL VALUE REPORT (after cleaning)")
    print("=" * 55)
    print_null_summary("INCIDENT", inc)
    print_null_summary("SHOOTER", sho)
    print_null_summary("VICTIM", vic)
    print_null_summary("WEAPON", wep)

    print("\n✓ All files cleaned and saved.")
