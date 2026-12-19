from calendar import monthrange
import csv
from io import StringIO
import re

import numpy as np
import pandas as pd

MONTHS = ("jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec")
MAX_BYTES = 1024 * 1024
MAX_ROWS = 2000
NUMERIC = {"age": (18, 100), "balance": (None, None), "day": (1, 31),
           "campaign": (1, None), "pdays": (-1, None), "previous": (0, None)}


def consistency_errors(day, month, pdays, previous, poutcome):
    errors = []
    # February 29 is allowed because there is no year field.
    if pd.notna(day) and pd.notna(month) and day > monthrange(2000, MONTHS.index(month) + 1)[1]:
        errors.append("day/month: Choose a valid day for the scheduled contact month.")
    if previous == 0 and ((pd.notna(pdays) and pdays != -1)
                          or (pd.notna(poutcome) and poutcome != "unknown")):
        errors.append("previous/pdays/poutcome: With zero previous contacts, use -1 days and an unknown outcome.")
    if previous > 0 and pdays == -1:
        errors.append("previous/pdays: With previous contacts, enter zero or more days since the last contact.")
    return errors


def read_customers(content, metadata):
    if len(content) > MAX_BYTES:
        raise ValueError("The CSV exceeds 1 MiB.")
    features = metadata["features"]
    rows, row_numbers, issues = [], [], []
    try:
        reader = csv.reader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        header = [name.strip() for name in next(reader, [])]
        if not header:
            raise ValueError("The CSV is empty.")
        if len(header) != len(set(header)):
            raise ValueError("Column names must be unique.")
        missing = [name for name in features if name not in header]
        if missing:
            raise ValueError("Missing required columns: " + ", ".join(missing))
        indexes = [header.index(name) for name in features]
        total = 0
        for total, fields in enumerate(reader, start=1):
            if total > MAX_ROWS:
                raise ValueError("The CSV exceeds 2,000 records.")
            row_number = total + 1  # Logical CSV row, including the header.
            if len(fields) != len(header):
                raise ValueError(f"CSV row {row_number}: wrong number of fields.")
            row, errors = {}, []
            for name, index in zip(features, indexes):
                raw = fields[index].strip()
                if not raw:
                    row[name] = np.nan
                elif name in NUMERIC:
                    lower, upper = NUMERIC[name]
                    if not re.fullmatch(r"[+-]?[0-9]{1,12}", raw):
                        errors.append(f"{name}: enter a whole number (up to 12 digits).")
                        continue
                    value = int(raw)
                    if (lower is not None and value < lower) or (upper is not None and value > upper):
                        errors.append(f"{name}: value outside the allowed range.")
                    row[name] = value
                else:
                    if raw not in metadata["categories"][name]:
                        errors.append(f"{name}: use a category from the example schema or leave blank.")
                    row[name] = raw
            if not errors:
                errors = consistency_errors(*(row[name] for name in ("day", "month", "pdays", "previous", "poutcome")))
            if errors:
                issues.append({"CSV row": row_number, "Issues": " ".join(errors)})
            else:
                rows.append(row)
                row_numbers.append(row_number)
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("Malformed CSV. Use UTF-8 and standard comma-separated quoting.") from exc
    if not total:
        raise ValueError("The CSV contains a header but no records.")
    return pd.DataFrame(rows, columns=features, index=row_numbers), issues, total


def predict_batch(customers, model, threshold):
    scores = model.predict_proba(customers)[:, list(model.classes_).index(1)]
    results = customers.copy()
    results.insert(0, "CSV row", customers.index)
    results["Uncalibrated Model Score"] = scores
    results["Decision Threshold"] = threshold
    results["Recommendation"] = np.where(scores >= threshold, "Prioritize contact", "Do not prioritize")
    return results.sort_values("Uncalibrated Model Score", ascending=False, kind="stable")


def export_results(results):
    safe = results.copy()
    for name in safe.select_dtypes(exclude="number"):
        safe[name] = safe[name].map(lambda value: "'" + value if isinstance(value, str)
                                    and (value.startswith(("\t", "\r", "\n"))
                                         or value.lstrip().startswith(("=", "+", "-", "@"))) else value)
    return safe.to_csv(index=False).encode("utf-8")
