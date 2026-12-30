"""Bounded, schema-validated CSV ingestion with duplicate-header detection."""
import csv
import io
import pandas as pd
from .data import canonicalize, validate_features
MAX_BYTES=10*1024*1024
MAX_ROWS=50_000

def read_csv_bytes(raw):
    if len(raw)>MAX_BYTES: raise ValueError("CSV exceeds 10 MB.")
    try:
        text=raw.decode("utf-8-sig")
        reader=csv.reader(io.StringIO(text),strict=True)
        columns=next(reader,[])
        if not columns or any(not c.strip() for c in columns):
            raise ValueError("CSV requires nonempty column names.")
        canonicalize(pd.DataFrame(columns=columns))
        for i,row in enumerate(reader,1):
            if i>MAX_ROWS: raise ValueError("CSV exceeds 50,000 data rows.")
            if len(row)!=len(columns): raise ValueError(f"CSV record {i} has an incorrect number of fields.")
        parsed=pd.read_csv(io.StringIO(text),dtype=str,keep_default_na=False)
        return validate_features(parsed)
    except (UnicodeDecodeError,csv.Error,pd.errors.ParserError) as e:
        raise ValueError("Provide a valid UTF-8 comma-separated CSV.") from e
