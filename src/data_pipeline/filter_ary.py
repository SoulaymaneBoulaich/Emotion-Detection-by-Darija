def filter_ary(rows):
    """Retain the original order within each official split."""
    for row in rows:
        if not row.get("id"):
            raise ValueError("Missing example ID")
        if row["id"].startswith("ary"):
            yield row
