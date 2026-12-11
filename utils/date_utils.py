from datetime import datetime
from fastapi import HTTPException

def validate_and_format_dates(from_date: str, to_date: str, date_format: str = "%d-%m-%Y") -> tuple[str, str]:
    _from_dt = _to_dt = None
    try:
        if from_date:
            _from_dt = datetime.strptime(from_date, date_format)
            from_date = _from_dt.strftime("%Y-%m-%d")
        if to_date:
            _to_dt = datetime.strptime(to_date, date_format)
            to_date = _to_dt.strftime("%Y-%m-%d")
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid date format. Use {date_format}.")
    if _from_dt and _to_dt and _to_dt < _from_dt:
        raise HTTPException(status_code=400, detail="End date cannot precede start date.")
    return from_date, to_date
