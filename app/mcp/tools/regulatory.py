from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import pandas as pd
from app.config import get_settings

router = APIRouter()
_df: pd.DataFrame = None


def get_df() -> pd.DataFrame:
    global _df
    if _df is None:
        settings = get_settings()
        path = f"{settings.csv_data_path}/RegulatoryMinimumCoverage_Table.csv"
        _df = pd.read_csv(path)
    return _df


class RegQuery(BaseModel):
    business_type: str
    coverage_type: Optional[str] = None
    jurisdiction: Optional[str] = "UK"


@router.post("/lookup")
def lookup_regulatory(query: RegQuery):
    """
    Look up compulsory minimum coverage requirements for a business type.
    Returns governing legislation, regulator, and minimum limit.
    """
    df = get_df()

    mask = df["business_type"].str.lower().str.contains(
        query.business_type.lower(), na=False
    )
    if query.coverage_type:
        mask &= df["coverage_type"].str.lower().str.contains(
            query.coverage_type.lower(), na=False
        )
    if query.jurisdiction and query.jurisdiction.lower() not in ("uk", "all"):
        mask &= df["jurisdiction"].str.lower().str.contains(
            query.jurisdiction.lower(), na=False
        )

    results = df[mask]
    if results.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No regulatory data found for: '{query.business_type}'",
        )

    return results[[
        "coverage_type", "minimum_limit_gbp", "compulsory_flag",
        "governing_legislation", "regulator", "notes",
    ]].to_dict(orient="records")
