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
        path = f"{settings.csv_data_path}/BusinessRiskProfile_ScoringTable.csv"
        _df = pd.read_csv(path)
    return _df


class RiskQuery(BaseModel):
    business_type: str
    employee_band: Optional[str] = None
    claims_history: Optional[str] = None


@router.post("/lookup")
def lookup_risk(query: RiskQuery):
    """
    Look up risk profile scores for a given business type.
    Returns risk_score, risk_tier, recommended coverage limits, and underwriting notes.
    """
    df = get_df()

    mask = df["business_type"].str.lower().str.contains(
        query.business_type.lower(), na=False
    )
    if query.employee_band:
        mask &= df["employee_band"] == query.employee_band
    if query.claims_history:
        mask &= df["claims_history_3yr"].str.lower().str.contains(
            query.claims_history.lower(), na=False
        )

    results = df[mask].head(5)
    if results.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No risk data found for business type: '{query.business_type}'",
        )

    return results[[
        "business_type", "industry_sector", "employee_band",
        "risk_score_1_to_10", "risk_tier",
        "recommended_pl_limit_gbp", "recommended_pi_flag",
        "recommended_cyber_flag", "underwriting_notes",
    ]].to_dict(orient="records")
