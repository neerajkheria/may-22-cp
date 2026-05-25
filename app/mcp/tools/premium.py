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
        path = f"{settings.csv_data_path}/PremiumBenchmark_Table.csv"
        _df = pd.read_csv(path)
    return _df


class PremiumQuery(BaseModel):
    coverage_type: str
    business_size: Optional[str] = None
    industry_sector: Optional[str] = None
    risk_tier: Optional[str] = None


@router.post("/lookup")
def lookup_premium(query: PremiumQuery):
    """
    Look up indicative premium benchmarks for a given coverage type.
    All results are indicative only — not a quotation.
    """
    df = get_df()

    mask = df["coverage_type"].str.lower().str.contains(
        query.coverage_type.lower(), na=False
    )
    if query.business_size:
        mask &= df["business_size"].str.lower().str.contains(
            query.business_size.lower(), na=False
        )
    if query.industry_sector:
        mask &= df["industry_sector"].str.lower().str.contains(
            query.industry_sector.lower(), na=False
        )
    if query.risk_tier:
        mask &= df["risk_tier"].str.lower() == query.risk_tier.lower()

    results = df[mask].head(5)
    if results.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No premium data found for coverage type: '{query.coverage_type}'",
        )

    return {
        "disclaimer": "All figures are indicative benchmarks only — not a premium quotation. Subject to full underwriting assessment.",
        "results": results[[
            "coverage_type", "business_size", "industry_sector", "risk_tier",
            "indicative_annual_premium_low_gbp",
            "indicative_annual_premium_high_gbp",
            "indicative_annual_premium_mid_gbp",
            "key_rating_factors",
        ]].to_dict(orient="records"),
    }
