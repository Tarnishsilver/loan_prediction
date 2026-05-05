from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

app = FastAPI(
    title="Loan Default Prediction API",
    description="REST API for predicting loan approval/rejection using Random Forest",
    version="1.0.0"
)

model = joblib.load("model.pkl")
artifacts = joblib.load("artifacts.pkl")

FEATURES = artifacts["FEATURES"]


class LoanApplication(BaseModel):
    no_of_dependents: int = Field(ge=0, le=10, examples=[2])
    education: str = Field(examples=["Graduate"])
    self_employed: str = Field(examples=["Yes"])
    income_annum: float = Field(gt=0, examples=[500000])
    loan_amount: float = Field(gt=0, examples=[2000000])
    loan_term: int = Field(gt=0, le=360, examples=[240])
    cibil_score: int = Field(ge=300, le=900, examples=[750])
    residential_assets_value: float = Field(ge=0, examples=[1500000])
    commercial_assets_value: float = Field(ge=0, examples=[500000])
    luxury_assets_value: float = Field(ge=0, examples=[1000000])
    bank_asset_value: float = Field(ge=0, examples=[300000])


@app.get("/")
def root():
    return {
        "message": "Loan Default Prediction API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model": "Random Forest (GridSearchCV tuned)"}


@app.post("/predict")
def predict(loan: LoanApplication):
    try:
        cibil_category_map = {1: "Poor", 2: "Fair", 3: "Good", 4: "Very Good", 5: "Excellent"}
        cibil_score = loan.cibil_score
        cibil_score_clipped = max(301, min(899, cibil_score))
        if cibil_score_clipped <= 500:
            cibil_category = 1
        elif cibil_score_clipped <= 600:
            cibil_category = 2
        elif cibil_score_clipped <= 700:
            cibil_category = 3
        elif cibil_score_clipped <= 800:
            cibil_category = 4
        else:
            cibil_category = 5

        edu_map = {e: i for i, e in enumerate(artifacts["le_edu_classes"])}
        se_map = {s: i for i, s in enumerate(artifacts["le_se_classes"])}

        education_encoded = edu_map.get(loan.education)
        if education_encoded is None:
            raise ValueError(f"Unknown education value: {loan.education}. Must be one of {list(edu_map.keys())}")

        self_employed_encoded = se_map.get(loan.self_employed)
        if self_employed_encoded is None:
            raise ValueError(f"Unknown self_employed value: {loan.self_employed}. Must be one of {list(se_map.keys())}")

        loan_to_income_ratio = loan.loan_amount / loan.income_annum
        total_assets = (
            loan.residential_assets_value +
            loan.commercial_assets_value +
            loan.luxury_assets_value +
            loan.bank_asset_value
        )
        asset_to_loan_ratio = total_assets / loan.loan_amount

        input_data = pd.DataFrame([{
            "no_of_dependents": loan.no_of_dependents,
            "education": education_encoded,
            "self_employed": self_employed_encoded,
            "income_annum": loan.income_annum,
            "loan_amount": loan.loan_amount,
            "loan_term": loan.loan_term,
            "cibil_category": cibil_category,
            "residential_assets_value": loan.residential_assets_value,
            "commercial_assets_value": loan.commercial_assets_value,
            "luxury_assets_value": loan.luxury_assets_value,
            "bank_asset_value": loan.bank_asset_value,
            "loan_to_income_ratio": loan_to_income_ratio,
            "total_assets": total_assets,
            "asset_to_loan_ratio": asset_to_loan_ratio,
        }])

        input_data = input_data[FEATURES]

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]

        status = "Rejected" if prediction == 1 else "Approved"
        confidence = float(probability[prediction]) * 100

        return {
            "status": status,
            "confidence": round(confidence, 2),
            "probability_approved": round(float(probability[0]) * 100, 2),
            "probability_rejected": round(float(probability[1]) * 100, 2),
            "cibil_category": cibil_category_map[cibil_category],
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
