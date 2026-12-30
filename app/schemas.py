from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class AlzheimersRequest(BaseModel):
    age: int = Field(..., ge=1, le=120)
    cognitive_test_score: int = Field(..., ge=0, le=100)
    family_history: Literal["Yes", "No"]
    genetic_risk_apoe4: Literal["Yes", "No"]


class DiabetesRequest(BaseModel):
    age: int = Field(..., ge=1, le=120)
    glucose: float = Field(..., ge=20, le=600)
    diabetes_pedigree_function: float = Field(..., ge=0.0, le=5.0)
    bmi: Optional[float] = Field(default=None, gt=0, le=100)
    height: Optional[float] = Field(default=None, gt=0, le=300)
    weight: Optional[float] = Field(default=None, gt=0, le=500)

    @model_validator(mode="after")
    def ensure_bmi_or_measurements(self) -> "DiabetesRequest":
        if self.bmi is None and (self.height is None or self.weight is None):
            raise ValueError("Provide either bmi or both height (cm) and weight (kg).")
        return self


class CancerRequest(BaseModel):
    age: float = Field(..., ge=1, le=120)
    gender: Literal["Male", "Female"]
    smoking: Literal["Yes", "No"]
    genetic_risk: Literal["None", "Low", "High"]
    physical_activity: float = Field(..., ge=0, le=168)
    alcohol_intake: float = Field(..., ge=0, le=200)
    cancer_history: Literal["Yes", "No"]
    bmi: Optional[float] = Field(default=None, gt=0, le=100)
    height: Optional[float] = Field(default=None, gt=0, le=300)
    weight: Optional[float] = Field(default=None, gt=0, le=500)

    @model_validator(mode="after")
    def ensure_bmi_or_measurements(self) -> "CancerRequest":
        if self.bmi is None and (self.height is None or self.weight is None):
            raise ValueError("Provide either bmi or both height (cm) and weight (kg).")
        return self


class FeatureContribution(BaseModel):
    feature: str
    label: str
    value: str
    contribution: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]
    bar_pct: int = Field(..., ge=0, le=100)


class PredictionResponse(BaseModel):
    prediction_id: Optional[int] = None
    disease: str
    result: str
    is_positive: bool
    probability: float
    probability_display: str
    model_name: Optional[str] = None
    explainability_method: Optional[str] = None
    feature_contributions: list[FeatureContribution] = Field(default_factory=list)
    health_impact: Optional[str] = None
    risk_factors: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    insights_source: Optional[str] = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=64)


class ChatSessionRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class ChatResponse(BaseModel):
    text: str
    sources: list[dict[str, str]] = Field(default_factory=list)
    disclaimer: str = (
        "This AI provides general health information only and is not a substitute "
        "for professional medical advice."
    )


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=40)
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)
    remember_me: bool = False


class ProfileUpdateRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=40)
    email: str = Field(..., min_length=5, max_length=255)


class PreferencesUpdateRequest(BaseModel):
    emailNotifications: bool = True
    researchUpdates: bool = False
    securityAlerts: bool = True


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=6, max_length=128)


class DeleteAccountRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=128)
