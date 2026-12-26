"""Structured data passed between agents. Agents exchange these, never free text."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DocType = Literal["id_doc", "payslip", "unknown"]
Recommendation = Literal["du_dieu_kien", "khong_du_dieu_kien", "can_bo_sung"]


class LoanRequest(BaseModel):
    so_tien: int | None = Field(default=None, description="Requested amount (VND)")
    ky_han_thang: int | None = Field(default=None, description="Term in months")
    muc_dich: str | None = None


class Extraction(BaseModel):
    doc_type: DocType
    fields: dict[str, str | int | None] = Field(default_factory=dict)
    missing: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    ocr_confidence: float | None = None


class RuleResult(BaseModel):
    rule: str
    passed: bool
    detail: str


class PolicyReport(BaseModel):
    rules: list[RuleResult]
    tier_rate: float | None = None
    max_amount: int | None = None
    recommendation: Recommendation

    @property
    def failed(self) -> list[str]:
        return [r.rule for r in self.rules if not r.passed]


class Schedule(BaseModel):
    so_tien: int
    ky_han_thang: int
    lai_suat_nam: float
    tra_thang_dau: int
    tra_thang_cuoi: int
    tong_tien_lai: int
    rows: list[dict] = Field(default_factory=list)
