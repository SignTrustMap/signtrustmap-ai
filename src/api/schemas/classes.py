from typing import List, Optional
from pydantic import BaseModel, Field


class SignClassItem(BaseModel):
    class_id: int = Field(..., description="Unique numerical class ID", examples=[0])
    class_name: str = Field(..., description="Machine-readable class name", examples=["No_entry"])
    human_readable_name: str = Field(..., description="Human-friendly class name", examples=["No entry"])
    prompt: str = Field(..., description="Formatted text prompt used for zero-shot classification", examples=["a photo of a No entry traffic sign."])
    category: Optional[str] = Field(None, description="Category code (e.g. PROHIBITORY, WARNING, ...)", examples=["PROHIBITORY"])
    name_vi: Optional[str] = Field(None, description="Vietnamese name of the sign according to QCVN 41:2019", examples=["Đường cấm / Cấm đi ngược chiều"])
    name_en: Optional[str] = Field(None, description="English name of the sign", examples=["No entry"])
    standard_code: Optional[str] = Field(None, description="Traffic standard code (e.g. P.102)", examples=["P.102"])


class CategoryItem(BaseModel):
    id: int = Field(..., description="Unique category ID", examples=[6])
    code: str = Field(..., description="Category machine code", examples=["PROHIBITORY"])
    name_vi: str = Field(..., description="Vietnamese category name", examples=["Biển báo cấm"])
    name_en: str = Field(..., description="English category name", examples=["Prohibitory sign"])
    description: str = Field(..., description="Category description", examples=["Nhóm biển báo cấm (P) theo QCVN 41:2019"])


class CategoryListResponse(BaseModel):
    total_categories: int = Field(..., description="Total count of sign categories", examples=[7])
    categories: List[CategoryItem] = Field(default_factory=list, description="List of sign categories")


class ClassifierClassesResponse(BaseModel):
    total_classes: int = Field(..., description="Total count of registered classifier classes", examples=[100])
    prompt_template: str = Field(..., description="Active prompt template used to format prompts", examples=["a photo of a {} traffic sign."])
    classes: List[SignClassItem] = Field(default_factory=list, description="List of classifier classes")

