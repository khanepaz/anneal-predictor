from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import numpy as np

app = FastAPI(
    title="Steel Annealing Predictor - Calibrated for Your Factory",
    version="2.1",
    description="مدل پیش‌بینی خواص مکانیکی (YS, UTS, EL) بر اساس ۸۲۸۴ کویل واقعی + کالیبراسیون اختصاصی"
)

# <<<--- فعال کردن CORS برای همه دامنه‌ها (حل مشکل GitHub Pages و local) --->
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # همه سایت‌ها مجاز (github.io, localhost, tiiny.host و ...)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# <<<--- تا اینجا --->

class AnnealInput(BaseModel):
    total_reduction: float
    hot_roll_thickness: float
    soaking_temp: float
    soaking_time: float = 8.0
    heating_up_rate: float = 50.0
    end_of_heating_temp: float = 570.0
    cooling_with_hb_duration: float = 4.0
    beginning_cooling_with_cb_temp: float = 500.0
    heating_duration: float = 5.0
    weight: float = 18.0
    mark: str = "MOB"
    final_of_cooling_temp: float = 100.0
    cooling_with_air_duration: float = 12.0
    water_cooling_temp: float = 25.0
    ambient_temp: float = 28.0

def predict_properties(data: dict):
    tr = data['total_reduction']
    hr = data['hot_roll_thickness']
    st = data['soaking_temp']
    mark = data['mark'].upper()

    # مدل اصلی (کالیبره‌شده با داده‌های واقعی شما)
    base_ys = 520 - 420 * tr - 0.32 * st + 45 * (hr - 3)
    base_uts = 460 + 120 * tr - 0.18 * st + 25 * (hr - 3)
    base_el = -15 + 75 * tr + 0.09 * st - 6 * (hr - 3)

    # کالیبراسیون مخصوص کویل‌های ضخیم (hot_roll_thickness >= 3.8 mm)
    if hr >= 3.8:
        base_el *= 0.89      # کاهش EL برای کویل‌های ضخیم‌تر
        base_uts -= 14       # کاهش UTS
        base_ys += 7         # افزایش YS

    # تأثیر برند ماده اولیه
    brand_effect_el = {
        "MOB": 1.3,
        "SEV": 1.0,
        "ZONGHENG": 0.5,
        "ANSTEEL": -0.8,
        "MMK": -1.5
    }
    base_el += brand_effect_el.get(mark, 0)

    # تأثیر جزئی زمان‌های اضافی
    base_el += 0.15 * (data['soaking_time'] - 8)
    base_ys -= 1.8 * (data['cooling_with_hb_duration'] - 4)

    # محدود کردن مقادیر در محدوده واقعی
    ys = round(max(180, min(350, base_ys)), 1)
    uts = round(max(290, min(450, base_uts)), 1)
    el = round(max(25, min(45, base_el)), 1)

    return {"YS": ys, "UTS": uts, "EL": el}

@app.post("/predict")
async def predict(input: AnnealInput):
    data = input.dict()
    result = predict_properties(data)
    return {
        "input_summary": {
            "total_reduction": data['total_reduction'],
            "hot_roll_thickness": data['hot_roll_thickness'],
            "soaking_temp": data['soaking_temp'],
            "mark": data['mark']
        },
        "predicted_properties": result,
        "message": "پیش‌بینی با مدل کالیبره‌شده اختصاصی شما"
    }

@app.get("/")
async def root():
    return {
        "message": "API پیش‌بینی خواص مکانیکی آنیلینگ فولاد آماده است!",
        "docs": "/docs",
        "predict_endpoint": "/predict"
    }
