"""Training-only preprocessing for Hotel Booking Demand."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_RAW = [
    "lead_time", "arrival_date_year", "arrival_date_week_number",
    "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled",
]
CATEGORICAL = [
    "hotel", "arrival_date_month", "meal", "country", "market_segment",
    "distribution_channel", "reserved_room_type", "customer_type", "agent",
]
DERIVED = ["total_nights", "total_guests", "has_children", "zero_guests", "zero_nights"]
NUMERIC = NUMERIC_RAW + DERIVED
EXCLUDED = {
    "is_canceled": "Hedef; modele girdi olarak verilmez.",
    "reservation_status": "Sonucu doğrudan bildirir.",
    "reservation_status_date": "Son durumun tarihidir.",
    "assigned_room_type": "Oda ataması rezervasyondan sonra değişebilir.",
    "booking_changes": "Rezervasyon sonrasındaki değişiklikleri içerir.",
    "days_in_waiting_list": "Son bekleme süresi ilk kayıt anında bilinmeyebilir.",
    "deposit_type": "İlk kayıt anındaki değeri doğrulanmadı.",
    "adr": "Son hesaplanan ortalama fiyatın ilk rezervasyonda bilindiği doğrulanmadı.",
    "required_car_parking_spaces": "İsteklerin kaydedildiği zaman doğrulanmadı.",
    "total_of_special_requests": "İstekler rezervasyon sonrasında güncellenebilir.",
    "company": "Yüksek eksiklik nedeniyle dışlandı.",
}


class BookingFeatures(TransformerMixin, BaseEstimator):
    """Select known inputs and derive features without learning from other rows."""

    def fit(self, X, y=None):
        self.transform(X.head(1))
        return self

    def transform(self, X):
        missing = sorted(set(NUMERIC_RAW + CATEGORICAL) - set(X.columns))
        if missing:
            raise ValueError(f"Eksik girdi sütunları: {missing}")
        result = pd.DataFrame(index=X.index)
        for column in NUMERIC_RAW:
            values = pd.to_numeric(X[column], errors="coerce").astype(float)
            result[column] = values.where(np.isfinite(values) & values.ge(0))
        for column in CATEGORICAL:
            values = X[column].astype("string").str.strip()
            if column == "agent":
                # 240 and 240.0 represent the same categorical agent code.
                values = values.str.replace(r"\.0+$", "", regex=True)
            values = values.mask(values.isin(["", "NULL", "NA", "NaN", "nan"]))
            result[column] = values.astype(object).where(values.notna(), np.nan)
        result["total_nights"] = result[
            ["stays_in_weekend_nights", "stays_in_week_nights"]
        ].sum(axis=1, min_count=2)
        result["total_guests"] = result[
            ["adults", "children", "babies"]
        ].sum(axis=1, min_count=3)
        children = result[["children", "babies"]].sum(axis=1, min_count=2)
        result["has_children"] = children.gt(0).astype(float).where(children.notna())
        result["zero_guests"] = result["total_guests"].eq(0).astype(float).where(
            result["total_guests"].notna()
        )
        result["zero_nights"] = result["total_nights"].eq(0).astype(float).where(
            result["total_nights"].notna()
        )
        return result[NUMERIC + CATEGORICAL]


def build_preprocessor():
    """Return an unfitted pipeline. Refit this inside every CV training fold."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=True)),
    ])
    columns = ColumnTransformer(
        [("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)],
        sparse_threshold=1.0,
    )
    return Pipeline([("features", BookingFeatures()), ("columns", columns)])
