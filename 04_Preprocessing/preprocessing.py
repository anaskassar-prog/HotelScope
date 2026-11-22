"""Training-only preprocessing for Hotel Booking Demand."""
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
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
    "deposit_type": "Bu ilk sürümde kayıt anındaki değeri doğrulanmadı.",
    "adr": "Son hesaplanan ortalama fiyatın ilk rezervasyonda bilindiği doğrulanmadı.",
    "required_car_parking_spaces": "İsteklerin kaydedildiği zaman doğrulanmadı.",
    "total_of_special_requests": "İstekler rezervasyon sonrasında güncellenebilir.",
    "company": "Çok yüksek eksiklik; ilk modelde kapsam dışı. Agent ile birlikte ayrıca denenebilir.",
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


def read_split(project_root, name, metadata):
    entry = next(item for item in metadata["splits"] if item["split"] == name)
    path = project_root / "data" / "splits" / f"{name}.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    if digest != entry["sha256"]:
        raise ValueError(f"Dosya değişmiş: {name}")
    frame = pd.read_csv(path)
    if len(frame) != entry["rows"] or not frame["is_canceled"].isin([0, 1]).all():
        raise ValueError(f"Geçersiz satır veya hedef: {name}")
    return frame


def run(project_root=None):
    project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    output = project_root / "04_Preprocessing"
    output.mkdir(exist_ok=True)
    metadata = json.loads(
        (project_root / "data/splits/split_metadata.json").read_text(encoding="utf-8-sig")
    )
    train = read_split(project_root, "train", metadata)
    validation = read_split(project_root, "validation", metadata)
    y_train = train["is_canceled"].to_numpy(dtype=np.int8)
    y_validation = validation["is_canceled"].to_numpy(dtype=np.int8)
    inputs = train.drop(columns="is_canceled")
    validation_inputs = validation.drop(columns="is_canceled")
    processor = build_preprocessor()
    X_train = sparse.csr_matrix(processor.fit_transform(inputs))
    X_validation = sparse.csr_matrix(processor.transform(validation_inputs))

    names = processor.named_steps["columns"].get_feature_names_out().tolist()
    assert X_train.shape[0] == len(train)
    assert X_validation.shape == (len(validation), X_train.shape[1])
    assert len(names) == X_train.shape[1] == len(set(names))
    assert np.isfinite(X_train.data).all() and np.isfinite(X_validation.data).all()

    # Non-input outcome fields must have no effect on transformed features.
    changed = inputs.head(10).copy()
    for column in EXCLUDED:
        changed[column] = "IGNORED"
    expected = sparse.csr_matrix(processor.transform(inputs.head(10)))
    actual = sparse.csr_matrix(processor.transform(changed))
    assert (actual != expected).nnz == 0

    # Check supported missing values, unknown categories and zero-night bookings.
    probe = inputs.head(2).copy()
    for column in CATEGORICAL:
        probe[column] = probe[column].astype(object)
        probe.loc[probe.index[0], column] = "UNSEEN_CATEGORY"
        probe.loc[probe.index[1], column] = None
    for column in NUMERIC_RAW:
        probe[column] = probe[column].astype(float)
        probe.loc[probe.index[1], column] = np.nan
    probe.loc[probe.index[0], ["stays_in_weekend_nights", "stays_in_week_nights"]] = 0
    probe_result = sparse.csr_matrix(processor.transform(probe))
    assert probe_result.shape == (2, len(names))
    assert np.isfinite(probe_result.data).all()

    model_path = output / "preprocessor.joblib"
    joblib.dump(processor, model_path)
    restored = joblib.load(model_path)
    restored_result = sparse.csr_matrix(restored.transform(inputs.head(10)))
    assert (restored_result != expected).nnz == 0

    # Full raw row equality follows the split-stage group rule.
    group_ids = pd.util.hash_pandas_object(train, index=False).to_numpy(dtype=np.uint64)
    assert len(np.unique(group_ids)) == len(train.drop_duplicates())
    sparse.save_npz(output / "X_train.npz", X_train)
    sparse.save_npz(output / "X_validation.npz", X_validation)
    np.save(output / "y_train.npy", y_train)
    np.save(output / "y_validation.npy", y_validation)
    np.save(output / "train_group_ids.npy", group_ids)
    (output / "feature_names.json").write_text(
        json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    engineered = processor.named_steps["features"].transform(inputs)
    numeric_imputer = processor.named_steps["columns"].named_transformers_["numeric"].named_steps["impute"]
    medians = dict(zip(NUMERIC, numeric_imputer.statistics_.tolist()))
    missing = train.isna().sum()
    quality = {
        "missing_values": {name: int(count) for name, count in missing.items() if count},
        "duplicate_extra_rows": int(train.duplicated().sum()),
        "zero_guests": int(engineered["zero_guests"].eq(1).sum()),
        "zero_nights": int(engineered["zero_nights"].eq(1).sum()),
        "negative_adr": int(train["adr"].lt(0).sum()),
        "max_adr": float(train["adr"].max()),
    }
    summary = {
        "train_rows": len(train),
        "validation_rows": len(validation),
        "raw_input_columns": len(NUMERIC_RAW + CATEGORICAL),
        "derived_columns": DERIVED,
        "transformed_features": len(names),
        "train_matrix_shape": list(X_train.shape),
        "validation_matrix_shape": list(X_validation.shape),
        "training_quality": quality,
        "training_medians": medians,
        "excluded_columns": EXCLUDED,
        "category_min_frequency": 20,
        "row_policy": "All rows retained; zero-guest and zero-night flags added.",
        "split_policy": "Only training fit; validation transform; test file not loaded.",
        "checks": {
            "finite_matrices": True, "same_feature_order": True,
            "excluded_fields_invariance": True, "missing_and_unseen_inputs": True,
            "saved_processor_roundtrip": True, "group_ids_match_unique_rows": True,
        },
        "versions": {"pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }
    (output / "preprocessing_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    return summary


if __name__ == "__main__":
    # Import by module name so saved pipelines can be loaded in later stages.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preprocessing import run as run_preprocessing
    run_preprocessing()
