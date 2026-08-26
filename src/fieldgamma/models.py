from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, normalize
from xgboost import XGBClassifier


class ProbabilisticClassifier(Protocol):
    classes_: np.ndarray

    def predict_proba(self, counts: np.ndarray) -> np.ndarray: ...


def l1_spectra(counts: np.ndarray) -> np.ndarray:
    return normalize(np.asarray(counts, dtype=np.float64), norm="l1", axis=1)


@dataclass
class PoissonTemplateClassifier:
    smoothing: float = 1e-8
    classes_: np.ndarray = field(init=False)
    templates_: np.ndarray = field(init=False)

    def fit(self, counts: np.ndarray, labels: np.ndarray) -> PoissonTemplateClassifier:
        self.classes_ = np.asarray(sorted(set(labels.tolist())))
        normalized = l1_spectra(counts)
        templates = []
        for label in self.classes_:
            template = normalized[labels == label].mean(axis=0) + self.smoothing
            template /= template.sum()
            templates.append(template)
        self.templates_ = np.vstack(templates)
        return self

    def predict_proba(self, counts: np.ndarray) -> np.ndarray:
        raw = np.asarray(counts, dtype=np.float64)
        log_likelihood = raw @ np.log(self.templates_.T)
        return softmax(log_likelihood, axis=1)


@dataclass
class NormalizedSklearnClassifier:
    estimator: Any

    @property
    def classes_(self) -> np.ndarray:
        return np.asarray(self.estimator.classes_)

    def fit(self, counts: np.ndarray, labels: np.ndarray) -> NormalizedSklearnClassifier:
        self.estimator.fit(l1_spectra(counts), labels)
        return self

    def predict_proba(self, counts: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict_proba(l1_spectra(counts)), dtype=np.float64)


@dataclass
class EncodedXGBoostClassifier:
    estimator: XGBClassifier
    encoder: LabelEncoder = field(default_factory=LabelEncoder)

    @property
    def classes_(self) -> np.ndarray:
        return np.asarray(self.encoder.classes_)

    def fit(self, counts: np.ndarray, labels: np.ndarray) -> EncodedXGBoostClassifier:
        encoded = self.encoder.fit_transform(labels)
        self.estimator.fit(l1_spectra(counts), encoded, verbose=False)
        return self

    def predict_proba(self, counts: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict_proba(l1_spectra(counts)), dtype=np.float64)


@dataclass
class KerasCNNClassifier:
    model: Any
    encoder: LabelEncoder
    history: dict[str, list[float]]

    @property
    def classes_(self) -> np.ndarray:
        return np.asarray(self.encoder.classes_)

    def predict_proba(self, counts: np.ndarray) -> np.ndarray:
        normalized = l1_spectra(counts)[..., np.newaxis]
        return np.asarray(self.model.predict(normalized, verbose=0), dtype=np.float64)


def _fit_cnn(
    counts: np.ndarray,
    labels: np.ndarray,
    validation_counts: np.ndarray,
    validation_labels: np.ndarray,
    *,
    seed: int,
    epochs: int,
    patience: int,
) -> KerasCNNClassifier:
    import tensorflow as tf
    from tensorflow import keras

    tf.keras.utils.set_random_seed(seed)
    encoder = LabelEncoder().fit(labels)
    y_train = encoder.transform(labels)
    y_validation = encoder.transform(validation_labels)
    x_train = l1_spectra(counts)[..., np.newaxis]
    x_validation = l1_spectra(validation_counts)[..., np.newaxis]
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(counts.shape[1], 1)),
            keras.layers.Conv1D(12, 7, strides=2, padding="same", activation="relu"),
            keras.layers.MaxPooling1D(2),
            keras.layers.Conv1D(24, 5, strides=2, padding="same", activation="relu"),
            keras.layers.GlobalAveragePooling1D(),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dropout(0.15),
            keras.layers.Dense(len(encoder.classes_), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=2e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, min_delta=1e-4
        )
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=epochs,
        batch_size=min(16, len(labels)),
        callbacks=callbacks,
        verbose=0,
        shuffle=True,
    ).history
    return KerasCNNClassifier(
        model=model,
        encoder=encoder,
        history={key: [float(value) for value in values] for key, values in history.items()},
    )


def fit_model(
    name: str,
    counts: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    validation_counts: np.ndarray,
    validation_labels: np.ndarray,
    cnn_epochs: int,
    cnn_patience: int,
) -> ProbabilisticClassifier:
    if name == "poisson_template":
        return PoissonTemplateClassifier().fit(counts, labels)
    if name == "logistic_regression":
        return NormalizedSklearnClassifier(
            LogisticRegression(C=10.0, max_iter=1000, random_state=seed)
        ).fit(counts, labels)
    if name == "random_forest":
        return NormalizedSklearnClassifier(
            RandomForestClassifier(
                n_estimators=240,
                max_features="sqrt",
                min_samples_leaf=1,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            )
        ).fit(counts, labels)
    if name == "xgboost":
        return EncodedXGBoostClassifier(
            XGBClassifier(
                n_estimators=160,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.8,
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=seed,
                n_jobs=1,
            )
        ).fit(counts, labels)
    if name == "cnn_1d":
        return _fit_cnn(
            counts,
            labels,
            validation_counts,
            validation_labels,
            seed=seed,
            epochs=cnn_epochs,
            patience=cnn_patience,
        )
    raise ValueError(f"Unknown model: {name}")
