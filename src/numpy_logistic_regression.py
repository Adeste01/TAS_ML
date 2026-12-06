"""
Implementasi Mandiri Logistic Regression dengan Regularisasi L2 Menggunakan NumPy Murni
Proyek TAS BD003 – Machine Learning / RPS MR-446 (S2 Sains Data, FSM UKSW)

Formulasi objektif yang digunakan setara secara matematis dengan scikit-learn
LogisticRegression(C=C, fit_intercept=True) (tanpa penalti pada bias/intercept b):

    J(w, b) = -(1/N) * sum_{i=1}^N [ y_i * log(p_i) + (1 - y_i) * log(1 - p_i) ]
              + (lambda / (2*N)) * ||w||_2^2,   dengan lambda = 1 / C

    p_i = sigma(x_i^T w + b) = 1 / (1 + exp(-(x_i^T w + b)))

Gradien analitik:
    dJ/dw = (1/N) * X^T (p - y) + (lambda / N) * w
    dJ/db = (1/N) * sum_{i=1}^N (p_i - y_i)
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np


class LogisticRegressionNumPy:
    """
    Pengklasifikasi Logistic Regression biner dengan regularisasi L2
    yang diimplementasikan secara mandiri menggunakan NumPy murni
    melalui Batch Gradient Descent (opsional akselerasi Nesterov/momentum).
    """

    def __init__(
        self,
        C: float = 1.0,
        learning_rate: float = 0.5,
        max_iter: int = 4000,
        tol: float = 1e-8,
        momentum: float = 0.0,
        fit_intercept: bool = True,
    ) -> None:
        if C <= 0:
            raise ValueError("Parameter C harus bernilai positif (> 0).")
        if learning_rate <= 0:
            raise ValueError("Parameter learning_rate harus bernilai positif (> 0).")
        self.C = float(C)
        self.reg_lambda = 1.0 / self.C
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.momentum = float(momentum)
        self.fit_intercept = bool(fit_intercept)

        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.loss_history_: List[float] = []
        self.grad_norm_history_: List[float] = []
        self.n_iter_: int = 0
        self.converged_: bool = False

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        """
        Fungsi sigmoid stabil secara numerik untuk menghindari overflow eksponensial:
          - untuk z >= 0: 1 / (1 + exp(-z))
          - untuk z < 0 : exp(z) / (1 + exp(z))
        """
        z = np.asarray(z, dtype=np.float64)
        out = np.empty_like(z, dtype=np.float64)
        pos_mask = z >= 0
        out[pos_mask] = 1.0 / (1.0 + np.exp(-z[pos_mask]))
        exp_z = np.exp(z[~pos_mask])
        out[~pos_mask] = exp_z / (1.0 + exp_z)
        return out

    def compute_objective(
        self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float
    ) -> Tuple[float, float]:
        """
        Menghitung:
          1. total_loss: Binary Cross-Entropy rata-rata + penalti L2 (lambda/(2N)) * ||w||_2^2
          2. log_loss_only: Binary Cross-Entropy rata-rata murni (tanpa penalti L2)
        Menggunakan identitas stabil numerik:
          -y*log(sigma(z)) - (1-y)*log(1-sigma(z)) = log(1 + exp(z)) - y*z
                                                   = max(z, 0) - y*z + log(1 + exp(-|z|))
        """
        n_samples = X.shape[0]
        z = X @ w + (b if self.fit_intercept else 0.0)
        per_sample_loss = np.maximum(z, 0.0) - y * z + np.log1p(np.exp(-np.abs(z)))
        log_loss_only = float(np.mean(per_sample_loss))
        l2_penalty = float((self.reg_lambda / (2.0 * n_samples)) * np.dot(w, w))
        return log_loss_only + l2_penalty, log_loss_only

    def compute_gradients(
        self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float
    ) -> Tuple[np.ndarray, float]:
        """Menghitung gradien analitik dJ/dw dan dJ/db secara eksak."""
        n_samples = X.shape[0]
        z = X @ w + (b if self.fit_intercept else 0.0)
        p = self.sigmoid(z)
        residual = p - y
        grad_w = (X.T @ residual) / n_samples + (self.reg_lambda / n_samples) * w
        grad_b = float(np.mean(residual)) if self.fit_intercept else 0.0
        return grad_w, grad_b

    def check_gradients_finite_diff(
        self, X: np.ndarray, y: np.ndarray, eps: float = 1e-6, seed: int = 42
    ) -> dict:
        """
        Verifikasi numerik gradien analitik terhadap beda hingga pusat (central finite difference):
          (J(theta + eps*e_k) - J(theta - eps*e_k)) / (2*eps)
        """
        rng = np.random.default_rng(seed)
        w_test = rng.normal(0.0, 0.1, size=X.shape[1])
        b_test = 0.05

        grad_w_ana, grad_b_ana = self.compute_gradients(X, y, w_test, b_test)

        # Hitung beda hingga untuk seluruh bobot dan bias
        grad_w_num = np.zeros_like(w_test)
        for k in range(len(w_test)):
            w_plus = w_test.copy()
            w_minus = w_test.copy()
            w_plus[k] += eps
            w_minus[k] -= eps
            j_plus, _ = self.compute_objective(X, y, w_plus, b_test)
            j_minus, _ = self.compute_objective(X, y, w_minus, b_test)
            grad_w_num[k] = (j_plus - j_minus) / (2.0 * eps)

        j_bp, _ = self.compute_objective(X, y, w_test, b_test + eps)
        j_bm, _ = self.compute_objective(X, y, w_test, b_test - eps)
        grad_b_num = (j_bp - j_bm) / (2.0 * eps)

        max_abs_err_w = float(np.max(np.abs(grad_w_ana - grad_w_num)))
        rel_err_w = float(
            np.linalg.norm(grad_w_ana - grad_w_num)
            / (np.linalg.norm(grad_w_ana) + np.linalg.norm(grad_w_num) + 1e-15)
        )
        abs_err_b = float(abs(grad_b_ana - grad_b_num))

        return {
            "eps": eps,
            "max_abs_error_w": max_abs_err_w,
            "relative_error_w": rel_err_w,
            "abs_error_b": abs_err_b,
            "passed_1e_7": bool(max_abs_err_w < 1e-7 and abs_err_b < 1e-7),
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionNumPy":
        """Melatih parameter w dan b menggunakan Gradient Descent (dengan opsi momentum)."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_features = X.shape[1]

        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        v_w = np.zeros(n_features, dtype=np.float64)
        v_b = 0.0

        self.loss_history_ = []
        self.grad_norm_history_ = []
        self.converged_ = False

        for it in range(1, self.max_iter + 1):
            grad_w, grad_b = self.compute_gradients(X, y, w, b)
            grad_norm = float(np.sqrt(np.dot(grad_w, grad_w) + grad_b * grad_b))

            total_loss, _ = self.compute_objective(X, y, w, b)
            self.loss_history_.append(total_loss)
            self.grad_norm_history_.append(grad_norm)

            if grad_norm < self.tol:
                self.converged_ = True
                self.n_iter_ = it
                break

            if self.momentum > 0.0:
                v_w = self.momentum * v_w + grad_w
                v_b = self.momentum * v_b + grad_b
                w -= self.learning_rate * v_w
                if self.fit_intercept:
                    b -= self.learning_rate * v_b
            else:
                w -= self.learning_rate * grad_w
                if self.fit_intercept:
                    b -= self.learning_rate * grad_b
            self.n_iter_ = it

        self.weights_ = w
        self.bias_ = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Mengembalikan probabilitas [P(y=0|x), P(y=1|x)] kompatibel dengan konvensi scikit-learn."""
        if self.weights_ is None:
            raise RuntimeError("Model belum dilatih. Panggil .fit() terlebih dahulu.")
        X = np.asarray(X, dtype=np.float64)
        p1 = self.sigmoid(X @ self.weights_ + (self.bias_ if self.fit_intercept else 0.0))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Mengembalikan prediksi kelas biner (0/1) berdasarkan ambang probabilitas."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
