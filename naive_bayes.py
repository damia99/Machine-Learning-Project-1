
import numpy as np

HAM, SPAM = 0, 1


class MultinomialNB:

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    # LEARN_NAIVE_BAYES_TEXT
    def fit(self, X, y):

        y = np.asarray(y)

        n_docs, V = X.shape

        self.V_ = V
        self.log_prior_ = np.zeros(2)
        self.log_lik_ = np.zeros((2, V))

        for c in (HAM, SPAM):

            Xc = X[y == c]

            self.log_prior_[c] = np.log(
                Xc.shape[0] / n_docs
            )

            n_k = np.asarray(
                Xc.sum(axis=0)
            ).ravel().astype(float)

            n = n_k.sum()

            self.log_lik_[c] = (
                np.log(n_k + self.alpha)
                - np.log(n + self.alpha * V)
            )

        return self

    # CLASSIFY_NAIVE_BAYES_TEXT
    def log_scores(self, X):

        scores = X @ self.log_lik_.T

        return np.asarray(scores) + self.log_prior_

    def log_odds(self, X):

        s = self.log_scores(X)

        return s[:, SPAM] - s[:, HAM]

    def predict_proba_spam(self, X):

        d = self.log_odds(X)

        out = np.empty_like(d)

        pos = d >= 0

        out[pos] = 1.0 / (
            1.0 + np.exp(-d[pos])
        )

        e = np.exp(d[~pos])

        out[~pos] = e / (1.0 + e)

        return out

    def predict(self, X, lam=1.0):

        return (
            self.log_odds(X) > np.log(lam)
        ).astype(int)
