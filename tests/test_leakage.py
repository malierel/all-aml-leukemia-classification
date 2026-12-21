"""Sızıntı ve pipeline testleri.

Ham veri depoda yok (data/raw git'e girmiyor), bu yüzden testler Golub'a benzeyen sentetik veriyle
çalışıyor: ham MAS sinyali gibi negatif ve çok büyük değerler içeren, 7.000 yerine 1.500 genlik bir matris.
Böylece testler her bilgisayarda ve GitHub Actions'ta birkaç saniyede koşuyor.

Çalıştırmak için (proje kökünde):  python -m unittest discover -s tests -v
"""
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.pipeline import ClipLog2, ExpressedFilter, build_pipeline, welch_score


def fake_golub(n=60, p=1500, n_signal=0, seed=SEED):
    """Golub'a benzeyen sahte veri: çoğu gen tabanda (20'nin altında, negatifler dahil), bir kısmı ifade
    ediliyor. n_signal > 0 ise ilk n_signal gen AML'de gerçekten daha yüksek (gerçek sinyal)."""
    rng = np.random.default_rng(seed)
    y = np.array([0] * (n * 2 // 3) + [1] * (n - n * 2 // 3))  # Golub'daki gibi ~%65 ALL
    rng.shuffle(y)
    X = rng.normal(0, 60, size=(n, p))                      # gürültü: çoğu 20'nin altında, negatifler var
    expressed = rng.random(p) < 0.4                          # genlerin %40'ı ifade ediliyor
    X[:, expressed] += rng.lognormal(6, 1, size=expressed.sum())
    X[:, :n_signal] += (y[:, None] * 800.0)                  # sinyal genleri AML'de belirgin yüksek
    return X, y


def clf():
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)


class TestRandomLabels(unittest.TestCase):
    """Genlerle etiket arasında hiç bağ yokken doğru pipeline yazı-tura vermeli, sızıntılı yol vermemeli."""

    @classmethod
    def setUpClass(cls):
        X, y = fake_golub()
        cls.X, cls.y = X, np.random.default_rng(SEED).permutation(y)
        cls.cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)

    def test_correct_pipeline_is_chance(self):
        auc = cross_val_score(build_pipeline(clf(), k=50), self.X, self.y, cv=self.cv, scoring="roc_auc").mean()
        self.assertLess(abs(auc - 0.5), 0.15, f"Rastgele etikette AUC {auc:.3f}; 0,5'ten çok uzak")

    def test_leaky_selection_inflates_auc(self):
        # Yanlış yol: genleri bütün hastalara bakarak seçip sonra CV yapmak (Ambroise & McLachlan 2002)
        L = ExpressedFilter().fit_transform(ClipLog2().fit_transform(self.X))
        top = np.argsort(-welch_score(L, self.y)[0])[:50]
        leaky = cross_val_score(make_pipeline(StandardScaler(), clf()), L[:, top], self.y,
                                cv=self.cv, scoring="roc_auc").mean()
        self.assertGreater(leaky, 0.75, f"Sızıntılı yol AUC {leaky:.3f}; testin kendisi sızıntıyı göremiyor")


class TestFitOnlyOnTrain(unittest.TestCase):
    """Test hastaları hiçbir öğrenme adımına karışmamalı."""

    def setUp(self):
        self.X, self.y = fake_golub(n_signal=20)
        self.tr = np.arange(len(self.y)) < 40
        self.pipe = build_pipeline(clf(), k=50).fit(self.X[self.tr], self.y[self.tr])

    def _state(self):
        p = self.pipe
        return (p["filter"].mask_.copy(), p["scale"].mean_.copy(), p["scale"].scale_.copy(),
                p["select"].get_support().copy(), p["clf"].coef_.copy())

    def test_predict_does_not_change_learned_state(self):
        before = self._state()
        X_test = self.X[~self.tr] * 50  # test verisini bilerek bozuyoruz; yine de hiçbir şey değişmemeli
        self.pipe.predict(X_test)
        self.pipe.predict_proba(X_test)
        for a, b in zip(before, self._state()):
            np.testing.assert_array_equal(a, b)

    def test_prediction_independent_of_other_test_patients(self):
        # Bir test hastasının tahmini, öteki test hastalarının değerlerine bağlı olmamalı
        # (dönüşümler test setinin tamamından istatistik çıkarmıyor)
        X_test = self.X[~self.tr].copy()
        p1 = self.pipe.predict_proba(X_test)[0, 1]
        X_test[1:] = np.random.default_rng(0).normal(0, 5000, size=X_test[1:].shape)
        p2 = self.pipe.predict_proba(X_test)[0, 1]
        self.assertAlmostEqual(p1, p2, places=12)

    def test_refit_on_train_ignores_test_rows(self):
        # Test satırları değişse bile eğitim katında fit edilen model birebir aynı çıkmalı
        X2 = self.X.copy()
        X2[~self.tr] = 0
        other = build_pipeline(clf(), k=50).fit(X2[self.tr], self.y[self.tr])
        np.testing.assert_array_equal(other["select"].get_support(), self.pipe["select"].get_support())
        np.testing.assert_allclose(other["clf"].coef_, self.pipe["clf"].coef_)

    def test_real_signal_is_found(self):
        # Gerçek sinyal varken pipeline onu bulmalı: seçilen genler arasında sinyal genleri olmalı
        kept = np.flatnonzero(self.pipe["filter"].mask_)[self.pipe["select"].get_support(indices=True)]
        self.assertGreaterEqual(len(set(kept) & set(range(20))), 15)


class TestTransformers(unittest.TestCase):

    def test_cliplog_range(self):
        Z = ClipLog2().fit_transform(np.array([[-500.0, 0, 20, 1000, 1e6]]))
        np.testing.assert_allclose(Z, np.log2([[20, 20, 20, 1000, 16000]]))

    def test_filter_keeps_aml_only_gene(self):
        # Yalnız AML'de (hastaların ~%29'u) açılan gen %10 eşiğinde atılmamalı
        y = np.array([0] * 27 + [1] * 11)
        L = np.full((38, 3), np.log2(20.0))
        L[y == 1, 0] = 10.0          # yalnız AML'de ifade edilen gen
        L[:2, 1] = 10.0              # hastaların %5'inde ifade edilen gen -> atılmalı
        L[:, 2] = np.linspace(5, 12, 38)
        np.testing.assert_array_equal(ExpressedFilter().fit(L).mask_, [True, False, True])

    def test_welch_matches_scipy(self):
        from scipy import stats
        X, y = fake_golub(n=40, p=30, n_signal=5)
        t, p = stats.ttest_ind(X[y == 1], X[y == 0], equal_var=False)
        s, q = welch_score(X, y)
        np.testing.assert_allclose(s, np.abs(t))
        np.testing.assert_allclose(q, p)


class TestThresholdShift(unittest.TestCase):

    def test_gmm_recovers_shifted_threshold(self):
        # İki sınıf iyi ayrılıyor ama skorlar kaymış: 0,5 eşiği çok ALL'a AML der, GMM eşiği düzeltmeli
        from src.threshold_shift import gmm_threshold_predict
        rng = np.random.default_rng(SEED)
        y = np.array([0] * 100 + [1] * 25)
        logit = np.where(y == 1, 6.0, 1.0) + rng.normal(0, 0.6, len(y))
        score = 1 / (1 + np.exp(-logit))
        base_fp = ((score > 0.5) & (y == 0)).sum()
        pred, prior = gmm_threshold_predict(score, "ElasticNet-LR")
        self.assertGreater(base_fp, 50)
        self.assertLess(((pred == 1) & (y == 0)).sum(), 5)
        self.assertAlmostEqual(prior, 0.2, delta=0.05)

    def test_as1_detects_mean_below_one(self):
        import pandas as pd
        from src.threshold_shift import as1_test
        f = pd.DataFrame({"method": ["A"] * 25, "balanced_accuracy": np.r_[np.ones(5), np.full(20, 0.9)],
                          "n_train": 57, "n_test": 15})
        r = as1_test(f).iloc[0]
        self.assertAlmostEqual(r["mean"], 0.92)
        self.assertLess(r["p_one_sided"], 0.05)
        self.assertEqual(r["folds_at_1"], 5)


if __name__ == "__main__":
    unittest.main()
