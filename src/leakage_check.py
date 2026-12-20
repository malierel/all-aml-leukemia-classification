"""Pipeline'ın gerçekten sızıntısız olduğunu kanıtlayan iki kontrol.

1) Rastgele etiket testi: Etiketleri karıştırıyoruz, yani genlerle sınıf arasında hiçbir gerçek ilişki
   kalmıyor. Doğru kurulmuş bir pipeline burada AUC ~0,5 (yazı tura) vermeli.
   Karşılaştırma için "yanlış" yolu da deniyoruz: genleri önce 72 hastanın hepsine bakarak seçip sonra
   CV yapmak. Bu yol rastgele etikette bile yüksek AUC verirse, sızıntının sonucu ne kadar şişirdiğini
   kendi gözümüzle görmüş oluyoruz (Ambroise & McLachlan 2002'nin gösterdiği seçim yanlılığı).
2) Fit kontrolü: Pipeline'ı yalnızca eğitim setinde fit edince filtre/ölçek/seçim kararlarının hepsinin
   eğitim setinden geldiğini, test setinin onları değiştirmediğini kontrol ediyoruz.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.load_golub import load_all
from src.pipeline import ClipLog2, ExpressedFilter, build_pipeline, welch_score


def _clf():
    # Bu kontrolde ayar araması yapmıyoruz; amaç model değil, sızıntıyı ölçmek
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)


def random_label_test(k=50, n_perm=5):
    X, y, _ = load_all()
    rng = np.random.default_rng(SEED)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)

    rows = []
    for i in range(n_perm):
        y_rand = rng.permutation(y.values)  # sınıf oranı aynı, ama genlerle bağ koptu

        # Doğru yol: seçim her katta Pipeline içinde, sadece eğitim katına bakarak
        good = cross_val_score(build_pipeline(_clf(), k=k), X.values, y_rand,
                               cv=cv, scoring="roc_auc").mean()

        # Yanlış yol: genleri önce TÜM hastalara (doğrulama katları dahil) bakarak seçiyoruz
        L = ClipLog2().fit_transform(X.values)
        L = ExpressedFilter().fit_transform(L)
        top = np.argsort(-welch_score(L, y_rand)[0])[:k]
        bad = cross_val_score(make_pipeline(StandardScaler(), _clf()), L[:, top], y_rand,
                              cv=cv, scoring="roc_auc").mean()
        rows.append((good, bad))

    good, bad = np.array(rows).T
    return {"k": k, "n_perm": n_perm,
            "auc_dogru_ort": float(good.mean()), "auc_dogru_std": float(good.std()),
            "auc_sizintili_ort": float(bad.mean()), "auc_sizintili_std": float(bad.std())}


def fit_only_on_train_test():
    X, y, split = load_all()
    tr = (split == "train").values
    pipe = build_pipeline(_clf(), k=50).fit(X.values[tr], y.values[tr])

    def selected_genes(p):
        # Seçilen genlerin orijinal sütun numaraları (filtre + seçim zincirini geri izliyoruz)
        return set(np.flatnonzero(p["filter"].mask_)[p["select"].get_support(indices=True)])

    # Test seti tahmin sırasında hiçbir şeyi yeniden öğrenmemeli: tahminden önce ve sonra
    # filtre, ölçek ve seçim kararları birebir aynı kalmalı
    before = (pipe["filter"].mask_.copy(), pipe["scale"].mean_.copy(), selected_genes(pipe))
    pipe.predict(X.values[~tr])
    unchanged = (np.array_equal(before[0], pipe["filter"].mask_)
                 and np.array_equal(before[1], pipe["scale"].mean_)
                 and before[2] == selected_genes(pipe))
    assert unchanged

    # Karşılaştırma: 72 hastanın hepsiyle fit edilseydi seçilen 50 genin kaçı değişirdi?
    # Fark ne kadar büyükse, test hastalarının sızması seçimi o kadar etkilerdi.
    full = build_pipeline(_clf(), k=50).fit(X.values, y.values)
    overlap = len(selected_genes(pipe) & selected_genes(full))

    return {"n_gen_filtre_sonrasi": int(pipe["filter"].mask_.sum()),
            "test_tahmini_kararlari_degistirmedi": unchanged,
            "egitim_ile_72_secimi_ortak_gen": overlap}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print(fit_only_on_train_test())
    print(random_label_test())
