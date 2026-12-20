"""Bonus modeller: B1 (derin öğrenme, MLP) ve B2 (transformer tabanlı TabPFN v2).

İkisi de sklearn arayüzüne uyduruldu; böylece ana deneylerdeki Pipeline'ın (filtre → z-skor → Welch k gen)
sonuna takılıyor ve AYNI nested CV fonksiyonuyla, AYNI dış katlarda, AYNI metriklerle ölçülüyor
(yönerge bonus kuralı: "aynı doğrulama protokolü ve aynı metrikler").

GPU: Ekran kartı (CUDA) varsa onu kullanıyor, yoksa sessizce CPU'ya düşüyor; kod GPU'suz makinede de çalışır.
"""
import os

# cuBLAS'ın GPU'da da her seferinde aynı sonucu vermesi için gerekli ayar (torch import edilmeden önce)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from torch import nn

from src.config import SEED

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# MLP varsayılan olarak CPU'da: ağ ve veri çok küçük, GPU'nun her adımdaki başlatma maliyeti hesaplamanın
# kendisinden büyük kalıyor. Ölçtük: Golub'da bir dış kat GPU'da (tek süreç) 117 s, CPU'da 12 çekirdek paralel
# 24 s. Üstelik CPU'da sonuçlar ekran kartı olmayan bir makinede de birebir aynı çıkıyor.
# TabPFN ise büyük bir transformer; o GPU'da (varsa) çalışıyor. İstenirse MLP_DEVICE=cuda ile değiştirilebilir.
MLP_DEVICE = os.environ.get("MLP_DEVICE", "cpu")
torch.use_deterministic_algorithms(True, warn_only=True)


class MLPClassifierTorch(BaseEstimator, ClassifierMixin):
    """İki gizli katmanlı, dropout ve weight decay'li küçük bir MLP.

    Neden bu kadar küçük? Golub'da eğitim katında ~58 hasta var; büyük bir ağ bunları anında ezberler.
    Aşırı öğrenmeye karşı üç önlem:
      - dropout: eğitimde her adımda nöronların bir kısmını rastgele kapatıyor
      - weight decay (AdamW): ağırlıkları küçük tutan L2 benzeri ceza
      - erken durdurma: eğitim katının İÇİNDEN ayırdığımız %20'lik doğrulama parçasında kayıp
        `patience` epoch boyunca iyileşmezse duruyoruz ve en iyi epoch'un ağırlıklarına dönüyoruz.
        Bu parça dış katın test hastalarından değil, eğitim katından geliyor; yani sızıntı yok.
    Sınıf dengesizliği: kayıpta AML örneklerine (ALL sayısı / AML sayısı) kat ağırlık (class_weight'in karşılığı).
    """

    # max_epochs ilk denemede 300'dü; kayıp eğrisinde Golub'da doğrulama kaybı 300. epoch'ta hâlâ azalıyordu ve
    # erken durdurma hiç devreye girmiyordu (durmayı epoch sınırı belirliyordu). Sınırı 1000'e çıkardık ki
    # durma kararını gerçekten doğrulama kaybı versin. 300 epoch sonuçları results/ablation_mlp_300epoch/ altında.
    def __init__(self, hidden=64, dropout=0.3, weight_decay=1e-3, lr=1e-3, max_epochs=1000, patience=30,
                 val_frac=0.2, random_state=SEED):
        self.hidden = hidden
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.lr = lr
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_frac = val_frac
        self.random_state = random_state

    def _net(self, d):
        h = self.hidden
        return nn.Sequential(
            nn.Linear(d, h), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(h, max(h // 2, 4)), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(max(h // 2, 4), 1),
        )

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=self.val_frac, stratify=y,
                                              random_state=self.random_state)
        torch.set_num_threads(1)  # CPU'da paralel aramada her süreç tek çekirdek kullansın
        dev = MLP_DEVICE
        t = lambda a: torch.as_tensor(a, device=dev)
        Xtr, Xva, ytr, yva = t(Xtr), t(Xva), t(ytr), t(yva)

        self.model_ = self._net(X.shape[1]).to(dev)
        pos_weight = torch.tensor((ytr == 0).sum().item() / max((ytr == 1).sum().item(), 1), device=dev)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best, best_state, wait = np.inf, None, 0
        self.history_ = {"train_loss": [], "val_loss": []}
        for epoch in range(self.max_epochs):
            # Veri çok küçük, tüm eğitim katını tek seferde (full batch) veriyoruz
            self.model_.train()
            opt.zero_grad()
            loss = loss_fn(self.model_(Xtr).squeeze(1), ytr)
            loss.backward()
            opt.step()
            self.model_.eval()
            with torch.no_grad():
                vloss = loss_fn(self.model_(Xva).squeeze(1), yva).item()
            self.history_["train_loss"].append(loss.item())
            self.history_["val_loss"].append(vloss)
            if vloss < best - 1e-4:
                best, wait = vloss, 0
                best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.model_.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmin(self.history_["val_loss"])) + 1
        return self

    def predict_proba(self, X):
        self.model_.eval()
        with torch.no_grad():
            dev = next(self.model_.parameters()).device
            z = self.model_(torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)).squeeze(1)
            p = torch.sigmoid(z).cpu().numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def get_bonus_models(seed=SEED):
    """Ana deneylerdeki get_models ile aynı biçim: {ad: (sınıflandırıcı, arama uzayı)}."""
    from tabpfn import TabPFNClassifier

    return {
        "MLP": (
            MLPClassifierTorch(random_state=seed),
            {
                "select__k": [10, 50, 200],
                "clf__hidden": [32, 128],
                "clf__dropout": [0.2, 0.5],
                "clf__weight_decay": [1e-4, 1e-2],
            },
        ),
        "TabPFN": (
            # TabPFN önceden eğitilmiş bir transformer: veri setimizle "eğitilmiyor", eğitim hastalarını
            # bağlam (context) olarak alıp test hastalarını tek ileri geçişte tahmin ediyor.
            # En fazla ~500 öznitelik kabul ettiği için önce Welch ile k gen seçiyoruz (k ≤ 200).
            TabPFNClassifier(device=DEVICE, random_state=seed),
            {"select__k": [10, 50, 200]},
        ),
    }


def bonus_models_fn(name):
    """Tek bir bonus modeli seçip get_models biçiminde döndüren fonksiyon (deney fonksiyonlarına vermek için).
    Modelleri ayrı ayrı çalıştırıyoruz çünkü paralellik farklı: MLP CPU'da 12 süreç, TabPFN GPU'da tek süreç."""
    def fn(seed=SEED):
        return {name: get_bonus_models(seed)[name]}
    return fn


BONUS_JOBS = {"MLP": -1, "TabPFN": 1}


def mlp_loss_curves(X, y, params, seeds, dataset="golub"):
    """Kayıp eğrileri (yönerge: train ve validation loss grafikleri). En sık seçilen ayarla, her seed'in
    5 dış eğitim katında MLP'yi eğitip her epoch'taki eğitim ve (iç) doğrulama kaybını topluyoruz."""
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold

    from src.pipeline import build_pipeline
    rows = []
    for seed in seeds:
        for f, (tr, _) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
            pipe = build_pipeline(MLPClassifierTorch(random_state=seed), dataset=dataset).set_params(**params)
            pipe.fit(X[tr], y[tr])
            h = pipe["clf"].history_
            rows += [{"seed": seed, "fold": f, "epoch": e + 1, "train_loss": a, "val_loss": b,
                      "best_epoch": pipe["clf"].best_epoch_}
                     for e, (a, b) in enumerate(zip(h["train_loss"], h["val_loss"]))]
    return pd.DataFrame(rows)
