"""Bütün şekillerin ortak ayarları ve kaydetme fonksiyonu burada.
Her şekli aynı yazı boyutuyla, aynı biçimde kaydetmek için bunu tek yere topladık."""
import matplotlib

matplotlib.use("Agg")  # Ekrana pencere açmadan doğrudan dosyaya çiziyoruz
import matplotlib.pyplot as plt

from src.config import FIGURES

# IEEE sütunu dar olduğu için yazıları küçük tutuyoruz; yine de basılı halde okunabilir kalıyor
plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,  # PDF'te yazılar metin olarak kalsın, LaTeX'te düzgün görünsün
})


def save_fig(fig, name: str):
    """Şekli hem PDF (vektörel, rapor için) hem de 300 dpi PNG (video ve önizleme için) olarak kaydediyoruz."""
    FIGURES.mkdir(exist_ok=True)
    # PDF'in içine oluşturma tarihi yazılmasın: yoksa içerik aynı olsa bile her çalıştırmada dosya
    # "değişmiş" görünüyor ve git geçmişi gereksiz yere kirleniyor
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{name}.pdf"


# ---- İngilizce rapor için EDA şekillerinin _en sürümleri ----
# EDA şekilleri on ayrı dosyada çiziliyor. Her birine dil parametresi eklemek yerine, Türkçe şekli
# kaydettikten sonra şekildeki bütün yazıları bu sözlükle çevirip bir kez daha kaydediyoruz.
# Sözlükte olmayan ve içinde Türkçe harf kalan bir yazı varsa hata veriyoruz; böylece yarı Türkçe
# bir İngilizce şekil sessizce rapora giremiyor.
EN = {
    # ortak
    "Eğitim": "Train", "Yoğunluk": "Density", "Hasta numarası": "Patient number",
    "log$_2$(kırpılmış değer)": "log$_2$(clipped value)", "Sınıf": "Class",
    # fig02
    "Eğitim\nALL": "Train\nALL", "Eğitim\nAML": "Train\nAML", "Test\nALL": "Test\nALL", "Test\nAML": "Test\nAML",
    "Set ve sınıfa göre P/M/A çağrı dağılımı": "P/M/A call distribution by set and class",
    "Çağrı oranı (%)": "Call rate (%)",
    # fig03
    "(a) Ham": "(a) Raw", "(b) Kırpma + log$_2$": "(b) Clipping + log$_2$", "Değer sayısı (log)": "Count (log)",
    "Ham ifade değeri": "Raw expression value",
    # fig04
    "Açıklanan varyans (%)": "Explained variance (%)", "Kümülatif": "Cumulative",
    "PCA açıklanan varyans": "PCA explained variance", "Tek bileşen": "Single component",
    "Temel bileşen": "Principal component", "(a) Sınıfa göre": "(a) By class", "(b) Sete göre": "(b) By set",
    "Boyut 1": "Dimension 1", "Boyut 2": "Dimension 2",
    # fig05
    "ALL'de yüksek": "Higher in ALL", "AML'de yüksek": "Higher in AML",
    "Volcano grafiği (eğitim seti, Welch t-testi)": "Volcano plot (training set, Welch t-test)",
    "log$_2$ kat değişimi (AML − ALL)": "log$_2$ fold change (AML − ALL)",
    "En anlamlı 50 gen (eğitim seti)": "Top 50 genes (training set)",
    # fig06
    "(a) Yalnız ALL hastaları": "(a) ALL patients only", "(b) Hasta ortalamaları": "(b) Patient means",
    "Eği.\nALL": "Train\nALL", "Eği.\nAML": "Train\nAML", "Tes.\nALL": "Test\nALL", "Tes.\nAML": "Test\nAML",
    "Hasta ortalaması (log$_2$)": "Patient mean (log$_2$)", "log$_2$ ifade": "log$_2$ expression",
    "Fark yoksa beklenen": "Expected under no difference", "Gen bazında eğitim–test farkı": "Gene-wise train–test difference",
    "Gen sayısı": "Number of genes", "Ham log$_2$": "Raw log$_2$",
    "Hasta medyanına göre ortalanmış": "Centred on patient median",
    "KS testi p-değeri (eğitim vs. test, yalnız ALL)": "KS test p-value (train vs. test, ALL only)",
    # fig07
    "Hasta sayısı": "Number of patients", "MILE ALL ve AML alt sınıfları": "MILE ALL and AML subclasses",
    "(a) Değer dağılımı": "(a) Value distribution", "(b) Hasta bazında": "(b) Per patient",
    "MILE ifade değeri": "MILE expression value", "Rastgele 60 hasta": "60 random patients",
    "İfade değeri": "Expression value",
    # fig08
    "Golub gen ortalaması (log$_2$)": "Golub gene mean (log$_2$)", "MILE değeri (0–1)": "MILE value (0–1)",
    "MILE gen ortalaması": "MILE gene mean", "(a) Ham birleştirme": "(a) Raw merge",
    "(b) Veri seti içi z-skor": "(b) Within-dataset z-score", "Golub hastası": "Golub patient",
    "MILE hastası": "MILE patient",
    "Golub eğitim t istatistiği (AML − ALL)": "Golub training t statistic (AML − ALL)",
    "Golub'da ALL'de anlamlı yüksek": "Significantly higher in ALL (Golub)",
    "Golub'da AML'de anlamlı yüksek": "Significantly higher in AML (Golub)",
    "Golub'da anlamlı değil": "Not significant in Golub", "MILE t istatistiği (AML − ALL)": "MILE t statistic (AML − ALL)",
    "(b) Hasta başına eksik": "(b) Missing per patient", "(d) Fark yönü (ortak genler)": "(d) Direction of difference (common genes)",
    "Eksik oranı": "Missing fraction", "Golub eğitim t": "Golub training t",
    "log oranı (hasta / referans)": "log ratio (patient / reference)",
}
# Sayı içeren yazılar sözlükle değil kalıpla çevriliyor (değer koddan geldiği için sabit yazamıyoruz)
EN_PATTERNS = [
    (r"\(%(\d+)[.,](\d+)\)", r"(\1.\2%)"),  # "PC1 (%9,4)" -> "PC1 (9.4%)"
    (r"^\(c\) Gen ortalamaları \(Spearman", "(c) Gene means (Spearman"),
    (r"^Ayırt edici genlerin yön tutarlılığı", "Direction consistency of discriminative genes"),
    (r"(\d),(\d)", r"\1.\2"),  # ondalık virgül -> nokta
]
TR_CHARS = set("çğıöşüÇĞİÖŞÜ")


def to_en(text: str) -> str:
    """Tek bir şekil yazısını İngilizceye çeviriyoruz: önce birebir sözlük, sonra sayılı kalıplar."""
    import re
    if text in EN:
        return EN[text]
    for pat, rep in EN_PATTERNS:
        text = re.sub(pat, rep, text)
    return text


def save_fig_tr_en(fig, name: str):
    """Türkçe şekli kaydedip ardından yazıları çevirerek {name}_en sürümünü de kaydediyoruz.
    Döndürdüğümüz yol Türkçe şeklin yolu; eda_sonuclari.md'deki kaynak sütunları değişmesin diye."""
    import matplotlib.text
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    import matplotlib.ticker
    # Eksen etiketleri (ör. "Eğitim\nALL") çizim anında formatter'dan yeniden üretiliyor; Text nesnesini
    # değiştirmek yetmiyor, formatter'ın listesini de çevirmemiz gerekiyor
    # Kategorik eksenlerde (ör. ax.bar(["Eğitim\nALL", ...])) etiketler veri değerinin kendisi; onları
    # çizilmiş haliyle okuyup aynı konumlara sabit ve çevrilmiş etiket olarak geri yazıyoruz
    fig.canvas.draw()
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            f = axis.get_major_formatter()
            if isinstance(f, matplotlib.ticker.FixedFormatter):
                f.seq = [to_en(s) if isinstance(s, str) else s for s in f.seq]  # boş etiketler str olmayabiliyor
            elif any(TR_CHARS & set(lbl.get_text()) for lbl in axis.get_ticklabels()):
                locs = axis.get_ticklocs()
                labels = [to_en(lbl.get_text()) for lbl in axis.get_ticklabels()]
                axis.set_major_locator(matplotlib.ticker.FixedLocator(locs))
                axis.set_major_formatter(matplotlib.ticker.FixedFormatter(labels))
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text():
            t.set_text(to_en(t.get_text()))
    # Kontrolü şekli yeniden çizdikten sonra yapıyoruz ki çizimde yeniden üretilen yazılar da kapsansın
    fig.canvas.draw()
    left = sorted({t.get_text() for t in fig.findobj(matplotlib.text.Text) if TR_CHARS & set(t.get_text())})
    if left:
        raise ValueError(f"{name}: İngilizceye çevrilmemiş yazı kaldı: {left}")
    fig.savefig(FIGURES / f"{name}_en.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}_en.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{name}.pdf"
