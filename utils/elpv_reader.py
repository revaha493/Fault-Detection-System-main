"""
Bu dosya, güneş paneli hücrelerine ait elektrolüminesans görüntülerini
ve bunlara karşılık gelen etiket bilgilerini yükleyen yardımcı fonksiyonları
içermektedir.

labels.csv dosyası üzerinden görüntü yolları, hücrelerin hatalı olma
olasılıkları ve hücre tipleri okunmakta; görüntüler diskten yüklenerek
derin öğrenme modeline uygun NumPy dizileri haline getirilmektedir.

Bu yapı, veri yükleme sürecini merkezi ve modüler hale getirerek
model eğitiminde tekrar kullanılabilirlik sağlamaktadır.
"""


from PIL import Image          # Görüntü dosyalarını açmak ve işlemek için
import numpy as np             # Sayısal işlemler ve diziler için
import os                      # Dosya ve dizin işlemleri için


def load_dataset(fname=None):
    """
    Bu fonksiyon:
    - labels.csv dosyasını okur
    - Güneş hücresi görüntülerini diskten yükler
    - Görselleri, hata olasılıklarını ve hücre tiplerini döndürür
    """

    # Eğer dosya yolu verilmezse,
    # utils klasörünün bir üst dizinindeki labels.csv dosyasını varsayar
    if fname is None:
        # utils klasörünün üst dizinine çık
        fname = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                             os.path.pardir))
        # labels.csv dosyasının yolunu oluştur
        fname = os.path.join(fname, 'labels.csv')

    # labels.csv dosyasını numpy ile oku
    # path        : görüntü dosyasının yolu
    # probability : hücrenin hatalı olma olasılığı (0-1 arası)
    # type        : hücre tipi (mono / poly)
    data = np.genfromtxt(
        fname,
        dtype=['|S19', '<f8', '|S4'],
        names=['path', 'probability', 'type']
    )

    # Görüntü dosya yollarını byte tipinden string'e çevir
    image_fnames = np.char.decode(data['path'])

    # Hata olasılıklarını al
    probs = data['probability']

    # Hücre tiplerini (mono/poly) string formatına çevir
    types = np.char.decode(data['type'])

    def load_cell_image(fname):
        """
        Tek bir güneş hücresi görüntüsünü açar
        ve numpy dizisine çevirir
        """
        with Image.open(fname) as image:
            return np.asarray(image)

    # labels.csv dosyasının bulunduğu dizini al
    dir = os.path.dirname(fname)

    # Tüm görüntüleri sırayla yükle
    # Her bir görüntü numpy array haline getirilir
    images = np.array([
        load_cell_image(os.path.join(dir, fn))
        for fn in image_fnames
    ])

    # Fonksiyon çıktısı:
    # images : (N, H, W) boyutunda gri seviye görüntüler
    # probs  : her görüntü için hata olasılığı
    # types  : hücre tipi bilgisi (mono / poly)
    return images, probs, types
