import numpy as np
import tensorflow as tf
import os

# Veri setini okumak için kullanılan yardımcı fonksiyon
from utils.elpv_reader import load_dataset

# Eğitim / doğrulama ayrımı için
from sklearn.model_selection import train_test_split

# TensorFlow veri yapısı
from tensorflow.data import Dataset

# Görüntü işleme katmanları
from tensorflow.keras import layers


# Proje ana dizini
HOME_DIR = os.path.dirname(os.path.dirname(__file__))

# Etiketlerin bulunduğu CSV dosyasının yolu
CONF_PATH = os.path.join(HOME_DIR, "labels.csv")


class DataLoader:
    """
    Bu sınıf:
    - Veri setini yükler
    - Ön işleme adımlarını uygular
    - Eğitim ve doğrulama setlerini oluşturur
    - TensorFlow Dataset formatına dönüştürür
    """

    def __init__(self,
                 path=CONF_PATH,
                 image_size=224,
                 shuffle=True,
                 augment=True,
                 batch_size=32,
                 val_size=0.2,
                 random_state=42,
                 include_cell_type=False) -> None:

        # Model yalnızca 192 veya 224 boyutunu destekler
        if image_size != 224 and image_size != 192:
            raise Exception("Image size can only be 224 or 192")

        # Hücre tipi (mono / poly) ek özellik olarak kullanılsın mı?
        self.include_cell_type = include_cell_type

        # Veri artırma (augmentation) kullanılsın mı?
        self.augment = augment

        # Batch boyutu
        self.batch_size = batch_size

        # Doğrulama seti oranı
        self.val_size = val_size

        # Rastgelelik kontrolü
        self.random_state = random_state

        # Shuffle yapılsın mı?
        self.shuffle = shuffle

        # Etiket dosyası yolu
        self.path = path

        # Giriş görüntü boyutu
        self.image_size = image_size

    def load_dataset(self):
        """
        Veri setini yükler ve eğitim / doğrulama
        TensorFlow Dataset’lerini oluşturur
        """

        # Veri setini oku
        images, defect_probas, cell_types = load_dataset(fname=self.path)

        # Ön işleme adımları
        self.X1, self.X2, self.Y = self._preprocess_data(
            images=images,
            defect_proba=defect_probas,
            cell_type=cell_types
        )

        # Görüntü verisi için stratified split
        X1_train, X1_val, Y_train, Y_val = train_test_split(
            self.X1,
            self.Y,
            test_size=self.val_size,
            random_state=self.random_state,
            stratify=self.Y
        )

        # Hücre tipi verisi için stratified split
        X2_train, X2_val, Y_train, Y_val = train_test_split(
            self.X2,
            self.Y,
            test_size=self.val_size,
            random_state=self.random_state,
            stratify=self.Y
        )

        # Eğer hücre tipi özellik olarak kullanılmıyorsa
        if not self.include_cell_type:

            # TensorFlow Dataset oluştur
            train_dataset, val_dataset = self._create_tf_dataset(
                x_train=X1_train,
                x_val=X1_val,
                y_train=Y_train,
                y_val=Y_val
            )

            # Batch, resize, rescale, augmentation
            train_batches = self.batch_data(
                train_dataset,
                augment=self.augment,
                shuffle=self.shuffle,
                batch_size=self.batch_size,
                image_size=self.image_size
            )

            val_batches = self.batch_data(
                val_dataset,
                augment=False,
                shuffle=self.shuffle,
                batch_size=self.batch_size,
                image_size=self.image_size
            )

            return train_batches, val_batches

        # Hücre tipi de ek özellik olarak kullanılıyorsa
        else:
            train1_dataset, val1_dataset, train2_dataset, val2_dataset = self._create_tf_dataset(
                x1_train=X1_train,
                x1_val=X1_val,
                x2_train=X2_train,
                x2_val=X2_val,
                y_train=Y_train,
                y_val=Y_val
            )

            # Görüntü verisi için batch
            train1_batches = self.batch_data(
                train1_dataset,
                augment=self.augment,
                shuffle=self.shuffle,
                batch_size=self.batch_size,
                image_size=self.image_size
            )

            val1_batches = self.batch_data(
                val1_dataset,
                augment=False,
                shuffle=self.shuffle,
                batch_size=self.batch_size,
                image_size=self.image_size
            )

            # Hücre tipi sayısal veri olduğu için augmentation yapılmaz
            train2_batches = self.batch_data(
                train2_dataset,
                augment=False,
                shuffle=self.shuffle,
                batch_size=self.batch_size,
                image_size=self.image_size
            )

            val2_batches = self.batch_data(
                val2_dataset,
                augment=False,
                shuffle=self.shuffle,
                batch_size=self.batch_size,
                image_size=self.image_size
            )

            return train1_batches, val1_batches, train2_batches, val2_batches

    def batch_data(self,
                   ds,
                   augment=True,
                   shuffle=True,
                   batch_size=32,
                   image_size=224,
                   buffer_size=1000):
        """
        TensorFlow Dataset üzerinde:
        - Batch alma
        - Resize & rescale
        - Augmentation
        - Prefetch işlemlerini uygular
        """

        AUTOTUNE = tf.data.AUTOTUNE
        IMG_SIZE = image_size

        # Görüntü boyutlandırma ve normalize etme
        resize_and_rescale = tf.keras.Sequential([
            layers.Resizing(IMG_SIZE, IMG_SIZE),
            layers.Rescaling(1. / 255)
        ])

        # Veri artırma (sadece eğitim seti için)
        data_augmentation = tf.keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.2),
        ])

        # Batch işlemi
        ds = ds.batch(batch_size)

        # Resize ve normalize
        ds = ds.map(
            lambda x, y: (resize_and_rescale(x), y),
            num_parallel_calls=AUTOTUNE
        )

        # Shuffle
        if shuffle:
            ds = ds.shuffle(buffer_size)

        # Augmentation (sadece eğitim için)
        if augment:
            ds = ds.map(
                lambda x, y: (data_augmentation(x, training=True), y),
                num_parallel_calls=AUTOTUNE
            )

        # Cache ve prefetch performans için
        ds = ds.cache()
        return ds.prefetch(buffer_size=AUTOTUNE)

    def _preprocess_data(self, images, defect_proba, cell_type):
        """
        Ham veriyi modele uygun hâle getirir
        """

        # Olasılıkları sınıfa çevir
        Y = defect_proba.copy()
        Y[Y >= 0.5] = 1.  # Arızalı
        Y[Y < 0.5] = 0.   # Sağlam

        # Gri tonlamalı görüntüyü RGB'ye çevir
        X1 = self._grayscale_to_rgb(images)

        # Hücre tipi ek özellik olarak kullanılacaksa sayısallaştır
        X2 = cell_type.copy()
        if self.include_cell_type:
            X2[X2 == "mono"] = 0
            X2[X2 == "poly"] = 1

        return X1, X2, Y

    def _grayscale_to_rgb(self, images):
        """
        Gri tonlamalı görüntüyü
        3 kanallı RGB formata dönüştürür
        """

        # (batch, x, y) -> (batch, x, y, 3)
        rgb_imgs = np.repeat(images[..., np.newaxis], 3, -1)
        return rgb_imgs

    def _create_tf_dataset(self, **kwargs):
        """
        TensorFlow Dataset nesnelerini oluşturur
        """

        try:
            # İki özellikli model (görüntü + hücre tipi)
            if "x1_train" in kwargs.keys():

                X1_train = kwargs["x1_train"]
                X2_train = kwargs["x2_train"]
                X1_val = kwargs["x1_val"]
                X2_val = kwargs["x2_val"]
                Y_train = kwargs["y_train"]
                Y_val = kwargs["y_val"]

                train1_dataset = Dataset.from_tensor_slices((X1_train, Y_train))
                val1_dataset = Dataset.from_tensor_slices((X1_val, Y_val))
                train2_dataset = Dataset.from_tensor_slices((X2_train, Y_train))
                val2_dataset = Dataset.from_tensor_slices((X2_val, Y_val))

                return train1_dataset, val1_dataset, train2_dataset, val2_dataset

            # Tek özellikli model (sadece görüntü)
            elif "x_train" in kwargs.keys():

                X_train = kwargs["x_train"]
                X_val = kwargs["x_val"]
                Y_train = kwargs["y_train"]
                Y_val = kwargs["y_val"]

                train_dataset = Dataset.from_tensor_slices((X_train, Y_train))
                val_dataset = Dataset.from_tensor_slices((X_val, Y_val))

                return train_dataset, val_dataset

            else:
                raise KeyError

        except KeyError:
            raise KeyError(
                "İzin verilen anahtarlar: "
                "(x_train, y_train, x_val, y_val) veya "
                "(x1_train, x2_train, y_train, x1_val, x2_val, y_val)"
            )
