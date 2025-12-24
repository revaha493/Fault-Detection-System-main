from tensorflow import layers
import tensorflow as tf

def create_transfer_learning_model(base_model, 
                                   fine_tune=False,
                                   fine_tune_at=None,
                                   input_shape=(224,224,3)):
    """
    Bu fonksiyon, transfer learning yaklaşımı kullanarak
    önceden eğitilmiş bir derin öğrenme modeli üzerine
    ikincil bir sınıflandırma katmanı eklemektedir.
    
    Parametreler:
    - base_model     : ImageNet gibi büyük bir veri kümesi üzerinde
                       önceden eğitilmiş temel model
    - fine_tune      : Modelin üst katmanlarının yeniden eğitilip
                       eğitilmeyeceğini belirler
    - fine_tune_at   : Fine-tuning işleminin başlayacağı katman indeksi
    - input_shape   : Model giriş boyutu (varsayılan: 224x224x3)
    """

    # Başlangıçta temel (base) modelin tüm ağırlıkları dondurulur
    # Böylece önceden öğrenilmiş özellikler korunur
    base_model.Trainable = False
    
    # Eğer fine-tuning yapılacaksa
    if fine_tune :
        # Fine-tuning başlangıç katmanı belirtilmemişse hata fırlatılır
        if not fine_tune_at:
            raise Exception("You should specify from which"+
                            " layer the model will be fine tuned"
                            )
        else:
            # Temel model eğitilebilir hale getirilir
            base_model.Trainable = True
            
            # Alt katmanlar dondurulur,
            # sadece üst katmanlar yeniden eğitilir
            # Bu sayede model, yeni veri setine daha iyi uyum sağlar
            for layer in base_model.layers[:fine_tune_at]:
                layer.Trainable = False
                

    # Model giriş katmanı tanımlanır
    inputs = tf.keras.Input(shape=input_shape)

    # Giriş verisi temel modele verilir
    # training=False ile batch normalization gibi katmanlar sabit tutulur
    x = base_model(inputs, training=False)

    # Özellik haritaları tek boyutlu vektöre indirgenir
    x = layers.GlobalAveragePooling2D()(x)

    # Aşırı öğrenmeyi (overfitting) önlemek için dropout uygulanır
    x = tf.keras.layers.Dropout(0.2)(x)

    # Çıkış katmanı
    # Tek nöronlu yapı binary sınıflandırma için uygundur
    outputs = layers.Dense(1)(x)
    
    # Girdi ve çıktı katmanları birleştirilerek model oluşturulur
    model = tf.keras.Model(inputs, outputs)
    
    # Oluşturulan model geri döndürülür
    return model
