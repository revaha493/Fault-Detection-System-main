⚡ Fault Detection System
Güneş Paneli Hücrelerinde Yapay Zekâ Destekli Arıza Tespiti

Bu proje, güneş paneli hücrelerinin elektrolüminesans (EL) görüntüleri kullanılarak
arızalı (defective) ve sağlam (non-defective) olarak otomatik şekilde sınıflandırılmasını amaçlayan
Evrişimsel Sinir Ağı (CNN) tabanlı bir derin öğrenme uygulamasıdır.

Çalışma, literatürde yer alan açık kaynak bir sistem temel alınarak tarafımca kurulmuş, uygulanmış, analiz edilmiş ve raporlanmıştır.

Hazırlayan: Revaha Üçtepe
Proje Türü: Yapay Zekâ / Derin Öğrenme – Uygulamalı Ödev

📌 Projenin Amacı

Güneş enerjisi sistemlerinde panel hücrelerinde oluşan çatlaklar, bağlantı kopmaları ve üretim hataları,
enerji verimliliğini ciddi ölçüde düşürmektedir.

Bu projede amaç:

Manuel yapılan hücre kontrol süreçlerini otomatikleştirmek

Görüntü işleme ve yapay zekâ kullanarak arızaları hızlı tespit etmek

İnsan hatasını azaltmak

Endüstriyel ölçekte uygulanabilir bir çözüm sunmaktır

🎯 Proje Kapsamı

Güneş paneli hücre görüntülerinin analizi

CNN tabanlı ikili sınıflandırma (Binary Classification)

Transfer Learning yaklaşımı

Model kararlarının görselleştirilmesi (Explainable AI)

Akademik literatürle uyumlu uygulama

🧠 Kullanılan Yöntem ve Yaklaşım
Evrişimsel Sinir Ağları (CNN)

CNN mimarileri, görüntü işleme problemlerinde kenar, doku ve şekil gibi görsel özellikleri otomatik olarak öğrenebilen derin öğrenme modelleridir.

Bu projede CNN kullanılarak:

Güneş hücresi görüntülerinden otomatik özellik çıkarımı yapılmıştır

İnsan müdahalesi olmadan sınıflandırma gerçekleştirilmiştir

Transfer Learning (Aktarım Öğrenmesi)

Bu çalışmada, sıfırdan model eğitmek yerine:

ImageNet veri seti üzerinde önceden eğitilmiş EfficientNetv2B2 modeli kullanılmıştır

Model, güneş hücresi görüntülerine uyarlanarak yeniden eğitilmiştir

Bu yaklaşım sayesinde:

Daha az veri ile yüksek başarı elde edilmiştir

Eğitim süresi ve hesaplama maliyeti düşürülmüştür

⚙️ Kullanılan Model: EfficientNetv2B2

EfficientNet, Google tarafından geliştirilen ve yüksek doğruluk–düşük maliyet dengesine sahip bir CNN mimarisidir.

Bu projede kullanılan EfficientNetv2B2 modelinin avantajları:

Daha az parametre ile yüksek performans

Overfitting riskinin düşük olması

Endüstriyel uygulamalara uygunluk

📊 Veri Seti (Dataset)

Bu projede ELPV (Electroluminescence Photovoltaic) veri seti kullanılmıştır.

🔗 Veri seti kaynağı:
https://github.com/zae-bayern/elpv-dataset

Veri Seti Özellikleri:

Toplam görüntü sayısı: 2.624

Görüntü boyutu: 300 × 300 piksel

Görüntü türü: 8-bit gri tonlamalı (grayscale)

Sınıflar:

Sağlam hücreler (Non-Defective)

Arızalı hücreler (Defective)

Görüntüler: 44 farklı güneş modülünden elde edilmiştir

Farklı seviyelerde çatlak ve bozulmalar içermektedir

🏗️ Sistem Mimarisi

Sistemin genel çalışma akışı aşağıdaki gibidir:

Güneş hücresi görüntüsü sisteme alınır

Görüntü ön işleme adımlarından geçirilir

EfficientNet tabanlı CNN modele aktarılır

Model, görüntüyü sınıflandırır

Sonuç:

Defective

Non-Defective

Score-CAM ile modelin karar verdiği bölgeler görselleştirilir

🔍 Açıklanabilir Yapay Zekâ (Explainable AI)

Derin öğrenme modellerinin “kara kutu” olarak algılanmasını önlemek amacıyla
bu projede Score-CAM yöntemi kullanılmıştır.

Score-CAM sayesinde:

Modelin hangi görüntü bölgelerine odaklandığı görülür

Arıza tespitinin görsel gerekçesi sunulur

Model güvenilirliği artırılır

💻 Çalıştırma Ortamı

Google Colab kullanılmıştır

Python sürümü: Python 3.x

Gerekli Kütüphaneler
pip install tensorflow
pip install tf-keras-vis
pip install numpy pandas matplotlib

📁 Proje Dosya Yapısı
Fault-Detection-System/
│
├── fault_detection.ipynb   # Ana çalışma dosyası
├── images/                 # Veri seti görüntüleri
├── utils/                  # Veri yükleme yardımcı fonksiyonları
├── models/                 # Eğitilmiş model dosyaları
└── README.md               # Proje dokümantasyonu

📝 Çalışmanın Yeniden Üretilmesi

Bu projeyi yeniden çalıştırmak için:

Veri setini indirin:

git clone https://github.com/zae-bayern/elpv-dataset.git


Görüntüleri images/ klasörüne taşıyın

fault_detection.ipynb dosyasını Google Colab üzerinde çalıştırın

📈 Elde Edilen Sonuçlar

Model, güneş hücrelerindeki arızaları yüksek doğrulukla ayırt edebilmiştir

Görsel açıklamalar, model kararlarını desteklemiştir

Sistem, endüstriyel uygulamalara uyarlanabilir yapıdadır

🚀 Uygulama Alanları

Güneş enerji santralleri

Panel üretim tesisleri

Otomatik kalite kontrol sistemleri

Endüstriyel yapay zekâ çözümleri

🔮 Gelecek Çalışmalar

Çoklu arıza sınıflandırması

Gerçek zamanlı sistem entegrasyonu

Web veya mobil arayüz geliştirilmesi

Daha büyük veri setleri ile model iyileştirme

📚 Kaynakça

Bu çalışma, aşağıdaki akademik ve açık kaynak çalışmalardan yararlanılarak uygulanmıştır:

Cherifi Imane – OpenGenus Fault Detection System

ELPV Dataset

EfficientNet Architecture

Buerhop-Lutz et al., EU PVSEC 2018

Deitsch et al., Machine Vision and Applications, 2021

🧾 Hakkında

Bu proje, derin öğrenme ve görüntü işleme teknikleri kullanılarak
güneş paneli hücrelerinde arıza tespitini otomatikleştiren
akademik ve uygulamalı bir çalışmadır.
