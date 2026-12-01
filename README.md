# HDD Audio Analysis
## HDD Mekanik Arıza Tespit Sistemi

Bu proje, HDD (Hard Disk Drive) cihazlarından alınan ses kayıtlarını analiz ederek olası mekanik arıza türlerini sınıflandırmak amacıyla geliştirilmiştir. Sistem, ses sinyallerini işleyerek farklı arıza türlerini makine öğrenmesi ve derin öğrenme yöntemleriyle tespit etmeyi hedeflemektedir.

## Projenin Amacı

Projenin temel amacı, HDD cihazlarından gelen sesleri analiz ederek mekanik sorunların erken aşamada tespit edilmesine yardımcı olmaktır. Ses sinyallerinden elde edilen özellikler kullanılarak arıza sınıflandırması yapılmaktadır.

## Veri Seti

Projede kullanılan veri seti toplam **81 orijinal ses kaydından** oluşmaktadır. Veri artırma işlemleriyle bu sayı **243 ses kaydına** çıkarılmış ve toplam **324 Mel spektrogram** elde edilmiştir.

Sınıflandırma işlemi dört farklı sınıf üzerinden gerçekleştirilmektedir:

- `head`
- `head/surface`
- `motor`
- `surface`

## Uygulanan Yöntemler

### 1. Ses Ön İşleme
- Sessiz bölümlerin temizlenmesi
- Gürültü azaltma (Denoising)
- RMS Energy analizi
- Zero Crossing Rate (ZCR) analizi
- MFCC özellik çıkarımı

### 2. Veri Artırma
Modelin farklı ses örnekleri üzerinde daha iyi öğrenebilmesi için veri artırma yöntemleri uygulanmıştır.

### 3. Görselleştirme
Ses kayıtlarından Mel spektrogramlar oluşturularak ses sinyallerinin görsel temsilleri elde edilmiştir.

### 4. Makine Öğrenmesi Modelleri
Aşağıdaki algoritmalar kullanılarak model karşılaştırmaları yapılmıştır:

- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

### 5. Derin Öğrenme Modelleri
- Lightweight CNN
- CBAM Attention CNN

### 6. Model Dönüştürme
Eğitilen modelin daha hafif ve farklı ortamlarda kullanılabilir olması amacıyla TensorFlow Lite (TFLite) dönüşümü gerçekleştirilmiştir.

## Kullanılan Teknolojiler

- Python 3.11
- NumPy
- Pandas
- Librosa
- Scikit-learn
- TensorFlow / Keras
- TensorFlow Lite
- Matplotlib
- Streamlit
- FFmpeg

## Proje Dosya Yapısı

| Dosya | Açıklama |
|---|---|
| `gorev6_2_model_comparison.py` | Makine öğrenmesi modellerinin karşılaştırılması |
| `gorev_7_1_create_melspectrogram.py` | Mel spektrogram oluşturma |
| `gorev_7_1_lightweight_cnn.py` | Lightweight CNN modeli |
| `gorev_7_2_cbam_attention.py` | CBAM Attention CNN modeli |
| `gorev_8_1_tflite_conversion.py` | TensorFlow Lite model dönüşümü |
| `HDD Backup Clean/8_2_app.py` | Streamlit arayüzü |

## Uygulamayı Çalıştırma

Gerekli Python paketleri yüklendikten ve FFmpeg kurulduktan sonra proje aşağıdaki komutla çalıştırılabilir:

```bash
py -3.11 -m streamlit run "HDD Backup Clean\8_2_app.py"
```

## Proje Arayüzü

Geliştirilen Streamlit arayüzü üzerinden ses dosyası yüklenerek analiz işlemi gerçekleştirilebilir. Sistem, yüklenen ses kaydını işleyerek tahmin edilen arıza sınıfını kullanıcıya gösterir.

## Önemli Not

Bu proje eğitim ve araştırma amacıyla geliştirilmiş bir prototiptir. Veri setinin sınırlı olması nedeniyle sonuçlar kesin bir teknik arıza teşhisi olarak değerlendirilmemelidir.

## Geliştirici

TİMAR ELABD ELHASAN 

GitHub: [HDD Audio Analysis](https://github.com/timaralabd/HDD-Audio-Analysis)
