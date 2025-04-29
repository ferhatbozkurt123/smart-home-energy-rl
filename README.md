# Akıllı Ev Enerji Yönetimi - Pekiştirmeli Öğrenme

Bu proje, akıllı ev sistemlerinde enerji tüketimini optimize etmek için Derin Pekiştirmeli Öğrenme (Deep Reinforcement Learning) kullanmaktadır. DDPG (Deep Deterministic Policy Gradient) algoritması kullanılarak, ev aletlerinin enerji tüketimini optimize ederken kullanıcı konforunu da göz önünde bulunduran bir sistem geliştirilmiştir.

## Özellikler

- DDPG tabanlı akıllı enerji yönetimi
- Gerçek zamanlı cihaz kontrolü ve optimizasyonu
- Web tabanlı dashboard ile görselleştirme
- Enerji tüketimi, maliyet ve konfor analizi
- Cihaz çalışma saatlerinin optimizasyonu

## Sistem Gereksinimleri

- Python 3.8+
- PyTorch
- Flask
- NumPy
- Pandas
- Chart.js

## Kurulum

1. Repository'yi klonlayın:
```bash
git clone https://github.com/yourusername/smart_home_energy_rl.git
cd smart_home_energy_rl
```

2. Gerekli Python paketlerini yükleyin:
```bash
pip install -r requirements.txt
```

## Sistemin Çalıştırılması

### run.sh ile Çalıştırma

`run.sh` scripti, sistemin tüm bileşenlerini sırasıyla başlatır ve yönetir:

1. Scripti çalıştırılabilir yapın:
```bash
chmod +x run.sh
```

2. Scripti çalıştırın:
```bash
./run.sh
```

Script çalıştığında şu aşamalar gerçekleşir:

1. **Model Yedekleme**: Mevcut en iyi model varsa yedeklenir
2. **Eğitim Modu Seçimi**: 
   - `train`: Yeni model eğitimi
   - `tune`: Mevcut modelin ince ayarı
3. **Eğitim Süreci**: 
   - 1000 episode boyunca eğitim
   - Her 10 episode'da bir değerlendirme
   - En iyi modelin otomatik kaydedilmesi
4. **Test ve Analiz**:
   - Model performans testi
   - Sonuçların JSON formatında kaydedilmesi
5. **Web Arayüzü**:
   - Flask sunucusunun başlatılması
   - Dashboard'un erişime açılması

### Web Arayüzüne Erişim

Eğitim tamamlandıktan sonra web arayüzüne erişmek için:
```bash
cd deploy
python app.py
```
Tarayıcınızda `http://localhost:5005` adresine gidin.

## Proje Yapısı

```
smart_home_energy_rl/
├── agents/
│   └── ddpg_agent.py     # DDPG ajan implementasyonu
├── config/
│   └── config.py         # Sistem konfigürasyonu
├── data/
│   ├── training_data.csv # Eğitim verileri
│   └── test_results.json # Test sonuçları
├── deploy/
│   ├── app.py           # Flask web uygulaması
│   ├── generate_results.py # Sonuç analizi
│   └── templates/       # Web arayüzü şablonları
├── models/              # Eğitilmiş modeller
├── utils/              # Yardımcı fonksiyonlar
├── requirements.txt    # Bağımlılıklar
└── run.sh             # Çalıştırma scripti
```

## Özellikler Detayı

### DDPG Ajanı
- Sürekli aksiyon uzayında öğrenme
- Actor-Critic mimarisi
- Experience replay buffer
- Soft target network güncellemeleri

### Web Arayüzü
- Gerçek zamanlı metrikler
- Cihaz çalışma saatleri görselleştirmesi
- En iyi cihaz kombinasyonları tablosu
- Eğitim ve test sonuçları grafikleri
- Enerji tüketim analizi

### Analiz Araçları
- Enerji tüketim örüntüleri
- Maliyet-verimlilik analizi
- Konfor-verimlilik değiş tokuşu
- Cihaz kullanım optimizasyonu

## Konfigürasyon

`config/config.py` dosyasında aşağıdaki parametreleri özelleştirebilirsiniz:
- Cihaz özellikleri ve güç tüketimleri
- Eğitim parametreleri
- Ödül fonksiyonu ağırlıkları
- Konfor parametreleri

## Model Eğitimi

Model eğitimi şu aşamalardan oluşur:
1. Ortam başlatma
2. DDPG ajanının oluşturulması
3. Eğitim döngüsü (1000 episode)
4. Model değerlendirme
5. En iyi modelin kaydedilmesi

## Sonuçların Analizi

`deploy/generate_results.py` ile:
- Test sonuçları analizi
- Cihaz çalışma saatleri optimizasyonu
- Enerji tüketim analizi
- Maliyet-verimlilik değerlendirmesi

## Hata Ayıklama

Eğer sistemde bir sorunla karşılaşırsanız:

1. Log dosyalarını kontrol edin:
```bash
tail -f logs/training.log
tail -f logs/testing.log
```

2. Web sunucusu loglarını kontrol edin:
```bash
tail -f deploy/app.log
```

3. Model yedeklerini kontrol edin:
```bash
ls -l models/backup/
```

## Lisans

MIT

## İletişim

Projeyle ilgili sorularınız için issue açabilir veya doğrudan iletişime geçebilirsiniz. 