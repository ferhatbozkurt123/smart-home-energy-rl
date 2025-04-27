# Smart Home Energy Management with RL

Bu proje, derin pekiştirmeli öğrenme (Deep Reinforcement Learning) kullanarak akıllı ev enerji yönetimini simüle eder ve optimize eder.

## Özellikler

- Gerçekçi enerji tüketim simülasyonu
- Hava durumu etkilerinin modellenmesi
- Kullanıcı davranışlarının simülasyonu
- Zaman bazlı fiyatlandırma (Time-of-Use pricing)
- Tepe yük yönetimi
- Konfor ve verimlilik dengesi
- DDPG (Deep Deterministic Policy Gradient) tabanlı öğrenme
- Detaylı veri toplama ve analiz
- Farklı senaryolar için test ortamı

## Kurulum

1. Gerekli paketleri yükleyin:
```bash
pip install -r requirements.txt
```

2. Projeyi klonlayın:
```bash
git clone https://github.com/ferhatbozkurt123/smart-home-energy-rl.git
cd smart_home_energy_rl
```

## Kullanım

### Eğitim

Modeli eğitmek için:
```bash
python train.py
```

Eğitim sırasında:
- Model performansı her 10 epizotta bir değerlendirilir
- En iyi model `models/best_model.pt` olarak kaydedilir
- Eğitim verileri `data/training_data_episode_X.xlsx` dosyalarına kaydedilir
- Eğitim grafikleri ve loglar `logs/` dizininde saklanır

### Test ve Değerlendirme

Eğitilmiş modeli test etmek için:
```bash
python test.py
```

Test sonuçları:
- Simülasyon sonuçları `logs/simulation_results.png` olarak kaydedilir
- Detaylı test verileri `data/simulation_results.xlsx` dosyasına kaydedilir
- Test senaryolarının sonuçları `logs/` dizininde loglanır

## Proje Yapısı

```
smart_home_energy_rl/
├── agents/
│   └── ddpg_agent.py      # DDPG ajanı implementasyonu
├── config/
│   └── config.py          # Yapılandırma parametreleri
├── data/
│   ├── data_manager.py    # Veri yönetimi
│   ├── training_data_*.xlsx  # Eğitim verileri
│   └── simulation_results.xlsx  # Test sonuçları
├── env/
│   └── energy_env.py      # Enerji yönetimi ortamı
├── logs/
│   ├── *.txt             # Eğitim ve test logları
│   └── *.png             # Performans grafikleri
├── models/
│   └── best_model.pt     # En iyi model
├── utils/
│   └── utils.py          # Yardımcı fonksiyonlar
├── train.py              # Eğitim scripti
├── test.py               # Test scripti
├── requirements.txt      # Bağımlılıklar
└── README.md             # Bu dosya
```

## Yapılandırma

`config/config.py` dosyasında aşağıdaki parametreleri ayarlayabilirsiniz:

- Ortam parametreleri (sıcaklık aralıkları, zaman dilimleri)
- Cihaz konfigürasyonları (güç tüketimi, çalışma modları)
- Zaman bazlı fiyatlandırma (peak/off-peak saatler)
- Hava durumu parametreleri
- RL ajan parametreleri (öğrenme oranı, batch size, vb.)
- Ödül fonksiyonu ağırlıkları (konfor vs. verimlilik)

## Sonuçlar

Eğitim ve test sonuçları aşağıdaki metriklerle değerlendirilir:

- Toplam enerji tüketimi (kWh)
- Enerji maliyeti (TL)
- Kullanıcı konforu (0-100)
- Enerji verimliliği (%)
- Tepe yük değerleri (kW)

Tüm sonuçlar:
- Excel formatında detaylı veri olarak
- PNG formatında grafikler halinde
- TXT formatında loglar olarak kaydedilir

## Katkıda Bulunma

1. Bu depoyu fork edin
2. Yeni bir branch oluşturun (`git checkout -b feature/amazing-feature`)
3. Değişikliklerinizi commit edin (`git commit -m 'Add some amazing feature'`)
4. Branch'inizi push edin (`git push origin feature/amazing-feature`)
5. Bir Pull Request oluşturun

## Lisans

Bu proje MIT lisansı altında lisanslanmıştır. Detaylar için `LICENSE` dosyasına bakın.

## İletişim

Ferhat Bozkurt - ferhatbozkurt@email.com

Proje Linki: [https://github.com/ferhatbozkurt123/smart-home-energy-rl](https://github.com/ferhatbozkurt123/smart-home-energy-rl) 