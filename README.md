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
git clone https://github.com/yourusername/smart_home_energy_rl.git
cd smart_home_energy_rl
```

## Kullanım

### Eğitim

Modeli eğitmek için:
```bash
python train.py
```

### Değerlendirme

Eğitilmiş modeli değerlendirmek için:
```bash
python test.py
```

## Proje Yapısı

```
smart_home_energy_rl/
├── agents/
│   └── ddpg_agent.py      # DDPG ajanı implementasyonu
├── config/
│   └── config.py          # Yapılandırma parametreleri
├── data/
│   └── data_manager.py    # Veri yönetimi
├── env/
│   └── energy_env.py      # Enerji yönetimi ortamı
├── utils/
│   └── utils.py           # Yardımcı fonksiyonlar
├── models/                # Eğitilmiş modeller
├── data/                  # Toplanan veriler
├── train.py              # Eğitim scripti
├── test.py               # Test scripti
├── requirements.txt      # Bağımlılıklar
└── README.md            # Bu dosya
```

## Yapılandırma

`config/config.py` dosyasında aşağıdaki parametreleri ayarlayabilirsiniz:

- Ortam parametreleri
- Cihaz konfigürasyonları
- Zaman bazlı fiyatlandırma
- Hava durumu parametreleri
- RL ajan parametreleri
- Ödül fonksiyonu ağırlıkları

## Sonuçlar

Eğitim ve test sonuçları aşağıdaki metriklerle değerlendirilir:

- Toplam enerji tüketimi
- Enerji maliyeti
- Kullanıcı konforu
- Enerji verimliliği
- Tepe yük değerleri

Sonuçlar grafikler halinde kaydedilir ve detaylı loglar tutulur.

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

Proje Linki: [https://github.com/yourusername/smart_home_energy_rl](https://github.com/yourusername/smart_home_energy_rl) 