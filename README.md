# AmasyaStore Arama Sıralama Yarışması – Çok Görevli LightGBM Sıralama Sistemi

E-ticaret arama sonuçlarını kullanıcı etkileşimine göre sıralamak için geliştirilmiş uçtan uca makine öğrenmesi ve sıralama (Learning-to-Rank) boru hattı.

## Öne Çıkan Yaklaşımlar
- **Büyük Veri ve Özellik Mühendisliği:** DuckDB ve Parquet tabanlı önbellekleme ile zaman sızıntısını önleyen (`zaman < oturum_zamanı`) müşteri-ürün geçmişi, stok tükenme tespiti, kategori/görsel etiket eşleşmeleri ve oturum içi fiyat z-skorları üretildi.
- **Doğrulama ve Özel Metrik:** Müşteri bazlı veri sızıntısını engellemek için `GroupKFold` (`musteri_id`) kullanıldı; `NumPy` (`lexsort` + `bincount`) ile vektörize edilen özel **Oturum-AUC** metriği LightGBM early stopping sürecine entegre edildi.
- **Çok Görevli Modelleme ve Ensemble:** Farklı LightGBM konfigürasyonları ile **satın alma**, **sepete ekleme** ve **tıklama** hedefleri ayrı ayrı eğitildi. Out-of-Fold (OOF) tahminlerinden oturum içi yüzdelik sıralama (rank) alınarak ağırlıklı AUC metriğine (`0.7 × Satın Alma AUC + 0.3 × Tıklama AUC`) göre optimize edildi.
- **Bellek Yönetimi:** Test aşamasında oturum bazlı parçalı (chunked) tahmin akışı kuruldu.

## Kullanılan Teknolojiler
`Python` • `LightGBM` • `DuckDB` • `Pandas` • `NumPy` • `Scikit-learn` • `SQL`
