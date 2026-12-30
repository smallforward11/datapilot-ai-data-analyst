# DataPilot — Doğal Dille Veri Analiz Ajanı (Qwen3 8B)

CSV ve Excel veri setlerini **%100 yerel ve ücretsiz** olarak **Ollama (`qwen3:8b`)** modeliyle analiz eden, salt okunur **DuckDB** ortamında SQL sorguları üreten, her analiz adımı için en uygun **Plotly** grafik türünü (çubuk, pasta, dağılım, histogram, trend) otomatik seçen ve Türkçe analiz raporu hazırlayan yapay zekâ ajanı.

## Öne Çıkan Özellikler
- **%100 Yerel LLM:** Harici API veya ücret gerektirmez; Ollama üzerinden çalışan `qwen3:8b` modelini kullanır.
- **CSV & Excel Desteği:** Türkçe karakterli veya özel işaretli sütunları otomatik temizleyip bellek içi DuckDB'ye yükler.
- **Salt Okunur SQL Güvenliği:** Yalnızca tekil `SELECT` veya `WITH` sorgularına izin verir; `DROP`, `DELETE`, `COPY`, `ATTACH` komutlarını engeller ve `SET enable_external_access = false;` ile dosya/ağ erişimini kapatır.
- **LangGraph Çok Adımlı İş Akışı:** Şema analizi → Planlayıcı → SQL Üretici (hata durumunda otomatik düzeltme döngüsü) → Dinamik Grafik Seçimi → Türkçe Rapor.
- **Koyu Tema İnteraktif Dashboard:** Sol panelde sohbet, ajan adımları ve üretilen SQL/Pandas kodları; sağ panelde dinamik Plotly grafikleri ve veri önizleme tablosu.

## Kurulum ve Çalıştırma
1. [Ollama](https://ollama.com) kurun ve modeli indirin:
```bash
ollama pull qwen3:8b
```
2. Conda ortamı oluşturup bağımlılıkları yükleyin:
```bash
conda create -n datapilot python=3.11 -y
conda activate datapilot
pip install -r requirements.txt
```
3. Streamlit uygulamasını başlatın:
```bash
streamlit run app.py
```
4. Açılan arayüzde sol menüden kendi CSV/Excel dosyanızı yükleyip Türkçe analiz sorularınızı sorabilirsiniz.
