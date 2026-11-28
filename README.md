# Pengenalan Emosi Ucapan melalui Pengolahan Audio

Proyek ini membandingkan beberapa model klasifikasi emosi ucapan pada satu adegan film *Anatomy of a Fall*. RAVDESS digunakan sebagai tolok ukur terpisah sekaligus sumber fitur tetangga. Urutan eksperimen ada di [todo.md](todo.md), sedangkan daftar langkah implementasi ada di [plan.md](plan.md).

## Dataset adegan terbaru

Dataset adegan ini berisi 148 potongan audio baru. Berkas WAV mentah ada di `data/raw/raw_clips/`, sementara versi WAV mono 16 kHz tersedia di `data/processed/argument_clips/`. Kedua direktori memakai subfolder `Samuel`, `Sandra`, dan `Both`, dengan nama berkas tanpa spasi seperti `PSD-Track125.wav`. Manifest mencatat lokasi berkas mentah dan berkas hasil pemrosesan untuk setiap `segment_id`. [Manifest hasil pemrosesan](data/processed/argument_clips/manifest.csv)

Lembar pelabelan sudah mencantumkan lokasi berkas hasil pemrosesan, pembicara, serta waktu mulai dan selesai setiap klip yang dihitung dari awal MP4. Cuplikan MP4 di `data/raw/Argument_Audio/` mencakup bagian film pada 1:26:50–1:37:01. Nomor klip bisa berbeda dari urutan kemunculannya di adegan. Jika satu klip tersusun dari beberapa potongan, rentang waktunya dihitung dari awal potongan pertama hingga akhir potongan terakhir yang cocok. Klip 6 sudah dipotong menjadi 2,906 detik dan dikonversi ke mono 16 kHz. Manifest mencatat WAV sumber hasil koreksi di subfolder `corrected`. [Lembar pelabelan](labels.csv)

Pelabelan 148 klip sudah selesai. Data pengembangan berisi 119 klip dalam tiga lipatan validasi, sedangkan 29 klip dari bagian akhir adegan disimpan untuk pengujian. Jeda minimal dua detik antar-rentang anotasi menandai batas kelompok dialog. [Pembagian data](data/annotations/argument_split.csv)

| `label_id` | `label` | Kriteria pelabelan dari audio |
| --- | --- | --- |
| 0 | `neutral` | Tuturan tenang dan lugas, dengan sedikit ketegangan pada suara |
| 1 | `tense` | Tuturan terdengar defensif, frustrasi, tegang, pendek-pendek, atau berupa teriakan |
| 2 | `escalated` | Tangisan atau luapan emosi yang sangat kuat hingga pembicara kehilangan kendali |
| -1 | `discard` | Suara yang saling tumpang tindih, gangguan suara, atau potongan tuturan yang membuat emosi sulit dinilai dengan andal |

## Hasil pada 148 potongan terbaru

Regresi logistik dengan fitur nada dan energi serta fitur tetangga RAVDESS memperoleh **macro-F1 tertinggi, 0,764**, pada 29 klip dari bagian akhir adegan. Model ini mengenali 13 dari 16 klip `escalated` dan memprediksi tiga sisanya sebagai `tense`.

| Model | Macro-F1 uji | Akurasi uji | Klip `escalated` dikenali |
| --- | ---: | ---: | ---: |
| Kelas mayoritas | 0,130 | 24,1% | 0/16 |
| Nada dan energi + regresi logistik + tetangga RAVDESS | **0,764** | **79,3%** | **13/16** |
| WavLM Large beku + regresi logistik + tetangga RAVDESS | 0,381 | 37,9% | 0/16 |

Pada tiga lipatan pengembangan, eGeMAPS dengan regresi logistik dan fitur tetangga RAVDESS mencapai macro-F1 tertinggi, **0,611**. Penambahan fitur tetangga meningkatkan macro-F1 ketiga model regresi logistik sekitar 0,004–0,005. Data pengembangan hanya berisi empat klip `escalated`, sedangkan bagian akhir adegan berisi 16. Hasil uji menggambarkan kinerja pada bagian akhir adegan ini. [Laporan uji](outputs/argument_experiments/final.json) · [Prediksi per klip](outputs/argument_experiments/final_predictions.csv) · [Hasil pengembangan](todo.md#development-results)

## Persiapan

Proyek ini menggunakan Python 3.12. Pasang uv, lalu jalankan perintah berikut dari direktori utama proyek.

```powershell
uv sync --locked
uv run --locked python --version
```

Berkas media sumber dan cache model lokal dibagikan secara terpisah. Skrip yang menggunakan PyAV, SciPy, scikit-learn, dan Transformers tersedia di `src/`.

## Skrip dan hasil yang tersedia

- Skrip analisis nada dan energi menghitung enam fitur dari bingkai audio berdurasi 40 ms yang diambil setiap 10 ms. Fitur nada mencakup median F0, simpangan baku F0, dan proporsi bingkai bersuara (*voiced frames*). Fitur energi mencakup rata-rata, simpangan baku, dan persentil ke-95 dari nilai RMS tiap bingkai dalam dBFS. Tolok ukur RAVDESS menggunakan label `neutral`, `sad`, dan `angry`. Data pelatihan, validasi, dan pengujian masing-masing mencakup 16, 4, dan 4 aktor, dengan 320, 80, dan 80 klip yang memenuhi kriteria. [Metrik model dasar RAVDESS](outputs/baseline/ravdess/metrics.json)
- WavLM menggabungkan rata-rata dan simpangan baku keluaran lapisan terakhir menjadi vektor (*embedding*) berisi 2.048 nilai. Arsip eksperimen awal menggunakan potongan lama dan `labels_dzikra.csv`. [Metrik nada dan energi terdahulu](outputs/baseline/scene/metrics.json) · [Metrik WavLM terdahulu](outputs/baseline/wavlm_scene/metrics.json)
- Perbandingan potongan terbaru dijalankan dengan `src.argument_experiments`. Lihat perintah di [todo.md](todo.md).
