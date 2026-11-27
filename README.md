# Pengenalan Emosi Ucapan melalui Pengolahan Audio

Proyek ini membandingkan beberapa model klasifikasi emosi ucapan pada satu adegan film *Anatomy of a Fall*. RAVDESS digunakan sebagai tolok ukur terpisah sekaligus sumber fitur tetangga. Urutan eksperimen ada di [todo.md](todo.md), sedangkan daftar langkah implementasi ada di [plan.md](plan.md).

## Dataset adegan terbaru

Dataset adegan ini berisi 148 potongan audio baru. Berkas WAV mentah ada di `data/raw/raw_clips/`, sementara versi WAV mono 16 kHz tersedia di `data/processed/argument_clips/`. Kedua direktori memakai subfolder `Samuel`, `Sandra`, dan `Both`, dengan nama berkas tanpa spasi seperti `PSD-Track125.wav`. Manifest mencatat lokasi berkas mentah dan berkas hasil pemrosesan untuk setiap `segment_id`. [Manifest hasil pemrosesan](data/processed/argument_clips/manifest.csv)

Lembar pelabelan sudah mencantumkan lokasi berkas hasil pemrosesan, pembicara, serta waktu mulai dan selesai setiap klip yang dihitung dari awal MP4. Cuplikan MP4 di `data/raw/Argument_Audio/` mencakup bagian film pada 1:26:50–1:37:01. Nomor klip bisa berbeda dari urutan kemunculannya di adegan. Jika satu klip tersusun dari beberapa potongan, rentang waktunya dihitung dari awal potongan pertama hingga akhir potongan terakhir yang cocok. Rentang waktu klip 6 berakhir sebelum bagian tambahan yang panjang di ujung audio. Bagian tambahan itu masih ada di berkas WAV. [Lembar pelabelan](labels.csv)

**Langkah berikutnya** adalah mengisi label emosi, memeriksa urutan klip dan rangkaian dialog, lalu menetapkan pembagian data pengembangan dan pengujian berdasarkan rangkaian dialog. Setelah pembagian ditetapkan, data dapat digunakan untuk melatih model dasar kelas mayoritas dan model dasar dengan enam fitur nada dan energi.

| `label_id` | `label` | Kriteria pelabelan dari audio |
| --- | --- | --- |
| 0 | `neutral` | Tuturan tenang dan lugas, dengan sedikit ketegangan pada suara |
| 1 | `tense` | Tuturan terdengar defensif, frustrasi, tegang, pendek-pendek, atau berupa teriakan |
| 2 | `escalated` | Tangisan atau luapan emosi yang sangat kuat hingga pembicara kehilangan kendali |
| -1 | `discard` | Suara yang saling tumpang tindih, gangguan suara, atau potongan tuturan yang membuat emosi sulit dinilai dengan andal |

## Persiapan

Proyek ini menggunakan Python 3.12. Pasang uv, lalu jalankan perintah berikut dari direktori utama proyek.

```powershell
uv sync --locked
uv run --locked python --version
```

Berkas media sumber dan cache model lokal dibagikan secara terpisah. Skrip yang menggunakan PyAV, SciPy, scikit-learn, dan Transformers tersedia di `src/`.

## Skrip dan hasil yang tersedia

- Skrip analisis nada dan energi menghitung enam fitur dari bingkai audio berdurasi 40 ms yang diambil setiap 10 ms. Fitur nada mencakup median F0, simpangan baku F0, dan proporsi bingkai bersuara (*voiced frames*). Fitur energi mencakup rata-rata, simpangan baku, dan persentil ke-95 dari nilai RMS tiap bingkai dalam dBFS. Tolok ukur RAVDESS menggunakan label `neutral`, `sad`, dan `angry`. Data pelatihan, validasi, dan pengujian masing-masing mencakup 16, 4, dan 4 aktor, dengan 320, 80, dan 80 klip yang memenuhi kriteria. [Metrik model dasar RAVDESS](outputs/baseline/ravdess/metrics.json)
- Hasil eksperimen adegan yang tersedia, baik untuk model nada dan energi maupun WavLM Large dengan bobot yang dibekukan, menggunakan potongan lama dan `labels_dzikra.csv`. WavLM menggabungkan rata-rata dan simpangan baku keluaran lapisan terakhir menjadi vektor (*embedding*) berisi 2.048 nilai. Data pelatihan lama untuk adegan tersebut berisi tiga klip berlabel `escalated`. [Metrik nada dan energi](outputs/baseline/scene/metrics.json) · [Metrik WavLM](outputs/baseline/wavlm_scene/metrics.json)
- Skrip eksperimen adegan saat ini masih mengandalkan pembagian data lama berdasarkan `block_id`. Skrip prapemrosesan, penentuan waktu klip, dan pembuatan templat juga perlu disesuaikan dengan susunan subfolder, nama berkas, dan format lembar pelabelan terbaru. Pelatihan dan evaluasi pada potongan baru belum dilakukan. [Skrip model dasar](src/day2_baseline.py) · [Skrip WavLM](src/wavlm_scene.py) · [Skrip prapemrosesan](src/preprocess_scene.py)
