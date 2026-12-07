import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

# Memanggil fungsi load dari file load_data.py
from load_data import load_and_inspect_data

def perform_feature_selection_and_plotting(df):
    print("=" * 85)
    print("2. ANALISIS KANAL SPEKTRAL, FEATURE IMPORTANCE (CV), & KOMBINASI FITUR")
    print("=" * 85)
    
    # 1. Mengunci Urutan Kelas
    df['Keterangan'] = pd.Categorical(
        df['Keterangan'], 
        categories=['Normal', 'Tinea Capitis', 'Seborrheic Dermatitis'], 
        ordered=True
    )
    
    # 2. Definisi 9 Kanal AS7341
    spectral_channels = {
        'F1 (415nm)': {'nm': 415}, 'F2 (445nm)': {'nm': 445}, 'F3 (480nm)': {'nm': 480},
        'F4 (515nm)': {'nm': 515}, 'F5 (555nm)': {'nm': 555}, 'F6 (590nm)': {'nm': 590},
        'F7 (630nm)': {'nm': 630}, 'F8 (680nm)': {'nm': 680}, 'NIR': {'nm': 910}
    }
    
    valid_channels = [col for col in spectral_channels.keys() if col in df.columns]
    wavelengths = [spectral_channels[col]['nm'] for col in valid_channels]
    
    print("\nA. ANALISIS RATA-REFLEKTANSI & VARIABEL KONTROL (FISIKA OPTIK)")
    print("-" * 85)
    mean_var = df.groupby('Variasi')[valid_channels].mean()

    daftar_tingkat = ['ringan', 'tinggi']
    jumlah_pasangan = len(daftar_tingkat) ** 2   # 4 pasangan per parameter

    def rata_rata_variasi(tingkat_eritema, tingkat_skuama, tingkat_sebum):
        nama_variasi = f"Eritema {tingkat_eritema} + skuama {tingkat_skuama} + sebum {tingkat_sebum}"
        return mean_var.loc[nama_variasi]

    try:
        # Selisih reflektansi (tinggi - ringan) dengan dua parameter lainnya dibuat tetap,
        # lalu dirata-ratakan dari seluruh kombinasi (4 pasangan) untuk tiap parameter.
        selisih_eritema = sum(
            rata_rata_variasi('tinggi', tingkat_skuama, tingkat_sebum)
            - rata_rata_variasi('ringan', tingkat_skuama, tingkat_sebum)
            for tingkat_skuama in daftar_tingkat
            for tingkat_sebum in daftar_tingkat
        ) / jumlah_pasangan

        selisih_skuama = sum(
            rata_rata_variasi(tingkat_eritema, 'tinggi', tingkat_sebum)
            - rata_rata_variasi(tingkat_eritema, 'ringan', tingkat_sebum)
            for tingkat_eritema in daftar_tingkat
            for tingkat_sebum in daftar_tingkat
        ) / jumlah_pasangan

        selisih_sebum = sum(
            rata_rata_variasi(tingkat_eritema, tingkat_skuama, 'tinggi')
            - rata_rata_variasi(tingkat_eritema, tingkat_skuama, 'ringan')
            for tingkat_eritema in daftar_tingkat
            for tingkat_skuama in daftar_tingkat
        ) / jumlah_pasangan

        tabel_selisih = pd.DataFrame({
            'Eritema': selisih_eritema,
            'Skuama': selisih_skuama,
            'Sebum': selisih_sebum
        }).round(4)

        print("Selisih rata-rata reflektansi (tinggi - ringan) per kanal:")
        print(tabel_selisih.to_string())

        print("\nINDIKASI: kanal dengan penurunan reflektansi terbesar")
        print(f"1. Eritema : {selisih_eritema.abs().idxmax()} ({selisih_eritema[selisih_eritema.abs().idxmax()]:.4f})")
        print(f"2. Skuama  : {selisih_skuama.abs().idxmax()} ({selisih_skuama[selisih_skuama.abs().idxmax()]:.4f})")
        print(f"3. Sebum   : {selisih_sebum.abs().idxmax()} ({selisih_sebum[selisih_sebum.abs().idxmax()]:.4f})")
    except KeyError:
        print("[PERINGATAN] Nama Variasi di Excel tidak sesuai untuk analisis variabel kontrol.")

    print("\nB. PERHITUNGAN PERMUTATION IMPORTANCE (CROSS-VALIDATED)")
    print("-" * 85)
    
    X = df[valid_channels]
    y = df['Keterangan']
    
    # Pembuatan Group ID berlapis untuk mencegah Data Leakage (Kebocoran Ulangan Data)
    groups = df['Keterangan'].astype(str) + "_" + df['Variasi'].astype(str) + "_" + df['Pengukuran Ke'].astype(str)
    
    # Menggunakan Stratified Group 5-Fold CV
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    importance_scores = np.zeros(X.shape[1])
    
    print("[INFO] Menghitung kontribusi kanal menggunakan model *baseline* (RBF) pada lipatan uji...")
    
    # Looping CV: Melatih di data latih, menghitung importance hanya pada data uji
    for train_idx, test_idx in cv.split(X, y, groups):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Juri sementara (Baseline Model)
        model = SVC(kernel='rbf', random_state=42)
        model.fit(X_train, y_train)
        
        # Hitung importance pada data yang belum pernah dihafal model (X_test)
        result = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42)
        importance_scores += result.importances_mean
        
    # Rata-ratakan skor dari 5 putaran CV
    importance_scores /= cv.get_n_splits()
    
    importance_df = pd.DataFrame({
        'Kanal': valid_channels,
        'CV Importance Score': importance_scores
    }).sort_values(by='CV Importance Score', ascending=False)
    
    print("\nRanking Kanal Berdasarkan CV Permutation Importance:")
    print(importance_df.to_string(index=False))
    
    # Menyimpan urutan kanal dari yang paling penting ke list
    ranked_channels = importance_df['Kanal'].tolist()

    print("\nC. PERBANDINGAN KOMBINASI KANAL (EVALUASI STRATIFIED GROUP CV)")
    print("-" * 85)
    
    # Hanya mengambil kanal yang skor importance-nya POSITIF (> 0)
    positive_channels = importance_df[importance_df['CV Importance Score'] > 0]['Kanal'].tolist()
    
    # Menyiapkan skenario uji subset fitur secara dinamis (Top 1, Top 2, Top 3, dst)
    subsets_to_test = {}
    for i in range(1, len(positive_channels) + 1):
        subsets_to_test[f"Top {i} Kanal"] = positive_channels[:i]
    
    best_accuracy = 0
    best_subset_name = ""
    best_channels = []
    
    print("[INFO] Menguji akurasi setiap kombinasi menggunakan StratifiedGroupKFold...\n")
    
    for name, subset in subsets_to_test.items():
        X_subset = df[subset]
        
        # Juri sementara untuk menguji subset
        model = SVC(kernel='rbf', random_state=42)
        
        # Evaluasi subset dengan CV yang ketat agar tidak bias
        scores = cross_val_score(model, X_subset, y, cv=cv, groups=groups, scoring='accuracy')
        mean_acc = scores.mean() * 100
        
        print(f" * {name:<15} : Akurasi {mean_acc:.2f}% (Fitur: {', '.join([c.split()[0] for c in subset])})")
        
        # Mengunci kombinasi yang menghasilkan akurasi paling tinggi
        if mean_acc > best_accuracy:
            best_accuracy = mean_acc
            best_subset_name = name
            best_channels = subset

    print(f"\n[KEPUTUSAN] Kombinasi terbaik secara objektif adalah '{best_subset_name}' dengan Akurasi Validasi {best_accuracy:.2f}%.")
    print(f"[INFO] Hanya fitur {best_subset_name} yang akan diteruskan ke tahap Preprocessing dan Training.")
    print("=" * 85 + "\n")

    # =====================================================================

    # 3. GRAFIK VISUALISASI HASIL SELEKSI KANAL (BAR CHART)
    # =====================================================================
    plt.figure("Hasil Seleksi Fitur", figsize=(12, 7))
    
    # 1. Mengubah warna batang terpilih menjadi ungu ('wheat')
    bar_colors = ['wheat' if kanal in best_channels else 'lightgray' for kanal in importance_df['Kanal']]
    
    # Membuat Bar Chart Vertikal
    bars = plt.bar(importance_df['Kanal'], importance_df['CV Importance Score'], 
                   color=bar_colors, edgecolor='black', linewidth=1.2, alpha=0.85)
    
    # Judul yang dinamis sesuai hasil pemenang
    plt.title(f'Hasil Seleksi Fitur SVM Berdasarkan Permutation Importance\n(Pemenang: {best_subset_name} | Akurasi Validasi: {best_accuracy:.2f}%)', 
              fontsize=12, fontweight='bold', pad=15)
    plt.xlabel('Kanal Spektral / Panjang Gelombang (nm)', fontsize=11, fontweight='bold')
    plt.ylabel('Skor CV Permutation Importance', fontsize=11, fontweight='bold')
    
    # Merapikan label sumbu X agar tidak bertabrakan
    plt.xticks(rotation=25, ha='right', fontsize=10)
    
    # 2. Menambahkan jarak atas (headroom) agar nilai batang tertinggi tidak menabrak garis
    max_score = importance_df['CV Importance Score'].max()
    min_score = importance_df['CV Importance Score'].min()
    plt.ylim(min(0, min_score - 0.02), max_score * 1.25) # Batas atas dinaikkan 25% dari nilai tertinggi
    
    # Menambahkan angka skor di atas setiap batang
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + (0.005 if yval >= 0 else -0.015), 
                 f'{yval:.3f}', ha='center', va='bottom' if yval >= 0 else 'top', 
                 fontsize=9, fontweight='bold')
    
    # 3. Mengubah kata 'Diteruskan' menjadi 'diteruskan'
    info_text = "Kanal yang diteruskan ke Tahap Selanjutnya:\n" + "\n".join([f"• {c}" for c in best_channels])
    
    # 4. Menambahkan multialignment='left' agar tulisan rata kiri di dalam kotak
    plt.gca().text(0.95, 0.95, info_text, transform=plt.gca().transAxes, fontsize=11,
                   verticalalignment='top', horizontalalignment='right', multialignment='left',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', edgecolor='black', alpha=0.9))
    
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    
    # MENGATUR MARGIN MANUAL AGAR TIDAK TERPOTONG ATAU TERLALU KIRI/BAWAH
    plt.subplots_adjust(left=0.08, right=0.97, bottom=0.15, top=0.90)
    
    plot_path_seleksi = "hasil_seleksi_kanal.png"
    plt.savefig(plot_path_seleksi, dpi=300)
    print(f"[BERHASIL] Grafik Hasil Seleksi Kanal disimpan sebagai '{plot_path_seleksi}'")
    # =====================================================================

    # =====================================================================
    # 4. Membuat Plot Kurva Spektral Rata-Rata
    # =====================================================================
    plt.figure("Kurva Spektral Kromofor", figsize=(16, 9))
    line_colors = {'Normal': 'green', 'Tinea Capitis': 'red', 'Seborrheic Dermatitis': 'orange'}
    mean_reflectance_kelas = df.groupby('Keterangan', observed=True)[valid_channels].mean()
    
    for kelas in mean_reflectance_kelas.index:
        reflectance = mean_reflectance_kelas.loc[kelas].values
        color = line_colors.get(kelas, 'blue')
        plt.plot(wavelengths, reflectance, marker='o', linewidth=2.5, label=f'Kelas: {kelas}', color=color)

    for col in valid_channels:
        x_val = spectral_channels[col]['nm']
        col_values = [(mean_reflectance_kelas.loc[kelas, col], kelas) for kelas in mean_reflectance_kelas.index]
        col_values.sort(key=lambda item: item[0], reverse=True)
        
        num_classes = len(col_values)
        for rank, (y_val, kelas) in enumerate(col_values):
            color = line_colors.get(kelas, 'blue')
            offset = (0, 7) if rank == 0 else ((0, -10) if rank == num_classes - 1 else (0, 6))
            va = 'bottom' if rank == 0 else ('top' if rank == num_classes - 1 else 'bottom')
            plt.annotate(
                f'{y_val:.4f}', (x_val, y_val),
                textcoords="offset points", xytext=offset,
                ha='center', va=va, fontsize=7, fontweight='bold', color=color
            )

    plt.axvline(x=910, color='blue', linestyle='--', linewidth=1.8, label='Sensor NIR (910nm)')

    plt.title('Rata-Rata Kurva Respon Spektral per Kelas Penyakit', fontsize=13, fontweight='bold')
    plt.xlabel('Kanal Spektral / Panjang Gelombang (nm)', fontsize=11)
    plt.ylabel('Rata-Rata Reflektansi Spektral', fontsize=11)
    
    # [PERBAIKAN 1]: Tambahkan ha='right' agar pangkal teks rata dengan sumbu X
    x_labels = [f"{col}" if col == 'NIR' else f"{col.split()[0]} ({spectral_channels[col]['nm']}nm)" for col in valid_channels]
    plt.xticks(wavelengths, x_labels, rotation=45, ha='right')
    
    plt.ylim(0, max(mean_reflectance_kelas.max()) * 1.18)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='upper right', fontsize=8.5)
    
    # MENGATUR MARGIN MANUAL AGAR TIDAK TERPOTONG ATAU TERLALU KIRI/BAWAH
    plt.subplots_adjust(left=0.08, right=0.97, bottom=0.15, top=0.90)
    
    plt.savefig("kurva_spektral_kelas.png", dpi=300)
    
    # [PERBAIKAN 3]: Memaksa SEMUA jendela grafik (Bar Chart & Kurva) menjadi Full Screen
    for fig_num in plt.get_fignums():
        manager = plt.figure(fig_num).canvas.manager
        try: 
            manager.window.state('zoomed')
        except Exception: 
            pass 
    
    # Menampilkan KEDUA grafik sekaligus dan MENUNGGU ditutup manual
    plt.show()

    # SANGAT PENTING: Mengembalikan HANYA kanal pemenang beserta label identitas untuk GroupKFold berikutnya
    return df[best_channels + ['Keterangan', 'Variasi', 'Pengukuran Ke']]

if __name__ == "__main__":
    FILE_DATASET = "Reflektansi (5).xlsx"
    df_raw = load_and_inspect_data(FILE_DATASET)
    if df_raw is not None:
        df_features = perform_feature_selection_and_plotting(df_raw)