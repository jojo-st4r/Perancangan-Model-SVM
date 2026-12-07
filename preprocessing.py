import pandas as pd

def preprocess_spectral_data(df):
    """
    Fungsi Preprocessing Data:
    1. Memeriksa nilai kosong secara hati-hati (menampilkan jumlah yang dihapus).
    2. Menyeleksi secara ketat agar HANYA kanal spektral yang masuk ke Fitur (X).
    3. Memisahkan Target Kelas (y).
    4. Membuat Group ID (Variasi_Pengukuran Ke) untuk StratifiedGroupKFold.
    *Catatan: MinMaxScaler dilewati sementara. Jika diperlukan, scaling harus
              diimplementasikan di dalam Pipeline GridSearchCV nanti.
    """
    print("=" * 85)
    print("3. TAHAP PREPROCESSING: PEMISAHAN FITUR (X), TARGET (Y), & GROUP ID")
    print("=" * 85)
    
    # 1. Pengecekan Missing Values dengan peringatan jumlah baris yang hilang
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        print(f"[PERINGATAN] Ditemukan {missing_count} nilai kosong pada dataset!")
        df_clean = df.dropna().copy()
        dropped_rows = len(df) - len(df_clean)
        print(f" -> {dropped_rows} baris dengan nilai kosong telah dihapus.")
        print(" -> Harap periksa dataset kembali jika jumlah baris yang terhapus terlalu banyak.")
        df = df_clean
    else:
        print("[AMAN] Data bersih, tidak ada nilai kosong.")

    # 2. Filter Fitur Secara Ketat (HANYA kanal spektral AS7341)
    all_spectral_channels = [
        'F1 (415nm)', 'F2 (445nm)', 'F3 (480nm)', 'F4 (515nm)', 
        'F5 (555nm)', 'F6 (590nm)', 'F7 (630nm)', 'F8 (680nm)', 'NIR'
    ]
    
    # Hanya mengambil kanal yang diteruskan dari dataset input (df)
    feature_cols = [col for col in all_spectral_channels if col in df.columns]
    
    # 3. Pemisahan X (Fitur) dan y (Target)
    X = df[feature_cols].copy()
    y = df['Keterangan'].copy()
    
    # 4. PEMBUATAN GROUP ID YANG KONSISTEN (Mencegah Kebocoran Ulangan Data)
    # Format: "Eritema tinggi + skuama ringan + sebum ringan_1"
    groups = df['Variasi'].astype(str) + "_" + df['Pengukuran Ke'].astype(str)
    
    # 5. Menampilkan Ringkasan Preprocessing
    print("\n[INFO] Rangkuman Tahap Preprocessing:")
    print(f" * Jumlah Sampel (Baris)     : {X.shape[0]}")
    print(f" * Jumlah Fitur Spektral (X) : {X.shape[1]} Kanal ({', '.join([c.split()[0] for c in feature_cols])})")
    print(f" * Kelas Target (y)          : {list(y.unique())}")
    print(f" * Jumlah Group Independen   : {groups.nunique()} groups")
    
    print("\n[KEPUTUSAN METODOLOGI]:")
    print(" -> Normalisasi (MinMaxScaler) tidak diaplikasikan di preprocessing awal.")
    print(" -> Data X, y, dan groups siap diteruskan ke tahap Training SVM.")
    print("=" * 85 + "\n")
    
    return X, y, groups

# =============================================================================
# BLOK EKSEKUSI MANDIRI (Untuk Testing File Ini Saja)
# =============================================================================
if __name__ == "__main__":
    # Import modul tahap sebelumnya khusus untuk testing mandiri
    from load_data import load_and_inspect_data
    from feature_selection import perform_feature_selection_and_plotting

    FILE_DATASET = "Reflektansi (5).xlsx"
    
    # 1. Load Data Mentah
    df_raw = load_and_inspect_data(FILE_DATASET)
    
    if df_raw is not None:
        # 2. Jalankan Feature Selection untuk mendapatkan dataset yang sudah difilter
        # (Grafik akan muncul, silakan tutup manual agar lanjut ke preprocessing)
        df_features = perform_feature_selection_and_plotting(df_raw)
        
        # 3. Jalankan Preprocessing
        X, y, groups = preprocess_spectral_data(df_features)
        
        print("\n[TESTING MANDIRI SELESAI]")
        print("-" * 50)
        print("Preview 3 baris pertama X (Fitur Terpilih):")
        print(X.head(3))
        print("\nPreview 3 baris pertama y (Target Kelas):")
        print(y.head(3))
        print("\nPreview 3 baris pertama groups (Group ID):")
        print(groups.head(3))
        print("-" * 50)