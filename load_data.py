import pandas as pd
import os

def load_and_inspect_data(file_path):
    """
    Fungsi untuk membaca dataset Excel, membersihkan kolom sampah (Unnamed),
    mengisi label kelas yang kosong (ffill), dan mengecek struktur data.
    """ 
    print("=" * 60)
    print(f"1. MEMBUKA FILE DATASET: {file_path}")
    print("=" * 60) 
    
    if not os.path.exists(file_path):
        print(f"[ERROR] File '{file_path}' tidak ditemukan!")
        return None

    try:
        # 1. Membaca file Excel
        df = pd.read_excel(file_path)
        
        # -------------------------------------------------------------
        # PROSES PEMBERSIHAN DATASET
        # -------------------------------------------------------------
        # Hapus kolom ghost / Unnamed
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
        df = df.dropna(how='all', axis=1)
        
        # Isi otomatis label/keterangan yang melompat/kosong ke bawah
        if 'Keterangan' in df.columns:
            df['Keterangan'] = df['Keterangan'].ffill()
        if 'Variasi' in df.columns:
            df['Variasi'] = df['Variasi'].ffill()
        # -------------------------------------------------------------
        
        print("[BERHASIL] Dataset berhasil dimuat, dibersihkan, dan label dirapikan!\n")
        
        # 2. Menampilkan 5 Baris Pertama
        print("-" * 50)
        print("A. 5 BARIS PERTAMA DATASET (df.head())")
        print("-" * 50)
        print(df.head())
        print("\n")
        
        # 3. Menampilkan Informasi Struktur Data
        print("-" * 50)
        print("B. INFORMASI STRUKTUR DATA (df.info())")
        print("-" * 50)
        print(f"Jumlah Baris (Sampel) : {df.shape[0]}")
        print(f"Jumlah Kolom (Fitur)  : {df.shape[1]}")
        print(f"Daftar Kolom          : {list(df.columns)}")
        print("\n")
        
        # 4. Mengecek Missing Values Pada Fitur Utama
        print("-" * 50)
        print("C. PENGECEKAN MISSING VALUES (FITUR UTAMA)")
        print("-" * 50)
        missing_data = df.isnull().sum()
        total_missing = missing_data.sum()
        
        if total_missing == 0:
            print("[AMAN] Tidak ditemukan nilai kosong pada dataset!")
        else:
            print(f"[PERHATIAN] Ditemukan {total_missing} nilai kosong pada kolom berikut:")
            print(missing_data[missing_data > 0])
        print("\n")
            
        # 5. Menampilkan Distribusi Label/Kelas
        target_cols = [col for col in df.columns if col.lower() in ['label', 'kelas', 'label_kelas', 'target', 'keterangan']]
        if target_cols:
            label_col = target_cols[0]
            print("-" * 50)
            print(f"D. DISTRIBUSI JUMLAH SAMPEL PER KELAS ({label_col})")
            print("-" * 50)
            kelas_order = ['Normal', 'Tinea Capitis', 'Seborrheic Dermatitis']
            print(df[label_col].value_counts(dropna=False).reindex(kelas_order))
            print("\n")

        return df

    except Exception as e:
        print(f"[ERROR] Terjadi kesalahan saat membaca file: {e}")
        return None

if __name__ == "__main__":
    FILE_DATASET = "Reflektansi (5).xlsx"
    df_raw = load_and_inspect_data(FILE_DATASET)