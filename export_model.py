import joblib
import m2cgen as m2c

print("==========================================================")
print("TAHAP DEPLOYMENT: EKSTRAKSI MODEL SVM KE C++")
print("==========================================================")

try:
    # 1. Panggil model yang sudah pintar
    print("[1/3] Memuat file 'svm_model_best.pkl'...")
    svm_model = joblib.load("svm_model_best.pkl")
    
    # 2. Terjemahkan ke C
    print("[2/3] Menerjemahkan rumus SVM ke bahasa C++...")
    kode_cpp = m2c.export_to_c(svm_model)
    
    # 3. Cetak menjadi file baru
    nama_file = "model_svm_esp32.h"
    print(f"[3/3] Menyimpan hasil ke '{nama_file}'...")
    with open(nama_file, "w") as file:
        file.write(kode_cpp)
        
    print("\n[BERHASIL] Otak SVM sudah diekstrak!")
    print(f"Cek panel sebelah kiri VS Code, file '{nama_file}' sudah siap dibuka.")

except FileNotFoundError:
    print("\n[ERROR] File 'svm_model_best.pkl' tidak ditemukan di folder ini.")
except Exception as e:
    print(f"\n[ERROR] Terjadi kesalahan: {e}")