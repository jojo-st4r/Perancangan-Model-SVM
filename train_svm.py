import pandas as pd
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV

# Memanggil modul dari tahapan sebelumnya
from load_data import load_and_inspect_data
from feature_selection import perform_feature_selection_and_plotting
from preprocessing import preprocess_spectral_data

def train_and_optimize_svm(X, y, groups):
    """
    Fungsi Pelatihan dan Optimasi SVM (Tahap 4):
    1. Menerima data fitur (X) yang SUDAH DISELEKSI dari Tahap 2.
    2. Menetapkan StratifiedGroupKFold sebagai strategi validasi.
    3. Menggunakan GridSearchCV untuk mencari hyperparameter terbaik.
    4. Menampilkan Top 5 kombinasi parameter dan akurasi tiap fold (langsung dari CV results).
    5. Menyimpan model SVM terbaik untuk dievaluasi lebih lanjut di Tahap 5.
    """
    print("=" * 85)
    print("4. TAHAP TRAINING SVM DAN OPTIMASI HYPERPARAMETER (GridSearchCV)")
    print("=" * 85)
    
    # 1. Pemeriksaan Keamanan Data
    if X.empty:
        raise ValueError("[ERROR] Data fitur X kosong.")
    if X.shape[1] == 0:
        raise ValueError("[ERROR] Tidak ada kanal spektral untuk training.")
    if len(X) != len(y) or len(X) != len(groups):
        raise ValueError("[ERROR] Jumlah baris X, y, dan groups harus sama persis.")

    # 2. Mendefinisikan Model Dasar dan Rentang Hyperparameter
    svm_model = SVC(random_state=42)
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
        'kernel': ['rbf', 'linear', 'poly']
    }
    
    # 3. Menetapkan Strategi Validasi Silang (StratifiedGroupKFold)
    print("[INFO] Konfigurasi Validasi : Stratified Group 5-Fold CV")
    print("[INFO] Skema ini akan digunakan oleh GridSearchCV untuk mencari parameter terbaik...\n")
    cv_group = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 4. Inisialisasi dan Eksekusi GridSearchCV
    grid_search = GridSearchCV(
        estimator=svm_model,
        param_grid=param_grid,
        cv=cv_group,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    # CEK KANAL:
    print("\n[CEK KANAL] Kanal yang berhasil masuk ke SVM:", X.columns.tolist())
    
    # SANGAT PENTING: Memasukkan variabel 'groups' ke dalam proses fit
    grid_search.fit(X, y, groups=groups)
    
    # 5. Ekstraksi Hasil GridSearch untuk Menampilkan Top 5 Parameter
    results_df = pd.DataFrame(grid_search.cv_results_)
    param_cols = [c for c in results_df.columns if c.startswith('param_')]
    results_summary = results_df[param_cols + ['mean_test_score', 'std_test_score']].copy()
    
    results_summary = results_summary.sort_values(by='mean_test_score', ascending=False).reset_index(drop=True)
    results_summary['Mean Accuracy (%)'] = results_summary['mean_test_score'] * 100
    
    print("\n-------------------------------------------------------------------------------------")
    print("TOP 5 KOMBINASI HYPERPARAMETER TERBAIK (Dari GridSearchCV)")
    print("-------------------------------------------------------------------------------------")
    tampilan_grid = results_summary[['param_C', 'param_gamma', 'param_kernel', 'Mean Accuracy (%)']].head(5)
    print(tampilan_grid.to_string())
    
    best_model = grid_search.best_estimator_
    
    # 6. Mengambil Skor Tiap Fold dari GridSearchCV
    best_index = grid_search.best_index_
    fold_scores = [
        grid_search.cv_results_[f'split{i}_test_score'][best_index]
        for i in range(5)
    ]

    print("\n" + "-" * 85)
    print("RINGKASAN MODEL SVM (TAHAP 4)")
    print("-" * 85)
    print(f" * Parameter Terbaik Terpilih : {grid_search.best_params_}")
    print(f" * Akurasi Tiap Fold          : {[round(score * 100, 2) for score in fold_scores]}")
    print(f" * Rata-Rata Akurasi Validasi : {grid_search.best_score_ * 100:.2f}%")
    print("   Catatan: Skor merupakan hasil validasi selama optimasi.")
    print("   Evaluasi klasifikasi dilanjutkan pada Tahap 5.")
    
    # 7. Menyimpan Model SVM Terbaik
    model_filename = "svm_model_best.pkl"
    joblib.dump(best_model, model_filename)
    print(f"\n[BERHASIL] Model SVM Terbaik telah disimpan sebagai '{model_filename}'")
    print("=" * 85 + "\n")
    
    return best_model, grid_search.best_params_, grid_search.best_score_

# =============================================================================
# BLOK EKSEKUSI UTAMA PIPELINE TAHAP 1 s.d. 4
# =============================================================================
if __name__ == "__main__":
    FILE_DATASET = "Reflektansi (5).xlsx"
    
    # TAHAP 1: Load Data Mentah
    df_raw = load_and_inspect_data(FILE_DATASET)
    
    if df_raw is not None:
        # TAHAP 2: Feature Selection (Akan memunculkan grafik, tutup manual untuk lanjut)
        df_features = perform_feature_selection_and_plotting(df_raw)
        
        # TAHAP 3: Preprocessing (Menggunakan df_features yang sudah difilter kanalnya)
        X, y, groups = preprocess_spectral_data(df_features)
        
        # TAHAP 4: Training SVM dan Optimasi Hyperparameter
        best_model, best_params, best_score = train_and_optimize_svm(X, y, groups)