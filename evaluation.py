import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

def evaluate_model_performance(best_model, X, y, groups):
    """
    Fungsi Evaluasi Model (Tahap 5):
    1. Menggunakan hyperparameter terbaik dari model Tahap 4.
    2. Menghasilkan Prediksi Out-Of-Fold (OOF) menggunakan StratifiedGroupKFold.
    3. Menghitung TP, TN, FP, FN per kelas secara One-vs-Rest.
    4. Menghasilkan Classification Report, rata-rata antar fold, dan menyimpannya ke CSV.
    5. Membuat dan menyimpan visualisasi Confusion Matrix.
    """
    print("=" * 85)
    print("5. TAHAP EVALUASI KLASIFIKASI: OUT-OF-FOLD (OOF) & CONFUSION MATRIX")
    print("=" * 85)

    kelas_order = np.unique(y)
    
    # 1. SETUP STRATEGI VALIDASI (Harus sama persis dengan Tahap 4)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Array untuk menampung tebakan (prediksi) OOF
    y_oof = np.empty(len(y), dtype=object)
    fold_metrics = []
    
    print("[INFO] Mengeksekusi prediksi Out-Of-Fold (OOF) pada 5 lipatan...")
    
    # 2. PROSES OUT-OF-FOLD (Mencegah Bias / Data Leakage)
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Latih model baru HANYA di data training fold ini menggunakan parameter TERBAIK dari Tahap 4
        model = SVC(**best_model.get_params())
        model.fit(X_train, y_train)

        # Tebak data validasi (yang tidak ikut dipelajari di fold ini)
        y_pred_fold = model.predict(X_test)
        y_oof[test_idx] = y_pred_fold

        # Hitung dan simpan rapor performa per fold
        fold_metrics.append({
            'Fold': f'Fold-{fold}',
            'Accuracy': accuracy_score(y_test, y_pred_fold),
            'Precision (Macro)': precision_score(y_test, y_pred_fold, average='macro', zero_division=0),
            'Recall (Macro)': recall_score(y_test, y_pred_fold, average='macro', zero_division=0),
            'F1-Score (Macro)': f1_score(y_test, y_pred_fold, average='macro', zero_division=0)
        })

    # 3. MENGHITUNG CONFUSION MATRIX (Berdasarkan prediksi OOF murni)
    cm = confusion_matrix(y, y_oof, labels=kelas_order)

    # 4. PERHITUNGAN TP, TN, FP, FN PER KELAS (One-vs-Rest)
    print("\nA. RINCIAN EVALUASI PER KELAS (ONE-VS-REST)")
    print("-" * 85)
    class_metrics = []
    
    for i, kelas in enumerate(kelas_order):
        TP = cm[i, i]
        FP = cm[:, i].sum() - TP
        FN = cm[i, :].sum() - TP
        TN = cm.sum() - (TP + FP + FN)
        
        akurasi_biner = (TP + TN) / cm.sum()
        presisi = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1_skor = 2 * (presisi * recall) / (presisi + recall) if (presisi + recall) > 0 else 0
        
        class_metrics.append({
            'Kelas': kelas, 'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN,
            'Akurasi Biner': akurasi_biner, 'Precision': presisi, 'Recall': recall, 'F1-Score': f1_skor
        })
        
        print(f"Kelas: {kelas.upper()}")
        print(f"  * True Positive (TP)  = {TP:<4} (Asli {kelas}, ditebak {kelas})")
        print(f"  * True Negative (TN)  = {TN:<4} (Asli Bukan {kelas}, ditebak Bukan {kelas})")
        print(f"  * False Positive (FP) = {FP:<4} (Asli Bukan {kelas}, TAPI ditebak {kelas})")
        print(f"  * False Negative (FN) = {FN:<4} (Asli {kelas}, TAPI ditebak kelas lain)")
        print(f"  -> Akurasi Biner : {akurasi_biner * 100:.2f}% | Precision: {presisi * 100:.2f}% | Recall: {recall * 100:.2f}% | F1-Score: {f1_skor * 100:.2f}%\n")

    # 5. CLASSIFICATION REPORT GLOBAL
    print("-" * 85)
    print("B. CLASSIFICATION REPORT (METRIK GABUNGAN)")
    print("-" * 85)
    report =  classification_report(y, y_oof, target_names=np.unique(y), zero_division=0)
    print(report)
    
    # 6. RINGKASAN & PENYIMPANAN HASIL (CSV)
    print("-" * 85)
    print("C. RINGKASAN VALIDASI LINTAS LIPATAN (CROSS-VALIDATION)")
    print("-" * 85)
    fold_df = pd.DataFrame(fold_metrics)
    summary_df = pd.DataFrame({
        'Metrik': ['Accuracy', 'Precision (Macro)', 'Recall (Macro)', 'F1-Score (Macro)'],
        'Rata-rata': fold_df.mean(numeric_only=True).values,
        'Standar Deviasi': fold_df.std(numeric_only=True).values
    })
    
    for _, row in summary_df.iterrows():
        print(f" * {row['Metrik']:<20} : {row['Rata-rata'] * 100:.2f}% (± {row['Standar Deviasi'] * 100:.2f}%)")
    
    # Ekspor seluruh data ke file CSV (Untuk Lampiran Bab IV Skripsi)
    pd.DataFrame(cm, index=kelas_order, columns=kelas_order).to_csv("confusion_matrix.csv")
    pd.DataFrame(class_metrics).to_csv("metrics_per_class.csv", index=False)
    fold_df.to_csv("fold_metrics.csv", index=False)
    summary_df.to_csv("evaluation_summary.csv", index=False)
    
    print("\n[BERHASIL] Seluruh tabel metrik telah diekspor ke dalam format CSV.")

    # 7. VISUALISASI CONFUSION MATRIX
    plt.figure("Confusion Matrix SVM", figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=kelas_order, yticklabels=kelas_order,
                annot_kws={"size": 14, "weight": "bold"})
    
    plt.title('Confusion Matrix SVM (Out-Of-Fold Predictions)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Prediksi Model (Predicted Label)', fontsize=12, fontweight='bold')
    plt.ylabel('Kondisi Sebenarnya (True Label)', fontsize=12, fontweight='bold')
    
    # Memastikan margin sumbu tidak terpotong saat zoomed
    plt.subplots_adjust(left=0.20, right=0.95, bottom=0.15, top=0.90)
    
    plot_path = "confusion_matrix.png"
    plt.savefig(plot_path, dpi=300)
    print(f"[BERHASIL] Gambar Confusion Matrix disimpan sebagai '{plot_path}'")
    print("=" * 85 + "\n")
    
    # Menampilkan gambar secara full screen
    for i in plt.get_fignums():
        manager = plt.figure(i).canvas.manager
        try: manager.window.state('zoomed')
        except Exception: pass 
    
    plt.show()

# =============================================================================
# BLOK EKSEKUSI UTAMA (PIPELINE PENUH TAHAP 1 s.d. 5)
# =============================================================================
if __name__ == "__main__":
    from load_data import load_and_inspect_data
    from feature_selection import perform_feature_selection_and_plotting
    from preprocessing import preprocess_spectral_data
    from train_svm import train_and_optimize_svm # Memanggil fungsi dari Tahap 4

    FILE_DATASET = "Reflektansi (5).xlsx"
    
    # TAHAP 1: Load Data Mentah
    df_raw = load_and_inspect_data(FILE_DATASET)
    
    if df_raw is not None:
        # TAHAP 2: Feature Selection (Akan memunculkan grafik, tutup manual untuk lanjut)
        df_features = perform_feature_selection_and_plotting(df_raw)
        
        # TAHAP 3: Preprocessing
        X, y, groups = preprocess_spectral_data(df_features)
        
        # TAHAP 4: Training SVM (Ini akan memunculkan proses Tahap 4 di terminal)
        best_model, best_params, best_score = train_and_optimize_svm(X, y, groups)
        
        # TAHAP 5: Evaluasi Akhir (Out-Of-Fold & Confusion Matrix)
        evaluate_model_performance(best_model, X, y, groups)
        
        print("\n[SELESAI] Seluruh Pipeline (Tahap 1 sampai 5) berhasil dijalankan secara berurutan!")