from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from src.data import get_features_and_target, load_dataset
from src.experiment import run_all
from src.inference import (
    DATASET_LABELS,
    MODEL_LABELS,
    default_input_row,
    input_schema,
    input_template,
    predict_records,
)

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Klasifikasi Gangguan Tidur - KNN dan GA",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌙 Klasifikasi Gangguan Tidur")
st.caption("K-Nearest Neighbors (KNN) dan Algoritma Genetika (GA) · Aplikasi untuk pembelajaran dan penelitian akademik, bukan alat diagnosis medis.")

DATASET_OPTIONS = {
    "Insomnia — Dataset Onidra": "insomnia",
    "Kesehatan dan Gaya Hidup Tidur": "sleep_lifestyle",
}
MODEL_OPTIONS = {
    "KNN Dasar": "baseline",
    "KNN + Algoritma Genetika": "ga",
}


def model_file_exists(dataset: str, model_type: str) -> bool:
    suffix = "knn_baseline" if model_type == "baseline" else "knn_ga"
    return (MODELS_DIR / f"{dataset}_{suffix}.joblib").exists()


def render_model_status():
    st.subheader("Status model yang tersimpan")
    rows = []
    for display, dataset in DATASET_OPTIONS.items():
        rows.append({
            "Dataset": display,
            "KNN Dasar": "Siap" if model_file_exists(dataset, "baseline") else "Belum dilatih",
            "KNN + Algoritma Genetika": "Siap" if model_file_exists(dataset, "ga") else "Belum dilatih",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_dashboard():
    st.header("Ringkasan hasil eksperimen")
    comparison_path = RESULTS_DIR / "model_comparison.csv"
    if not comparison_path.exists():
        st.info("Hasil eksperimen belum tersedia. Buka menu **Pelatihan Model** untuk melatih kedua dataset terlebih dahulu.")
        render_model_status()
        return

    comparison = pd.read_csv(comparison_path)
    st.subheader("Perbandingan KNN Dasar dan KNN + Algoritma Genetika")
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    tabs = st.tabs(["Insomnia — Onidra", "Kesehatan dan Gaya Hidup Tidur"])
    dataset_names = ["insomnia", "sleep_lifestyle"]
    for tab, dataset in zip(tabs, dataset_names):
        with tab:
            summary_path = RESULTS_DIR / f"{dataset}_summary.json"
            if not summary_path.exists():
                st.warning("Eksperimen untuk dataset ini belum dijalankan.")
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            st.write(f"Jumlah baris data: **{summary['rows']:,}** · Jumlah fitur sebelum seleksi: **{summary['features_before_selection']}**")
            st.write("Distribusi kelas target:", summary["class_distribution"])
            metric_cols = st.columns(4)
            for col, key, label in zip(
                metric_cols,
                ["accuracy", "precision_macro", "recall_macro", "f1_macro"],
                ["Akurasi", "Presisi Makro", "Recall Makro", "F1 Makro"],
            ):
                col.metric(label, f"{summary['ga_test'][key]:.3f}")
            st.caption(
                f"Nilai K terbaik dari GA: {summary['ga_best_k']} · "
                f"Jumlah fitur terpilih: {len(summary['ga_selected_features'])}"
            )
            cm_path = RESULTS_DIR / f"{dataset}_knn_plus_ga_confusion_matrix.png"
            if cm_path.exists():
                st.image(str(cm_path), caption="Matriks konfusi KNN + Algoritma Genetika pada data uji", use_container_width=True)
            convergence = FIGURES_DIR / f"{dataset}_ga_convergence.png"
            if convergence.exists():
                st.image(str(convergence), caption="Perkembangan nilai fitness Algoritma Genetika", use_container_width=True)

    st.info(
        "Dataset Kesehatan dan Gaya Hidup Tidur pada paket ini bersifat sintetis dan memiliki profil data berulang menurut dokumentasi sumber. "
        "Hasil klasifikasi Sleep Apnea hanya merupakan demonstrasi algoritma, bukan bukti validasi klinis."
    )


def render_training():
    st.header("Pelatihan model")
    st.write(
        "Latih model KNN Dasar dan KNN + Algoritma Genetika untuk masing-masing dataset. "
        "Model akan disimpan di folder `models/`, sedangkan hasil evaluasi disimpan di folder `outputs/`."
    )
    st.warning(
        "Pelatihan seluruh dataset dapat memerlukan waktu dan memori yang cukup besar. Untuk pemeriksaan awal, gunakan ukuran populasi dan jumlah generasi yang kecil. "
        "Hasil dari konfigurasi cepat hanya untuk menguji alur program, bukan hasil akhir penelitian."
    )
    c1, c2, c3 = st.columns(3)
    population = c1.number_input("Ukuran populasi Algoritma Genetika", min_value=4, max_value=40, value=8, step=2)
    generations = c2.number_input("Jumlah generasi Algoritma Genetika", min_value=1, max_value=30, value=4, step=1)
    cv_splits = c3.number_input("Jumlah lipatan validasi silang GA", min_value=2, max_value=5, value=3, step=1)

    if st.button("🚀 Latih kedua dataset", type="primary", use_container_width=True):
        try:
            with st.spinner("Pelatihan sedang berlangsung. Jangan tutup aplikasi..."):
                results = run_all(
                    datasets=["insomnia", "sleep_lifestyle"],
                    population_size=int(population),
                    generations=int(generations),
                    ga_cv_splits=int(cv_splits),
                )
            st.success("Pelatihan selesai. Model dan hasil evaluasi berhasil disimpan.")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Dataset": result["dataset_display_name"],
                        "F1 Makro KNN Dasar": result["baseline_test"]["f1_macro"],
                        "F1 Makro KNN + GA": result["ga_test"]["f1_macro"],
                        "Nilai K terbaik": result["ga_best_k"],
                    }
                    for result in results
                ]),
                use_container_width=True,
                hide_index=True,
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Pelatihan gagal: {exc}")
            st.exception(exc)

    render_model_status()


def render_manual_prediction():
    st.header("Prediksi satu data baru")
    dataset_display = st.selectbox("Pilih dataset" , list(DATASET_OPTIONS.keys()), key="manual_dataset")
    dataset = DATASET_OPTIONS[dataset_display]
    model_display = st.selectbox("Pilih model klasifikasi" , list(MODEL_OPTIONS.keys()), key="manual_model")
    model_type = MODEL_OPTIONS[model_display]

    try:
        schema = input_schema(dataset)
    except Exception as exc:
        st.error(f"Tidak dapat membaca susunan kolom masukan dataset: {exc}")
        return

    st.caption("Masukkan karakteristik satu responden. Nilai awal hanya contoh yang diambil dari nilai yang sering muncul atau median dataset, bukan data responden sebenarnya.")
    with st.form("manual_prediction_form"):
        values = {}
        columns = st.columns(2)
        for index, field in enumerate(schema):
            container = columns[index % 2]
            with container:
                if field["kind"] == "category":
                    options = field["options"]
                    default_index = options.index(field["default"]) if field["default"] in options else 0
                    values[field["name"]] = st.selectbox(field["name"], options, index=default_index)
                else:
                    # Pastikan seluruh argumen numerik menggunakan tipe data yang sama.
                    if field.get("integer", False):
                        values[field["name"]] = st.number_input(
                            field["name"],
                            min_value=int(field["minimum"]),
                            max_value=int(field["maximum"]),
                            value=int(field["default"]),
                            step=int(field["step"]),
                            format="%d",
                        )
                    else:
                        values[field["name"]] = st.number_input(
                            field["name"],
                            min_value=float(field["minimum"]),
                            max_value=float(field["maximum"]),
                            value=float(field["default"]),
                            step=float(field["step"]),
                            format="%.2f",
                        )
        submitted = st.form_submit_button("Jalankan prediksi", type="primary", use_container_width=True)

    if submitted:
        try:
            input_df = pd.DataFrame([values])
            predictions, metadata = predict_records(dataset, model_type, input_df)
            st.success("Prediksi berhasil dilakukan.")
            st.subheader("Hasil klasifikasi")
            st.metric("Kelas hasil prediksi", predictions.iloc[0]["predicted_class"])
            if "model_score_percent" in predictions.columns:
                st.metric("Skor keluaran tertinggi model", f"{predictions.iloc[0]['model_score_percent']:.2f}%")
            st.caption("Skor ini berasal dari keluaran `predict_proba`. Nilai tersebut bukan probabilitas klinis terkalibrasi dan tidak menunjukkan kepastian diagnosis.")
            with st.expander("Rincian model yang digunakan"):
                st.json({k: v for k, v in metadata.items() if k not in {"model_path"}})
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.info("Buka menu **Pelatihan Model** dan latih model terlebih dahulu.")
        except Exception as exc:
            st.error(f"Proses prediksi gagal: {exc}")

    if dataset == "sleep_lifestyle":
        st.warning("Dataset Kesehatan dan Gaya Hidup Tidur bersifat sintetis dan memiliki profil berulang. Prediksi Sleep Apnea hanya untuk demonstrasi akademik, bukan untuk mendeteksi penyakit pada pasien nyata.")
    else:
        st.info("Model Onidra mengelompokkan kategori insomnia berdasarkan pola survei pada dataset. Hasil prediksi bukan diagnosis medis.")


def render_batch_prediction():
    st.header("Prediksi banyak data dari berkas CSV")
    dataset_display = st.selectbox("Pilih dataset" , list(DATASET_OPTIONS.keys()), key="batch_dataset")
    dataset = DATASET_OPTIONS[dataset_display]
    model_display = st.selectbox("Pilih model klasifikasi" , list(MODEL_OPTIONS.keys()), key="batch_model")
    model_type = MODEL_OPTIONS[model_display]

    try:
        template = input_template(dataset)
    except Exception as exc:
        st.error(f"Tidak dapat membuat templat masukan: {exc}")
        return

    st.download_button(
        "⬇️ Unduh templat CSV",
        data=template.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"template_input_{dataset}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.caption("Isi satu baris untuk setiap responden baru. Jangan sertakan kolom target atau label. Kolom tambahan seperti ID akan diabaikan.")
    uploaded = st.file_uploader("Unggah berkas CSV berisi data baru", type=["csv"], key="batch_upload")

    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded, keep_default_na=False)
            st.write(f"Jumlah baris data yang terdeteksi: **{len(batch):,}**")
            st.dataframe(batch.head(10), use_container_width=True, hide_index=True)
            if st.button("Prediksi semua baris", type="primary", use_container_width=True):
                predictions, metadata = predict_records(dataset, model_type, batch)
                combined = batch.reset_index(drop=True).copy()
                for column in predictions.columns:
                    combined[column] = predictions[column].values
                st.success(f"Prediksi selesai untuk {metadata['rows_predicted']:,} baris data.")
                st.dataframe(combined, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇️ Unduh hasil prediksi CSV",
                    data=combined.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"hasil_prediksi_{dataset}_{model_type}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                with st.expander("Rincian proses prediksi"):
                    st.json({k: v for k, v in metadata.items() if k != "model_path"})
        except Exception as exc:
            st.error(f"Berkas tidak dapat dibaca: {exc}")

    if dataset == "sleep_lifestyle":
        st.warning("Dataset ini bersifat sintetis dan memiliki profil berulang. Hasil prediksi Sleep Apnea hanya digunakan untuk demonstrasi algoritma.")


with st.sidebar:
    st.title("Menu navigasi")
    page = st.radio(
        "Pilih menu",
        ["Ringkasan", "Pelatihan Model", "Prediksi Manual", "Prediksi CSV"],
    )
    st.divider()
    st.caption("Proyek akademik · KNN dan Algoritma Genetika")

if page == "Ringkasan":
    render_dashboard()
elif page == "Pelatihan Model":
    render_training()
elif page == "Prediksi Manual":
    render_manual_prediction()
else:
    render_batch_prediction()
