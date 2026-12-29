
# ============================================================
# 26. ABOUT PROJECT
# ============================================================

elif page == "Tentang Proyek":

    st.title("Tentang Proyek")

    st.markdown(
        """
        Halaman ini menjelaskan latar belakang, tujuan, dataset,
        pendekatan eksperimen, serta teknologi yang digunakan
        dalam pengembangan aplikasi **Hotel Cancellation Analytics**.
        """
    )

    st.markdown("---")

    # --------------------------------------------------------
    # 1. PROJECT OVERVIEW
    # --------------------------------------------------------

    st.header("1. Gambaran Umum Penelitian")

    st.markdown(
        """
        Pembatalan reservasi merupakan salah satu permasalahan
        dalam operasional industri perhotelan. Pembatalan dapat
        memengaruhi perencanaan kapasitas kamar, pengelolaan
        ketersediaan kamar, serta potensi pendapatan hotel.

        Penelitian ini menerapkan pendekatan *machine learning*
        untuk mengklasifikasikan apakah suatu reservasi hotel
        berpotensi dibatalkan atau tidak berdasarkan karakteristik
        pemesanan dan informasi reservasi.

        Penelitian berfokus pada perbandingan dua pendekatan
        pembelajaran mesin, yaitu **Feedforward Neural Network (FNN)**
        dan **TabNet**. Selain membandingkan performa klasifikasi,
        penelitian juga menggunakan **SHAP (SHapley Additive
        exPlanations)** untuk membantu menjelaskan kontribusi
        fitur terhadap prediksi model FNN.
        """
    )

    st.markdown("---")

    # --------------------------------------------------------
    # 2. RESEARCH OBJECTIVES
    # --------------------------------------------------------

    st.header("2. Tujuan Penelitian")

    st.markdown(
        """
        Penelitian ini memiliki beberapa tujuan utama:

        1. Membangun model klasifikasi untuk memprediksi
           pembatalan reservasi hotel berdasarkan karakteristik
           data pemesanan.

        2. Menerapkan Feedforward Neural Network (FNN) dan
           TabNet sebagai dua model yang dibandingkan.

        3. Mengevaluasi dan membandingkan performa kedua model
           menggunakan metrik klasifikasi pada data pengujian.

        4. Menggunakan SHAP untuk mengidentifikasi fitur yang
           memiliki kontribusi terhadap output prediksi FNN.

        5. Mengimplementasikan model terlatih ke dalam aplikasi
           berbasis web agar prediksi dan hasil eksperimen
           dapat diakses secara interaktif.
        """
    )

    st.markdown("---")

    # --------------------------------------------------------
    # 3. DATASET DESCRIPTION
    # --------------------------------------------------------

    st.header("3. Dataset Penelitian")

    st.markdown(
        """
        Penelitian menggunakan **Hotel Booking Demand Dataset**
        yang tersedia melalui Kaggle.

        Dataset berisi informasi reservasi hotel yang dapat
        digunakan untuk mempelajari pola pembatalan pemesanan.
        Informasi di dalamnya mencakup karakteristik waktu
        pemesanan, lama menginap, jumlah tamu, tipe pelanggan,
        kanal distribusi, jenis deposit, serta karakteristik
        reservasi lainnya.

        **Sumber dataset:**
        """
    )

    st.markdown(
        "[Hotel Booking Demand Dataset – Kaggle]"
        "(https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)"
    )

    st.markdown("**Variabel target: `is_canceled`**")

    target_col1, target_col2 = st.columns(2)

    with target_col1:
        st.metric("Class 0", "Not Canceled")

    with target_col2:
        st.metric("Class 1", "Canceled")

    st.info(
        """
        Kolom `is_canceled` merupakan label yang ingin diprediksi.
        Kolom ini tidak digunakan sebagai fitur masukan model.
        Apabila tersedia pada file CSV yang diunggah, kolom tersebut
        dipisahkan sebagai label aktual untuk keperluan evaluasi.
        """
    )

    st.markdown("---")

    # --------------------------------------------------------
    # 4. DATA PREPROCESSING
    # --------------------------------------------------------

    st.header("4. Tahapan Pengolahan Data")

    st.markdown(
        """
        Sebelum digunakan oleh model, data melalui tahapan
        pengolahan untuk memastikan format dan struktur fitur
        sesuai dengan kebutuhan eksperimen.

        Tahapan pengolahan data meliputi:

        1. **Data Preparation**  
           Memuat dataset dan memeriksa struktur, tipe data,
           serta kelengkapan informasi.

        2. **Data Cleaning**  
           Menangani permasalahan kualitas data sesuai
           prosedur preprocessing pada eksperimen.

        3. **Feature Selection**  
           Memisahkan variabel target dari fitur masukan.
           Kolom `reservation_status` dan
           `reservation_status_date` tidak digunakan sebagai
           fitur karena berkaitan langsung dengan status
           akhir reservasi dan berpotensi menyebabkan
           *data leakage*.

        4. **Feature Preprocessing**  
           Memproses fitur numerik dan kategorikal menggunakan
           preprocessor yang telah dilatih pada data training.

        5. **Model Training and Evaluation**  
           Melatih FNN dan TabNet, kemudian mengevaluasi
           performanya menggunakan data pengujian.
        """
    )

    st.warning(
        """
        Aplikasi tidak melakukan fitting ulang terhadap preprocessor.
        Data masukan diproses menggunakan `preprocessor.transform()`
        agar representasi fitur tetap mengikuti preprocessing
        yang digunakan saat pelatihan model.
        """
    )

    st.markdown("---")

    # --------------------------------------------------------
    # 5. MACHINE LEARNING MODELS
    # --------------------------------------------------------

    st.header("5. Model Machine Learning")

    model_col1, model_col2 = st.columns(2)

    with model_col1:
        st.subheader("Feedforward Neural Network (FNN)")

        st.markdown(
            """
            FNN merupakan arsitektur jaringan saraf tiruan
            yang memproses informasi secara berurutan dari
            lapisan input menuju lapisan output melalui
            lapisan tersembunyi.

            Dalam penelitian ini, FNN digunakan untuk
            mempelajari hubungan antara karakteristik
            reservasi dan kemungkinan pembatalan.
            """
        )

    with model_col2:
        st.subheader("TabNet")

        st.markdown(
            """
            TabNet merupakan arsitektur deep learning
            yang dirancang untuk data tabular. Model ini
            menggunakan mekanisme *sequential attention*
            untuk menentukan fitur yang digunakan pada
            tahapan pengambilan keputusan.

            Dalam penelitian ini, TabNet digunakan sebagai
            model pembanding terhadap FNN.
            """
        )

    st.markdown(
        """
        Kedua model menggunakan data dan tahapan preprocessing
        yang disesuaikan dengan eksperimen. Perbandingan performa
        dilakukan berdasarkan hasil evaluasi pada data pengujian.
        """
    )

    st.markdown("---")

    # --------------------------------------------------------
    # 6. MODEL EVALUATION
    # --------------------------------------------------------

    st.header("6. Evaluasi Model")

    st.markdown(
        """
        Evaluasi dilakukan untuk mengetahui kemampuan model
        dalam mengklasifikasikan reservasi ke dalam kelas
        *Canceled* dan *Not Canceled*.
        """
    )

    metric_data = {
        "Metrik": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC",
            "PR-AUC"
        ],
        "Penjelasan": [
            "Proporsi seluruh prediksi yang benar.",
            "Ketepatan prediksi pada kelas positif.",
            "Kemampuan model menemukan data kelas positif.",
            "Rata-rata harmonis antara precision dan recall.",
            "Kemampuan model membedakan dua kelas pada berbagai threshold.",
            "Average Precision yang merangkum performa precision-recall."
        ]
    }

    st.dataframe(
        pd.DataFrame(metric_data),
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        """
        Selain metrik tersebut, evaluasi juga ditampilkan
        menggunakan **Confusion Matrix** dan **Classification Report**
        untuk memberikan gambaran lebih terperinci mengenai
        hasil klasifikasi setiap kelas.
        """
    )

    st.markdown("---")

    # --------------------------------------------------------
    # 7. EXPLAINABLE AI
    # --------------------------------------------------------

    st.header("7. Explainable Artificial Intelligence (SHAP)")

    st.markdown(
        """
        Penelitian ini menggunakan **SHAP (SHapley Additive
        exPlanations)** sebagai pendekatan Explainable AI.

        SHAP digunakan untuk menganalisis kontribusi fitur
        terhadap output prediksi model Feedforward Neural Network.
        Analisis ini membantu menunjukkan fitur mana yang
        memberikan kontribusi relatif lebih besar atau lebih
        kecil terhadap prediksi model.

        Hasil interpretasi ditampilkan melalui:

        - **SHAP Summary Plot:** Menampilkan distribusi kontribusi
          fitur terhadap output prediksi.
        - **Mean Absolute SHAP:** Menampilkan tingkat kepentingan
          fitur berdasarkan rata-rata nilai absolut SHAP.
        """
    )

    st.info(
        """
        Batas interpretasi: SHAP pada implementasi penelitian ini
        digunakan untuk menjelaskan FNN. Hasil SHAP tidak digunakan
        untuk menyatakan bahwa model TabNet telah dijelaskan
        menggunakan SHAP.
        """
    )

    st.markdown("---")

    # --------------------------------------------------------
    # 8. APPLICATION FEATURES
    # --------------------------------------------------------

    st.header("8. Fitur Aplikasi")

    feature_data = {
        "Fitur": [
            "Dashboard",
            "Prediksi Reservasi",
            "Prediksi Batch CSV",
            "Perbandingan Model",
            "Explainable AI (SHAP)",
            "Tentang Proyek"
        ],
        "Deskripsi": [
            "Menampilkan ringkasan dataset, hasil eksperimen, dan visualisasi.",
            "Melakukan prediksi pembatalan untuk satu data reservasi.",
            "Melakukan prediksi terhadap beberapa reservasi melalui file CSV.",
            "Menampilkan perbandingan performa FNN dan TabNet.",
            "Menampilkan interpretasi kontribusi fitur terhadap prediksi FNN.",
            "Menjelaskan tujuan, dataset, metode, dan implementasi penelitian."
        ]
    }

    st.dataframe(
        pd.DataFrame(feature_data),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # --------------------------------------------------------
    # 9. SYSTEM LIMITATIONS
    # --------------------------------------------------------

    st.header("9. Batasan Sistem")

    st.markdown(
        """
        Beberapa batasan implementasi aplikasi ini adalah:

        1. Prediksi bergantung pada model dan artefak preprocessing
           yang dihasilkan dari eksperimen penelitian.

        2. Hasil prediksi merupakan estimasi berdasarkan pola
           yang dipelajari model, bukan kepastian bahwa reservasi
           akan dibatalkan atau tidak.

        3. Kualitas prediksi dipengaruhi oleh kesesuaian data
           masukan dengan fitur dan karakteristik data pelatihan.

        4. Evaluasi metrik hanya dapat dilakukan apabila file
           yang diunggah memiliki label aktual `is_canceled`.

        5. Interpretasi SHAP yang disediakan pada aplikasi
           ini terbatas pada model FNN.
        """
    )

    st.markdown("---")

    # --------------------------------------------------------
    # 10. TECHNICAL INFORMATION
    # --------------------------------------------------------

    st.header("10. Informasi Teknis Model")

    info_col1, info_col2, info_col3 = st.columns(3)

    info_col1.metric(
        "Raw Input Features",
        len(metadata["raw_feature_columns"])
    )

    info_col2.metric(
        "Transformed Features",
        metadata["transformed_feature_count"]
    )

    info_col3.metric(
        "Classification Models",
        "2"
    )

    st.markdown("**Konfigurasi model dan data:**")

    technical_info = {
        "Informasi": [
            "Dataset",
            "Target Variable",
            "Target Classes",
            "Model 1",
            "Model 2",
            "Preprocessing",
            "Explainability",
            "Decision Threshold"
        ],
        "Nilai": [
            "Hotel Booking Demand",
            TARGET,
            "0 = Not Canceled; 1 = Canceled",
            "Feedforward Neural Network",
            "TabNet",
            "Fitted training preprocessor",
            "SHAP untuk FNN",
            f"{metadata['threshold']:.4f}"
        ]
    }

    st.dataframe(
        pd.DataFrame(technical_info),
        use_container_width=True,
        hide_index=True
    )

    with st.expander("Lihat Daftar Fitur Masukan Model"):

        st.markdown(
            f"Jumlah fitur mentah yang digunakan: "
            f"**{len(metadata['raw_feature_columns'])} fitur**."
        )

        st.markdown("**Fitur numerik:**")

        st.write(metadata["numeric_columns"])

        st.markdown("**Fitur kategorikal:**")

        st.write(metadata["categorical_columns"])

    with st.expander("Lihat Metadata Eksperimen"):

        st.json(metadata)

    st.markdown("---")

    # --------------------------------------------------------
    # 11. DATASET SOURCE
    # --------------------------------------------------------

    st.header("11. Sumber dan Referensi Dataset")

    st.markdown(
        """
        **Hotel Booking Demand Dataset**

        Sumber: Kaggle

        Dataset digunakan sebagai sumber data penelitian
        untuk eksperimen klasifikasi pembatalan reservasi hotel.
        """
    )

    st.link_button(
        "Buka Dataset di Kaggle",
        "https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand",
        use_container_width=True
    )

    st.caption(
        "Hotel Cancellation Analytics | "
        "Feedforward Neural Network | TabNet | Explainable AI"
    )
</>
