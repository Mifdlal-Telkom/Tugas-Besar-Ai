from __future__ import annotations

import argparse

from src.eda import run_eda
from src.experiment import run_all


def parse_args():
    parser = argparse.ArgumentParser(
        description="Eksperimen KNN dan Algoritma Genetika untuk klasifikasi insomnia dan gangguan tidur berdasarkan dua dataset."
    )
    parser.add_argument(
        "--dataset",
        choices=["insomnia", "sleep_lifestyle", "all"],
        default="all",
        help="Pilih dataset yang akan dijalankan. Gunakan all untuk menjalankan keduanya.",
    )
    parser.add_argument("--eda-only", action="store_true", help="Jalankan analisis eksplorasi data saja tanpa pelatihan model.")
    parser.add_argument("--population", type=int, default=8, help="Jumlah individu dalam populasi Algoritma Genetika.")
    parser.add_argument("--generations", type=int, default=4, help="Jumlah generasi Algoritma Genetika.")
    parser.add_argument("--ga-cv", type=int, default=3, help="Jumlah lipatan validasi silang untuk menghitung fitness GA.")
    return parser.parse_args()


def main():
    args = parse_args()
    datasets = (
        ["insomnia", "sleep_lifestyle"]
        if args.dataset == "all"
        else [args.dataset]
    )

    if args.eda_only:
        for dataset in datasets:
            run_eda(dataset)
        return

    run_all(
        datasets=datasets,
        population_size=args.population,
        generations=args.generations,
        ga_cv_splits=args.ga_cv,
    )


if __name__ == "__main__":
    main()
