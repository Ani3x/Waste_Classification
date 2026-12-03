"""Trenuje wariant WasteNet o rozmiarze około 1 MB lub 3 MB."""

import argparse
import csv

import torch

from eksperymenty import ROOT, przeprowadz, wczytaj_cechy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rozmiar-mb", type=int, choices=(1, 3), default=1)
    args = parser.parse_args()
    wariant = "model_mutant_3mb" if args.rozmiar_mb == 3 else "model_mutant"
    torch.set_num_threads(1)
    dane = ROOT / "Waste-Classification-1"
    folder = ROOT / "wyniki_eksperymentow" / wariant
    folder.mkdir(parents=True, exist_ok=True)
    klasy = sorted(p.name for p in (dane / "train").iterdir() if p.is_dir())
    print("Ekstrakcja 63 cech dla zbiorów train i valid…", flush=True)
    train = wczytaj_cechy(dane / "train", klasy)
    valid = wczytaj_cechy(dane / "valid", klasy)

    print(f"Trening {wariant}: 60 epok, seed 42.", flush=True)
    wynik = przeprowadz(wariant, train, valid, klasy, epoki=60, seed=42, folder=folder)
    wynik["rozmiar_pliku_B"] = (folder / f"{wariant}.pth").stat().st_size
    with (folder / "wynik.csv").open("w", newline="", encoding="utf-8") as plik:
        zapis = csv.DictWriter(plik, fieldnames=wynik.keys())
        zapis.writeheader()
        zapis.writerow(wynik)
    print(f"Walidacja: {wynik['accuracy_valid_pct']:.2f}%, "
          f"parametry: {wynik['parametry']}, plik: {wynik['rozmiar_pliku_B']} B")


if __name__ == "__main__":
    main()
