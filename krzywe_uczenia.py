"""Jednorazowo generuje krzywe uczenia siedmiu wariantów WasteNet."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from eksperymenty import ROOT, WARIANTY, przeprowadz, wczytaj_cechy


def zapisz_wykres(wariant, historia, folder):
    epoki = [w["epoka"] for w in historia]
    fig, osie = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    fig.suptitle(wariant.replace("_", " "), fontsize=15)
    for ax, klucz, opis in zip(osie, ("strata_{}", "accuracy_{}_pct"),
                               ("Strata (entropia krzyżowa)", "Skuteczność (%)")):
        for zbior, etykieta, kolor in (("train", "Trening", "#20558a"),
                                        ("valid", "Walidacja", "#b94c21")):
            ax.plot(epoki, [w[klucz.format(zbior)] for w in historia],
                    label=etykieta, color=kolor, linewidth=1.8)
        ax.set(xlabel="Epoka", ylabel=opis, xlim=(1, epoki[-1]))
        ax.grid(alpha=0.2)
        ax.legend()
    osie[0].set_ylim(bottom=0)
    osie[1].set_ylim(0, 100)
    fig.savefig(folder / f"{wariant}.png", dpi=160)
    plt.close(fig)


def generuj_krzywe():
    torch.set_num_threads(1)
    dane = ROOT / "Waste-Classification-1"
    folder = ROOT / "wyniki_eksperymentow" / "krzywe_uczenia"
    folder.mkdir(parents=True, exist_ok=True)
    klasy = sorted(p.name for p in (dane / "train").iterdir() if p.is_dir())
    train = wczytaj_cechy(dane / "train", klasy, z_hog=True)
    valid = wczytaj_cechy(dane / "valid", klasy, z_hog=True)
    for wariant in WARIANTY[1:]:
        historia = []
        przeprowadz(wariant, train, valid, klasy, epoki=60, seed=42, historia=historia)
        zapisz_wykres(wariant, historia, folder)
        with (folder / f"{wariant}.csv").open("w", encoding="utf-8", newline="") as plik:
            writer = csv.DictWriter(plik, fieldnames=historia[0].keys())
            writer.writeheader()
            writer.writerows(historia)
        print(f"Zapisano {wariant}.png i historię epok.", flush=True)


# Odkomentuj obie linie, aby ponownie wygenerować wykresy.
# if __name__ == "__main__":
#     generuj_krzywe()
