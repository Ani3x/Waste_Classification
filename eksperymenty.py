"""Porównanie wariantów WasteNet na wspólnych zbiorach train i valid."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import WasteNet
from przerabianko import extract_features


# Indeksy odpowiadają kolejności w przerabianko.extract_features.
POMIJANE = {
    "bez_zwartosci": [61],
    "bez_proporcji": [62],
    "bez_tekstury_lbp": list(range(51, 61)),
}
WARIANTY_HOG = ("standaryzacja_hog", "standaryzacja_hog_szerszy_50")
WARIANTY = ["bazowy", "szerszy_50", "standaryzacja", *POMIJANE, *WARIANTY_HOG]
ROOT = Path(__file__).resolve().parent


def wczytaj_cechy(folder, klasy, z_hog=False):
    liczba_cech = 99 if z_hog else 63
    cechy, etykiety = [], []
    for numer, klasa in enumerate(klasy):
        obrazy = sorted((folder / klasa).glob("*.jpg"))
        if not obrazy:
            raise ValueError(f"Brak zdjęć JPG w {folder / klasa}")
        for obraz in obrazy:
            wektor = extract_features(str(obraz), z_hog=z_hog)
            if wektor is None or wektor.shape != (liczba_cech,):
                raise ValueError(f"Nie udało się odczytać {liczba_cech} cech z {obraz}")
            cechy.append(wektor)
            etykiety.append(numer)
    return torch.stack(cechy), torch.tensor(etykiety)


def zbuduj_model(wariant, wejscia, liczba_klas):
    szerokosci = {
        "szerszy_50": (96, 192, 96, 24),
        "standaryzacja_hog_szerszy_50": (96, 192, 96, 24),
        "model_mutant": (228, 456, 228, 114),
        "model_mutant_3mb": (400, 800, 400, 200),
    }
    if wariant in szerokosci:
        a, b, c, d = szerokosci[wariant]
        return nn.Sequential(
            nn.Linear(wejscia, a), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(a, b), nn.ReLU(),
            nn.Linear(b, c), nn.Dropout(0.2), nn.ReLU(),
            nn.Linear(c, d), nn.ReLU(), nn.Linear(d, liczba_klas),
        )
    return WasteNet(wejscia, liczba_klas)


def przeprowadz(wariant, train, valid, klasy, epoki, seed, folder=None, historia=None):
    liczba_cech = 99 if wariant in WARIANTY_HOG else 63
    indeksy = [i for i in range(liczba_cech) if i not in POMIJANE.get(wariant, [])]
    x_train, y_train = train[0][:, indeksy], train[1]
    x_valid, y_valid = valid[0][:, indeksy], valid[1]
    srednia = torch.zeros(len(indeksy))
    skala = torch.ones(len(indeksy))
    if wariant in ("standaryzacja", "model_mutant", "model_mutant_3mb", *WARIANTY_HOG):
        srednia = x_train.mean(dim=0)
        odchylenie = x_train.std(dim=0, unbiased=False)
        skala = torch.where(odchylenie > 0, odchylenie, skala)

    torch.manual_seed(seed)
    model = zbuduj_model(wariant, len(indeksy), len(klasy))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    strata = nn.CrossEntropyLoss()
    # Osobny generator zapewnia ten sam porządek próbek także dla szerszej sieci.
    x_train = (x_train - srednia) / skala
    x_valid = (x_valid - srednia) / skala
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    for epoka in range(1, epoki + 1):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = strata(model(x), y)
            loss.backward()
            optimizer.step()
        if historia is not None:
            model.eval()
            wpis = {"epoka": epoka}
            with torch.inference_mode():
                for zbior, x, y in (("train", x_train, y_train), ("valid", x_valid, y_valid)):
                    logits = model(x)
                    wpis[f"strata_{zbior}"] = strata(logits, y).item()
                    trafienia = (logits.argmax(dim=1) == y).sum().item()
                    wpis[f"accuracy_{zbior}_pct"] = 100 * trafienia / len(y)
            historia.append(wpis)

    model.eval()
    with torch.inference_mode():
        pred = model(x_valid).argmax(dim=1)
        poprawne = (pred == y_valid).sum().item()
    if folder is not None:
        torch.save({
            "wariant": wariant, "state_dict": model.state_dict(), "klasy": klasy,
            "indeksy": indeksy, "srednia": srednia, "skala": skala,
            "seed": seed, "epoki": epoki, "z_hog": wariant in WARIANTY_HOG,
        }, folder / f"{wariant}.pth")
    return {
        "wariant": wariant, "seed": seed, "epoki": epoki, "cechy": len(indeksy),
        "parametry": sum(p.numel() for p in model.parameters()),
        "poprawne_valid": poprawne, "liczba_valid": len(y_valid),
        "accuracy_valid_pct": 100 * poprawne / len(y_valid),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warianty", choices=WARIANTY[1:], nargs="+", default=WARIANTY[1:],
                        help="Wybrane warianty. Bazowy jest zawsze trenowany do porównania.")
    parser.add_argument("--epoki", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dane", type=Path, default=ROOT / "Waste-Classification-1")
    parser.add_argument("--wyniki", type=Path, default=ROOT / "wyniki_eksperymentow")
    args = parser.parse_args()
    if args.epoki < 1:
        parser.error("--epoki musi być liczbą dodatnią")

    torch.set_num_threads(1)
    klasy = sorted(p.name for p in (args.dane / "train").iterdir() if p.is_dir())
    print("Ekstrakcja cech ze zbiorów train i valid…", flush=True)
    z_hog = any(w in WARIANTY_HOG for w in args.warianty)
    train = wczytaj_cechy(args.dane / "train", klasy, z_hog)
    valid = wczytaj_cechy(args.dane / "valid", klasy, z_hog)
    args.wyniki.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=args.wyniki))
    print(f"Wyniki: {folder}", flush=True)
    with (folder / "porownanie.csv").open("w", newline="", encoding="utf-8") as plik:
        for wariant in dict.fromkeys(["bazowy", *args.warianty]):
            wynik = przeprowadz(wariant, train, valid, klasy, args.epoki, args.seed, folder)
            accuracy = wynik["accuracy_valid_pct"]
            if wariant == "bazowy":
                baza = accuracy
                zapis = csv.DictWriter(plik, fieldnames=[*wynik, "roznica_pp"])
                zapis.writeheader()
            wynik["roznica_pp"] = accuracy - baza
            zapis.writerow(wynik)
            plik.flush()
            print(f"{wariant}: {accuracy:.2f}% ({accuracy - baza:+.2f} p.p.)", flush=True)


if __name__ == "__main__":
    main()
