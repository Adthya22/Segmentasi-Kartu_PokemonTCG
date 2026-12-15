# Segmentasi Kartu Pokémon TCG (K-Means)

Aplikasi web untuk tugas besar Machine Learning. Pengguna memasukkan atribut kartu (HP, retreat cost, generasi, subtype), lalu aplikasi menampilkan segmen kartu hasil K-Means (K=7) dan kartu lain yang mirip.

- Backend: FastAPI (`app/main.py`), memuat model `model/kmeans_kartu.joblib`
- Frontend: Vue 3 (`app/static/index.html`)
- Data: Kaggle, *Pokemon TCG All Cards 1999-2023* (adampq). Hanya untuk keperluan akademik, file CSV tidak disertakan di repo ini.

## Menjalankan
```
pip install -r requirements.txt
uvicorn app.main:app --reload

atau 
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.main:app --reload

Buka http://127.0.0.1:8000

## Melatih ulang model
Taruh CSV dari Kaggle di folder `data/`, lalu:
```
python train.py "data/pokemon-tcg-data-master 1999-2023.csv"
```
Jika muncul peringatan versi scikit-learn saat memuat model, jalankan perintah di atas agar model dibuat ulang dengan versi di komputermu.

## Endpoint
- `GET /meta`: daftar subtype dan profil segmen
- `POST /predict`: body `{"hp": 70, "retreat_cost": 1, "generation": 1, "subtypes": ["Basic"]}`
