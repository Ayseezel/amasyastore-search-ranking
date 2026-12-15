# amasyastore-search-ranking
[02:23, 29.10.2026] Ezel: # ==============================================================================
# TEKNIK BILIMLER AUSTORE - 0.705+ TITAN 5-FOLD KONSENSUS (MASTER SAMPIYON)
# Katilimci: Ezel (Ayse Ezel Sari) & Antigravity Master Upgrade
# ==============================================================================
# GUNCELLEMELER:
# 1. 3-Fold yerine 5-FOLD (%80 Egitim Verisi Kapsami, Cok Daha Dusuk Varyans)
# 2. 4 Modelin Tumu Korundu (Zirve, Surg, Catb, Tita)
# 3. Titan Borda Konsensusu Korundu (W1=0.45, W2=0.25, W3=0.18, W4=0.12)
# 4. TERIM FIYAT ISTATISTIKLERI DUCKDB ILE GLOBAL HESAPLANDI (Chunk Hatasi Sifirlandi!)
# 5. Terim-Urun Gosterim Payi (tp_gosterim_pay) Eklendi
# ==============================================================================
import os
import sy…
[02:39, 29.10.2026] Ezel: # ==============================================================================
# AMASYASTORE - TITAN DORTLU KONSENSUS v3 (duzeltilmis + hizlandirilmis)
# ==============================================================================
import os, glob, gc
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

# ------------------------------------------------------------------------------
# 0. BAYRAKLAR
# ------------------------------------------------------------------------------
USE_FIX_1_GLOBAL_STATS  = True   # term/kategori fiyat istatistikleri egitim+test'ten bir kez
USE_FIX_2_FILLNA_FIX    = True   # katalog/fiyat kaynakli kolonlarda NaN kalsin
USE_FIX_3_GROUP_MUSTERI = True   # GroupKFold groups = musteri_id
USE_FIX_4_CUSTOM_OBJECT = True   # pozitif oturum filtresi + hizli oturum-AUC feval
USE_FIX_5_GRID_BLEND    = True   # OOF uzerinden gorev ve Borda agirlik taramasi

FAST_MODE   = False   # True: %35 musteri, 3 fold, 400 tur tavani (hizli deneme)
N_SPLITS    = 3 
MAX_ROUNDS  = 400 if FAST_MODE else 1500
ES_ROUNDS   = 50 if FAST_MODE else 100
FAST_FRAC   = 0.35

# ------------------------------------------------------------------------------
# 1. ORTAM
# ------------------------------------------------------------------------------
KAGGLE_INPUT = "/kaggle/input"
DATA_DIR = "."
if os.path.exists(KAGGLE_INPUT):
    matches = glob.glob(f"{KAGGLE_INPUT}/**/egitim.parquet", recursive=True)
    if matches:
        DATA_DIR = os.path.dirname(matches[0])
else:
    local_path = r"c:\Users\osena\123456"
    if os.path.exists(local_path):
        DATA_DIR = local_path

CACHE_DIR = "cache"
_GLOBAL_MEM_CACHE = {}
os.makedirs(CACHE_DIR, exist_ok=True)
print(f"[BILGI] Veri Kaynak Dizini: {DATA_DIR}")


def find_data_file(filename, subfolder=""):
    if subfolder:
        p1 = os.path.join(DATA_DIR, subfolder, filename)
        if os.path.exists(p1): return p1
    p2 = os.path.join(DATA_DIR, filename)
    if os.path.exists(p2): return p2
    if subfolder:
        p3 = os.path.join(subfolder, filename)
        if os.path.exists(p3): return p3
    if os.path.exists(filename): return filename
    if os.path.exists(KAGGLE_INPUT):
        m = glob.glob(f"{KAGGLE_INPUT}/**/{filename}", recursive=True)
        if m: return m[0]
    m = glob.glob(f"{DATA_DIR}/**/{filename}", recursive=True)
    if m: return m[0]
    return os.path.join(DATA_DIR, subfolder or "", filename)


def ensure_cache_dir():
    os.makedirs(CACHE_DIR, exist_ok=True)


# ------------------------------------------------------------------------------
# 2. HIZLI VEKTORIZE OTURUM-AUC (feval + OOF skorlama icin)
# ------------------------------------------------------------------------------
class FastSessAUC:
    """Oturum bazli ortalama AUC. Hem pozitif hem negatif iceren oturumlar.
    Fold basinda bir kez hazirlanir, sonra her cagri sadece lexsort + bincount."""
    def _init_(self, codes, labels):
        codes = np.asarray(codes)
        labels = np.asarray(labels, dtype=np.float64)
        _, inv_all = np.unique(codes, return_inverse=True)
        cnt = np.bincount(inv_all)
        pos = np.bincount(inv_all, weights=labels)
        valid = (pos > 0) & (pos < cnt)
        keep = valid[inv_all]
        self.idx = np.flatnonzero(keep)
        _, self.inv = np.unique(inv_all[keep], return_inverse=True)
        self.labels = labels[keep]
        self.n = int(valid.sum())
        if self.n > 0:
            self.cnt = np.bincount(self.inv).astype(np.float64)
            self.pos = np.bincount(self.inv, weights=self.labels)
            self.neg = self.cnt - self.pos
            self.start = (np.cumsum(self.cnt) - self.cnt).astype(np.int64)

    def _call_(self, preds):
        if self.n == 0:
            return 0.5
        p = np.asarray(preds)[self.idx]
        order = np.lexsort((p, self.inv))
        ranks = np.empty(len(p), dtype=np.float64)
        ranks[order] = np.arange(len(p)) - self.start[self.inv[order]] + 1
        prs = np.bincount(self.inv, weights=ranks * self.labels, minlength=self.n)
        auc = (prs - self.pos * (self.pos + 1) / 2.0) / (self.pos * self.neg)
        return float(auc.mean())


def make_feval(ev):
    def _f(preds, dataset):
        return 'sess_auc', ev(preds), True
    return _f


def session_ranks(pred, codes):
    return pd.Series(pred).groupby(codes).rank(pct=True).values.astype(np.float32)


# ------------------------------------------------------------------------------
# 3. ON ISLEME / ONBELLEKLER
# ------------------------------------------------------------------------------
def get_global_price_term_stats(force_compute=False) -> pd.DataFrame:
    ensure_cache_dir()
    cache_path = os.path.join(CACHE_DIR, "global_price_term_stats.parquet")
    if os.path.exists(cache_path) and not force_compute:
        return pd.read_parquet(cache_path)
    tr_p = find_data_file("egitim.parquet"); te_p = find_data_file("test.parquet")
    fiyat_path = find_data_file("fiyat_puan.parquet", "urun")
    if os.path.exists(tr_p) and os.path.exists(te_p) and os.path.exists(fiyat_path):
        print("[KRITIK] Global terim fiyat istatistikleri hesaplaniyor...")
        import duckdb
        con = duckdb.connect()
        con.execute("PRAGMA memory_limit = '6GB'")
        con.execute(f"CREATE OR REPLACE TABLE all_inter AS SELECT urun_id, arama_terimi FROM '{tr_p}' UNION SELECT urun_id, arama_terimi FROM '{te_p}'")
        con.execute(f"""
            CREATE OR REPLACE TABLE latest_fiyat AS
            SELECT urun_id, satis_fiyati FROM (
                SELECT urun_id, satis_fiyati, ROW_NUMBER() OVER (PARTITION BY urun_id ORDER BY guncelleme_tarihi DESC) rn
                FROM '{fiyat_path}') WHERE rn = 1""")
        res = con.execute("""
            SELECT a.arama_terimi,
                   MEDIAN(f.satis_fiyati) AS terim_medyan_fiyat,
                   AVG(f.satis_fiyati) AS terim_mean_fiyat,
                   STDDEV_POP(f.satis_fiyati) AS terim_std_fiyat
            FROM all_inter a LEFT JOIN latest_fiyat f ON a.urun_id = f.urun_id
            GROUP BY a.arama_terimi""").fetchdf()
        res.to_parquet(cache_path, index=False)
        return res
    return pd.DataFrame()


def get_global_kategori_stats(force_compute=False) -> pd.DataFrame:
    ensure_cache_dir()
    cache_path = os.path.join(CACHE_DIR, "global_kategori_stats.parquet")
    if os.path.exists(cache_path) and not force_compute:
        return pd.read_parquet(cache_path)
    tr_p = find_data_file("egitim.parquet"); te_p = find_data_file("test.parquet")
    bilgi_path = find_data_file("urun_bilgileri.parquet", "urun")
    fiyat_path = find_data_file("fiyat_puan.parquet", "urun")
    if all(os.path.exists(p) for p in [tr_p, te_p, bilgi_path, fiyat_path]):
        print("[KRITIK] Global kategori fiyat istatistikleri hesaplaniyor...")
        import duckdb
        con = duckdb.connect()
        con.execute("PRAGMA memory_limit = '6GB'")
        con.execute(f"CREATE OR REPLACE TABLE all_uruns AS SELECT DISTINCT urun_id FROM '{tr_p}' UNION SELECT DISTINCT urun_id FROM '{te_p}'")
        con.execute(f"""
            CREATE OR REPLACE TABLE latest_fiyat AS
            SELECT urun_id, satis_fiyati FROM (
                SELECT urun_id, satis_fiyati, ROW_NUMBER() OVER (PARTITION BY urun_id ORDER BY guncelleme_tarihi DESC) rn
                FROM '{fiyat_path}') WHERE rn = 1""")
        res = con.execute(f"""
            SELECT u.ana_kategori, MEDIAN(f.satis_fiyati) AS kategori_medyan_fiyat
            FROM '{bilgi_path}' u INNER JOIN all_uruns au ON u.urun_id = au.urun_id
            LEFT JOIN latest_fiyat f ON u.urun_id = f.urun_id
            GROUP BY u.ana_kategori""").fetchdf()
        res.to_parquet(cache_path, index=False)
        return res
    return pd.DataFrame()


def get_product_daily_stats(force_compute=False) -> pd.DataFrame:
    if not force_compute and "urun_daily" in _GLOBAL_MEM_CACHE: return _GLOBAL_MEM_CACHE["urun_daily"]
    ensure_cache_dir()
    cache_path = os.path.join(CACHE_DIR, "urun_daily_stats.parquet")
    if os.path.exists(cache_path) and not force_compute:
        return pd.read_parquet(cache_path)
    site_path = find_data_file("site_gunluk.parquet", "urun")
    if os.path.exists(site_path):
        df_site = pd.read_parquet(site_path, columns=['urun_id', 'tiklama', 'sepet', 'favori', 'siparis'])
        a = df_site.groupby('urun_id').agg({'tiklama': 'sum', 'sepet': 'sum', 'favori': 'sum', 'siparis': 'sum'}).reset_index()
        a.rename(columns={'tiklama': 'urun_site_tiklama', 'sepet': 'urun_site_sepet', 'favori': 'urun_site_favori', 'siparis': 'urun_site_siparis'}, inplace=True)
        del df_site; gc.collect()
    else:
        a = pd.DataFrame(columns=['urun_id', 'urun_site_tiklama', 'urun_site_sepet', 'urun_site_favori', 'urun_site_siparis'])
    arama_path = find_data_file("arama_gunluk.parquet", "urun")
    if os.path.exists(arama_path):
        df_ar = pd.read_parquet(arama_path, columns=['urun_id', 'gosterim', 'tiklama'])
        b = df_ar.groupby('urun_id').agg({'gosterim': 'sum', 'tiklama': 'sum'}).reset_index()
        b.rename(columns={'gosterim': 'urun_arama_gosterim', 'tiklama': 'urun_arama_tiklama'}, inplace=True)
        del df_ar; gc.collect()
    else:
        b = pd.DataFrame(columns=['urun_id', 'urun_arama_gosterim', 'urun_arama_tiklama'])
    m = pd.merge(a, b, on='urun_id', how='outer')
    for c in ['urun_site_tiklama', 'urun_site_sepet', 'urun_site_favori', 'urun_site_siparis', 'urun_arama_gosterim', 'urun_arama_tiklama']:
        if c in m.columns: m[c] = m[c].fillna(0).astype(np.int32)
    m['urun_arama_ctr'] = ((m['urun_arama_tiklama'] + 1.0) / (m['urun_arama_gosterim'] + 20.0)).astype(np.float32)
    m['urun_site_cvr'] = ((m['urun_site_siparis'] + 0.1) / (m['urun_site_tiklama'] + 5.0)).astype(np.float32)
    m['urun_sepet_orani'] = ((m['urun_site_sepet'] + 0.1) / (m['urun_site_tiklama'] + 5.0)).astype(np.float32)
    m['urun_favori_orani'] = ((m['urun_site_favori'] + 0.1) / (m['urun_site_tiklama'] + 5.0)).astype(np.float32)
    m['siparis_sepet_orani'] = (m['urun_site_siparis'] / (m['urun_site_sepet'] + 1.0)).astype(np.float32)
    m['favori_sepet_orani'] = (m['urun_site_favori'] / (m['urun_site_sepet'] + 1.0)).astype(np.float32)
    m['urun_vitrin_makasi'] = (m['urun_arama_ctr'] - m['urun_site_cvr']).astype(np.float32)
    m.to_parquet(cache_path, index=False)
    return m


def get_customer_product_stats(force_compute=False) -> pd.DataFrame:
    if not force_compute and "cust_prod" in _GLOBAL_MEM_CACHE: return _GLOBAL_MEM_CACHE["cust_prod"]
    ensure_cache_dir()
    cache_path = os.path.join(CACHE_DIR, "customer_product_stats.parquet")
    if os.path.exists(cache_path) and not force_compute:
        return pd.read_parquet(cache_path)
    site_path = find_data_file("urun_site_saatlik.parquet", "musteri")
    if os.path.exists(site_path):
        df_mu = pd.read_parquet(site_path, columns=['musteri_id', 'urun_id', 'sepet', 'siparis', 'favori'])
        active = df_mu[(df_mu['sepet'] > 0) | (df_mu['siparis'] > 0) | (df_mu['favori'] > 0)]
        agg = active.groupby(['musteri_id', 'urun_id']).sum().reset_index()
        agg.rename(columns={'sepet': 'mu_sepet', 'siparis': 'mu_siparis', 'favori': 'mu_favori'}, inplace=True)
        for c in ['mu_sepet', 'mu_siparis', 'mu_favori']: agg[c] = agg[c].astype(np.int16)
        del df_mu, active; gc.collect()
    else:
        agg = pd.DataFrame(columns=['musteri_id', 'urun_id', 'mu_sepet', 'mu_siparis', 'mu_favori'])
    agg.to_parquet(cache_path, index=False)
    return agg


def get_customer_stats(force_compute=False) -> pd.DataFrame:
    if not force_compute and "cust_stats" in _GLOBAL_MEM_CACHE: return _GLOBAL_MEM_CACHE["cust_stats"]
    ensure_cache_dir()
    cache_path = os.path.join(CACHE_DIR, "musteri_stats.parquet")
    if os.path.exists(cache_path) and not force_compute:
        return pd.read_parquet(cache_path)
    bilgi_path = find_data_file("musteri_bilgileri.parquet", "musteri")
    if not os.path.exists(bilgi_path): return pd.DataFrame({'musteri_id': []})
    df_m = pd.read_parquet(bilgi_path)
    df_m['cinsiyet_kod'] = df_m['cinsiyet'].map(lambda x: 1 if 'Kad' in str(x) else (2 if 'Erk' in str(x) else 0)).astype(np.int8)
    med = df_m['dogum_yili'].median()
    df_m['musteri_yas'] = (2026 - df_m['dogum_yili'].fillna(med)).clip(10, 90).astype(np.float32)
    df_m['uyelik_gun'] = df_m['uyelik_gun'].fillna(0).astype(np.int32)
    df_m = df_m[['musteri_id', 'cinsiyet_kod', 'musteri_yas', 'uyelik_gun']]
    site_path = find_data_file("site_saatlik.parquet", "musteri")
    if os.path.exists(site_path):
        df_ms = pd.read_parquet(site_path, columns=['musteri_id', 'tiklama', 'sepet', 'favori', 'siparis'])
        g = df_ms.groupby('musteri_id').agg({'tiklama': 'sum', 'sepet': 'sum', 'favori': 'sum', 'siparis': 'sum'}).reset_index()
        g.rename(columns={'tiklama': 'musteri_toplam_tiklama', 'sepet': 'musteri_toplam_sepet', 'favori': 'musteri_toplam_favori', 'siparis': 'musteri_toplam_siparis'}, inplace=True)
        del df_ms; gc.collect()
        df_m = pd.merge(df_m, g, on='musteri_id', how='left')
        for c in ['musteri_toplam_tiklama', 'musteri_toplam_sepet', 'musteri_toplam_favori', 'musteri_toplam_siparis']:
            df_m[c] = df_m[c].fillna(0).astype(np.int32)
        df_m['musteri_siparis_orani'] = ((df_m['musteri_toplam_siparis'] + 0.1) / (df_m['musteri_toplam_tiklama'] + 5.0)).astype(np.float32)
        df_m['musteri_sepet_orani'] = ((df_m['musteri_toplam_sepet'] + 0.1) / (df_m['musteri_toplam_tiklama'] + 5.0)).astype(np.float32)
    df_m.to_parquet(cache_path, index=False)
    return df_m


def get_term_stats(force_compute=False) -> pd.DataFrame:
    if not force_compute and "term_stats" in _GLOBAL_MEM_CACHE: return _GLOBAL_MEM_CACHE["term_stats"]
    ensure_cache_dir()
    cache_path = os.path.join(CACHE_DIR, "terim_stats.parquet")
    if os.path.exists(cache_path) and not force_compute:
        return pd.read_parquet(cache_path)
    terim_path = find_data_file("arama_saatlik.parquet", "terim")
    if os.path.exists(terim_path):
        df_t = pd.read_parquet(terim_path, columns=['arama_terimi', 'gosterim', 'tiklama'])
        a = df_t.groupby('arama_terimi').agg({'gosterim': 'sum', 'tiklama': 'sum'}).reset_index()
        a.rename(columns={'gosterim': 'terim_toplam_gosterim', 'tiklama': 'terim_toplam_tiklama'}, inplace=True)
        a['terim_ctr'] = ((a['terim_toplam_tiklama'] + 1.0) / (a['terim_toplam_gosterim'] + 20.0)).astype(np.float32)
        del df_t; gc.collect()
    else:
        a = pd.DataFrame(columns=['arama_terimi', 'terim_toplam_gosterim', 'terim_toplam_tiklama', 'terim_ctr'])
    a.to_parquet(cache_path, index=False)
    return a


def get_catalog_features(force_compute=False) -> pd.DataFrame:
    if not force_compute and "katalog" in _GLOBAL_MEM_CACHE: return _GLOBAL_MEM_CACHE["katalog"]
    ensure_cache_dir()
    cache_path = os.path.join(CACHE_DIR, "katalog_features.parquet")
    if os.path.exists(cache_path) and not force_compute:
        return pd.read_parquet(cache_path)
    bilgi_path = find_data_file("urun_bilgileri.parquet", "urun")
    fiyat_path = find_data_file("fiyat_puan.parquet", "urun")
    if not os.path.exists(bilgi_path): return pd.DataFrame({"urun_id": []})
    cols = ['urun_id', 'kategori', 'ana_kategori', 'gorsel_etiketler', 'ozellik_turu_sayisi', 'ozellik_secenek_sayisi', 'satici_sayisi', 'filtre_etiket_sayisi', 'eklenme_tarihi']
    df_u = pd.read_parquet(bilgi_path, columns=cols)
    ref_date = pd.to_datetime('2026-04-01', utc=True)
    df_u['eklenme_tarihi'] = pd.to_datetime(df_u['eklenme_tarihi'], utc=True)
    df_u['urun_yasi_gun'] = (ref_date - df_u['eklenme_tarihi']).dt.days.fillna(365).astype(np.float32)
    df_u.drop(columns=['eklenme_tarihi'], inplace=True)
    for c in ['ozellik_turu_sayisi', 'ozellik_secenek_sayisi', 'satici_sayisi', 'filtre_etiket_sayisi']:
        df_u[c] = df_u[c].fillna(0).astype(np.float32)
    if os.path.exists(fiyat_path):
        fc = ['urun_id', 'guncelleme_tarihi', 'liste_fiyati', 'satis_fiyati', 'indirimli_fiyat', 'yorum_sayisi', 'gorselli_yorum_sayisi', 'puan_sayisi', 'ortalama_puan']
        df_f = pd.read_parquet(fiyat_path, columns=fc)
        df_f = df_f.sort_values('guncelleme_tarihi').groupby('urun_id').last().reset_index()
        df_f.drop(columns=['guncelleme_tarihi'], inplace=True)
        for c in ['liste_fiyati', 'satis_fiyati', 'indirimli_fiyat', 'yorum_sayisi', 'gorselli_yorum_sayisi', 'puan_sayisi', 'ortalama_puan']:
            df_f[c] = df_f[c].astype(np.float32) if USE_FIX_2_FILLNA_FIX else df_f[c].fillna(0).astype(np.float32)
        df_f['indirim_miktari'] = np.maximum(0.0, df_f['liste_fiyati'] - df_f['satis_fiyati']).astype(np.float32)
        df_f['indirim_orani'] = np.clip(df_f['indirim_miktari'] / (df_f['liste_fiyati'] + 1e-2), 0.0, 1.0).astype(np.float32)
        df_f['indirim_var_mi'] = (df_f['indirim_miktari'] > 0.01).astype(np.float32)
        df_f['gorselli_yorum_orani'] = np.clip(df_f['gorselli_yorum_sayisi'] / (df_f['yorum_sayisi'] + 1e-2), 0.0, 1.0).astype(np.float32)
        df_f['puan_x_yorum'] = (np.log1p(df_f['yorum_sayisi']) * df_f['ortalama_puan']).astype(np.float32)
        df_f['puan_guvenilirlik'] = (np.log1p(df_f['puan_sayisi']) * df_f['ortalama_puan']).astype(np.float32)
        df_f['sepet_ek_indirim_orani'] = np.clip((df_f['satis_fiyati'] - df_f['indirimli_fiyat']) / (df_f['satis_fiyati'] + 1e-2), 0.0, 1.0).astype(np.float32)
        df_f['puan_guven_skoru'] = (df_f['ortalama_puan'] * np.log1p(df_f['yorum_sayisi'])).astype(np.float32)
        df_u = pd.merge(df_u, df_f, on='urun_id', how='left')
        del df_f; gc.collect()
    df_u.to_parquet(cache_path, index=False)
    return df_u


def ensure_ut_stats():
    cache_p = os.path.join(CACHE_DIR, "urun_terim_stats.parquet")
    if os.path.exists(cache_p): return cache_p
    tg_p = find_data_file("terim_gunluk.parquet", "urun")
    tr_p = find_data_file("egitim.parquet"); te_p = find_data_file("test.parquet")
    if os.path.exists(tg_p) and os.path.exists(tr_p) and os.path.exists(te_p):
        import duckdb
        con = duckdb.connect()
        con.execute("PRAGMA memory_limit = '4GB'"); con.execute("PRAGMA threads = 4")
        con.execute(f"CREATE OR REPLACE TABLE target_uruns AS SELECT DISTINCT urun_id FROM '{tr_p}' UNION SELECT DISTINCT urun_id FROM '{te_p}'")
        con.execute(f"""
            CREATE OR REPLACE TABLE ut_stats AS
            SELECT t.urun_id, t.arama_terimi, CAST(SUM(t.gosterim) AS BIGINT) AS ut_gosterim, CAST(SUM(t.tiklama) AS BIGINT) AS ut_tiklama,
                   CAST((SUM(t.tiklama) + 1.0) / (SUM(t.gosterim) + 10.0) AS FLOAT) AS ut_ctr
            FROM '{tg_p}' t INNER JOIN target_uruns u ON t.urun_id = u.urun_id
            GROUP BY t.urun_id, t.arama_terimi HAVING SUM(t.tiklama) > 0 OR SUM(t.gosterim) >= 3""")
        con.execute(f"COPY ut_stats TO '{cache_p}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        return cache_p
    return None


def ensure_stok_stats():
    cache_p = os.path.join(CACHE_DIR, "urun_stok_durumu.parquet")
    if os.path.exists(cache_p): return cache_p
    sg_p = find_data_file("site_gunluk.parquet", "urun")
    if os.path.exists(sg_p):
        import duckdb
        con = duckdb.connect()
        con.execute("PRAGMA memory_limit = '4GB'"); con.execute("PRAGMA threads = 4")
        con.execute(f"""
            CREATE OR REPLACE TABLE stok_hesap AS
            SELECT s.urun_id, ((coalesce(sum(s.siparis), 0) > 0 OR coalesce(sum(s.tiklama), 0) > 5)
                   AND coalesce(sum(s.siparis) FILTER (WHERE s.tarih >= (SELECT max(tarih) - INTERVAL 2 DAY FROM '{sg_p}')), 0) = 0
                   AND coalesce(sum(s.sepet) FILTER (WHERE s.tarih >= (SELECT max(tarih) - INTERVAL 2 DAY FROM '{sg_p}')), 0) = 0)::INT AS d_stok_bitti
            FROM '{sg_p}' s GROUP BY s.urun_id""")
        con.execute(f"COPY stok_hesap TO '{cache_p}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        return cache_p
    return None


def ensure_g1_stats():
    cache_p = os.path.join(CACHE_DIR, "g1_musteri_urun.parquet")
    if os.path.exists(cache_p): return cache_p
    tr_p = find_data_file("egitim.parquet"); te_p = find_data_file("test.parquet")
    ss_p = find_data_file("urun_site_saatlik.parquet", "musteri")
    ar_p = find_data_file("urun_arama_saatlik.parquet", "musteri")
    if not (os.path.exists(tr_p) and os.path.exists(te_p) and os.path.exists(ss_p)):
        return None
    try:
        import duckdb
        con = duckdb.connect()
        con.execute("PRAGMA memory_limit = '12GB'"); con.execute("PRAGMA threads = 4")
        con.execute(f"""
            CREATE OR REPLACE TABLE ses AS
            SELECT oturum_id, musteri_id, urun_id, min(zaman) OVER (PARTITION BY oturum_id) AS z
            FROM (SELECT oturum_id, musteri_id, urun_id, zaman FROM '{tr_p}' UNION ALL SELECT oturum_id, musteri_id, urun_id, zaman FROM '{te_p}')""")
        con.execute(f"""
            CREATE OR REPLACE TABLE site_agg AS
            SELECT s.oturum_id, s.urun_id,
                   coalesce(sum(e.tiklama), 0) AS mu_tik_top, coalesce(sum(e.favori), 0) AS mu_fav_top,
                   coalesce(sum(e.sepet), 0) AS mu_sepet_top, coalesce(sum(e.siparis), 0) AS mu_siparis_top
            FROM ses s LEFT JOIN '{ss_p}' e ON e.musteri_id = s.musteri_id AND e.urun_id = s.urun_id AND e.zaman < s.z
            GROUP BY 1, 2""")
        if os.path.exists(ar_p):
            con.execute(f"""
                CREATE OR REPLACE TABLE arama_agg AS
                SELECT s.oturum_id, s.urun_id, coalesce(sum(e.gosterim), 0) AS gos, coalesce(sum(e.tiklama), 0) AS atik
                FROM ses s LEFT JOIN '{ar_p}' e ON e.musteri_id = s.musteri_id AND e.urun_id = s.urun_id AND e.zaman < s.z
                GROUP BY 1, 2""")
            ctr_sql = "(a.atik + 0.5) / (a.gos + 10.0)"
            join_sql = "LEFT JOIN arama_agg a ON a.oturum_id = g.oturum_id AND a.urun_id = g.urun_id"
        else:
            ctr_sql = "0.05"; join_sql = ""
        con.execute(f"""
            COPY (SELECT g.oturum_id, g.urun_id,
                       CAST(g.mu_tik_top AS DOUBLE) AS mu_tik_top, CAST(g.mu_fav_top AS DOUBLE) AS mu_fav_top,
                       CAST(g.mu_sepet_top AS DOUBLE) AS mu_sepet_top, CAST(g.mu_siparis_top AS DOUBLE) AS mu_siparis_top,
                       CAST({ctr_sql} AS DOUBLE) AS mu_ctr_s,
                       CAST((g.mu_sepet_top > 0 AND g.mu_siparis_top = 0) AS INTEGER) AS mu_terk_sepet
                  FROM site_agg g {join_sql}) TO '{cache_p}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
        return cache_p
    except Exception as e:
        print("[UYARI] g1 hesaplama hatasi:", e)
    return None


# ------------------------------------------------------------------------------
# 4. OZELLIK TURETIMI
# ------------------------------------------------------------------------------
def _sess_rank(df, col, asc):
    return (df.groupby('oturum_id')[col].rank(ascending=asc, method='min') / (df['oturum_urun_sayisi'] + 1e-5)).astype(np.float32)


def build_features(df_input: pd.DataFrame) -> pd.DataFrame:
    df = df_input.copy()
    df['oturum_ici_sira'] = df.groupby('oturum_id').cumcount().astype(np.int16)
    df['oturum_urun_sayisi'] = df.groupby('oturum_id')['urun_id'].transform('count').astype(np.int16)
    df['oturum_normalize_sira'] = (df['oturum_ici_sira'] / (df['oturum_urun_sayisi'] + 1e-5)).astype(np.float32)

    if 'zaman' in df.columns:
        dt = pd.to_datetime(df['zaman'])
        df['saat'] = dt.dt.hour.astype(np.int8)
        df['haftanin_gunu'] = dt.dt.dayofweek.astype(np.int8)

    active_uruns = set(df['urun_id'].unique())
    katalog = get_catalog_features()
    katalog = katalog[katalog['urun_id'].isin(active_uruns)]
    if USE_FIX_1_GLOBAL_STATS and 'ana_kategori' in katalog.columns:
        gk = get_global_kategori_stats()
        if not gk.empty:
            katalog = pd.merge(katalog, gk, on='ana_kategori', how='left')
    df = pd.merge(df, katalog, on='urun_id', how='left')
    del katalog, active_uruns; gc.collect()

    if 'kategori' in df.columns and 'arama_terimi' in df.columns:
        pairs = df[['arama_terimi', 'kategori']].drop_duplicates().dropna().copy()
        pairs['terim_kategori_eslesme'] = [
            1.0 if (c in t or any(w in c for w in t.split('_') if len(w) >= 3)) else 0.0
            for t, c in zip(pairs['arama_terimi'].astype(str).str.lower(), pairs['kategori'].astype(str).str.lower())]
        df = pd.merge(df, pairs, on=['arama_terimi', 'kategori'], how='left')
        df['terim_kategori_eslesme'] = df['terim_kategori_eslesme'].fillna(0.0).astype(np.float32)
        df.drop(columns=['kategori'], inplace=True, errors='ignore')
    else:
        df['terim_kategori_eslesme'] = 0.0

    us = get_product_daily_stats()
    us = us[us['urun_id'].isin(set(df['urun_id'].unique()))]
    df = pd.merge(df, us, on='urun_id', how='left'); del us; gc.collect()

    ms = get_customer_stats()
    ms = ms[ms['musteri_id'].isin(set(df['musteri_id'].unique()))]
    df = pd.merge(df, ms, on='musteri_id', how='left'); del ms; gc.collect()

    mu = get_customer_product_stats()
    mu = mu[mu['urun_id'].isin(set(df['urun_id'].unique()))]
    df = pd.merge(df, mu, on=['musteri_id', 'urun_id'], how='left'); del mu; gc.collect()
    for col in ['mu_sepet', 'mu_siparis', 'mu_favori']:
        df[col] = df[col].fillna(0).astype(np.int16) if col in df.columns else 0
    df['mu_terkedilmis_sepet'] = (df['mu_sepet'] - df['mu_siparis']).clip(lower=0).astype(np.int16)
    df['mu_izleme_listesi'] = ((df['mu_favori'] > 0) & (df['mu_sepet'] == 0)).astype(np.int8)
    df['mu_tekrar_alim'] = (df['mu_siparis'] > 0).astype(np.int8)
    df['mu_etkilesim_toplam'] = (df['mu_sepet'] + df['mu_siparis'] + df['mu_favori']).astype(np.int16)

    df = pd.merge(df, get_term_stats(), on='arama_terimi', how='left')

    ut_path = find_data_file("urun_terim_stats.parquet", CACHE_DIR)
    if os.path.exists(ut_path):
        if "ut_stats" not in _GLOBAL_MEM_CACHE: _GLOBAL_MEM_CACHE["ut_stats"] = pd.read_parquet(ut_path)
        df_ut = _GLOBAL_MEM_CACHE["ut_stats"]
        df_ut = df_ut[df_ut['urun_id'].isin(set(df['urun_id'].unique()))]
        df = pd.merge(df, df_ut, on=['urun_id', 'arama_terimi'], how='left'); del df_ut; gc.collect()
        df['ut_gosterim'] = df['ut_gosterim'].fillna(0).astype(np.float32)
        df['ut_tiklama'] = df['ut_tiklama'].fillna(0).astype(np.float32)
        df['ut_ctr'] = df['ut_ctr'].fillna(0.01).astype(np.float32)
        df['ut_log_tiklama'] = np.log1p(df['ut_tiklama']).astype(np.float32)
        df['ut_eslesme_var_mi'] = (df['ut_tiklama'] > 0).astype(np.int8)
        df['ut_ctr_oturum_rank'] = _sess_rank(df, 'ut_ctr', False)
        df['ut_tiklama_oturum_rank'] = _sess_rank(df, 'ut_tiklama', False)
        df['ut_ctr_oturum_farki'] = (df['ut_ctr'] - df.groupby('oturum_id')['ut_ctr'].transform('mean')).astype(np.float32)
    else:
        for c in ['ut_gosterim', 'ut_tiklama', 'ut_log_tiklama', 'ut_eslesme_var_mi', 'ut_ctr_oturum_farki']: df[c] = 0.0
        df['ut_ctr'] = 0.01; df['ut_ctr_oturum_rank'] = 0.5; df['ut_tiklama_oturum_rank'] = 0.5

    df['tp_gosterim_pay'] = (df['ut_gosterim'] / df.groupby('oturum_id')['ut_gosterim'].transform('sum').clip(1.0)).astype(np.float32)

    stok_path = find_data_file("urun_stok_durumu.parquet", CACHE_DIR)
    if os.path.exists(stok_path):
        if "stok_stats" not in _GLOBAL_MEM_CACHE: _GLOBAL_MEM_CACHE["stok_stats"] = pd.read_parquet(stok_path)
        ds = _GLOBAL_MEM_CACHE["stok_stats"]
        ds = ds[ds['urun_id'].isin(set(df['urun_id'].unique()))]
        df = pd.merge(df, ds, on='urun_id', how='left'); del ds; gc.collect()
        df['d_stok_bitti'] = df['d_stok_bitti'].fillna(0).astype(np.int8)
    else:
        df['d_stok_bitti'] = 0

    cvr = df['urun_site_cvr'].fillna(0.0) if 'urun_site_cvr' in df.columns else 0.0
    u_ctr = df['urun_arama_ctr'].fillna(0.0) if 'urun_arama_ctr' in df.columns else 0.0
    df['x_donusum_lift'] = (cvr * (df['ut_ctr'] / (u_ctr + 1e-4))).clip(0.0, 10.0).astype(np.float32)
    df['x_stok_ceza'] = ((1.0 - df['d_stok_bitti'].astype(np.float32)) * df['ut_ctr']).astype(np.float32)
    df['x_donusum_lift_oturum_rank'] = _sess_rank(df, 'x_donusum_lift', False)
    df['x_stok_ceza_oturum_rank'] = _sess_rank(df, 'x_stok_ceza', False)

    g1_path = find_data_file("g1_musteri_urun.parquet", CACHE_DIR)
    if os.path.exists(g1_path):
        g1 = pd.read_parquet(g1_path, columns=['oturum_id', 'urun_id', 'mu_tik_top', 'mu_fav_top', 'mu_sepet_top', 'mu_siparis_top', 'mu_ctr_s', 'mu_terk_sepet'])
        g1 = g1[g1['oturum_id'].isin(set(df['oturum_id'].unique()))]
        df = pd.merge(df, g1, on=['oturum_id', 'urun_id'], how='left'); del g1; gc.collect()
    for col in ['mu_tik_top', 'mu_fav_top', 'mu_sepet_top', 'mu_siparis_top', 'mu_ctr_s', 'mu_terk_sepet']:
        df[col] = df[col].fillna(0).astype(np.float32) if col in df.columns else 0.0

    site_sep = df['urun_site_sepet'].fillna(0.0) if 'urun_site_sepet' in df.columns else 0.0
    site_sip = df['urun_site_siparis'].fillna(0.0) if 'urun_site_siparis' in df.columns else 0.0
    u_yas = df['urun_yasi_gun'].fillna(100.0) if 'urun_yasi_gun' in df.columns else 100.0
    df['sepet_hizi'] = (site_sep / (u_yas + 1.0)).astype(np.float32)
    df['siparis_hizi'] = (site_sip / (u_yas + 1.0)).astype(np.float32)
    df['siparis_hizi_oturum_rank'] = _sess_rank(df, 'siparis_hizi', False)

    df['terim_kelime_sayisi'] = (df['arama_terimi'].astype(str).str.count('_') + 1).astype(np.int8)
    df['terim_karakter_sayisi'] = (df['arama_terimi'].astype(str).str.len()).astype(np.int16)
    df['musteri_donusum_orani'] = (df['musteri_toplam_siparis'] / (df['musteri_toplam_tiklama'] + 1e-2)).astype(np.float32)

    if 'satis_fiyati' in df.columns:
        gp = df.groupby('oturum_id')['satis_fiyati']
        mean_p = gp.transform('mean'); min_p = gp.transform('min'); max_p = gp.transform('max')
        std_p = gp.transform('std').fillna(1.0)
        df['oturum_fiyat_orani'] = (df['satis_fiyati'] / (mean_p + 1e-3)).astype(np.float32)
        df['oturum_fiyat_farki'] = (df['satis_fiyati'] - mean_p).astype(np.float32)
        df['oturum_min_fiyat_orani'] = (df['satis_fiyati'] / (min_p + 1e-2)).astype(np.float32)
        df['oturum_max_fiyat_orani'] = (df['satis_fiyati'] / (max_p + 1e-2)).astype(np.float32)
        df['oturum_fiyat_araligi'] = (max_p - min_p).astype(np.float32)
        df['oturum_fiyat_pozisyonu'] = ((df['satis_fiyati'] - min_p) / (max_p - min_p + 1e-2)).astype(np.float32)
        df['oturum_fiyat_zscore'] = ((df['satis_fiyati'] - mean_p) / (std_p + 1e-3)).astype(np.float32)
        df['sess_fiyat_ayristirabilirlik'] = (std_p / mean_p.clip(1.0)).astype(np.float32)
        df['fiyat_oturum_min_farki'] = (df['satis_fiyati'] - min_p).astype(np.float32)
        df['fiyat_oturum_max_farki'] = (max_p - df['satis_fiyati']).astype(np.float32)

        gt = get_global_price_term_stats() if USE_FIX_1_GLOBAL_STATS else pd.DataFrame()
        if not gt.empty:
            df = pd.merge(df, gt, on='arama_terimi', how='left')
            t_med = df['terim_medyan_fiyat']; t_mean = df['terim_mean_fiyat']
            t_std = df['terim_std_fiyat'].fillna(1.0).clip(lower=0.1)
            df.drop(columns=['terim_medyan_fiyat', 'terim_mean_fiyat', 'terim_std_fiyat'], inplace=True, errors='ignore')
        else:
            g2 = df.groupby('arama_terimi')['satis_fiyati']
            t_med = g2.transform('median'); t_mean = g2.transform('mean')
            t_std = g2.transform('std').fillna(1.0).clip(lower=0.1)
        df['fiyat_terim_medyan_orani'] = (df['satis_fiyati'] / t_med.clip(lower=1.0)).astype(np.float32)
        df['fiyat_terim_zscore'] = ((df['satis_fiyati'] - t_mean) / t_std).astype(np.float32)
        df['fiyat_terim_zscore_sess_rank'] = df.groupby('oturum_id')['fiyat_terim_zscore'].rank(pct=True, method='average').astype(np.float32)

    if 'gorsel_etiketler' in df.columns and 'arama_terimi' in df.columns:
        t_w = df['arama_terimi'].astype(str).str.replace('_', ' ').str.lower().str.split()
        e_w = df['gorsel_etiketler'].fillna('').astype(str).str.replace(',', ' ').str.lower().str.split()
        df['gorsel_kelime_eslesme'] = [len(set(t) & set(e)) for t, e in zip(t_w, e_w)]
        df['gorsel_tam_uyum'] = (df['gorsel_kelime_eslesme'] > 0).astype(np.int8)
        df['gorsel_match_sess_rank'] = _sess_rank(df, 'gorsel_kelime_eslesme', False)
        df.drop(columns=['gorsel_etiketler'], inplace=True, errors='ignore')
    else:
        df['gorsel_kelime_eslesme'] = 0; df['gorsel_tam_uyum'] = 0; df['gorsel_match_sess_rank'] = 0.5

    if 'kategori_medyan_fiyat' in df.columns and 'satis_fiyati' in df.columns:
        df['fiyat_kategori_medyan_orani'] = (df['satis_fiyati'] / df['kategori_medyan_fiyat'].clip(lower=1.0)).astype(np.float32)
        df.drop(columns=['kategori_medyan_fiyat'], inplace=True, errors='ignore')
    elif 'ana_kategori' in df.columns and 'satis_fiyati' in df.columns:
        km = df.groupby('ana_kategori')['satis_fiyati'].transform('median')
        df['fiyat_kategori_medyan_orani'] = (df['satis_fiyati'] / km.clip(1.0)).astype(np.float32)
    else:
        df['fiyat_kategori_medyan_orani'] = 1.0
    df.drop(columns=['ana_kategori'], inplace=True, errors='ignore')

    if 'saat' in df.columns:
        df['gece_oturumu_mu'] = ((df['saat'] >= 23) | (df['saat'] <= 5)).astype(np.int8)
        df['aksam_prime_mu'] = ((df['saat'] >= 19) & (df['saat'] <= 22)).astype(np.int8)
    else:
        df['gece_oturumu_mu'] = 0; df['aksam_prime_mu'] = 0
    df['hafta_sonu_mu'] = (df['haftanin_gunu'] >= 5).astype(np.int8) if 'haftanin_gunu' in df.columns else 0

    if 'ortalama_puan' in df.columns and 'gorselli_yorum_sayisi' in df.columns:
        puan = df['ortalama_puan'].fillna(0); foto = df['gorselli_yorum_sayisi'].fillna(0)
        df['yildiz_urun_rozet'] = ((puan >= 4.5) & (foto >= 10)).astype(np.int8)
        df['guvenilir_urun_rozet'] = ((puan >= 4.0) & (foto >= 5)).astype(np.int8)
        df['foto_guven_endeksi'] = ((puan / 5.0) * np.log1p(foto)).astype(np.float32)
    else:
        df['yildiz_urun_rozet'] = 0; df['guvenilir_urun_rozet'] = 0; df['foto_guven_endeksi'] = 0.0

    df['fp_canavari'] = (df['foto_guven_endeksi'] / (np.log1p(df['satis_fiyati'].clip(1.0)) + 1e-3)).astype(np.float32) if 'satis_fiyati' in df.columns else 0.0
    df['firsat_guven_skoru'] = (df['indirim_orani'].fillna(0) * df['foto_guven_endeksi']).astype(np.float32) if 'indirim_orani' in df.columns else 0.0

    if 'liste_fiyati' in df.columns and 'indirimli_fiyat' in df.columns:
        df['net_toplam_tasarruf'] = np.maximum(0.0, df['liste_fiyati'].fillna(0) - df['indirimli_fiyat'].fillna(0)).astype(np.float32)
    elif 'indirim_miktari' in df.columns:
        df['net_toplam_tasarruf'] = df['indirim_miktari'].fillna(0).astype(np.float32)
    else:
        df['net_toplam_tasarruf'] = 0.0

    df['tasarruf_kaldiraci'] = (df['net_toplam_tasarruf'] / df['satis_fiyati'].clip(1.0)).astype(np.float32) if 'satis_fiyati' in df.columns else 0.0
    df['mega_indirim_rozet'] = ((df['indirim_orani'] >= 0.25) | (df['net_toplam_tasarruf'] >= 150.0)).astype(np.int8) if 'indirim_orani' in df.columns else 0
    df['yildiz_tasarruf_sinerjisi'] = (df['foto_guven_endeksi'] * np.log1p(df['net_toplam_tasarruf'])).astype(np.float32)
    df['musteri_indirim_uyumu'] = (df['musteri_sepet_orani'] * df['indirim_orani']).astype(np.float32) if ('musteri_sepet_orani' in df.columns and 'indirim_orani' in df.columns) else 0.0

    if 'indirimli_fiyat' in df.columns and 'satis_fiyati' in df.columns:
        df['sepet_ek_indirim_orani'] = np.clip((df['satis_fiyati'] - df['indirimli_fiyat']) / df['satis_fiyati'].clip(1.0), 0.0, 1.0).astype(np.float32)
    else:
        df['sepet_ek_indirim_orani'] = 0.0

    if 'ortalama_puan' in df.columns and 'yorum_sayisi' in df.columns:
        df['puan_guven_skoru'] = (df['ortalama_puan'].fillna(0) * np.log1p(df['yorum_sayisi'].fillna(0))).astype(np.float32)
    else:
        df['puan_guven_skoru'] = 0.0

    if 'urun_site_siparis' in df.columns and 'urun_site_sepet' in df.columns:
        df['siparis_sepet_orani'] = (df['urun_site_siparis'].fillna(0) / (df['urun_site_sepet'].fillna(0) + 1.0)).astype(np.float32)
        df['favori_sepet_orani'] = (df['urun_site_favori'].fillna(0) / (df['urun_site_sepet'].fillna(0) + 1.0)).astype(np.float32)
    else:
        df['siparis_sepet_orani'] = 0.0; df['favori_sepet_orani'] = 0.0

    if 'urun_arama_ctr' in df.columns and 'urun_site_cvr' in df.columns:
        df['urun_vitrin_makasi'] = (df['urun_arama_ctr'].fillna(0) - df['urun_site_cvr'].fillna(0)).astype(np.float32)
    else:
        df['urun_vitrin_makasi'] = 0.0

    df['urun_populerlik'] = (np.log1p(df['urun_arama_gosterim'].fillna(0)) * df['urun_arama_ctr'].fillna(0)).astype(np.float32)
    df['urun_donusum_skoru'] = (df['urun_site_cvr'].fillna(0) * df['urun_arama_ctr'].fillna(0)).astype(np.float32)
    df['musteri_aktiflik'] = np.log1p(df['musteri_toplam_tiklama'].fillna(0)).astype(np.float32)
    df['terim_populerlik'] = np.log1p(df['terim_toplam_gosterim'].fillna(0)).astype(np.float32)

    rank_targets = [
        ('terim_kategori_eslesme', False), ('urun_populerlik', False), ('urun_arama_ctr', False), ('urun_site_cvr', False),
        ('urun_site_siparis', False), ('satis_fiyati', True), ('ortalama_puan', False), ('puan_x_yorum', False),
        ('urun_site_sepet', False), ('indirim_orani', False), ('indirim_miktari', False), ('yorum_sayisi', False),
        ('gorselli_yorum_sayisi', False), ('puan_sayisi', False), ('urun_yasi_gun', True), ('siparis_sepet_orani', False),
        ('urun_vitrin_makasi', True), ('mu_terkedilmis_sepet', False), ('net_toplam_tasarruf', False),
        ('foto_guven_endeksi', False), ('fp_canavari', False), ('ut_ctr', False), ('ut_tiklama', False),
        ('tp_gosterim_pay', False), ('fiyat_terim_zscore', True)]
    for col, asc in rank_targets:
        if col in df.columns:
            df[f'{col}_oturum_rank'] = _sess_rank(df, col, asc)
    return df


# ------------------------------------------------------------------------------
# 5. OZELLIK LISTESI + NaN POLITIKASI
# ------------------------------------------------------------------------------
def get_feature_columns() -> list:
    return [
        'oturum_ici_sira', 'oturum_urun_sayisi', 'oturum_normalize_sira', 'saat', 'haftanin_gunu',
        'gece_oturumu_mu', 'aksam_prime_mu', 'hafta_sonu_mu', 'ozellik_turu_sayisi', 'ozellik_secenek_sayisi',
        'satici_sayisi', 'filtre_etiket_sayisi', 'urun_yasi_gun', 'terim_kategori_eslesme', 'terim_kategori_eslesme_oturum_rank',
        'gorsel_kelime_eslesme', 'gorsel_tam_uyum', 'gorsel_match_sess_rank', 'satis_fiyati', 'indirim_miktari',
        'indirim_orani', 'indirim_var_mi', 'sepet_ek_indirim_orani', 'yorum_sayisi', 'gorselli_yorum_sayisi',
        'gorselli_yorum_orani', 'puan_sayisi', 'ortalama_puan', 'puan_x_yorum', 'puan_guvenilirlik',
        'puan_guven_skoru', 'oturum_fiyat_orani', 'oturum_fiyat_farki', 'oturum_min_fiyat_orani', 'oturum_max_fiyat_orani',
        'fiyat_oturum_min_farki', 'fiyat_oturum_max_farki', 'oturum_fiyat_araligi', 'oturum_fiyat_pozisyonu', 'oturum_fiyat_zscore',
        'sess_fiyat_ayristirabilirlik', 'fiyat_terim_medyan_orani', 'fiyat_kategori_medyan_orani', 'urun_site_tiklama', 'urun_site_sepet',
        'urun_site_favori', 'urun_site_siparis', 'siparis_sepet_orani', 'favori_sepet_orani', 'urun_vitrin_makasi',
        'urun_arama_gosterim', 'urun_arama_tiklama', 'urun_arama_ctr', 'urun_site_cvr', 'urun_sepet_orani',
        'urun_favori_orani', 'urun_populerlik', 'urun_donusum_skoru', 'urun_populerlik_oturum_rank', 'urun_arama_ctr_oturum_rank',
        'urun_site_cvr_oturum_rank', 'urun_site_siparis_oturum_rank', 'satis_fiyati_oturum_rank', 'ortalama_puan_oturum_rank', 'puan_x_yorum_oturum_rank',
        'urun_site_sepet_oturum_rank', 'indirim_orani_oturum_rank', 'indirim_miktari_oturum_rank', 'yorum_sayisi_oturum_rank', 'gorselli_yorum_sayisi_oturum_rank',
        'puan_sayisi_oturum_rank', 'urun_yasi_gun_oturum_rank', 'siparis_sepet_orani_oturum_rank', 'urun_vitrin_makasi_oturum_rank', 'cinsiyet_kod',
        'musteri_yas', 'uyelik_gun', 'musteri_toplam_tiklama', 'musteri_toplam_sepet', 'musteri_toplam_favori',
        'musteri_toplam_siparis', 'musteri_siparis_orani', 'musteri_sepet_orani', 'musteri_donusum_orani', 'musteri_aktiflik',
        'mu_sepet', 'mu_siparis', 'mu_favori', 'mu_terkedilmis_sepet', 'mu_izleme_listesi',
        'mu_tekrar_alim', 'mu_etkilesim_toplam', 'mu_terkedilmis_sepet_oturum_rank', 'terim_kelime_sayisi', 'terim_karakter_sayisi',
        'terim_toplam_gosterim', 'terim_toplam_tiklama', 'terim_ctr', 'terim_populerlik', 'yildiz_urun_rozet',
        'guvenilir_urun_rozet', 'foto_guven_endeksi', 'fp_canavari', 'firsat_guven_skoru', 'foto_guven_endeksi_oturum_rank',
        'fp_canavari_oturum_rank', 'net_toplam_tasarruf', 'tasarruf_kaldiraci', 'mega_indirim_rozet', 'yildiz_tasarruf_sinerjisi',
        'musteri_indirim_uyumu', 'net_toplam_tasarruf_oturum_rank',
        'ut_gosterim', 'ut_tiklama', 'ut_ctr', 'ut_log_tiklama', 'ut_eslesme_var_mi',
        'ut_ctr_oturum_rank', 'ut_tiklama_oturum_rank', 'ut_ctr_oturum_farki',
        'x_donusum_lift', 'x_stok_ceza', 'x_donusum_lift_oturum_rank', 'x_stok_ceza_oturum_rank',
        'mu_tik_top', 'mu_fav_top', 'mu_sepet_top', 'mu_siparis_top', 'mu_ctr_s', 'mu_terk_sepet',
        'sepet_hizi', 'siparis_hizi', 'siparis_hizi_oturum_rank',
        'tp_gosterim_pay', 'fiyat_terim_zscore', 'fiyat_terim_zscore_sess_rank']


# DUZELTME 4: katalog/fiyat kaynakli TUM kolonlarda (ham + turev + rank) NaN korunur
NAN_KEEP = {
    'ozellik_turu_sayisi', 'ozellik_secenek_sayisi', 'satici_sayisi', 'filtre_etiket_sayisi', 'urun_yasi_gun',
    'satis_fiyati', 'indirim_miktari', 'indirim_orani', 'indirim_var_mi', 'sepet_ek_indirim_orani',
    'yorum_sayisi', 'gorselli_yorum_sayisi', 'gorselli_yorum_orani', 'puan_sayisi', 'ortalama_puan',
    'puan_x_yorum', 'puan_guvenilirlik', 'puan_guven_skoru',
    'oturum_fiyat_orani', 'oturum_fiyat_farki', 'oturum_min_fiyat_orani', 'oturum_max_fiyat_orani',
    'fiyat_oturum_min_farki', 'fiyat_oturum_max_farki', 'oturum_fiyat_araligi', 'oturum_fiyat_pozisyonu',
    'oturum_fiyat_zscore', 'sess_fiyat_ayristirabilirlik', 'fiyat_terim_medyan_orani', 'fiyat_kategori_medyan_orani',
    'fiyat_terim_zscore', 'fiyat_terim_zscore_sess_rank',
    'satis_fiyati_oturum_rank', 'ortalama_puan_oturum_rank', 'puan_x_yorum_oturum_rank', 'indirim_orani_oturum_rank',
    'indirim_miktari_oturum_rank', 'yorum_sayisi_oturum_rank', 'gorselli_yorum_sayisi_oturum_rank',
    'puan_sayisi_oturum_rank', 'urun_yasi_gun_oturum_rank',
    'musteri_yas', 'cinsiyet_kod'}


def finalize_matrix(df_f: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Egitim ve test icin AYNI NaN politikasi."""
    for c in cols:
        if c not in df_f.columns:
            df_f[c] = 0.0
        elif not (USE_FIX_2_FILLNA_FIX and c in NAN_KEEP):
            df_f[c] = df_f[c].fillna(0)
    return df_f[cols]


# ------------------------------------------------------------------------------
# 6. EGITIM + OOF + AGIRLIK TARAMASI + TEST
# ------------------------------------------------------------------------------
TASKS = ['s', 'c', 't']
BASE = dict(objective='binary', boosting_type='gbdt', n_jobs=-1, verbose=-1, feature_pre_filter=False)
MODEL_PARAMS = [
    dict(BASE, learning_rate=0.035, num_leaves=31, feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=2, min_child_samples=80,  lambda_l1=1.0, lambda_l2=2.0, random_state=42),
    dict(BASE, learning_rate=0.040, num_leaves=16, feature_fraction=0.85, bagging_fraction=0.80, bagging_freq=2, min_child_samples=160, lambda_l1=1.5, lambda_l2=3.0, random_state=100),
    dict(BASE, learning_rate=0.030, num_leaves=24, feature_fraction=0.70, bagging_fraction=0.90, bagging_freq=1, min_child_samples=100, lambda_l1=0.8, lambda_l2=1.5, random_state=2024),
    dict(BASE, learning_rate=0.030, num_leaves=40, feature_fraction=0.75, bagging_fraction=0.85, bagging_freq=2, min_child_samples=60,  lambda_l1=1.2, lambda_l2=2.5, random_state=777)]

OLD_TASK_W = [(0.80, 0.12, 0.08), (0.70, 0.30, 0.00), (0.75, 0.15, 0.10), (0.85, 0.10, 0.05)]
OLD_BORDA = (0.45, 0.25, 0.18, 0.12)


def blend(Rd, task_w, W):
    """Rank-bazli dogrusal harman. Rd[(model, gorev)] = oturum ici pct rank."""
    out = None
    for k in range(4):
        ws, wc, wt = task_w[k]
        term = W[k] * (ws * Rd[(k, 's')] + wc * Rd[(k, 'c')] + wt * Rd[(k, 't')])
        out = term if out is None else out + term
    return out


def train_and_predict():
    ensure_ut_stats(); ensure_stok_stats(); ensure_g1_stats()
    get_global_price_term_stats(); get_global_kategori_stats()

    print("\n" + "=" * 70)
    print("1/4: Egitim verisi yukleniyor...")
    df_train = pd.read_parquet(os.path.join(DATA_DIR, "egitim.parquet"))
    if FAST_MODE:
        rng0 = np.random.default_rng(1)
        cu = df_train['musteri_id'].unique()
        keep = set(rng0.choice(cu, size=int(len(cu) * FAST_FRAC), replace=False))
        df_train = df_train[df_train['musteri_id'].isin(keep)].reset_index(drop=True)
        print(f"[FAST_MODE] %{int(FAST_FRAC*100)} musteri orneklemi.")
    print(f"Egitim verisi: {df_train['oturum_id'].nunique():,} oturum, {len(df_train):,} satir.")

    print("2/4: Ozellikler hesaplaniyor...")
    df_feats = build_features(df_train)
    del df_train; gc.collect()
    cols = [c for c in get_feature_columns() if c in df_feats.columns]
    print(f"Kullanilan ozellik: {len(cols)}")

    y = {'s': df_feats['satin_alindi'].values.astype(np.float32),
         't': df_feats['tiklandi'].values.astype(np.float32)}
    y['c'] = df_feats['sepete_eklendi'].values.astype(np.float32) if 'sepete_eklendi' in df_feats.columns else y['s']
    sess_codes, _ = pd.factorize(df_feats['oturum_id'])
    sess_codes = sess_codes.astype(np.int64)
    cv_groups = df_feats['musteri_id'].values if (USE_FIX_3_GROUP_MUSTERI and 'musteri_id' in df_feats.columns) else sess_codes
    X = finalize_matrix(df_feats, cols)
    del df_feats; gc.collect()
    n = len(X)

    oof = {(k, t): np.zeros(n, dtype=np.float32) for k in range(4) for t in TASKS}
    models = {(k, t): [] for k in range(4) for t in TASKS}

    print(f"\n3/4: {N_SPLITS}-FOLD egitim basliyor (4 model x 3 gorev)...")
    gkf = GroupKFold(n_splits=N_SPLITS)
    for fold, (tr, va) in enumerate(gkf.split(X, groups=cv_groups), 1):
        print(f"\n>>> FOLD {fold}/{N_SPLITS}", flush=True)
        X_va = X.iloc[va]
        for t in TASKS:
            y_tr, y_va = y[t][tr], y[t][va]
            if USE_FIX_4_CUSTOM_OBJECT:
                # DUZELTME 1: gorevde en az bir pozitifi olan oturumlarla egit
                pos_sess = pd.Series(y_tr).groupby(sess_codes[tr]).transform('max').values > 0
                tr_sel = tr[pos_sess]
            else:
                tr_sel = tr
            d_tr = lgb.Dataset(X.iloc[tr_sel], label=y[t][tr_sel], params={'feature_pre_filter': False}, free_raw_data=False)
            d_va = lgb.Dataset(X_va, label=y_va, reference=d_tr, params={'feature_pre_filter': False}, free_raw_data=False)
            feval = make_feval(FastSessAUC(sess_codes[va], y_va)) if USE_FIX_4_CUSTOM_OBJECT else None
            its = []
            for k, prm in enumerate(MODEL_PARAMS):
                p = dict(prm); p['metric'] = 'None' if feval is not None else 'auc'   # DUZELTME 2
                m = lgb.train(p, d_tr, num_boost_round=MAX_ROUNDS, valid_sets=[d_va], feval=feval,
                              callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
                oof[(k, t)][va] = m.predict(X_va, num_iteration=m.best_iteration)
                models[(k, t)].append(m)
                its.append(m.best_iteration)
            print(f"    gorev={t}  train_satir={len(tr_sel):,}  best_iter(M1..M4)={its}", flush=True)
            del d_tr, d_va; gc.collect()
        del X_va; gc.collect()

    # --------------------------------------------------------------------------
    # DUZELTME 5: rank-bazli harman + agirlik taramasi
    # --------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("OOF rank'lari hesaplaniyor ve agirlik taramasi yapiliyor...")
    R = {key: session_ranks(v, sess_codes) for key, v in oof.items()}
    del oof; gc.collect()

    ev_s_full = FastSessAUC(sess_codes, y['s'])
    ev_t_full = FastSessAUC(sess_codes, y['t'])

    def full_score(pred):
        a_s, a_t = ev_s_full(pred), ev_t_full(pred)
        return 0.7 * a_s + 0.3 * a_t, a_s, a_t

    rows = []
    sc = full_score(blend(R, [(0.65, 0.20, 0.15)] * 4, OLD_BORDA))
    default_ref = sc
    sc_old = full_score(blend(R, OLD_TASK_W, OLD_BORDA))
    rows.append(('Eski agirliklar (rank bazli)', sc_old))
    rows.append(('0.65/0.20/0.15 sabit', default_ref))

    best_tw = (0.65, 0.20, 0.15)
    best_W = OLD_BORDA
    if USE_FIX_5_GRID_BLEND:
        rng = np.random.default_rng(42)
        pick = rng.random(int(sess_codes.max()) + 1) < 0.30
        idx = np.flatnonzero(pick[sess_codes])
        Rs = {key: v[idx] for key, v in R.items()}
        ev_s = FastSessAUC(sess_codes[idx], y['s'][idx])
        ev_t = FastSessAUC(sess_codes[idx], y['t'][idx])
        sub_score = lambda pred: 0.7 * ev_s(pred) + 0.3 * ev_t(pred)

        # A) gorev agirliklari (Borda sabit)
        best = -1
        for ws in [0.30, 0.40, 0.50, 0.60, 0.70]:
            for wc in [0.0, 0.10, 0.20, 0.30]:
                wt = round(1.0 - ws - wc, 4)
                if wt < 0 or wt > 0.6: continue
                s_ = sub_score(blend(Rs, [(ws, wc, wt)] * 4, best_W))
                if s_ > best:
                    best, best_tw = s_, (ws, wc, wt)
        print(f"[ARAMA A] gorev agirliklari (satin/sepet/tik) = {best_tw}  alt-orneklem skor={best:.5f}")

        # B) Borda agirliklari (gorev agirliklari sabit)
        best = -1
        for w1 in [0.25, 0.35, 0.45, 0.55]:
            for w2 in [0.10, 0.20, 0.30]:
                for w3 in [0.10, 0.20, 0.30]:
                    w4 = round(1.0 - w1 - w2 - w3, 4)
                    if w4 < 0.05: continue
                    s_ = sub_score(blend(Rs, [best_tw] * 4, (w1, w2, w3, w4)))
                    if s_ > best:
                        best, best_W = s_, (w1, w2, w3, w4)
        print(f"[ARAMA B] Borda W1..W4 = {best_W}  alt-orneklem skor={best:.5f}")

        # C) gorev agirliklarini yeni Borda ile bir kez daha incele
        best = -1
        for ws in [0.30, 0.40, 0.50, 0.60, 0.70]:
            for wc in [0.0, 0.10, 0.20, 0.30]:
                wt = round(1.0 - ws - wc, 4)
                if wt < 0 or wt > 0.6: continue
                s_ = sub_score(blend(Rs, [(ws, wc, wt)] * 4, best_W))
                if s_ > best:
                    best, best_tw = s_, (ws, wc, wt)
        print(f"[ARAMA C] gorev agirliklari (yeniden) = {best_tw}  alt-orneklem skor={best:.5f}")
        del Rs

    sc_best = full_score(blend(R, [best_tw] * 4, best_W))
    rows.append(('Grid sonrasi (gorev + Borda)', sc_best))

    print("\n" + "=" * 70)
    print(f"{'Konfigurasyon':<36} | {'Satin AUC':<10} | {'Tik AUC':<10} | {'Toplam':<10}")
    print("-" * 76)
    for name, (tot, a_s, a_t) in rows:
        print(f"{name:<36} | {a_s:<10.5f} | {a_t:<10.5f} | {tot:<10.5f}")
    print("=" * 76)
    print(f"[SECIM] gorev agirliklari={best_tw}  Borda={best_W}")

    del R, X, y; gc.collect()

    # --------------------------------------------------------------------------
    # 7. TEST TAHMINI
    # --------------------------------------------------------------------------
    print("\n4/4: Test tahmini uretiliyor...", flush=True)
    df_test = pd.read_parquet(os.path.join(DATA_DIR, "test.parquet"))
    unique_sessions = df_test['oturum_id'].unique()
    sub_chunks = []
    for i in range(0, len(unique_sessions), 2000):
        c_sess = unique_sessions[i:i + 2000]
        df_c = df_test[df_test['oturum_id'].isin(c_sess)].copy()
        df_cf = build_features(df_c)
        X_c = finalize_matrix(df_cf, cols)
        codes_c, _ = pd.factorize(df_cf['oturum_id'])
        Rt = {}
        for k in range(4):
            for t in TASKS:
                pr = np.mean([m.predict(X_c, num_iteration=m.best_iteration) for m in models[(k, t)]], axis=0)
                Rt[(k, t)] = session_ranks(pr, codes_c)
        out = df_cf[['oturum_id', 'urun_id']].copy()
        out['skor'] = blend(Rt, [best_tw] * 4, best_W)
        out = out.sort_values(['oturum_id', 'skor'], ascending=[True, False])
        out['urun_id'] = out['urun_id'].astype(str)
        sub_c = out.groupby('oturum_id', sort=False)['urun_id'].agg(' '.join).reset_index()
        sub_c.columns = ['oturum_id', 'tahmin']
        sub_chunks.append(sub_c)
        del df_c, df_cf, X_c, Rt, out; gc.collect()
    del df_test; gc.collect()

    sub_final = pd.concat(sub_chunks, ignore_index=True)
    ornek_p = find_data_file("ornek_gonderim.csv")
    if os.path.exists(ornek_p):
        ref = pd.read_csv(ornek_p)
        sub_final = ref[['oturum_id']].merge(sub_final, on='oturum_id', how='left')
        eksik = int(sub_final['tahmin'].isna().sum())
        print(f"[DOGRULAMA] ornek_gonderim ile eslesti: {len(sub_final):,} oturum, eksik tahmin: {eksik}")
    sub_final.to_csv("submission.csv", index=False)
    sub_final.to_csv("submission_v3.csv", index=False)
    print("=" * 70)
    print(f"BASARILI! submission.csv hazir ({len(sub_final):,} oturum)")
    print("=" * 70)
    return sub_final


if _name_ == '_main_':
    train_and_predict()
